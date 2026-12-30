//===-- TemplateInstantiation.cpp -------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Private parameter substitution helpers shared by polymorphic transformations.
/// Callers own cloning, symbol insertion, specialization identity and scheduling.
///
//===----------------------------------------------------------------------===//

#include "TemplateInstantiation.h"

#include "SharedImpl.h"

#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Array/Util/ArrayTypeHelper.h"
#include "llzk/Dialect/Constrain/IR/Ops.h"
#include "llzk/Dialect/Felt/IR/Ops.h"
#include "llzk/Dialect/LLZK/IR/AttributeHelper.h"
#include "llzk/Dialect/POD/IR/Types.h"
#include "llzk/Util/Debug.h"
#include "llzk/Util/SymbolHelper.h"
#include "llzk/Util/SymbolTableLLZK.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/AttrTypeSubElements.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/OwningOpRef.h>
#include <mlir/Transforms/FoldUtils.h>

#include <llvm/ADT/TypeSwitch.h>

#undef DEBUG_TYPE
#define DEBUG_TYPE "llzk-flatten"

using namespace mlir;
using namespace llzk;
using namespace llzk::array;
using namespace llzk::component;
using namespace llzk::constrain;
using namespace llzk::felt;
using namespace llzk::function;
using namespace llzk::polymorphic;
using namespace llzk::polymorphic::detail;

/// Substitute every POD field type while preserving record names and order.
/// Recursive calls use the caller's array, struct and type-variable conversions.
static pod::PodType convertPodType(pod::PodType type, const TypeConverter &converter) {
  SmallVector<pod::RecordAttr> records;
  for (auto record : type.getRecords()) {
    Type converted = converter.convertType(record.getType());
    if (!converted) {
      return {};
    }
    records.push_back(pod::RecordAttr::get(type.getContext(), record.getName(), converted));
  }
  return pod::PodType::get(type.getContext(), records);
}

/// Substitute array dimensions with a checked builder before flattening array-valued elements.
/// A concrete template value can be valid as a struct argument but invalid as a dimension.
static ArrayType convertArrayType(
    ArrayType type, const TypeConverter &converter, Location loc, bool diagnoseInvalidDims,
    function_ref<Attribute(Attribute)> convertDim
) {
  Type elementType = converter.convertType(type.getElementType());
  if (!elementType) {
    return {};
  }
  auto dimensions = llvm::map_to_vector(type.getDimensionSizes(), convertDim);
  if (dimensions != type.getDimensionSizes()) {
    if (!diagnoseInvalidDims && failed(verifyArrayDimSizes(nullptr, dimensions))) {
      return {};
    }
    type = ArrayType::getChecked(loc, type.getElementType(), dimensions);
  }
  if (!type || elementType == type.getElementType()) {
    return type;
  }
  return flattenArrayElementType(type, elementType);
}

namespace {

template <typename Impl, typename Op, typename... HandledAttrs>
class SymbolUserHelper : public OpConversionPattern<Op> {
private:
  const DenseMap<Attribute, Attribute> &paramNameToValue;

  SymbolUserHelper(
      TypeConverter &converter, MLIRContext *ctx, unsigned patternBenefit,
      const DenseMap<Attribute, Attribute> &paramNameToInstantiatedValue
  )
      : OpConversionPattern<Op>(converter, ctx, patternBenefit),
        paramNameToValue(paramNameToInstantiatedValue) {}

public:
  using OpAdaptor = typename mlir::OpConversionPattern<Op>::OpAdaptor;

  virtual Attribute getNameAttr(Op) const = 0;

  virtual LogicalResult handleDefaultRewrite(
      Attribute, Op op, OpAdaptor, ConversionPatternRewriter &, Attribute a
  ) const {
    return op->emitOpError().append("expected value with type ", op.getType(), " but found ", a);
  }

  LogicalResult
  matchAndRewrite(Op op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    LLVM_DEBUG(llvm::dbgs() << "[SymbolUserHelper] op: " << op << '\n');
    auto res = this->paramNameToValue.find(getNameAttr(op));
    if (res == this->paramNameToValue.end()) {
      LLVM_DEBUG(llvm::dbgs() << "[SymbolUserHelper] no instantiation for " << op << '\n');
      return failure();
    }
    llvm::TypeSwitch<Attribute, LogicalResult> TS(res->second);
    llvm::TypeSwitch<Attribute, LogicalResult> *ptr = &TS;

    ((ptr = &ptr->template Case<HandledAttrs>([&](HandledAttrs a) {
      return static_cast<const Impl *>(this)->handleRewrite(res->first, op, adaptor, rewriter, a);
    })),
     ...);

    return TS.Default([&](Attribute a) {
      return handleDefaultRewrite(res->first, op, adaptor, rewriter, a);
    });
  }
  friend Impl;
};

class ClonedBodyConstReadOpPattern
    : public SymbolUserHelper<
          ClonedBodyConstReadOpPattern, ConstReadOp, IntegerAttr, FeltConstAttr> {
  SmallVector<Diagnostic> &diagnostics;

  using super =
      SymbolUserHelper<ClonedBodyConstReadOpPattern, ConstReadOp, IntegerAttr, FeltConstAttr>;

public:
  ClonedBodyConstReadOpPattern(
      TypeConverter &converter, MLIRContext *ctx,
      const DenseMap<Attribute, Attribute> &paramNameToInstantiatedValue,
      SmallVector<Diagnostic> &instantiationDiagnostics
  )
      // benefit>0 so this applies instead of GeneralTypeReplacePattern<ConstReadOp>
      : super(converter, ctx, /*patternBenefit=*/1, paramNameToInstantiatedValue),
        diagnostics(instantiationDiagnostics) {}

  Attribute getNameAttr(ConstReadOp op) const override { return op.getConstNameAttr(); }

  LogicalResult handleRewrite(
      Attribute sym, ConstReadOp op, OpAdaptor, ConversionPatternRewriter &rewriter, IntegerAttr a
  ) const {
    const APInt &attrValue = a.getValue();
    Type origResTy = op.getType();
    Type newResTy = getTypeConverter()->convertType(origResTy);
    if (!newResTy) {
      return op->emitOpError().append("could not convert result type ", origResTy);
    }

    if (newResTy.isSignlessInteger(1)) {
      // Treat 0 as false and any other value as true (but give a warning if it's not 1)
      if (!attrValue.isZero() && !attrValue.isOne()) {
        Location opLoc = op.getLoc();
        Diagnostic diag(opLoc, DiagnosticSeverity::Warning);
        diag << "Interpreting non-zero value " << stringWithoutType(a) << " as true";
        if (getContext()->shouldPrintOpOnDiagnostic()) {
          diag.attachNote(opLoc) << "see current operation: " << *op;
        }
        diag.attachNote(UnknownLoc::get(getContext()))
            << "when instantiating '" << StructDefOp::getOperationName() << "' parameter \"" << sym
            << "\" for this specialization";
        diagnostics.push_back(std::move(diag));
      }
    }
    if (Value replacement = materializeTemplateConstant(rewriter, op.getLoc(), newResTy, a)) {
      replacement.getDefiningOp()->setDiscardableAttrs(op->getDiscardableAttrDictionary());
      rewriter.replaceOp(op, replacement);
      return success();
    }
    return op->emitOpError().append("unexpected result type ", newResTy);
  }

  LogicalResult handleRewrite(
      Attribute, ConstReadOp op, OpAdaptor, ConversionPatternRewriter &rewriter, FeltConstAttr a
  ) const {
    Type origResTy = op.getType();
    Type newResTy = getTypeConverter()->convertType(origResTy);
    if (!newResTy) {
      return op->emitOpError().append("could not convert result type ", origResTy);
    }
    Value replacement = materializeTemplateConstant(rewriter, op.getLoc(), newResTy, a);
    assert(replacement && "felt template values must materialize as felt constants");
    replacement.getDefiningOp()->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.replaceOp(op, replacement);
    return success();
  }
};

static inline bool tableOffsetIsntSymbol(MemberReadOp op) {
  return !llvm::isa_and_present<SymbolRefAttr>(op.getTableOffset().value_or(nullptr));
}

/// Materialize symbolic member table offsets only from integer template bindings. Member tables are
/// index-addressed, so other concrete attribute kinds emit diagnostics instead of being coerced.
class ClonedMemberReadOpPattern
    : public SymbolUserHelper<ClonedMemberReadOpPattern, MemberReadOp, IntegerAttr> {
  using super = SymbolUserHelper<ClonedMemberReadOpPattern, MemberReadOp, IntegerAttr>;

public:
  ClonedMemberReadOpPattern(
      TypeConverter &converter, MLIRContext *ctx,
      const DenseMap<Attribute, Attribute> &paramNameToInstantiatedValue
  )
      // benefit>0 so this applies instead of GeneralTypeReplacePattern<MemberReadOp>
      : super(converter, ctx, /*patternBenefit=*/1, paramNameToInstantiatedValue) {}

  Attribute getNameAttr(MemberReadOp op) const override {
    return op.getTableOffset().value_or(nullptr);
  }

  LogicalResult handleRewrite(
      Attribute, MemberReadOp op, OpAdaptor, ConversionPatternRewriter &rewriter, IntegerAttr a
  ) const {
    rewriter.modifyOpInPlace(op, [&]() {
      op.setTableOffsetAttr(rewriter.getIndexAttr(fromAPInt(a.getValue())));
    });

    return success();
  }

  LogicalResult handleDefaultRewrite(
      Attribute, MemberReadOp op, OpAdaptor, ConversionPatternRewriter &, Attribute a
  ) const override {
    return op->emitOpError().append(
        "table offset requires an integer template value, but found ", a
    );
  }

  LogicalResult matchAndRewrite(
      MemberReadOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter
  ) const override {
    LLVM_DEBUG(llvm::dbgs() << "[ClonedMemberReadOpPattern]   MemberReadOp: " << op << '\n';);
    if (tableOffsetIsntSymbol(op)) {
      return failure();
    }

    return super::matchAndRewrite(op, adaptor, rewriter);
  }
};

class MappedTypeConverter : public TypeConverter {
  StructType origTy;
  StructType newTy;
  const DenseMap<Attribute, Attribute> &paramNameToValue;

  inline Attribute convertIfPossible(Attribute a) const {
    auto res = this->paramNameToValue.find(a);
    return (res != this->paramNameToValue.end()) ? res->second : a;
  }

public:
  MappedTypeConverter(
      StructType originalType, StructDefOp newStruct,
      /// Instantiated values for the parameter names in `originalType`
      const DenseMap<Attribute, Attribute> &paramNameToInstantiatedValue
  )
      : origTy(originalType), newTy(newStruct.getType()),
        paramNameToValue(paramNameToInstantiatedValue) {

    addConversion([](Type inputTy) { return inputTy; });

    addConversion([this](pod::PodType type) { return convertPodType(type, *this); });

    addConversion([this](StructType inputTy) {
      LLVM_DEBUG(llvm::dbgs() << "[MappedTypeConverter] convert " << inputTy << '\n');

      // Check for replacement of the full type
      if (inputTy == this->origTy) {
        return this->newTy;
      }
      // Check for replacement of parameter symbol names with concrete values
      if (ArrayAttr inputTyParams = inputTy.getParams()) {
        SmallVector<Attribute> updated;
        for (Attribute a : inputTyParams) {
          if (TypeAttr ta = dyn_cast<TypeAttr>(a)) {
            Type converted = this->convertType(ta.getValue());
            if (!converted) {
              return StructType {};
            }
            updated.push_back(TypeAttr::get(converted));
          } else {
            updated.push_back(convertIfPossible(a));
          }
        }
        return getStructTypeWithParams(inputTy.getNameRef(), inputTy.getContext(), updated);
      }
      // Otherwise, return the type unchanged
      return inputTy;
    });

    addConversion([this, loc = newStruct.getLoc()](ArrayType inputTy) {
      return convertArrayType(
          inputTy, *this, loc, /*diagnoseInvalidDims=*/true,
          [this](Attribute a) { return convertIfPossible(a); }
      );
    });

    addConversion([this](TypeVarType inputTy) -> Type {
      // Check for replacement of parameter symbol name with a concrete type
      if (TypeAttr tyAttr = llvm::dyn_cast<TypeAttr>(convertIfPossible(inputTy.getNameRef()))) {
        Type convertedType = tyAttr.getValue();
        // Use the new type unless it contains a TypeVarType because a TypeVarType from a
        // different struct references a parameter name from that other struct, not from the
        // current struct so the reference would be invalid.
        if (isConcreteType(convertedType)) {
          return convertedType;
        }
      }
      return inputTy;
    });
  }
};

/// Initialize a rank-expanded array by inserting each converted subarray into a fresh allocation.
/// Initializer positions follow the original outer shape's row-major order.
class ClonedBodyCreateArrayOpPattern final : public OpConversionPattern<CreateArrayOp> {
public:
  using OpConversionPattern<CreateArrayOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      CreateArrayOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter
  ) const override {
    if (op.getElements().empty()) {
      return failure();
    }
    auto newElemTy = dyn_cast_if_present<ArrayType>(
        getTypeConverter()->convertType(op.getType().getElementType())
    );
    auto newResultTy =
        dyn_cast_if_present<ArrayType>(getTypeConverter()->convertType(op.getType()));
    if (!newElemTy || !newResultTy) {
      return failure();
    }
    if (!op.getType().hasStaticShape()) {
      return rewriter.notifyMatchFailure(op, "initialized array requires a static outer shape");
    }
    for (Value element : adaptor.getElements()) {
      if (element.getType() != newElemTy) {
        return rewriter.notifyMatchFailure(op, "converted initializer has unexpected type");
      }
    }

    Location loc = op.getLoc();
    auto allocation =
        preserveDiscardableAttrs(op, CreateArrayOp::create(rewriter, loc, newResultTy));
    ArrayIndexGen idxGen = ArrayIndexGen::from(op.getType());
    for (auto [index, element] : llvm::enumerate(adaptor.getElements())) {
      auto indices = idxGen.delinearize(checkedCast<int64_t>(index), loc, rewriter);
      assert(indices && "static array initializer index should delinearize");
      InsertArrayOp::create(rewriter, loc, allocation.getResult(), ValueRange(*indices), element);
    }
    rewriter.replaceOp(op, allocation.getResult());
    return success();
  }
};

/// Rewrite cloned scalar array reads to ranged extract ops when a wildcard element type
/// resolves to a higher-rank array.
class ClonedBodyArrayReadOpPattern final : public OpConversionPattern<ReadArrayOp> {
public:
  using OpConversionPattern<ReadArrayOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      ReadArrayOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter
  ) const override {
    Type newResultTy = getTypeConverter()->convertType(op.getResult().getType());
    if (!llvm::isa_and_present<ArrayType>(newResultTy)) {
      return failure();
    }
    replaceOpWithNewOp<ExtractArrayOp>(
        rewriter, op, newResultTy, adaptor.getArrRef(), adaptor.getIndices()
    );
    return success();
  }
};

/// Rewrite cloned scalar array writes to ranged inserts when a wildcard element type
/// resolves to a higher-rank array.
class ClonedBodyArrayWriteOpPattern final : public OpConversionPattern<WriteArrayOp> {
public:
  using OpConversionPattern<WriteArrayOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      WriteArrayOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter
  ) const override {
    if (!llvm::isa<ArrayType>(adaptor.getRvalue().getType())) {
      return failure();
    }
    replaceOpWithNewOp<InsertArrayOp>(
        rewriter, op, adaptor.getArrRef(), adaptor.getIndices(), adaptor.getRvalue()
    );
    return success();
  }
};

static SymbolRefAttr
convertCalleeSymRefs(SymbolRefAttr callee, const DenseMap<Attribute, Attribute> &paramNameToValue) {
  auto it = paramNameToValue.find(FlatSymbolRefAttr::get(callee.getRootReference()));
  if (it == paramNameToValue.end()) {
    return callee;
  }

  auto tyAttr = llvm::dyn_cast<TypeAttr>(it->second);
  if (!tyAttr) {
    return callee;
  }

  auto structTy = llvm::dyn_cast<StructType>(tyAttr.getValue());
  if (!structTy) {
    return callee;
  }

  SmallVector<FlatSymbolRefAttr> newPieces = getPieces(structTy.getNameRef());
  llvm::append_range(newPieces, callee.getNestedReferences());
  return asSymbolRefAttr(newPieces);
}

/// Attempt to evaluate the concrete result of a single `TemplateExprOp` expression given
/// the currently-known concrete param values in `paramNameToConcrete`. Returns the result
/// attribute if all referenced params are concrete and all operations in the body can be
/// constant-folded; otherwise returns `std::nullopt`.
static std::optional<Attribute>
evaluateExpr(TemplateExprOp exprOp, const DenseMap<Attribute, Attribute> &paramNameToConcrete) {
  // Folding may rewrite operations in place. Evaluate a disposable copy so subsequent
  // specializations and partially instantiated templates retain the original expression.
  OwningOpRef<TemplateExprOp> evaluation(exprOp.clone());
  TemplateTypeConverter typeConverter(paramNameToConcrete, exprOp.getLoc());
  IRRewriter rewriter(exprOp.getContext());
  OperationFolder folder(exprOp.getContext());
  for (Operation &bodyOp : llvm::make_early_inc_range(evaluation->getInitializerRegion().front())) {
    if (auto yieldOp = llvm::dyn_cast<YieldOp>(bodyOp)) {
      Attribute result;
      return matchPattern(yieldOp.getVal(), m_Constant(&result)) ? std::make_optional(result)
                                                                 : std::nullopt;
    }

    if (auto constReadOp = llvm::dyn_cast<ConstReadOp>(bodyOp)) {
      auto it = paramNameToConcrete.find(constReadOp.getConstNameAttr());
      if (it == paramNameToConcrete.end()) {
        return std::nullopt; // a referenced param is not concrete
      }
      Type resultType = typeConverter.convertType(constReadOp.getType());
      if (!resultType) {
        return std::nullopt;
      }
      rewriter.setInsertionPoint(constReadOp);
      Value constant =
          materializeTemplateConstant(rewriter, constReadOp.getLoc(), resultType, it->second);
      if (!constant) {
        return std::nullopt;
      }
      rewriter.replaceOp(constReadOp, constant);
      continue;
    }

    // Use the standard folder for attribute results, existing SSA values and in-place
    // updates. A non-foldable result remains non-constant and cannot be yielded below.
    (void)folder.tryToFold(&bodyOp);
  }
  return std::nullopt; // no YieldOp found (shouldn't happen in a valid expr)
}

} // namespace

namespace llzk::polymorphic::detail {

Value materializeTemplateConstant(
    OpBuilder &builder, Location loc, Type resultType, Attribute value
) {
  if (auto integer = dyn_cast<IntegerAttr>(value)) {
    if (auto type = dyn_cast<FeltType>(resultType)) {
      return FeltConstantOp::create(builder, loc, type, integerAttrToDynamicAPInt(integer));
    }
    if (isa<IndexType>(resultType)) {
      // Sign-extending an i1 would turn true into -1.
      if (auto boolean = dyn_cast<BoolAttr>(value)) {
        return arith::ConstantIndexOp::create(builder, loc, boolean.getValue());
      }
      return arith::ConstantIndexOp::create(builder, loc, fromAPInt(integer.getValue()));
    }
    if (resultType.isSignlessInteger(1)) {
      return arith::ConstantIntOp::create(builder, loc, resultType, !integer.getValue().isZero());
    }
  } else if (auto felt = dyn_cast<FeltConstAttr>(value)) {
    return FeltConstantOp::create(builder, loc, felt);
  }
  return nullptr;
}

void reportDelayedDiagnostics(Operation *site, SmallVector<Diagnostic> &&diagnostics) {
  DiagnosticEngine &engine = site->getContext()->getDiagEngine();
  for (Diagnostic &diagnostic : diagnostics) {
    for (Diagnostic &note : diagnostic.getNotes()) {
      assert(note.getNotes().empty() && "notes cannot have notes attached");
      if (isa<UnknownLoc>(note.getLocation())) {
        note = std::move(Diagnostic(site->getLoc(), note.getSeverity()).append(note.str()));
      }
    }
    engine.emit(std::move(diagnostic));
  }
}

FailureOr<ArrayAttr> rebaseTemplateParams(
    SymbolTableCollection &tables, ArrayAttr templateParams, Operation *lookupFrom,
    ModuleOp destinationRoot, Operation *requestSite
) {
  if (!templateParams) {
    return ArrayAttr::get(requestSite->getContext(), {});
  }
  AttrTypeReplacer rebaser;
  rebaser.addReplacement(
      [&tables, lookupFrom, destinationRoot,
       requestSite](StructType type) -> std::optional<std::pair<Type, WalkResult>> {
    auto found = type.getDefinition(tables, lookupFrom);
    if (failed(found)) {
      return std::make_pair(Type(type), WalkResult::interrupt());
    }
    if (found->viaInclude()) {
      requestSite->emitError("inline includes before rebasing template parameters");
      return std::make_pair(Type(type), WalkResult::interrupt());
    }
    auto name = getPathRelativeToAncestor(found->get(), destinationRoot, [requestSite, type] {
      return requestSite->emitError("struct type argument ") << type;
    });
    if (failed(name)) {
      return std::make_pair(Type(type), WalkResult::interrupt());
    }
    auto nested =
        rebaseTemplateParams(tables, type.getParams(), lookupFrom, destinationRoot, requestSite);
    if (failed(nested)) {
      return std::make_pair(Type(type), WalkResult::interrupt());
    }
    auto rebased = getStructTypeWithParams(*name, type.getParams() ? *nested : ArrayAttr());
    return std::make_pair(Type(rebased), WalkResult::skip());
  }
  );
  auto result = dyn_cast_if_present<ArrayAttr>(rebaser.replace(templateParams));
  if (!result) {
    return failure();
  }
  return result;
}

Attribute TemplateTypeConverter::convertIfPossible(Attribute attr) const {
  auto it = paramNameToValue.find(attr);
  return it == paramNameToValue.end() ? attr : it->second;
}

TemplateTypeConverter::TemplateTypeConverter(
    DenseMap<Attribute, Attribute> bindings, Location loc, bool diagnoseInvalidDims
)
    : paramNameToValue(std::move(bindings)) {
  addConversion([](Type t) { return t; });

  addConversion([this](pod::PodType type) { return convertPodType(type, *this); });

  addConversion([this](TypeVarType inputTy) -> Type {
    if (TypeAttr tyAttr = llvm::dyn_cast<TypeAttr>(convertIfPossible(inputTy.getNameRef()))) {
      Type convertedType = tyAttr.getValue();
      if (isConcreteType(convertedType)) {
        return convertedType;
      }
    }
    return inputTy;
  });

  addConversion([this, loc, diagnoseInvalidDims](ArrayType inputTy) {
    return convertArrayType(inputTy, *this, loc, diagnoseInvalidDims, [this](Attribute a) {
      return convertIfPossible(a);
    });
  });

  addConversion([this](StructType inputTy) -> StructType {
    if (ArrayAttr params = inputTy.getParams()) {
      SmallVector<Attribute> updated;
      bool changed = false;
      for (Attribute a : params) {
        if (TypeAttr ta = dyn_cast<TypeAttr>(a)) {
          Type newTy = this->convertType(ta.getValue());
          if (!newTy) {
            return StructType {};
          }
          if (newTy != ta.getValue()) {
            updated.push_back(TypeAttr::get(newTy));
            changed = true;
            continue;
          }
        } else {
          Attribute converted = convertIfPossible(a);
          if (converted != a) {
            updated.push_back(converted);
            changed = true;
            continue;
          }
        }
        updated.push_back(a);
      }
      if (changed) {
        return getStructTypeWithParams(inputTy.getNameRef(), inputTy.getContext(), updated);
      }
    }
    return inputTy;
  });
}

Attribute TemplateTypeConverter::convertAttr(Attribute attr) const {
  if (TypeAttr tyAttr = llvm::dyn_cast<TypeAttr>(attr)) {
    Type convertedTy = convertType(tyAttr.getValue());
    if (!convertedTy) {
      return {};
    }
    if (convertedTy != tyAttr.getValue()) {
      return TypeAttr::get(convertedTy);
    }
  }
  return convertIfPossible(attr);
}

LogicalResult
convertCalleesInPlace(Operation *op, const DenseMap<Attribute, Attribute> &paramNameToValue) {
  std::optional<TemplateTypeConverter> converter;
  WalkResult result = op->walk([&](CallOp callOp) {
    callOp.setCalleeAttr(convertCalleeSymRefs(callOp.getCalleeAttr(), paramNameToValue));
    if (auto parameters = callOp.getTemplateParamsAttr()) {
      if (!converter) {
        converter.emplace(paramNameToValue, op->getLoc());
      }
      SmallVector<Attribute> values;
      for (Attribute parameter : parameters) {
        Attribute converted = converter->convertAttr(parameter);
        if (!converted) {
          return WalkResult::interrupt();
        }
        values.push_back(converted);
      }
      callOp.setTemplateParamsAttr(ArrayAttr::get(callOp.getContext(), values));
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

/// Evaluate all `TemplateExprOp`s in `templateOp` that can be computed from the currently-known
/// concrete param values in `paramNameToConcrete`, and add their results to the map.
/// Exprs whose operands are not all concrete are silently skipped (partial instantiation).
void evaluateTemplateExprs(
    TemplateOp templateOp, DenseMap<Attribute, Attribute> &paramNameToConcrete
) {
  LLVM_DEBUG(
      llvm::dbgs() << "[evaluateTemplateExprs] before: " << debug::toStringList(paramNameToConcrete)
                   << '\n'
  );
  for (TemplateExprOp exprOp : templateOp.getConstOps<TemplateExprOp>()) {
    std::optional<Attribute> result = evaluateExpr(exprOp, paramNameToConcrete);
    if (result.has_value()) {
      auto exprNameAttr = FlatSymbolRefAttr::get(exprOp.getSymNameAttr());
      paramNameToConcrete.try_emplace(exprNameAttr, *result);
      LLVM_DEBUG(
          llvm::dbgs() << "[evaluateTemplateExprs] expr @" << exprOp.getSymName()
                       << " evaluated to " << *result << '\n'
      );
    }
  }
  LLVM_DEBUG(
      llvm::dbgs() << "[evaluateTemplateExprs] after: " << debug::toStringList(paramNameToConcrete)
                   << '\n'
  );
}

/// Return an unambiguous callee-side binding; absent and unresolved entries have no value.
std::optional<Attribute>
inferUnifiedParam(const UnificationMap &unifyResult, SymbolRefAttr paramName) {
  auto it = unifyResult.find({paramName, Side::RHS});
  return (it == unifyResult.end() || !it->second) ? std::nullopt : std::make_optional(it->second);
}

LogicalResult substituteStructBody(
    StructDefOp newStruct, StructType typeAtDef,
    const DenseMap<Attribute, Attribute> &paramNameToConcrete, SmallVector<Diagnostic> &diagnostics
) {
  MLIRContext *ctx = newStruct.getContext();
  MappedTypeConverter tyConv(typeAtDef, newStruct, paramNameToConcrete);
  ConversionTarget target =
      newConverterDefinedTarget<EmitEqualityOp>(tyConv, ctx, tableOffsetIsntSymbol);
  target.addDynamicallyLegalOp<ConstReadOp>([&paramNameToConcrete](ConstReadOp op) {
    // Legal if it's not in the map of concrete attribute instantiations
    return !paramNameToConcrete.contains(op.getConstNameAttr());
  });

  RewritePatternSet patterns = newGeneralRewritePatternSet<EmitEqualityOp>(tyConv, ctx, target);
  patterns.add<ClonedBodyConstReadOpPattern>(tyConv, ctx, paramNameToConcrete, diagnostics);
  patterns.add<ClonedBodyCreateArrayOpPattern>(tyConv, ctx);
  patterns.add<ClonedBodyArrayReadOpPattern, ClonedBodyArrayWriteOpPattern>(tyConv, ctx);
  patterns.add<ClonedMemberReadOpPattern>(tyConv, ctx, paramNameToConcrete);
  return applyFullConversion(newStruct, target, std::move(patterns));
}

LogicalResult substituteFunctionBody(
    FuncDefOp newFunc, const DenseMap<Attribute, Attribute> &paramNameToConcrete,
    SmallVector<Diagnostic> &delayedDiagnostics
) {
  MLIRContext *ctx = newFunc.getContext();
  TemplateTypeConverter tyConv(paramNameToConcrete, newFunc.getLoc());
  ConversionTarget target = newConverterDefinedTarget<>(tyConv, ctx, tableOffsetIsntSymbol);
  target.addDynamicallyLegalOp<ConstReadOp>([&tyConv](ConstReadOp p) {
    // Legal if it's not in the map of concrete attribute instantiations
    return !tyConv.containsParam(p.getConstNameAttr());
  });
  RewritePatternSet bodyPatterns = newGeneralRewritePatternSet(tyConv, ctx, target);
  bodyPatterns.add<ClonedBodyConstReadOpPattern>(
      tyConv, ctx, tyConv.getParamMap(), delayedDiagnostics
  );
  bodyPatterns.add<ClonedBodyArrayReadOpPattern, ClonedBodyArrayWriteOpPattern>(tyConv, ctx);
  bodyPatterns.add<ClonedBodyCreateArrayOpPattern>(tyConv, ctx);
  bodyPatterns.add<ClonedMemberReadOpPattern>(tyConv, ctx, paramNameToConcrete);
  return applyFullConversion(newFunc, target, std::move(bodyPatterns));
}

LogicalResult substituteTemplateExprBody(
    TemplateExprOp expr, const DenseMap<Attribute, Attribute> &paramNameToConcrete,
    SmallVector<Diagnostic> &delayedDiagnostics
) {
  MLIRContext *ctx = expr.getContext();
  TemplateTypeConverter tyConv(paramNameToConcrete, expr.getLoc());
  ConversionTarget target = newConverterDefinedTarget<YieldOp>(tyConv, ctx);
  target.addDynamicallyLegalOp<ConstReadOp>([&tyConv](ConstReadOp op) {
    return !tyConv.containsParam(op.getConstNameAttr()) && defaultLegalityCheck(tyConv, op);
  });
  RewritePatternSet patterns = newGeneralRewritePatternSet<YieldOp>(tyConv, ctx, target);
  patterns.add<ClonedBodyConstReadOpPattern>(tyConv, ctx, tyConv.getParamMap(), delayedDiagnostics);
  return applyFullConversion(expr, target, std::move(patterns));
}

} // namespace llzk::polymorphic::detail
