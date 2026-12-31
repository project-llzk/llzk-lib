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
    auto value = resolveConstReadBinding(op, a, newResTy);
    if (failed(value)) {
      return failure();
    }
    Value replacement = materializeTemplateConstant(rewriter, op.getLoc(), newResTy, *value);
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
      StructType originalType, StructType newType,
      /// Instantiated values for the parameter names in `originalType`
      const DenseMap<Attribute, Attribute> &paramNameToInstantiatedValue, FeltType fieldType
  )
      : origTy(originalType), newTy(newType), paramNameToValue(paramNameToInstantiatedValue) {

    addConversion([](Type inputTy) { return inputTy; });
    addConversion([fieldType](FeltType type) -> Type {
      return fieldType && !type.hasField() ? fieldType : type;
    });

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
          a = convertIfPossible(a);
          if (TypeAttr ta = dyn_cast<TypeAttr>(a)) {
            updated.push_back(TypeAttr::get(this->convertType(ta.getValue())));
          } else {
            updated.push_back(a);
          }
        }
        return getStructTypeWithParams(inputTy.getNameRef(), inputTy.getContext(), updated);
      }
      // Otherwise, return the type unchanged
      return inputTy;
    });

    addConversion([this](ArrayType inputTy) {
      // Check for replacement of parameter symbol names with concrete values
      ArrayRef<Attribute> dimSizes = inputTy.getDimensionSizes();
      if (!dimSizes.empty()) {
        SmallVector<Attribute> updated;
        for (Attribute a : dimSizes) {
          updated.push_back(convertIfPossible(a));
        }
        // Array-valued type arguments add dimensions instead of nesting array elements.
        return flattenArrayElementType(
            inputTy.cloneWith(inputTy.getElementType(), updated),
            this->convertType(inputTy.getElementType())
        );
      }
      // Otherwise, return the type unchanged
      return inputTy;
    });

    addConversion([this](TypeVarType inputTy) -> Type {
      // Check for replacement of parameter symbol name with a concrete type
      if (TypeAttr tyAttr = llvm::dyn_cast<TypeAttr>(convertIfPossible(inputTy.getNameRef()))) {
        Type convertedType = tyAttr.getValue();
        // Use the new type unless it contains a TypeVarType because a TypeVarType from a
        // different struct references a parameter name from that other struct, not from the
        // current struct so the reference would be invalid.
        if (isConcreteType(convertedType)) {
          return this->convertType(convertedType);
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
    if (!llvm::isa<ArrayType>(newResultTy)) {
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
/// constant-folded; otherwise returns `std::nullopt`. Invalid reads fail.
static FailureOr<std::optional<Attribute>> evaluateExpr(
    TemplateExprOp exprOp, const DenseMap<Attribute, Attribute> &paramNameToConcrete,
    FeltType fieldType
) {
  // Folding may rewrite operations in place. Evaluate a disposable copy so subsequent
  // specializations and partially instantiated templates retain the original expression.
  OwningOpRef<TemplateExprOp> evaluation(exprOp.clone());
  specializeFeltTypes(evaluation->getOperation(), fieldType);
  TemplateTypeConverter typeConverter(paramNameToConcrete, fieldType);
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
        return std::optional<Attribute>(); // a referenced param is not concrete
      }
      Type resultType = typeConverter.convertType(constReadOp.getType());
      if (!resultType) {
        return std::optional<Attribute>();
      }
      Attribute value = it->second;
      if (isa<FeltConstAttr>(value)) {
        auto resolved = resolveConstReadBinding(constReadOp, value, resultType);
        if (failed(resolved)) {
          return failure();
        }
        value = *resolved;
      }
      rewriter.setInsertionPoint(constReadOp);
      Value constant =
          materializeTemplateConstant(rewriter, constReadOp.getLoc(), resultType, value);
      if (!constant) {
        return std::optional<Attribute>();
      }
      rewriter.replaceOp(constReadOp, constant);
      continue;
    }

    // Use the standard folder for attribute results, existing SSA values and in-place
    // updates. A non-foldable result remains non-constant and cannot be yielded below.
    (void)folder.tryToFold(&bodyOp);
  }
  return std::optional<Attribute>(); // no YieldOp found (shouldn't happen in a valid expr)
}

} // namespace

namespace llzk::polymorphic::detail {

FailureOr<FunctionType> getTemplateCallType(CallOp call, FuncDefOp target) {
  auto parameters = call.getTemplateParamsAttr();
  auto refined = refineTemplateFeltType(
      target.getFunctionType(), target->getParentOfType<TemplateOp>(),
      parameters ? parameters.getValue() : ArrayRef<Attribute>(), call
  );
  return failed(refined) ? FailureOr<FunctionType>(failure()) : cast<FunctionType>(*refined);
}

FailureOr<FeltType>
getTemplateFeltType(TemplateOp source, const DenseMap<Attribute, Attribute> &bindings) {
  if (!source) {
    return FeltType();
  }
  SmallVector<Attribute> arguments;
  for (TemplateParamOp parameter : source.getConstOps<TemplateParamOp>()) {
    arguments.push_back(bindings.lookup(FlatSymbolRefAttr::get(parameter.getSymNameAttr())));
  }
  auto refined =
      refineTemplateFeltType(FeltType::get(source.getContext()), source, arguments, source);
  if (failed(refined)) {
    return failure();
  }
  auto fieldType = cast<FeltType>(*refined);
  return fieldType.hasField() ? fieldType : FeltType();
}

void specializeFeltTypes(Operation *clone, FeltType fieldType) {
  if (!fieldType) {
    return;
  }
  AttrTypeReplacer replacer;
  replacer.addReplacement([](FeltConstAttr value) {
    return std::make_pair(Attribute(value), WalkResult::skip());
  });
  replacer.addReplacement([fieldType](FeltType type) -> Type {
    return type.hasField() ? type : fieldType;
  });
  clone->walk([&](Operation *op) {
    replacer.replaceElementsIn(op, true, false, true);
    if (auto constant = dyn_cast<FeltConstantOp>(op)) {
      FeltConstAttr value = constant.getValueAttr();
      if (!value.getType().hasField()) {
        constant.setValueAttr(
            FeltConstAttr::get(op->getContext(), value.getReducedValueOrRaw(), fieldType)
        );
      }
    }
  });
}

FailureOr<Attribute> resolveConstReadBinding(ConstReadOp read, Attribute binding, Type readType) {
  if (!binding) {
    return binding;
  }
  if (auto constant = dyn_cast<felt::FeltConstAttr>(binding)) {
    auto feltRead = dyn_cast<felt::FeltType>(readType);
    if (!constant.getType().hasField() && feltRead && feltRead.hasField()) {
      constant =
          felt::FeltConstAttr::get(read.getContext(), constant.getReducedValueOrRaw(), feltRead);
    }
    if (constant.getType() != readType) {
      return read.emitError("cannot read felt template binding ")
             << read.getConstNameAttr() << " of type " << constant.getType() << " as " << readType
             << (isa<felt::FeltType>(readType) ? "; read the binding using its declared felt type"
                                               : "; use an explicit cast");
    }
    if (auto reduced = constant.getReducedValue()) {
      return Attribute(felt::FeltConstAttr::get(read.getContext(), *reduced, constant.getType()));
    }
    return Attribute(constant);
  }
  if (auto integer = dyn_cast<IntegerAttr>(binding)) {
    const APInt &number = integer.getValue();
    if (auto type = dyn_cast<felt::FeltType>(readType)) {
      // An i1's set bit represents one; index values have signed semantics.
      auto value = integer.getType().isSignlessInteger(1)
                       ? llvm::DynamicAPInt(number.isOne() ? 1 : 0)
                       : llvm::DynamicAPInt(number);
      if (type.hasField()) {
        const Field &field = type.getField();
        return Attribute(felt::FeltConstAttr::get(read.getContext(), field.reduce(value), type));
      }
      if (value < 0) {
        return read.emitError("cannot read negative template binding ")
               << read.getConstNameAttr() << " as felt without a known field modulus";
      }
      return Attribute(felt::FeltConstAttr::get(read.getContext(), value, type));
    }
    if (readType.isSignlessInteger(1)) {
      if (!number.isZero() && !number.isOne()) {
        return read.emitError("cannot read template binding ")
               << read.getConstNameAttr() << " with value " << binding
               << " as i1: expected zero or one; use an explicit cast";
      }
      return Attribute(IntegerAttr::get(readType, number.isOne() ? 1 : 0));
    }
    if (readType.isIndex()) {
      auto bits = integer.getType().isSignlessInteger(1) ? number.zext(64) : number.sextOrTrunc(64);
      return Attribute(IntegerAttr::get(readType, bits));
    }
  }
  return read.emitError("cannot read template binding ")
         << read.getConstNameAttr() << " with value \"" << binding << "\" as type " << readType;
}

Value materializeTemplateConstant(
    OpBuilder &builder, Location loc, Type resultType, Attribute value
) {
  if (auto integer = dyn_cast<IntegerAttr>(value)) {
    if (auto type = dyn_cast<FeltType>(resultType)) {
      auto number = integer.getType().isSignlessInteger(1)
                        ? llvm::DynamicAPInt(integer.getValue().isOne() ? 1 : 0)
                        : integerAttrToDynamicAPInt(integer);
      if (type.hasField()) {
        number = type.getField().reduce(number);
      }
      return FeltConstantOp::create(builder, loc, type, number);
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
    if (felt.getType() == resultType) {
      return FeltConstantOp::create(builder, loc, felt);
    }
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
    DenseMap<Attribute, Attribute> bindings, FeltType fieldType
)
    : paramNameToValue(std::move(bindings)) {
  addConversion([](Type t) { return t; });
  addConversion([fieldType](FeltType type) -> Type {
    return fieldType && !type.hasField() ? fieldType : type;
  });

  addConversion([this](pod::PodType type) { return convertPodType(type, *this); });

  addConversion([this](TypeVarType inputTy) -> Type {
    if (TypeAttr tyAttr = llvm::dyn_cast<TypeAttr>(convertIfPossible(inputTy.getNameRef()))) {
      Type convertedType = tyAttr.getValue();
      if (isConcreteType(convertedType)) {
        return this->convertType(convertedType);
      }
    }
    return inputTy;
  });

  addConversion([this](ArrayType inputTy) {
    SmallVector<Attribute> updated;
    bool changed = false;
    for (Attribute a : inputTy.getDimensionSizes()) {
      Attribute converted = convertIfPossible(a);
      updated.push_back(converted);
      if (converted != a) {
        changed = true;
      }
    }
    Type newElemTy = this->convertType(inputTy.getElementType());
    if (!changed && newElemTy == inputTy.getElementType()) {
      return inputTy;
    }
    return flattenArrayElementType(inputTy.cloneWith(inputTy.getElementType(), updated), newElemTy);
  });

  addConversion([this](StructType inputTy) -> StructType {
    if (ArrayAttr params = inputTy.getParams()) {
      SmallVector<Attribute> updated;
      bool changed = false;
      for (Attribute a : params) {
        Attribute converted = convertIfPossible(a);
        if (TypeAttr ta = dyn_cast<TypeAttr>(converted)) {
          converted = TypeAttr::get(this->convertType(ta.getValue()));
        }
        updated.push_back(converted);
        changed |= converted != a;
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
    if (convertedTy != tyAttr.getValue()) {
      return TypeAttr::get(convertedTy);
    }
  }
  return convertIfPossible(attr);
}

void convertCalleesInPlace(Operation *op, const DenseMap<Attribute, Attribute> &paramNameToValue) {
  std::optional<TemplateTypeConverter> converter;
  op->walk([&](CallOp callOp) {
    callOp.setCalleeAttr(convertCalleeSymRefs(callOp.getCalleeAttr(), paramNameToValue));
    if (auto parameters = callOp.getTemplateParamsAttr()) {
      if (!converter) {
        converter.emplace(paramNameToValue);
      }
      SmallVector<Attribute> values;
      for (Attribute parameter : parameters) {
        values.push_back(converter->convertAttr(parameter));
      }
      callOp.setTemplateParamsAttr(ArrayAttr::get(callOp.getContext(), values));
    }
  });
}

/// Evaluate all `TemplateExprOp`s in `templateOp` that can be computed from the currently-known
/// concrete param values in `paramNameToConcrete`, and add their results to the map.
/// Exprs whose operands are not all concrete are silently skipped (partial instantiation).
LogicalResult
evaluateTemplateExprs(TemplateOp templateOp, DenseMap<Attribute, Attribute> &paramNameToConcrete) {
  auto fieldType = getTemplateFeltType(templateOp, paramNameToConcrete);
  if (failed(fieldType)) {
    return failure();
  }
  LLVM_DEBUG(
      llvm::dbgs() << "[evaluateTemplateExprs] before: " << debug::toStringList(paramNameToConcrete)
                   << '\n'
  );
  for (TemplateExprOp exprOp : templateOp.getConstOps<TemplateExprOp>()) {
    auto result = evaluateExpr(exprOp, paramNameToConcrete, *fieldType);
    if (failed(result)) {
      return failure();
    }
    if (result->has_value()) {
      auto exprNameAttr = FlatSymbolRefAttr::get(exprOp.getSymNameAttr());
      paramNameToConcrete.try_emplace(exprNameAttr, **result);
      LLVM_DEBUG(
          llvm::dbgs() << "[evaluateTemplateExprs] expr @" << exprOp.getSymName()
                       << " evaluated to " << **result << '\n'
      );
    }
  }
  LLVM_DEBUG(
      llvm::dbgs() << "[evaluateTemplateExprs] after: " << debug::toStringList(paramNameToConcrete)
                   << '\n'
  );
  return success();
}

/// Return an unambiguous callee-side binding; absent and unresolved entries have no value.
std::optional<Attribute>
inferUnifiedParam(const UnificationMap &unifyResult, SymbolRefAttr paramName) {
  auto it = unifyResult.find({paramName, Side::RHS});
  return (it == unifyResult.end() || !it->second) ? std::nullopt : std::make_optional(it->second);
}

LogicalResult substituteStructBody(
    StructDefOp newStruct, StructType typeAtDef,
    const DenseMap<Attribute, Attribute> &paramNameToConcrete, SmallVector<Diagnostic> &diagnostics,
    TemplateOp sourceTemplate
) {
  auto fieldType = getTemplateFeltType(sourceTemplate, paramNameToConcrete);
  if (failed(fieldType)) {
    return failure();
  }
  specializeFeltTypes(newStruct, *fieldType);
  MLIRContext *ctx = newStruct.getContext();
  MappedTypeConverter tyConv(typeAtDef, newStruct.getType(), paramNameToConcrete, *fieldType);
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
    SmallVector<Diagnostic> &delayedDiagnostics, TemplateOp sourceTemplate
) {
  auto fieldType = getTemplateFeltType(sourceTemplate, paramNameToConcrete);
  if (failed(fieldType)) {
    return failure();
  }
  specializeFeltTypes(newFunc, *fieldType);
  MLIRContext *ctx = newFunc.getContext();
  TemplateTypeConverter tyConv(paramNameToConcrete, *fieldType);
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
    SmallVector<Diagnostic> &delayedDiagnostics, TemplateOp sourceTemplate
) {
  auto fieldType = getTemplateFeltType(sourceTemplate, paramNameToConcrete);
  if (failed(fieldType)) {
    return failure();
  }
  specializeFeltTypes(expr, *fieldType);
  MLIRContext *ctx = expr.getContext();
  TemplateTypeConverter tyConv(paramNameToConcrete, *fieldType);
  ConversionTarget target = newConverterDefinedTarget<YieldOp>(tyConv, ctx);
  target.addDynamicallyLegalOp<ConstReadOp>([&tyConv](ConstReadOp op) {
    return !tyConv.containsParam(op.getConstNameAttr()) && defaultLegalityCheck(tyConv, op);
  });
  RewritePatternSet patterns = newGeneralRewritePatternSet<YieldOp>(tyConv, ctx, target);
  patterns.add<ClonedBodyConstReadOpPattern>(tyConv, ctx, tyConv.getParamMap(), delayedDiagnostics);
  return applyFullConversion(expr, target, std::move(patterns));
}

} // namespace llzk::polymorphic::detail
