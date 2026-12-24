//===-- Ops.cpp - Operation implementations ---------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "llzk/Dialect/Function/IR/Ops.h"

#include "llzk/Dialect/Global/IR/Ops.h"
#include "llzk/Dialect/Polymorphic/IR/Ops.h"
#include "llzk/Dialect/Polymorphic/IR/Types.h"
#include "llzk/Dialect/Shared/OpHelpers.h"
#include "llzk/Dialect/Struct/IR/Ops.h"
#include "llzk/Dialect/Verif/IR/Ops.h"
#include "llzk/Util/SymbolHelper.h"
#include "llzk/Util/SymbolTableLLZK.h"

// Include TableGen'd declarations
#include "llzk/Dialect/Polymorphic/IR/OpInterfaces.cpp.inc"

// TableGen'd implementation files
#define GET_OP_CLASSES
#include "llzk/Dialect/Polymorphic/IR/Ops.cpp.inc"

using namespace mlir;
using namespace llzk::component;
using namespace llzk::verif;

namespace llzk::polymorphic {

bool isInTemplate(Operation *op) { return getParentOfType<TemplateOp>(op); }

FailureOr<TemplateOp> verifyInTemplate(Operation *op) {
  if (TemplateOp res = getParentOfType<TemplateOp>(op)) {
    return res;
  }
  return op->emitOpError() << "only valid within a '" << TemplateOp::getOperationName()
                           << "' ancestor";
}

/// Verify optional transform-carried field and name metadata.
///
/// The pattern is generic discardable metadata, so this owner boundary is the one place that
/// prevents malformed cardinality or element types from reaching refinement passes.
LogicalResult TemplateOp::verify() {
  if (Attribute rawType = (*this)->getDiscardableAttr(TEMPLATE_FELT_TYPE_ATTR)) {
    auto type = llvm::dyn_cast<TypeAttr>(rawType);
    auto feltType = type ? llvm::dyn_cast<felt::FeltType>(type.getValue()) : felt::FeltType();
    if (!feltType || !feltType.hasField()) {
      return emitOpError() << "expected '" << TEMPLATE_FELT_TYPE_ATTR
                           << "' to be a TypeAttr containing a fielded felt type";
    }
  }
  Attribute rawPattern = (*this)->getDiscardableAttr(TEMPLATE_NAME_PATTERN_ATTR);
  if (!rawPattern) {
    return success();
  }

  auto pattern = llvm::dyn_cast<ArrayAttr>(rawPattern);
  if (!pattern) {
    return emitOpError() << "expected '" << TEMPLATE_NAME_PATTERN_ATTR << "' to be an ArrayAttr";
  }

  size_t parameterCount = numConstOps<TemplateParamOp>();
  size_t expectedChunkCount = parameterCount + 1;
  if (pattern.size() != expectedChunkCount) {
    return emitOpError() << "expected '" << TEMPLATE_NAME_PATTERN_ATTR << "' to contain "
                         << expectedChunkCount << " literal chunk(s) for " << parameterCount
                         << " template parameter(s), but found " << pattern.size();
  }
  for (size_t index = 0; index < pattern.size(); ++index) {
    if (!llvm::isa<StringAttr>(pattern[index])) {
      return emitOpError() << "expected '" << TEMPLATE_NAME_PATTERN_ATTR << "' element " << index
                           << " to be a StringAttr";
    }
  }
  return success();
}

//===------------------------------------------------------------------===//
// TemplateParamOp
//===------------------------------------------------------------------===//

namespace {

LogicalResult checkForNameConflict(SymbolTableCollection &tables, SymbolOpInterface op) {
  // Ensure parameter name does not conflict with an existing top-level symbol
  // because that would cause an ambiguity in symbol resolution within structs.
  auto res = lookupTopLevelSymbol(tables, FlatSymbolRefAttr::get(op.getNameAttr()), op, false);
  if (succeeded(res)) {
    return op.emitOpError()
        .append("name conflicts with an existing symbol")
        .attachNote(res->get()->getLoc())
        .append("symbol already defined here");
  }
  return success();
}

} // namespace

LogicalResult TemplateParamOp::verifySymbolUses(SymbolTableCollection &symbolTables) {
  auto typeVar = llvm::dyn_cast_if_present<TypeVarType>(getTypeOpt().value_or(Type()));
  if (typeVar && typeVar.getRefName() != getSymName()) {
    auto expected = TypeVarType::get(FlatSymbolRefAttr::get(getSymNameAttr()));
    return emitOpError() << "type-variable restriction must be " << expected << ", but got "
                         << typeVar;
  }
  return checkForNameConflict(symbolTables, *this);
}

//===------------------------------------------------------------------===//
// TemplateExprOp
//===------------------------------------------------------------------===//

LogicalResult TemplateExprOp::verifySymbolUses(SymbolTableCollection &symbolTables) {
  if (failed(checkForNameConflict(symbolTables, *this))) {
    return failure(); // checkForNameConflict() already emits a sufficient error message
  }
  // Ensure no symbol used within the initializer region is defined via a `TemplateExprOp`.
  // This prevents cyclic definitions of `TemplateExprOp`. Searches all symbol uses within
  // this op and also within any nested symbol tables.
  Operation *thisOp = this->getOperation();
  TemplateOp parentTemplate = getParentOfType<TemplateOp>(thisOp);
  assert(parentTemplate && "per ODS");
  LogicalResult errorState = success();
  auto checkUses = [this, &parentTemplate, &errorState](Operation *symTableOp, bool) {
    if (auto uses = llzk::getSymbolUses(symTableOp)) {
      for (SymbolTable::SymbolUse use : uses.value()) {
        // Only need to check flat refs since `TemplateExprOp` refs must be flat
        auto usedSym = llvm::dyn_cast<FlatSymbolRefAttr>(use.getSymbolRef());
        if (usedSym && parentTemplate.hasConstNamed<TemplateExprOp>(usedSym)) {
          InFlightDiagnostic diag = this->emitOpError().append(
              "initialization cannot use a symbol defined by another `",
              TemplateExprOp::getOperationName(), "` within this template"
          );
          diag.attachNote(use.getUser()->getLoc()).append("symbol ", usedSym, " used here");
          auto def = parentTemplate.getConstNamed<TemplateExprOp>(usedSym);
          diag.attachNote(def.getLoc()).append("defined here");
          errorState = diag; // transformation to LogicalResult reports the error
          return;
        }
      }
    }
  };
  checkUses(thisOp, true);
  if (succeeded(errorState)) {
    SymbolTable::walkSymbolTables(thisOp, /*allSymUsesVisible=*/true, checkUses);
  }
  return errorState;
}

LogicalResult TemplateExprOp::verifyRegions() {
  Region &region = getInitializerRegion();
  if (!region.hasOneBlock()) {
    return emitOpError("expected initializer region with a single block");
  }
  Block &block = region.back();
  if (!llvm::isa<YieldOp>(block.getTerminator())) {
    return emitOpError("expected initializer region to end with a '")
           << YieldOp::getOperationName() << '\'';
  }
  // Check or ops with side-effects that are not allowed within `poly.expr`.
  std::optional<InFlightDiagnostic> illegalOpDiagnostic;
  auto walkRes = block.walk([&illegalOpDiagnostic](Operation *p) {
    auto emitIllegalOpError = [&illegalOpDiagnostic, p](const Twine &description) {
      illegalOpDiagnostic.emplace(
          p->emitOpError() << description << " is not allowed within a `"
                           << TemplateExprOp::getOperationName() << "` initializer"
      );
    };
    // Note: If memory-effect traits are added to call ops in the future,
    // this check should be updated to check for those traits as well.
    if (llvm::isa<function::CallOp>(p)) {
      emitIllegalOpError(Twine("'") + p->getName().getStringRef() + "' op");
      return WalkResult::interrupt();
    }
    if (llvm::isa<global::GlobalRefOpInterface>(p) && !isMemoryEffectFree(p)) {
      if (llvm::isa<global::GlobalReadOp>(p)) {
        emitIllegalOpError(
            Twine("'") + global::GlobalReadOp::getOperationName() + "' op without `const`"
        );
      } else {
        emitIllegalOpError(Twine("'") + p->getName().getStringRef() + "' op");
      }
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (walkRes.wasInterrupted()) {
    assert(illegalOpDiagnostic); // set in the walk above
    illegalOpDiagnostic->report();
    return failure();
  }
  return success();
}

Type TemplateExprOp::getType() {
  std::optional<Type> type = getTypeOpt();
  assert(type && "per `verifyRegions()`");
  return *type;
}

std::optional<Type> TemplateExprOp::getTypeOpt() {
  // A symbol user may be verified before this expression's initializer region is verified.
  Region &region = getInitializerRegion();
  if (!region.hasOneBlock() || region.front().empty()) {
    return std::nullopt;
  }
  auto yieldOp = llvm::dyn_cast<YieldOp>(region.front().back());
  if (!yieldOp || yieldOp->getNumOperands() != 1) {
    return std::nullopt;
  }
  return yieldOp.getVal().getType();
}

//===------------------------------------------------------------------===//
// ConstReadOp
//===------------------------------------------------------------------===//

LogicalResult ConstReadOp::verifySymbolUses(SymbolTableCollection &symbolTables) {
  FailureOr<TemplateOp> getParentRes = getConstResolutionTemplate(symbolTables, *this);
  if (failed(getParentRes)) {
    return failure(); // getConstResolutionTemplate() failure cases emit a sufficient error message
  }
  if (!*getParentRes) {
    return this->emitOpError() << "only valid within a '" << TemplateOp::getOperationName()
                               << "' ancestor or '" << ContractOp::getOperationName()
                               << "' that targets an operation with a '"
                               << TemplateOp::getOperationName() << "' ancestor";
  }
  // Ensure the named constant is a parameter of the parent struct
  FlatSymbolRefAttr name = this->getConstNameAttr();
  auto bindingOp = getParentRes->getConstNamed<TemplateSymbolBindingOpInterface>(name);
  if (!bindingOp) {
    return this->emitOpError()
        .append("references unknown symbol \"", name, '"')
        .attachNote(getParentRes->getLoc())
        .append("must reference a param or expr of this template");
  }
  // Ensure the type of the constant read matches the type of the referenced parameter (if any).
  if (std::optional<Type> paramType = bindingOp.getTypeOpt()) {
    if (llvm::isa<TypeVarType>(*paramType)) {
      return this->emitOpError().append(
          "cannot target \"", name, "\" because it is a type variable"
      );
    }
    if (this->getType() != *paramType) {
      return this->emitOpError().append(
          "type ", this->getType(), " does not match constant param type ", *paramType
      );
    }
  }

  // Ensure any SymbolRef used in the type are valid
  return verifyTypeResolution(symbolTables, *this, getType());
}

//===------------------------------------------------------------------===//
// ApplyMapOp
//===------------------------------------------------------------------===//

LogicalResult ApplyMapOp::verify() {
  // Check input and output dimensions match.
  AffineMap map = getMap();

  // Verify that the map only produces one result.
  if (map.getNumResults() != 1) {
    return emitOpError("must produce exactly one value");
  }

  // Verify that operand count matches affine map dimension and symbol count.
  unsigned mapDims = map.getNumDims();
  if (getNumOperands() != mapDims + map.getNumSymbols()) {
    return emitOpError("operand count must equal affine map dimension+symbol count");
  } else if (mapDims != getNumDimsAttr().getInt()) {
    return emitOpError("dimension operand count must equal affine map dimension count");
  }

  return success();
}

OpFoldResult ApplyMapOp::fold(FoldAdaptor adaptor) {
  SmallVector<Attribute> operands;
  operands.reserve(adaptor.getMapOperands().size());
  for (Attribute attr : adaptor.getMapOperands()) {
    if (!attr) {
      return {};
    }
    operands.push_back(attr);
  }

  SmallVector<Attribute> result;
  bool hasPoison = false;
  auto folded = getMap().constantFold(operands, result, &hasPoison);
  if (failed(folded) || hasPoison || result.size() != 1) {
    return {};
  }
  return result.front();
}

//===------------------------------------------------------------------===//
// UnifiableCastOp
//===------------------------------------------------------------------===//

LogicalResult UnifiableCastOp::verify() {
  if (!typesUnify(getInput().getType(), getResult().getType())) {
    return emitOpError() << "input type " << getInput().getType() << " and output type "
                         << getResult().getType() << " are not unifiable";
  }

  return success();
}

} // namespace llzk::polymorphic
