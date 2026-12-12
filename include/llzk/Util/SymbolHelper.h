//===-- SymbolHelper.h ------------------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#pragma once

#include "llzk/Util/SymbolLookup.h"
#include "llzk/Util/TypeHelper.h"

#include <mlir/IR/Diagnostics.h>
#include <mlir/Interfaces/CallInterfaces.h>

#include <llvm/ADT/STLFunctionalExtras.h>

#include <cassert>
#include <optional>
#include <ranges>

namespace llzk {

namespace component {
class StructType;
class StructDefOp;
class MemberDefOp;
} // namespace component

namespace function {
class FuncDefOp;
} // namespace function
namespace polymorphic {
class TemplateOp;
class TemplateParamOp;
} // namespace polymorphic

/// Refine fieldless felt types using concrete fields supplied to fieldless or
/// unrestricted template parameters. Symbol arguments are resolved at origin;
/// unresolved bindings preserve the type until instantiation. Conflicting fields
/// for the shared fieldless type are diagnosed without changing generic unification.
mlir::FailureOr<mlir::Type> refineTemplateFeltType(
    mlir::Type type, polymorphic::TemplateOp source, llvm::ArrayRef<mlir::Attribute> arguments,
    mlir::Operation *origin
);

/// Remove nested builtin modules whose body is empty, preserving the root module.
void eraseEmptyNestedModules(mlir::ModuleOp rootModule);

llvm::SmallVector<mlir::StringRef> getNames(mlir::SymbolRefAttr ref);
llvm::SmallVector<mlir::FlatSymbolRefAttr> getPieces(mlir::SymbolRefAttr ref);

/// Construct a FlatSymbolRefAttr with the given content.
inline mlir::FlatSymbolRefAttr
getFlatSymbolRefAttr(mlir::MLIRContext *context, const mlir::Twine &twine) {
  return mlir::FlatSymbolRefAttr::get(mlir::StringAttr::get(context, twine));
}

/// Build a SymbolRefAttr that prepends `tail` with `root`, i.e., `root::tail`.
inline mlir::SymbolRefAttr asSymbolRefAttr(mlir::StringAttr root, mlir::SymbolRefAttr tail) {
  return mlir::SymbolRefAttr::get(root, getPieces(tail));
}

/// Build a SymbolRefAttr from the list of pieces.
inline mlir::SymbolRefAttr asSymbolRefAttr(llvm::ArrayRef<mlir::FlatSymbolRefAttr> path) {
  return mlir::SymbolRefAttr::get(path.front().getAttr(), path.drop_front());
}

/// Build a SymbolRefAttr from the list of pieces.
inline mlir::SymbolRefAttr asSymbolRefAttr(const std::vector<mlir::FlatSymbolRefAttr> &path) {
  return asSymbolRefAttr(llvm::ArrayRef<mlir::FlatSymbolRefAttr>(path));
}

/// Return SymbolRefAttr like the one given but with the root/head element removed.
inline mlir::SymbolRefAttr getTailAsSymbolRefAttr(mlir::SymbolRefAttr symbol) {
  return asSymbolRefAttr(symbol.getNestedReferences());
}

/// Return SymbolRefAttr like the one given but with the leaf/final element removed.
inline mlir::SymbolRefAttr getPrefixAsSymbolRefAttr(mlir::SymbolRefAttr symbol) {
  return mlir::SymbolRefAttr::get(
      symbol.getRootReference(), symbol.getNestedReferences().drop_back()
  );
}

/// Return SymbolRefAttr like the one given but with the leaf (final) element replaced.
mlir::SymbolRefAttr replaceLeaf(mlir::SymbolRefAttr orig, mlir::FlatSymbolRefAttr newLeaf);
inline mlir::SymbolRefAttr replaceLeaf(mlir::SymbolRefAttr orig, mlir::StringAttr newLeaf) {
  return replaceLeaf(orig, mlir::FlatSymbolRefAttr::get(newLeaf));
}
inline mlir::SymbolRefAttr replaceLeaf(mlir::SymbolRefAttr orig, const mlir::Twine &newLeaf) {
  return replaceLeaf(orig, mlir::StringAttr::get(orig.getContext(), newLeaf));
}

/// Return SymbolRefAttr like the one given but with a new leaf (final) element added.
mlir::SymbolRefAttr appendLeaf(mlir::SymbolRefAttr orig, mlir::FlatSymbolRefAttr newLeaf);
inline mlir::SymbolRefAttr appendLeaf(mlir::SymbolRefAttr orig, mlir::StringAttr newLeaf) {
  return appendLeaf(orig, mlir::FlatSymbolRefAttr::get(newLeaf));
}
inline mlir::SymbolRefAttr appendLeaf(mlir::SymbolRefAttr orig, const mlir::Twine &newLeaf) {
  return appendLeaf(orig, mlir::StringAttr::get(orig.getContext(), newLeaf));
}

/// Return SymbolRefAttr like the one given but with the leaf (final) element appended with the
/// given suffix.
mlir::SymbolRefAttr appendLeafName(mlir::SymbolRefAttr orig, const mlir::Twine &newLeafSuffix);

/// @brief Starting at the Operation `from`, find the nearest ancestor ModuleOp marked with
/// LANG_ATTR_NAME from which symbol lookups are rooted.
mlir::FailureOr<mlir::ModuleOp> getRootModule(mlir::Operation *from);
mlir::FailureOr<mlir::SymbolRefAttr>
getPathFromRoot(mlir::SymbolOpInterface to, mlir::ModuleOp *foundRoot = nullptr);
mlir::FailureOr<mlir::SymbolRefAttr>
getPathFromRoot(component::StructDefOp &to, mlir::ModuleOp *foundRoot = nullptr);
mlir::FailureOr<mlir::SymbolRefAttr>
getPathFromRoot(component::MemberDefOp &to, mlir::ModuleOp *foundRoot = nullptr);
mlir::FailureOr<mlir::SymbolRefAttr>
getPathFromRoot(function::FuncDefOp &to, mlir::ModuleOp *foundRoot = nullptr);

/// Return \p symbol's path relative to the supplied \p ancestor module. The path
/// excludes \p ancestor's own name; nested symbol tables contribute their names,
/// including modules with the `LANG_ATTR_NAME` attribute. For LLZK type resolution,
/// \p ancestor must be the module with `LANG_ATTR_NAME` where lookup starts.
/// Fails if the symbol is not a strict
/// descendant or an intervening symbol table is unnamed. If supplied, \p emitError
/// creates the diagnostic's opening message at the caller's chosen location;
/// this helper appends the failure reason and notes identifying the symbol or
/// unnamed table and the supplied module. Without \p emitError, failure is silent.
mlir::FailureOr<mlir::SymbolRefAttr> getPathRelativeToAncestor(
    mlir::SymbolOpInterface symbol, mlir::ModuleOp ancestor,
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError = nullptr
);

/// Return the full name for this symbol from the root module, including any surrounding symbol
/// table names. If `requireParent` is false and the symbol is not nested in any operation, return
/// its flat symbol name directly.
inline mlir::SymbolRefAttr
getFullyQualifiedName(mlir::SymbolOpInterface symbol, bool requireParent = true) {
  if (!requireParent && symbol.getOperation()->getParentOp() == nullptr) {
    return mlir::SymbolRefAttr::get(symbol.getOperation());
  }
  mlir::FailureOr<mlir::SymbolRefAttr> res = getPathFromRoot(symbol);
  assert(mlir::succeeded(res));
  return res.value();
}

/// @brief With include statements, there may be root modules nested within
/// other root modules. This function resolves the topmost root module.
mlir::FailureOr<mlir::ModuleOp> getTopRootModule(mlir::Operation *from);
mlir::FailureOr<mlir::SymbolRefAttr>
getPathFromTopRoot(mlir::SymbolOpInterface to, mlir::ModuleOp *foundRoot = nullptr);
mlir::FailureOr<mlir::SymbolRefAttr>
getPathFromTopRoot(component::StructDefOp &to, mlir::ModuleOp *foundRoot = nullptr);
mlir::FailureOr<mlir::SymbolRefAttr>
getPathFromTopRoot(component::MemberDefOp &to, mlir::ModuleOp *foundRoot = nullptr);
mlir::FailureOr<mlir::SymbolRefAttr>
getPathFromTopRoot(function::FuncDefOp &to, mlir::ModuleOp *foundRoot = nullptr);

/// @brief Lookup the `StructType` of the main instance.
///
/// This is specified by a `TypeAttr` on the top-level module with the key `LLZK_MAIN_ATTR_NAME`
/// and is optional, in which case the result will be `success(nullptr)`.
mlir::FailureOr<llzk::component::StructType> getMainInstanceType(mlir::Operation *lookupFrom);

/// @brief Lookup the `StructDefOp` of the main instance.
///
/// This is specified by a `TypeAttr` on the top-level module with the key `LLZK_MAIN_ATTR_NAME`
/// and is optional, in which case the result will be `success(nullptr)`.
mlir::FailureOr<SymbolLookupResult<llzk::component::StructDefOp>>
getMainInstanceDef(mlir::SymbolTableCollection &symbolTable, mlir::Operation *lookupFrom);

/// Resolve symbolPath (MLIR syntax or a bare name), defaulting to llzk.main.
/// An absent default succeeds with a null result. Invalid paths or unresolved
/// explicit symbols emit diagnostics and fail.
mlir::FailureOr<SymbolLookupResult<component::StructDefOp>> getRootStructDef(
    mlir::SymbolTableCollection &tables, mlir::Operation *lookupFrom,
    mlir::StringRef symbolPath = {}
);

/// @brief Based on mlir::CallOpInterface::resolveCallable, but using LLZK lookup helpers
/// @tparam T the type of symbol being resolved (e.g., function::FuncDefOp)
/// @param symbolTable
/// @param call
/// @return the symbol or failure
template <typename T>
inline mlir::FailureOr<SymbolLookupResult<T>>
resolveCallable(mlir::SymbolTableCollection &symbolTable, mlir::CallOpInterface call) {
  mlir::CallInterfaceCallable callable = call.getCallableForCallee();
  if (auto symbolVal = llvm::dyn_cast<mlir::Value>(callable)) {
    return SymbolLookupResult<T>(symbolVal.getDefiningOp());
  }

  // If the callable isn't a value, lookup the symbol reference.
  // We first try to resolve in the nearest symbol table, as per the default
  // MLIR behavior. If the resulting operation is not found, we will then
  // use the LLZK lookup helpers.
  auto symbolRef = llvm::cast<mlir::SymbolRefAttr>(callable);
  mlir::Operation *op = symbolTable.lookupNearestSymbolFrom(call.getOperation(), symbolRef);

  if (op) {
    return SymbolLookupResult<T>(std::move(op));
  }
  // Otherwise, use the top-level lookup.
  return lookupTopLevelSymbol<T>(symbolTable, symbolRef, call.getOperation());
}

/// Resolve a callable without emitting a diagnostic for missing top-level symbols.
///
/// Use this when an unresolved call should make an analysis conservatively skip the call instead of
/// reporting a verifier-style symbol error.
template <typename T>
inline mlir::FailureOr<SymbolLookupResult<T>>
resolveCallableSilently(mlir::SymbolTableCollection &symbolTable, mlir::CallOpInterface call) {
  mlir::CallInterfaceCallable callable = call.getCallableForCallee();
  if (auto symbolVal = llvm::dyn_cast<mlir::Value>(callable)) {
    SymbolLookupResult<T> result(symbolVal.getDefiningOp());
    if (!result) {
      return mlir::failure();
    }
    return result;
  }

  auto symbolRef = llvm::cast<mlir::SymbolRefAttr>(callable);
  if (mlir::Operation *op = symbolTable.lookupNearestSymbolFrom(call.getOperation(), symbolRef)) {
    SymbolLookupResult<T> result(op);
    if (!result) {
      return mlir::failure();
    }
    return result;
  }
  return lookupTopLevelSymbol<T>(
      symbolTable, symbolRef, call.getOperation(), /*reportMissing=*/false
  );
}

template <typename T>
inline mlir::FailureOr<SymbolLookupResult<T>> resolveCallable(mlir::CallOpInterface call) {
  mlir::SymbolTableCollection symbolTable;
  return resolveCallable<T>(symbolTable, call);
}

/// Return the template scope that should be used to resolve flat constant
/// references from the given origin. For ops nested in a `verif.contract`
/// targeting a templated symbol, this is the target's template even when the
/// contract is physically nested elsewhere. Otherwise this is the nearest
/// physical `poly.template`, if any.
mlir::FailureOr<polymorphic::TemplateOp>
getConstResolutionTemplate(mlir::SymbolTableCollection &tables, mlir::Operation *origin);

/// Ensure that a SymbolRef template argument resolves to a binding in the enclosing template or
/// to a constant global.
mlir::LogicalResult verifyTemplateParamSymbol(
    mlir::SymbolTableCollection &tables, mlir::SymbolRefAttr symbol, mlir::Operation *origin
);

/// Verify one explicit template argument against its declared parameter restriction.
/// Symbol references are resolved in the context of `origin`; diagnostics are emitted on it.
mlir::LogicalResult verifyTemplateParamValueCompatibility(
    mlir::Operation *origin, mlir::Attribute value, polymorphic::TemplateParamOp targetParam
);

/// Verify each explicit template argument against the corresponding declared parameter restriction.
/// The argument list and parameter declarations must be non-empty and have equal length.
mlir::LogicalResult verifyTemplateParamValuesCompatibility(
    mlir::Operation *origin, mlir::ArrayAttr explicitParams,
    llvm::iterator_range<mlir::Region::op_iterator<polymorphic::TemplateParamOp>> targetParamDefs
);

/// Verify that each template parameter value provided in the `origin` op is consistent with
/// the value inferred for the target `TemplateParamOp` in the given `UnificationMap`. The
/// `UnificationMap` is expected to contain the unification results of this op against the
/// target function type signature.
///
/// Pre-condition assertions:
///   - `!isNullOrEmpty(getTemplateParamsAttr())`
///   - `getTemplateParamsAttr().size() == llvm::range_size(targetParamDefs)`
mlir::LogicalResult verifyTemplateParamsMatchInferred(
    mlir::Operation *origin, mlir::ArrayAttr explicitParams,
    llvm::iterator_range<mlir::Region::op_iterator<polymorphic::TemplateParamOp>> targetParamDefs,
    const UnificationMap &unifications
);

/// Ensure that the given symbol (that is used as a parameter of the given type) can be resolved.
/// If `requiredParamType` is provided, any resolved template symbol must have exactly that type.
mlir::LogicalResult verifyParamOfType(
    mlir::SymbolTableCollection &tables, mlir::SymbolRefAttr param, mlir::Type structOrArrayType,
    mlir::Operation *origin, std::optional<mlir::Type> requiredParamType = std::nullopt
);

/// Ensure that any symbols that appear within the given attributes (that are parameters of the
/// given type) can be resolved. If `requiredParamType` is provided, any resolved template symbols
/// must have exactly that type.
mlir::LogicalResult verifyParamsOfType(
    mlir::SymbolTableCollection &tables, mlir::ArrayRef<mlir::Attribute> tyParams,
    mlir::Type structOrArrayType, mlir::Operation *origin,
    std::optional<mlir::Type> requiredParamType = std::nullopt
);

/// Ensure that all symbols used within the type can be resolved.
mlir::FailureOr<component::StructDefOp> verifyStructTypeResolution(
    mlir::SymbolTableCollection &tables, component::StructType ty, mlir::Operation *origin
);

/// Ensure that all symbols used within the given Type instance can be resolved.
mlir::LogicalResult
verifyTypeResolution(mlir::SymbolTableCollection &tables, mlir::Operation *origin, mlir::Type type);

/// Ensure that all symbols used within all Type instances can be resolved.
template <std::ranges::input_range Range>
mlir::LogicalResult verifyTypeResolution(
    mlir::SymbolTableCollection &tables, mlir::Operation *origin, const Range &types
) {
  // Check all before returning to present all applicable type errors in one compilation.
  bool failed = false;
  for (const auto &t : types) {
    failed |= mlir::failed(verifyTypeResolution(tables, origin, t));
  }
  return mlir::LogicalResult::failure(failed);
}

} // namespace llzk
