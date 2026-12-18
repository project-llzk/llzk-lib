//===-- TemplateInstantiation.h ---------------------------------*- C++ -*-===//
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

#pragma once

#include "llzk/Dialect/Felt/IR/Types.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/Polymorphic/IR/Ops.h"
#include "llzk/Dialect/Struct/IR/Ops.h"
#include "llzk/Util/TypeHelper.h"

#include <mlir/IR/Diagnostics.h>
#include <mlir/Transforms/DialectConversion.h>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallVector.h>

#include <optional>

namespace llzk::polymorphic::detail {

/// Infer the field supplied to fieldless felt parameters. All such parameters
/// share the fieldless type, so conflicting concrete fields cannot specialize it.
mlir::FailureOr<felt::FeltType> getTemplateFeltType(
    TemplateOp source, const llvm::DenseMap<mlir::Attribute, mlir::Attribute> &bindings
);

/// Refine every fieldless felt type in a clone, including nested attributes,
/// function signatures and region arguments. Explicitly fielded types are preserved.
void specializeFeltTypes(mlir::Operation *clone, felt::FeltType fieldType);

/// Resolve the concrete field supplied by explicit call arguments in the target
/// signature before template inference. Other type-variable substitutions remain deferred.
mlir::FailureOr<mlir::FunctionType>
getTemplateCallType(function::CallOp call, function::FuncDefOp target);

/// Substitute known template bindings in function types and inference candidates.
/// Unbound parameters are preserved for partial instantiation. This converter owns
/// its bindings and flattens array element types that become arrays themselves.
class TemplateTypeConverter : public mlir::TypeConverter {
  llvm::DenseMap<mlir::Attribute, mlir::Attribute> paramNameToValue;
  mlir::Attribute convertIfPossible(mlir::Attribute attr) const;

public:
  explicit TemplateTypeConverter(
      llvm::DenseMap<mlir::Attribute, mlir::Attribute> bindings, felt::FeltType fieldType = {}
  );

  /// Substitute a bound attribute or the type contained in a TypeAttr.
  mlir::Attribute convertAttr(mlir::Attribute attr) const;

  /// Return whether the parameter has a supplied binding.
  bool containsParam(mlir::Attribute name) const { return paramNameToValue.contains(name); }

  /// Return the bindings used by body substitution patterns.
  const llvm::DenseMap<mlir::Attribute, mlir::Attribute> &getParamMap() const {
    return paramNameToValue;
  }
};

/// Re-spell struct types nested in \p templateParams for \p destinationRoot, resolving
/// their current names from \p lookupFrom. Numeric and other value parameters are
/// preserved. A null list becomes an empty list. Reports inaccessible type
/// parameters and unsupported includes at \p requestSite, where instantiation was
/// requested, so moving bindings does not move their diagnostics into a clone.
mlir::FailureOr<mlir::ArrayAttr> rebaseTemplateParams(
    mlir::SymbolTableCollection &tables, mlir::ArrayAttr templateParams,
    mlir::Operation *lookupFrom, mlir::ModuleOp destinationRoot, mlir::Operation *requestSite
);

/// Materialize a binding with the resolved read type for evaluation or cloning.
/// Unknown bindings remain unknown. Fieldless felt literals can acquire the read type
/// when its field is known; fielded bindings require an exact type match.
/// Integer-to-i1 reads require zero or one; integer-to-felt reads reduce values
/// with a known modulus and reject negative values without one.
mlir::FailureOr<mlir::Attribute>
resolveConstReadBinding(ConstReadOp read, mlir::Attribute binding, mlir::Type readType);

/// Materialize a template value as a constant of the requested type, or return null
/// when no supported constant operation can represent it. Callers diagnose lossy
/// conversions, including nonzero integers interpreted as booleans.
mlir::Value materializeTemplateConstant(
    mlir::OpBuilder &builder, mlir::Location loc, mlir::Type resultType, mlir::Attribute value
);

/// Report diagnostics emitted while substituting a clone, preserving notes and
/// moving notes with unknown locations to the instantiation site.
void reportDelayedDiagnostics(
    mlir::Operation *site, llvm::SmallVector<mlir::Diagnostic> &&diagnostics
);

/// Rewrite callees rooted at type parameters and substitute known bindings in
/// explicit call arguments. Other callees and unresolved arguments are preserved.
void convertCalleesInPlace(
    mlir::Operation *op, const llvm::DenseMap<mlir::Attribute, mlir::Attribute> &paramNameToValue
);

/// Add foldable template-expression results to bindings in declaration order.
/// Evaluation folds a disposable expression clone, preserving the shared template body.
/// Expressions with unresolved operands are skipped to allow partial instantiation.
mlir::LogicalResult evaluateTemplateExprs(
    TemplateOp templateOp, llvm::DenseMap<mlir::Attribute, mlir::Attribute> &paramNameToConcrete
);

/// Return an unambiguous callee-side binding; absent and unresolved entries have no value.
std::optional<mlir::Attribute>
inferUnifiedParam(const UnificationMap &unifyResult, mlir::SymbolRefAttr paramName);

/// Substitute bindings and self-type references in an already inserted struct clone.
/// Append materialization warnings for the caller to report at each instantiation site.
/// Does not clone, insert symbols, infer parameters, inline calls or unroll loops.
mlir::LogicalResult substituteStructBody(
    component::StructDefOp newStruct, component::StructType typeAtDef,
    const llvm::DenseMap<mlir::Attribute, mlir::Attribute> &paramNameToConcrete,
    llvm::SmallVector<mlir::Diagnostic> &diagnostics, TemplateOp sourceTemplate
);

/// Substitute bindings in a function clone, including constants and array accesses.
/// Append materialization warnings without reporting them. The caller must report
/// them and verify nested call targets after applying its own symbol rewrites.
/// Does not clone, insert symbols, infer parameters, inline calls or unroll loops.
mlir::LogicalResult substituteFunctionBody(
    function::FuncDefOp newFunc,
    const llvm::DenseMap<mlir::Attribute, mlir::Attribute> &paramNameToConcrete,
    llvm::SmallVector<mlir::Diagnostic> &delayedDiagnostics, TemplateOp sourceTemplate
);

/// Substitute bindings in a copied template expression, including constant reads and dependent
/// operation types and attributes. Append materialization warnings for the caller to report at
/// the instantiation site. The caller owns insertion and erasing the clone on failure.
mlir::LogicalResult substituteTemplateExprBody(
    TemplateExprOp expr,
    const llvm::DenseMap<mlir::Attribute, mlir::Attribute> &paramNameToConcrete,
    llvm::SmallVector<mlir::Diagnostic> &delayedDiagnostics, TemplateOp sourceTemplate
);

} // namespace llzk::polymorphic::detail
