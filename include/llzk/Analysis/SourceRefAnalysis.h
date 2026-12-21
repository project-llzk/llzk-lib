//===-- SourceRefAnalysis.h -------------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#pragma once

#include "llzk/Analysis/SourceRefLattice.h"
#include "llzk/Analysis/SparseAnalysis.h"

#include <mlir/Analysis/DataFlowFramework.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Interfaces/CallInterfaces.h>

#include <llvm/ADT/DenseMap.h>

namespace llzk {

/// Propagate source references through SSA values and across calls.
/// Aggregate operations track individual members and elements. Other operations
/// combine the references of their operands with any roots created by their results.
class SourceRefAnalysis : public dataflow::SparseForwardDataFlowAnalysis<SourceRefLattice> {
public:
  using Lattice = SourceRefLattice;
  using OperandValues = mlir::DenseMap<mlir::Value, const Lattice *>;
  using Base = dataflow::SparseForwardDataFlowAnalysis<Lattice>;
  using Base::SparseForwardDataFlowAnalysis;

  /// Diagnose opaque calls whose arguments contain shared component handles. Their unknown
  /// storage effects cannot be modeled, including when a handle is nested in an array or POD.
  /// Unresolved type variables are conservatively treated as possible component handles.
  /// Module analyses must validate input before running SourceRef dataflow.
  static mlir::LogicalResult validateInput(mlir::ModuleOp module);

  /// Return the existing lattice for `val`, or nullptr if the solver has no state for it.
  static const Lattice *getLattice(mlir::DataFlowSolver &solver, mlir::Value val);

  /// Return the solver's state for `val`, falling back to its default value if absent.
  static SourceRefLatticeValue getValueState(mlir::DataFlowSolver &solver, mlir::Value val);

  /// Resolve the destination of a member, POD, or array write from its operand states.
  /// Return failure if `op` is not a supported write.
  static mlir::FailureOr<SourceRefLatticeValue>
  getWriteTargetState(mlir::DataFlowSolver &solver, mlir::Operation *op);

  /// @brief Propagate `SourceRef` lattice values through an operation.
  ///
  /// Applies operation-specific reference propagation for aggregate accesses and constructions. For
  /// all other operations, each result receives the union of its operands' references, along with
  /// any root reference required for that result.
  ///
  /// @param op The operation whose results are being analyzed.
  /// @param operands The current lattice states of @p op's operands, in operand order.
  /// @param results The lattice states to update for @p op's results, in result order.
  mlir::LogicalResult visitOperation(
      mlir::Operation *op, mlir::ArrayRef<const Lattice *> operands,
      mlir::ArrayRef<Lattice *> results
  ) override;

  /// @brief Propagate references across a call treated as external.
  ///
  /// For a call with no definition, assigns each result a fresh root reference.
  /// For a defined callable, translates reference states returned by the callee
  /// into the caller's context using the argument lattice states. This is also
  /// used when interprocedural analysis deliberately treats a defined call as
  /// external.
  ///
  /// @param call The call operation being analyzed.
  /// @param argumentLattices The current lattice states of @p call's arguments, in argument order.
  /// @param resultLattices The lattice states to update for @p call's results, in result order.
  void visitExternalCall(
      mlir::CallOpInterface call, mlir::ArrayRef<const Lattice *> argumentLattices,
      mlir::ArrayRef<Lattice *> resultLattices
  ) override;

protected:
  void setToEntryState(Lattice *lattice) override;

  /// Combine operand references with each result's default references.
  static mlir::ChangeResult fallbackOpUpdate(
      mlir::Operation *op, const OperandValues &operandVals, mlir::ArrayRef<Lattice *> results
  );

  /// Select the element or subarray referenced by an array access.
  static SourceRefLatticeValue
  arraySubdivisionOpUpdate(array::ArrayAccessOpInterface op, const OperandValues &operandVals);

private:
  mlir::SymbolTableCollection tables;
};

} // namespace llzk
