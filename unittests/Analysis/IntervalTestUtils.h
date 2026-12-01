//===-- IntervalTestUtils.h - Interval analysis test utilities --*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#pragma once

#include "llzk/Analysis/AnalysisUtil.h"
#include "llzk/Analysis/ConstraintDependencyGraph.h"
#include "llzk/Analysis/IntervalAnalysis.h"

#include <mlir/Analysis/DataFlowFramework.h>

#include <llvm/ADT/SmallVector.h>

#include <functional>
#include <gtest/gtest.h>
#include <utility>

namespace llzk::test {

/// Settle liveness and storage identities before seeding interval visits in a test-defined order.
inline mlir::LogicalResult
initializeIntervalTestReferences(mlir::DataFlowSolver &solver, mlir::ModuleOp module) {
  dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  return solver.initializeAndRun(module);
}

/// Tests of storage invalidation disable use-def notifications during their manual visits.
enum class UseDefSubscriptions : std::uint8_t { Disabled, Enabled };

/// Build the operand and result lattices for one call to the analysis transfer function.
inline auto makeIntervalTestVisit(
    mlir::DataFlowSolver &solver, IntervalDataFlowAnalysis &analysis,
    UseDefSubscriptions subscriptions
) {
  return [&solver, &analysis, subscriptions](mlir::Operation *op) {
    llvm::SmallVector<const IntervalAnalysisLattice *> operands;
    llvm::SmallVector<IntervalAnalysisLattice *> results;
    for (mlir::Value value : op->getOperands()) {
      auto *lattice = solver.getOrCreateState<IntervalAnalysisLattice>(value);
      if (subscriptions == UseDefSubscriptions::Enabled) {
        lattice->useDefSubscribe(&analysis);
      }
      operands.push_back(lattice);
    }
    for (mlir::Value value : op->getResults()) {
      results.push_back(solver.getOrCreateState<IntervalAnalysisLattice>(value));
    }
    return analysis.visitOperation(op, operands, results);
  };
}

/// Run ordered test visits during solver initialization so lattice updates can propagate.
/// Only this driver is initialized; the solver then drains dependencies queued by the visits.
class IntervalTestInitialization : public mlir::DataFlowAnalysis {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(IntervalTestInitialization)

  /// Own the callback that establishes the test's initial visitation order.
  IntervalTestInitialization(mlir::DataFlowSolver &dataflowSolver, std::function<void()> callback)
      : DataFlowAnalysis(dataflowSolver), initializeCallback(std::move(callback)) {}

  /// Initialize only the ordered driver so later visits come from the solver's worklist.
  static mlir::LogicalResult
  run(mlir::DataFlowSolver &solver, mlir::ModuleOp module, std::function<void()> initialize) {
    auto *driver = solver.load<IntervalTestInitialization>(std::move(initialize));
    return solver.initializeAndRun(module, [driver](mlir::DataFlowAnalysis &candidate) {
      return &candidate == driver;
    });
  }

  /// Execute the callback while the solver is running, stopping on fatal test assertions.
  mlir::LogicalResult initialize(mlir::Operation *) override {
    initializeCallback();
    return mlir::success(!testing::Test::HasFatalFailure());
  }

  /// The driver creates no dependencies of its own.
  mlir::LogicalResult visit(mlir::ProgramPoint *) override { return mlir::success(); }

private:
  std::function<void()> initializeCallback;
};

} // namespace llzk::test
