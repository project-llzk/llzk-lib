//===-- AnalysisUtil.cpp - Data-flow analysis utils -------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "llzk/Analysis/AnalysisUtil.h"

#include "llzk/Dialect/Function/IR/Ops.h"

#include <mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h>
#include <mlir/Analysis/DataFlow/DeadCodeAnalysis.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlowOps.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/IR/Operation.h>

using namespace mlir;

using Executable = mlir::dataflow::Executable;

namespace llzk::dataflow {

void loadRequiredAnalyses(DataFlowSolver &solver) {
  solver.load<mlir::dataflow::SparseConstantPropagation>();
  solver.load<mlir::dataflow::DeadCodeAnalysis>();
}

LogicalResult loadAndRunRequiredAnalyses(DataFlowSolver &solver, Operation *op) {
  loadRequiredAnalyses(solver);
  return solver.initializeAndRun(op);
}

bool isOperationLive(DataFlowSolver &solver, Operation *op) {
  if (!op->getBlock()) {
    return true;
  }
  if (const auto *exec =
          solver.lookupState<Executable>(solver.getProgramPointBefore(op->getBlock()))) {
    return exec->isLive();
  }
  return true;
}

bool canTakeSuccessor(
    Operation *terminator, unsigned index, llvm::function_ref<IntegerAttr(Value)> getFoldedSelector
) {
  if (!llvm::isa<cf::CondBranchOp, cf::SwitchOp>(terminator)) {
    return true;
  }
  // The condition or switch flag is the first operand of both operations.
  auto selector = getFoldedSelector(terminator->getOperand(0));
  if (!selector) {
    return true;
  }
  if (llvm::isa<cf::CondBranchOp>(terminator)) {
    return index == (selector.getValue().isZero() ? 1u : 0u);
  }
  auto cases = llvm::cast<cf::SwitchOp>(terminator).getCaseValues();
  if (!cases) {
    return true;
  }
  auto values = cases->getValues<llvm::APInt>();
  // Successor zero is the default, followed by one successor per case.
  return index == 0 ? !llvm::is_contained(values, selector.getValue())
                    : values[index - 1] == selector.getValue();
}

bool isInMaybeSkippedScfRegion(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent != nullptr; parent = parent->getParentOp()) {
    if (llvm::isa<function::FuncDefOp>(parent)) {
      return false;
    }
    if (llvm::isa<
            scf::ForOp, scf::IfOp, scf::WhileOp, scf::IndexSwitchOp, scf::ParallelOp,
            scf::ForallOp>(parent)) {
      return true;
    }
  }
  return false;
}

Value getInitialWhileCondition(scf::WhileOp loop) {
  Value condition = loop.getConditionOp().getCondition();
  if (auto arg = dyn_cast<BlockArgument>(condition);
      arg && arg.getOwner() == loop.getBeforeBody()) {
    return loop.getInits()[arg.getArgNumber()];
  }
  return condition;
}

} // namespace llzk::dataflow
