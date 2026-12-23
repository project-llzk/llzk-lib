//===-- LLZKInferDeterminismAttributePass.cpp --------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file provides the `-infer-determinism-attribute` pass.
///
//===----------------------------------------------------------------------===//

#include "llzk/Analysis/AnalysisUtil.h"
#include "llzk/Analysis/CallGraph.h"
#include "llzk/Analysis/CallGraphAnalyses.h"
#include "llzk/Analysis/MemberOverwriteAnalysis.h"
#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Function/IR/Attrs.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/Global/IR/Ops.h"
#include "llzk/Dialect/LLZK/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Dialect/RAM/IR/Ops.h"
#include "llzk/Dialect/Struct/IR/Ops.h"
#include "llzk/Transforms/LLZKTransformationPasses.h"

#include <mlir/Analysis/DataFlowFramework.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/Attributes.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/IR/Value.h>
#include <mlir/Interfaces/CallInterfaces.h>
#include <mlir/Interfaces/ControlFlowInterfaces.h>
#include <mlir/Support/WalkResult.h>

#include <llvm/ADT/SCCIterator.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/StringRef.h>

namespace llzk {
#define GEN_PASS_DEF_INFERDETERMINISMATTRIBUTEPASS
#include "llzk/Transforms/LLZKTransformationPasses.h.inc"
} // namespace llzk

using namespace llzk;
namespace {

bool isInitialized(
    component::MemberReadOp read, mlir::DataFlowSolver &solver, mlir::SymbolTableCollection &tables
) {
  auto memberDef = read.getMemberDefOp(tables);
  const auto *state = solver.lookupState<WriteLattice>(solver.getProgramPointBefore(read));

  // Conservatively reject a column read because it might be a different offset than what was
  // written?
  return succeeded(memberDef) && !memberDef->get().getColumn() && state &&
         state->checkWritten(read.getComponent(), memberDef->get());
}

bool isInitialized(pod::ReadPodOp read, mlir::DataFlowSolver &solver) {
  const auto *state = solver.lookupState<WriteLattice>(solver.getProgramPointBefore(read));
  return state && state->checkWritten(read.getPodRef(), read.getRecordName());
}

bool isInitialized(array::ReadArrayOp read, mlir::DataFlowSolver &solver) {
  const auto *state = solver.lookupState<WriteLattice>(solver.getProgramPointBefore(read));
  return state && state->checkWritten(read.getArrRef(), read.getIndices());
}

bool isLocalRead(component::MemberReadOp read) {
  auto component = read.getComponent();
  if (auto nestedRead = component.getDefiningOp<component::MemberReadOp>()) {
    return isLocalRead(nestedRead);
  }
  if (component.getDefiningOp<component::CreateStructOp>()) {
    return true;
  }
  return false;
}

/// Control flow can forward mutable storage under a new SSA name. The write
/// lattice tracks exact SSA values and cannot invalidate all aliases on mutation.
bool forwardsAggregateStorage(mlir::Operation *op) {
  auto isAggregate = [](mlir::Type type) {
    return isa<array::ArrayType, pod::PodType, component::StructType>(type);
  };
  if (isa<mlir::arith::SelectOp>(op)) {
    return isAggregate(op->getResult(0).getType());
  }
  if (!isa<mlir::RegionBranchOpInterface, mlir::BranchOpInterface>(op)) {
    return false;
  }
  // Loop-carried storage can enter a region even when the final result is scalar.
  if (llvm::any_of(op->getOperandTypes(), isAggregate) ||
      llvm::any_of(op->getResultTypes(), isAggregate)) {
    return true;
  }
  for (auto &region : op->getRegions()) {
    for (auto &block : region) {
      if (llvm::any_of(block.getArgumentTypes(), isAggregate)) {
        return true;
      }
    }
  }
  return false;
}

bool isNondeterministicOp(
    mlir::Operation *op, llvm::function_ref<void(llvm::StringRef)> reporter,
    mlir::DataFlowSolver &solver, mlir::SymbolTableCollection &tables
) {
  if (forwardsAggregateStorage(op)) {
    reporter("control flow may alias mutable aggregate storage");
    return true;
  }
  if (auto nondet = dyn_cast<NonDetOp>(op)) {
    reporter("nondeterministic op");
    return true;
  }
  if (auto globalRead = dyn_cast<global::GlobalReadOp>(op);
      globalRead && !globalRead.isConstant()) {
    reporter("non-constant global read");
    return true;
  }
  if (auto structRead = dyn_cast<component::MemberReadOp>(op)) {
    if (!isLocalRead(structRead)) {
      reporter("non-self struct member read");
      return true;
    }
    if (!isInitialized(structRead, solver, tables)) {
      reporter("uninitialized struct member read");
      return true;
    }
  }
  if (auto podRead = dyn_cast<pod::ReadPodOp>(op)) {
    if (!isInitialized(podRead, solver)) {
      reporter("uninitialized POD record read");
      return true;
    }
  }
  if (auto arrRead = dyn_cast<array::ReadArrayOp>(op)) {
    if (!isInitialized(arrRead, solver)) {
      reporter("possible uninitialized array element read");
      return true;
    }
  }
  if (auto ret = dyn_cast<function::ReturnOp>(op)) {
    const auto *state = solver.lookupState<WriteLattice>(solver.getProgramPointAfter(ret));
    for (auto value : ret.getOperands()) {
      if (!state || !state->checkAllWritten(value)) {
        reporter("return of a possibly uninitialized value");
        return true;
      }
    }
  }
  if (isa<llzk::ram::LoadOp>(op)) {
    reporter("RAM load");
    return true;
  }
  if (auto callOp = dyn_cast<function::CallOp>(op)) {
    // Callee components have already been processed.
    auto target = callOp.getCalleeTarget(tables);
    if (succeeded(target) && !target->get().hasDeterministicAttr()) {
      reporter("call to nondeterministic function");
      return true;
    }
    if (failed(target)) {
      reporter("call to unresolved function");
      return true;
    }
  }
  if (auto callOp = dyn_cast<mlir::func::CallOp>(op)) {
    // Non-LLZK functions can't be annotated deterministic, so we have to give up here. This can
    // be improved by another pass inlining the function body first, if necessary
    reporter("call to non-LLZK function");
    return true;
  }

  return false;
}

/// Infer function determinism attributes and remove invalid annotations.
class PassImpl : public llzk::impl::InferDeterminismAttributePassBase<PassImpl> {
  using Base = InferDeterminismAttributePassBase<PassImpl>;
  using Base::Base;

  void processCallable(
      mlir::CallableOpInterface funcDef, mlir::DataFlowSolver &solver,
      mlir::SymbolTableCollection &tables
  ) {
    bool hasAttr = funcDef->hasAttr(function::DeterministicAttr::name);
    bool shouldHaveAttr = !funcDef
                               .walk([&hasAttr, &funcDef, &solver, &tables](mlir::Operation *op) {
      auto reportBadAttr = [&hasAttr, op, funcDef](llvm::StringRef reason) {
        if (!hasAttr) {
          return;
        }
        funcDef->emitWarning(
                   "removing " + function::DeterministicAttr::name +
                   " applied to non-deterministic function"
        )
                .attachNote(op->getLoc())
            << reason;
        funcDef->removeAttr(function::DeterministicAttr::name);
      };
      if (isNondeterministicOp(op, reportBadAttr, solver, tables)) {
        return mlir::WalkResult::interrupt();
      }
      return mlir::WalkResult::advance();
    }).wasInterrupted();

    if (shouldHaveAttr) {
      funcDef->setAttr(
          function::DeterministicAttr::name, mlir::UnitAttr::get(funcDef.getContext())
      );
    }
  }

  void runOnOperation() override {
    mlir::DataFlowSolver solver;
    llzk::dataflow::loadRequiredAnalyses(solver);

    solver.load<MemberWriteAnalysis>();
    if (failed(solver.initializeAndRun(getOperation()))) {
      return signalPassFailure();
    }

    mlir::SymbolTableCollection tables;

    auto &cga = getAnalysis<CallGraphAnalysis>();
    const CallGraph *callGraph = &cga.getCallGraph();

    // Visit callees before callers
    for (auto scc = llvm::scc_begin(callGraph); !scc.isAtEnd(); ++scc) {
      bool recursive = scc.hasCycle();
      for (const auto *node : *scc) {
        if (node->isExternal()) {
          continue;
        }
        auto callable = node->getCalledFunction();
        auto funcDef = mlir::dyn_cast<function::FuncDefOp>(callable.getOperation());
        if (!funcDef) {
          // If its not an LLZK function we can't annotate it anyway, so skip
          continue;
        }
        if (recursive) {
          // Conservatively remove the deterministic attr from any mutually recursive function
          if (funcDef->removeAttr(function::DeterministicAttr::name)) {
            funcDef.emitWarning(
                "removing " + function::DeterministicAttr::name + " from recursive function"
            );
          }
          continue;
        }
        processCallable(funcDef, solver, tables);
      }
    }
  }
};

} // namespace
