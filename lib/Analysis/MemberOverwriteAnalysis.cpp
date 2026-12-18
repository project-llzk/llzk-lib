//===-- MemberOverwriteAnalysis.cpp -----------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "llzk/Analysis/MemberOverwriteAnalysis.h"

#include "llzk/Analysis/AnalysisUtil.h"
#include "llzk/Analysis/SourceRef.h"
#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Felt/IR/Ops.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Attrs.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Dialect/Shared/ConstantValue.h"
#include "llzk/Dialect/Struct/IR/Ops.h"

#include <mlir/Analysis/DataFlowFramework.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/BuiltinAttributes.h>

#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/Debug.h>
#include <llvm/Support/LogicalResult.h>

#define DEBUG_TYPE "member-overwrite-analysis"

using namespace mlir;
using namespace mlir::dataflow;

namespace llzk {
using namespace component;

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const WriteLattice &lat) {
  lat.memberMustWrites.print(os);
  return os;
}

ChangeResult WriteLattice::visit(MemberWriteOp write) {
  StructMember name {write.getComponent(), write.getMemberName()};

  bool changed = false;

  if (auto it = mayWrites.find(name); it != mayWrites.end() && it->second != write) {
    // .insert(...) returns true if an insertion was performed (i.e., it wasn't present before),
    // meaning there was a change
    changed |= overwrites.insert({mayWrites.at(name), write});
  } else {
    mayWrites.insert({name, write});
    changed = true;
  }

  changed |= memberMustWrites.insert(name);
  return ChangeResult {changed};
}

mlir::ChangeResult WriteLattice::visit(pod::WritePodOp write) {
  PodRecord name {write.getPodRef(), write.getRecordName()};
  return ChangeResult {podMustWrites.insert(name)};
}

mlir::ChangeResult WriteLattice::visit(array::WriteArrayOp write) {
  SmallVector<ArrayIndex> indices;

  for (auto idx : write.getIndices()) {
    auto constIdx = getConstantValue(idx);
    if (llvm::succeeded(constIdx)) {
      indices.push_back({*constIdx});
    } else {
      // Could be a bit more precise here; e.g. if `idx` comes from a loop induction variable we
      // could add concrete entries for the entire iteration space
      indices.push_back({idx});
    }
  }

  return ChangeResult {arrayMustWrites.insert(ArrayElement {write.getArrRef(), indices})};
}

void WriteLattice::visit(pod::NewPodOp alloc) {
  // Clear all records
  auto podType = alloc.getType();
  for (auto record : podType.getRecords()) {
    podMustWrites.remove({alloc.getResult(), record.getName().getValue()});
  }

  // Add back the ones that are initialized
  for (auto [record, _] : alloc.getInitializedRecordValues()) {
    podMustWrites.insert({alloc.getResult(), record});
  }
}

ChangeResult WriteLattice::join(const AbstractDenseLattice &other) {
  const auto *rhs = dynamic_cast<const WriteLattice *>(&other);
  ensure(rhs, "cannot join incomparable lattices");

  LLVM_DEBUG(
      llvm::dbgs() << "Joining " << *dyn_cast<ProgramPoint *>(getAnchor()) << '(' << *this
                   << ") with " << *dyn_cast<ProgramPoint *>(rhs->getAnchor()) << '(' << *rhs
                   << ")\n"
  );
  bool changed = false;

  // Union the mayWrites
  for (auto [name, write] : rhs->mayWrites) {
    auto it = mayWrites.find(name);
    changed |= it == mayWrites.end() || it->second != write;
    mayWrites[name] = write;
  }
  changed |= overwrites.set_union(rhs->overwrites);

  // "Intersect" the mustWrites
  changed |= memberMustWrites.intersect(rhs->memberMustWrites);
  changed |= podMustWrites.intersect(rhs->podMustWrites);
  changed |= arrayMustWrites.intersect(rhs->arrayMustWrites);

  return ChangeResult {changed};
}

bool WriteLattice::hasOverwrites() const { return !overwrites.empty(); }

llvm::SetVector<Overwrite> WriteLattice::getOverwrites() const { return overwrites; }

void WriteLattice::entry() {
  auto *parent = cast<ProgramPoint *>(getAnchor())->getBlock()->getParentOp();
  auto func = dyn_cast<function::FuncDefOp>(parent);
  if (!func) {
    func = parent->getParentOfType<function::FuncDefOp>();
  }
  if (!func) {
    return;
  }
  auto structDef = func->getParentOfType<StructDefOp>();
  func.walk([&](CreateStructOp instance) {
    for (auto member : structDef.getMemberDefs()) {
      memberMustWrites.remove({instance.getResult(), member.getSymName()});
    }
  });

  arrayMustWrites.setDefault(false);
}

bool WriteLattice::checkWritten(Value instance, component::MemberDefOp memberDef) const {
  return memberMustWrites.contains({instance, memberDef.getSymName()});
}

bool WriteLattice::checkWritten(Value pod, StringRef recordName) const {
  return podMustWrites.contains({pod, recordName});
}

bool WriteLattice::checkWritten(mlir::Value array, mlir::ValueRange indices) const {
  SmallVector<ArrayIndex> constIndices;
  for (auto idx : indices) {
    auto constIdx = getConstantValue(idx);
    if (succeeded(constIdx)) {
      constIndices.push_back({*constIdx});
    } else {
      constIndices.push_back({idx});
    }
  }

  return arrayMustWrites.contains({array, constIndices});
}

void WriteLattice::print(llvm::raw_ostream &os) const { os << *this << '\n'; }

LogicalResult MemberWriteAnalysis::visitOperation(
    Operation *op, const WriteLattice &before, WriteLattice *after
) {
  ChangeResult result = after->join(before);

  LLVM_DEBUG(llvm::dbgs() << "Visiting operation: " << *op << ": " << before << '\n');

  if (auto write = dyn_cast<MemberWriteOp>(op)) {
    result |= after->visit(write);
  }
  if (auto write = dyn_cast<pod::WritePodOp>(op)) {
    result |= after->visit(write);
  }
  if (auto write = dyn_cast<array::WriteArrayOp>(op)) {
    result |= after->visit(write);
  }
  if (auto podAlloc = dyn_cast<pod::NewPodOp>(op)) {
    after->visit(podAlloc);
  }

  propagateIfChanged(after, result);
  return success();
}

llvm::FailureOr<std::pair<llvm::SetVector<Overwrite>, FuzzySet<StructMember>>>
analyzeStruct(component::StructDefOp structDef) {
  function::FuncDefOp computeOrProductFunc = structDef.getComputeFuncOp();
  if (!computeOrProductFunc) {
    computeOrProductFunc = structDef.getProductFuncOp();
  }

  DataFlowSolver solver {DataFlowConfig {}.setInterprocedural(false)};
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<MemberWriteAnalysis>();
  if (failed(solver.initializeAndRun(computeOrProductFunc))) {
    return llvm::failure();
  }

  auto &funcBody = computeOrProductFunc.getBody();
  if (funcBody.empty()) {
    // If there's nothing, just build a default lattice element (no overwrites, everything is
    // unwritten)
    return {{{}, {}}};
  }

  auto *returnOp = funcBody.back().getTerminator();
  const auto *lattice = solver.lookupState<WriteLattice>(solver.getProgramPointAfter(returnOp));
  return {{lattice->getOverwrites(), lattice->memberMustWrites}};
}

} // namespace llzk
