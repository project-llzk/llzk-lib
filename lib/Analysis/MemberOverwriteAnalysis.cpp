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
#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Attrs.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Dialect/Shared/ConstantValue.h"
#include "llzk/Dialect/Shared/OpHelpers.h"
#include "llzk/Dialect/Struct/IR/Ops.h"
#include "llzk/Util/DynamicAPIntHelper.h"

#include <mlir/Analysis/DataFlowFramework.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/BuiltinAttributes.h>

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/Debug.h>
#include <llvm/Support/LogicalResult.h>

#include <utility>

#define DEBUG_TYPE "member-overwrite-analysis"

using namespace mlir;
using namespace mlir::dataflow;

namespace llzk {
using namespace component;

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const WriteLattice &lat) {
  lat.memberMustWrites.print(os);
  lat.podMustWrites.print(os);
  // lat.arrayMustWrites.print(os);
  return os;
}

/// Replace any previous writes to the result with those of this edge's yielded value.
template <class T>
static void mapYieldedValue(Value source, Value result, FuzzySet<std::pair<Value, T>> &writes) {
  SmallVector<T> initialized;
  SmallVector<T> stale;
  writes.forEachPresent([&](const auto &entry) {
    const auto &[value, idx] = entry;
    if (value == source) {
      initialized.push_back(idx);
    }
    if (value == result) {
      stale.push_back(idx);
    }
  });

  for (const auto &idx : stale) {
    writes.remove({result, idx});
  }
  for (const auto &idx : initialized) {
    writes.insert({result, idx});
  }
}

void WriteLattice::mapYieldedWrites(scf::IfOp ifOp, scf::YieldOp yield) {
  for (auto [result, source] : llvm::zip_equal(ifOp.getResults(), yield.getResults())) {
    mapYieldedValue(source, result, podMustWrites);
    mapYieldedValue(source, result, arrayMustWrites);
  }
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

static inline SmallVector<ArrayIndex> getArrayIndices(ValueRange indices) {
  SmallVector<ArrayIndex> result;
  for (auto idx : indices) {
    auto constant = getConstantValue(idx);
    if (succeeded(constant)) {
      result.push_back({*constant});
    } else {
      result.push_back({idx});
    }
  }
  return result;
}

mlir::ChangeResult WriteLattice::visit(array::WriteArrayOp write) {
  return ChangeResult {
      arrayMustWrites.insert({write.getArrRef(), getArrayIndices(write.getIndices())})
  };
}

mlir::ChangeResult WriteLattice::visit(array::InsertArrayOp insert) {
  auto source = insert.getRvalue();
  auto dest = insert.getArrRef();
  // Where in `dest` the inserted slice lives
  auto prefix = getArrayIndices(insert.getIndices());

  // If the source is dynamically sized, just conservatively havoc everything in dest because we
  // don't know what might be overwritten and what might be uninitialized
  // (We could do better e.g. if the first N elements are guaranteed to be initialized then maybe
  // its fine?)
  bool copyWrites = source.getType().hasStaticShape();

  llvm::DenseSet<ArrayElement> copied;
  SmallVector<ArrayElement> overwritten;
  arrayMustWrites.forEachPresent([&](const ArrayElement &element) {
    const auto &[array, indices] = element;
    if (copyWrites && array == source) {
      // Propagate what we know about `source[k1, ...]` into `dest[n1, ..., k1, ...]`
      auto target = prefix;
      llvm::append_range(target, indices);
      copied.insert({dest, std::move(target)});
    }
    if (array == dest) {
      for (auto [lhs, rhs] : llvm::zip(prefix, indices)) {
        if (std::holds_alternative<llvm::DynamicAPInt>(lhs.index) &&
            std::holds_alternative<llvm::DynamicAPInt>(rhs.index) && lhs != rhs) {
          // The entry we're visiting doesn't belong to the slice being written to write now, so
          // ignore it
          return;
        }
      }
      // Otherwise, its being overwritten
      overwritten.push_back(element);
    }
  });

  bool changed = false;
  // Something overwritten but not copied will just be deleted (defaulted to NO); something both
  // overwritten and copied will be replaced by what the source array says about that element
  for (const auto &element : overwritten) {
    if (!copied.contains(element)) {
      changed |= arrayMustWrites.remove(element);
    }
  }
  for (const auto &element : copied) {
    changed |= arrayMustWrites.insert(element);
  }
  return ChangeResult {changed};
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

/// Advance a concrete index in row-major order, returning false after the last element.
static bool advanceIndex(SmallVectorImpl<ArrayIndex> &idx, ArrayRef<int64_t> shape) {
  for (size_t pos = idx.size(); pos > 0;) {
    --pos;
    auto &dim = std::get<DynamicAPInt>(idx[pos].index);
    dim += 1;
    if (dim < shape[pos]) {
      return true;
    }
    dim = 0;
  }
  return false;
}

void WriteLattice::visit(array::CreateArrayOp alloc) {
  auto initializers = alloc.getElements();
  if (initializers.empty()) {
    return;
  }

  auto shape = alloc.getType().getShape();

  // Add the array initializer list entries
  SmallVector<ArrayIndex> idx(shape.size(), {toDynamicAPInt(0)});
  for (size_t i = 0; i < initializers.size(); i++) {
    arrayMustWrites.insert({alloc.getResult(), idx});
    advanceIndex(idx, shape);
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
  auto func = getSelfOrParentOfType<function::FuncDefOp>(parent);
  if (!func) {
    return;
  }
  auto structDef = func->getParentOfType<StructDefOp>();
  func.walk([&](CreateStructOp instance) {
    ensure(structDef, "expected function within StructDefOp");
    for (auto member : structDef.getMemberDefs()) {
      memberMustWrites.remove({instance.getResult(), member.getSymName()});
    }
  });

  arrayMustWrites.setDefault(false);
  podMustWrites.setDefault(false);
}

bool WriteLattice::checkWritten(Value instance, component::MemberDefOp memberDef) const {
  return memberMustWrites.contains({instance, memberDef.getSymName()});
}

bool WriteLattice::checkWritten(Value pod, StringRef recordName) const {
  return podMustWrites.contains({pod, recordName});
}

bool WriteLattice::checkWritten(mlir::Value array, mlir::ValueRange indices) const {
  return arrayMustWrites.contains({array, getArrayIndices(indices)});
}

bool WriteLattice::checkAllWritten(Value value) const {
  // A write to an aggregate slot does not prove that its contents were initialized.
  auto isAggregate = [](Type type) {
    return isa<pod::PodType, array::ArrayType, StructType>(type);
  };

  if (auto type = dyn_cast<pod::PodType>(value.getType())) {
    return llvm::all_of(type.getRecords(), [&](auto record) {
      return !isAggregate(record.getType()) && checkWritten(value, record.getName().getValue());
    });
  }
  if (auto type = dyn_cast<array::ArrayType>(value.getType())) {
    if (!type.hasStaticShape()) {
      return false;
    }
    auto shape = type.getShape();
    if (llvm::is_contained(shape, 0)) {
      return true;
    }
    if (isAggregate(type.getElementType())) {
      return false;
    }
    // Probe exact indices so symbolic writes cannot be counted as distinct elements.
    ArrayElement element {value, SmallVector<ArrayIndex>(shape.size(), {toDynamicAPInt(0)})};
    do {
      if (!arrayMustWrites.contains(element)) {
        return false;
      }
    } while (advanceIndex(element.second, shape));
    return true;
  }
  if (isa<StructType>(value.getType())) {
    auto alloc = value.getDefiningOp<CreateStructOp>();
    if (!alloc) {
      return false;
    }
    auto def = alloc->getParentOfType<StructDefOp>();
    return llvm::all_of(def.getMemberDefs(), [&](MemberDefOp member) {
      return !isAggregate(member.getType()) && checkWritten(value, member);
    });
  }
  return true;
}

void WriteLattice::print(llvm::raw_ostream &os) const { os << *this << '\n'; }

void MemberWriteAnalysis::visitRegionBranchControlFlowTransfer(
    RegionBranchOpInterface branch, std::optional<unsigned> regionFrom,
    std::optional<unsigned> regionTo, const WriteLattice &before, WriteLattice *after
) {
  auto ifOp = dyn_cast<scf::IfOp>(branch.getOperation());
  if (!ifOp || !regionFrom || regionTo || ifOp->getNumResults() == 0) {
    join(after, before);
    return;
  }

  auto &region = ifOp->getRegion(*regionFrom);
  auto yield = cast<scf::YieldOp>(region.front().getTerminator());

  // Preserve branch-local facts until they have been mapped to the common results.
  WriteLattice incoming(before.getAnchor());
  (void)incoming.join(before);
  incoming.mapYieldedWrites(ifOp, yield);
  join(after, incoming);
}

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
  if (auto insert = dyn_cast<array::InsertArrayOp>(op)) {
    result |= after->visit(insert);
  }
  if (auto podAlloc = dyn_cast<pod::NewPodOp>(op)) {
    after->visit(podAlloc);
    result = ChangeResult::Change;
  }
  if (auto arrayAlloc = dyn_cast<array::CreateArrayOp>(op)) {
    after->visit(arrayAlloc);
    result = ChangeResult::Change;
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
