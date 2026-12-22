//===-- MemberOverwriteAnalysis.h -------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#pragma once

#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Dialect/Struct/IR/Ops.h"

#include <mlir/Analysis/DataFlow/DenseAnalysis.h>
#include <mlir/Analysis/DataFlowFramework.h>
#include <mlir/Dialect/SCF/IR/SCF.h>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/DynamicAPInt.h>
#include <llvm/ADT/STLFunctionalExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Support/Debug.h>

namespace llzk {

// When tracking which array indices are written, an index can be a constant or an SSA value
struct ArrayIndex {
  std::variant<llvm::DynamicAPInt, mlir::Value> index;

  bool operator==(const ArrayIndex &other) const = default;
};

inline llvm::hash_code hash_value(const ArrayIndex &idx) {
  return std::visit([&idx](const auto &value) {
    return llvm::hash_combine(idx.index.index(), value);
  }, idx.index);
}

} // namespace llzk

namespace llzk {
/// Identifies an element of an exact array SSA value
using ArrayElement = std::pair<mlir::Value, llvm::SmallVector<ArrayIndex>>;

/// Identifies a member of an exact struct SSA value; aliases are not resolved.
using StructMember = std::pair<mlir::Value, llvm::StringRef>;

/// Identifies a record of an exact POD SSA value
using PodRecord = std::pair<mlir::Value, llvm::StringRef>;

/// @brief Represents a set where the membership predicate can take three values: true, false, and
/// "unknown". This is useful for building a lattice for intersection analysis. Internally, we
/// represent the set as a mapping of struct/member pairs to "present/not present" Booleans; any
/// element for which this mapping doesn't exist is in the default "don't know" state.
template <class KeyT> class FuzzySet {

  using Present = bool;

  std::optional<Present> defaultValue = std::nullopt;

  llvm::DenseMap<KeyT, Present> isPresent;
  bool _value_is(KeyT key, Present present) const {
    return (isPresent.contains(key) && isPresent.at(key) == present) ||
           (!isPresent.contains(key) && defaultValue.has_value() && present == *defaultValue);
  }
  bool _set_to(KeyT key, Present present) {
    bool changed = !_value_is(key, present);
    isPresent[key] = present;
    return changed;
  }

public:
  FuzzySet() = default;

  void setDefault(Present _defaultValue) { defaultValue = _defaultValue; }

  void print(llvm::raw_ostream &os) const {
    os << "[ ";
    for (auto [key, c] : isPresent) {
      os << (c ? "" : "x") << key.first << "[@" << key.second << "] ";
    }
    os << ']';
  }

  /// @brief `key \in *this` == true (key is definitely present)
  /// @param key
  bool contains(KeyT key) const { return _value_is(key, true); }

  /// @brief `key \in *this` == false (key is definitely not present)
  /// @param key
  bool doesNotContain(KeyT key) const { return _value_is(key, false); }

  /// @brief Mark `key` as definitely present
  /// @param key
  bool insert(KeyT key) { return _set_to(key, true); }

  /// @brief Mark `key` as definitely not present
  /// @param key
  bool remove(KeyT key) { return _set_to(key, false); }

  /// Visit explicitly present keys without mutating the set.
  void forEachPresent(llvm::function_ref<void(const KeyT &)> visit) const {
    for (const auto &[key, present] : isPresent) {
      if (present) {
        visit(key);
      }
    }
  }

  /// @brief Perform an intersection in-place. If an element is only known about in one of the two
  /// sets being intersected, keep it as-is; otherwise, intersect it as normal.
  /// @param other
  /// @return `true` if this set was modified, `false` otherwise
  bool intersect(const FuzzySet &other) {
    bool changed = false;

    llvm::DenseSet<KeyT> allKeys;

    for (auto [key, _] : isPresent) {
      allKeys.insert(key);
    }
    for (auto [key, _] : other.isPresent) {
      allKeys.insert(key);
    }

    for (auto key : allKeys) {
      if (doesNotContain(key) || other.doesNotContain(key)) {
        changed |= _set_to(key, false);
      } else if (contains(key) || other.contains(key)) {
        // We know neither is NO in this branch
        changed |= _set_to(key, true);
      }
    }

    // Propagate default value
    auto oldDefault = defaultValue;
    if (!defaultValue.has_value()) {
      defaultValue = other.defaultValue;
    } else if (other.defaultValue.has_value()) {
      defaultValue = *defaultValue && *other.defaultValue;
    }
    changed |= oldDefault != defaultValue;

    return changed;
  }

  bool operator==(const FuzzySet &other) const = default;
};

class MemberWriteAnalysis;

using Overwrite = std::pair<component::MemberWriteOp, component::MemberWriteOp>;

/// Analyze the compute/product function and return overwrites and instance/member writes
/// at its final return. The write set uses exact SSA identity, without alias resolution.
llvm::FailureOr<std::pair<llvm::SetVector<Overwrite>, FuzzySet<StructMember>>>
    analyzeStruct(component::StructDefOp);

class WriteLattice : public mlir::dataflow::AbstractDenseLattice {
  llvm::DenseMap<StructMember, component::MemberWriteOp> mayWrites;
  llvm::SetVector<Overwrite> overwrites;

  FuzzySet<StructMember> memberMustWrites;
  FuzzySet<PodRecord> podMustWrites;
  FuzzySet<ArrayElement> arrayMustWrites;

  friend llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const WriteLattice &lat);
  friend llvm::FailureOr<std::pair<llvm::SetVector<Overwrite>, FuzzySet<StructMember>>>
      analyzeStruct(component::StructDefOp);

public:
  using AbstractDenseLattice::AbstractDenseLattice;
  mlir::ChangeResult join(const mlir::dataflow::AbstractDenseLattice &other) override;

  bool operator==(const WriteLattice &other) const {
    return std::tie(mayWrites, overwrites, memberMustWrites, podMustWrites, arrayMustWrites) ==
           std::tie(
               other.mayWrites, other.overwrites, other.memberMustWrites, other.podMustWrites,
               other.arrayMustWrites
           );
  }

  void print(llvm::raw_ostream &os) const override;

  /// Mark every locally constructed instance's members unwritten at function entry.
  void entry();

  mlir::ChangeResult visit(component::MemberWriteOp write);
  mlir::ChangeResult visit(pod::WritePodOp write);
  mlir::ChangeResult visit(array::WriteArrayOp write);
  /// Replace the destination slice's write guarantees with those of the source.
  mlir::ChangeResult visit(array::InsertArrayOp insert);

  /// Map each yielded operand's initialization facts onto its scf.if result.
  void mapYieldedWrites(mlir::scf::IfOp ifOp, mlir::scf::YieldOp yield);

  void visit(pod::NewPodOp alloc);
  void visit(array::CreateArrayOp alloc);

  bool hasOverwrites() const;
  llvm::SetVector<Overwrite> getOverwrites() const;

  /// Whether this exact instance's member has been written on every incoming path.
  bool checkWritten(mlir::Value instance, component::MemberDefOp member) const;

  /// Whether this POD's record has been written on every incoming path
  bool checkWritten(mlir::Value pod, llvm::StringRef recordName) const;

  /// Whether this array element has been written on every incoming path
  bool checkWritten(mlir::Value array, mlir::ValueRange indices) const;

  /// Whether the must-write sets cover the entire value. Nested aggregate contents
  /// are not tracked separately from the writes to their enclosing slots.
  bool checkAllWritten(mlir::Value value) const;
};

/// Tracks possible overwrites and definite writes per struct SSA value and member, as well as
/// definite writes per pod SSA value and record
class MemberWriteAnalysis : public mlir::dataflow::DenseForwardDataFlowAnalysis<WriteLattice> {
public:
  using DenseForwardDataFlowAnalysis::DenseForwardDataFlowAnalysis;
  mlir::LogicalResult
  visitOperation(mlir::Operation *op, const WriteLattice &before, WriteLattice *after) override;

  /// Transfer yielded writes on each scf.if exit before joining incoming paths.
  void visitRegionBranchControlFlowTransfer(
      mlir::RegionBranchOpInterface branch, std::optional<unsigned> regionFrom,
      std::optional<unsigned> regionTo, const WriteLattice &before, WriteLattice *after
  ) override;

  void setToEntryState(WriteLattice *lattice) override { lattice->entry(); }
};

} // namespace llzk
