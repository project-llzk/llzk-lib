//===-- SourceRefLattice.h -----------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#pragma once

#include "llzk/Analysis/AbstractLatticeValue.h"
#include "llzk/Analysis/SourceRef.h"
#include "llzk/Analysis/SparseAnalysis.h"
#include "llzk/Util/ErrorHelper.h"

#include <mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h>
#include <mlir/Analysis/DataFlow/DenseAnalysis.h>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/PointerUnion.h>
#include <llvm/ADT/STLFunctionalExtras.h>
#include <llvm/ADT/SmallVector.h>

#include <functional>
#include <optional>
#include <unordered_map>

namespace llzk {

namespace array {
class ArrayAccessOpInterface;
} // namespace array

class TranslationMap;

/// @brief A value at a given point of the SourceRefLattice.
class SourceRefLatticeValue
    : public dataflow::AbstractLatticeValue<SourceRefLatticeValue, SourceRefSet> {
  using Base = dataflow::AbstractLatticeValue<SourceRefLatticeValue, SourceRefSet>;
  /// For scalar values.
  using ScalarTy = SourceRefSet;
  /// For arrays of values created by, e.g., the LLZK array.new op. A recursive
  /// definition allows arrays to be constructed of other existing values, which is
  /// how the `array.new` operator works.
  /// - Unique pointers are used as each value must be self contained for the
  /// sake of consistent translations. Copies are explicit.
  /// - This array is flattened, with the dimensions stored in another structure.
  /// This simplifies the construction of multidimensional arrays.
  using ArrayTy = std::vector<std::unique_ptr<SourceRefLatticeValue>>;

public:
  explicit SourceRefLatticeValue(ScalarTy s) : Base(std::move(s)) {}
  explicit SourceRefLatticeValue(SourceRef r) : Base(ScalarTy {std::move(r)}) {}
  SourceRefLatticeValue() : Base(ScalarTy {}) {}
  SourceRefLatticeValue(const SourceRefLatticeValue &) = default;
  SourceRefLatticeValue(SourceRefLatticeValue &&) = default;
  SourceRefLatticeValue &operator=(const SourceRefLatticeValue &) = default;
  SourceRefLatticeValue &operator=(SourceRefLatticeValue &&) = default;
  virtual ~SourceRefLatticeValue() = default;

  // Create an empty array of the given shape.
  explicit SourceRefLatticeValue(mlir::ArrayRef<int64_t> shape) : Base(shape) {}

  const SourceRef &getSingleValue() const {
    ensure(isSingleValue(), "not a single value");
    return *getScalarValue().begin();
  }

  /// Return the numeric value of a single constant reference, or failure otherwise.
  /// Fieldless felt constants fail until an analysis field is supplied.
  mlir::FailureOr<llvm::DynamicAPInt> getConstantValue() const {
    if (isSingleValue()) {
      return getSingleValue().getConstantValue();
    }
    return mlir::failure();
  }

  /// Return a single constant reference's value using the supplied analysis field.
  /// Uses SourceRef::getConstantValue semantics; fails unless there is one constant reference.
  mlir::FailureOr<llvm::DynamicAPInt> getConstantValue(const Field &field) const {
    if (isSingleValue()) {
      return getSingleValue().getConstantValue(field);
    }
    return mlir::failure();
  }

  /// Return the dimensions of this array-shaped value.
  using Base::getArrayShape;

  /// @brief Directly insert the ref into this value. If this is a scalar value,
  /// insert the ref into the value's set. If this is an array value, the array
  /// is folded into a single scalar, then the ref is inserted.
  mlir::ChangeResult insert(const SourceRef &rhs);

  /// @brief Remove `ref` from this value's reference set or, for an array, from every element.
  mlir::ChangeResult remove(const SourceRef &ref);

  /// @brief Translate contained references using `translation` and return the transformed value.
  ///
  /// References that do not match a prefix in `translation` are discarded.
  std::pair<SourceRefLatticeValue, mlir::ChangeResult>
  translate(const TranslationMap &translation) const;

  /// @brief Replace matching SourceRef prefixes and leave unmatched references unchanged.
  /// When preserving captures, skip aliases that would replace a captured component's slot.
  std::pair<SourceRefLatticeValue, mlir::ChangeResult>
  replacePrefixes(const TranslationMap &translation, bool preserveCaptures = false) const;

  /// @brief Update the element or subarray selected by `indices`.
  ///
  /// When `joinWithExisting` is true, the selected values are conservatively joined with `rhs`;
  /// otherwise they are replaced. A ranged index always joins because any individual selected
  /// element may retain its old value.
  mlir::ChangeResult write(
      const std::vector<SourceRefIndex> &indices, const SourceRefLatticeValue &rhs,
      bool joinWithExisting = false
  );

  /// @brief Add the given `memberRef` to the `SourceRef`s contained within this value.
  /// For example, if `memberRef` is a member reference `@foo` and this value represents `%self`,
  /// the new value will represent `%self[@foo]`.
  /// @param memberRef The member reference into the current value.
  /// @return The new value and a change result indicating if the value is different than the
  /// original value.
  mlir::FailureOr<std::pair<SourceRefLatticeValue, mlir::ChangeResult>>
  referenceMember(SymbolLookupResult<component::MemberDefOp> memberRef) const;

  /// @brief Add the given pod `recordName` to the `SourceRef`s contained within this value.
  /// For example, if `recordName` is `@foo` and this value represents `%pod`, the new value will
  /// represent `%pod[@foo]`.
  mlir::FailureOr<std::pair<SourceRefLatticeValue, mlir::ChangeResult>>
  referencePodRecord(mlir::StringAttr recordName) const;

  /// @brief Perform an array.extract or array.read operation, depending on how many indices
  /// are provided.
  mlir::FailureOr<std::pair<SourceRefLatticeValue, mlir::ChangeResult>>
  extract(llvm::ArrayRef<SourceRefIndex> indices) const;

  /// Select the indexed array elements, then apply any remaining path to their source references.
  /// A source reference preserves captured-component boundaries while its suffix is translated.
  SourceRefSet
  resolvePath(llvm::ArrayRef<SourceRefIndex> path, const SourceRef *source = nullptr) const;

protected:
  /// @brief Translate this value using the translation map, assuming this value
  /// is a scalar.
  mlir::ChangeResult translateScalar(const TranslationMap &translation);

  /// @brief Replace matching prefixes in a scalar value without dropping unmatched references.
  mlir::ChangeResult
  replacePrefixesScalar(const TranslationMap &translation, bool preserveCaptures);

  /// @brief Perform a recursive transformation over all elements of this value and
  /// return a new value with the modifications.
  virtual mlir::FailureOr<std::pair<SourceRefLatticeValue, mlir::ChangeResult>>
  elementwiseTransform(
      llvm::function_ref<mlir::FailureOr<SourceRef>(const SourceRef &)> transform
  ) const;
};

/// Infer half-open bounds for an index from a statically bounded structured loop.
std::optional<SourceRefIndex::IndexRange> getStaticLoopIndexRange(mlir::Value index);

/// Build a SourceRef path from an array access. For a static dimension, prefer a half-open
/// range from getIndexRange and clamp it to the dimension. Otherwise use getConstantIndex
/// if available, or select the whole dimension.
SourceRef::Path getArrayAccessIndices(
    array::ArrayAccessOpInterface access,
    llvm::function_ref<mlir::FailureOr<llvm::DynamicAPInt>(mlir::Value)> getConstantIndex,
    llvm::function_ref<std::optional<SourceRefIndex::IndexRange>(mlir::Value)> getIndexRange =
        nullptr
);

using ConstantValueLattice = mlir::dataflow::Lattice<mlir::dataflow::ConstantValue>;

/// Select coordinates from folded SSA values and the executable returns of defined calls.
/// The optional field gives fieldless felt literals a representative for cast.toindex.
SourceRef::Path getProvenArrayAccessIndices(
    array::ArrayAccessOpInterface access,
    llvm::function_ref<const ConstantValueLattice *(mlir::Value)> lookup,
    llvm::function_ref<const mlir::dataflow::PredecessorState *(mlir::Operation *)> returnSites,
    const Field *field = nullptr
);

using SourceRefRemappings = std::vector<std::pair<SourceRef, SourceRefLatticeValue>>;

/// Resolve a callee reference against the actual arguments for every matching prefix.
/// If provided, resolve each translated reference in the context of its matching prefix.
SourceRefSet translateRef(
    const SourceRef &ref, const SourceRefRemappings &translations,
    const std::function<SourceRefLatticeValue(const SourceRef &, const SourceRef &)> &resolve = {}
);

/// A prefix-to-replacement map with a lazily materialized, root-indexed view.
///
/// Mutation is restricted to this class so cached replacement references are
/// invalidated before a subsequent lookup.
class TranslationMap {
  using Storage = std::unordered_map<SourceRef, SourceRefLatticeValue, SourceRef::Hash>;

public:
  struct Entry {
    SourceRef prefix;
    SourceRefSet replacementPrefixes;
    const SourceRefLatticeValue *shapedReplacement;

    /// Translate the suffix, selecting individual elements for shaped array replacements.
    SourceRefSet
    resolveSuffix(const SourceRef &source, llvm::ArrayRef<SourceRefIndex> suffix) const;
  };

  /// Folded translation entries indexed by prefix root.
  class Index {
  public:
    llvm::ArrayRef<const Entry *> getEntriesForRoot(mlir::Value root) const;

  private:
    friend class TranslationMap;

    std::vector<Entry> entries;
    llvm::DenseMap<mlir::Value, llvm::SmallVector<const Entry *>> entriesByRoot;
  };

  TranslationMap() = default;
  TranslationMap(std::initializer_list<Storage::value_type> initialEntries)
      : entries(initialEntries) {}
  TranslationMap(const TranslationMap &other) : entries(other.entries) {}
  TranslationMap(TranslationMap &&other) noexcept : entries(std::move(other.entries)) {
    other.invalidateCache();
  }
  TranslationMap &operator=(const TranslationMap &other);
  TranslationMap &operator=(TranslationMap &&other) noexcept;

  /// Insert or replace the translation for `prefix`.
  void set(SourceRef prefix, SourceRefLatticeValue replacements);

  /// Return a read-only view of the translations.
  Storage::const_iterator begin() const { return entries.begin(); }
  Storage::const_iterator end() const { return entries.end(); }
  size_t size() const { return entries.size(); }

  /// Return the lazily constructed folded and root-indexed translations.
  const Index &getIndex() const;

private:
  void invalidateCache() { cachedIndex.reset(); }

  Storage entries;
  mutable std::optional<Index> cachedIndex;
};

/// Sparse SSA-value lattice for SourceRef propagation.
class SourceRefLattice : public dataflow::AbstractSparseLattice {
public:
  using LatticeValue = SourceRefLatticeValue;
  // mlir::Value is used for read-like operations that create references in their results,
  // mlir::Operation* is used for write-like operations that reference values as their destinations
  using ValueTy = llvm::PointerUnion<mlir::Value, mlir::Operation *>;
  using Ref2Val = mlir::DenseMap<SourceRef, mlir::DenseSet<ValueTy>>;

  /* Static utilities */

  /// Return whether a storage read gives its array or POD result independent mutable storage.
  static bool isCopiedAggregateRead(mlir::Value val);

  /// If val is the source of other values (i.e., a block argument, an allocation-like op result,
  /// or a constant), create the base reference to the val. Otherwise,
  /// return failure.
  /// Our lattice values must originate from somewhere.
  static mlir::FailureOr<SourceRef> getSourceRef(mlir::Value val);
  static SourceRefLatticeValue getDefaultValue(ValueTy v);

  using AbstractSparseLattice::AbstractSparseLattice;

  mlir::ChangeResult join(const AbstractSparseLattice &rhs) override;
  mlir::ChangeResult meet(const AbstractSparseLattice &rhs) override;
  void print(mlir::raw_ostream &os) const override;

  const LatticeValue &getValue() const { return value; }

  mlir::ChangeResult setValue(const LatticeValue &newValue);
  mlir::ChangeResult setValue(const SourceRef &ref);

private:
  LatticeValue value;
};

} // namespace llzk

namespace llvm {
class raw_ostream;

raw_ostream &operator<<(raw_ostream &os, llvm::PointerUnion<mlir::Value, mlir::Operation *> ptr);
} // namespace llvm
