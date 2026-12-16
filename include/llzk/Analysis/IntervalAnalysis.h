//===-- IntervalAnalysis.h --------------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#pragma once

#include "llzk/Analysis/AbstractLatticeValue.h"
#include "llzk/Analysis/AnalysisWrappers.h"
#include "llzk/Analysis/ConstraintDependencyGraph.h"
#include "llzk/Analysis/Intervals.h"
#include "llzk/Analysis/SparseAnalysis.h"
#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Bool/IR/Ops.h"
#include "llzk/Dialect/Cast/IR/Ops.h"
#include "llzk/Dialect/Constrain/IR/Ops.h"
#include "llzk/Dialect/Felt/IR/Ops.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/Global/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Dialect/Polymorphic/IR/Ops.h"
#include "llzk/Util/Compare.h"
#include "llzk/Util/Field.h"

#include <mlir/Analysis/DataFlow/DenseAnalysis.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Dominance.h>
#include <mlir/Pass/AnalysisManager.h>
#include <mlir/Support/LLVM.h>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/DynamicAPInt.h>
#include <llvm/ADT/MapVector.h>
#include <llvm/ADT/ScopeExit.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/Support/SMTAPI.h>

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_set>
#include <utility>

namespace llzk {

/* ExpressionValue */

/// @brief Tracks a solver expression and an interval range for that expression.
/// Used as a scalar lattice value.
class ExpressionValue {
public:
  /* Must be default initializable to be a ScalarLatticeValue. */
  ExpressionValue() : i(), expr(nullptr), unreduced(std::nullopt) {}

  explicit ExpressionValue(const Field &f)
      : i(Interval::Entire(f)), expr(nullptr), unreduced(std::nullopt) {}

  ExpressionValue(const Field &f, llvm::SMTExprRef exprRef)
      : i(Interval::Entire(f)), expr(exprRef), unreduced(std::nullopt) {}

  ExpressionValue(const Field &f, llvm::SMTExprRef exprRef, const llvm::DynamicAPInt &singleVal)
      : i(Interval::Degenerate(f, singleVal)), expr(exprRef), unreduced(std::nullopt) {}

  ExpressionValue(
      llvm::SMTExprRef exprRef, const Interval &interval,
      std::optional<UnreducedInterval> unreducedInterval = std::nullopt
  )
      : i(interval), expr(exprRef), unreduced(std::move(unreducedInterval)) {}

  llvm::SMTExprRef getExpr() const { return expr; }

  const Interval &getInterval() const { return i; }

  bool hasUnreducedInterval() const { return unreduced.has_value(); }

  const std::optional<UnreducedInterval> &getOptionalUnreducedInterval() const { return unreduced; }

  const UnreducedInterval &getUnreducedInterval() const {
    ensure(unreduced.has_value(), "unreduced interval not set");
    return *unreduced;
  }

  const Field &getField() const { return i.getField(); }

  /// @brief Return the current expression with a new interval.
  /// @param newInterval
  /// @return
  ExpressionValue withInterval(const Interval &newInterval) const {
    return ExpressionValue(expr, newInterval, unreduced);
  }

  /// @brief Return the current expression with a new SMT expression.
  ExpressionValue withExpression(const llvm::SMTExprRef &newExpr) const {
    return ExpressionValue(newExpr, i, unreduced);
  }

  ExpressionValue withUnreducedInterval(const UnreducedInterval &newUnreducedInterval) const {
    return ExpressionValue(expr, i, newUnreducedInterval);
  }

  ExpressionValue
  withOptionalUnreducedInterval(std::optional<UnreducedInterval> newUnreducedInterval) const {
    return ExpressionValue(expr, i, std::move(newUnreducedInterval));
  }

  ExpressionValue dropUnreducedInterval() const { return ExpressionValue(expr, i, std::nullopt); }

  /* Required to be a ScalarLatticeValue. */
  /// @brief Fold two expressions together when overapproximating array elements.
  ExpressionValue &join(const ExpressionValue & /*rhs*/) {
    i = Interval::Entire(getField());
    unreduced = std::nullopt;
    return *this;
  }

  bool operator==(const ExpressionValue &rhs) const;

  bool isBoolSort(const llvm::SMTSolverRef &solver) const {
    return solver->getBoolSort() == solver->getSort(expr);
  }

  /// @brief Compute the intersection of the lhs and rhs intervals, and create a solver
  /// expression that constrains both sides to be equal.
  /// @param solver
  /// @param lhs
  /// @param rhs
  /// @return
  friend ExpressionValue intersection(
      const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs
  );

  /// @brief Compute the union of the lhs and rhs intervals, and create a solver
  /// expression that constrains both sides to be equal.
  /// @param solver
  /// @param lhs
  /// @param rhs
  /// @return
  friend ExpressionValue
  join(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs);

  // arithmetic ops

  friend ExpressionValue
  add(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs);

  friend ExpressionValue
  sub(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs);

  friend ExpressionValue
  mul(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs);

  /// Divide using an analysis-scoped symbol for the divisor's inverse.
  friend ExpressionValue
  div(const llvm::SMTSolverRef &solver, mlir::Operation *op, const ExpressionValue &lhs,
      const ExpressionValue &rhs, llvm::SMTExprRef inverseSymbol);

  friend ExpressionValue uintDiv(
      const llvm::SMTSolverRef &solver, mlir::Operation *op, const ExpressionValue &lhs,
      const ExpressionValue &rhs
  );

  friend ExpressionValue sintDiv(
      const llvm::SMTSolverRef &solver, mlir::Operation *op, const ExpressionValue &lhs,
      const ExpressionValue &rhs
  );

  friend ExpressionValue
  mod(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs);

  friend ExpressionValue
  bitAnd(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs);

  friend ExpressionValue
  bitOr(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs);

  friend ExpressionValue
  bitXor(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs);

  friend ExpressionValue shiftLeft(
      const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs
  );

  friend ExpressionValue shiftRight(
      const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs
  );

  friend ExpressionValue
  cmp(const llvm::SMTSolverRef &solver, boolean::CmpOp op, const ExpressionValue &lhs,
      const ExpressionValue &rhs);

  friend ExpressionValue
  boolAnd(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs);

  friend ExpressionValue
  boolOr(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs);

  friend ExpressionValue
  boolXor(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs);

  friend ExpressionValue neg(const llvm::SMTSolverRef &solver, const ExpressionValue &val);

  friend ExpressionValue notOp(const llvm::SMTSolverRef &solver, const ExpressionValue &val);

  friend ExpressionValue boolNot(const llvm::SMTSolverRef &solver, const ExpressionValue &val);

  /// Overapproximate a unary operation, using an analysis-scoped symbol for field inversion.
  friend ExpressionValue fallbackUnaryOp(
      const llvm::SMTSolverRef &solver, mlir::Operation *op, const ExpressionValue &val,
      llvm::SMTExprRef inverseSymbol
  );

  /* Utility */

  void print(mlir::raw_ostream &os) const;

  friend mlir::raw_ostream &operator<<(mlir::raw_ostream &os, const ExpressionValue &e) {
    e.print(os);
    return os;
  }

  struct Hash {
    unsigned operator()(const ExpressionValue &e) const {
      return Interval::Hash {}(e.i) ^ llvm::hash_value(e.expr) ^
             std::hash<bool> {}(e.unreduced.has_value()) ^
             (e.unreduced.has_value() ? UnreducedInterval::Hash {}(*e.unreduced) : 0U);
    }
  };

private:
  Interval i;
  llvm::SMTExprRef expr;
  std::optional<UnreducedInterval> unreduced;
};

/* IntervalAnalysisLatticeValue */

// NOLINTNEXTLINE(bugprone-exception-escape)
class IntervalAnalysisLatticeValue
    : public dataflow::AbstractLatticeValue<IntervalAnalysisLatticeValue, ExpressionValue> {
  using Base = dataflow::AbstractLatticeValue<IntervalAnalysisLatticeValue, ExpressionValue>;

public:
  explicit IntervalAnalysisLatticeValue(ExpressionValue e) : Base(std::move(e)) {}
  IntervalAnalysisLatticeValue() = default;
  explicit IntervalAnalysisLatticeValue(mlir::ArrayRef<int64_t> shape) : Base(shape) {}
  IntervalAnalysisLatticeValue(const IntervalAnalysisLatticeValue &) = default;
  IntervalAnalysisLatticeValue(IntervalAnalysisLatticeValue &&) = default;
  IntervalAnalysisLatticeValue &operator=(const IntervalAnalysisLatticeValue &) = default;
  IntervalAnalysisLatticeValue &operator=(IntervalAnalysisLatticeValue &&) = default;
};

/* IntervalAnalysisLattice */

class IntervalDataFlowAnalysis;

class IntervalAnalysisLattice : public dataflow::AbstractSparseLattice {
public:
  using LatticeValue = IntervalAnalysisLatticeValue;
  // Map mlir::Values to LatticeValues
  using ValueMap = mlir::DenseMap<mlir::Value, LatticeValue>;
  // Map member references to LatticeValues. Used for member reads and writes.
  // Structure is component value -> member attribute -> latticeValue
  using MemberMap = mlir::DenseMap<mlir::Value, mlir::DenseMap<mlir::StringAttr, LatticeValue>>;
  // Expression to interval map for convenience.
  using ExpressionIntervals = mlir::DenseMap<llvm::SMTExprRef, Interval>;
  // Tracks all constraints and assignments in insertion order
  using ConstraintSet = llvm::SetVector<ExpressionValue>;

  using AbstractSparseLattice::AbstractSparseLattice;

  mlir::ChangeResult join(const AbstractSparseLattice &other) override;

  mlir::ChangeResult meet(const AbstractSparseLattice &other) override;

  void print(mlir::raw_ostream &os) const override;

  const LatticeValue &getValue() const { return val; }

  mlir::ChangeResult setValue(const LatticeValue &val);
  mlir::ChangeResult setValue(const ExpressionValue &e);

  mlir::ChangeResult addSolverConstraint(const ExpressionValue &e);

  /// Replace the current formula from this assertion site, preserving independent constraints.
  /// Calls without a site replace the previous site-less assertion.
  void setAssertedCondition(const ExpressionValue &condition, mlir::Operation *site = nullptr);

  friend mlir::raw_ostream &operator<<(mlir::raw_ostream &os, const IntervalAnalysisLattice &l) {
    l.print(os);
    return os;
  }

  const ConstraintSet &getConstraints() const { return constraints; }

  mlir::FailureOr<Interval> findInterval(llvm::SMTExprRef expr) const;
  mlir::ChangeResult setInterval(llvm::SMTExprRef expr, const Interval &i);

private:
  friend class IntervalDataFlowAnalysis;
  /// Readers of the same value share bounds and one solver equality representative.
  /// Any change to a member invalidates both until the next refinement.
  struct ReadRefinements {
    llvm::DenseSet<IntervalAnalysisLattice *> readers;
    std::optional<Interval> interval;
    llvm::SMTExprRef expression = nullptr;
  };
  std::shared_ptr<ReadRefinements> readRefinements;

  /// Assertion formulas can change as guard conditions or assertion operands resolve.
  /// Keep independent constraints even when an assertion contributed the same formula.
  struct AssertedConditions {
    llvm::SmallDenseMap<mlir::Operation *, ExpressionValue, 1> bySite;
    llvm::DenseSet<ExpressionValue> independent;
  };
  std::unique_ptr<AssertedConditions> assertedConditions;

  LatticeValue val;
  ConstraintSet constraints;
};

/* IntervalDataFlowAnalysis */

class IntervalDataFlowAnalysis
    : public dataflow::SparseForwardDataFlowAnalysis<IntervalAnalysisLattice> {
  using Base = dataflow::SparseForwardDataFlowAnalysis<IntervalAnalysisLattice>;
  using Lattice = IntervalAnalysisLattice;
  using LatticeValue = IntervalAnalysisLattice::LatticeValue;

  // Map SourceRefs to their symbols.
  using SymbolMap = mlir::DenseMap<SourceRef, llvm::SMTExprRef>;

public:
  explicit IntervalDataFlowAnalysis(
      mlir::DataFlowSolver &dataflowSolver, llvm::SMTSolverRef smt, const Field &f,
      bool propInputConstraints, bool shouldTrackUnreducedIntervals
  );

  mlir::LogicalResult visitOperation(
      mlir::Operation *op, mlir::ArrayRef<const Lattice *> operands,
      mlir::ArrayRef<Lattice *> results
  ) override;

  /// Return the cached symbol for a source reference, allocating an internal identity on
  /// first use. Printed reference names do not determine SMT symbol identity.
  llvm::SMTExprRef getOrCreateSymbol(const SourceRef &r);

  /// Return the cached symbol for a value, allocating an internal identity on first use.
  /// Value and SourceRef symbols occupy separate namespaces, unique within the SMT solver.
  llvm::SMTExprRef getOrCreateSymbol(mlir::Value val);

  const llvm::DenseMap<SourceRef, llvm::DenseSet<Lattice *>> &getReadResults() const {
    return readResults;
  }

  const llvm::DenseMap<SourceRef, ExpressionValue> &getWriteResults() const { return writeResults; }

  /// Return the implicit interval of an unwritten cell in a yielded array or its copies.
  std::optional<Interval> getImplicitArrayDefault(const SourceRef &ref) const;

protected:
  /// Stored paths selected for a copy and their retained ranged writes.
  struct AggregateCopyLeaves {
    SourceRefSet selections;
    llvm::DenseMap<SourceRef, ExpressionValue> rangedContributions;
  };

  /// Discover selected source paths and subscribe their consumer to changes. For copies that
  /// retain a range, collect its actual writes separately from the unwritten default.
  virtual AggregateCopyLeaves collectAggregateCopyLeaves(
      const SourceRef &source, const SourceRef &destination, mlir::Operation *copySite,
      mlir::Operation *consumer, bool atFreshLoopExit = false
  );

  /// Return all written paths sharing the prefix's SSA root, including ranged writes.
  virtual llvm::ArrayRef<SourceRef> getWritesForRoot(const SourceRef &prefix) const;

private:
  /// Dataflow solver used to query source-reference analysis state.
  mlir::DataFlowSolver &_dataflowSolver;

  /// The operation whose transfer depends on selectors found while resolving aggregate storage.
  mlir::Operation *currentConsumer = nullptr;

  /// Shared SMT solver that owns the symbols and expressions used by this analysis.
  llvm::SMTSolverRef smtSolver;

  /// Cached SMT symbols keyed by source-reference identity.
  SymbolMap refSymbols;

  /// Cached SMT symbols keyed by SSA value identity, independent of printed value names.
  mlir::DenseMap<mlir::Value, llvm::SMTExprRef> valueSymbols;

  /// Stable reachability symbols for blocks whose full entry condition is unknown.
  mlir::DenseMap<mlir::Block *, llvm::SMTExprRef> unknownEntries;
  llvm::SMTExprRef getUnknownEntryGuard(mlir::Block *block);

  /// Build the first-entry condition for an optional loop region.
  llvm::SMTExprRef getLoopAssertionGuard(mlir::Region *region, mlir::Operation *assertion);

  /// Within one block, identical accesses form runs separated by writes to their storage.
  /// The candidate hash also admits equivalent reads through different aggregate copies.
  struct ReadRun {
    mlir::Value family;
    mlir::Value start;
    size_t candidateHash;
  };
  llvm::DenseMap<mlir::Value, ReadRun> readRuns;
  ReadRun getReadRun(mlir::Value value);
  llvm::DenseMap<std::pair<mlir::Value, mlir::Value>, bool> readComparisons;
  bool proveSameReadValue(mlir::Operation *left, mlir::Operation *right);

  /// Per location and candidate hash, look up the symbol for an identical access by its run.
  /// Only other access families need the recursive equality proof.
  using ReadBucket = std::pair<SourceRef, size_t>;
  using ReadSymbols = llvm::DenseMap<mlir::Value, mlir::Value>;
  llvm::DenseMap<ReadBucket, llvm::DenseMap<mlir::Value, ReadSymbols>> concreteReadSymbols;

  /// Unknown copied fields share an observation symbol only across proven equal reads.
  /// The first observation retains the source symbol for public input-constraint attribution.
  llvm::DenseMap<SourceRef, llvm::SmallVector<std::pair<mlir::Operation *, llvm::SMTExprRef>, 1>>
      storageObservationSymbols;
  size_t nextStorageObservationSymbol = 0;

  /// Cached inverse symbols keyed by operation identity, separate from value and ref symbols.
  mlir::DenseMap<mlir::Operation *, llvm::SMTExprRef> inverseSymbols;

  /// A stable observation of a selected aggregate leaf by a copying operation.
  struct AggregateCopySymbol {
    mlir::Value sourceValue;
    mlir::Operation *copySite;
    llvm::SMTExprRef symbol;
  };
  /// Equal source values share symbols only across storage-preserving copy paths.
  llvm::DenseMap<SourceRef, llvm::SmallVector<AggregateCopySymbol>> aggregateCopySymbols;
  uint64_t nextAggregateCopySymbol = 0;

  /// Symbol-name prefix unique to this analysis within `smtSolver`.
  /// Reserved for the solver's entire lifetime, even after this analysis is destroyed.
  std::string symbolNamespace;

  /// Finite field used for modular intervals and SMT bitvector widths.
  std::reference_wrapper<const Field> field;

  /// Whether to propagate constrain-function input intervals to matching compute inputs.
  bool propagateInputConstraints;

  /// Whether to track integer bounds before field reduction alongside modular intervals.
  bool trackUnreducedIntervals;

  /// Cached symbol tables used to resolve struct member definitions.
  mlir::SymbolTableCollection tables;

  /// Reuse lazy dominance information across read-alias queries; analysis does not mutate IR.
  mlir::DominanceInfo dominance;

  /// Potential writes to a direct member, POD record, or array in one function's IR.
  /// A null base covers writes through handles that may alias other allocations.
  struct PotentialStorageWrites {
    llvm::DenseSet<std::pair<mlir::Value, mlir::Attribute>> groups;
    bool requiresPathProof = false;
  };
  llvm::DenseMap<mlir::Operation *, PotentialStorageWrites> potentialStorageWrites;

  /// Index writes and conditional constraints before sharing concrete read symbols.
  const PotentialStorageWrites &getPotentialStorageWrites(function::FuncDefOp fn);

  /// Prove a direct concrete location immutable before relying on its shared symbol.
  bool isUnwrittenRead(mlir::Operation *read, const SourceRef &ref, function::FuncDefOp fn);

  /// The innermost optional region of the assertion currently refining interval bounds.
  mlir::Region *assertionScope = nullptr;
  /// Execution predicate for an arm collected by getConstraintPath.
  llvm::SMTExprRef getAssertionGuard(mlir::Region *arm, mlir::Operation *assertion);
  /// Read a guard operand and revisit the assertion when its expression changes.
  llvm::SMTExprRef getGuardOperand(mlir::Value value, mlir::Operation *assertion);
  /// Recover a control-flow integer at the operation's comparison width.
  llvm::SMTExprRef
  getIntegerGuardOperand(mlir::Value value, mlir::Operation *assertion, unsigned width);
  /// Preserve index bits above the field expression's width when evaluating control flow.
  llvm::DenseMap<std::pair<mlir::Value, unsigned>, llvm::SMTExprRef> guardHighBits;

  /// Whole-loop storage checks depend only on the unchanged IR and the specific read.
  llvm::DenseMap<std::pair<mlir::Operation *, mlir::Operation *>, bool> loopReadPreservation;

  /// Track SourceRef-indexed reads so writes to rooted storage can update existing readers.
  llvm::DenseMap<SourceRef, llvm::DenseSet<Lattice *>> readResults;

  /// Readers from different access families can still alias through equivalent operands or SCF.
  using ReadFamilies = llvm::DenseMap<mlir::Value, llvm::DenseSet<Lattice *>>;
  /// The candidate hash includes the access chain and its SSA root, allowing equivalent reads
  /// through separate value copies to share refinements after a structured-path proof.
  llvm::DenseMap<size_t, ReadFamilies> refinementReaders;

  void equateReadSymbols(llvm::SMTExprRef lhs, llvm::SMTExprRef rhs);

  /// Unordered pairs of stable read symbols whose equality is already asserted (to avoid
  /// adding redundant assertions to the solver).
  llvm::DenseSet<std::pair<llvm::SMTExprRef, llvm::SMTExprRef>> assertedReadAliases;

  /// Revisit scalar reads when any of their possible storage locations changes.
  llvm::DenseMap<SourceRef, llvm::DenseSet<mlir::Operation *>> storageReaders;

  /// Earlier observations of the selected member, grouped by array initializer.
  /// Only the IR relationships are cached; intervals are read from the live lattices.
  llvm::DenseMap<mlir::Value, llvm::SmallVector<llvm::SmallVector<mlir::Value, 1>>>
      selectedMemberReads;

  /// Forward-computed bounds before constraint refinement, used to detect expansion.
  llvm::DenseMap<Lattice *, Interval> computedIntervals;
  /// Pre-refinement input bounds. Derived bounds are invalidated and recomputed on expansion.
  llvm::DenseMap<Lattice *, ExpressionValue> refinementBases;
  /// Backward dependencies, including aliases and constrain-to-compute input propagation.
  llvm::DenseMap<mlir::Operation *, llvm::DenseSet<Lattice *>> refinementTargets;
  /// Track SourceRef-indexed writes. For now, we'll overapproximate repeated writes.
  llvm::DenseMap<SourceRef, ExpressionValue> writeResults;

  /// Keys of writeResults grouped by SSA root for aggregate descendant lookups.
  llvm::DenseMap<mlir::Value, llvm::SmallVector<SourceRef, 1>> writesByRoot;

  /// Array prefixes whose unwritten cells carry their type defaults through aggregate copies.
  llvm::DenseMap<mlir::Value, SourceRefSet> implicitArrayDefaults;

  /// Storage references with the same root and field path, ignoring array indices and ranges.
  struct StorageRefGroup {
    llvm::SmallVector<SourceRef> all;
    llvm::SmallVector<SourceRef> ranged;
  };
  /// Concrete lookups need only their exact entry and ranged candidates in the same group.
  llvm::DenseMap<SourceRef, StorageRefGroup> writeGroups;
  /// Match changed writes to readers without scanning unrelated storage references.
  llvm::DenseMap<SourceRef, StorageRefGroup> storageReaderGroups;

  /// Actual writes, excluding the default for executions that perform no write.
  struct WriteContribution {
    ExpressionValue value;
    bool mayBeSkipped;
  };
  /// Recomputing one write site must preserve other sites that can write the same location.
  llvm::DenseMap<SourceRef, llvm::DenseMap<mlir::Operation *, WriteContribution>>
      writeContributions;

  /// Revisit consumers when overlapping storage descendants appear or change, including
  /// fields that were not stored when an aggregate was first copied. Group subscriptions by
  /// root so writes inspect only prefixes that can overlap the changed storage.
  llvm::DenseMap<mlir::Value, llvm::DenseMap<SourceRef, llvm::DenseSet<mlir::Operation *>>>
      aggregateReaders;

  /// Coalesce storage notifications until a consumer runs; later writes may notify it again.
  llvm::DenseSet<mlir::Operation *> pendingStorageConsumers;

  /// A CFG backedge can feed a view of a forwarded aggregate back into its own block argument.
  llvm::DenseSet<mlir::Value> resolvingForwardedAggregates;

  /// Track visited yields per conditional. Its first live yield receives storage notifications
  /// for every arm and stays the same if more arms become executable.
  llvm::DenseMap<mlir::Operation *, llvm::SmallSetVector<mlir::Operation *, 2>>
      visitedConditionalYields;

  /// Aggregate results whose producers have published their initial storage state.
  /// An empty state is enough for consumers to proceed.
  llvm::DenseSet<mlir::Value> initializedAggregates;

  /// Consumers waiting for an initial publication, including an empty one.
  llvm::DenseMap<mlir::Value, llvm::DenseSet<mlir::Operation *>> aggregateInitializationWaiters;

  /// Prove that two aggregate values cannot name the same storage on any path.
  bool haveDisjointStorage(mlir::Value lhs, mlir::Value rhs);

  /// Check whether an operation and its nested writes preserve the read's storage.
  bool preservesReadStorage(mlir::Operation *op, mlir::Operation *read);

  /// Check whether the loop preserves the read's storage across iterations.
  bool loopPreservesReadStorage(mlir::Operation *loop, mlir::Operation *read);

  /// Exclude potentially overlapping writes along an SCF path and crossed loop backedges.
  bool hasReadPreservingPath(mlir::Operation *first, mlir::Operation *second);

  /// Prove reads equivalent using equal or singleton indices and storage-preserving SCF paths.
  bool haveSameReadValue(mlir::Value lhs, mlir::Value rhs);

  void setToEntryState(Lattice *lattice) override {
    // Initialize the value with an interval in our specified field.
    (void)lattice->setValue(ExpressionValue(field.get()));
  }

  static bool isBooleanType(mlir::Type ty) {
    if (auto intTy = llvm::dyn_cast<mlir::IntegerType>(ty)) {
      return intTy.getWidth() == 1;
    }
    return false;
  }

  Interval getDefaultIntervalForType(mlir::Type ty) const {
    return isBooleanType(ty) ? Interval::Boolean(field.get()) : Interval::Entire(field.get());
  }

  std::optional<UnreducedInterval> getDefaultUnreducedIntervalForType(mlir::Type ty) const;

  std::optional<UnreducedInterval> getRefUnreducedInterval(const SourceRef &ref);

  llvm::SMTExprRef createSymbol(mlir::Type ty, const char *name) const;

  /// Return a stable, analysis-scoped inverse symbol for a felt.inv or felt.div operation.
  llvm::SMTExprRef getOrCreateInverseSymbol(mlir::Operation *op);

  /// Share an unknown concrete read's symbol only with a proven equal read.
  llvm::SMTExprRef getOrCreateConcreteReadSymbol(mlir::Value value, const SourceRef &ref);

  ExpressionValue createUnknownValue(mlir::Value val) {
    return ExpressionValue(
        getOrCreateSymbol(val), getDefaultIntervalForType(val.getType()),
        getDefaultUnreducedIntervalForType(val.getType())
    );
  }

  static inline bool isConstOp(mlir::Operation *op) {
    return llvm::isa<
        felt::FeltConstantOp, mlir::arith::ConstantIndexOp, mlir::arith::ConstantIntOp>(op);
  }

  static inline bool isBoolConstOp(mlir::Operation *op) {
    if (auto constIntOp = llvm::dyn_cast<mlir::arith::ConstantIntOp>(op)) {
      auto valAttr = dyn_cast<mlir::IntegerAttr>(constIntOp.getValue());
      ensure(valAttr != nullptr, "arith::ConstantIntOp must have an IntegerAttr as its value");
      return valAttr.getValue().getBitWidth() == 1;
    }
    return false;
  }

  llvm::DynamicAPInt getConst(mlir::Operation *op) const;

  inline llvm::SMTExprRef createConstBitvectorExpr(const llvm::DynamicAPInt &v) const {
    return createConstBitvectorExpr(toAPSInt(v));
  }

  inline llvm::SMTExprRef createConstBitvectorExpr(const llvm::APSInt &v) const {
    return smtSolver->mkBitvector(v, field.get().bitWidth());
  }

  llvm::SMTExprRef createConstBoolExpr(bool v) const { return smtSolver->mkBoolean(v); }

  static bool isArithmeticOp(mlir::Operation *op) {
    return llvm::isa<
        felt::AddFeltOp, felt::SubFeltOp, felt::MulFeltOp, felt::DivFeltOp, felt::UnsignedModFeltOp,
        felt::SignedModFeltOp, felt::SignedIntDivFeltOp, felt::UnsignedIntDivFeltOp,
        mlir::arith::XOrIOp, felt::NegFeltOp, felt::InvFeltOp, felt::AndFeltOp, felt::OrFeltOp,
        felt::XorFeltOp, felt::NotFeltOp, felt::ShlFeltOp, felt::ShrFeltOp, boolean::CmpOp,
        boolean::AndBoolOp, boolean::OrBoolOp, boolean::XorBoolOp, boolean::NotBoolOp>(op);
  }

  ExpressionValue
  performBinaryArithmetic(mlir::Operation *op, const LatticeValue &a, const LatticeValue &b);

  ExpressionValue performUnaryArithmetic(mlir::Operation *op, const LatticeValue &a);

  /// Refresh forward bounds and preserve refinements unless those bounds expand.
  void updateComputedValue(Lattice *lattice, ExpressionValue value);

  /// Restore inputs and invalidate derived bounds reachable through refinement dependencies.
  void restoreRefinements(Lattice *expanded);

  /// Save the pre-refinement value before applying a constraint-derived update.
  mlir::ChangeResult
  setRefinedValue(mlir::Operation *cause, Lattice *lattice, const ExpressionValue &value);

  /// @brief Recursively applies the new interval to the val's lattice value and to that value's
  /// operands, if possible. For example, if we know that X*Y is non-zero, then we know X and Y are
  /// non-zero, and can update X and Y's intervals accordingly.
  /// @param valUser The operation that caused the interval refinement.
  void applyInterval(mlir::Operation *valUser, mlir::Value val, Interval newInterval);

  /// @brief Special handling for generalized (s - c0) * (s - c1) * ... * (s - cN) = 0 patterns.
  /// Factors must reuse one SSA value or reads proven equal across intervening operations.
  mlir::FailureOr<std::pair<llvm::DenseSet<mlir::Value>, Interval>>
  getGeneralizedDecompInterval(mlir::Operation *baseOp, mlir::Value lhs, mlir::Value rhs);

  static bool isReadOp(mlir::Operation *op) {
    return llvm::isa<
        component::MemberReadOp, polymorphic::ConstReadOp, array::ReadArrayOp,
        array::ExtractArrayOp, pod::ReadPodOp>(op);
  }

  static bool isDefinitionOp(mlir::Operation *op) {
    return llvm::isa<
        component::StructDefOp, function::FuncDefOp, component::MemberDefOp, global::GlobalDefOp,
        mlir::ModuleOp>(op);
  }

  static bool isReturnOp(mlir::Operation *op) { return llvm::isa<function::ReturnOp>(op); }

  /// @brief Convert an array access op's indices into SourceRef path components.
  /// Use static loop bounds or exact constants when available, and the whole dimension otherwise.
  SourceRef::Path getArrayAccessIndices(array::ArrayAccessOpInterface arrayAccessOp);

  /// Build the address of the array access relative to its SSA operand.
  SourceRef getArrayAccessRef(array::ArrayAccessOpInterface arrayAccessOp);

  /// Publish an element or row to its observed array and each possible backing allocation.
  void visitArrayWrite(array::ArrayAccessOpInterface write, const ExpressionValue &value);

  /// Copy aggregate leaves into an array, joining the values from every possible source.
  void recordAggregateArrayWrite(
      mlir::Value sourceValue, const SourceRef &destination, mlir::Operation *writeSite,
      bool mayBeSkipped
  );

  /// @brief Compute the best known interval for a SourceRef from writes, constants,
  /// or an already-initialized root lattice value.
  Interval getRefInterval(const SourceRef &ref);

  /// @brief Resolve a selection from all overlapping stored values, retaining a default
  /// when concrete writes do not cover the selection. Ranged selections use the caller's
  /// symbol because matching ranges do not establish equality of independent reads.
  /// When readSite is provided, only preceding guaranteed writes can remove its default.
  /// A loop publication can carry the unwritten alternative separately from the written values.
  /// A snapshot also excludes later writes and superseded initializations at that copy site.
  ExpressionValue getRefValue(
      const SourceRef &ref, llvm::SMTExprRef selectionSymbol, mlir::Operation *readSite = nullptr,
      bool snapshot = false, bool *mayBeUnwritten = nullptr
  );

  /// With mayBeUnwritten, return just the actual writes, or no value for an unwritten leaf.
  /// A backedge snapshot excludes the merge's own publication while retaining its mutations.
  std::optional<ExpressionValue> getStoredRefValue(
      const SourceRef &ref, llvm::SMTExprRef selectionSymbol, mlir::Operation *readSite,
      bool snapshot, bool *mayBeUnwritten, mlir::Operation *excludedWriter = nullptr
  );

  /// Resolve a scalar value and subscribe reads to changes in the selected storage.
  ExpressionValue getRefValue(const SourceRef &ref, mlir::Value val);

  /// Collect observations that still describe each possible component at the selected read.
  llvm::SmallVector<llvm::SmallVector<mlir::Value, 1>> collectSelectedMemberReads(
      component::MemberReadOp read, array::ReadArrayOp selection, array::CreateArrayOp array
  );

  /// Refine a selected member using earlier reads of every possible component.
  ExpressionValue refineSelectedMember(component::MemberReadOp read, ExpressionValue stored);

  /// Use the destination symbol for a concrete leaf. Ranged copies can share a symbol
  /// only when the source selections are equal and the copy sites observe the same value.
  llvm::SMTExprRef getAggregateCopySymbol(
      const SourceRef &selected, const SourceRef &destination, mlir::Value sourceValue,
      mlir::Operation *copySite
  );

  /// @brief Resolve and translate stored descendants of an aggregate selection, including
  /// overlapping concrete and ranged writes, once per destination leaf. Preserve the
  /// identity of sourceValue at copySite rather than assigning each destination a new value.
  /// Keep retained range contributions separate from defaults for unwritten copied elements.
  /// Subscribe copySite to new or changed descendants of source.
  /// For loop yields, collect destination leaves whose incoming writes can all be skipped.
  llvm::SmallVector<std::pair<SourceRef, ExpressionValue>> getAggregateWrites(
      const SourceRef &source, const SourceRef &destination, mlir::Value sourceValue,
      mlir::Operation *copySite, SourceRefSet *possiblyUnwritten = nullptr
  );

  /// Initialize an independent read result from the snapshots of its possible sources.
  void recordAggregateRead(mlir::OpResult result, const SourceRefSet &sources);

  /// Construct the type default for an alternative that leaves this location unwritten.
  ExpressionValue getUnwrittenValue(const SourceRef &ref);

  /// Join possible storage values, retaining their expression when both refer to the same value.
  ExpressionValue
  joinStoredValues(const SourceRef &ref, const ExpressionValue &lhs, const ExpressionValue &rhs);

  /// @brief Record a write to the given SourceRef and revisit reads of that location
  /// when its stored value changes, including when new contributions expand it.
  ///
  /// When `mayBeSkipped` is true, handle the write as control-dependent instead
  /// of unconditional, so the stored value also keeps the prior/no-write state.
  /// Reads retain their default unless a guaranteed write precedes them in program order.
  /// Each site replaces its previous contribution, including a loop site's current summary.
  void recordRefWrite(
      const SourceRef &writtenRef, const ExpressionValue &writeVal, mlir::Operation *writeSite,
      bool mayBeSkipped = false
  );

  /// A null value publishes an unwritten default without adding a writer to the leaf.
  void updateRefWrite(
      const SourceRef &writtenRef, const ExpressionValue *writeVal, mlir::Operation *writeSite,
      bool mayBeSkipped
  );

  /// Compute a scalar iteration argument from the current entry and backedge values.
  std::optional<ExpressionValue>
  getLoopCarriedValue(mlir::BlockArgument arg, mlir::Operation *user);

  /// Read the folded integer selector and revisit the consuming transfer if it changes.
  mlir::IntegerAttr getFoldedSelector(mlir::Value value);

  /// Follow nested aggregate selects to the values admitted by their conditions.
  mlir::SmallVector<mlir::Value> getSelectedAggregateValues(mlir::Value value);

  /// Distinguish parallel CFG edges by their successor index and folded selector.
  bool canTakeSuccessor(mlir::Operation *terminator, unsigned index);

  /// Dataflow observes a merged result or its live backings. Cached alias proofs need
  /// every possible backing, independent of the solver's current reachability.
  enum class RootQuery : std::uint8_t { Result, LiveBackings, AllBackings };

  /// Follow aggregate selections and SCF exits to their storage roots.
  /// Extracted arrays have independent storage. When collecting writes, include any conditional
  /// array results that observe them in `mergedResults`.
  SourceRefSet getForwardedAggregateRoots(
      mlir::Value aggregate, RootQuery query, SourceRefSet *mergedResults = nullptr
  );

  /// Return possible storage roots and whether an unresolved alternative required a fallback.
  std::pair<SourceRefSet, bool>
  getAggregateRoots(mlir::Value aggregate, bool observeResult = false);

  /// Record one sparse default for an array and wake copies that can observe it.
  void recordImplicitArrayDefault(const SourceRef &prefix);

  /// One incoming aggregate and the yield that observes it. For a recursive input,
  /// its live yields supply the initial value and this root contributes only mutations.
  struct YieldedSource {
    SourceRef ref;
    mlir::Value operand;
    mlir::Operation *yield;
    mlir::Operation *excludedWriter = nullptr;
  };
  /// Collect the sources of a conditional result, unfolding live array backedges.
  llvm::SmallVector<YieldedSource> getConditionalYieldSources(
      mlir::OpResult result, llvm::ArrayRef<mlir::Operation *> alternatives, bool &unknownSource
  );

  /// Merge every live conditional aggregate alternative, including unwritten fields.
  void recordConditionalAggregateYields(mlir::Operation *yield);

  /// Wait for a storage producer's first publication before consuming an unwritten field.
  bool awaitAggregateInitialization(const SourceRef &source, mlir::Operation *consumer);

  /// Wake consumers once the producer has published its complete initial storage state.
  void markAggregateInitialized(mlir::OpResult result);

  /// Coalesce storage notifications until the consumer runs.
  void enqueueStorageConsumer(mlir::Operation *consumer);

  /// @brief Resolve storage used by reads and copies, retaining original component handle
  /// identities and addressing materialized value arrays at their result roots.
  /// Reads and copies can observe materialized loop results separately from write-through aliases.
  SourceRefLatticeValue getSourceRefState(mlir::Value val, bool observeResult = false);
};

/* StructIntervals */

/// @brief Parameters and shared objects to pass to child analyses.
struct IntervalAnalysisContext {
  IntervalDataFlowAnalysis *intervalDFA;
  llvm::SMTSolverRef smtSolver;
  std::optional<std::reference_wrapper<const Field>> field;
  bool propagateInputConstraints = false;
  bool trackUnreducedIntervals = false;

  llvm::SMTExprRef getSymbol(const SourceRef &r) const { return intervalDFA->getOrCreateSymbol(r); }
  bool hasField() const { return field.has_value(); }
  const Field &getField() const {
    ensure(field.has_value(), "field not set within context");
    return field->get();
  }
  bool doInputConstraintPropagation() const { return propagateInputConstraints; }
  bool doTrackUnreducedIntervals() const { return trackUnreducedIntervals; }

  friend bool
  operator==(const IntervalAnalysisContext &a, const IntervalAnalysisContext &b) = default;
};

} // namespace llzk

template <> struct std::hash<llzk::IntervalAnalysisContext> {
  size_t operator()(const llzk::IntervalAnalysisContext &c) const {
    return llvm::hash_combine(
        llzk::Field::Hash {}(c.getField()),
        std::hash<const llzk::IntervalDataFlowAnalysis *> {}(c.intervalDFA),
        std::hash<const llvm::SMTSolver *> {}(c.smtSolver.get()),
        std::hash<bool> {}(c.propagateInputConstraints),
        std::hash<bool> {}(c.trackUnreducedIntervals)
    );
  }
};

namespace llzk {

class StructIntervals {
public:
  /// @brief Compute the struct intervals.
  /// @param mod The LLZK-complaint module that is the parent of struct `s`.
  /// @param s The struct to compute value intervals for.
  /// @param solver A pre-configured DataFlowSolver. The liveness of the struct must
  /// already be computed in this solver in order for the analysis to run.
  /// @param am A module-level analysis manager. This analysis manager needs to originate
  /// from a module-level analysis (i.e., for the `mod` module) so that analyses
  /// for other constraints can be queried via the getChildAnalysis method.
  /// @param ctx
  /// @return
  static mlir::FailureOr<StructIntervals> compute(
      mlir::ModuleOp mod, component::StructDefOp s, mlir::DataFlowSolver &solver,
      mlir::AnalysisManager &am, const IntervalAnalysisContext &ctx
  ) {
    StructIntervals si(mod, s);
    if (si.computeIntervals(solver, am, ctx).failed()) {
      return mlir::failure();
    }
    return si;
  }

  mlir::LogicalResult computeIntervals(
      mlir::DataFlowSolver &solver, mlir::AnalysisManager &am, const IntervalAnalysisContext &ctx
  );

  void print(
      mlir::raw_ostream &os, bool withConstraints = false, bool printCompute = false,
      bool printUnreduced = false
  ) const;

  const llvm::MapVector<SourceRef, Interval> &getConstrainIntervals() const {
    return constrainMemberRanges;
  }

  const llvm::MapVector<SourceRef, UnreducedInterval> &getConstrainUnreducedIntervals() const {
    return constrainMemberUnreducedRanges;
  }

  const llvm::SetVector<ExpressionValue> getConstrainSolverConstraints() const {
    return constrainSolverConstraints;
  }

  const llvm::MapVector<SourceRef, Interval> &getComputeIntervals() const {
    return computeMemberRanges;
  }

  const llvm::MapVector<SourceRef, UnreducedInterval> &getComputeUnreducedIntervals() const {
    return computeMemberUnreducedRanges;
  }

  const llvm::SetVector<ExpressionValue> getComputeSolverConstraints() const {
    return computeSolverConstraints;
  }

  friend mlir::raw_ostream &operator<<(mlir::raw_ostream &os, const StructIntervals &si) {
    si.print(os);
    return os;
  }

private:
  mlir::ModuleOp mod;
  component::StructDefOp structDef;
  llvm::SMTSolverRef smtSolver;
  // llvm::MapVector keeps insertion order for consistent iteration
  llvm::MapVector<SourceRef, Interval> constrainMemberRanges, computeMemberRanges;
  llvm::MapVector<SourceRef, UnreducedInterval> constrainMemberUnreducedRanges,
      computeMemberUnreducedRanges;
  // llvm::SetVector for the same reasons as above
  llvm::SetVector<ExpressionValue> constrainSolverConstraints, computeSolverConstraints;

  StructIntervals(mlir::ModuleOp m, component::StructDefOp s) : mod(m), structDef(s) {}
};

/* StructIntervalAnalysis */

class ModuleIntervalAnalysis;

class StructIntervalAnalysis : public StructAnalysis<StructIntervals, IntervalAnalysisContext> {
public:
  using StructAnalysis::StructAnalysis;
  ~StructIntervalAnalysis() override = default;

  bool inProgress(const IntervalAnalysisContext &ctx) const {
    return inProgressContexts.contains(ctx);
  }

  mlir::LogicalResult runAnalysis(
      mlir::DataFlowSolver &solver, mlir::AnalysisManager &am, const IntervalAnalysisContext &ctx
  ) override {
    if (inProgress(ctx)) {
      return mlir::failure();
    }
    inProgressContexts.insert(ctx);
    auto cleanup = llvm::scope_exit([this, &ctx] { inProgressContexts.erase(ctx); });

    auto computeRes = StructIntervals::compute(getModule(), getStruct(), solver, am, ctx);
    if (mlir::failed(computeRes)) {
      return mlir::failure();
    }
    setResult(ctx, std::move(*computeRes));
    return mlir::success();
  }

private:
  std::unordered_set<IntervalAnalysisContext> inProgressContexts;
};

/* ModuleIntervalAnalysis */

class ModuleIntervalAnalysis
    : public ModuleAnalysis<StructIntervals, IntervalAnalysisContext, StructIntervalAnalysis> {

public:
  // We set intraprocedural to false for the sake of the SourceRefAnalysis
  ModuleIntervalAnalysis(mlir::Operation *op)
      : ModuleAnalysis(op, mlir::DataFlowConfig().setInterprocedural(false)), ctx {} {
    ctx.smtSolver = llvm::CreateZ3Solver();
  }
  ~ModuleIntervalAnalysis() override = default;

  void setField(const Field &f) { ctx.field = f; }
  void setPropagateInputConstraints(bool prop) { ctx.propagateInputConstraints = prop; }
  void setTrackUnreducedIntervals(bool track) { ctx.trackUnreducedIntervals = track; }

protected:
  /// Reject opaque calls with shared component arguments before interval or SourceRef dataflow.
  mlir::LogicalResult validateInput(mlir::ModuleOp module) const override {
    return SourceRefAnalysis::validateInput(module);
  }

  void initializeSolver() override {
    ensure(ctx.hasField(), "field not set, could not generate analysis context");
    (void)solver.load<SourceRefAnalysis>();
    auto smtSolverRef = ctx.smtSolver;
    bool prop = ctx.propagateInputConstraints;
    bool track = ctx.trackUnreducedIntervals;
    ctx.intervalDFA =
        solver.load<IntervalDataFlowAnalysis, llvm::SMTSolverRef, const Field &, bool, bool>(
            std::move(smtSolverRef), ctx.getField(),
            std::move(prop), // NOLINT(performance-move-const-arg)
            std::move(track) // NOLINT(performance-move-const-arg)
        );
  }

  const IntervalAnalysisContext &getContext() const override {
    ensure(ctx.field.has_value(), "field not set, could not generate analysis context");
    return ctx;
  }

private:
  IntervalAnalysisContext ctx;
};

} // namespace llzk

namespace llvm {

template <> struct DenseMapInfo<llzk::ExpressionValue> {
  static unsigned getHashValue(const llzk::ExpressionValue &e) {
    return llzk::ExpressionValue::Hash {}(e);
  }
  static bool isEqual(const llzk::ExpressionValue &lhs, const llzk::ExpressionValue &rhs) {
    return lhs == rhs;
  }
};

} // namespace llvm
