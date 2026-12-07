//===-- ConstraintDependencyGraph.h -----------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#pragma once

#include "llzk/Analysis/AnalysisWrappers.h"
#include "llzk/Analysis/SourceRef.h"
#include "llzk/Analysis/SourceRefLattice.h"
#include "llzk/Analysis/SparseAnalysis.h"
#include "llzk/Dialect/Array/IR/Ops.h"

#include <mlir/Pass/AnalysisManager.h>

#include <llvm/ADT/EquivalenceClasses.h>
#include <llvm/ADT/SmallVector.h>

#include <bitset>
#include <functional>
#include <initializer_list>
#include <memory>

namespace mlir {

class DataFlowSolver;

} // namespace mlir

namespace llzk {

/// @brief The dataflow analysis that computes the set of references that
/// LLZK operations use and produce. The analysis is simple: any operation will
/// simply output a union of its input references, regardless of what type of
/// operation it performs, as the analysis is operator-insensitive.
class SourceRefAnalysis : public dataflow::SparseForwardDataFlowAnalysis<SourceRefLattice> {
  mlir::DataFlowSolver &dataflowSolver_;
  mlir::SymbolTableCollection tables;

public:
  using Lattice = SourceRefLattice;
  using OperandValues = mlir::DenseMap<mlir::Value, const Lattice *>;
  using Base = dataflow::SparseForwardDataFlowAnalysis<Lattice>;

  /// Keep the solver available for observation-point-aware scalar dependency queries.
  explicit SourceRefAnalysis(mlir::DataFlowSolver &dataflowSolver)
      : Base(dataflowSolver), dataflowSolver_(dataflowSolver) {}

  /// Diagnose opaque calls whose arguments contain shared component handles. Their unknown
  /// storage effects cannot be modeled, including when a handle is nested in an array or POD.
  /// Unresolved type variables are conservatively treated as possible component handles.
  /// Module analyses must validate input before running SourceRef dataflow.
  static mlir::LogicalResult validateInput(mlir::ModuleOp module);

  static const Lattice *getLattice(mlir::DataFlowSolver &solver, mlir::Value val);

  /// Return the storage references represented by `val` without replacing them with values
  /// written to those locations.
  static SourceRefLatticeValue getValueState(mlir::DataFlowSolver &solver, mlir::Value val);

  /// Return the logical dependencies of `val` by following known storage writes transitively.
  /// Expand array/POD contents at their definition; unwritten storage retains its address.
  /// Use the explicit observation overload to inspect an aggregate after subsequent writes.
  static SourceRefLatticeValue getDependencyState(mlir::DataFlowSolver &solver, mlir::Value val);

  /// Return array/POD contents before `before`; scalars and component handles keep their
  /// original SSA observation. Large and symbolic array contents use compact range references.
  static SourceRefLatticeValue
  getDependencyState(mlir::DataFlowSolver &solver, mlir::Value val, mlir::Operation *before);

  /// Return the logical dependencies of storage references as observed before `before`.
  static SourceRefLatticeValue getDependencyState(
      mlir::DataFlowSolver &solver, const SourceRefLatticeValue &refs, mlir::Operation *before
  );

  /// Return dependencies of the live selectors choosing a value, without its storage paths.
  static SourceRefLatticeValue getSelectDependencies(mlir::DataFlowSolver &solver, mlir::Value val);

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
  /// external. Arrays and PODs are copied at call boundaries. Only writes through
  /// component handles (including handles inside copied aggregates) affect caller storage.
  ///
  /// @param call The call operation being analyzed.
  /// @param operandLattices The current lattice states of @p call's arguments, in argument order.
  /// @param resultLattices The lattice states to update for @p call's results, in result order.
  void visitExternalCall(
      mlir::CallOpInterface call, mlir::ArrayRef<const Lattice *> operandLattices,
      mlir::ArrayRef<Lattice *> resultLattices
  ) override;

protected:
  void setToEntryState(Lattice *lattice) override;

  // Perform a standard union of operands into the results value.
  static mlir::ChangeResult fallbackOpUpdate(
      mlir::Operation *op, const OperandValues &operandVals, mlir::ArrayRef<Lattice *> results
  );

  // Create the references for either an array.read op or an array.extract op, which
  // operate very similarly: index into the first operand using a variable number
  // of provided indices.
  static SourceRefLatticeValue
  arraySubdivisionOpUpdate(array::ArrayAccessOpInterface op, const OperandValues &operandVals);

private:
  /// Resolve observations while guarding recurrences through loop-carried scalars.
  static SourceRefLatticeValue getObservedDependencies(
      mlir::DataFlowSolver &solver, mlir::Value val,
      llvm::SmallPtrSetImpl<mlir::Value> &activeLoopValues
  );
  static SourceRefLatticeValue getObservedDependenciesAt(
      mlir::DataFlowSolver &solver, mlir::Value val, mlir::Operation *before,
      llvm::SmallPtrSetImpl<mlir::Value> &activeLoopValues
  );
  /// Resolve the scalar dependencies choosing a value without projecting its storage address.
  static SourceRefLatticeValue getSelectDependencies(
      mlir::DataFlowSolver &solver, mlir::Value val,
      llvm::SmallPtrSetImpl<mlir::Value> &activeLoopValues
  );

  /// Prepare a write RHS without re-reading scalar storage at the consuming operation.
  SourceRefLatticeValue getStoredValue(mlir::Value value);

  /// Give a mutable aggregate read independent storage initialized from its observed contents.
  SourceRefLatticeValue recordReadCopy(mlir::Operation *op, const SourceRefLatticeValue &source);

  class StorageState;
  StorageState *getStorageState(mlir::Operation *op);
};

/// @brief Parameters and shared objects to pass to child analyses.
struct CDGAnalysisContext {
  bool runIntraprocedural = false;

  bool runIntraproceduralAnalysis() const { return runIntraprocedural; }

  friend bool operator==(const CDGAnalysisContext &a, const CDGAnalysisContext &b) = default;
};

} // namespace llzk

template <> struct std::hash<llzk::CDGAnalysisContext> {
  size_t operator()(const llzk::CDGAnalysisContext &c) const {
    return std::hash<bool> {}(c.runIntraprocedural);
  }
};

namespace llzk {

/// @brief A dependency graph of constraints enforced by an LLZK struct.
///
/// Mathematically speaking, a constraint dependency graph (CDG) is a transitive closure of
/// edges where there is an edge between signals `a` and `b` iff `a` and `b` appear in the same
/// constraint.
///
/// Less formally, a CDG is a set of signals that constrain one another through one or more emit
/// operations (`constrain.in` or `constrain.eq`). The CDG only indicate that signals are connected
/// by constraints, but do not include information about the type of computation that binds them
/// together.
///
/// For example, a CDG of the form `{{ %arg1, %arg2, %arg3[@foo] }}` means that `%arg1`, `%arg2`,
/// and member `@foo` of `%arg3`, are connected via some constraints. These constraints could take
/// the form of (in Circom notation):
///     `%arg1 + %arg3[@foo] === %arg2`
/// Or
///    `%arg2 === %arg2 / %arg3[@foo]`
/// Or any other form of constraint including those values.
///
/// The CDG also records information about constant values (e.g., felt.const) that are included in
/// constraints, but does not compute a transitive closure over constant values, as constant value
/// usage in constraints does not imply any dependency between signal values (e.g., constraints
/// `a + b === 0` and `c + d === 0` both use constant 0, but does not enforce a dependency between
/// `a`, `b`, `c`, and `d`).
class ConstraintDependencyGraph {
public:
  /// @brief Compute a ConstraintDependencyGraph (CDG)
  /// @param mod The LLZK-complaint module that is the parent of struct `s`.
  /// @param s The struct to compute the CDG for.
  /// @param solver A pre-configured DataFlowSolver. The liveness of the struct must
  /// already be computed in this solver in order for the constraint analysis to run.
  /// @param am A module-level analysis manager. This analysis manager needs to originate
  /// from a module-level analysis (i.e., for the `mod` module) so that analyses
  /// for other constraints can be queried via the getChildAnalysis method.
  /// @param ctx The analysis context.
  /// @return
  static mlir::FailureOr<ConstraintDependencyGraph> compute(
      mlir::ModuleOp mod, component::StructDefOp s, mlir::DataFlowSolver &solver,
      mlir::AnalysisManager &am, const CDGAnalysisContext &ctx
  );

  /// @brief Dumps the CDG to stderr.
  void dump() const;

  /// @brief Print the CDG to the specified output stream.
  /// @param os The LLVM/MLIR output stream.
  void print(mlir::raw_ostream &os) const;

  /// @brief Translate the SourceRefs in this CDG to that of a different
  /// context. Used to translate a CDG of a struct to a CDG for a called subcomponent.
  /// @param translation A vector of mappings of current reference prefix -> translated reference
  /// prefix.
  /// @param resolve Optional resolver receiving the matched original prefix and translated
  /// reference. The prefix distinguishes captured scalar dependencies from aggregate storage.
  /// @return A CDG that contains only translated references. Non-constant references with
  /// no translation are omitted. This omissions allows calling components to ignore internal
  /// references within subcomponents that are inaccessible to the caller.
  /// Paths through omitted references still connect their translated endpoints.
  /// These mappings describe dependencies and carry no proof of direct aliases.
  ConstraintDependencyGraph translate(
      const SourceRefRemappings &translation,
      const std::function<SourceRefLatticeValue(const SourceRef &, const SourceRef &)> &resolve = {}
  ) const;

  /// Translate dependencies and retain direct aliases through the subset of mappings proven
  /// to preserve source identity. Each translated alias must identify a single storage location.
  ConstraintDependencyGraph translate(
      const SourceRefRemappings &translation, const SourceRefRemappings &identityTranslations
  ) const;

  /// Braced identity mappings, including an empty set, select the identity-mapping overload.
  ConstraintDependencyGraph translate(
      const SourceRefRemappings &translation,
      std::initializer_list<SourceRefRemappings::value_type> identityTranslations
  ) const {
    return translate(translation, SourceRefRemappings(identityTranslations));
  }

  /// @brief Get the values that are connected to the given ref via emitted constraints.
  /// This method looks for constraints to the value in the ref and constraints to any
  /// prefix of this value.
  /// For example, if ref is an array element (foo[2]), this looks for constraints on
  /// foo[2] as well as foo, as arrays may be constrained in their entirety via constrain.in
  /// operations.
  /// @param ref
  /// @return The set of references that are connected to ref via constraints.
  SourceRefSet getConstrainingValues(const SourceRef &ref) const;

  const SourceRefLattice::Ref2Val &getRef2Val() const { return ref2Val; }

  ConstraintDependencyGraph(const ConstraintDependencyGraph &) = default;
  // LLVM's EquivalenceClasses is copied even when the rest of the graph is moved.
  // NOLINTNEXTLINE(bugprone-exception-escape,performance-noexcept-move-constructor)
  ConstraintDependencyGraph(ConstraintDependencyGraph &&) = default;
  ConstraintDependencyGraph &operator=(const ConstraintDependencyGraph &) = default;
  // NOLINTNEXTLINE(bugprone-exception-escape,performance-noexcept-move-constructor)
  ConstraintDependencyGraph &operator=(ConstraintDependencyGraph &&) = default;
  virtual ~ConstraintDependencyGraph() = default;

private:
  friend class ConstraintGroupTranslationTest;

  mlir::ModuleOp mod;
  // Using mutable because many operations are not const by default, even for "const"-like
  // operations, like "getName()", and this reduces const_casts.
  mutable component::StructDefOp structDef;
  CDGAnalysisContext ctx;

  // Transitive closure only over signals.
  llvm::EquivalenceClasses<SourceRef> signalSets;
  // Exact two-value equalities are tracked separately so query results can prefer logical inputs
  // over compiler-generated aggregate storage paths.
  llvm::EquivalenceClasses<SourceRef> directAliases;
  // Pairwise dependency edges retain the origin of relationships that an equivalence-class
  // closure would otherwise erase, especially for control-flow-selected aggregate alternatives.
  // A target's flag is true only when every contributing constraint proves that the source
  // and target array indices correspond, permitting per-element range narrowing.
  struct DependencyTargets {
    std::unordered_map<SourceRef, bool, SourceRef::Hash> pairs;
    llvm::SmallVector<unsigned, 1> groups;
  };
  std::unordered_map<SourceRef, DependencyTargets, SourceRef::Hash> dependencyEdges;
  // A constraint with three or more distinct signals connects all of them independently
  // of array index. Store its members once instead of creating an edge for every pair.
  std::vector<llvm::SmallVector<SourceRef>> dependencyGroups;
  // Dependencies recovered from empty conditional markers are weaker than emitted constraints.
  // Queries use them only when the selected output is itself constrained to both boolean values.
  std::unordered_map<SourceRef, SourceRefSet, SourceRef::Hash> conditionalDependencyEdges;
  // A simple set mapping of constants, as we do not want to compute a transitive closure over
  // constants.
  std::unordered_map<SourceRef, SourceRefSet, SourceRef::Hash> constantSets;

  // Bits 0 and 1 record equality to the corresponding literal, including through aliases.
  using BooleanEqualities = std::unordered_map<SourceRef, std::bitset<2>, SourceRef::Hash>;
  BooleanEqualities booleanEqualities;
  // Equalities between individual locations or corresponding array elements.
  llvm::EquivalenceClasses<SourceRef> equalityAliases;

  // Maps references to the values where they are found.
  SourceRefLattice::Ref2Val ref2Val;

  // Finalized graphs and their copies share an immutable index of constraint sources.
  struct QuerySourceIndex;
  std::shared_ptr<const QuerySourceIndex> queryIndex;
  void buildQueryIndex();

  /// Visit sources overlapping the selection, optionally including its descendants.
  void forEachQuerySource(
      const SourceRef &selection, bool includeDescendants,
      llvm::function_ref<void(const SourceRef &)> visit
  ) const;

  /// @brief Constructs an empty CDG. The CDG is populated using computeConstraints.
  /// @param m The parent LLZK-compliant module.
  /// @param s The struct to analyze.
  /// @param intraprocedural Whether the CDG represents and intra-procedural or inter-procedural
  /// analysis
  ConstraintDependencyGraph(mlir::ModuleOp m, component::StructDefOp s, const CDGAnalysisContext &c)
      : mod(m), structDef(s), ctx(c) {}

  /// @brief Runs the constraint analysis to compute a transitive closure over SourceRefs
  /// as operated over by emit operations.
  /// @param solver The pre-configured solver.
  /// @param am The module-level AnalysisManager.
  /// @return mlir::success() if no issues were encountered, mlir::failure() otherwise
  mlir::LogicalResult computeConstraints(mlir::DataFlowSolver &solver, mlir::AnalysisManager &am);

  /// Boolean evidence can follow literals and ranges. Direct aliases require exact storage.
  ConstraintDependencyGraph translateWithIdentities(
      const SourceRefRemappings &translation, const SourceRefRemappings &booleanIdentities,
      const SourceRefRemappings &storageIdentities,
      const std::function<SourceRefLatticeValue(const SourceRef &, const SourceRef &)> &resolve = {}
  ) const;

  /// Merge an edge, retaining index correspondence only if all occurrences prove it.
  void addDependencyEdge(const SourceRef &source, const SourceRef &target, bool elementwise);

  /// Translate an internal subobject through equal aggregates that cover its full selection.
  SourceRefSet translateInternalSubobject(
      const SourceRef &ref, llvm::function_ref<SourceRefSet(const SourceRef &)> translate
  ) const;

  /// Apply emitted literal equalities to the same locations named through other references.
  void propagateBooleanEqualities(BooleanEqualities &equalities) const;

  /// Find query locations constrained by both boolean literals and their equivalent locations.
  llvm::SmallVector<SourceRef> getBooleanConstrainedSelections(const SourceRef &query) const;

  /// Record the distinct signals of an emitted or translated constraint.
  void addDependencyGroup(llvm::ArrayRef<SourceRef> signals, bool elementwise = false);

  /// An unrestricted group overrides any elementwise edge between two of its members.
  void finalizeDependencyGroups();

  /// @brief Update the signalSets EquivalenceClasses based on the given
  /// emit operation. Relies on the caller to verify that `emitOp` is either
  /// an EmitEqualityOp or an EmitContainmentOp, as the logic for both is currently
  /// the same.
  /// @param solver The pre-configured solver.
  /// @param emitOp The emit operation that is creating a constraint.
  void walkConstrainOp(mlir::DataFlowSolver &solver, mlir::Operation *emitOp);
};

/// @brief An analysis wrapper around the ConstraintDependencyGraph for a given struct.
/// This analysis is a StructDefOp-level analysis that should not be directly
/// interacted with---rather, it is a utility used by the ConstraintDependencyGraphModuleAnalysis
/// that helps use MLIR's AnalysisManager to cache dependencies for sub-components.
class ConstraintDependencyGraphStructAnalysis
    : public StructAnalysis<ConstraintDependencyGraph, CDGAnalysisContext> {
public:
  using StructAnalysis::StructAnalysis;
  ~ConstraintDependencyGraphStructAnalysis() override = default;

  /// @brief Construct a CDG, using the module's analysis manager to query
  /// ConstraintDependencyGraph objects for nested components.
  mlir::LogicalResult runAnalysis(
      mlir::DataFlowSolver &solver, mlir::AnalysisManager &moduleAnalysisManager,
      const CDGAnalysisContext &ctx
  ) override;
};

/// @brief A module-level analysis for constructing ConstraintDependencyGraph objects for
/// all structs in the given LLZK module.
/// Control flow must use SCF. Any operation from the `cf` dialect anywhere in the module,
/// including helper functions and unreachable regions, is diagnosed before analysis begins.
/// Opaque calls receiving component handles, directly or in aggregates, are also unsupported.
class ConstraintDependencyGraphModuleAnalysis
    : public ModuleAnalysis<
          ConstraintDependencyGraph, CDGAnalysisContext, ConstraintDependencyGraphStructAnalysis> {

public:
  // We set the SourceRef analysis as intraprocedural so that calls are treated as "external"
  // calls, and we can leverage the `visitExternalCall` hook to translate `SourceRef`s
  // between function contexts.
  ConstraintDependencyGraphModuleAnalysis(mlir::Operation *op)
      : ModuleAnalysis(op, mlir::DataFlowConfig().setInterprocedural(false)) {}

  ~ConstraintDependencyGraphModuleAnalysis() override = default;

  void setIntraprocedural(bool runIntraprocedural) {
    ctx = {.runIntraprocedural = runIntraprocedural};
  }

protected:
  /// Reject unsupported control flow and opaque component effects before running dataflow.
  mlir::LogicalResult validateInput(mlir::ModuleOp module) const override;

  void initializeSolver() override { (void)solver.load<SourceRefAnalysis>(); }

  const CDGAnalysisContext &getContext() const override { return ctx; }

private:
  // This "intraprocedural" option is related to the CDG construction, not the dataflow analysis
  // itself.
  CDGAnalysisContext ctx = {.runIntraprocedural = false};
};

} // namespace llzk
