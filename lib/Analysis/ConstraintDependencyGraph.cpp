//===-- ConstraintDependencyGraph.cpp ---------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "llzk/Analysis/ConstraintDependencyGraph.h"

#include "llzk/Analysis/SourceRefLattice.h"
#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Constrain/IR/Ops.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Dialect/Polymorphic/IR/Types.h"
#include "llzk/Util/Hash.h"
#include "llzk/Util/SymbolHelper.h"
#include "llzk/Util/TypeHelper.h"

#include <mlir/Analysis/DataFlow/DeadCodeAnalysis.h>
#include <mlir/Analysis/DataFlow/DenseAnalysis.h>
#include <mlir/IR/Value.h>

#include <llvm/ADT/STLExtras.h>
#include <llvm/Support/Debug.h>

#include <numeric>
#include <unordered_set>

#define DEBUG_TYPE "llzk-cdg"

using namespace mlir;

namespace llzk {

using namespace array;
using namespace component;
using namespace constrain;
using namespace function;
using namespace pod;

namespace {

/// Extract array selections in the dimension order used by SourceRef::narrowRanges.
static SmallVector<SourceRefIndex> getReferenceArrayIndices(const SourceRef &ref) {
  SmallVector<SourceRefIndex> indices;
  llvm::copy_if(ref.getPath(), std::back_inserter(indices), [](const SourceRefIndex &index) {
    return index.isIndex() || index.isIndexRange();
  });
  return indices;
}

/// Match a descendant's prefix by overlap, allowing concrete indices inside queried ranges.
static bool hasOverlappingPrefix(const SourceRef &candidate, const SourceRef &prefix) {
  auto ancestor = FailureOr<SourceRef>(candidate);
  while (succeeded(ancestor) && ancestor->getPath().size() > prefix.getPath().size()) {
    ancestor = ancestor->getParentPrefix();
  }
  return succeeded(ancestor) && ancestor->overlaps(prefix);
}

/// Whether every location selected by inner is part of outer, including nested subobjects.
static bool containsSelection(const SourceRef &outer, const SourceRef &inner) {
  if (!hasOverlappingPrefix(inner, outer)) {
    return false;
  }

  // A matching member or concrete index is fully contained. For a ranged component,
  // an overlap only proves containment if it covers the entire inner range.
  return llvm::all_of(llvm::zip(outer.getPath(), inner.getPath()), [](const auto &indices) {
    const auto &[outerIndex, innerIndex] = indices;
    if (!innerIndex.isIndexRange()) {
      return true;
    }
    auto [low, high] = innerIndex.getIndexRange();
    if (!innerIndex.hasUnboundedUpperBound() && high == low + 1) {
      return true;
    }
    return outerIndex.intersect(innerIndex) == innerIndex;
  });
}

/// Prove correspondence only for single-source reads of the same SSA indices. Matching ranges
/// alone do not prove correspondence: independent loop variables can have identical bounds.
static bool haveCorrespondingArrayIndices(Operation *emitOp, DataFlowSolver &solver) {
  if (!llvm::isa<EmitEqualityOp>(emitOp) || emitOp->getNumOperands() != 2) {
    return false;
  }
  auto lhs = emitOp->getOperand(0).getDefiningOp<ReadArrayOp>();
  auto rhs = emitOp->getOperand(1).getDefiningOp<ReadArrayOp>();
  if (!lhs || !rhs || !llvm::equal(lhs.getIndices(), rhs.getIndices())) {
    return false;
  }
  for (ReadArrayOp read : {lhs, rhs}) {
    auto value = SourceRefAnalysis::getValueState(solver, read.getResult());
    if (!value.isSingleValue()) {
      return false;
    }
    auto indices = getArrayAccessIndices(read, [&solver](Value index) {
      return SourceRefAnalysis::getValueState(solver, index).getConstantValue();
    }, getStaticLoopIndexRange);
    if (!llvm::equal(indices, getReferenceArrayIndices(value.getSingleValue()))) {
      return false;
    }
  }
  return true;
}

/// A path through child-internal signals, with the endpoint selections it connects.
struct DependencyPath {
  SourceRef source, target;
  bool elementwise;

  auto operator<=>(const DependencyPath &) const = default;

  /// Append an edge whose source overlaps the current target. Only a proven elementwise
  /// relationship can carry the selection across either side of the join.
  std::optional<DependencyPath>
  extend(const SourceRef &nextSource, const SourceRef &nextTarget, bool nextElementwise) const {
    auto to = nextElementwise ? nextTarget.intersectElementwiseIndices(nextSource, target)
                              : std::optional(nextTarget);
    if (!to) {
      return std::nullopt;
    }
    auto from = elementwise
                    ? source.intersectElementwiseIndices(target, nextElementwise ? *to : nextSource)
                    : std::optional(source);
    if (!from) {
      return std::nullopt;
    }
    if (elementwise && nextElementwise) {
      // The surviving source indices are a subset of the target indices. Apply its tighter bound.
      to = to->intersectElementwiseIndices(nextSource, *from);
    }
    return DependencyPath {std::move(*from), std::move(*to), elementwise && nextElementwise};
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// SourceRefAnalysis
//===----------------------------------------------------------------------===//

const SourceRefAnalysis::Lattice *SourceRefAnalysis::getLattice(DataFlowSolver &solver, Value val) {
  return solver.lookupState<Lattice>(val);
}

SourceRefLatticeValue SourceRefAnalysis::getValueState(DataFlowSolver &solver, Value val) {
  if (const auto *state = getLattice(solver, val)) {
    return state->getValue();
  }
  return SourceRefLattice::getDefaultValue(val);
}

FailureOr<SourceRefLatticeValue>
SourceRefAnalysis::getWriteTargetState(DataFlowSolver &solver, Operation *op) {
  llvm::SmallDenseMap<Value, SourceRefLatticeValue, 4> operandVals;
  for (Value operand : op->getOperands()) {
    operandVals[operand] = getValueState(solver, operand);
  }

  SymbolTableCollection tables;
  if (auto memberRefOp = llvm::dyn_cast<MemberRefOpInterface>(op)) {
    if (!memberRefOp.isRead()) {
      auto memberOpRes = memberRefOp.getMemberDefOp(tables);
      ensure(succeeded(memberOpRes), "could not find member write");
      auto componentIt = operandVals.find(memberRefOp.getComponent());
      ensure(componentIt != operandVals.end(), "missing component lattice for member write");
      auto memberValsRes = componentIt->second.referenceMember(memberOpRes.value());
      ensure(succeeded(memberValsRes), "could not create SourceRef child for member write");
      return memberValsRes->first;
    }
  }

  if (auto podAccessOp = llvm::dyn_cast<PodAccessOpInterface>(op)) {
    if (!podAccessOp.isRead()) {
      auto podIt = operandVals.find(podAccessOp.getPodRef());
      ensure(podIt != operandVals.end(), "missing pod lattice for pod write");
      auto podValsRes = podIt->second.referencePodRecord(podAccessOp.getRecordNameAttr());
      ensure(succeeded(podValsRes), "could not create SourceRef child for pod write");
      return podValsRes->first;
    }
  }

  if (auto arrayAccessOp = llvm::dyn_cast<ArrayAccessOpInterface>(op)) {
    if (llvm::isa<WriteArrayOp, InsertArrayOp>(arrayAccessOp)) {
      auto array = arrayAccessOp.getArrRef();
      auto it = operandVals.find(array);
      ensure(it != operandVals.end(), "improperly constructed operandVals map");
      const auto &currVals = it->second;

      auto indices = getArrayAccessIndices(arrayAccessOp, [&](Value index) {
        auto idxIt = operandVals.find(index);
        ensure(idxIt != operandVals.end(), "improperly constructed operandVals map");
        return idxIt->second.getConstantValue();
      }, getStaticLoopIndexRange);

      auto newValsRes = currVals.extract(indices);
      ensure(succeeded(newValsRes), "could not create SourceRef child for array access");
      auto [newVals, _] = *newValsRes;
      if (llvm::isa<WriteArrayOp>(arrayAccessOp)) {
        ensure(newVals.isScalar(), "array write must produce a scalar value");
      }
      return newVals;
    }
  }

  return failure();
}

void SourceRefAnalysis::setToEntryState(Lattice *lattice) {
  if (Value value = lattice->getAnchor()) {
    if (auto arg = llvm::dyn_cast<BlockArgument>(value)) {
      Operation *parent = arg.getOwner()->getParentOp();
      if (llvm::isa_and_present<RegionBranchOpInterface>(parent) &&
          llvm::isa<ArrayType, StructType, PodType>(value.getType())) {
        // Region-branch arguments are aliases of their incoming aggregate storage. Giving them a
        // fresh root would make loop-carried writes unstable and would discard that identity.
        (void)lattice->setValue(SourceRefLatticeValue());
        return;
      }
    }
    (void)lattice->setValue(SourceRefLattice::getDefaultValue(value));
  }
}

LogicalResult SourceRefAnalysis::visitOperation(
    Operation *op, ArrayRef<const Lattice *> operands, ArrayRef<Lattice *> results
) {
  LLVM_DEBUG(llvm::dbgs() << "SourceRefAnalysis::visitOperation: " << *op << '\n');

  DenseMap<Value, const Lattice *> operandVals;
  for (auto [operand, lattice] : llvm::zip(op->getOperands(), operands)) {
    operandVals[operand] = lattice;
  }

  if (auto memberRefOp = llvm::dyn_cast<MemberRefOpInterface>(op)) {
    auto memberOpRes = memberRefOp.getMemberDefOp(tables);
    ensure(succeeded(memberOpRes), "could not find member read");
    auto memberValsRes =
        operandVals.at(memberRefOp.getComponent())->getValue().referenceMember(memberOpRes.value());
    ensure(succeeded(memberValsRes), "could not create SourceRef child for member reference");
    if (memberRefOp.isRead()) {
      auto [memberVals, _] = *memberValsRes;
      propagateIfChanged(results.front(), results.front()->setValue(memberVals));
    }
    return success();
  }

  if (auto podAccessOp = llvm::dyn_cast<PodAccessOpInterface>(op)) {
    auto podValsRes = operandVals.at(podAccessOp.getPodRef())
                          ->getValue()
                          .referencePodRecord(podAccessOp.getRecordNameAttr());
    ensure(succeeded(podValsRes), "could not create SourceRef child for pod reference");
    if (podAccessOp.isRead()) {
      auto [podVals, _] = *podValsRes;
      propagateIfChanged(results.front(), results.front()->setValue(podVals));
    }
    return success();
  }

  if (auto arrayAccessOp = llvm::dyn_cast<ArrayAccessOpInterface>(op)) {
    if (!results.empty()) {
      auto newVals = arraySubdivisionOpUpdate(arrayAccessOp, operandVals);
      propagateIfChanged(results.front(), results.front()->setValue(newVals));
    }
    return success();
  }

  if (auto createArray = llvm::dyn_cast<CreateArrayOp>(op)) {
    auto createArrayRes = createArray.getResult();
    const auto &elements = createArray.getElements();
    if (elements.empty()) {
      propagateIfChanged(
          results.front(),
          results.front()->setValue(SourceRef(llvm::cast<OpResult>(createArrayRes)))
      );
      return success();
    }

    SourceRefLatticeValue newArrayVal(createArray.getType().getShape());
    for (auto [i, element] : llvm::enumerate(elements)) {
      (void)newArrayVal.getElemFlatIdx(i).setValue(operandVals.at(element)->getValue());
    }
    propagateIfChanged(results.front(), results.front()->setValue(newArrayVal));
    return success();
  }

  if (auto newPod = llvm::dyn_cast<NewPodOp>(op)) {
    auto newPodValue = SourceRefLattice::getDefaultValue(newPod.getResult());
    propagateIfChanged(results.front(), results.front()->setValue(newPodValue));
    return success();
  }

  if (auto structNewOp = llvm::dyn_cast<CreateStructOp>(op)) {
    auto newStructValue = SourceRefLattice::getDefaultValue(structNewOp.getResult());
    propagateIfChanged(results.front(), results.front()->setValue(newStructValue));
    return success();
  }

  auto updated = fallbackOpUpdate(op, operandVals, results);
  for (Lattice *result : results) {
    propagateIfChanged(result, updated);
  }
  return success();
}

/// Return whether a value can carry shared component identity, including through value aggregates.
static bool containsComponentHandle(Type type) {
  // An unresolved type variable may be instantiated with a component handle or an aggregate
  // containing one, so its storage effects must also be treated conservatively.
  if (llvm::isa<StructType, polymorphic::TypeVarType>(type)) {
    return true;
  }
  if (auto array = llvm::dyn_cast<ArrayType>(type)) {
    return containsComponentHandle(array.getElementType());
  }
  if (auto pod = llvm::dyn_cast<PodType>(type)) {
    return llvm::any_of(pod.getRecords(), [](auto record) {
      return containsComponentHandle(record.getType());
    });
  }
  return false;
}

LogicalResult SourceRefAnalysis::validateInput(ModuleOp module) {
  auto result = module.walk([](Operation *op) -> WalkResult {
    auto call = llvm::dyn_cast<CallOpInterface>(op);
    if (!call || llvm::none_of(call.getArgOperands().getTypes(), containsComponentHandle)) {
      return WalkResult::advance();
    }
    auto callable = llvm::dyn_cast_if_present<CallableOpInterface>(call.resolveCallable());
    if (callable && callable.getCallableRegion()) {
      return WalkResult::advance();
    }
    return op->emitOpError(
        "cannot analyze an opaque call with component handles in its arguments; "
        "callee storage effects are unknown"
    );
  });
  return failure(result.wasInterrupted());
}

void SourceRefAnalysis::visitExternalCall(
    CallOpInterface call, ArrayRef<const Lattice *> operandLattices,
    ArrayRef<Lattice *> resultLattices
) {
  auto callable = dyn_cast_if_present<CallableOpInterface>(call.resolveCallable());
  if (!callable || !callable.getCallableRegion()) {
    // Call is truly external
    for (auto [result, lattice] : llvm::zip(call->getResults(), resultLattices)) {
      auto resultRef = SourceRefLattice::getSourceRef(result);
      ensure(succeeded(resultRef), "could not create external call SourceRef");
      propagateIfChanged(lattice, lattice->setValue(*resultRef));
    }
    return;
  }
  if (resultLattices.empty()) {
    // `verif.include` and other no-result call-like ops still need to be
    // treated as valid callable edges, but there are no results to
    // translate back to the caller.
    return;
  }
  // Call is to a defined function with a body, but it's treated as external so we
  // can translate the results based on the arguments.
  auto funcOpRes = resolveCallable<FuncDefOp>(tables, call);
  ensure(succeeded(funcOpRes), "could not lookup called function");
  auto funcOp = funcOpRes->get();

  const auto *predecessors = getOrCreateFor<mlir::dataflow::PredecessorState>(
      getProgramPointAfter(call), getProgramPointAfter(call)
  );
  // If not all return sites are known, then conservatively assume we can't
  // reason about the data-flow.
  if (!predecessors->allPredecessorsKnown()) {
    setAllToEntryStates(resultLattices);
    return;
  }
  const auto returnSites = predecessors->getKnownPredecessors();

  std::unordered_map<SourceRef, SourceRefLatticeValue, SourceRef::Hash> translation;
  for (auto [arg, lattice] : llvm::zip_equal(funcOp.getArguments(), operandLattices)) {
    translation[SourceRef(arg)] = lattice->getValue();
  }

  for (auto [result, resultLattice] : llvm::zip(call->getResults(), resultLattices)) {
    SourceRefLatticeValue combined;
    unsigned resultNum = result.getResultNumber();
    for (Operation *returnSite : returnSites) {
      auto retVal = static_cast<const Lattice *>(getLatticeElementFor(
                                                     getProgramPointAfter(call.getOperation()),
                                                     returnSite->getOperand(resultNum)
                                                 ))
                        ->getValue();
      auto [translatedVal, _] = retVal.translate(translation);
      (void)combined.update(translatedVal);
    }
    propagateIfChanged(resultLattice, resultLattice->setValue(combined));
  }
}

ChangeResult SourceRefAnalysis::fallbackOpUpdate(
    Operation *op, const OperandValues &operandVals, ArrayRef<Lattice *> results
) {
  auto updated = ChangeResult::NoChange;
  for (auto [res, lattice] : llvm::zip(op->getResults(), results)) {
    auto cur = SourceRefLattice::getDefaultValue(res);
    for (const auto &[_, opVal] : operandVals) {
      (void)cur.update(opVal->getValue());
    }
    updated |= lattice->setValue(cur);
  }
  return updated;
}

SourceRefLatticeValue SourceRefAnalysis::arraySubdivisionOpUpdate(
    ArrayAccessOpInterface arrayAccessOp, const OperandValues &operandVals
) {
  auto array = arrayAccessOp.getArrRef();
  auto it = operandVals.find(array);
  ensure(it != operandVals.end(), "improperly constructed operandVals map");
  const auto &currVals = it->second->getValue();

  auto indices = getArrayAccessIndices(arrayAccessOp, [&](Value index) {
    auto idxIt = operandVals.find(index);
    ensure(idxIt != operandVals.end(), "improperly constructed operandVals map");
    return idxIt->second->getValue().getConstantValue();
  }, getStaticLoopIndexRange);

  auto newValsRes = currVals.extract(indices);
  ensure(succeeded(newValsRes), "could not create SourceRef child for array access");
  auto [newVals, _] = *newValsRes;
  if (llvm::isa<ReadArrayOp, WriteArrayOp>(arrayAccessOp)) {
    ensure(newVals.isScalar(), "array read/write must produce a scalar value");
  }
  return newVals;
}

//===----------------------------------------------------------------------===//
// ConstraintDependencyGraph
//===----------------------------------------------------------------------===//

FailureOr<ConstraintDependencyGraph> ConstraintDependencyGraph::compute(
    ModuleOp m, StructDefOp s, DataFlowSolver &solver, AnalysisManager &am,
    const CDGAnalysisContext &ctx
) {
  ConstraintDependencyGraph cdg(m, s, ctx);
  if (cdg.computeConstraints(solver, am).failed()) {
    return failure();
  }
  return cdg;
}

void ConstraintDependencyGraph::dump() const { print(llvm::errs()); }

/// Print all constraints. Any element that is unconstrained is omitted.
void ConstraintDependencyGraph::print(llvm::raw_ostream &os) const {
  // the EquivalenceClasses::iterator is sorted, but the EquivalenceClasses::member_iterator is
  // not guaranteed to be sorted. So, we will sort members before printing them.
  // We also want to add the constant values into the printing.
  std::set<std::set<SourceRef>> sortedSets;
  for (const auto *entry : signalSets) {
    if (!entry->isLeader()) {
      continue;
    }

    auto members = signalSets.members(*entry);
    std::set<SourceRef> sortedMembers(members.begin(), members.end());

    // We only want to print sets with a size > 1, because size == 1 means the
    // signal is not in a constraint.
    if (sortedMembers.size() > 1) {
      sortedSets.insert(sortedMembers);
    }
  }
  // Add the constants in separately.
  for (const auto &[ref, constSet] : constantSets) {
    if (constSet.empty()) {
      continue;
    }
    std::set<SourceRef> sortedMembers(constSet.begin(), constSet.end());
    sortedMembers.insert(ref);
    sortedSets.insert(sortedMembers);
  }

  os << "ConstraintDependencyGraph { ";

  llvm::interleave(sortedSets, os, [&](const auto &members) {
    os << "\n    { ";
    llvm::interleaveComma(members, os);
    os << " }";
  }, ",");
  if (!sortedSets.empty()) {
    os << '\n';
  }

  os << "}\n";
}

LogicalResult
ConstraintDependencyGraph::computeConstraints(DataFlowSolver &solver, AnalysisManager &am) {
  // Fetch the constrain function. This is a required feature for all LLZK structs.
  FuncDefOp constrainFnOp = structDef.getConstrainFuncOp();
  ensure(
      constrainFnOp,
      "malformed struct " + Twine(structDef.getName()) + " must define a constrain function"
  );

  /**
   * Now, given the analysis, construct the CDG:
   * - Union all references based on solver results.
   * - Union all references based on nested dependencies.
   */

  // - Union all constraints from the analysis
  // This requires iterating over all of the emit operations
  constrainFnOp.walk([this, &solver](Operation *op) {
    if (!dataflow::isOperationLive(solver, op)) {
      return;
    }

    for (Value operand : op->getOperands()) {
      auto operandRefs = SourceRefAnalysis::getValueState(solver, operand).foldToScalar();
      for (const SourceRef &ref : operandRefs) {
        ref2Val[ref].insert(operand);
      }
    }
    for (Value result : op->getResults()) {
      auto resultRefs = SourceRefAnalysis::getValueState(solver, result).foldToScalar();
      for (const SourceRef &ref : resultRefs) {
        ref2Val[ref].insert(result);
      }
    }
    auto writeTargetState = SourceRefAnalysis::getWriteTargetState(solver, op);
    if (succeeded(writeTargetState)) {
      for (const SourceRef &ref : writeTargetState->foldToScalar()) {
        ref2Val[ref].insert(op);
      }
    }
    if (isa<EmitEqualityOp, EmitContainmentOp>(op)) {
      this->walkConstrainOp(solver, op);
    }
  });

  /**
   * Step two of the analysis is to traverse all of the constrain calls.
   * This is the nested analysis, basically.
   * Constrain functions don't return, so we don't need to compute "values" from
   * the call. We just need to see what constraints are generated here, and
   * add them to the transitive closures.
   */
  auto fnCallWalker = [this, &solver, &am](CallOp fnCall) mutable {
    if (!dataflow::isOperationLive(solver, fnCall.getOperation())) {
      return;
    }
    auto res = resolveCallable<FuncDefOp>(tables, fnCall);
    ensure(succeeded(res), "could not resolve constrain call");

    auto fn = res->get();
    if (!fn.isStructConstrain()) {
      return;
    }
    // Nested
    auto calledStruct = fn.getOperation()->getParentOfType<StructDefOp>();
    SourceRefRemappings translations;

    // Map fn parameters to args in the call op
    for (auto [arg, operand] : llvm::zip_equal(fn.getArguments(), fnCall.getArgOperands())) {
      translations.emplace_back(SourceRef(arg), SourceRefAnalysis::getValueState(solver, operand));
    }
    auto &childAnalysis =
        am.getChildAnalysis<ConstraintDependencyGraphStructAnalysis>(calledStruct);
    if (!childAnalysis.constructed(ctx)) {
      ensure(
          succeeded(childAnalysis.runAnalysis(solver, am, {.runIntraprocedural = false})),
          "could not construct CDG for child struct"
      );
    }
    auto translatedCDG = childAnalysis.getResult(ctx).translate(translations);
    // Update the refMap with the translation
    const auto &translatedRef2Val = translatedCDG.getRef2Val();
    ref2Val.insert(translatedRef2Val.begin(), translatedRef2Val.end());

    // Now, union sets based on the translation
    // We should be able to just merge what is in the translatedCDG to the current CDG
    auto &tSets = translatedCDG.signalSets;
    for (const auto *entry : tSets) {
      if (!entry->isLeader()) {
        continue;
      }
      auto leader = entry->getData();
      for (const SourceRef &member : tSets.members(*entry)) {
        signalSets.unionSets(leader, member);
      }
    }
    for (const auto &[source, targets] : translatedCDG.dependencyEdges) {
      for (const auto &[target, elementwise] : targets) {
        addDependencyEdge(source, target, elementwise);
      }
    }
    // And update the constant sets
    for (auto &[ref, constSet] : translatedCDG.constantSets) {
      constantSets[ref].insert(constSet.begin(), constSet.end());
    }
  };
  if (!ctx.runIntraproceduralAnalysis()) {
    constrainFnOp.walk(fnCallWalker);
  }

  return success();
}

void ConstraintDependencyGraph::addDependencyEdge(
    const SourceRef &source, const SourceRef &target, bool elementwise
) {
  auto [it, inserted] = dependencyEdges[source].try_emplace(target, elementwise);
  if (!inserted) {
    it->second &= elementwise;
  }
}

void ConstraintDependencyGraph::walkConstrainOp(mlir::DataFlowSolver &solver, Operation *emitOp) {
  std::vector<SourceRef> signalUsages, constUsages;

  for (auto operand : emitOp->getOperands()) {
    auto latticeVal = SourceRefAnalysis::getValueState(solver, operand);
    for (const auto &ref : latticeVal.foldToScalar()) {
      if (ref.isConstant()) {
        constUsages.push_back(ref);
      } else {
        signalUsages.push_back(ref);
      }
    }
  }

  // Compute a transitive closure over the signals.
  if (!signalUsages.empty()) {
    const bool elementwise = haveCorrespondingArrayIndices(emitOp, solver);
    for (const SourceRef &lhs : signalUsages) {
      for (const SourceRef &rhs : signalUsages) {
        if (lhs != rhs) {
          addDependencyEdge(lhs, rhs, elementwise);
        }
      }
    }
    auto leader = signalSets.getOrInsertLeaderValue(signalUsages.front());
    for (const SourceRef &signal : llvm::drop_begin(signalUsages)) {
      signalSets.unionSets(leader, signal);
    }
  }
  // Also update constant references for each value.
  for (auto &sig : signalUsages) {
    constantSets[sig].insert(constUsages.begin(), constUsages.end());
  }
}

ConstraintDependencyGraph
ConstraintDependencyGraph::translate(SourceRefRemappings translation) const {
  ConstraintDependencyGraph res(mod, structDef, ctx);
  for (const auto *entry : signalSets) {
    if (!entry->isLeader()) {
      continue;
    }
    // translate everything in this set first
    std::vector<SourceRef> translatedSignals, translatedConsts;
    for (const SourceRef &member : signalSets.members(*entry)) {
      auto translated = translateRef(member, translation);
      if (translated.empty()) {
        continue;
      }
      for (const auto &ref : translated) {
        if (ref.isConstant()) {
          translatedConsts.push_back(ref);
        } else {
          translatedSignals.push_back(ref);
        }
      }
      // Also add the constants from the original CDG
      if (auto it = constantSets.find(member); it != constantSets.end()) {
        const auto &origConstSet = it->second;
        translatedConsts.insert(translatedConsts.end(), origConstSet.begin(), origConstSet.end());
      }
    }

    if (translatedSignals.empty()) {
      continue;
    }

    // Now we can insert the translated signals
    auto leader = translatedSignals.front();
    res.signalSets.insert(leader);
    for (const SourceRef &signal : llvm::drop_begin(translatedSignals)) {
      res.signalSets.insert(signal);
      res.signalSets.unionSets(leader, signal);
    }

    // And update the constant references
    for (auto &ref : translatedSignals) {
      res.constantSets[ref].insert(translatedConsts.begin(), translatedConsts.end());
    }
  }

  // Contract untranslated vertices, retaining paths between caller-visible endpoints.
  auto translateEdges = [&translation, &res](const auto &edges) {
    for (const auto &[source, targets] : edges) {
      auto translatedSources = translateRef(source, translation);
      if (translatedSources.empty()) {
        continue;
      }
      std::set<DependencyPath> visitedInternal;
      SmallVector<DependencyPath> pending;
      for (const auto &[target, elementwise] : targets) {
        pending.push_back({source, target, elementwise});
      }
      while (!pending.empty()) {
        auto path = pending.pop_back_val();
        auto translatedTargets = translateRef(path.target, translation);
        if (translatedTargets.empty()) {
          if (!visitedInternal.insert(path).second) {
            continue;
          }
          for (const auto &[nextSource, nextTargets] : edges) {
            if (!path.target.overlaps(nextSource)) {
              continue;
            }
            for (const auto &[nextTarget, nextElementwise] : nextTargets) {
              if (auto next = path.extend(nextSource, nextTarget, nextElementwise)) {
                pending.push_back(std::move(*next));
              }
            }
          }
          continue;
        }
        std::optional<SourceRefSet> narrowedSources;
        if (path.source != source) {
          narrowedSources = translateRef(path.source, translation);
        }
        const auto &sources = narrowedSources ? *narrowedSources : translatedSources;
        for (const SourceRef &translatedSource : sources) {
          for (const SourceRef &translatedTarget : translatedTargets) {
            if (!translatedSource.isConstant() && !translatedTarget.isConstant() &&
                translatedSource != translatedTarget) {
              // Prefix translation may add or remove array dimensions. Preserve the proof
              // only when both endpoints retain their original array selections.
              res.addDependencyEdge(
                  translatedSource, translatedTarget,
                  path.elementwise &&
                      getReferenceArrayIndices(path.source) ==
                          getReferenceArrayIndices(translatedSource) &&
                      getReferenceArrayIndices(path.target) ==
                          getReferenceArrayIndices(translatedTarget)
              );
            }
          }
        }
      }
    }
  };
  translateEdges(dependencyEdges);

  // Translate ref2Val as well
  for (const auto &[ref, vals] : ref2Val) {
    for (const auto &translatedRef : translateRef(ref, translation)) {
      res.ref2Val[translatedRef].insert(vals.begin(), vals.end());
    }
  }

  return res;
}

SourceRefSet ConstraintDependencyGraph::getConstrainingValues(const SourceRef &ref) const {
  SourceRefSet res;
  SourceRefSet visited;
  SmallVector<SourceRef> worklist = {ref};

  // Overlapping aggregate ranges can bridge otherwise distinct equivalence sets. Follow those
  // bridges transitively so that, for example, `out[2] == child.out[2]` and a child constraint on
  // `child.out[0:N]` connect `out[2]` to the child's inputs.
  while (!worklist.empty()) {
    const SourceRef selection = worklist.pop_back_val();
    if (!visited.insert(selection).second) {
      continue;
    }
    const bool includeDescendants = llvm::isa<ArrayType, StructType, PodType>(selection.getType());
    auto currRef = FailureOr<SourceRef>(selection);
    while (succeeded(currRef)) {
      // Visiting a parent for its constraints does not select its other descendants.
      // Keep parents out of visited so a later edge can still select the whole aggregate.
      const bool expandDescendants = includeDescendants && *currRef == selection;

      for (const auto &[source, targets] : dependencyEdges) {
        if ((!source.overlaps(*currRef) &&
             !(expandDescendants && hasOverlappingPrefix(source, *currRef)))) {
          continue;
        }
        if (auto constIt = constantSets.find(source); constIt != constantSets.end()) {
          res.insert(constIt->second.begin(), constIt->second.end());
        }
        for (const auto &[target, elementwise] : targets) {
          auto narrowed = elementwise ? target.intersectElementwiseIndices(source, *currRef)
                                      : std::optional(target);
          if (!narrowed) {
            continue;
          }
          if (!visited.contains(*narrowed)) {
            worklist.push_back(*narrowed);
          }
          if (!containsSelection(ref, *narrowed) && !containsSelection(*narrowed, ref)) {
            res.insert(*narrowed);
          }
          auto constIt = constantSets.find(target);
          if (constIt != constantSets.end()) {
            res.insert(constIt->second.begin(), constIt->second.end());
          }
        }
      }

      for (const auto &[constantSource, constants] : constantSets) {
        if ((constantSource.overlaps(*currRef) ||
             (expandDescendants && hasOverlappingPrefix(constantSource, *currRef)))) {
          res.insert(constants.begin(), constants.end());
        }
      }
      // Constraints on a parent also constrain aggregate-valued and scalar descendants.
      currRef = currRef->getParentPrefix();
    }
  }

  return res;
}

//===----------------------------------------------------------------------===//
// ConstraintDependencyGraphModuleAnalysis
//===----------------------------------------------------------------------===//

LogicalResult ConstraintDependencyGraphModuleAnalysis::validateInput(ModuleOp module) const {
  if (failed(SourceRefAnalysis::validateInput(module))) {
    return failure();
  }
  auto result = module.walk([](Operation *op) -> WalkResult {
    if (op->getName().getDialectNamespace() == "cf") {
      return op->emitOpError(
          "constraint dependency graph analysis requires SCF control flow; "
          "operations from the 'cf' dialect are unsupported"
      );
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

//===----------------------------------------------------------------------===//
// ConstraintDependencyGraphStructAnalysis
//===----------------------------------------------------------------------===//

LogicalResult ConstraintDependencyGraphStructAnalysis::runAnalysis(
    DataFlowSolver &solver, AnalysisManager &moduleAnalysisManager, const CDGAnalysisContext &ctx
) {
  auto result = ConstraintDependencyGraph::compute(
      getModule(), getStruct(), solver, moduleAnalysisManager, ctx
  );
  if (failed(result)) {
    return failure();
  }
  setResult(ctx, std::move(*result));
  return success();
}

} // namespace llzk
