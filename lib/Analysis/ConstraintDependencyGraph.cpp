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
#include "llzk/Dialect/Array/Util/ArrayTypeHelper.h"
#include "llzk/Dialect/Constrain/IR/Ops.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Dialect/Polymorphic/IR/Types.h"
#include "llzk/Util/Compare.h"
#include "llzk/Util/Hash.h"
#include "llzk/Util/SymbolHelper.h"
#include "llzk/Util/TypeHelper.h"

#include <mlir/Analysis/DataFlow/DeadCodeAnalysis.h>
#include <mlir/Analysis/DataFlow/DenseAnalysis.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Utils/IndexingUtils.h>
#include <mlir/IR/Value.h>

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallBitVector.h>
#include <llvm/Support/Debug.h>

#include <map>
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

static bool hasIndexRange(const SourceRef &ref) {
  return llvm::any_of(ref.getPath(), [](const SourceRefIndex &i) { return i.isIndexRange(); });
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

/// A constant-index read of a fresh array with only read uses still names its initializer.
static Value getReadOnlyInitializer(ReadArrayOp read) {
  auto array = read.getArrRef().getDefiningOp<CreateArrayOp>();
  if (!array || array.getElements().empty() || !array.getType().hasStaticShape() ||
      !llvm::all_of(array->getUsers(), [](Operation *user) { return isa<ReadArrayOp>(user); })) {
    return {};
  }
  auto indices = llvm::to_vector(read.getIndices());
  auto index = ArrayIndexGen::from(array.getType()).linearize(ArrayRef<Value>(indices));
  return index ? array.getElements()[checkedCast<size_t>(*index)] : Value();
}

/// Return the literal or storage location named by an operand. A calculation may have a
/// single source too (for example x + x), so trace only direct reads back to that source.
static std::optional<SourceRef> getDirectReference(DataFlowSolver &solver, Value value) {
  auto state = SourceRefAnalysis::getValueState(solver, value);
  if (!state.isSingleValue()) {
    return std::nullopt;
  }
  const SourceRef &ref = state.getSingleValue();
  Value root = ref.isConstant() ? *ref.getConstant() : *ref.getRoot();
  while (value != root) {
    auto *read = value.getDefiningOp();
    if (auto arrayRead = llvm::dyn_cast_if_present<ReadArrayOp>(read)) {
      if (Value initializer = getReadOnlyInitializer(arrayRead)) {
        value = initializer;
        continue;
      }
    }
    if (!llvm::isa_and_present<MemberReadOp, ReadPodOp, ReadArrayOp, ExtractArrayOp>(read)) {
      return std::nullopt;
    }
    value = read->getOperand(0);
  }
  return ref;
}

/// Map exact child locations to the values they denote at this call.
static void mapDirectCallOperand(
    DataFlowSolver &solver, BlockArgument arg, Value operand, SourceRefRemappings &identities
) {
  if (auto ref = getDirectReference(solver, operand)) {
    identities.emplace_back(SourceRef(arg), SourceRefLatticeValue(*ref));
    return;
  }
  auto array = operand.getDefiningOp<CreateArrayOp>();
  if (!array || array.getElements().empty() || !array.getType().hasStaticShape()) {
    return;
  }
  auto isRead = [](Operation *user) {
    return isa<ReadArrayOp, ArrayLengthOp, EmitEqualityOp, EmitContainmentOp>(user);
  };
  // Extracts and calls copy the caller's array. The callee must read its own copy directly.
  if (!llvm::all_of(
          array->getUsers(),
          [&](Operation *user) { return isRead(user) || isa<ExtractArrayOp, CallOp>(user); }
      ) ||
      !llvm::all_of(arg.getUsers(), isRead)) {
    return;
  }
  auto strides = mlir::computeStrides(array.getType().getShape());
  for (auto [i, element] : llvm::enumerate(array.getElements())) {
    if (auto ref = getDirectReference(solver, element)) {
      auto indices = mlir::delinearize(checkedCast<int64_t>(i), strides);
      SourceRef::Path path(indices.begin(), indices.end());
      identities.emplace_back(SourceRef(arg, std::move(path)), SourceRefLatticeValue(*ref));
    }
  }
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

/// Whether a translated endpoint has a signal that its caller can query.
static bool hasSignal(const SourceRefSet &refs) {
  return llvm::any_of(refs, [](const SourceRef &ref) { return !ref.isConstant(); });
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

/// Collect POD record positions used to distinguish indexed aggregate alternatives.
static llvm::SmallVector<std::pair<uint64_t, uint64_t>>
getAggregateAlternativeOrdinals(const SourceRef &ref) {
  llvm::SmallVector<std::pair<uint64_t, uint64_t>> result;
  auto root = ref.getRoot();
  if (failed(root)) {
    return result;
  }
  Type currentType = root->getType();
  for (const SourceRefIndex &index : ref.getPath()) {
    if (index.isMember()) {
      currentType = index.getMember().getType();
      continue;
    }
    if (index.isPodRecord()) {
      auto podType = llvm::dyn_cast<PodType>(currentType);
      if (!podType) {
        continue;
      }
      auto records = podType.getRecords();
      for (auto [ordinal, record] : llvm::enumerate(records)) {
        if (record.getName() == index.getPodRecordNameAttr()) {
          result.emplace_back(ordinal, records.size());
          currentType = record.getType();
          break;
        }
      }
      continue;
    }
    if (index.isIndex() || index.isIndexRange()) {
      if (auto arrayType = llvm::dyn_cast<ArrayType>(currentType)) {
        currentType = arrayType.getElementType();
      }
    }
  }
  return result;
}

/// Check whether a POD alternative matches the selected aggregate element.
static bool isCompatibleIndexedAlternative(const SourceRef &candidate, const SourceRef &selection) {
  llvm::SmallVector<std::pair<uint64_t, uint64_t>> selectedIndices;
  auto root = selection.getRoot();
  if (failed(root)) {
    return true;
  }
  Type currentType = root->getType();
  for (const SourceRefIndex &index : selection.getPath()) {
    if (index.isMember()) {
      currentType = index.getMember().getType();
      continue;
    }
    if (index.isPodRecord()) {
      if (auto podType = llvm::dyn_cast<PodType>(currentType)) {
        for (auto record : podType.getRecords()) {
          if (record.getName() == index.getPodRecordNameAttr()) {
            currentType = record.getType();
            break;
          }
        }
      }
      continue;
    }
    if (auto arrayType = llvm::dyn_cast<ArrayType>(currentType)) {
      if (index.isIndex()) {
        selectedIndices.emplace_back(
            static_cast<uint64_t>(static_cast<int64_t>(index.getIndex())), arrayType.getDimSize(0)
        );
      }
      currentType = arrayType.getElementType();
    }
  }

  for (auto [ordinal, alternativeCount] : getAggregateAlternativeOrdinals(candidate)) {
    for (auto [selected, dimensionSize] : selectedIndices) {
      if (alternativeCount == dimensionSize && ordinal != selected) {
        return false;
      }
    }
  }
  return true;
}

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

/// Index paths by storage root and successive members or array selections. Concrete array
/// coordinates are ordered so a slice visits only the concrete children in its interval.
struct ConstraintDependencyGraph::QuerySourceIndex {
  struct Node {
    struct RangeEntry {
      const SourceRefIndex *range;
      const Node *child;
      const SourceRefIndex *maxEnd;
    };
    SmallVector<SourceRef, 1> sources;
    std::map<llvm::DynamicAPInt, Node> elements;
    std::unordered_map<SourceRefIndex, Node, SourceRefIndex::Hash> fieldsAndRanges;
    SmallVector<RangeEntry, 0> ranges;

    /// Each middle entry records the furthest upper bound in its subtree.
    static const SourceRefIndex &indexRanges(MutableArrayRef<RangeEntry> subtree) {
      size_t middle = subtree.size() / 2;
      auto &entry = subtree[middle];
      entry.maxEnd = entry.range;
      for (auto branch : {subtree.take_front(middle), subtree.drop_front(middle + 1)}) {
        if (branch.empty()) {
          continue;
        }
        const SourceRefIndex &other = indexRanges(branch);
        if (!entry.maxEnd->hasUnboundedUpperBound() &&
            (other.hasUnboundedUpperBound() ||
             entry.maxEnd->getIndexRange().second < other.getIndexRange().second)) {
          entry.maxEnd = &other;
        }
      }
      return *entry.maxEnd;
    }

    void finalize() {
      for (auto &[_, child] : elements) {
        child.finalize();
      }
      for (auto &[index, child] : fieldsAndRanges) {
        child.finalize();
        if (fieldsAndRanges.size() > 1 && index.isIndexRange() && index.overlaps(index)) {
          ranges.push_back({&index, &child, nullptr});
        }
      }
      if (!ranges.empty()) {
        llvm::sort(ranges, [](const RangeEntry &lhs, const RangeEntry &rhs) {
          return lhs.range->getIndexRange().first < rhs.range->getIndexRange().first;
        });
        indexRanges(ranges);
      }
    }

    /// Prune subtrees ending before the selection or starting beyond it.
    static void visitRanges(
        ArrayRef<RangeEntry> subtree, const SourceRefIndex &query, const llvm::DynamicAPInt &low,
        llvm::function_ref<void(const Node &)> visitChild
    ) {
      if (subtree.empty()) {
        return;
      }
      size_t middle = subtree.size() / 2;
      const auto &entry = subtree[middle];
      const auto first = subtree.front().range->getIndexRange().first;
      if ((!entry.maxEnd->hasUnboundedUpperBound() &&
           entry.maxEnd->getIndexRange().second <= low) ||
          (query.isIndex()
               ? first > low
               : !query.hasUnboundedUpperBound() && first >= query.getIndexRange().second)) {
        return;
      }
      if (entry.range->overlaps(query)) {
        visitChild(*entry.child);
      }
      visitRanges(subtree.take_front(middle), query, low, visitChild);
      visitRanges(subtree.drop_front(middle + 1), query, low, visitChild);
    }

    void visit(
        ArrayRef<SourceRefIndex> path, bool includeDescendants,
        llvm::function_ref<void(const SourceRef &)> fn
    ) const {
      if (path.empty()) {
        llvm::for_each(sources, fn);
        if (includeDescendants) {
          for (const auto &[_, child] : elements) {
            child.visit({}, true, fn);
          }
          for (const auto &[_, child] : fieldsAndRanges) {
            child.visit({}, true, fn);
          }
        }
        return;
      }

      const auto &index = path.front();
      auto visitChild = [&](const Node &child) {
        child.visit(path.drop_front(), includeDescendants, fn);
      };
      if (!index.isIndex() && !index.isIndexRange()) {
        if (auto it = fieldsAndRanges.find(index); it != fieldsAndRanges.end()) {
          visitChild(it->second);
        }
        return;
      }
      if (index.isIndex()) {
        if (auto it = elements.find(index.getIndex()); it != elements.end()) {
          visitChild(it->second);
        }
      } else {
        auto [low, high] = index.getIndexRange();
        if (!index.hasUnboundedUpperBound() && low >= high) {
          return;
        }
        for (auto it = elements.lower_bound(low);
             it != elements.end() && (index.hasUnboundedUpperBound() || it->first < high); ++it) {
          visitChild(it->second);
        }
      }
      if (fieldsAndRanges.size() == 1) {
        const auto &[candidate, child] = *fieldsAndRanges.begin();
        if (candidate.overlaps(index)) {
          visitChild(child);
        }
      } else if (!ranges.empty()) {
        visitRanges(
            ranges, index, index.isIndex() ? index.getIndex() : index.getIndexRange().first,
            visitChild
        );
      }
    }
  };
  DenseMap<llvm::PointerUnion<Value, Operation *>, Node> roots;

  void insert(const SourceRef &source) {
    Node *node = &roots[source.getOverlapRoot()];
    for (const SourceRefIndex &index : source.getPath()) {
      node = index.isIndex() ? &node->elements[index.getIndex()] : &node->fieldsAndRanges[index];
    }
    node->sources.push_back(source);
  }
};

void ConstraintDependencyGraph::buildQueryIndex() {
  finalizeDependencyGroups();
  auto index = std::make_shared<QuerySourceIndex>();
  for (const auto &[source, _] : dependencyEdges) {
    index->insert(source);
  }
  for (const auto &[source, _] : conditionalDependencyEdges) {
    if (!dependencyEdges.contains(source)) {
      index->insert(source);
    }
  }
  for (const auto &[source, constants] : constantSets) {
    if (!constants.empty() && !dependencyEdges.contains(source) &&
        !conditionalDependencyEdges.contains(source)) {
      index->insert(source);
    }
  }
  for (const auto &[source, _] : booleanEqualities) {
    if (!dependencyEdges.contains(source) && !conditionalDependencyEdges.contains(source) &&
        !constantSets.contains(source)) {
      index->insert(source);
    }
  }
  for (const auto *entry : equalityAliases) {
    const SourceRef &source = entry->getData();
    if (!dependencyEdges.contains(source) && !conditionalDependencyEdges.contains(source) &&
        !constantSets.contains(source) && !booleanEqualities.contains(source)) {
      index->insert(source);
    }
  }
  for (auto &[_, root] : index->roots) {
    root.finalize();
  }
  queryIndex = std::move(index);
}

void ConstraintDependencyGraph::forEachQuerySource(
    const SourceRef &selection, bool includeDescendants,
    llvm::function_ref<void(const SourceRef &)> visit
) const {
  if (auto it = queryIndex->roots.find(selection.getOverlapRoot()); it != queryIndex->roots.end()) {
    it->second.visit(selection.getPath(), includeDescendants, visit);
  }
}

FailureOr<ConstraintDependencyGraph> ConstraintDependencyGraph::compute(
    ModuleOp m, StructDefOp s, DataFlowSolver &solver, AnalysisManager &am,
    const CDGAnalysisContext &ctx
) {
  ConstraintDependencyGraph cdg(m, s, ctx);
  if (cdg.computeConstraints(solver, am).failed()) {
    return failure();
  }
  cdg.buildQueryIndex();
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
  SymbolTableCollection tables;
  auto fnCallWalker = [this, &solver, &am, &tables](CallOp fnCall) mutable {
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
    SourceRefRemappings translations, identityTranslations;

    // Map fn parameters to args in the call op
    for (auto [arg, operand] : llvm::zip_equal(fn.getArguments(), fnCall.getArgOperands())) {
      translations.emplace_back(SourceRef(arg), SourceRefAnalysis::getValueState(solver, operand));
      mapDirectCallOperand(solver, arg, operand, identityTranslations);
    }
    auto &childAnalysis =
        am.getChildAnalysis<ConstraintDependencyGraphStructAnalysis>(calledStruct);
    if (!childAnalysis.constructed(ctx)) {
      ensure(
          succeeded(childAnalysis.runAnalysis(solver, am, {.runIntraprocedural = false})),
          "could not construct CDG for child struct"
      );
    }
    const auto &childGraph = childAnalysis.getResult(ctx);
    auto translatedCDG = childGraph.translate(translations, identityTranslations);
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
      for (const auto &[target, elementwise] : targets.pairs) {
        addDependencyEdge(source, target, elementwise);
      }
    }
    for (const auto &group : translatedCDG.dependencyGroups) {
      addDependencyGroup(group);
    }
    for (const auto &[source, targets] : translatedCDG.conditionalDependencyEdges) {
      conditionalDependencyEdges[source].insert(targets.begin(), targets.end());
    }
    for (const auto *entry : translatedCDG.equalityAliases) {
      if (entry->isLeader()) {
        for (const SourceRef &member : translatedCDG.equalityAliases.members(*entry)) {
          equalityAliases.unionSets(entry->getData(), member);
        }
      }
    }
    for (const auto &[ref, literals] : translatedCDG.booleanEqualities) {
      booleanEqualities[ref] |= literals;
    }
    // A ranged equality applies to each covered initializer, even though its path does
    // not exactly match the concrete index used in the identity translation.
    for (const auto &[element, replacement] : identityTranslations) {
      const SourceRef &initializer = replacement.getSingleValue();
      if (element.getPath().empty() || !initializer.isRooted()) {
        continue;
      }
      childGraph.forEachQuerySource(
          element, /*includeDescendants=*/true, [&](const SourceRef &source) {
        auto it = childGraph.booleanEqualities.find(source);
        if (it != childGraph.booleanEqualities.end() && !source.isValidPrefix(element)) {
          auto suffix = source.getPath().drop_front(element.getPath().size());
          booleanEqualities[initializer.withSuffix(suffix)] |= it->second;
        }
      }
      );
    }
    auto &translatedAliases = translatedCDG.directAliases;
    for (const auto *leaderIt : translatedAliases) {
      if (!leaderIt->isLeader()) {
        continue;
      }
      const SourceRef &leader = leaderIt->getData();
      for (const SourceRef &member : translatedAliases.members(*leaderIt)) {
        directAliases.unionSets(leader, member);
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

  propagateBooleanEqualities(booleanEqualities);
  return success();
}

void ConstraintDependencyGraph::propagateBooleanEqualities(BooleanEqualities &equalities) const {
  if (equalityAliases.empty() || equalities.empty()) {
    return;
  }
  SmallVector<const SourceRef *> indexedAliases, rangedAliases;
  for (const auto *entry : equalityAliases) {
    const SourceRef &alias = entry->getData();
    if (!getReferenceArrayIndices(alias).empty()) {
      indexedAliases.push_back(&alias);
      if (hasIndexRange(alias)) {
        rangedAliases.push_back(&alias);
      }
    }
  }
  SmallVector<SourceRef> pending;
  for (const auto &[ref, _] : equalities) {
    pending.push_back(ref);
  }
  BooleanEqualities propagatedClasses;
  while (!pending.empty()) {
    SourceRef selected = pending.pop_back_val();
    const auto literals = equalities.at(selected);
    auto propagateClass = [&](const SourceRef &source, const SourceRef &prefix) {
      auto leader = equalityAliases.findLeader(source);
      auto suffix = selected.getPath().drop_front(prefix.getPath().size());
      const bool whole = containsSelection(prefix, source);
      if (whole && suffix.empty()) {
        auto &seen = propagatedClasses[*leader];
        if ((literals & ~seen).none()) {
          return;
        }
        seen |= literals;
      }
      for (auto it = leader; it != equalityAliases.member_end(); ++it) {
        auto alias = whole ? std::optional(*it) : it->intersectElementwiseIndices(source, prefix);
        if (alias) {
          SourceRef equivalent = alias->withSuffix(suffix);
          auto &known = equalities[equivalent];
          if ((literals & ~known).any()) {
            known |= literals;
            pending.push_back(std::move(equivalent));
          }
        }
      }
    };
    // Equal aggregates have equal subobjects at the same suffix.
    for (auto prefix = FailureOr<SourceRef>(selected); succeeded(prefix);
         prefix = prefix->getParentPrefix()) {
      if (equalityAliases.contains(*prefix)) {
        propagateClass(*prefix, *prefix);
      }
      // A point can intersect a ranged alias, and a range can cover point aliases.
      if (!getReferenceArrayIndices(*prefix).empty()) {
        for (const SourceRef *source : hasIndexRange(*prefix) ? indexedAliases : rangedAliases) {
          if (*source != *prefix && source->overlaps(*prefix)) {
            propagateClass(*source, *prefix);
          }
        }
      }
    }
  }
}

void ConstraintDependencyGraph::addDependencyEdge(
    const SourceRef &source, const SourceRef &target, bool elementwise
) {
  auto [it, inserted] = dependencyEdges[source].pairs.try_emplace(target, elementwise);
  if (!inserted) {
    it->second &= elementwise;
  }
}

void ConstraintDependencyGraph::addDependencyGroup(ArrayRef<SourceRef> signals, bool elementwise) {
  if (signals.size() < 2) {
    return;
  }
  if (signals.size() == 2) {
    addDependencyEdge(signals[0], signals[1], elementwise);
    addDependencyEdge(signals[1], signals[0], elementwise);
    return;
  }
  assert(!elementwise && "only a pair of single-source reads can prove corresponding indices");
  unsigned id = dependencyGroups.size();
  dependencyGroups.emplace_back(signals);
  for (const SourceRef &signal : signals) {
    dependencyEdges[signal].groups.push_back(id);
  }
}

void ConstraintDependencyGraph::finalizeDependencyGroups() {
  if (dependencyGroups.empty()) {
    return;
  }
  for (auto &[source, targets] : dependencyEdges) {
    if (targets.groups.empty()) {
      continue;
    }
    for (auto &[target, elementwise] : targets.pairs) {
      if (!elementwise) {
        continue;
      }
      if (auto it = dependencyEdges.find(target); it != dependencyEdges.end()) {
        const auto &otherGroups = it->second.groups;
        // IDs are appended in increasing order as constraints are recorded.
        elementwise = !llvm::any_of(targets.groups, [&](unsigned id) {
          return llvm::binary_search(otherGroups, id);
        });
      }
    }
  }
}

void ConstraintDependencyGraph::walkConstrainOp(mlir::DataFlowSolver &solver, Operation *emitOp) {
  // Signal sources from all constraint operands, used to connect signals that occur together.
  llvm::SmallSetVector<SourceRef, 4> signalUsages;
  // Constants and template constants from constraint operands, recorded for each operand signal.
  SmallVector<SourceRef> constUsages;
  // Condition signals from empty scf.if markers form conditional dependencies with operand signals.
  std::vector<SourceRef> conditionalUsages;
  // Distinct signal sources for each operand, used to identify direct aliases across an equality.
  llvm::SmallVector<SourceRefSet, 2> operandSignals;

  // Some frontends preserve a witness-only conditional in @constrain as an empty scf.if marker.
  // Associate that marker's condition with the next emitted constraint in the block.
  for (Operation *previous = emitOp->getPrevNode(); previous != nullptr;
       previous = previous->getPrevNode()) {
    if (llvm::isa<EmitEqualityOp, EmitContainmentOp>(previous)) {
      break;
    }
    auto ifOp = llvm::dyn_cast<scf::IfOp>(previous);
    if (!ifOp) {
      continue;
    }
    auto hasOnlyTerminator = [](Region &region) {
      return region.hasOneBlock() && region.front().without_terminator().empty();
    };
    if (!hasOnlyTerminator(ifOp.getThenRegion()) || !hasOnlyTerminator(ifOp.getElseRegion())) {
      continue;
    }
    for (const SourceRef &conditionRef :
         SourceRefAnalysis::getValueState(solver, ifOp.getCondition()).foldToScalar()) {
      if (!conditionRef.isConstant() && !conditionRef.isTemplateConstant()) {
        conditionalUsages.push_back(conditionRef);
      }
    }
  }

  for (auto operand : emitOp->getOperands()) {
    auto latticeVal = SourceRefAnalysis::getValueState(solver, operand);
    SourceRefSet currentOperandSignals;
    for (const auto &ref : latticeVal.foldToScalar()) {
      if (ref.isConstant() || ref.isTemplateConstant()) {
        constUsages.push_back(ref);
      } else {
        signalUsages.insert(ref);
        currentOperandSignals.insert(ref);
      }
    }
    operandSignals.push_back(std::move(currentOperandSignals));
  }

  const bool elementwise = haveCorrespondingArrayIndices(emitOp, solver);
  if (auto eq = llvm::dyn_cast<EmitEqualityOp>(emitOp)) {
    auto lhs = getDirectReference(solver, eq.getLhs());
    auto rhs = getDirectReference(solver, eq.getRhs());
    if (lhs && rhs && lhs->isConstant() != rhs->isConstant()) {
      const SourceRef &literal = lhs->isConstant() ? *lhs : *rhs;
      const SourceRef &signal = lhs->isConstant() ? *rhs : *lhs;
      const bool isOne = literal.isConstantLiteral(1);
      if (isOne || literal.isConstantLiteral(0)) {
        booleanEqualities[signal].set(isOne);
      }
    } else if (lhs && rhs && lhs->isRooted() && rhs->isRooted() && *lhs != *rhs) {
      if (!hasIndexRange(*lhs) && !hasIndexRange(*rhs)) {
        equalityAliases.unionSets(*lhs, *rhs);
      } else if (elementwise) {
        // Both accesses use the same indices. Equate only the part covered by both operands.
        auto left = lhs->intersectElementwiseIndices(*rhs, *lhs);
        if (left) {
          equalityAliases.unionSets(*left, *rhs->intersectElementwiseIndices(*lhs, *rhs));
        }
      }
    }
  }

  auto isStorageIdentity = [](Value operand) {
    return llvm::isa<BlockArgument>(operand) ||
           llvm::isa_and_present<MemberReadOp, ReadArrayOp, ReadPodOp>(operand.getDefiningOp());
  };
  if (llvm::isa<EmitEqualityOp>(emitOp) && operandSignals.size() == 2 &&
      llvm::all_of(emitOp->getOperands(), isStorageIdentity) && operandSignals[0].size() == 1 &&
      operandSignals[1].size() == 1) {
    const SourceRef &lhs = *operandSignals[0].begin();
    const SourceRef &rhs = *operandSignals[1].begin();
    directAliases.unionSets(lhs, rhs);
  }

  // Compute a transitive closure over the signals.
  if (!signalUsages.empty()) {
    addDependencyGroup(signalUsages.getArrayRef(), elementwise);
    auto leader = signalSets.getOrInsertLeaderValue(signalUsages.front());
    for (const SourceRef &signal : llvm::drop_begin(signalUsages)) {
      signalSets.unionSets(leader, signal);
    }
  }
  for (const SourceRef &conditionRef : conditionalUsages) {
    for (const SourceRef &signalRef : signalUsages) {
      if (conditionRef != signalRef) {
        conditionalDependencyEdges[conditionRef].insert(signalRef);
        conditionalDependencyEdges[signalRef].insert(conditionRef);
      }
    }
  }
  // Also update constant references for each value.
  if (!constUsages.empty()) {
    for (const SourceRef &sig : signalUsages) {
      constantSets[sig].insert(constUsages.begin(), constUsages.end());
    }
  }
}

SourceRefSet ConstraintDependencyGraph::translateInternalSubobject(
    const SourceRef &ref, const SourceRefRemappings &translation
) const {
  SourceRefSet result;
  SourceRefSet seen = {ref};
  SmallVector<SourceRef> pending = {ref};
  while (!pending.empty()) {
    SourceRef selection = pending.pop_back_val();
    for (auto prefix = selection.getParentPrefix(); succeeded(prefix);
         prefix = prefix->getParentPrefix()) {
      auto suffix = selection.getPath().drop_front(prefix->getPath().size());
      forEachQuerySource(*prefix, /*includeDescendants=*/false, [&](const SourceRef &source) {
        if (!equalityAliases.contains(source) || !containsSelection(source, *prefix)) {
          return;
        }
        const bool whole = containsSelection(*prefix, source);
        for (auto it = equalityAliases.findLeader(source); it != equalityAliases.member_end();
             ++it) {
          auto alias =
              whole ? std::optional(*it) : it->intersectElementwiseIndices(source, *prefix);
          if (!alias) {
            continue;
          }
          auto equivalent = alias->withSuffix(suffix);
          if (seen.insert(equivalent).second) {
            auto translated = translateRef(equivalent, translation);
            if (!hasSignal(translated)) {
              pending.push_back(std::move(equivalent));
            }
            result.join(translated);
          }
        }
      });
    }
  }
  return result;
}

ConstraintDependencyGraph
ConstraintDependencyGraph::translate(SourceRefRemappings translation) const {
  return translate(translation, translation);
}

ConstraintDependencyGraph ConstraintDependencyGraph::translate(
    const SourceRefRemappings &translation, const SourceRefRemappings &identityTranslation
) const {
  ConstraintDependencyGraph res(mod, structDef, ctx);
  for (const auto &[source, literals] : booleanEqualities) {
    auto translated = translateRef(source, identityTranslation);
    if (translated.size() == 1 && translated.begin()->isRooted()) {
      res.booleanEqualities[*translated.begin()] |= literals;
    }
  }
  for (const auto *entry : equalityAliases) {
    if (!entry->isLeader()) {
      continue;
    }
    SmallVector<SourceRef> aliases;
    std::optional<SourceRef> leader;
    std::bitset<2> literals;
    for (const SourceRef &member : equalityAliases.members(*entry)) {
      auto translated = translateRef(member, identityTranslation);
      if (translated.size() != 1) {
        continue;
      }
      const SourceRef &alias = *translated.begin();
      if (alias.isConstant()) {
        literals[0] = literals[0] || alias.isConstantLiteral(0);
        literals[1] = literals[1] || alias.isConstantLiteral(1);
        continue;
      }
      aliases.push_back(alias);
      // A literal applies to every selected element. Aliasing two selections also requires
      // that translation preserved their index correspondence.
      if ((hasIndexRange(member) || hasIndexRange(alias)) &&
          getReferenceArrayIndices(member) != getReferenceArrayIndices(alias)) {
        continue;
      }
      if (leader) {
        res.equalityAliases.unionSets(*leader, alias);
      } else {
        leader = alias;
      }
    }
    if (literals.any()) {
      for (const SourceRef &alias : aliases) {
        res.booleanEqualities[alias] |= literals;
      }
    }
  }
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
    if (!translatedConsts.empty()) {
      for (auto &ref : translatedSignals) {
        res.constantSets[ref].insert(translatedConsts.begin(), translatedConsts.end());
      }
    }
  }

  // Keep contracting paths through internal subobjects even when an equal aggregate also
  // gives them a caller-visible name. Each substitution preserves the selected suffix.
  std::unordered_map<SourceRef, SourceRefSet, SourceRef::Hash> translatedSubobjects;
  auto translateEndpoint = [&](const SourceRef &ref) {
    auto mapped = translateRef(ref, translation);
    const bool internal = !hasSignal(mapped);
    if (internal && !conditionalDependencyEdges.empty() && !equalityAliases.empty() &&
        !ref.getPath().empty()) {
      auto [cached, inserted] = translatedSubobjects.try_emplace(ref);
      if (inserted) {
        cached->second = translateInternalSubobject(ref, translation);
      }
      mapped.join(cached->second);
    }
    return std::pair(std::move(mapped), internal);
  };

  // Keep the caller-visible members of a wide constraint in one group. Follow unmapped and
  // constant-valued members separately for paths to other constraints. One-to-many mappings
  // require individual edges to keep alternatives of the same operand distinct.
  llvm::SmallBitVector projectedGroups(dependencyGroups.size());
  SmallVector<SmallVector<SourceRef, 0>> groupBridges(dependencyGroups.size());
  for (const auto &[id, members] : llvm::enumerate(dependencyGroups)) {
    llvm::SmallSetVector<SourceRef, 4> mappedSignals;
    bool canProject = true;
    for (const SourceRef &member : members) {
      auto [mapped, internal] = translateEndpoint(member);
      if (mapped.size() > 1) {
        canProject = false;
        break;
      }
      if (internal) {
        groupBridges[id].push_back(member);
      }
      if (hasSignal(mapped)) {
        mappedSignals.insert(*mapped.begin());
      }
    }
    if (canProject) {
      res.addDependencyGroup(mappedSignals.getArrayRef());
      projectedGroups.set(id);
    }
  }

  // Contract vertices without a caller signal, keeping paths crossing a marker distinct.
  auto visitTargets = [&](const SourceRef &source, auto &&groupTargets, auto &&visit) {
    if (auto it = dependencyEdges.find(source); it != dependencyEdges.end()) {
      for (const auto &[target, elementwise] : it->second.pairs) {
        visit(target, elementwise, /*conditional=*/false);
      }
      for (unsigned id : it->second.groups) {
        for (const SourceRef &target : groupTargets(id)) {
          if (source != target) {
            visit(target, /*elementwise=*/false, /*conditional=*/false);
          }
        }
      }
    }
    if (auto it = conditionalDependencyEdges.find(source); it != conditionalDependencyEdges.end()) {
      for (const SourceRef &target : it->second) {
        visit(target, /*elementwise=*/false, /*conditional=*/true);
      }
    }
  };

  auto initialGroupTargets = [&](unsigned id) -> ArrayRef<SourceRef> {
    // The projected group already connects its visible members. Only bridges need traversal.
    return projectedGroups.test(id) ? ArrayRef<SourceRef>(groupBridges[id]) : dependencyGroups[id];
  };
  auto translateEdgesFrom = [&](const SourceRef &source, ArrayRef<unsigned> sourceGroups) {
    auto translatedSources = translateEndpoint(source).first;
    if (!hasSignal(translatedSources)) {
      return;
    }
    using GatedPath = std::pair<DependencyPath, bool>;
    std::set<GatedPath> visitedInternal;
    SmallVector<GatedPath> pending;
    visitTargets(
        source, initialGroupTargets,
        [&](const SourceRef &target, bool elementwise, bool conditional) {
      pending.emplace_back(DependencyPath {source, target, elementwise}, conditional);
    }
    );
    while (!pending.empty()) {
      auto [path, conditional] = pending.pop_back_val();
      if (path.source == path.target) {
        // Returning to one child operand does not connect alternatives in its caller mapping.
        continue;
      }
      auto [translatedTargets, internal] = translateEndpoint(path.target);
      if (internal) {
        if (!visitedInternal.emplace(path, conditional).second) {
          continue;
        }
        auto remainingGroupTargets = [&](unsigned id) -> ArrayRef<SourceRef> {
          if (projectedGroups.test(id) && !path.elementwise && path.source == source &&
              llvm::binary_search(sourceGroups, id)) {
            // The initial ordinary visit reached all bridges of this projected group.
            return {};
          }
          return dependencyGroups[id];
        };
        forEachQuerySource(
            path.target, /*includeDescendants=*/false, [&](const SourceRef &nextSource) {
          visitTargets(
              nextSource, remainingGroupTargets,
              [&](const SourceRef &nextTarget, bool nextElementwise, bool nextConditional) {
            if (auto next = path.extend(nextSource, nextTarget, nextElementwise)) {
              pending.emplace_back(std::move(*next), conditional || nextConditional);
            }
          }
          );
        }
        );
        if (!hasSignal(translatedTargets)) {
          continue;
        }
      }
      std::optional<SourceRefSet> narrowedSources;
      if (path.source != source) {
        narrowedSources = translateEndpoint(path.source).first;
      }
      const auto &sources = narrowedSources ? *narrowedSources : translatedSources;
      for (const SourceRef &translatedSource : sources) {
        for (const SourceRef &translatedTarget : translatedTargets) {
          if (translatedSource.isConstant() || translatedTarget.isConstant() ||
              translatedSource == translatedTarget) {
            continue;
          }
          if (conditional) {
            res.conditionalDependencyEdges[translatedSource].insert(translatedTarget);
          } else {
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
  };
  for (const auto &[source, targets] : dependencyEdges) {
    if (targets.pairs.empty() && !conditionalDependencyEdges.contains(source) &&
        llvm::all_of(targets.groups, [&](unsigned id) {
      return initialGroupTargets(id).empty();
    })) {
      continue;
    }
    translateEdgesFrom(source, targets.groups);
  }
  for (const auto &[source, _] : conditionalDependencyEdges) {
    if (!dependencyEdges.contains(source)) {
      translateEdgesFrom(source, {});
    }
  }
  for (const auto *leaderIt : directAliases) {
    if (!leaderIt->isLeader()) {
      continue;
    }
    std::vector<SourceRef> translatedAliases;
    for (auto memberIt = directAliases.member_begin(*leaderIt);
         memberIt != directAliases.member_end(); ++memberIt) {
      auto translated = translateRef(*memberIt, translation);
      if (translated.empty()) {
        continue;
      }
      llvm::copy_if(
          translated, std::back_inserter(translatedAliases),
          [](const SourceRef &translatedRef) { return !translatedRef.isConstant(); }
      );
    }
    if (translatedAliases.empty()) {
      continue;
    }
    const SourceRef &leader = translatedAliases.front();
    res.directAliases.insert(leader);
    for (const SourceRef &alias : llvm::drop_begin(translatedAliases)) {
      res.directAliases.unionSets(leader, alias);
    }
  }

  // Translate ref2Val as well
  for (const auto &[ref, vals] : ref2Val) {
    for (const auto &translatedRef : translateRef(ref, translation)) {
      res.ref2Val[translatedRef].insert(vals.begin(), vals.end());
    }
  }

  res.buildQueryIndex();
  return res;
}

SmallVector<SourceRef>
ConstraintDependencyGraph::getBooleanConstrainedSelections(const SourceRef &query) const {
  SmallVector<SourceRef> selections;
  if (conditionalDependencyEdges.empty()) {
    return selections;
  }
  // Exact paths on the query root already share a booleanEqualities entry. Among distinct keys,
  // only ranges or aliases of that root can constrain the same location.
  auto canOverlapDistinctKey = [&](const SourceRef &source) {
    return *source.getRoot() != *query.getRoot() ||
           llvm::any_of(source.getPath(), [](const SourceRefIndex &i) { return i.isIndexRange(); });
  };
  SmallVector<const SourceRef *> zeroOnly, oneOnly, rangedOrAliasedOnes;
  forEachQuerySource(query, /*includeDescendants=*/true, [&](const SourceRef &source) {
    auto evidence = booleanEqualities.find(source);
    if (evidence == booleanEqualities.end()) {
      return;
    }
    const auto &literals = evidence->second;
    if (literals.all()) {
      if (auto selected = source.intersectElementwiseIndices(source, query)) {
        selections.push_back(*selected);
      }
    } else if (literals[0]) {
      zeroOnly.push_back(&source);
    } else if (literals[1]) {
      oneOnly.push_back(&source);
      if (canOverlapDistinctKey(source)) {
        rangedOrAliasedOnes.push_back(&source);
      }
    }
  });
  // Separate constraints can cover different ranges. Only their intersection has both literals.
  for (const SourceRef *zero : zeroOnly) {
    for (const SourceRef *one : canOverlapDistinctKey(*zero) ? oneOnly : rangedOrAliasedOnes) {
      if (zero->overlaps(*one)) {
        if (auto common = zero->intersectElementwiseIndices(*one, query)) {
          selections.push_back(*common);
        }
      }
    }
  }
  if (!selections.empty() && !equalityAliases.empty()) {
    // A reverse edge must respect the original element selection even across a change of name.
    BooleanEqualities aliases;
    for (const SourceRef &selection : selections) {
      aliases[selection].set();
    }
    propagateBooleanEqualities(aliases);
    selections.clear();
    for (const auto &[alias, _] : aliases) {
      selections.push_back(alias);
    }
  }
  return selections;
}

SourceRefSet ConstraintDependencyGraph::getConstrainingValues(const SourceRef &ref) const {
  SourceRefSet res;
  const auto booleanSelections = getBooleanConstrainedSelections(ref);
  SourceRefSet ordinarySeen = {ref};
  SourceRefSet gatedSeen;
  SmallVector<SourceRef> ordinaryWorklist = {ref};
  SmallVector<SourceRef> conditionalWorklist;
  // A path found first without the gate can still be promoted before ordinary visits begin.
  auto enqueue = [&](const SourceRef &target, bool gated) {
    if (gated) {
      if (gatedSeen.insert(target).second) {
        conditionalWorklist.push_back(target);
      }
    } else if (!gatedSeen.contains(target) && ordinarySeen.insert(target).second) {
      ordinaryWorklist.push_back(target);
    }
  };
  for (const SourceRef &selection : booleanSelections) {
    enqueue(selection, true);
  }
  auto preservesGate = [&](const SourceRef &target) {
    // A step back to a containing range or aggregate must not enable sibling markers.
    return llvm::none_of(booleanSelections, [&](const SourceRef &selection) {
      return hasOverlappingPrefix(selection, target) && !containsSelection(selection, target);
    });
  };
  // Each traversal mode must reach every member, even when the other mode already expanded it.
  DenseMap<unsigned, const SourceRef *> ordinaryGroups, gatedGroups;

  // Overlapping aggregate ranges can bridge otherwise distinct equivalence sets. Follow those
  // bridges transitively so that, for example, `out[2] == child.out[2]` and a child constraint on
  // `child.out[0:N]` connect `out[2]` to the child's inputs.
  while (!conditionalWorklist.empty() || !ordinaryWorklist.empty()) {
    const bool gated = !conditionalWorklist.empty();
    auto &worklist = gated ? conditionalWorklist : ordinaryWorklist;
    const SourceRef selection = worklist.pop_back_val();
    if (!gated && gatedSeen.contains(selection)) {
      continue;
    }
    auto &expandedGroups = gated ? gatedGroups : ordinaryGroups;
    auto visitTarget = [&](const SourceRef &target, const SourceRef &selectedTarget) {
      if (!isCompatibleIndexedAlternative(target, ref)) {
        return;
      }
      enqueue(selectedTarget, gated && preservesGate(selectedTarget));
      if (!containsSelection(ref, selectedTarget) && !containsSelection(selectedTarget, ref)) {
        res.insert(selectedTarget);
      }
      if (auto it = constantSets.find(target); it != constantSets.end()) {
        res.insert(it->second.begin(), it->second.end());
      }
    };

    const bool includeDescendants = llvm::isa<ArrayType, StructType, PodType>(selection.getType());
    auto currRef = FailureOr<SourceRef>(selection);
    while (succeeded(currRef)) {
      // Visiting a parent for its constraints does not select its other descendants.
      // Keep parents out of visited so a later edge can still select the whole aggregate.
      const bool expandDescendants = includeDescendants && *currRef == selection;

      forEachQuerySource(*currRef, expandDescendants, [&](const SourceRef &source) {
        if (!isCompatibleIndexedAlternative(source, ref)) {
          return;
        }
        if (auto constIt = constantSets.find(source); constIt != constantSets.end()) {
          res.insert(constIt->second.begin(), constIt->second.end());
        }
        if (gated) {
          if (auto it = conditionalDependencyEdges.find(source);
              it != conditionalDependencyEdges.end()) {
            for (const SourceRef &target : it->second) {
              if (!isCompatibleIndexedAlternative(target, ref)) {
                continue;
              }
              // The marker and the emitted constraint can use independent array indices.
              enqueue(target, preservesGate(target));
              if (!containsSelection(ref, target) && !containsSelection(target, ref)) {
                res.insert(target);
              }
            }
          }
        }
        auto it = dependencyEdges.find(source);
        if (it == dependencyEdges.end()) {
          return;
        }
        for (const auto &[target, elementwise] : it->second.pairs) {
          if (!elementwise) {
            visitTarget(target, target);
          } else if (auto narrowed = target.intersectElementwiseIndices(source, *currRef)) {
            visitTarget(target, *narrowed);
          }
        }
        for (unsigned group : it->second.groups) {
          auto [first, inserted] = expandedGroups.try_emplace(group, &source);
          if (inserted) {
            for (const SourceRef &target : dependencyGroups[group]) {
              if (target != source) {
                visitTarget(target, target);
              }
            }
          } else if (first->second && first->second != &source) {
            visitTarget(*first->second, *first->second);
            first->second = nullptr;
          }
        }
      });
      // Constraints on a parent also constrain aggregate-valued and scalar descendants.
      currRef = currRef->getParentPrefix();
    }
  }

  auto root = ref.getRoot();
  StructDefOp queriedStruct =
      succeeded(root) ? root->getParentRegion()->getParentOfType<StructDefOp>() : nullptr;
  auto rankAlias = [queriedStruct](const SourceRef &candidate) {
    if (candidate.isBlockArgument() && *candidate.getInputNum() > 0) {
      auto candidateRoot = candidate.getRoot();
      auto candidateStruct = succeeded(candidateRoot)
                                 ? candidateRoot->getParentRegion()->getParentOfType<StructDefOp>()
                                 : nullptr;
      return candidateStruct == queriedStruct ? 0 : 1;
    }
    if (candidate.isCreateStructOp()) {
      return 2;
    }
    if (candidate.isBlockArgument()) {
      return 3;
    }
    return 4;
  };
  // Rank each reached alias class once, using the query's struct to prefer its inputs.
  DenseMap<const SourceRef *, const SourceRef *> preferredAliases;
  auto getPreferredAlias = [&](const SourceRef &candidate) -> const SourceRef * {
    auto leader = directAliases.findLeader(candidate);
    if (leader == directAliases.member_end()) {
      return nullptr;
    }
    auto [it, inserted] = preferredAliases.try_emplace(&*leader, &*leader);
    if (inserted) {
      const SourceRef *preferred = &*leader;
      int bestRank = rankAlias(*preferred);
      for (auto member = leader; member != directAliases.member_end(); ++member) {
        int rank = rankAlias(*member);
        if (rank < bestRank || (rank == bestRank && *member < *preferred)) {
          preferred = &*member;
          bestRank = rank;
        }
      }
      it->second = preferred;
    }
    return it->second;
  };

  SourceRefSet normalized;
  if (ctx.runIntraproceduralAnalysis() &&
      llvm::any_of(res, [](const SourceRef &resultRef) { return resultRef.isNonDetOp(); })) {
    SourceRefSet equivalentInputs;
    for (const auto *candidate : signalSets) {
      const SourceRef &candidateRef = candidate->getData();
      if (candidateRef.isBlockArgument() && *candidateRef.getInputNum() > 0) {
        equivalentInputs.insert(candidateRef);
      }
    }
    res.insert(equivalentInputs.begin(), equivalentInputs.end());
  }

  for (const SourceRef &resultRef : res) {
    // Logical inputs remain distinct dependencies even when constrained equal to each other.
    if (resultRef.isBlockArgument() && *resultRef.getInputNum() > 0) {
      normalized.insert(resultRef);
      continue;
    }
    const SourceRef *preferred = getPreferredAlias(resultRef);
    if (!preferred) {
      normalized.insert(resultRef);
    } else if (!preferred->overlaps(ref)) {
      normalized.insert(*preferred);
    } else if (!resultRef.overlaps(ref)) {
      normalized.insert(resultRef);
    }
  }

  const bool hasInputDependency = llvm::any_of(normalized, [](const SourceRef &resultRef) {
    return resultRef.isBlockArgument() && *resultRef.getInputNum() > 0;
  });
  if (hasInputDependency) {
    auto isLogicalComponentPath = [](const SourceRef &resultRef) {
      if (!resultRef.isBlockArgument() || *resultRef.getInputNum() != 0) {
        return false;
      }
      return llvm::any_of(resultRef.getPath(), [](const SourceRefIndex &index) {
        return index.isMember() && llvm::isa<StructType>(index.getMember().getType());
      });
    };
    const bool queryIsPodStorage = llvm::isa<PodType>(ref.getType());
    const bool hasLogicalComponentPath =
        !queryIsPodStorage && llvm::any_of(normalized, isLogicalComponentPath);
    SourceRefSet terminalDependencies;
    auto isTerminal = [&](const SourceRef &resultRef) {
      if (resultRef.isConstant() || (isLogicalComponentPath(resultRef) && !queryIsPodStorage)) {
        return true;
      }
      if (!resultRef.isBlockArgument() || *resultRef.getInputNum() == 0) {
        return false;
      }
      return !hasLogicalComponentPath || llvm::none_of(resultRef.getPath(), [](const auto &index) {
        return index.isIndexRange();
      });
    };
    for (const SourceRef &resultRef : normalized) {
      if (isTerminal(resultRef)) {
        terminalDependencies.insert(resultRef);
      }
    }
    normalized = std::move(terminalDependencies);
  }

  auto isStrictRangeSubset = [](const SourceRef &candidate, const SourceRef &other) {
    if (candidate.getPath().size() != other.getPath().size()) {
      return false;
    }

    bool isStrict = false;
    for (auto [candidateIndex, otherIndex] : llvm::zip(candidate.getPath(), other.getPath())) {
      if (candidateIndex == otherIndex) {
        continue;
      }
      if (!candidateIndex.isIndexRange() || !otherIndex.isIndexRange()) {
        return false;
      }
      auto [candidateLower, candidateUpper] = candidateIndex.getIndexRange();
      auto [otherLower, otherUpper] = otherIndex.getIndexRange();
      if (candidateLower < otherLower || candidateUpper > otherUpper) {
        return false;
      }
      isStrict = true;
    }
    return isStrict;
  };
  // A strict subset requires two ranges on the same root. Concrete results need no comparison.
  DenseMap<Value, SmallVector<const SourceRef *, 1>> rangesByRoot;
  for (const SourceRef &candidate : normalized) {
    if (candidate.isRooted() && hasIndexRange(candidate)) {
      rangesByRoot[*candidate.getRoot()].push_back(&candidate);
    }
  }
  SmallVector<SourceRef> redundant;
  for (const auto &[_, ranges] : rangesByRoot) {
    for (const SourceRef *candidate : ranges) {
      if (llvm::any_of(ranges, [&](const SourceRef *other) {
        return isStrictRangeSubset(*candidate, *other);
      })) {
        redundant.push_back(*candidate);
      }
    }
  }
  for (const SourceRef &candidate : redundant) {
    normalized.erase(candidate);
  }
  return normalized;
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
