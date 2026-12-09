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
#include "llzk/Dialect/Bool/IR/Ops.h"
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
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Utils/IndexingUtils.h>
#include <mlir/Dialect/Utils/StaticValueUtils.h>
#include <mlir/IR/Value.h>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallBitVector.h>
#include <llvm/Support/Debug.h>
#include <llvm/Support/MathExtras.h>

#include <algorithm>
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

/// Uses that observe an array's contents or shape directly.
static bool isReadOnlyArrayUse(Operation *user) {
  return isa<ReadArrayOp, ArrayLengthOp, EmitEqualityOp, EmitContainmentOp>(user);
}

/// Extracts and calls copy their array operands.
static bool keepsArrayInitializers(Operation *user) {
  return isReadOnlyArrayUse(user) || isa<ExtractArrayOp, CallOp>(user);
}

/// Return the read-only initializer elements selected by an array or a constant-index extract.
static ValueRange getReadOnlyArrayInitializers(TypedValue<ArrayType> operand) {
  auto selectedType = operand.getType();
  if (!selectedType.hasStaticShape()) {
    return {};
  }
  int64_t offset = 0;
  while (auto extract = operand.getDefiningOp<ExtractArrayOp>()) {
    auto access = llvm::cast<ArrayAccessOpInterface>(extract.getOperation());
    auto prefix = access.indexOperandsToAttributeArray();
    if (!prefix || !llvm::all_of(operand.getUsers(), keepsArrayInitializers)) {
      return {};
    }
    auto strides = mlir::computeStrides(access.getArrRefType().getShape());
    for (auto [index, stride] : llvm::zip(prefix.getAsRange<IntegerAttr>(), strides)) {
      offset += index.getInt() * stride;
    }
    operand = extract.getArrRef();
  }
  auto array = operand.getDefiningOp<CreateArrayOp>();
  if (!array || array.getElements().empty() ||
      !llvm::all_of(operand.getUsers(), keepsArrayInitializers)) {
    return {};
  }
  return array.getElements().slice(
      checkedCast<size_t>(offset), checkedCast<size_t>(selectedType.getNumElements())
  );
}

/// Resolve a constant index or an array initialized entirely with the candidate literal.
static Value getReadOnlyInitializer(ReadArrayOp read, Value literal) {
  auto array = read.getArrRef();
  auto elements = getReadOnlyArrayInitializers(array);
  if (elements.empty()) {
    return {};
  }
  auto indices = llvm::to_vector(read.getIndices());
  auto index = ArrayIndexGen::from(array.getType()).linearize(ArrayRef<Value>(indices));
  if (index) {
    return elements[checkedCast<size_t>(*index)];
  }
  if (literal && elements.front() == literal && llvm::all_equal(elements)) {
    return literal;
  }
  return {};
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
      if (Value initializer =
              getReadOnlyInitializer(arrayRead, ref.isConstantInt() ? root : Value())) {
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

/// Recognize an induction variable or its sum with a constant in either operand order.
static std::optional<int64_t> getInductionOffset(Value index, Value inductionVar) {
  if (index == inductionVar) {
    return 0;
  }
  if (auto add = index.getDefiningOp<arith::AddIOp>()) {
    if (add.getLhs() == inductionVar) {
      return getConstantIntValue(add.getRhs());
    }
    if (add.getRhs() == inductionVar) {
      return getConstantIntValue(add.getLhs());
    }
  }
  return std::nullopt;
}

/// Collect all coordinates and report whether the extracted copies retain their original contents.
static std::pair<TypedValue<ArrayType>, bool>
collectArrayReadIndices(ArrayAccessOpInterface access, SmallVectorImpl<Value> &indices) {
  bool readOnly = true;
  while (true) {
    llvm::append_range(indices, llvm::reverse(access.getIndices()));
    auto array = access.getArrRef();
    auto extract = array.getDefiningOp<ExtractArrayOp>();
    if (!extract) {
      std::reverse(indices.begin(), indices.end());
      return {array, readOnly};
    }
    readOnly = readOnly && llvm::all_of(array.getUsers(), keepsArrayInitializers);
    access = llvm::cast<ArrayAccessOpInterface>(extract.getOperation());
  }
}

/// Visit the coordinates read in a constant-bound loop, preserving the stride and repeated IVs.
static void forEachLoopReadCoordinate(
    ArrayType type, ArrayRef<Value> indices, scf::ForOp loop, std::optional<int64_t> tripLimit,
    llvm::function_ref<void(ArrayRef<int64_t>)> visit
) {
  auto lower = getConstantIntValue(loop.getLowerBound());
  auto upper = getConstantIntValue(loop.getUpperBound());
  auto step = getConstantIntValue(loop.getStep());
  if (!lower || !upper || !step || *lower < 0 || *upper <= *lower || *step <= 0) {
    return;
  }

  int64_t span = *upper - *lower;
  SmallVector<int64_t> coordinates;
  SmallVector<std::pair<size_t, int64_t>> inductionDims;
  for (auto [dim, index] : llvm::enumerate(indices)) {
    int64_t size = type.getDimSize(checkedCast<unsigned>(dim));
    if (auto offset = getInductionOffset(index, loop.getInductionVar())) {
      int64_t first;
      if (llvm::AddOverflow(*lower, *offset, first) || first < 0) {
        return;
      }
      coordinates.push_back(first);
      inductionDims.emplace_back(dim, first);
      if (!ShapedType::isDynamic(size)) {
        span = std::min(span, size - first);
      }
    } else if (auto constant = getConstantIntValue(index)) {
      if (*constant < 0 || (!ShapedType::isDynamic(size) && *constant >= size)) {
        return;
      }
      coordinates.push_back(*constant);
    } else {
      return;
    }
  }
  if (inductionDims.empty() || span <= 0) {
    return;
  }
  int64_t trips = llvm::divideCeilSigned(span, *step);
  if (tripLimit && trips > *tripLimit) {
    return;
  }
  for (int64_t trip = 0; trip < trips; ++trip) {
    for (auto [dim, first] : inductionDims) {
      if (llvm::AddOverflow(first, trip * *step, coordinates[dim])) {
        return;
      }
    }
    visit(coordinates);
  }
}

/// Visit the initializer elements selected by a read in a constant-bound for loop.
static void forEachLoopReadInitializer(
    Operation *use, Value operand, llvm::function_ref<void(Value)> visit,
    std::optional<int64_t> tripLimit = std::nullopt
) {
  auto read = operand.getDefiningOp<ReadArrayOp>();
  auto loop = llvm::dyn_cast<scf::ForOp>(use->getParentOp());
  if (!read || !loop) {
    return;
  }
  SmallVector<Value> indices;
  auto [array, readOnly] = collectArrayReadIndices(read, indices);
  auto elements = readOnly ? getReadOnlyArrayInitializers(array) : ValueRange();
  if (!elements.empty()) {
    auto strides = mlir::computeStrides(array.getType().getShape());
    forEachLoopReadCoordinate(
        array.getType(), indices, loop, tripLimit, [&](ArrayRef<int64_t> coordinates) {
      visit(elements[checkedCast<size_t>(mlir::linearize(coordinates, strides))]);
    }
    );
  }
}

/// Return exact locations when an array read's source range does not prove which cells it visits.
/// An empty selection means the visited coordinates could not be proven.
static std::optional<SmallVector<SourceRef>> getSparseReadSelections(
    DataFlowSolver &solver, Operation *use, Value operand, scf::ForOp specializeLoop = {}
) {
  auto read = operand.getDefiningOp<ArrayAccessOpInterface>();
  if (!read || !read.isRead()) {
    return std::nullopt;
  }
  SmallVector<Value> indices;
  auto [array, readOnly] = collectArrayReadIndices(read, indices);
  llvm::SmallDenseSet<Value, 4> unitStepIndices;
  for (auto [dim, index] : llvm::enumerate(indices)) {
    if (getConstantIntValue(index)) {
      continue;
    }
    auto loop = scf::getForInductionVarOwner(index);
    int64_t size = array.getType().getDimSize(checkedCast<unsigned>(dim));
    // A static unit-step loop covers its range when each dimension has its own IV.
    if (loop && loop != specializeLoop && !ShapedType::isDynamic(size) &&
        getConstantIntValue(loop.getStep()) == 1 && getStaticLoopIndexRange(index) &&
        unitStepIndices.insert(index).second) {
      continue;
    }
    // Bound the number of graph entries per read, including specialized call operands.
    constexpr int64_t maxSparseSelections = 256;
    SmallVector<SourceRef> selections;
    if (!readOnly) {
      return selections;
    }
    auto base = getDirectReference(solver, array);
    if (base && base->isRooted()) {
      if (auto enclosingLoop = llvm::dyn_cast<scf::ForOp>(use->getParentOp())) {
        forEachLoopReadCoordinate(
            array.getType(), indices, enclosingLoop, maxSparseSelections,
            [&](ArrayRef<int64_t> coords) {
          selections.push_back(base->withSuffix(SourceRef::Path(coords.begin(), coords.end())));
        }
        );
      }
    } else if (llvm::isa<CallOp>(use)) {
      forEachLoopReadInitializer(use, operand, [&](Value initializer) {
        if (auto ref = getDirectReference(solver, initializer)) {
          selections.push_back(*ref);
        }
      }, maxSparseSelections);
    } else {
      // Direct equalities on local initializers resolve their elements in walkConstrainOp.
      return std::nullopt;
    }
    return selections;
  }
  return std::nullopt;
}

/// Check that uses of the array, including forwarded arguments and extracted rows,
/// preserve its initializer identities.
static bool hasReadOnlyConstrainUses(BlockArgument arg, SymbolTableCollection &tables) {
  llvm::SmallSetVector<Value, 4> arrays;
  arrays.insert(arg);
  for (size_t i = 0; i < arrays.size(); ++i) {
    for (OpOperand &use : arrays[i].getUses()) {
      Operation *user = use.getOwner();
      if (isReadOnlyArrayUse(user)) {
        continue;
      }
      if (auto extract = llvm::dyn_cast<ExtractArrayOp>(user)) {
        arrays.insert(extract.getResult());
        continue;
      }
      auto call = llvm::dyn_cast<CallOp>(user);
      if (!call) {
        return false;
      }
      auto callee = resolveCallableSilently<FuncDefOp>(tables, call);
      if (failed(callee) || !callee->get().isStructConstrain() || callee->get().isExternal()) {
        return false;
      }
      unsigned position = use.getOperandNumber() - call.getArgOperands().getBeginOperandIndex();
      arrays.insert(callee->get().getArgument(position));
    }
  }
  return true;
}

/// Check that the read's SSA indices account for all array dimensions in the reference.
static bool
matchesReadIndices(DataFlowSolver &solver, ArrayAccessOpInterface read, const SourceRef &ref) {
  auto indices = getArrayAccessIndices(read, [&solver](Value index) {
    return SourceRefAnalysis::getValueState(solver, index).getConstantValue();
  }, getStaticLoopIndexRange);
  return llvm::equal(indices, getReferenceArrayIndices(ref));
}

/// Map exact child locations and return the indices of a directly mapped ranged read or extract.
static ValueRange mapDirectCallOperand(
    DataFlowSolver &solver, SymbolTableCollection &tables, BlockArgument arg, Value operand,
    SourceRefRemappings &identities
) {
  if (auto ref = getDirectReference(solver, operand)) {
    identities.emplace_back(SourceRef(arg), SourceRefLatticeValue(*ref));
    if (auto read = operand.getDefiningOp<ArrayAccessOpInterface>();
        read && read.isRead() && hasIndexRange(*ref) && matchesReadIndices(solver, read, *ref)) {
      return read.getIndices();
    }
    return {};
  }
  auto array = llvm::dyn_cast<TypedValue<ArrayType>>(operand);
  if (!array) {
    return {};
  }
  auto elements = getReadOnlyArrayInitializers(array);
  if (elements.empty() || !hasReadOnlyConstrainUses(arg, tables)) {
    return {};
  }
  auto strides = mlir::computeStrides(array.getType().getShape());
  for (auto [i, element] : llvm::enumerate(elements)) {
    if (auto ref = getDirectReference(solver, element)) {
      auto indices = mlir::delinearize(checkedCast<int64_t>(i), strides);
      SourceRef::Path path(indices.begin(), indices.end());
      identities.emplace_back(SourceRef(arg, std::move(path)), SourceRefLatticeValue(*ref));
    }
  }
  return {};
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
    if (!value.isSingleValue() || !matchesReadIndices(solver, read, value.getSingleValue())) {
      return false;
    }
  }
  return true;
}

/// Prove common SSA indices for every occurrence of a source in a marker or constraint.
/// Mixed indices and indirect expressions must retain the full dependency range.
static ValueRange
getCommonReadIndices(DataFlowSolver &solver, ValueRange operands, const SourceRef &source) {
  ValueRange indices;
  for (Value operand : operands) {
    auto value = SourceRefAnalysis::getValueState(solver, operand);
    if (!llvm::any_of(value.foldToScalar(), [&](const SourceRef &ref) {
      return ref.overlaps(source);
    })) {
      continue;
    }
    auto read = operand.getDefiningOp<ReadArrayOp>();
    if (!read || !value.isSingleValue() ||
        !matchesReadIndices(solver, read, value.getSingleValue()) ||
        (!indices.empty() && !llvm::equal(indices, read.getIndices()))) {
      return {};
    }
    indices = read.getIndices();
  }
  return indices;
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
        if (fieldsAndRanges.size() > 1 && index.isNonEmptyRange()) {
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
        if (!index.isNonEmptyRange()) {
          return;
        }
        auto [low, high] = index.getIndexRange();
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
  assert(queryIndex && "constraint queries require a finalized graph");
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

ConstraintDependencyGraph::DependencyStorageStats
ConstraintDependencyGraph::getDependencyStorageStats() const {
  DependencyStorageStats stats {.numGroups = dependencyGroups.size()};
  for (const auto &[_, targets] : dependencyEdges) {
    stats.numExplicitPairs += targets.pairs.size();
  }
  for (const auto &group : dependencyGroups) {
    stats.numGroupMembers += group.size();
  }
  return stats;
}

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
    auto &childAnalysis =
        am.getChildAnalysis<ConstraintDependencyGraphStructAnalysis>(calledStruct);
    if (!childAnalysis.constructed(ctx)) {
      ensure(
          succeeded(childAnalysis.runAnalysis(solver, am, {.runIntraprocedural = false})),
          "could not construct CDG for child struct"
      );
    }
    const auto &child = childAnalysis.getResult(ctx);
    auto operands = fnCall.getArgOperands();
    auto loop = dyn_cast<scf::ForOp>(fnCall->getParentOp());
    auto tripCount = loop ? loop.getStaticTripCount() : std::nullopt;
    uint64_t trips = tripCount ? tripCount->getLimitedValue() : 0;
    SmallVector<std::optional<SmallVector<SourceRef>>> selections;
    for (Value operand : operands) {
      auto &selected = selections.emplace_back(getSparseReadSelections(solver, fnCall, operand));
      // A contiguous read of local initializers can name a different scalar on each iteration.
      if (!selected && trips && operand.getDefiningOp<ReadArrayOp>() &&
          !getDirectReference(solver, operand)) {
        auto elements = getSparseReadSelections(solver, fnCall, operand, loop);
        if (elements && elements->size() == trips) {
          selected = std::move(elements);
        }
      }
    }
    // When any operand is specialized, project other reads of the same IV into
    // the same iteration. A diagonal and a row read can share a unit-step loop.
    if (trips && llvm::any_of(selections, [&](const auto &s) { return s && s->size() == trips; })) {
      for (auto [operand, selected] : llvm::zip_equal(operands, selections)) {
        if (!selected) {
          selected = getSparseReadSelections(solver, fnCall, operand, loop);
        }
      }
    }
    SourceRefRemappings translations, identities;
    CallOperandIndices callIndices;
    DenseSet<Value> inexactArgs;
    SmallVector<std::pair<unsigned, size_t>> perIteration;
    for (auto [arg, operand, selected] : llvm::zip_equal(fn.getArguments(), operands, selections)) {
      translations.emplace_back(SourceRef(arg), SourceRefAnalysis::getValueState(solver, operand));
      if (!selected) {
        auto indices = mapDirectCallOperand(solver, tables, arg, operand, identities);
        if (!indices.empty()) {
          callIndices.try_emplace(arg, indices);
        }
      } else if (trips && selected->size() == trips) {
        perIteration.emplace_back(arg.getArgNumber(), identities.size());
        identities.emplace_back(SourceRef(arg), SourceRefLatticeValue());
      } else {
        // Its bounding range is still an ordinary dependency, but cannot prove
        // a boolean equality or locate a conditional edge for this operand.
        inexactArgs.insert(arg);
      }
    }
    // Translate all operands together, once per actual call, to preserve their correspondence.
    for (size_t i = 0, count = perIteration.empty() ? 1 : trips; i < count; ++i) {
      for (auto [arg, identity] : perIteration) {
        SourceRefLatticeValue actual((*selections[arg])[i]);
        translations[arg].second = actual;
        identities[identity].second = std::move(actual);
      }
      mergeTranslatedGraph(child.translate(translations, identities, inexactArgs, callIndices));
    }
  };
  if (!ctx.runIntraproceduralAnalysis()) {
    constrainFnOp.walk(fnCallWalker);
  }

  propagateBooleanEqualities(booleanEqualities);
  return success();
}

void ConstraintDependencyGraph::mergeTranslatedGraph(
    const ConstraintDependencyGraph &translatedCDG
) {
  for (const auto &[ref, values] : translatedCDG.ref2Val) {
    ref2Val[ref].insert(values.begin(), values.end());
  }
  for (const auto *entry : translatedCDG.signalSets) {
    if (!entry->isLeader()) {
      continue;
    }
    auto leader = entry->getData();
    for (const SourceRef &member : translatedCDG.signalSets.members(*entry)) {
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
    for (const auto &[target, elementwise] : targets) {
      addDependencyEdge(source, target, elementwise, /*conditional=*/true);
    }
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
  for (const auto &[ref, constSet] : translatedCDG.constantSets) {
    constantSets[ref].insert(constSet.begin(), constSet.end());
  }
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
    const SourceRef &source, const SourceRef &target, bool elementwise, bool conditional
) {
  auto &pairs = conditional ? conditionalDependencyEdges[source] : dependencyEdges[source].pairs;
  auto [it, inserted] = pairs.try_emplace(target, elementwise);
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
  llvm::SmallSetVector<SourceRef, 4> signalUsages;
  llvm::SmallSetVector<SourceRef, 4> markerSignals;
  SmallVector<std::optional<SmallVector<SourceRef>>, 2> sparseReads;
  SmallVector<SourceRef> constUsages;
  SmallVector<std::pair<SourceRef, ValueRange>> conditionalUsages;

  // Some frontends preserve a witness-only conditional in @constrain as an empty scf.if marker.
  // Associate that marker's condition with the next emitted constraint in the block.
  for (Operation *previous = emitOp->getPrevNode(); previous != nullptr;
       previous = previous->getPrevNode()) {
    if (llvm::isa<EmitEqualityOp, EmitContainmentOp>(previous)) {
      break;
    }
    auto ifOp = llvm::dyn_cast<scf::IfOp>(previous);
    if (!ifOp || ifOp.getNumResults() != 0) {
      continue;
    }
    auto hasOnlyTerminator = [](Region &region) {
      return region.hasOneBlock() && region.front().without_terminator().empty();
    };
    if (!hasOnlyTerminator(ifOp.getThenRegion()) ||
        (!ifOp.getElseRegion().empty() && !hasOnlyTerminator(ifOp.getElseRegion()))) {
      continue;
    }
    for (const SourceRef &conditionRef :
         SourceRefAnalysis::getValueState(solver, ifOp.getCondition()).foldToScalar()) {
      if (!conditionRef.isConstant() && !conditionRef.isTemplateConstant()) {
        ValueRange indices;
        if (auto cmp = ifOp.getCondition().getDefiningOp<boolean::CmpOp>()) {
          indices = getCommonReadIndices(solver, cmp->getOperands(), conditionRef);
        }
        conditionalUsages.emplace_back(conditionRef, indices);
      }
    }
  }

  for (auto operand : emitOp->getOperands()) {
    const auto &sparse = sparseReads.emplace_back(getSparseReadSelections(solver, emitOp, operand));
    if (!conditionalUsages.empty() && sparse) {
      markerSignals.insert(sparse->begin(), sparse->end());
    }
    auto latticeVal = SourceRefAnalysis::getValueState(solver, operand);
    for (const auto &ref : latticeVal.foldToScalar()) {
      if (ref.isConstant() || ref.isTemplateConstant()) {
        constUsages.push_back(ref);
      } else {
        signalUsages.insert(ref);
        if (!conditionalUsages.empty() && !sparse) {
          markerSignals.insert(ref);
        }
      }
    }
  }

  const bool elementwise = haveCorrespondingArrayIndices(emitOp, solver);
  if (auto eq = llvm::dyn_cast<EmitEqualityOp>(emitOp)) {
    auto lhs = getDirectReference(solver, eq.getLhs());
    auto rhs = getDirectReference(solver, eq.getRhs());
    const bool lhsConstant = lhs && lhs->isConstant();
    const bool rhsConstant = rhs && rhs->isConstant();
    if (lhsConstant != rhsConstant) {
      const SourceRef &literal = lhsConstant ? *lhs : *rhs;
      const auto &signal = lhsConstant ? rhs : lhs;
      const bool isOne = literal.isConstantLiteral(1);
      if (isOne || literal.isConstantLiteral(0)) {
        if (signal) {
          if (const auto &sparse = sparseReads[lhsConstant ? 1 : 0]) {
            for (const auto &selected : *sparse) {
              booleanEqualities[selected].set(isOne);
            }
          } else {
            booleanEqualities[*signal].set(isOne);
          }
        } else {
          Value operand = lhsConstant ? eq.getRhs() : eq.getLhs();
          forEachLoopReadInitializer(eq, operand, [&](Value element) {
            if (auto ref = getDirectReference(solver, element); ref && ref->isRooted()) {
              booleanEqualities[*ref].set(isOne);
            }
          });
        }
      }
    } else if (!lhs || !rhs) {
      struct Selection {
        std::optional<SourceRef> ref;
        Value initializer;
      };
      const Selection bound {lhs ? lhs : rhs, lhs ? eq.getLhs() : eq.getRhs()};
      Value indexedOperand = lhs ? eq.getRhs() : eq.getLhs();
      auto loop = llvm::dyn_cast<scf::ForOp>(eq->getParentOp());
      auto isFixedScalar = [&](const std::optional<SourceRef> &ref, Value value) {
        return loop && value && loop.isDefinedOutsideOfLoop(value) && ref && ref->isRooted() &&
               ref->isScalar() && !hasIndexRange(*ref);
      };
      const bool invariant = isFixedScalar(bound.ref, bound.initializer);
      // A varying bound must identify its value at the same iteration as the other initializer.
      SmallVector<Selection> selections;
      if (loop && !invariant && indexedOperand.getDefiningOp<ReadArrayOp>()) {
        if (!bound.ref) {
          forEachLoopReadInitializer(eq, bound.initializer, [&](Value element) {
            // Preserve the iteration slot even when the initializer is a calculation.
            selections.push_back({getDirectReference(solver, element), element});
          });
        } else if (auto locations = getSparseReadSelections(solver, eq, bound.initializer, loop)) {
          for (auto &location : *locations) {
            selections.push_back({std::move(location), {}});
          }
        }
      }
      auto trips = selections.empty() ? std::nullopt : loop.getStaticTripCount();
      if (invariant || (trips && trips->getLimitedValue() == selections.size())) {
        size_t iteration = 0;
        forEachLoopReadInitializer(eq, indexedOperand, [&](Value element) {
          const auto &[selected, selectedValue] = invariant ? bound : selections[iteration++];
          auto ref = getDirectReference(solver, element);
          if (!selected || !ref) {
            return;
          }
          if (selected->isConstant() != ref->isConstant()) {
            const auto &literal = selected->isConstant() ? *selected : *ref;
            const auto &location = selected->isConstant() ? *ref : *selected;
            bool isOne = literal.isConstantLiteral(1);
            if (!hasIndexRange(location) && (isOne || literal.isConstantLiteral(0))) {
              booleanEqualities[location].set(isOne);
            }
          } else if (
              *selected != *ref && isFixedScalar(selected, selectedValue) &&
              isFixedScalar(ref, element)
          ) {
            equalityAliases.unionSets(*selected, *ref);
          }
        });
      }
    } else if (lhs->isRooted() && rhs->isRooted() && *lhs != *rhs) {
      const bool lhsRanged = hasIndexRange(*lhs);
      const bool rhsRanged = hasIndexRange(*rhs);
      if (!lhsRanged && !rhsRanged) {
        equalityAliases.unionSets(*lhs, *rhs);
      } else if (elementwise) {
        // Both accesses use the same indices. Equate only the part covered by both operands.
        auto addAlias = [&](const SourceRef &selected) {
          if (auto left = lhs->intersectElementwiseIndices(*rhs, selected)) {
            equalityAliases.unionSets(*left, *rhs->intersectElementwiseIndices(*lhs, selected));
          }
        };
        if (const auto &sparse = sparseReads[0] ? sparseReads[0] : sparseReads[1]) {
          llvm::for_each(*sparse, addAlias);
        } else {
          addAlias(*lhs);
        }
      } else if (lhsRanged != rhsRanged) {
        const SourceRef &bound = lhsRanged ? *rhs : *lhs;
        Value boundOperand = lhsRanged ? eq.getRhs() : eq.getLhs();
        auto loop = llvm::dyn_cast<scf::ForOp>(eq->getParentOp());
        if (loop && bound.isScalar() && loop.isDefinedOutsideOfLoop(boundOperand)) {
          // Every visited element equals the same scalar, even when the read skips array cells.
          Value indexedOperand = lhsRanged ? eq.getLhs() : eq.getRhs();
          if (auto elements = getSparseReadSelections(solver, eq, indexedOperand, loop)) {
            for (const SourceRef &element : *elements) {
              if (element.isScalar() && !hasIndexRange(element)) {
                equalityAliases.unionSets(element, bound);
              }
            }
          }
        }
      }
    }
  }

  // Compute a transitive closure over the signals.
  if (!signalUsages.empty()) {
    addDependencyGroup(signalUsages.getArrayRef(), elementwise);
    auto leader = signalSets.getOrInsertLeaderValue(signalUsages.front());
    for (const SourceRef &signal : llvm::drop_begin(signalUsages)) {
      signalSets.unionSets(leader, signal);
    }
  }
  for (const auto &[conditionRef, indices] : conditionalUsages) {
    for (const SourceRef &signalRef : markerSignals) {
      if (conditionRef != signalRef) {
        const bool paired =
            !indices.empty() &&
            llvm::equal(indices, getCommonReadIndices(solver, emitOp->getOperands(), signalRef));
        addDependencyEdge(conditionRef, signalRef, paired, /*conditional=*/true);
        addDependencyEdge(signalRef, conditionRef, paired, /*conditional=*/true);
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

void ConstraintDependencyGraph::translateBooleanEqualities(
    const SourceRefRemappings &identityTranslation, const CallOperandIndices &callIndices,
    ConstraintDependencyGraph &res
) const {
  if (booleanEqualities.empty() && equalityAliases.empty()) {
    return;
  }
  // Index exact prefixes so translating one alias per initializer does not rescan the array.
  std::unordered_multimap<SourceRef, const SourceRefLatticeValue *, SourceRef::Hash> identities;
  for (const auto &[formal, replacement] : identityTranslation) {
    identities.emplace(formal, &replacement);
  }
  auto translateIdentity = [&](const SourceRef &source) {
    SourceRefSet result;
    for (auto prefix = FailureOr<SourceRef>(source); succeeded(prefix);
         prefix = prefix->getParentPrefix()) {
      auto [first, last] = identities.equal_range(*prefix);
      auto suffix = source.getPath().drop_front(prefix->getPath().size());
      for (auto it = first; it != last; ++it) {
        result.join(it->second->resolvePath(suffix));
      }
    }
    return result;
  };
  auto translateLiterals = [&](const SourceRef &source, std::bitset<2> literals) {
    auto translated = translateIdentity(source);
    if (translated.size() == 1 && translated.begin()->isRooted()) {
      res.booleanEqualities[*translated.begin()] |= literals;
    }
  };
  for (const auto &[source, literals] : booleanEqualities) {
    translateLiterals(source, literals);
  }

  // Each concrete initializer selects the same coordinates on every member of a proven
  // elementwise equality. Keep these selections separate when the caller supplies mixed bounds.
  std::unordered_map<SourceRef, SourceRefSet, SourceRef::Hash> aliasSelections;
  for (const auto &[element, replacement] : identityTranslation) {
    if (!replacement.isSingleValue() || element.getPath().empty() ||
        !llvm::all_of(element.getPath(), [](const SourceRefIndex &index) {
      return index.isIndex();
    })) {
      continue;
    }
    for (auto prefix = FailureOr<SourceRef>(element); succeeded(prefix);
         prefix = prefix->getParentPrefix()) {
      // Equal aggregates have equal elements at the same suffix.
      auto suffix = element.getPath().drop_front(prefix->getPath().size());
      auto projectSource = [&](const SourceRef &source) {
        if (*source.getRoot() != *element.getRoot() || source.isValidPrefix(element)) {
          return;
        }
        if (suffix.empty()) {
          if (auto it = booleanEqualities.find(source); it != booleanEqualities.end()) {
            translateLiterals(source.narrowRanges(element), it->second);
          }
        }
        if (equalityAliases.contains(source)) {
          const SourceRef &leader = *equalityAliases.findLeader(source);
          aliasSelections[leader].insert(leader.narrowRanges(*prefix).withSuffix(suffix));
        }
      };
      forEachQuerySource(*prefix, /*includeDescendants=*/suffix.empty(), projectSource);
    }
  }

  auto translateClass = [&](auto members, const SourceRef *selection,
                            ArrayRef<SourceRefIndex> suffix = {}) {
    SmallVector<SourceRef> aliases;
    std::optional<SourceRef> leader;
    llvm::SmallDenseMap<SmallVector<Value>, std::map<SmallVector<SourceRefIndex>, SourceRef>, 4>
        callLeaders;
    std::bitset<2> literals;
    for (const SourceRef &member : members) {
      const SourceRef selected =
          selection ? member.narrowRanges(*selection).withSuffix(suffix) : member;
      auto translated = translateIdentity(selected);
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
      if ((hasIndexRange(selected) || hasIndexRange(alias)) &&
          getReferenceArrayIndices(selected) != getReferenceArrayIndices(alias)) {
        // Corresponding call operands retain equal selections within each extracted subarray.
        if (auto indices = callIndices.lookup(*selected.getRoot()); !indices.empty()) {
          auto &descendants = callLeaders[llvm::to_vector(indices)];
          auto [it, inserted] = descendants.try_emplace(getReferenceArrayIndices(selected), alias);
          if (!inserted) {
            if (auto common = alias.intersectElementwiseIndices(it->second, alias)) {
              res.equalityAliases.unionSets(
                  *common, *it->second.intersectElementwiseIndices(alias, alias)
              );
            }
          }
        }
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
  };
  for (const auto *entry : equalityAliases) {
    if (entry->isLeader()) {
      auto members = equalityAliases.members(*entry);
      translateClass(members, nullptr);
      if (auto it = aliasSelections.find(entry->getData()); it != aliasSelections.end()) {
        for (const SourceRef &selection : it->second) {
          auto suffix = selection.getPath().drop_front(entry->getData().getPath().size());
          translateClass(members, &selection, suffix);
        }
      }
    }
  }
}

ConstraintDependencyGraph ConstraintDependencyGraph::translate(
    const SourceRefRemappings &translation, const SourceRefRemappings &identityTranslation,
    const DenseSet<Value> &inexactArgs, const CallOperandIndices &callIndices
) const {
  ConstraintDependencyGraph res(mod, structDef, ctx);
  translateBooleanEqualities(identityTranslation, callIndices, res);
  // Within one call site, every occurrence of a child reference has the same translation.
  std::unordered_map<SourceRef, SourceRefSet, SourceRef::Hash> translatedRefs;
  auto getTranslatedRefs = [&](const SourceRef &ref) -> const SourceRefSet & {
    auto [it, inserted] = translatedRefs.try_emplace(ref);
    if (inserted) {
      it->second = translateRef(ref, translation);
    }
    return it->second;
  };
  for (const auto *entry : signalSets) {
    if (!entry->isLeader()) {
      continue;
    }
    // translate everything in this set first
    std::vector<SourceRef> translatedSignals, translatedConsts;
    for (const SourceRef &member : signalSets.members(*entry)) {
      const auto &translated = getTranslatedRefs(member);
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
  auto translateEndpoint = [&](const SourceRef &ref) -> std::pair<const SourceRefSet &, bool> {
    const auto &mapped = getTranslatedRefs(ref);
    const bool internal = !hasSignal(mapped);
    if (internal && !conditionalDependencyEdges.empty() && !equalityAliases.empty() &&
        !ref.getPath().empty()) {
      auto [cached, inserted] = translatedSubobjects.try_emplace(ref);
      if (inserted) {
        cached->second = translateInternalSubobject(ref, translation);
        cached->second.join(mapped);
      }
      return {cached->second, internal};
    }
    return {mapped, internal};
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
      for (const auto &[target, elementwise] : it->second) {
        visit(target, elementwise, /*conditional=*/true);
      }
    }
  };

  auto initialGroupTargets = [&](unsigned id) -> ArrayRef<SourceRef> {
    // The projected group already connects its visible members. Only bridges need traversal.
    return projectedGroups.test(id) ? ArrayRef<SourceRef>(groupBridges[id]) : dependencyGroups[id];
  };
  // Several child paths can reach the same internal selection. Their next edge sources
  // depend only on that selection. Edge narrowing and group traversal depend on the path.
  using EdgeMatches = SmallVector<const SourceRef *, 1>;
  std::unordered_map<SourceRef, EdgeMatches, SourceRef::Hash> internalEdges;
  // Overlapping ranges can produce quadratically many matches. Keep at most one
  // cached match per graph source on average, and reuse scratch space for the rest.
  size_t remainingMatches = dependencyEdges.size() + conditionalDependencyEdges.size();
  EdgeMatches scratch;
  auto getInternalEdges = [&](const SourceRef &selection) -> ArrayRef<const SourceRef *> {
    if (auto it = internalEdges.find(selection); it != internalEdges.end()) {
      return it->second;
    }
    scratch.clear();
    forEachQuerySource(selection, /*includeDescendants=*/false, [&](const SourceRef &candidate) {
      if (dependencyEdges.contains(candidate) || conditionalDependencyEdges.contains(candidate)) {
        scratch.push_back(&candidate);
      }
    });
    if (scratch.size() > remainingMatches) {
      return scratch;
    }
    remainingMatches -= scratch.size();
    return internalEdges.try_emplace(selection, std::move(scratch)).first->second;
  };
  auto hasInexactMapping = [&](const SourceRef &ref) {
    auto root = ref.getRoot();
    return succeeded(root) && inexactArgs.contains(*root);
  };
  auto translateEdgesFrom = [&](const SourceRef &source, ArrayRef<unsigned> sourceGroups) {
    const auto &translatedSources = translateEndpoint(source).first;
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
        for (const SourceRef *nextSource : getInternalEdges(path.target)) {
          visitTargets(
              *nextSource, remainingGroupTargets,
              [&](const SourceRef &nextTarget, bool nextElementwise, bool nextConditional) {
            if (auto next = path.extend(*nextSource, nextTarget, nextElementwise)) {
              pending.emplace_back(std::move(*next), conditional || nextConditional);
            }
          }
          );
        }
        if (translatedTargets.empty()) {
          continue;
        }
      }
      if (conditional && (hasInexactMapping(path.source) || hasInexactMapping(path.target))) {
        continue;
      }
      const auto &sources =
          path.source == source ? translatedSources : translateEndpoint(path.source).first;
      // Matching call indices preserve correspondence between matching descendant selections.
      // Ranged descendants also need the child's proof that their indices correspond.
      auto from = callIndices.lookup(*path.source.getRoot());
      auto to = callIndices.lookup(*path.target.getRoot());
      const bool paired =
          !from.empty() && llvm::equal(from, to) &&
          (path.elementwise || !hasIndexRange(path.source)) &&
          getReferenceArrayIndices(path.source) == getReferenceArrayIndices(path.target);
      for (const SourceRef &translatedSource : sources) {
        if (translatedSource.isConstant()) {
          continue;
        }
        for (const SourceRef &translatedTarget : translatedTargets) {
          if (translatedTarget.isConstant()) {
            if (conditional) {
              continue;
            }
            auto [it, inserted] = res.constantSets.try_emplace(translatedSource);
            if (inserted) {
              // A narrowed source may be new. Keep its constants visible to later translations.
              res.signalSets.insert(translatedSource);
            }
            it->second.insert(translatedTarget);
          } else if (translatedSource == translatedTarget) {
            continue;
          } else {
            // Prefix translation may add or remove array dimensions. Preserve the proof
            // only when both endpoints retain their original array selections.
            res.addDependencyEdge(
                translatedSource, translatedTarget,
                paired || (path.elementwise &&
                           getReferenceArrayIndices(path.source) ==
                               getReferenceArrayIndices(translatedSource) &&
                           getReferenceArrayIndices(path.target) ==
                               getReferenceArrayIndices(translatedTarget)),
                conditional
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

  // Translate ref2Val as well
  for (const auto &[ref, vals] : ref2Val) {
    for (const auto &translatedRef : getTranslatedRefs(ref)) {
      res.ref2Val[translatedRef].insert(vals.begin(), vals.end());
    }
  }

  // Remapping can merge previously separate equality classes.
  res.propagateBooleanEqualities(res.booleanEqualities);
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
        if (auto constIt = constantSets.find(source); constIt != constantSets.end()) {
          res.insert(constIt->second.begin(), constIt->second.end());
        }
        if (gated) {
          if (auto it = conditionalDependencyEdges.find(source);
              it != conditionalDependencyEdges.end()) {
            for (const auto &[target, elementwise] : it->second) {
              auto selected = elementwise ? target.intersectElementwiseIndices(source, *currRef)
                                          : std::optional(target);
              if (selected) {
                enqueue(*selected, preservesGate(*selected));
                if (!containsSelection(ref, *selected) && !containsSelection(*selected, ref)) {
                  res.insert(*selected);
                }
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
