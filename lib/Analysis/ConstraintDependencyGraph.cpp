//===-- ConstraintDependencyGraph.cpp ---------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "llzk/Analysis/ConstraintDependencyGraph.h"

#include "llzk/Analysis/AnalysisUtil.h"
#include "llzk/Analysis/SourceRefLattice.h"
#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Array/Util/ArrayTypeHelper.h"
#include "llzk/Dialect/Cast/IR/Ops.h"
#include "llzk/Dialect/Constrain/IR/Ops.h"
#include "llzk/Dialect/Felt/IR/Ops.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Dialect/Polymorphic/IR/Types.h"
#include "llzk/Util/Compare.h"
#include "llzk/Util/EffectHelper.h"
#include "llzk/Util/Hash.h"
#include "llzk/Util/SymbolHelper.h"
#include "llzk/Util/TypeHelper.h"

#include <mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h>
#include <mlir/Analysis/DataFlow/DeadCodeAnalysis.h>
#include <mlir/Analysis/DataFlow/DenseAnalysis.h>
#include <mlir/Analysis/SliceWalk.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Utils/IndexingUtils.h>
#include <mlir/IR/Dominance.h>
#include <mlir/IR/Iterators.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/Value.h>
#include <mlir/Interfaces/ControlFlowInterfaces.h>

#include <llvm/ADT/PointerUnion.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallBitVector.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/Support/Debug.h>
#include <llvm/Support/MathExtras.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <numeric>

#define DEBUG_TYPE "llzk-cdg"

using namespace mlir;

namespace llzk {

using namespace array;
using namespace component;
using namespace constrain;
using namespace function;
using namespace pod;

namespace {

/// Mutable aggregates are observed at their use; scalar SSA values retain their definition.
static inline bool isAggregateType(Type type) {
  return llvm::isa<ArrayType, StructType, PodType>(type);
}

/// PODs and arrays carry independently mutable payload; component values are identity handles.
static inline bool isMutableAggregateType(Type type) { return llvm::isa<ArrayType, PodType>(type); }

/// Return whether any component of `ref`'s access path selects a range of array indices.
static inline bool hasIndexRange(const SourceRef &ref) {
  return llvm::any_of(ref.getPath(), [](const SourceRefIndex &i) { return i.isIndexRange(); });
}

/// Return the function whose storage effects can influence this operation.
/// Operations outside functions share the top-level storage scope.
static Operation *getStorageScope(Operation *op) {
  if (auto function = op->getParentOfType<FuncDefOp>()) {
    return function.getOperation();
  }
  while (op->getParentOp() != nullptr) {
    op = op->getParentOp();
  }
  return op;
}

/// A structured loop or the CFG block reentered on a backedge.
using ReplayedLoop = llvm::PointerUnion<Operation *, Block *>;

/// Return whether `address` is rooted at storage allocated anew within `loop`.
/// Such storage cannot carry a write from a previous iteration to the current one.
static bool isAllocatedWithinLoop(const SourceRef &address, ReplayedLoop loop) {
  auto root = address.getRoot();
  if (failed(root)) {
    return false;
  }
  auto result = llvm::dyn_cast<OpResult>(*root);
  if (!result) {
    return false;
  }
  Operation *allocation = result.getOwner();
  bool fresh = llvm::isa<Block *>(loop)
                   ? llvm::cast<Block *>(loop)->findAncestorOpInBlock(*allocation) != nullptr
                   : llvm::cast<Operation *>(loop)->isAncestor(allocation);
  return fresh && (llvm::isa<CreateArrayOp, NewPodOp, CallOp>(result.getOwner()) ||
                   SourceRefLattice::isCopiedAggregateRead(result));
}

using ConstantLattice = mlir::dataflow::Lattice<mlir::dataflow::ConstantValue>;

/// Return the folded integer when constant propagation has resolved a selector.
static IntegerAttr getFoldedSelector(const ConstantLattice *state) {
  if (!state || state->getValue().isUninitialized()) {
    return {};
  }
  return llvm::dyn_cast_if_present<IntegerAttr>(state->getValue().getConstantValue());
}

/// Return the storage operands reachable through this select at the current solver state.
static OperandRange
getSelectDataOperands(arith::SelectOp select, const ConstantLattice *condition) {
  if (auto folded = getFoldedSelector(condition)) {
    return select->getOperands().slice(folded.getValue().isZero() ? 2 : 1, 1);
  }
  return select->getOperands().drop_front();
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

/// Bound the number of selections when each symbolic dimension uses a single range.
static bool canEnumerateStaticDimensions(ArrayType type) {
  uint64_t elements = 1;
  for (int64_t dim : type.getShape()) {
    if (!ShapedType::isDynamic(dim)) {
      elements = llvm::SaturatingMultiply(elements, static_cast<uint64_t>(dim));
    }
  }
  return elements <= 64;
}

/// Substitute caller arguments and qualify callee-local origins by this invocation.
/// The change result describes the prefix substitution alone.
static std::pair<SourceRefLatticeValue, ChangeResult> translateCallReference(
    const SourceRef &ref, const TranslationMap &arguments, Operation *callee, Operation *call
) {
  auto [translated, changed] = SourceRefLatticeValue(ref).replacePrefixes(arguments);
  auto root = ref.getRoot();
  if (changed == ChangeResult::NoChange && succeeded(root) &&
      !isMutableAggregateType(ref.getType()) && !ref.isImmutableGlobal()) {
    // A nested result belongs to the function containing its outermost call site.
    Region *origin = ref.getCallContext().empty() ? root->getParentRegion()
                                                  : ref.getCallContext().back()->getParentRegion();
    if (origin->getParentOfType<FuncDefOp>() == callee) {
      translated = SourceRefLatticeValue(ref.inCallContext(call));
    }
  }
  return {std::move(translated), changed};
}

/// Return `ref` with one path component replaced, preserving the suffix after it.
static FailureOr<SourceRef>
replacePathIndex(const SourceRef &ref, size_t index, const SourceRefIndex &replacement) {
  ensure(index < ref.getPath().size(), "SourceRef path index is out of bounds");
  SourceRef result = ref;
  for (size_t i = index; i < ref.getPath().size(); ++i) {
    auto parent = result.getParentPrefix();
    ensure(succeeded(parent), "could not get SourceRef parent while replacing path index");
    result = *parent;
  }
  auto child = result.createChild(replacement);
  ensure(succeeded(child), "could not create SourceRef replacement path index");
  result = *child;
  for (const SourceRefIndex &suffix : ref.getPath().drop_front(index + 1)) {
    child = result.createChild(suffix);
    ensure(succeeded(child), "could not restore SourceRef suffix after replacing path index");
    result = *child;
  }
  return result;
}

/// Intersect two overlapping selections, retaining a concrete index when either is concrete.
static SourceRefIndex intersectIndex(const SourceRefIndex &lhs, const SourceRefIndex &rhs) {
  ensure(lhs.overlaps(rhs), "index intersection requires overlapping selections");
  if (!lhs.isIndexRange()) {
    return lhs;
  }
  if (!rhs.isIndexRange()) {
    return rhs;
  }
  auto [lhsLow, lhsHigh] = lhs.getIndexRange();
  auto [rhsLow, rhsHigh] = rhs.getIndexRange();
  auto high = lhs.hasUnboundedUpperBound()   ? rhsHigh
              : rhs.hasUnboundedUpperBound() ? lhsHigh
                                             : std::min(lhsHigh, rhsHigh);
  return SourceRefIndex(std::max(lhsLow, rhsLow), high);
}

/// Return disjoint slabs of `rangeAddress` outside an overlapping point or rectangle.
/// Earlier dimensions are restricted to the intersection before splitting the next dimension.
static SmallVector<SourceRef>
subtractAddress(const SourceRef &rangeAddress, const SourceRef &removedAddress) {
  ensure(rangeAddress.overlaps(removedAddress), "addresses must overlap before subtraction");

  SmallVector<SourceRef> result;
  const auto rangePath = rangeAddress.getPath();
  const auto removedPath = removedAddress.getPath();
  SourceRef intersection = rangeAddress;
  for (auto [index, rangeIndex] : llvm::enumerate(rangePath)) {
    if (!rangeIndex.isIndexRange()) {
      continue;
    }
    SourceRefIndex common = intersectIndex(rangeIndex, removedPath[index]);
    const auto [low, high] = rangeIndex.getIndexRange();
    auto [commonLow, commonHigh] = common.isIndexRange()
                                       ? common.getIndexRange()
                                       : std::make_pair(common.getIndex(), common.getIndex() + 1);
    if (low < commonLow) {
      result.push_back(*replacePathIndex(intersection, index, SourceRefIndex(low, commonLow)));
    }
    if (!common.hasUnboundedUpperBound() &&
        (rangeIndex.hasUnboundedUpperBound() || commonHigh < high)) {
      result.push_back(*replacePathIndex(intersection, index, SourceRefIndex(commonHigh, high)));
    }
    intersection = *replacePathIndex(intersection, index, common);
  }
  return result;
}

static bool isNonSingletonArrayWriteTarget(const SourceRefLatticeValue &writeTargets) {
  if (writeTargets.isArray()) {
    return llvm::any_of(
        llvm::seq<size_t>(0, writeTargets.getArraySize()), [&writeTargets](size_t i) {
      return isNonSingletonArrayWriteTarget(writeTargets.getElemFlatIdx(i));
    }
    );
  }
  return !writeTargets.isSingleValue() ||
         llvm::any_of(writeTargets.getScalarValue(), hasIndexRange);
}

/// Return the point address of a statically shaped array element at `flatIndex`.
static SourceRef getArrayElementAddress(const SourceRef &root, size_t flatIndex) {
  auto arrayType = llvm::dyn_cast<ArrayType>(root.getType());
  ensure(arrayType && arrayType.hasStaticShape(), "array element address requires static shape");
  ArrayIndexGen indexGen = ArrayIndexGen::from(arrayType);
  auto indices = indexGen.delinearize(checkedCast<int64_t>(flatIndex), root.getType().getContext());
  ensure(indices.has_value(), "could not delinearize array element address");
  SourceRef address = root;
  for (Attribute attr : *indices) {
    auto child =
        address.createChild(SourceRefIndex(DynamicAPInt(llvm::cast<IntegerAttr>(attr).getValue())));
    ensure(succeeded(child), "could not create array element address");
    address = *child;
  }
  return address;
}

/// Return the aggregate selected by a storage read.
static Value getReadBase(Value value) {
  if (auto read = value.getDefiningOp<MemberReadOp>()) {
    return read.getComponent();
  }
  if (auto read = value.getDefiningOp<ReadArrayOp>()) {
    return read.getArrRef();
  }
  if (auto read = value.getDefiningOp<ReadPodOp>()) {
    return read.getPodRef();
  }
  return {};
}

/// A concrete storage reference can identify an aggregate or one of its subobjects.
static bool isExactStorageReference(const SourceRef &ref) {
  return ref.isRooted() && llvm::none_of(ref.getPath(), [](const SourceRefIndex &index) {
    return index.isIndexRange();
  });
}

/// A call operand preserves identity when its reads select the source from its own SSA root.
static bool preservesSourceIdentity(Value operand, const SourceRefLatticeValue &state) {
  if (!state.isSingleValue() || !isExactStorageReference(state.getSingleValue())) {
    return false;
  }
  while (Value base = getReadBase(operand)) {
    operand = base;
  }
  return operand == *state.getSingleValue().getRoot();
}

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

/// Follow an unmodified array or POD copy to the storage selected at its definition.
static std::optional<SourceRef> getReadOnlyCopySource(DataFlowSolver &solver, Value copy) {
  auto readOnly = [](Value value) {
    return llvm::all_of(value.getUsers(), [](Operation *use) {
      return isa<ReadArrayOp, ExtractArrayOp, ReadPodOp, EmitEqualityOp, EmitContainmentOp>(use);
    });
  };
  if (!SourceRefLattice::isCopiedAggregateRead(copy) || !readOnly(copy)) {
    return std::nullopt;
  }
  SourceRefLatticeValue source;
  if (auto member = copy.getDefiningOp<MemberReadOp>()) {
    SymbolTableCollection tables;
    auto field = member.getMemberDefOp(tables);
    auto owner = SourceRefAnalysis::getDependencyState(solver, member.getComponent());
    if (failed(field) || !owner.isSingleValue()) {
      return std::nullopt;
    }
    return owner.getSingleValue().withSuffix({SourceRefIndex(*field)});
  }
  if (auto record = copy.getDefiningOp<ReadPodOp>()) {
    if (!readOnly(record.getPodRef())) {
      return std::nullopt;
    }
    auto parent = SourceRefAnalysis::getValueState(solver, record.getPodRef());
    auto selected = parent.referencePodRecord(record.getRecordNameAttr());
    if (succeeded(selected)) {
      source = std::move(selected->first);
    }
  } else if (auto access = copy.getDefiningOp<ArrayAccessOpInterface>()) {
    if (!access.isRead() || !readOnly(access.getArrRef())) {
      return std::nullopt;
    }
    auto indices = getArrayAccessIndices(access, [&](Value index) {
      return SourceRefAnalysis::getValueState(solver, index).getConstantValue();
    }, getStaticLoopIndexRange);
    auto parent = SourceRefAnalysis::getValueState(solver, access.getArrRef());
    auto selected = parent.extract(indices);
    if (succeeded(selected)) {
      source = std::move(selected->first);
    }
  }
  return source.isSingleValue() ? std::optional(source.getSingleValue()) : std::nullopt;
}

/// Return the literal or storage location named by an operand. A calculation may have a
/// single source too (for example x + x), so trace only direct reads back to that source.
static std::optional<SourceRef> getDirectReference(DataFlowSolver &solver, Value value) {
  while (auto read = value.getDefiningOp<ReadArrayOp>()) {
    Value initializer = getReadOnlyInitializer(read);
    if (!initializer) {
      break;
    }
    value = initializer;
  }
  auto state = SourceRefAnalysis::getValueState(solver, value);
  if (!state.isSingleValue()) {
    return std::nullopt;
  }
  SourceRef ref = state.getSingleValue();
  Value root = ref.isConstant() ? *ref.getConstant() : *ref.getRoot();
  while (value != root) {
    auto *read = value.getDefiningOp();
    if (!llvm::isa_and_present<MemberReadOp, ReadPodOp, ReadArrayOp, ExtractArrayOp>(read)) {
      return std::nullopt;
    }
    value = read->getOperand(0);
  }
  // Keep the complete logical selection even when nested copies materialize their cells.
  llvm::SmallPtrSet<Value, 4> visitedCopies;
  while (ref.isRooted()) {
    Value copy = *ref.getRoot();
    auto source = getReadOnlyCopySource(solver, copy);
    if (!source) {
      break;
    }
    if (!visitedCopies.insert(copy).second) {
      // A loop-carried aggregate can feed a snapshot back to its own source.
      return state.getSingleValue();
    }
    ref = ref.translateSuffix(ref.getPath(), *source);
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

/// An equality between arrays compares corresponding cells. Keep concrete dependencies separate
/// only when the contents at the constraint still name those same cells on both operands.
static SmallVector<std::pair<SourceRef, SourceRef>, 0> getMaterializedEqualityPairs(
    DataFlowSolver &solver, EmitEqualityOp eq, const SourceRef &lhs, const SourceRef &rhs,
    size_t numSignals
) {
  auto type = llvm::dyn_cast<ArrayType>(eq.getLhs().getType());
  if (!type || !type.hasStaticShape() || eq.getRhs().getType() != type || numSignals <= 2 ||
      type.getNumElements() != checkedCast<int64_t>(numSignals / 2) || numSignals % 2 != 0) {
    return {};
  }
  auto strides = mlir::computeStrides(type.getShape());
  SmallVector<std::pair<SourceRef, SourceRef>, 0> pairs;
  for (int64_t i = 0; i < type.getNumElements(); ++i) {
    auto coordinates = mlir::delinearize(i, strides);
    SourceRef::Path suffix(coordinates.begin(), coordinates.end());
    pairs.emplace_back(lhs.withSuffix(suffix), rhs.withSuffix(suffix));
  }
  for (auto [side, operand] : llvm::enumerate(eq->getOperands())) {
    auto storage = SourceRefAnalysis::getValueState(solver, operand);
    if (!storage.isSingleValue()) {
      return {};
    }
    const SourceRef &root = side == 0 ? lhs : rhs;
    SourceRefLatticeValue addresses(type.getShape());
    for (auto [i, pair] : llvm::enumerate(pairs)) {
      const SourceRef &cell = side == 0 ? pair.first : pair.second;
      auto suffix = cell.getPath().drop_front(root.getPath().size());
      (void)addresses.getElemFlatIdx(i).insert(storage.getSingleValue().withSuffix(suffix));
    }
    auto observed = SourceRefAnalysis::getDependencyState(solver, addresses, eq);
    for (auto [i, pair] : llvm::enumerate(pairs)) {
      const auto &cell = observed.getElemFlatIdx(i);
      if (!cell.isSingleValue() ||
          cell.getSingleValue() != (side == 0 ? pair.first : pair.second)) {
        return {};
      }
    }
  }
  return pairs;
}

/// Whether a translated endpoint has a signal that its caller can query.
static bool hasSignal(const SourceRefSet &refs) {
  return llvm::any_of(refs, [](const SourceRef &ref) { return !ref.isConstant(); });
}

/// Recognize a complete elementwise copy with an unconditional write and a unit-step induction.
/// More general loops retain the existing conservative storage dependencies.
static WriteArrayOp getFullyOverwrittenLoopArrayWrite(Value value) {
  auto read = value.getDefiningOp<ReadArrayOp>();
  auto whileResult = read ? llvm::dyn_cast<OpResult>(read.getArrRef()) : OpResult();
  auto whileOp = whileResult ? whileResult.getDefiningOp<scf::WhileOp>() : scf::WhileOp();
  if (!whileOp || whileResult.getResultNumber() >= whileOp.getInits().size() ||
      whileOp->getBlock() != read->getBlock() || !whileOp->isBeforeInBlock(read)) {
    return nullptr;
  }

  Value initializer = whileOp.getInits()[whileResult.getResultNumber()];
  auto arrayType = llvm::dyn_cast<ArrayType>(initializer.getType());
  if (!initializer.getDefiningOp<NonDetOp>() || !arrayType || !arrayType.hasStaticShape() ||
      arrayType.getShape().size() != 1) {
    return nullptr;
  }

  unsigned resultNumber = whileResult.getResultNumber();
  Value carried = whileOp.getAfter().front().getArgument(whileResult.getResultNumber());
  if (whileOp.getConditionOp().getArgs()[resultNumber] !=
          whileOp.getBeforeArguments()[resultNumber] ||
      whileOp.getYieldOp().getOperand(resultNumber) != carried) {
    return nullptr;
  }
  WriteArrayOp coveringWrite;
  for (auto write : whileOp.getAfter().front().getOps<WriteArrayOp>()) {
    if (write.getArrRef() != carried || write.getIndices().size() != 1 || coveringWrite) {
      return nullptr;
    }
    auto range = getStaticLoopIndexRange(write.getIndices().front());
    auto indexCast = write.getIndices().front().getDefiningOp<cast::FeltToIndexOp>();
    auto index = indexCast ? llvm::dyn_cast<BlockArgument>(indexCast.getValue()) : BlockArgument();
    if (!range || range->first != 0 || range->second != arrayType.getDimSize(0) || !index ||
        index.getOwner() != &whileOp.getAfter().front()) {
      return nullptr;
    }
    auto initial = whileOp.getInits()[index.getArgNumber()].getDefiningOp<felt::FeltConstantOp>();
    auto next =
        whileOp.getYieldOp().getOperand(index.getArgNumber()).getDefiningOp<felt::AddFeltOp>();
    if (!initial || initial.getValue().getReducedValueOrRaw() != 0 || !next) {
      return nullptr;
    }
    Value stepValue = next.getLhs() == index   ? next.getRhs()
                      : next.getRhs() == index ? next.getLhs()
                                               : Value();
    auto step =
        stepValue ? stepValue.getDefiningOp<felt::FeltConstantOp>() : felt::FeltConstantOp();
    auto source = write.getRvalue().getDefiningOp<ReadArrayOp>();
    if (!step || step.getValue().getReducedValueOrRaw() != 1 || !source ||
        source.getArrRef() == carried || !llvm::equal(source.getIndices(), write.getIndices())) {
      return nullptr;
    }
    coveringWrite = write;
  }
  if (!coveringWrite) {
    return nullptr;
  }
  auto mayWriteStorage = [](Operation &op) {
    // A checked index cast can terminate execution, but cannot modify the array.
    return !llvm::isa<ReadArrayOp, ExtractArrayOp, cast::FeltToIndexOp>(op) &&
           (op.getNumRegions() || hasUnknownOrNonReadEffect(&op));
  };
  for (Operation &op : whileOp.getAfterBody()->without_terminator()) {
    if (&op != coveringWrite.getOperation() && mayWriteStorage(op)) {
      return nullptr;
    }
  }
  // The final condition executes after the last copy and can write the initializer back.
  if (llvm::any_of(whileOp.getBeforeBody()->without_terminator(), mayWriteStorage)) {
    return nullptr;
  }
  // A later write, including through an alias, can reintroduce the same zero initializer.
  for (Operation *op = whileOp->getNextNode(); op != read.getOperation(); op = op->getNextNode()) {
    if (mayWriteStorage(*op)) {
      return nullptr;
    }
  }
  return coveringWrite;
}

/// Recognize a literal zero written to this array before the loop.
static bool isZeroInitializerWrite(const SourceRef &ref, Value initializer) {
  auto value = ref.getConstant();
  if (!ref.isConstantLiteral(0) || failed(value)) {
    return false;
  }
  return llvm::any_of(value->getUsers(), [initializer](Operation *user) {
    auto write = llvm::dyn_cast<WriteArrayOp>(user);
    return write && write.getArrRef() == initializer;
  });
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

/// Return the non-carried addend of a reachable loop-carried sum initialized to zero.
static Value getNeutralWhileSumAddend(DataFlowSolver &solver, Value value) {
  auto result = llvm::dyn_cast<OpResult>(value);
  auto whileOp =
      result ? llvm::dyn_cast_if_present<scf::WhileOp>(result.getDefiningOp()) : scf::WhileOp();
  if (!whileOp || !dataflow::isOperationLive(solver, whileOp.getYieldOp())) {
    return {};
  }

  unsigned resultNumber = result.getResultNumber();
  if (resultNumber >= whileOp.getInits().size() ||
      resultNumber >= whileOp.getYieldOp().getNumOperands() ||
      whileOp.getConditionOp().getArgs()[resultNumber] !=
          whileOp.getBeforeArguments()[resultNumber]) {
    return {};
  }
  Value init = whileOp.getInits()[resultNumber];
  auto zero = init.getDefiningOp<felt::FeltConstantOp>();
  if (!zero || zero.getValue().getReducedValueOrRaw() != 0) {
    return {};
  }

  Value carried = whileOp.getAfter().front().getArgument(resultNumber);
  Value yielded = whileOp.getYieldOp().getOperand(resultNumber);
  auto add = yielded.getDefiningOp<felt::AddFeltOp>();
  // Doubling the accumulator keeps the result dependent on its zero initializer.
  if (!add || llvm::count(add->getOperands(), carried) != 1) {
    return {};
  }
  return add.getLhs() == carried ? add.getRhs() : add.getLhs();
}

} // namespace

//===----------------------------------------------------------------------===//
// SourceRefAnalysis
//===----------------------------------------------------------------------===//

/// Solver-owned state for aggregate storage dependencies discovered by `SourceRefAnalysis`.
///
/// The ordinary `SourceRefLattice` records the storage addresses represented by each SSA value.
/// This state separately records copied values written to those addresses and aliases for
/// identity-bearing component handles. It is anchored before the top-level operation so
/// static dependency queries can retrieve it from the solver without retaining a pointer to the
/// analysis instance. The state is created lazily when the analysis first records a storage write.
class SourceRefAnalysis::StorageState : public AnalysisState {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StorageState)

  using AnalysisState::AnalysisState;

  /// Notification state for a storage query or a function's caller-visible effects.
  /// Its revision changes only when a recorded write or alias actually changes.
  class ScopeState : public AnalysisState {
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ScopeState)
    using AnalysisState::AnalysisState;

    void advance() { ++revision; }

    /// A query needs only one pending visit; it will observe the latest storage revision.
    void consume() {
      coalesce = true;
      pending = false;
    }

    void print(raw_ostream &os) const override { os << "storage revision " << revision; }

  protected:
    void onUpdate(DataFlowSolver *dataflowSolver) const override {
      if (coalesce && pending) {
        return;
      }
      pending = coalesce;
      AnalysisState::onUpdate(dataflowSolver);
    }

  private:
    size_t revision = 0;
    bool coalesce = false;
    mutable bool pending = false;
  };

  /// Associate this state with the top-level operation whose writes it models.
  void setTop(Operation *op, DataFlowSolver &dataflowSolver) {
    solver = &dataflowSolver;
    ensure(top == nullptr || top == op, "storage state cannot span top-level operations");
    if (top == nullptr) {
      // Reversing a bottom-up CFG traversal visits reachable blocks in reverse postorder,
      // while retaining the original order of operations and nested regions within blocks.
      op->walk<WalkOrder::PreOrder, ReverseDominanceIterator<>>([this](Operation *nested) {
        operations.push_back(nested);
      });
      std::reverse(operations.begin(), operations.end());
      for (auto [i, nested] : llvm::enumerate(operations)) {
        operationOrder.try_emplace(nested, i);
        auto *scope = nested->getParentOfType<FuncDefOp>().getOperation();
        scopeBegins.try_emplace(scope, i);
        if (Block *block = nested->getBlock(); block && !block->getParent()->hasOneBlock()) {
          scopesWithCFG.insert(scope);
        }
      }
    }
    top = op;
  }

  /// Find the storage state for the top-level operation containing a query.
  static const StorageState *lookup(DataFlowSolver &solver, Operation *op) {
    while (op->getParentOp()) {
      op = op->getParentOp();
    }
    return solver.lookupState<StorageState>(solver.getProgramPointBefore(op));
  }

  /// Track operations whose snapshots must be refreshed when earlier effects change.
  void registerConsumer(Operation *op) { consumers[getStorageScope(op)].insert(op); }

  /// Resolve known storage writes transitively, preserving unwritten and cyclic addresses.
  SourceRefLatticeValue
  resolveDependencies(const SourceRefLatticeValue &addresses, Operation *before) const;

  /// Follow component-handle assignments without substituting the component's member values.
  SourceRefLatticeValue
  resolveHandles(const SourceRefLatticeValue &handles, Operation *before) const;

  /// Retrieve the predicates that chose a captured handle without treating them as storage roots.
  SourceRefLatticeValue
  resolveHandlePredicates(const SourceRefLatticeValue &handles, Operation *before) const {
    ResolutionState state;
    return resolveAt(handles, before, state, Resolution::HandlePredicates);
  }

  /// Translate callee dependencies using the caller's contents at entry to the call.
  SourceRefLatticeValue translateCallDependencies(
      const SourceRefLatticeValue &value, const TranslationMap &translation, Operation *call
  ) const;

  /// Record a storage write for later dependency queries.
  void recordStorageWrite(
      Operation *op, size_t writeIndex, const SourceRefLatticeValue &addresses,
      const SourceRefLatticeValue &value, Value rhs, bool mayBeSkipped = false,
      bool seedUnwrittenAlternative = false
  );

  /// Rebase an identity-bearing component handle to the storage receiving it.
  void recordAggregateAlias(
      Operation *op, size_t aliasIndex, const SourceRefLatticeValue &source,
      const SourceRefLatticeValue &target, bool mayBeSkipped = false
  );

  /// Record writes through shared component handles; array/POD arguments are independent copies.
  void recordCalleeStorageWrites(
      CallOpInterface call, FuncDefOp callee, const TranslationMap &translation
  );

  /// Give returned arrays/PODs independent storage, including returned arguments and slices.
  /// Component handles inside the returned value retain their identity.
  SourceRefLatticeValue recordReturnedAggregate(
      OpResult result, ArrayRef<std::pair<Operation *, SourceRefLatticeValue>> returnValues,
      const TranslationMap &translation
  );

  void print(raw_ostream &os) const override { os << "SourceRefAnalysis::StorageState"; }

private:
  /// A call translation applied after resolving a copied leaf in its original scope.
  struct CopyTranslation {
    TranslationMap arguments;
    Operation *call;
    std::optional<std::pair<SourceRef, SourceRef>> rebase;

    bool operator==(const CopyTranslation &rhs) const {
      return call == rhs.call && rebase == rhs.rebase && arguments.size() == rhs.arguments.size() &&
             llvm::all_of(arguments, [&](const auto &entry) {
        return llvm::is_contained(rhs.arguments, entry);
      });
    }
  };

  /// An elementwise copy whose last `depth` path components correspond to the destination's
  /// last `depth` components. Prefix selections (including a selected matrix row) stay fixed.
  /// `before` names the source observation point, never the state of a later destination read.
  struct DeferredCopy {
    SourceRef source;
    Operation *before;
    size_t depth;
    SmallVector<CopyTranslation, 0> translations;

    bool operator==(const DeferredCopy &) const = default;
  };

  enum class Resolution : std::uint8_t { Dependencies, Handles, HandlePredicates };

  /// Resolved dependencies and delayed elementwise alternatives at a storage location.
  struct StorageValue {
    SourceRefLatticeValue dependencies;
    SmallVector<DeferredCopy, 0> copies;
    /// Frozen scalar dependencies of a component choice, separate from its instance identities.
    SmallVector<SourceRef, 0> handlePredicates;

    void addHandlePredicate(const SourceRef &ref) {
      auto *pos = llvm::lower_bound(handlePredicates, ref);
      if (pos == handlePredicates.end() || *pos != ref) {
        handlePredicates.insert(pos, ref);
      }
    }

    StorageValue() = default;
    StorageValue(SourceRefLatticeValue value) : dependencies(std::move(value)) {}

    /// Join alternatives without resolving or duplicating a deferred copy.
    void update(const StorageValue &rhs) {
      (void)dependencies.update(rhs.dependencies);
      for (const auto &ref : rhs.handlePredicates) {
        addHandlePredicate(ref);
      }
      for (const DeferredCopy &copy : rhs.copies) {
        if (!llvm::is_contained(copies, copy)) {
          copies.push_back(copy);
        }
      }
    }

    bool operator==(const StorageValue &) const = default;
  };

  // libstdc++'s variant move path calls std::get after emplacing the same alternative.
  // The generated move assignment cannot reach the reported bad_variant_access.
  // NOLINTNEXTLINE(bugprone-exception-escape)
  struct StorageWrite {
    SourceRefLatticeValue addresses;
    StorageValue value;
    bool mayBeSkipped;
    bool seedUnwrittenAlternative;
    /// All ranged dimensions belong to the copied payload, not an unknown destination index.
    bool coversRange = false;

    /// Attach dependencies after the destination has been projected to a leaf.
    void addSelectDependencies(const SourceRefLatticeValue &predicates) {
      if (predicates.getScalarValue().empty()) {
        return;
      }
      auto leaves = addresses.foldToScalar();
      if (!leaves.empty() && llvm::isa<StructType>(leaves.begin()->getType())) {
        for (const auto &ref : predicates.getScalarValue()) {
          value.addHandlePredicate(ref);
        }
      } else {
        (void)value.dependencies.update(predicates);
      }
    }

    bool operator==(const StorageWrite &) const = default;
  };

  // StorageWrite can exceed LLVM's size limit for the default inline capacity.
  using StorageWrites = SmallVector<StorageWrite, 0>;

  // As above, the variant move path's std::get follows a matching emplace.
  // NOLINTNEXTLINE(bugprone-exception-escape)
  struct AggregateAlias {
    SourceRefLatticeValue source;
    SourceRefLatticeValue target;
    bool mayBeSkipped;

    bool operator==(const AggregateAlias &) const = default;
  };

  // NOLINTNEXTLINE(bugprone-exception-escape)
  struct MaterializedStorage {
    DenseMap<SourceRef, StorageValue> values;
    DenseSet<SourceRef> skippedFirstWrites;
    /// Ranges whose every element has contents, including conditional alternatives.
    DenseSet<SourceRef> coveredRanges;

    /// Addresses in `values`, grouped by their storage root for dependency lookups.
    DenseMap<Value, SmallVector<SourceRef>> valuesByRoot;

    void materializeOperation(
        const StorageState &state, Operation *op, TranslationMap &aliases, bool forceMayBeSkipped,
        ReplayedLoop replayedLoop = {}
    );

  private:
    /// Add or remove an address from the root index when `values` changes.
    void indexAddress(const SourceRef &address);
    void unindexAddress(const SourceRef &address);
    void eraseValue(const SourceRef &address);

    /// Remove the portion of earlier writes superseded by a definite point or range write.
    void invalidateOverlappingWrites(const SourceRef &address);

    void applyWrite(
        const SourceRef &address, const StorageValue &value, bool maySkip,
        bool seedUnwrittenAlternative, bool coversRange
    );

    void materializeWrite(
        const SourceRef &address, const StorageValue &value, bool maySkip,
        bool seedUnwrittenAlternative, bool resolveSelfReference, const TranslationMap &aliases,
        bool coversRange = false
    );

    void materializeAddressedWrite(
        const SourceRefLatticeValue &addresses, const StorageValue &value, bool maySkip,
        bool seedUnwrittenAlternative, const TranslationMap &aliases, ReplayedLoop replayedLoop,
        bool coversRange
    );
  };

  /// Storage and alias state immediately before an operation in preorder.
  ///
  /// Snapshots contain only the ordinary program-order replay. Loop backedge
  /// effects are query-specific and are applied after retrieving a snapshot.
  struct MaterializedSnapshot {
    TranslationMap aliases;
    MaterializedStorage storage;
  };

  /// Per-query snapshots and recursion guards, qualified by source observation point.
  struct ResolutionState {
    DenseMap<Operation *, std::unique_ptr<MaterializedSnapshot>> snapshots;
    DenseSet<std::pair<Operation *, SourceRef>> active;
  };

  /// Bound replay work while avoiding a full state copy at every query point.
  static constexpr size_t checkpointStride = 64;

  /// Apply all known aggregate-storage aliases to a lattice value.
  static SourceRefLatticeValue
  canonicalize(const SourceRefLatticeValue &value, const TranslationMap &aliases);

  /// Apply aggregate aliases recorded for `op` to `aliases`.
  void applyAggregateAliases(
      Operation *op, TranslationMap &aliases, bool forceMayBeSkipped = false
  ) const;

  enum class CFGEffect : std::uint8_t { Unreachable, Conditional, Definite };
  /// Classify a write against the blocks that can reach an observation or exit its scope.
  CFGEffect getCFGEffect(Operation *op, Operation *before) const;

  /// Materialize storage and aliases at `before`, replaying from a sparse checkpoint.
  MaterializedSnapshot materializeSnapshot(Operation *before) const;

  /// Discard checkpoints whose program-order replay includes `op`.
  void invalidateCheckpointsFrom(Operation *op);

  static SourceRefLatticeValue projectChild(
      const SourceRefLatticeValue &value, const SourceRef &storedAddress,
      const SourceRef &readAddress
  );

  SourceRefLatticeValue resolve(
      const SourceRefLatticeValue &input, const TranslationMap &aliases,
      const MaterializedStorage &storage, Operation *before, ResolutionState &state,
      Resolution mode = Resolution::Dependencies
  ) const;

  /// Resolve a selection in a cached snapshot, sharing recursion guards across copies and calls.
  SourceRefLatticeValue resolveAt(
      const SourceRefLatticeValue &input, Operation *before, ResolutionState &state,
      Resolution mode = Resolution::Dependencies
  ) const;

  /// Project a destination selection into a deferred copy before observing its source.
  SourceRefLatticeValue resolveCopy(
      const DeferredCopy &copy, const SourceRef &storedAddress, const SourceRef &readAddress,
      ResolutionState &state, Resolution mode
  ) const;

  SourceRefLatticeValue translateCallDependencies(
      const SourceRefLatticeValue &value, const TranslationMap &translation, Operation *call,
      ResolutionState &state
  ) const;

  /// Translate resolved values now and attach call translations to delayed alternatives.
  StorageValue translateCopyValue(
      const StorageValue &value, const TranslationMap &translation, Operation *call,
      std::optional<std::pair<SourceRef, SourceRef>> rebase = std::nullopt
  );

  /// Select writes to component members, resolving handles stored in copied arrays/PODs.
  /// Replacing a handle slot itself is a local value write, not a write to its component.
  SourceRefLatticeValue
  getSharedWriteTargets(const SourceRefLatticeValue &addresses, Operation *before) const;

  void recordCalleeStorageWritesImpl(
      Operation *op, const TranslationMap &translation, const TranslationMap &calleeAliases,
      SmallVectorImpl<StorageWrite> &translatedWrites, bool callMayBeSkipped, Operation *callSite
  );

  /// Translate caller-visible aggregate aliases from a callee operation.
  void recordCalleeAggregateAliasesImpl(
      Operation *op, const TranslationMap &translation,
      SmallVectorImpl<AggregateAlias> &translatedAliases, bool callMayBeSkipped
  ) const;

  /// Expand a mutable copy into independent leaf snapshots, preserving component handles.
  void appendStorageCopy(
      Operation *op, const SourceRefLatticeValue &addresses, const SourceRefLatticeValue &value,
      Type type, bool mayBeSkipped, bool seedUnwrittenAlternative,
      const MaterializedSnapshot &snapshot, SmallVectorImpl<StorageWrite> &writes, size_t depth = 0,
      bool hasCopiedRange = false
  ) const;

  /// Revisit storage consumers and callers when this operation's effects change.
  void notifyChanged(Operation *op) {
    DenseSet<Operation *> notified;
    notifyChanged(op, notified);
  }

  /// Propagate capture invalidation through callers even when their copy descriptors agree.
  void notifyChanged(Operation *op, DenseSet<Operation *> &notified) {
    if (!notified.insert(op).second) {
      return;
    }
    invalidateCheckpointsFrom(op);
    auto notify = [&](Operation *anchorOp) {
      auto *state = solver->getOrCreateState<ScopeState>(solver->getProgramPointBefore(anchorOp));
      state->advance();
      solver->propagateIfChanged(state, ChangeResult::Change);
    };
    Operation *scope = getStorageScope(op);
    notify(scope);
    bool hasCFG = scopesWithCFG.contains(op->getParentOfType<FuncDefOp>().getOperation());
    for (Operation *consumer : consumers[scope]) {
      // A CFG backedge can revisit a consumer earlier in reverse postorder.
      bool affected = hasCFG || operationOrder.lookup(op) < operationOrder.lookup(consumer);
      // Earlier observations can still see this write on a subsequent loop iteration.
      for (Operation *parent = op->getParentOp(); !affected && parent && parent != scope;
           parent = parent->getParentOp()) {
        if (!llvm::isa<LoopLikeOpInterface>(parent) || !parent->isAncestor(consumer)) {
          continue;
        }
        // A fresh allocation or copied read cannot carry its own contents into the
        // previous iteration. Only writes to persistent storage need a backward revisit.
        for (const auto &[index, writes] : storageWrites[op]) {
          affected |= llvm::any_of(writes, [&](const StorageWrite &write) {
            return llvm::any_of(write.addresses.foldToScalar(), [&](const SourceRef &address) {
              return !isAllocatedWithinLoop(address, parent);
            });
          });
        }
        affected |= !aggregateAliases[op].empty();
      }
      if (affected) {
        notify(consumer);
      }
    }
    if (auto callers = deferredCallers.find(scope); callers != deferredCallers.end()) {
      for (Operation *caller : callers->second) {
        notifyChanged(caller, notified);
      }
    }
  }

  /// Call sites whose delayed values observe storage in the keyed function scope.
  DenseMap<Operation *, llvm::SetVector<Operation *>> deferredCallers;

  /// Operations to revisit when storage effects change, grouped by `getStorageScope`.
  DenseMap<Operation *, llvm::SetVector<Operation *>> consumers;

  /// Owning solver used to propagate storage changes through `ScopeState` notifications.
  DataFlowSolver *solver = nullptr;

  /// Top-level operation whose storage effects and operation traversal this state models.
  Operation *top = nullptr;

  /// Storage writes grouped by source operation and stable initializer index.
  /// Grouping preserves initializer indices when a mutable copy expands into leaf writes.
  DenseMap<Operation *, std::map<size_t, StorageWrites>> storageWrites;

  /// Component-handle alias events in replay order for each source operation.
  DenseMap<Operation *, SmallVector<AggregateAlias>> aggregateAliases;

  /// Scopes that require block reachability and dominance during storage replay.
  DenseSet<Operation *> scopesWithCFG;
  DominanceInfo dominance;

  /// Operation-to-index lookup for the traversal recorded in `operations` by `setTop`.
  /// Used to order storage effects, identify affected consumers, and locate checkpoints.
  DenseMap<Operation *, size_t> operationOrder;

  /// Operations in the traversal order recorded by `setTop`, used for storage replay.
  SmallVector<Operation *> operations;

  /// First traversal index for each enclosing function, or nullptr for operations outside one.
  /// Bounds the initial replay needed to materialize that scope's snapshots.
  DenseMap<Operation *, size_t> scopeBegins;

  /// Sparse snapshots keyed by enclosing function (nullptr outside functions), then traversal
  /// index. Each snapshot precedes its indexed operation and excludes query-specific loop
  /// backedge effects. Function-local snapshots include other functions' effects only through
  /// translated calls, avoiding copies of unrelated allocations for each query.
  mutable DenseMap<Operation *, std::map<size_t, MaterializedSnapshot>> checkpoints;
};

const SourceRefAnalysis::Lattice *SourceRefAnalysis::getLattice(DataFlowSolver &solver, Value val) {
  return solver.lookupState<Lattice>(val);
}

SourceRefLatticeValue SourceRefAnalysis::getValueState(DataFlowSolver &solver, Value val) {
  if (const auto *state = getLattice(solver, val)) {
    return state->getValue();
  }
  return SourceRefLattice::getDefaultValue(val);
}

/// Retain the initial component at an unresolved aggregate path as a value, not a live slot.
static SourceRefLatticeValue captureComponentHandles(const SourceRefLatticeValue &value) {
  if (value.isArray()) {
    SourceRefLatticeValue captured(value.getArrayShape());
    for (size_t i = 0; i < value.getArraySize(); ++i) {
      (void)captured.getElemFlatIdx(i).setValue(captureComponentHandles(value.getElemFlatIdx(i)));
    }
    return captured;
  }
  SourceRefLatticeValue captured;
  for (const SourceRef &ref : value.getScalarValue()) {
    (void)captured.insert(llvm::isa<StructType>(ref.getType()) ? ref.captureComponent() : ref);
  }
  return captured;
}

/// Cache completed SSA observations and guard recursive scalar and selector queries.
struct SourceRefAnalysis::ObservedDependencyQuery {
  DenseMap<Value, SourceRefLatticeValue> completed;
  llvm::SmallPtrSet<Value, 4> activeLoopValues;
};

/// Return the executable operands forwarded to a CFG argument or an SCF argument or result.
/// A null input denotes an argument produced by a terminator without a known SSA operand.
static std::optional<SmallVector<Value, 2>>
getForwardedInputs(DataFlowSolver &solver, Value value) {
  auto arg = llvm::dyn_cast<BlockArgument>(value);
  SmallVector<Value, 2> inputs;
  if (arg && !arg.getOwner()->isEntryBlock()) {
    Block *block = arg.getOwner();
    for (auto pred = block->pred_begin(); pred != block->pred_end(); ++pred) {
      auto *edge = solver.getLatticeAnchor<mlir::dataflow::CFGEdge>(std::make_pair(*pred, block));
      const auto *executable = solver.lookupState<mlir::dataflow::Executable>(edge);
      Operation *term = (*pred)->getTerminator();
      unsigned index = pred.getSuccessorIndex();
      auto fold = [&](Value selector) {
        return getFoldedSelector(solver.lookupState<ConstantLattice>(selector));
      };
      if (executable && executable->isLive() && dataflow::canTakeSuccessor(term, index, fold)) {
        auto branch = llvm::dyn_cast<BranchOpInterface>(term);
        inputs.push_back(branch ? branch.getSuccessorOperands(index)[arg.getArgNumber()] : Value());
      }
    }
    return inputs;
  }
  Operation *op = arg ? arg.getOwner()->getParentOp() : value.getDefiningOp();
  if (!llvm::isa_and_present<
          scf::ForOp, scf::WhileOp, scf::IfOp, scf::IndexSwitchOp, scf::ExecuteRegionOp>(op)) {
    return std::nullopt;
  }
  auto branch = llvm::cast<RegionBranchOpInterface>(op);
  RegionSuccessor successor = arg ? RegionSuccessor(arg.getParentRegion()) : RegionSuccessor(op);
  ValueRange forwarded = branch.getSuccessorInputs(successor);
  auto position = llvm::find(forwarded, value);
  if (position == forwarded.end()) {
    return std::nullopt; // The scf.for induction variable is produced by the loop.
  }
  auto index = position - forwarded.begin();
  auto *point =
      arg ? solver.getProgramPointBefore(arg.getOwner()) : solver.getProgramPointAfter(op);
  const auto *predecessors = solver.lookupState<mlir::dataflow::PredecessorState>(point);
  if (predecessors) {
    // The while condition forwards its payload to the body and results. Its predicate
    // is a control input and is excluded by getSuccessorOperands.
    for (Operation *pred : predecessors->getKnownPredecessors()) {
      OperandRange operands =
          pred == op
              ? branch.getEntrySuccessorOperands(successor)
              : llvm::cast<RegionBranchTerminatorOpInterface>(pred).getSuccessorOperands(successor);
      inputs.push_back(operands[index]);
    }
  }
  return inputs;
}

/// Resolve one SSA dependency expression at each operand's observation point.
SourceRefLatticeValue SourceRefAnalysis::getObservedDependencies(
    DataFlowSolver &solver, Value val, ObservedDependencyQuery &query
) {
  // A backedge can cut a traversal short. Only share observations made outside a recurrence.
  if (query.activeLoopValues.empty()) {
    if (auto found = query.completed.find(val); found != query.completed.end()) {
      return found->second;
    }
  }
  auto compute = [&]() -> SourceRefLatticeValue {
    Operation *def = val.getDefiningOp();
    if (!isAggregateType(val.getType())) {
      if (auto inputs = getForwardedInputs(solver, val)) {
        // Control flow carries SSA observations, even when their raw lattices still name storage.
        // A backedge can lead back to an argument already in this query.
        SourceRefLatticeValue dependencies;
        if (query.activeLoopValues.insert(val).second) {
          // The accumulator starts at zero and only changes by this addend. Follow it once,
          // including any explicit use it makes of the initializer or the accumulator.
          if (Value addend = getNeutralWhileSumAddend(solver, val)) {
            inputs->assign(1, addend);
          }
          for (Value input : *inputs) {
            (void)dependencies.update(
                input ? getObservedDependencies(solver, input, query)
                      : SourceRefLattice::getDefaultValue(val)
            );
          }
          query.activeLoopValues.erase(val);
        }
        return dependencies;
      }
      // Calls already translate scalar dependencies from their return sites. Resolving that
      // snapshot again could replace an unwritten source with a later write in the caller.
      if (llvm::isa_and_present<CallOpInterface>(def)) {
        return SourceRefAnalysis::getValueState(solver, val);
      }
      // The raw lattice deliberately erases intermediate arithmetic operations. Follow their
      // SSA operands here so a read used after an overwrite keeps its original observation point.
      if (def && def->getNumRegions() == 0 &&
          !llvm::isa<ArrayAccessOpInterface, PodAccessOpInterface, MemberRefOpInterface>(def) &&
          failed(SourceRefLattice::getSourceRef(val))) {
        SourceRefLatticeValue dependencies;
        for (Value operand : def->getOperands()) {
          (void)dependencies.update(getObservedDependencies(solver, operand, query));
        }
        return dependencies;
      }
    }
    // Region-branch result lattices merge the references carried by their exiting regions, but a
    // storage-backed yielded value must be resolved at the region terminator rather than before
    // the enclosing operation. Resolving it before the region branch would omit writes performed
    // earlier in the region.
    if (auto result = llvm::dyn_cast<OpResult>(val)) {
      auto regionBranch = llvm::dyn_cast<RegionBranchOpInterface>(result.getOwner());
      if (regionBranch && !regionBranch.hasLoop()) {
        SourceRefLatticeValue yieldedDependencies;
        bool foundYield = false;
        const unsigned resultNumber = result.getResultNumber();
        for (Region &region : regionBranch->getRegions()) {
          SmallVector<RegionSuccessor> successors;
          regionBranch.getSuccessorRegions(region, successors);
          const bool exitsToParent = llvm::any_of(successors, [](const RegionSuccessor &successor) {
            return successor.isOperation();
          });
          if (!exitsToParent) {
            continue;
          }
          for (Block &block : region) {
            Operation *terminator = block.getTerminator();
            // Follow the executable state used by sparse propagation so a dead region's
            // yield cannot reintroduce dependencies excluded from the result lattice.
            if (terminator == nullptr || !dataflow::isOperationLive(solver, terminator)) {
              continue;
            }
            auto resolveYieldedOperand = [&](ValueRange yieldedOperands) {
              if (resultNumber >= yieldedOperands.size()) {
                return;
              }
              (void)yieldedDependencies.update(getObservedDependenciesAt(
                  solver, yieldedOperands[resultNumber], terminator, query
              ));
              foundYield = true;
            };
            if (auto branch = llvm::dyn_cast<RegionBranchTerminatorOpInterface>(terminator)) {
              resolveYieldedOperand(
                  branch.getSuccessorOperands(RegionSuccessor(regionBranch.getOperation()))
              );
            } else if (terminator->hasTrait<OpTrait::ReturnLike>()) {
              resolveYieldedOperand(terminator->getOperands());
            }
          }
        }
        if (foundYield) {
          return yieldedDependencies;
        }
      }
    }

    Operation *before = def;
    if (before == nullptr) {
      before = val.getParentBlock()->getParentOp();
    } else if (isMutableAggregateType(val.getType()) && before->getNextNode()) {
      // Allocation and call-result contents become available after their defining operation.
      before = before->getNextNode();
    }
    if (isMutableAggregateType(val.getType())) {
      return getObservedDependenciesAt(solver, val, before, query);
    }
    auto dependencies = SourceRefAnalysis::getDependencyState(
        solver, SourceRefAnalysis::getValueState(solver, val), before
    );
    if (!llvm::isa<StructType>(val.getType())) {
      if (Value base = getReadBase(val)) {
        (void)dependencies.update(getSelectDependencies(solver, base, query));
      }
    }
    return dependencies;
  };
  SourceRefLatticeValue result = compute();
  if (WriteArrayOp write = getFullyOverwrittenLoopArrayWrite(val)) {
    auto read = val.getDefiningOp<ReadArrayOp>();
    auto loopResult = llvm::cast<OpResult>(read.getArrRef());
    auto loop = loopResult.getDefiningOp<scf::WhileOp>();
    Value initializer = loop.getInits()[loopResult.getResultNumber()];
    Value sourceArray = write.getRvalue().getDefiningOp<ReadArrayOp>().getArrRef();
    bool readOnlySource = llvm::all_of(sourceArray.getUsers(), [](Operation *user) {
      return isa<ReadArrayOp, ExtractArrayOp>(user);
    });
    SourceRefSet writtenDependencies =
        getObservedDependencies(solver, write.getRvalue(), query).foldToScalar();
    SourceRefLatticeValue normalized;
    auto selected = SourceRefAnalysis::getValueState(solver, val);
    for (const SourceRef &ref : result.foldToScalar()) {
      if (isZeroInitializerWrite(ref, initializer) && !writtenDependencies.contains(ref)) {
        continue;
      }
      // Only a direct element of the unmodified source has the same index as the destination.
      // Dependencies of a slice can have an independent leading row selection.
      bool directElement = readOnlySource && ref.isRooted() && *ref.getRoot() == sourceArray &&
                           ref.getPath().size() == 1;
      (void)normalized.insert(
          directElement && selected.isSingleValue() && writtenDependencies.contains(ref)
              ? ref.narrowRanges(selected.getSingleValue())
              : ref
      );
    }
    result = std::move(normalized);
  }
  if (llvm::isa<StructType>(val.getType())) {
    result = captureComponentHandles(result);
  }
  if (query.activeLoopValues.empty()) {
    query.completed.try_emplace(val, result);
  }
  return result;
}

SourceRefLatticeValue SourceRefAnalysis::getDependencyState(DataFlowSolver &solver, Value val) {
  ObservedDependencyQuery query;
  return getObservedDependencies(solver, val, query);
}

/// Capture the scalar predicates choosing a copied value, following only reachable select arms.
SourceRefLatticeValue SourceRefAnalysis::getSelectDependencies(DataFlowSolver &solver, Value val) {
  ObservedDependencyQuery query;
  return getSelectDependencies(solver, val, query);
}

SourceRefLatticeValue SourceRefAnalysis::getSelectDependencies(
    DataFlowSolver &solver, Value val, ObservedDependencyQuery &query
) {
  SourceRefLatticeValue dependencies;
  // A loop-carried array can supply the scalar predicate that selects its next value.
  if (!query.activeLoopValues.insert(val).second) {
    return dependencies;
  }
  walkSlice(val, [&](Value value) {
    if (auto select = value.getDefiningOp<arith::SelectOp>()) {
      const auto *condition =
          solver.lookupState<mlir::dataflow::Lattice<mlir::dataflow::ConstantValue>>(
              select.getCondition()
          );
      OperandRange inputs = getSelectDataOperands(select, condition);
      if (inputs.size() == 2) {
        (void)dependencies.update(getObservedDependencies(solver, select.getCondition(), query));
      }
      return WalkContinuation::advanceTo(inputs);
    }
    if (auto inputs = getForwardedInputs(solver, value)) {
      llvm::erase(*inputs, Value());
      return WalkContinuation::advanceTo(*inputs);
    }
    if (llvm::isa<StructType>(value.getType())) {
      if (Value base = getReadBase(value)) {
        Operation *read = value.getDefiningOp();
        if (const auto *state = StorageState::lookup(solver, read)) {
          (void)dependencies.update(
              state->resolveHandlePredicates(getValueState(solver, value), read)
          );
        }
        return WalkContinuation::advanceTo({base});
      }
    }
    return WalkContinuation::skip();
  });
  query.activeLoopValues.erase(val);
  return dependencies;
}

SourceRefLatticeValue SourceRefAnalysis::getObservedDependenciesAt(
    DataFlowSolver &solver, Value val, Operation *before, ObservedDependencyQuery &query
) {
  if (!isMutableAggregateType(val.getType())) {
    return getObservedDependencies(solver, val, query);
  }
  auto dependencies = SourceRefAnalysis::getDependencyState(
      solver, SourceRefAnalysis::getValueState(solver, val), before
  );
  auto predicates = getSelectDependencies(solver, val, query);
  if (!predicates.getScalarValue().empty()) {
    (void)dependencies.update(predicates);
  }
  return dependencies;
}

SourceRefLatticeValue
SourceRefAnalysis::getDependencyState(DataFlowSolver &solver, Value val, Operation *before) {
  ObservedDependencyQuery query;
  return getObservedDependenciesAt(solver, val, before, query);
}

SourceRefLatticeValue SourceRefAnalysis::getDependencyState(
    DataFlowSolver &solver, const SourceRefLatticeValue &refs, Operation *before
) {
  if (const auto *state = StorageState::lookup(solver, before)) {
    return state->resolveDependencies(refs, before);
  }
  return refs;
}

SourceRefLatticeValue SourceRefAnalysis::getStoredValue(Value value) {
  // Component handles, like scalars, retain the value observed at their SSA definition.
  return isMutableAggregateType(value.getType()) ? getValueState(dataflowSolver_, value)
                                                 : getDependencyState(dataflowSolver_, value);
}

SourceRefLatticeValue
SourceRefAnalysis::recordReadCopy(Operation *op, const SourceRefLatticeValue &source) {
  SourceRefLatticeValue target(SourceRef(op->getResult(0)));
  getStorageState(op)->recordStorageWrite(
      op, 0, target, source, op->getResult(0), dataflow::isInMaybeSkippedScfRegion(op)
  );
  return target;
}

SourceRefAnalysis::StorageState *SourceRefAnalysis::getStorageState(Operation *op) {
  // Snapshots consumed by writes and copies must be recomputed when an earlier call's
  // effects become available, even when their raw SSA address lattices do not change.
  auto *query = getOrCreate<StorageState::ScopeState>(getProgramPointBefore(op));
  query->consume();
  addDependency(query, getProgramPointAfter(op));
  Operation *top = op;
  while (top->getParentOp() != nullptr) {
    top = top->getParentOp();
  }
  auto *state = getOrCreate<StorageState>(getProgramPointBefore(top));
  state->setTop(top, dataflowSolver_);
  state->registerConsumer(op);
  return state;
}

SourceRefLatticeValue SourceRefAnalysis::StorageState::canonicalize(
    const SourceRefLatticeValue &value, const TranslationMap &aliases
) {
  SourceRefLatticeValue canonical = value;
  for (size_t i = 0; i < aliases.size(); ++i) {
    auto [next, changed] = canonical.replacePrefixes(aliases, /*preserveCaptures=*/true);
    canonical = std::move(next);
    if (changed == ChangeResult::NoChange) {
      break;
    }
  }
  return canonical;
}

SourceRefLatticeValue SourceRefAnalysis::StorageState::projectChild(
    const SourceRefLatticeValue &value, const SourceRef &storedAddress, const SourceRef &readAddress
) {
  if (!readAddress.isValidPrefix(storedAddress) && !readAddress.overlaps(storedAddress)) {
    return value;
  }
  if (value.isArray()) {
    SourceRefLatticeValue result(value.getArrayShape());
    for (size_t i = 0; i < value.getArraySize(); ++i) {
      (void)result.getElemFlatIdx(i).setValue(
          projectChild(value.getElemFlatIdx(i), storedAddress, readAddress)
      );
    }
    return result;
  }

  SourceRefLatticeValue result;
  for (const SourceRef &ref : value.getScalarValue()) {
    if (ref == storedAddress && hasIndexRange(ref)) {
      (void)result.insert(ref.narrowRanges(readAddress));
    } else if (auto translated = readAddress.translate(storedAddress, ref); succeeded(translated)) {
      (void)result.insert(*translated);
    } else {
      (void)result.insert(ref);
    }
  }
  return result;
}

SourceRefLatticeValue SourceRefAnalysis::StorageState::resolve(
    const SourceRefLatticeValue &input, const TranslationMap &aliases,
    const MaterializedStorage &storage, Operation *before, ResolutionState &state, Resolution mode
) const {
  SourceRefLatticeValue addressValue = canonicalize(input, aliases);
  if (addressValue.isArray()) {
    SourceRefLatticeValue result(addressValue.getArrayShape());
    for (size_t i = 0; i < addressValue.getArraySize(); ++i) {
      (void)result.getElemFlatIdx(i).setValue(
          resolve(addressValue.getElemFlatIdx(i), aliases, storage, before, state, mode)
      );
    }
    return result;
  }

  SourceRefLatticeValue result;
  for (const SourceRef &address : addressValue.getScalarValue()) {
    if (!state.active.insert({before, address}).second) {
      if (mode != Resolution::HandlePredicates &&
          (addressValue.isSingleValue() || storage.skippedFirstWrites.contains(address))) {
        // A skipped first write includes its destination as the unwritten alternative. Preserve
        // that alternative even when the write value contributes other dependencies.
        (void)result.insert(address);
      }
      continue;
    }

    bool foundWrite = false;
    bool preservesAddress = false;
    SourceRefLatticeValue writtenValues;
    // Point writes and elementwise copies establish coverage. An unknown-index scalar write
    // only selects one runtime element and cannot cover a whole range.
    SmallVector<SourceRef> uncoveredRanges;
    if (hasIndexRange(address)) {
      uncoveredRanges.push_back(address);
    }
    auto addressRoot = address.getRoot();
    if (succeeded(addressRoot)) {
      auto writesForRoot = storage.valuesByRoot.find(*addressRoot);
      if (writesForRoot != storage.valuesByRoot.end()) {
        for (const SourceRef &storedAddress : writesForRoot->second) {
          if (address.protectsCapturedComponent(storedAddress)) {
            continue;
          }
          if (mode != Resolution::Dependencies && !llvm::isa<StructType>(storedAddress.getType())) {
            continue;
          }
          auto storedValue = storage.values.find(storedAddress);
          ensure(storedValue != storage.values.end(), "storage root index is out of sync");
          if (!storedAddress.overlaps(address) && !address.isValidPrefix(storedAddress)) {
            continue;
          }
          if (mode == Resolution::HandlePredicates) {
            for (const auto &ref : storedValue->second.handlePredicates) {
              (void)result.insert(ref);
            }
            for (const DeferredCopy &copy : storedValue->second.copies) {
              (void)result.update(resolveCopy(copy, storedAddress, address, state, mode));
            }
            continue;
          }
          foundWrite = true;
          SourceRefLatticeValue projectedValue =
              projectChild(storedValue->second.dependencies, storedAddress, address);
          for (const DeferredCopy &copy : storedValue->second.copies) {
            (void)projectedValue.update(resolveCopy(copy, storedAddress, address, state, mode));
          }
          if (hasIndexRange(storedAddress) && storedAddress.overlaps(address)) {
            preservesAddress |= projectedValue.remove(address) == ChangeResult::Change;
          }
          if (llvm::isa<StructType>(storedAddress.getType())) {
            (void)writtenValues.update(projectedValue);
          } else {
            // Copied scalar dependencies are snapshots. They must not be re-read after a
            // later mutation, even if an unwritten source is represented by its address.
            (void)result.update(projectedValue);
          }

          if (!hasIndexRange(storedAddress) || storage.coveredRanges.contains(storedAddress)) {
            SmallVector<SourceRef> nextUncoveredRanges;
            for (const SourceRef &uncovered : uncoveredRanges) {
              if (!storedAddress.overlaps(uncovered)) {
                nextUncoveredRanges.push_back(uncovered);
                continue;
              }
              auto residuals = subtractAddress(uncovered, storedAddress);
              nextUncoveredRanges.append(residuals);
            }
            uncoveredRanges = std::move(nextUncoveredRanges);
          }
        }
      }
    }
    preservesAddress |= !uncoveredRanges.empty();
    if (foundWrite) {
      SourceRefLatticeValue resolvedValues =
          resolve(writtenValues, aliases, storage, before, state, mode);
      (void)result.update(resolvedValues);
      if (preservesAddress) {
        (void)result.insert(address);
      }
    }
    if (!foundWrite && mode != Resolution::HandlePredicates) {
      (void)result.insert(address);
    }
    state.active.erase({before, address});
  }
  return mode == Resolution::Handles ? captureComponentHandles(result) : result;
}

SourceRefLatticeValue SourceRefAnalysis::StorageState::resolveDependencies(
    const SourceRefLatticeValue &addresses, Operation *before
) const {
  ResolutionState state;
  SymbolTableCollection queryTables;
  auto module = before->getParentOfType<ModuleOp>();
  // Value aggregates expose their scalar contents at this observation point. Component handles
  // remain identities: expanding them would lose the captured instance used by later member reads.
  std::function<SourceRefLatticeValue(const SourceRefLatticeValue &)> expand =
      [&](const SourceRefLatticeValue &input) {
    if (input.isArray()) {
      SourceRefLatticeValue result(input.getArrayShape());
      for (size_t i = 0; i < input.getArraySize(); ++i) {
        (void)result.getElemFlatIdx(i).setValue(expand(input.getElemFlatIdx(i)));
      }
      return result;
    }
    SourceRefLatticeValue result;
    for (const SourceRef &address : input.getScalarValue()) {
      if (!isMutableAggregateType(address.getType())) {
        (void)result.insert(address);
        continue;
      }
      SourceRefLatticeValue children;
      auto arrayType = llvm::dyn_cast<ArrayType>(address.getType());
      if (arrayType && llvm::is_contained(arrayType.getShape(), 0)) {
        continue;
      }
      if (arrayType && (!arrayType.hasStaticShape() || !canEnumerateStaticDimensions(arrayType))) {
        // Keep large and symbolic arrays compact while still selecting their scalar leaves.
        auto child =
            address.createChild(SourceRefIndex::forArrayDimension(arrayType.getDimSize(0)));
        ensure(succeeded(child), "could not select aggregate dependency range");
        (void)children.insert(*child);
        (void)result.update(expand(children));
        continue;
      }
      for (const SourceRef &child : address.getAllChildren(queryTables, module)) {
        (void)children.insert(child);
      }
      (void)result.update(expand(children));
    }
    return result;
  };
  return resolveAt(expand(addresses), before, state);
}

SourceRefLatticeValue SourceRefAnalysis::StorageState::resolveHandles(
    const SourceRefLatticeValue &handles, Operation *before
) const {
  ResolutionState state;
  return resolveAt(handles, before, state, Resolution::Handles);
}

SourceRefLatticeValue SourceRefAnalysis::StorageState::resolveAt(
    const SourceRefLatticeValue &input, Operation *before, ResolutionState &state, Resolution mode
) const {
  auto &entry = state.snapshots[before];
  if (!entry) {
    entry = std::make_unique<MaterializedSnapshot>(materializeSnapshot(before));
  }
  const MaterializedSnapshot &snapshot = *entry;
  return resolve(input, snapshot.aliases, snapshot.storage, before, state, mode);
}

SourceRefLatticeValue SourceRefAnalysis::StorageState::resolveCopy(
    const DeferredCopy &copy, const SourceRef &storedAddress, const SourceRef &readAddress,
    ResolutionState &state, Resolution mode
) const {
  SourceRef source = copy.source;
  if (source.isRooted()) {
    ensure(
        copy.depth <= source.getPath().size() && copy.depth <= storedAddress.getPath().size(),
        "copied suffix must fit both storage paths"
    );
    size_t sourceBegin = source.getPath().size() - copy.depth;
    size_t targetBegin = storedAddress.getPath().size() - copy.depth;
    for (size_t i = 0; i < copy.depth; ++i) {
      const SourceRefIndex &sourceIndex = source.getPath()[sourceBegin + i];
      if (!sourceIndex.isIndexRange()) {
        continue;
      }
      SourceRefIndex selected = intersectIndex(
          storedAddress.getPath()[targetBegin + i], readAddress.getPath()[targetBegin + i]
      );
      source = *replacePathIndex(source, sourceBegin + i, intersectIndex(sourceIndex, selected));
    }
  }
  auto value = resolveAt(
      SourceRefLatticeValue(source), copy.before, state,
      mode == Resolution::HandlePredicates
          ? mode
          : (llvm::isa<StructType>(source.getType()) ? Resolution::Handles
                                                     : Resolution::Dependencies)
  );
  for (const CopyTranslation &translation : copy.translations) {
    value = translateCallDependencies(value, translation.arguments, translation.call, state);
    if (translation.rebase) {
      const auto &[from, to] = *translation.rebase;
      value = value.replacePrefixes(TranslationMap {{from, SourceRefLatticeValue(to)}}).first;
    }
  }
  return value;
}

SourceRefLatticeValue SourceRefAnalysis::StorageState::getSharedWriteTargets(
    const SourceRefLatticeValue &addresses, Operation *before
) const {
  SourceRefLatticeValue targets;
  for (const SourceRef &address : addresses.foldToScalar()) {
    for (auto parent = address.getParentPrefix(); succeeded(parent);
         parent = parent->getParentPrefix()) {
      if (!llvm::isa<StructType>(parent->getType())) {
        continue;
      }
      auto handles = resolveHandles(SourceRefLatticeValue(*parent), before);
      auto suffix = address.getSuffix(*parent);
      ensure(succeeded(suffix), "component must be a prefix of its member address");
      for (const SourceRef &handle : handles.foldToScalar()) {
        (void)targets.insert(handle.withSuffix(*suffix));
      }
      break;
    }
  }
  return targets;
}

SourceRefLatticeValue SourceRefAnalysis::StorageState::translateCallDependencies(
    const SourceRefLatticeValue &value, const TranslationMap &translation, Operation *call
) const {
  ResolutionState state;
  return translateCallDependencies(value, translation, call, state);
}

SourceRefLatticeValue SourceRefAnalysis::StorageState::translateCallDependencies(
    const SourceRefLatticeValue &value, const TranslationMap &translation, Operation *call,
    ResolutionState &state
) const {
  SourceRefLatticeValue result;
  auto callOp = llvm::cast<CallOpInterface>(call);
  Operation *callee = callOp.resolveCallable();
  llvm::SmallPtrSet<Value, 4> observedArguments;
  for (const SourceRef &ref : value.foldToScalar()) {
    auto [translated, changed] = translateCallReference(ref, translation, callee, call);
    auto root = ref.getRoot();
    if (changed == ChangeResult::Change && succeeded(root) && isAggregateType(root->getType())) {
      if (isMutableAggregateType(root->getType())) {
        // A callee's initial aggregate payload is observed at entry to this call. Rebind its
        // capture against the caller snapshot; captures in actual struct arguments stay frozen.
        translated =
            SourceRefLatticeValue(ref.withoutComponentCapture()).replacePrefixes(translation).first;
      }
      translated = resolveAt(
          translated, call, state,
          llvm::isa<StructType>(ref.getType()) ? Resolution::Handles : Resolution::Dependencies
      );
      if (ref.isScalar()) {
        auto formal = llvm::cast<BlockArgument>(*root);
        observedArguments.insert(callOp.getArgOperands()[formal.getArgNumber()]);
      }
    }
    (void)result.update(translated);
  }
  // A scalar read depends on the predicates choosing its aggregate argument. Add them after
  // projecting the callee's access path so only the candidate storage receives that path.
  ObservedDependencyQuery query;
  for (Value argument : observedArguments) {
    (void)result.update(getSelectDependencies(*solver, argument, query));
  }
  return result;
}

SourceRefAnalysis::StorageState::StorageValue SourceRefAnalysis::StorageState::translateCopyValue(
    const StorageValue &value, const TranslationMap &translation, Operation *call,
    std::optional<std::pair<SourceRef, SourceRef>> rebase
) {
  StorageValue result(translateCallDependencies(value.dependencies, translation, call));
  for (const auto &predicate : value.handlePredicates) {
    auto translated =
        translateCallDependencies(SourceRefLatticeValue(predicate), translation, call);
    for (const auto &ref : translated.getScalarValue()) {
      result.addHandlePredicate(ref);
    }
  }
  if (rebase) {
    const auto &[from, to] = *rebase;
    result.dependencies =
        result.dependencies.replacePrefixes(
                               TranslationMap {{from, SourceRefLatticeValue(to)}}
        ).first;
  }
  for (DeferredCopy copy : value.copies) {
    deferredCallers[getStorageScope(copy.before)].insert(call);
    for (const CopyTranslation &step : copy.translations) {
      deferredCallers[getStorageScope(step.call)].insert(call);
    }
    copy.translations.push_back({translation, call, rebase});
    result.copies.push_back(std::move(copy));
  }
  return result;
}

void SourceRefAnalysis::StorageState::appendStorageCopy(
    Operation *op, const SourceRefLatticeValue &addresses, const SourceRefLatticeValue &value,
    Type type, bool mayBeSkipped, bool seedUnwrittenAlternative,
    const MaterializedSnapshot &snapshot, SmallVectorImpl<StorageWrite> &writes, size_t depth,
    bool hasCopiedRange
) const {
  if (auto podType = llvm::dyn_cast<PodType>(type)) {
    for (auto record : podType.getRecords()) {
      auto targets = addresses.referencePodRecord(record.getName());
      auto sources = value.referencePodRecord(record.getName());
      ensure(succeeded(targets) && succeeded(sources), "could not select copied POD record");
      appendStorageCopy(
          op, targets->first, sources->first, record.getType(), mayBeSkipped,
          seedUnwrittenAlternative, snapshot, writes, depth + 1, hasCopiedRange
      );
    }
    return;
  }
  if (auto arrayType = llvm::dyn_cast<ArrayType>(type)) {
    if (llvm::is_contained(arrayType.getShape(), 0)) {
      return;
    }
    // Root-backed arrays can use one deferred range copy. Materialized arrays still
    // need individual selections to keep each initializer paired with its destination.
    const bool copyStaticRanges =
        addresses.isScalar() && value.isScalar() && !canEnumerateStaticDimensions(arrayType);
    SmallVector<SourceRefIndex> indices;
    std::function<void(unsigned)> copyDimension = [&](unsigned dim) {
      if (dim == arrayType.getRank()) {
        auto targets = addresses.extract(indices);
        auto sources = value.extract(indices);
        ensure(succeeded(targets) && succeeded(sources), "could not select copied array element");
        appendStorageCopy(
            op, targets->first, sources->first, arrayType.getElementType(), mayBeSkipped,
            seedUnwrittenAlternative, snapshot, writes, depth + arrayType.getRank(),
            hasCopiedRange || copyStaticRanges || !arrayType.hasStaticShape()
        );
        return;
      }
      int64_t size = arrayType.getDimSize(dim);
      if (copyStaticRanges || ShapedType::isDynamic(size)) {
        indices.push_back(SourceRefIndex::forArrayDimension(size));
        copyDimension(dim + 1);
        indices.pop_back();
      } else {
        for (int64_t i = 0; i < size; ++i) {
          indices.emplace_back(i);
          copyDimension(dim + 1);
          indices.pop_back();
        }
      }
    };
    copyDimension(0);
    return;
  }
  if (hasCopiedRange) {
    StorageValue copied;
    for (const SourceRef &source : value.foldToScalar()) {
      copied.copies.push_back({source, op, depth, {}});
    }
    for (const SourceRef &target : addresses.foldToScalar()) {
      bool coversRange = !llvm::any_of(target.getPath().drop_back(depth), [](const auto &index) {
        return index.isIndexRange();
      });
      bool ambiguousTarget = !addresses.isSingleValue();
      writes.push_back(
          {SourceRefLatticeValue(target), copied, mayBeSkipped || ambiguousTarget,
           seedUnwrittenAlternative || ambiguousTarget, coversRange}
      );
    }
    return;
  }
  // Scalar leaves capture the source contents at the copy operation. Struct leaves remain
  // handles, so following a member through the copied handle still reaches the same instance.
  ResolutionState state;
  bool handle = llvm::isa<StructType>(type);
  StorageValue copied(resolve(
      value, snapshot.aliases, snapshot.storage, op, state,
      handle ? Resolution::Handles : Resolution::Dependencies
  ));
  if (handle) {
    auto predicates =
        resolve(value, snapshot.aliases, snapshot.storage, op, state, Resolution::HandlePredicates);
    for (const auto &ref : predicates.foldToScalar()) {
      copied.addHandlePredicate(ref);
    }
  }
  writes.push_back({addresses, std::move(copied), mayBeSkipped, seedUnwrittenAlternative});
}

void SourceRefAnalysis::StorageState::recordStorageWrite(
    Operation *op, size_t writeIndex, const SourceRefLatticeValue &addresses,
    const SourceRefLatticeValue &value, Value rhs, bool mayBeSkipped, bool seedUnwrittenAlternative
) {
  StorageWrites writes;
  if (isMutableAggregateType(rhs.getType())) {
    // All leaves observe the same pre-copy state; materialize it once for large arrays.
    MaterializedSnapshot snapshot = materializeSnapshot(op);
    appendStorageCopy(
        op, addresses, value, rhs.getType(), mayBeSkipped, seedUnwrittenAlternative, snapshot,
        writes
    );
  } else {
    // Scalar RHS values have already been observed at their SSA definition.
    writes.push_back({addresses, value, mayBeSkipped, seedUnwrittenAlternative});
  }
  // A read copies from its base into a fresh result. Other writes copy from the RHS itself.
  Value selection = rhs.getDefiningOp() == op ? op->getOperand(0) : rhs;
  if (isAggregateType(rhs.getType())) {
    auto predicates = getSelectDependencies(*solver, selection);
    if (!predicates.getScalarValue().empty()) {
      for (StorageWrite &write : writes) {
        write.addSelectDependencies(predicates);
      }
    }
  }
  auto &recorded = storageWrites[op][writeIndex];
  if (recorded != writes) {
    recorded = std::move(writes);
    notifyChanged(op);
  }
}

void SourceRefAnalysis::StorageState::recordCalleeStorageWritesImpl(
    Operation *op, const TranslationMap &translation, const TranslationMap &calleeAliases,
    SmallVectorImpl<StorageWrite> &translatedWrites, bool callMayBeSkipped, Operation *callSite
) {
  auto writes = storageWrites.find(op);
  if (writes == storageWrites.end()) {
    return;
  }
  for (const auto &[index, group] : writes->second) {
    for (const StorageWrite &write : group) {
      // A local component handle may have been assigned to a callee argument before this
      // write. Canonicalize through aliases already active at the write point so
      // the resulting caller-visible write is retained instead of being dropped
      // with the callee-local address.
      SourceRefLatticeValue canonicalAddresses =
          getSharedWriteTargets(canonicalize(write.addresses, calleeAliases), op);
      auto [addresses, addressChange] = canonicalAddresses.translate(translation);
      if (addressChange == ChangeResult::NoChange || addresses.foldToScalar().empty()) {
        continue;
      }
      addresses = getSharedWriteTargets(addresses, callSite);
      // Resolve storage-backed values at the callee write point before translating its arguments.
      // For example, a value read from a locally-created POD is initially rooted in that POD, but
      // resolves to the argument used to initialize the record. `replacePrefixes` alone cannot
      // translate that callee-local root.
      const bool aggregateWrite = llvm::any_of(write.addresses.foldToScalar(), [](const auto &ref) {
        return isAggregateType(ref.getType());
      });
      StorageValue resolvedValue = write.value;
      if (aggregateWrite) {
        resolvedValue.dependencies = resolveDependencies(resolvedValue.dependencies, op);
      }
      // Unlike addresses, values may legitimately include constants. Keep such
      // sources while replacing every reference rooted in a callee argument.
      StorageValue value = translateCopyValue(resolvedValue, translation, callSite);
      const bool translatedWriteMayBeSkipped =
          callMayBeSkipped || (write.coversRange ? !addresses.isSingleValue()
                                                 : isNonSingletonArrayWriteTarget(addresses));
      translatedWrites.push_back({
          std::move(addresses),
          std::move(value),
          write.mayBeSkipped || translatedWriteMayBeSkipped,
          write.seedUnwrittenAlternative || translatedWriteMayBeSkipped,
          write.coversRange,
      });
    }
  }
}

void SourceRefAnalysis::StorageState::recordCalleeAggregateAliasesImpl(
    Operation *op, const TranslationMap &translation,
    SmallVectorImpl<AggregateAlias> &translatedAliases, bool callMayBeSkipped
) const {
  auto aliases = aggregateAliases.find(op);
  if (aliases == aggregateAliases.end()) {
    return;
  }
  for (const AggregateAlias &alias : aliases->second) {
    // Both sides must be visible to the caller. An alias rooted in callee-local
    // storage only models the callee's temporary state and cannot observe a
    // later caller write through its source.
    auto [source, sourceChange] = alias.source.translate(translation);
    auto [target, targetChange] = getSharedWriteTargets(alias.target, op).translate(translation);
    if (sourceChange == ChangeResult::NoChange || targetChange == ChangeResult::NoChange ||
        source.foldToScalar().empty() || target.foldToScalar().empty()) {
      continue;
    }
    translatedAliases.push_back({
        std::move(source),
        std::move(target),
        alias.mayBeSkipped || callMayBeSkipped,
    });
  }
}

void SourceRefAnalysis::StorageState::recordCalleeStorageWrites(
    CallOpInterface call, FuncDefOp callee, const TranslationMap &translation
) {
  StorageWrites translatedWrites;
  SmallVector<AggregateAlias> translatedAliases;
  if (callee.getCallableRegion()) {
    const bool callMayBeSkipped = dataflow::isInMaybeSkippedScfRegion(call.getOperation());
    const bool hasCFG = scopesWithCFG.contains(callee);
    TranslationMap calleeAliases;
    for (size_t i = scopeBegins.lookup(callee); i < operationOrder.lookup(callee); ++i) {
      Operation *op = operations[i];
      if (op->getParentOfType<FuncDefOp>() != callee ||
          (!storageWrites.contains(op) && !aggregateAliases.contains(op))) {
        continue;
      }
      CFGEffect effect = hasCFG ? getCFGEffect(op, callee) : CFGEffect::Definite;
      if (effect == CFGEffect::Unreachable) {
        continue;
      }
      bool conditional = callMayBeSkipped || effect == CFGEffect::Conditional;
      if (hasCFG) {
        // A sibling block's aliases need not reach this write.
        calleeAliases = materializeSnapshot(op).aliases;
      }
      recordCalleeStorageWritesImpl(
          op, translation, calleeAliases, translatedWrites, conditional, call.getOperation()
      );
      recordCalleeAggregateAliasesImpl(op, translation, translatedAliases, conditional);
      if (!hasCFG) {
        applyAggregateAliases(op, calleeAliases, callMayBeSkipped);
      }
    }
  }

  // Recompute the complete summary on every solver revisit. This prevents
  // duplicate events and lets operand lattice refinements update the call-site
  // translation without changing its position in program order.
  auto &recordedWrites = storageWrites[call.getOperation()][0];
  auto &recordedAliases = aggregateAliases[call.getOperation()];
  if (recordedWrites != translatedWrites || recordedAliases != translatedAliases) {
    recordedWrites = std::move(translatedWrites);
    recordedAliases = std::move(translatedAliases);
    notifyChanged(call.getOperation());
  }
}

SourceRefLatticeValue SourceRefAnalysis::StorageState::recordReturnedAggregate(
    OpResult result, ArrayRef<std::pair<Operation *, SourceRefLatticeValue>> returnValues,
    const TranslationMap &translation
) {
  Operation *call = result.getOwner();
  StorageWrites initializers;
  SourceRef root(result);
  auto arrayType = llvm::dyn_cast<ArrayType>(result.getType());
  SourceRefLatticeValue references;
  const bool materializeElements =
      arrayType && arrayType.hasStaticShape() &&
      (canEnumerateStaticDimensions(arrayType) ||
       llvm::any_of(returnValues, [](const auto &entry) { return entry.second.isArray(); }));
  if (materializeElements) {
    references = SourceRefLatticeValue(arrayType.getShape());
  }

  for (const auto &[returnSite, returned] : returnValues) {
    if (materializeElements && references.getArraySize() == 0) {
      break;
    }
    MaterializedSnapshot snapshot = materializeSnapshot(returnSite);
    auto predicates =
        getSelectDependencies(*solver, returnSite->getOperand(result.getResultNumber()));
    auto translateLeaf = [&](const SourceRefLatticeValue &sources, const SourceRef &target) {
      SourceRefLatticeValue leafReferences;
      for (const SourceRef &source : sources.foldToScalar()) {
        (void)leafReferences.insert(target);
        StorageWrites copied;
        appendStorageCopy(
            returnSite, SourceRefLatticeValue(target), SourceRefLatticeValue(source),
            target.getType(), /*mayBeSkipped=*/true, /*seedUnwrittenAlternative=*/false, snapshot,
            copied
        );
        for (StorageWrite &write : copied) {
          write.addSelectDependencies(predicates);
          // An uninitialized callee allocation becomes this call's allocation. Keep that
          // identity distinct across calls, even when their initializer dependencies agree.
          write.value = translateCopyValue(write.value, translation, call, {{source, target}});
          initializers.push_back(std::move(write));
        }
      }
      return leafReferences;
    };
    if (materializeElements) {
      ArrayIndexGen indexGen = ArrayIndexGen::from(arrayType);
      for (size_t i = 0; i < references.getArraySize(); ++i) {
        auto indices = indexGen.delinearize(checkedCast<int64_t>(i), result.getContext());
        ensure(indices.has_value(), "could not delinearize returned array element");
        SmallVector<SourceRefIndex> path;
        for (Attribute attr : *indices) {
          path.emplace_back(DynamicAPInt(llvm::cast<IntegerAttr>(attr).getValue()));
        }
        auto selected = returned.extract(path);
        ensure(succeeded(selected), "could not select returned array storage");
        (void)references.getElemFlatIdx(i).update(
            translateLeaf(selected->first, getArrayElementAddress(root, i))
        );
      }
    } else {
      (void)references.update(translateLeaf(returned, root));
    }
  }
  // Group zero contains argument side effects. Each result owns a separate initializer group.
  auto &recorded = storageWrites[call][result.getResultNumber() + 1];
  if (recorded != initializers) {
    recorded = std::move(initializers);
    notifyChanged(call);
  }
  return references;
}

/// Only repeatable loop bodies can feed their writes back to an earlier observation.
static bool canReplayLoopBackedge(Operation *op) {
  if (auto loop = llvm::dyn_cast<scf::ForOp>(op)) {
    auto trips = loop.getStaticTripCount();
    return !trips || trips->ugt(1);
  }
  if (auto loop = llvm::dyn_cast<scf::WhileOp>(op)) {
    return !matchPattern(dataflow::getInitialWhileCondition(loop), m_Zero());
  }
  return false;
}

SourceRefAnalysis::StorageState::CFGEffect
SourceRefAnalysis::StorageState::getCFGEffect(Operation *op, Operation *before) const {
  bool definite = true;
  for (; op->getBlock() && !llvm::isa<FuncDefOp>(op); op = op->getParentOp()) {
    Block *block = op->getBlock();
    Region *region = block->getParent();
    if (region->hasOneBlock()) {
      continue;
    }
    if (Operation *observed = region->findAncestorOpInRegion(*before)) {
      Block *target = observed->getBlock();
      if (block != target && !block->isReachable(target)) {
        return CFGEffect::Unreachable;
      }
      definite &= dominance.dominates(block, target);
    } else {
      // A write remains definite outside its region only if every reachable exit passes it.
      bool reachesExit = false;
      for (Block &exit : *region) {
        if (exit.getNumSuccessors() || !dominance.isReachableFromEntry(&exit)) {
          continue;
        }
        reachesExit |= block == &exit || block->isReachable(&exit);
        definite &= dominance.dominates(block, &exit);
      }
      if (!reachesExit) {
        return CFGEffect::Unreachable;
      }
    }
  }
  return definite ? CFGEffect::Definite : CFGEffect::Conditional;
}

SourceRefAnalysis::StorageState::MaterializedSnapshot
SourceRefAnalysis::StorageState::materializeSnapshot(Operation *before) const {
  ensure(top != nullptr, "storage state must be associated with a top-level operation");

  auto target = operationOrder.find(before);
  MaterializedSnapshot snapshot;
  if (target == operationOrder.end()) {
    return snapshot; // The observation is in a block unreachable from its entry.
  }

  Operation *scopeOp = before->getParentOfType<FuncDefOp>().getOperation();
  Operation *sharedPrefixEnd = before;
  for (Region *region = before->getParentRegion(); region && region->getParentOp() != scopeOp;
       region = region->getParentRegion()) {
    if (region->getRegionNumber() != 0) {
      sharedPrefixEnd = region->getParentOp();
    }
  }

  size_t replayBegin = scopeBegins.lookup(scopeOp);
  const bool hasCFG = scopesWithCFG.contains(scopeOp);
  // In a multi-block scope, both reachability and definiteness depend on the observation.
  // Only single-block control flow has a common, unfiltered prefix that we can cache.
  if (!hasCFG) {
    size_t sharedEnd = target->second;
    if (sharedPrefixEnd != before) {
      // A region owner follows its children in replay order. Stop before either sibling arm.
      sharedPrefixEnd->walk([&](Operation *first) {
        sharedEnd = operationOrder.lookup(first);
        return WalkResult::interrupt();
      });
    }
    const size_t checkpointTarget = sharedEnd / checkpointStride * checkpointStride;
    auto &scopeCheckpoints = checkpoints[scopeOp];
    auto nextCheckpoint = scopeCheckpoints.upper_bound(checkpointTarget);
    if (nextCheckpoint != scopeCheckpoints.begin()) {
      auto previous = std::prev(nextCheckpoint);
      snapshot = previous->second;
      replayBegin = previous->first;
    }
    for (; replayBegin < checkpointTarget; ++replayBegin) {
      Operation *earlier = operations[replayBegin];
      if (earlier->getParentOfType<FuncDefOp>().getOperation() == scopeOp) {
        snapshot.storage.materializeOperation(
            *this, earlier, snapshot.aliases, /*forceMayBeSkipped=*/false
        );
      }
      if ((replayBegin + 1) % checkpointStride == 0) {
        scopeCheckpoints.try_emplace(replayBegin + 1, snapshot);
      }
    }
  }

  // Apply the observation-specific filter only after the reusable prefix.
  for (size_t i = replayBegin; i < target->second; ++i) {
    Operation *earlier = operations[i];
    if (earlier->getParentOfType<FuncDefOp>().getOperation() == scopeOp &&
        (sharedPrefixEnd == before || !insideMutuallyExclusiveRegions(before, earlier))) {
      CFGEffect effect = hasCFG ? getCFGEffect(earlier, before) : CFGEffect::Definite;
      if (effect != CFGEffect::Unreachable) {
        snapshot.storage.materializeOperation(
            *this, earlier, snapshot.aliases, effect == CFGEffect::Conditional
        );
      }
    }
  }

  // A CFG cycle can feed writes back across the observation, even from a later block.
  if (hasCFG) {
    for (Operation *op = before; op->getBlock() && !llvm::isa<FuncDefOp>(op);
         op = op->getParentOp()) {
      Block *block = op->getBlock();
      if (block->getParent()->hasOneBlock() || !block->isReachable(block)) {
        continue;
      }
      for (Block &other : *block->getParent()) {
        if (block->isReachable(&other) && other.isReachable(block)) {
          other.walk([&](Operation *nested) {
            snapshot.storage.materializeOperation(
                *this, nested, snapshot.aliases, /*forceMayBeSkipped=*/true, block
            );
          });
        }
      }
    }
  }

  // Add writes that can reach a later iteration, including writes from a sibling arm
  // of the current branch. A single-trip loop has no backedge.
  for (Operation *ancestor = before->getParentOp(); ancestor; ancestor = ancestor->getParentOp()) {
    if (!canReplayLoopBackedge(ancestor)) {
      continue;
    }
    (void)ancestor->walk([&ancestor, &snapshot, this](Operation *op) {
      if (op != ancestor) {
        snapshot.storage.materializeOperation(
            *this, op, snapshot.aliases, /*forceMayBeSkipped=*/true, ancestor
        );
      }
    });
  }
  return snapshot;
}

void SourceRefAnalysis::StorageState::invalidateCheckpointsFrom(Operation *op) {
  auto position = operationOrder.find(op);
  if (position == operationOrder.end()) {
    return;
  }
  // A checkpoint immediately before this operation excludes its effects, while
  // every later checkpoint includes them and must be reconstructed on a revisit.
  Operation *scope = op->getParentOfType<FuncDefOp>().getOperation();
  auto &scopeCheckpoints = checkpoints[scope];
  scopeCheckpoints.erase(scopeCheckpoints.upper_bound(position->second), scopeCheckpoints.end());
}

void SourceRefAnalysis::StorageState::MaterializedStorage::indexAddress(const SourceRef &address) {
  if (auto root = address.getRoot(); succeeded(root)) {
    valuesByRoot[*root].push_back(address);
  }
}

void SourceRefAnalysis::StorageState::MaterializedStorage::unindexAddress(
    const SourceRef &address
) {
  auto root = address.getRoot();
  if (failed(root)) {
    return;
  }
  auto entries = valuesByRoot.find(*root);
  ensure(entries != valuesByRoot.end(), "storage root index is out of sync");
  auto *addressIt = llvm::find(entries->second, address);
  ensure(addressIt != entries->second.end(), "storage root index is out of sync");
  entries->second.erase(addressIt);
  if (entries->second.empty()) {
    valuesByRoot.erase(entries);
  }
}

void SourceRefAnalysis::StorageState::MaterializedStorage::eraseValue(const SourceRef &address) {
  unindexAddress(address);
  values.erase(address);
  skippedFirstWrites.erase(address);
  coveredRanges.erase(address);
}

void SourceRefAnalysis::StorageState::MaterializedStorage::invalidateOverlappingWrites(
    const SourceRef &address
) {
  // A definite point write or whole-range copy supersedes earlier writes in its intersection.
  // Preserve the residual slabs and the original source coordinates of delayed copies.
  // SourceRef's generated move uses the same guarded libstdc++ variant move path.
  // NOLINTNEXTLINE(bugprone-exception-escape)
  struct RangeReplacement {
    SourceRef address;
    StorageValue value;
    bool wasSkippedFirstWrite;
    bool coveredRange;
  };

  SmallVector<RangeReplacement, 0> replacements;
  SmallVector<SourceRef> erasedAddresses;
  for (const auto &[storedAddress, storedValue] : values) {
    if ((!hasIndexRange(storedAddress) && !hasIndexRange(address)) ||
        !storedAddress.overlaps(address)) {
      continue;
    }
    erasedAddresses.push_back(storedAddress);
    for (const SourceRef &residual : subtractAddress(storedAddress, address)) {
      // A weak write may carry its destination as the unwritten alternative. Rebase that
      // alternative to the residual range too; otherwise a later read would retain the
      // original, still-overlapping range through the value rather than the map key.
      StorageValue residualValue = storedValue;
      residualValue.dependencies =
          storedValue.dependencies
              .replacePrefixes(TranslationMap {{storedAddress, SourceRefLatticeValue(residual)}})
              .first;
      replacements.push_back(
          {residual, std::move(residualValue), skippedFirstWrites.contains(storedAddress),
           coveredRanges.contains(storedAddress)}
      );
    }
  }
  for (const SourceRef &erasedAddress : erasedAddresses) {
    eraseValue(erasedAddress);
  }
  for (const RangeReplacement &replacement : replacements) {
    auto [it, inserted] = values.try_emplace(replacement.address, replacement.value);
    if (inserted) {
      indexAddress(replacement.address);
    }
    if (!inserted) {
      it->second.update(replacement.value);
    }
    if (replacement.wasSkippedFirstWrite) {
      skippedFirstWrites.insert(replacement.address);
    }
    if (replacement.coveredRange) {
      coveredRanges.insert(replacement.address);
    }
  }
}

void SourceRefAnalysis::StorageState::MaterializedStorage::applyWrite(
    const SourceRef &address, const StorageValue &value, bool maySkip,
    bool seedUnwrittenAlternative, bool coversRange
) {
  if (seedUnwrittenAlternative) {
    // A first entry at this exact key can still have prior contents through a covering copy.
    // In particular, a loop's weak point write must not invent an uninitialized copied slot.
    SmallVector<SourceRef> uncovered {address};
    for (const SourceRef &covered : coveredRanges) {
      SmallVector<SourceRef> remaining;
      for (const SourceRef &part : uncovered) {
        if (part.overlaps(covered)) {
          remaining.append(subtractAddress(part, covered));
        } else {
          remaining.push_back(part);
        }
      }
      uncovered = std::move(remaining);
      if (uncovered.empty()) {
        break;
      }
    }
    seedUnwrittenAlternative = !uncovered.empty();
  }
  // A skipped first write can leave the storage unwritten. Seed the stored state with both
  // alternatives so reads retain the address dependency along that path.
  StorageValue initialValue = value;
  if (seedUnwrittenAlternative) {
    (void)initialValue.dependencies.insert(address);
  }
  auto [it, inserted] = values.try_emplace(address, std::move(initialValue));
  if (inserted) {
    indexAddress(address);
  }
  if (inserted && seedUnwrittenAlternative) {
    skippedFirstWrites.insert(address);
  }
  if (!inserted) {
    if (maySkip) {
      it->second.update(value);
    } else {
      it->second = value;
    }
  }
  if (coversRange && (!maySkip || !seedUnwrittenAlternative)) {
    coveredRanges.insert(address);
  }
}

void SourceRefAnalysis::StorageState::MaterializedStorage::materializeWrite(
    const SourceRef &address, const StorageValue &value, bool maySkip,
    bool seedUnwrittenAlternative, bool resolveSelfReference, const TranslationMap &aliases,
    bool coversRange
) {
  StorageValue canonicalValue = value;
  canonicalValue.dependencies = StorageState::canonicalize(value.dependencies, aliases);
  auto &dependencies = canonicalValue.dependencies;
  auto arrayType = llvm::dyn_cast<ArrayType>(address.getType());
  if (dependencies.isArray() && arrayType && arrayType.hasStaticShape() &&
      std::cmp_equal(dependencies.getArraySize(), arrayType.getNumElements())) {
    ensure(value.copies.empty(), "deferred copies must already select scalar leaves");
    for (size_t i = 0; i < dependencies.getArraySize(); ++i) {
      materializeWrite(
          getArrayElementAddress(address, i), dependencies.getElemFlatIdx(i), maySkip,
          seedUnwrittenAlternative, resolveSelfReference, aliases
      );
    }
    return;
  }
  if (llvm::isa<StructType>(address.getType()) && dependencies.isScalar() &&
      dependencies.getScalarValue().contains(address)) {
    if (auto preWrite = values.find(address); resolveSelfReference && preWrite != values.end()) {
      // The self-reference denotes the value read before this write. Substitute the
      // materialized pre-write contents so a read-modify-write retains those dependencies.
      (void)dependencies.getScalarValue().erase(address);
      canonicalValue.update(preWrite->second);
    } else {
      const bool hasPriorContents = llvm::any_of(values, [&address](const auto &entry) {
        return entry.first.isValidPrefix(address);
      });
      if (hasPriorContents || dependencies.isSingleValue()) {
        (void)dependencies.getScalarValue().erase(address);
        if (dependencies.getScalarValue().empty() && canonicalValue.copies.empty()) {
          return;
        }
      }
    }
  }
  if (!maySkip && (!hasIndexRange(address) || coversRange)) {
    invalidateOverlappingWrites(address);
  }
  applyWrite(address, canonicalValue, maySkip, seedUnwrittenAlternative, coversRange);
}

void SourceRefAnalysis::StorageState::MaterializedStorage::materializeAddressedWrite(
    const SourceRefLatticeValue &addresses, const StorageValue &value, bool maySkip,
    bool seedUnwrittenAlternative, const TranslationMap &aliases, ReplayedLoop replayedLoop,
    bool coversRange
) {
  SourceRefLatticeValue canonicalAddresses = StorageState::canonicalize(addresses, aliases);
  if (canonicalAddresses.isArray() && value.dependencies.isArray() &&
      canonicalAddresses.getArraySize() == value.dependencies.getArraySize()) {
    ensure(value.copies.empty(), "deferred copies must already select scalar leaves");
    for (size_t i = 0; i < canonicalAddresses.getArraySize(); ++i) {
      materializeAddressedWrite(
          canonicalAddresses.getElemFlatIdx(i), value.dependencies.getElemFlatIdx(i), maySkip,
          seedUnwrittenAlternative, aliases, replayedLoop, coversRange
      );
    }
    return;
  }
  for (const SourceRef &address : canonicalAddresses.foldToScalar()) {
    if (replayedLoop && isAllocatedWithinLoop(address, replayedLoop)) {
      continue;
    }
    // Canonicalization can expand one write address into several possible alias targets. Each
    // target must retain its old contents because the write affects only one at runtime.
    const bool expandedAliasTargets = !canonicalAddresses.isSingleValue();
    const bool unknownPrefix = coversRange && !value.copies.empty() &&
                               llvm::any_of(
                                   address.getPath().drop_back(value.copies.front().depth),
                                   [](const auto &index) { return index.isIndexRange(); }
                               );
    materializeWrite(
        address, value, maySkip || expandedAliasTargets || unknownPrefix,
        seedUnwrittenAlternative || expandedAliasTargets || unknownPrefix,
        /*resolveSelfReference=*/true, aliases, coversRange && !unknownPrefix
    );
  }
}

void SourceRefAnalysis::StorageState::MaterializedStorage::materializeOperation(
    const StorageState &state, Operation *op, TranslationMap &aliases, bool forceMayBeSkipped,
    ReplayedLoop replayedLoop
) {
  DenseSet<SourceRef> priorAliasSources;
  for (const auto &[source, _] : aliases) {
    priorAliasSources.insert(source);
  }
  state.applyAggregateAliases(op, aliases, forceMayBeSkipped);

  // A component-handle assignment gives the same instance another storage location. Rebase only
  // aliases introduced by this operation: applying the complete alias map here would incorrectly
  // move older writes in response to later assignments.
  SmallVector<std::pair<SourceRef, SourceRefLatticeValue>> newAliases;
  for (const auto &[source, targets] : aliases) {
    if (!priorAliasSources.contains(source)) {
      newAliases.emplace_back(source, targets);
    }
  }
  for (const auto &[source, targets] : newAliases) {
    const bool mayBeSkipped =
        forceMayBeSkipped || (targets.isScalar() && targets.getScalarValue().contains(source));
    SmallVector<std::pair<SourceRef, StorageValue>> sourceContents;
    for (const auto &[address, value] : values) {
      if (address.isValidPrefix(source)) {
        sourceContents.emplace_back(address, value);
      }
    }
    for (const auto &[address, value] : sourceContents) {
      for (const SourceRef &target : targets.foldToScalar()) {
        if (replayedLoop && isAllocatedWithinLoop(target, replayedLoop)) {
          continue;
        }
        auto rebasedAddress = address.translate(source, target);
        if (succeeded(rebasedAddress)) {
          materializeWrite(
              *rebasedAddress, value, mayBeSkipped,
              /*seedUnwrittenAlternative=*/false,
              /*resolveSelfReference=*/false, aliases, coveredRanges.contains(address)
          );
        }
      }
    }
  }

  auto writes = state.storageWrites.find(op);
  if (writes == state.storageWrites.end()) {
    return;
  }
  for (const auto &[index, group] : writes->second) {
    for (const StorageWrite &write : group) {
      materializeAddressedWrite(
          write.addresses, write.value, forceMayBeSkipped || write.mayBeSkipped,
          forceMayBeSkipped || write.seedUnwrittenAlternative, aliases, replayedLoop,
          write.coversRange
      );
    }
  }
}

void SourceRefAnalysis::StorageState::recordAggregateAlias(
    Operation *op, size_t aliasIndex, const SourceRefLatticeValue &source,
    const SourceRefLatticeValue &target, bool mayBeSkipped
) {
  auto &aliases = aggregateAliases[op];
  AggregateAlias alias {source, target, mayBeSkipped};
  if (aliasIndex == aliases.size()) {
    aliases.push_back(std::move(alias));
    notifyChanged(op);
    return;
  }
  ensure(aliasIndex < aliases.size(), "aggregate aliases must use stable operation order");
  if (aliases[aliasIndex] != alias) {
    aliases[aliasIndex] = std::move(alias);
    notifyChanged(op);
  }
}

void SourceRefAnalysis::StorageState::applyAggregateAliases(
    Operation *op, TranslationMap &aliases, bool forceMayBeSkipped
) const {
  std::function<void(const SourceRefLatticeValue &, const SourceRefLatticeValue &, bool)> addAlias =
      [&](const SourceRefLatticeValue &source, const SourceRefLatticeValue &target,
          bool mayBeSkipped) {
    SourceRefLatticeValue canonicalSource = canonicalize(source, aliases);
    SourceRefLatticeValue canonicalTarget = canonicalize(target, aliases);
    if (canonicalSource.isArray() && canonicalTarget.isSingleValue()) {
      const SourceRef &targetRoot = canonicalTarget.getSingleValue();
      auto targetType = llvm::dyn_cast<ArrayType>(targetRoot.getType());
      if (!targetType || !targetType.hasStaticShape() ||
          !std::cmp_equal(canonicalSource.getArraySize(), targetType.getNumElements())) {
        return;
      }
      for (size_t i = 0; i < canonicalSource.getArraySize(); ++i) {
        addAlias(
            canonicalSource.getElemFlatIdx(i),
            SourceRefLatticeValue(getArrayElementAddress(targetRoot, i)), mayBeSkipped
        );
      }
      return;
    }
    if (!canonicalSource.isScalar() || !canonicalTarget.isSingleValue()) {
      return;
    }

    const SourceRef &targetRef = canonicalTarget.getSingleValue();
    for (const SourceRef &sourceRef : canonicalSource.getScalarValue()) {
      if (sourceRef == targetRef || !sourceRef.isRooted() ||
          !llvm::isa<StructType>(sourceRef.getType())) {
        continue;
      }
      auto sourceRoot = sourceRef.getRoot();
      if (failed(sourceRoot)) {
        continue;
      }
      // An SSA handle or captured initial component identifies an instance independently
      // of every slot holding it. Rebasing it onto a replaceable array/POD slot would
      // make an already captured handle follow a later assignment to that slot.
      if (llvm::isa<StructType>(sourceRoot->getType()) ||
          sourceRef.protectsCapturedComponent(sourceRef)) {
        continue;
      }
      Operation *defOp = sourceRoot->getDefiningOp();
      if (defOp == nullptr || !llvm::isa<CallOp, NewPodOp, CreateArrayOp, NonDetOp>(defOp)) {
        continue;
      }
      SourceRefLatticeValue aliasTargets = canonicalTarget;
      if (mayBeSkipped) {
        (void)aliasTargets.insert(sourceRef);
      }
      aliases.set(sourceRef, std::move(aliasTargets));
    }
  };

  auto events = aggregateAliases.find(op);
  if (events != aggregateAliases.end()) {
    for (const AggregateAlias &event : events->second) {
      addAlias(event.source, event.target, forceMayBeSkipped || event.mayBeSkipped);
    }
  }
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
        propagateIfChanged(lattice, lattice->setValue(SourceRefLatticeValue()));
        return;
      }
    }
    // Forward-defined callees may already have callers waiting on their argument state.
    propagateIfChanged(lattice, lattice->setValue(SourceRefLattice::getDefaultValue(value)));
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
  if (auto select = llvm::dyn_cast<arith::SelectOp>(op);
      select && isAggregateType(select.getType())) {
    // The predicate chooses an allocation; only the data operands can supply its storage.
    const auto *condition = getOrCreateFor<mlir::dataflow::Lattice<mlir::dataflow::ConstantValue>>(
        getProgramPointAfter(op), select.getCondition()
    );
    // Join at the result type so an array root contributes its matching element to each
    // explicitly shaped alternative. Recompute when the condition narrows the live operands.
    SourceRefLattice selected(select.getResult());
    for (Value input : getSelectDataOperands(select, condition)) {
      (void)selected.join(*operandVals.at(input));
    }
    propagateIfChanged(results.front(), results.front()->setValue(selected.getValue()));
    return success();
  }
  if (auto memberRefOp = llvm::dyn_cast<MemberRefOpInterface>(op)) {
    auto memberOpRes = memberRefOp.getMemberDefOp(tables);
    ensure(succeeded(memberOpRes), "could not find member read");
    // A copied struct handle keeps the component observed when it was read, even
    // if its former array/POD slot is overwritten before this member access.
    // Subscribe to storage updates so late callee summaries also refresh that identity.
    (void)getStorageState(op);
    auto memberValsRes =
        getStoredValue(memberRefOp.getComponent()).referenceMember(memberOpRes.value());
    ensure(succeeded(memberValsRes), "could not create SourceRef child for member reference");
    if (memberRefOp.isRead()) {
      auto [memberVals, _] = *memberValsRes;
      if (SourceRefLattice::isCopiedAggregateRead(op->getResult(0))) {
        memberVals = recordReadCopy(op, memberVals);
      }
      propagateIfChanged(results.front(), results.front()->setValue(memberVals));
    } else {
      auto [memberVals, _] = *memberValsRes;
      auto writeOp = llvm::cast<MemberWriteOp>(op);
      SourceRefLatticeValue writeValue = getStoredValue(writeOp.getVal());
      if (llvm::isa<ArrayType, StructType, PodType>(writeOp.getVal().getType())) {
        // A component value that merges multiple storage roots selects exactly
        // one root at runtime. Model the write as weak for every candidate so
        // the unselected roots retain their pre-write contents.
        const bool mayBeSkipped =
            dataflow::isInMaybeSkippedScfRegion(op) || !memberVals.isSingleValue();
        getStorageState(op)->recordStorageWrite(
            op, /*writeIndex=*/0, memberVals, writeValue, writeOp.getVal(), mayBeSkipped,
            /*seedUnwrittenAlternative=*/mayBeSkipped
        );
        getStorageState(op)->recordAggregateAlias(
            op, /*aliasIndex=*/0, writeValue, memberVals, mayBeSkipped
        );
      }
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
      if (SourceRefLattice::isCopiedAggregateRead(op->getResult(0))) {
        podVals = recordReadCopy(op, podVals);
      }
      propagateIfChanged(results.front(), results.front()->setValue(podVals));
    } else {
      auto [podVals, _] = *podValsRes;
      auto writeOp = llvm::cast<WritePodOp>(op);
      SourceRefLatticeValue writeValue = getStoredValue(writeOp.getValue());
      // A POD value that merges multiple storage roots selects exactly one root at runtime.
      // Model the write as weak for every candidate so the unselected roots retain their
      // pre-write contents.
      const bool mayBeSkipped = dataflow::isInMaybeSkippedScfRegion(op) || !podVals.isSingleValue();
      getStorageState(op)->recordStorageWrite(
          op, /*writeIndex=*/0, podVals, writeValue, writeOp.getValue(), mayBeSkipped,
          /*seedUnwrittenAlternative=*/mayBeSkipped
      );
      if (llvm::isa<ArrayType, StructType, PodType>(writeOp.getValue().getType())) {
        getStorageState(op)->recordAggregateAlias(
            op, /*aliasIndex=*/0, writeValue, podVals, mayBeSkipped
        );
      }
    }
    return success();
  }

  if (auto arrayAccessOp = llvm::dyn_cast<ArrayAccessOpInterface>(op)) {
    if (llvm::isa<WriteArrayOp, InsertArrayOp>(arrayAccessOp)) {
      SourceRefLatticeValue writeTargets = arraySubdivisionOpUpdate(arrayAccessOp, operandVals);
      Value rvalue = op->getOperands().back();
      SourceRefLatticeValue writeValue = getStoredValue(rvalue);
      const bool mayBeSkipped =
          dataflow::isInMaybeSkippedScfRegion(op) || isNonSingletonArrayWriteTarget(writeTargets);
      getStorageState(op)->recordStorageWrite(
          op, /*writeIndex=*/0, writeTargets, writeValue, rvalue, mayBeSkipped,
          /*seedUnwrittenAlternative=*/mayBeSkipped
      );
      if (llvm::isa<ArrayType, StructType, PodType>(rvalue.getType())) {
        getStorageState(op)->recordAggregateAlias(
            op, /*aliasIndex=*/0, writeValue, writeTargets, mayBeSkipped
        );
      }
    }
    if (!results.empty()) {
      auto newVals = arraySubdivisionOpUpdate(arrayAccessOp, operandVals);
      if (SourceRefLattice::isCopiedAggregateRead(op->getResult(0))) {
        newVals = recordReadCopy(op, newVals);
      }
      propagateIfChanged(results.front(), results.front()->setValue(newVals));
    }
    return success();
  }

  if (auto createArray = llvm::dyn_cast<CreateArrayOp>(op)) {
    auto createArrayRes = createArray.getResult();
    SourceRef arrayRoot(llvm::cast<OpResult>(createArrayRes));
    auto arrayType = createArray.getType();
    const auto elements = createArray.getElements();
    if (arrayType.hasStaticShape() &&
        (!elements.empty() || canEnumerateStaticDimensions(arrayType))) {
      SourceRefLatticeValue newArrayValue(arrayType.getShape());
      for (size_t i = 0; i < newArrayValue.getArraySize(); ++i) {
        (void)newArrayValue.getElemFlatIdx(i).setValue(
            SourceRefLatticeValue(getArrayElementAddress(arrayRoot, i))
        );
      }
      propagateIfChanged(results.front(), results.front()->setValue(newArrayValue));
    } else {
      // Indexed reads and writes select their own children of the allocation root.
      propagateIfChanged(results.front(), results.front()->setValue(arrayRoot));
    }

    if (elements.empty()) {
      return success();
    }

    const bool mayBeSkipped = dataflow::isInMaybeSkippedScfRegion(op);
    StorageState *state = getStorageState(op);
    size_t aggregateAliasIndex = 0;
    for (auto [i, element] : llvm::enumerate(elements)) {
      SourceRef elementAddress = getArrayElementAddress(arrayRoot, i);
      SourceRefLatticeValue elementAddressValue(elementAddress);
      SourceRefLatticeValue elementValue = getStoredValue(element);
      state->recordStorageWrite(op, i, elementAddressValue, elementValue, element, mayBeSkipped);
      if (llvm::isa<ArrayType, StructType, PodType>(element.getType())) {
        state->recordAggregateAlias(
            op, aggregateAliasIndex++, elementValue, elementAddressValue, mayBeSkipped
        );
      }
    }
    return success();
  }

  if (auto newPod = llvm::dyn_cast<NewPodOp>(op)) {
    auto newPodValue = SourceRefLattice::getDefaultValue(newPod.getResult());
    propagateIfChanged(results.front(), results.front()->setValue(newPodValue));
    SourceRef podRoot(llvm::cast<OpResult>(newPod.getResult()));
    size_t aggregateAliasIndex = 0;
    for (auto [idx, record] : llvm::enumerate(newPod.getInitializedRecordValues())) {
      auto recordRef =
          podRoot.createChild(SourceRefIndex(StringAttr::get(op->getContext(), record.name)));
      ensure(succeeded(recordRef), "could not create initialized POD record SourceRef");
      SourceRefLatticeValue recordValue = getStoredValue(record.value);
      StorageState *state = getStorageState(op);
      SourceRefLatticeValue recordAddress(*recordRef);
      const bool mayBeSkipped = dataflow::isInMaybeSkippedScfRegion(op);
      state->recordStorageWrite(op, idx, recordAddress, recordValue, record.value, mayBeSkipped);
      if (llvm::isa<ArrayType, StructType, PodType>(record.value.getType())) {
        state->recordAggregateAlias(
            op, aggregateAliasIndex++, recordValue, recordAddress, mayBeSkipped
        );
      }
    }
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
      SourceRefLatticeValue resultValue(*resultRef);
      propagateIfChanged(lattice, lattice->setValue(resultValue));
    }
    return;
  }
  // Call is to a defined function with a body, but it's treated as external so we
  // can translate the results based on the arguments.
  auto funcOpRes = resolveCallable<FuncDefOp>(tables, call);
  if (failed(funcOpRes) || !*funcOpRes) {
    // Other callable operations, such as verif.contract, can have a body
    // without defining function storage effects to translate. In particular,
    // resultless calls have no value lattice to update either.
    return;
  }

  TranslationMap storageTranslation;
  FuncDefOp funcOp = funcOpRes->get();
  // Storage effects are independent of return-value lattices, especially for void calls.
  // Subscribe before copying the summary so forward definitions and nested calls converge.
  (void)getOrCreateFor<StorageState::ScopeState>(
      getProgramPointAfter(call.getOperation()), getProgramPointBefore(funcOp.getOperation())
  );
  for (unsigned i = 0; i < funcOp.getNumArguments(); i++) {
    SourceRefLatticeValue argumentValue =
        static_cast<const Lattice *>(operandLattices[i])->getValue();
    const bool isAggregate =
        llvm::isa<ArrayType, StructType, PodType>(call->getOperand(i).getType());
    if (!isAggregate) {
      argumentValue = getDependencyState(dataflowSolver_, call->getOperand(i));
    }
    SourceRef argumentRef(funcOp.getArgument(i));
    // Aggregate value lattices are shaped by their elements. Storage effects,
    // however, need the aggregate root so a callee selection is appended only
    // once (e.g. `%arg[0]`, never `%arg[0][0]`).
    if (llvm::isa<StructType>(call->getOperand(i).getType())) {
      storageTranslation.set(argumentRef, getDependencyState(dataflowSolver_, call->getOperand(i)));
    } else if (isAggregate) {
      auto blockArgument = llvm::dyn_cast<BlockArgument>(call->getOperand(i));
      const bool isRegionArgument =
          blockArgument &&
          llvm::isa_and_present<RegionBranchOpInterface>(blockArgument.getOwner()->getParentOp());
      auto storageArgumentRef = SourceRefLattice::getSourceRef(call->getOperand(i));
      // Region arguments inherit storage from incoming values, as in setToEntryState.
      // A fresh block-argument root would discard those contents at the call boundary.
      if (!isRegionArgument && succeeded(storageArgumentRef)) {
        storageTranslation.set(argumentRef, SourceRefLatticeValue(*storageArgumentRef));
      } else if (argumentValue.isScalar()) {
        // Scalar lattices name the selected aggregate, including every incoming
        // storage alternative for a region argument.
        storageTranslation.set(argumentRef, argumentValue);
      } else if (auto arrayType = llvm::dyn_cast<ArrayType>(call->getOperand(i).getType())) {
        // Propagated arrays and array.extract values have one lattice element per
        // selected leaf. Recover the selected subarray address by removing the
        // dimensions belonging to the argument type from every leaf. This keeps
        // the extract path while avoiding a duplicated callee index during
        // translation (e.g. `%matrix[1]` + callee `[0]`, not `%matrix[1][0][0]`).
        SourceRefLatticeValue storageArgumentValue;
        for (const SourceRef &leaf : argumentValue.foldToScalar()) {
          SourceRef selectedAggregate = leaf;
          bool recovered = true;
          for (int64_t dim = 0; dim < arrayType.getRank(); ++dim) {
            auto parent = selectedAggregate.getParentPrefix();
            if (failed(parent)) {
              recovered = false;
              break;
            }
            selectedAggregate = *parent;
          }
          if (recovered) {
            (void)storageArgumentValue.insert(selectedAggregate);
          }
        }
        if (!storageArgumentValue.foldToScalar().empty()) {
          storageTranslation.set(argumentRef, std::move(storageArgumentValue));
        }
      }
    } else {
      storageTranslation.set(argumentRef, argumentValue);
    }
  }
  getStorageState(call.getOperation())->recordCalleeStorageWrites(call, funcOp, storageTranslation);

  if (resultLattices.empty()) {
    // Any shared component effects have been recorded above. Array/POD writes
    // remain local, and there are no result values to translate back to the caller.
    return;
  }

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

  for (auto [result, resultLattice] : llvm::zip(call->getResults(), resultLattices)) {
    if (isMutableAggregateType(result.getType())) {
      SmallVector<std::pair<Operation *, SourceRefLatticeValue>> returnValues;
      for (Operation *returnSite : returnSites) {
        const auto *returned = getLatticeElementFor(
            getProgramPointAfter(call.getOperation()),
            returnSite->getOperand(result.getResultNumber())
        );
        returnValues.emplace_back(returnSite, returned->getValue());
      }
      SourceRefLatticeValue references =
          getStorageState(call.getOperation())
              ->recordReturnedAggregate(result, returnValues, storageTranslation);
      propagateIfChanged(resultLattice, resultLattice->setValue(references));
      continue;
    }
    SourceRefLatticeValue combined;
    unsigned resultNum = result.getResultNumber();
    for (Operation *returnSite : returnSites) {
      (void)getLatticeElementFor(
          getProgramPointAfter(call.getOperation()), returnSite->getOperand(resultNum)
      );
      // Struct handles and scalars both retain the observation at their SSA definition.
      // Re-reading an unresolved handle's slot at the return would follow later overwrites.
      SourceRefLatticeValue returnDependencies =
          getDependencyState(dataflowSolver_, returnSite->getOperand(resultNum));
      auto translatedVal = getStorageState(call.getOperation())
                               ->translateCallDependencies(
                                   returnDependencies, storageTranslation, call.getOperation()
                               );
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

    void insert(ArrayRef<SourceRefIndex> path, const SourceRef &source) {
      Node *node = this;
      for (const SourceRefIndex &index : path) {
        node = index.isIndex() ? &node->elements[index.getIndex()] : &node->fieldsAndRanges[index];
      }
      node->sources.push_back(source);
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
    roots[source.getOverlapRoot()].insert(source.getPath(), source);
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
    it->second.visit(selection.getPath(), includeDescendants, [&](const SourceRef &candidate) {
      if (candidate.getCallContext() == selection.getCallContext()) {
        visit(candidate);
      }
    });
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
      for (const SourceRefLatticeValue &state :
           {SourceRefAnalysis::getValueState(solver, operand),
            SourceRefAnalysis::getDependencyState(solver, operand)}) {
        for (const SourceRef &ref : state.foldToScalar()) {
          ref2Val[ref].insert(operand);
        }
      }
    }
    for (Value result : op->getResults()) {
      for (const SourceRefLatticeValue &state :
           {SourceRefAnalysis::getValueState(solver, result),
            SourceRefAnalysis::getDependencyState(solver, result)}) {
        for (const SourceRef &ref : state.foldToScalar()) {
          ref2Val[ref].insert(result);
        }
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

  if (!ctx.runIntraproceduralAnalysis()) {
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
      SourceRefRemappings translations, booleanIdentities, storageIdentities;

      // Map fn parameters to args in the call op
      for (unsigned i = 0; i < fn.getNumArguments(); i++) {
        SourceRef prefix(fn.getArgument(i));
        Value operand = fnCall.getOperand(i);
        SourceRefLatticeValue val;
        if (isMutableAggregateType(operand.getType())) {
          // Keep the storage address until the complete child path is translated.
          // Resolving array elements here and again below would re-read captured
          // scalar dependencies after subsequent writes to their original slots.
          val = SourceRefAnalysis::getValueState(solver, operand);
        } else {
          // Scalars and struct handles retain their original SSA observation.
          val = SourceRefAnalysis::getDependencyState(solver, operand);
        }
        translations.emplace_back(prefix, val);
        mapDirectCallOperand(solver, fn.getArgument(i), operand, booleanIdentities);
        auto storage = SourceRefAnalysis::getValueState(solver, operand);
        if (preservesSourceIdentity(operand, storage)) {
          // A component argument denotes the handle already captured at its read.
          auto &identity = llvm::isa<StructType>(operand.getType()) ? val : storage;
          storageIdentities.emplace_back(prefix, std::move(identity));
        }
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
      auto translatedCDG = childGraph.translateWithIdentities(
          translations, booleanIdentities, storageIdentities,
          [&solver, call = fnCall.getOperation()](const SourceRef &prefix, const SourceRef &ref) {
        // Only aggregate arguments expose storage paths to resolve at the call.
        // Scalar mappings already contain the dependencies of their captured value.
        if (isAggregateType(prefix.getType())) {
          const SourceRef entryRef =
              isMutableAggregateType(prefix.getType()) ? ref.withoutComponentCapture() : ref;
          auto dependencies =
              SourceRefAnalysis::getDependencyState(solver, SourceRefLatticeValue(entryRef), call);
          if (isMutableAggregateType(prefix.getType())) {
            auto formal = llvm::cast<BlockArgument>(*prefix.getRoot());
            // Selectors choose the argument value and must not receive the child's storage path.
            (void)dependencies.update(
                SourceRefAnalysis::getSelectDependencies(
                    solver, call->getOperand(formal.getArgNumber())
                )
            );
          }
          return dependencies;
        }
        return SourceRefLatticeValue(ref);
      }
      );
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
      for (const auto &[element, replacement] : booleanIdentities) {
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
  if (elementwise) {
    // Materialized cells from corresponding reads may outnumber the two physical operands.
    // Index their dimension selections so disjoint cells never form a dependency edge.
    QuerySourceIndex::Node indexedCells;
    for (const SourceRef &signal : signals) {
      indexedCells.insert(getReferenceArrayIndices(signal), signal);
    }
    indexedCells.finalize();
    for (const SourceRef &signal : signals) {
      indexedCells.visit(getReferenceArrayIndices(signal), false, [&](const SourceRef &target) {
        if (signal != target) {
          addDependencyEdge(signal, target, true);
        }
      });
    }
    return;
  }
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
         SourceRefAnalysis::getDependencyState(solver, ifOp.getCondition()).foldToScalar()) {
      if (!conditionRef.isConstant() && !conditionRef.isTemplateConstant()) {
        conditionalUsages.push_back(conditionRef);
      }
    }
  }

  const bool elementwise = haveCorrespondingArrayIndices(emitOp, solver);
  bool correspondingDependencies = elementwise;
  for (auto operand : emitOp->getOperands()) {
    std::optional<SourceRef> address;
    if (correspondingDependencies) {
      address = getDirectReference(solver, operand);
      correspondingDependencies = address.has_value();
    }
    auto latticeVal = SourceRefAnalysis::getDependencyState(solver, operand, emitOp);
    for (const auto &ref : latticeVal.foldToScalar()) {
      if (ref.isConstant() || ref.isTemplateConstant()) {
        constUsages.push_back(ref);
      } else {
        // SSA array indices only correlate dependencies which still name those array locations.
        if (address && (address->getPath().size() != ref.getPath().size() ||
                        !containsSelection(*address, ref))) {
          correspondingDependencies = false;
        }
        signalUsages.insert(ref);
      }
    }
  }

  std::optional<SourceRef> materializedSelection;
  SmallVector<std::pair<SourceRef, SourceRef>, 0> materializedPairs;
  if (auto eq = llvm::dyn_cast<EmitEqualityOp>(emitOp)) {
    auto lhs = getDirectReference(solver, eq.getLhs());
    auto rhs = getDirectReference(solver, eq.getRhs());
    if (lhs && rhs && lhs->isConstant() != rhs->isConstant()) {
      const SourceRef &literal = lhs->isConstant() ? *lhs : *rhs;
      const SourceRef &signal = lhs->isConstant() ? *rhs : *lhs;
      // Cells of a single ranged read are alternatives, not mutually constrained signals.
      // A marker reached in reverse returns to the full selection that emitted the constraint.
      if (hasIndexRange(signal) && signalUsages.size() > 1 &&
          llvm::all_of(signalUsages, [&](const SourceRef &cell) {
        return signal.getPath().size() == cell.getPath().size() && containsSelection(signal, cell);
      })) {
        materializedSelection = signal;
      }
      const bool isOne = literal.isConstantLiteral(1);
      if (isOne || literal.isConstantLiteral(0)) {
        booleanEqualities[signal].set(isOne);
      }
    } else if (lhs && rhs && lhs->isRooted() && rhs->isRooted() && *lhs != *rhs) {
      if (!hasIndexRange(*lhs) && !hasIndexRange(*rhs)) {
        materializedPairs =
            getMaterializedEqualityPairs(solver, eq, *lhs, *rhs, signalUsages.size());
        equalityAliases.unionSets(*lhs, *rhs);
        // Query normalization uses exact locations named by block arguments or storage reads.
        if (llvm::all_of(eq->getOperands(), [](Value operand) {
          return llvm::isa<BlockArgument>(operand) || getReadBase(operand);
        })) {
          directAliases.unionSets(*lhs, *rhs);
        }
      } else if (elementwise) {
        // Both accesses use the same indices. Equate only the part covered by both operands.
        auto left = lhs->intersectElementwiseIndices(*rhs, *lhs);
        if (left) {
          equalityAliases.unionSets(*left, *rhs->intersectElementwiseIndices(*lhs, *rhs));
        }
      }
    }
  }

  // Compute a transitive closure over the signals.
  if (!signalUsages.empty()) {
    if (!materializedPairs.empty()) {
      for (const auto &[left, right] : materializedPairs) {
        addDependencyEdge(left, right, /*elementwise=*/false);
        addDependencyEdge(right, left, /*elementwise=*/false);
      }
    } else if (!materializedSelection) {
      addDependencyGroup(signalUsages.getArrayRef(), correspondingDependencies);
    }
    auto leader = signalSets.getOrInsertLeaderValue(signalUsages.front());
    for (const SourceRef &signal : llvm::drop_begin(signalUsages)) {
      signalSets.unionSets(leader, signal);
    }
  }
  ArrayRef<SourceRef> markerSignals = materializedSelection
                                          ? ArrayRef<SourceRef>(*materializedSelection)
                                          : signalUsages.getArrayRef();
  for (const SourceRef &conditionRef : conditionalUsages) {
    for (const SourceRef &signalRef : markerSignals) {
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
    const SourceRef &ref, llvm::function_ref<SourceRefSet(const SourceRef &)> translate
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
            auto translated = translate(equivalent);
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

ConstraintDependencyGraph ConstraintDependencyGraph::translate(
    const SourceRefRemappings &translation,
    const std::function<SourceRefLatticeValue(const SourceRef &, const SourceRef &)> &resolve
) const {
  return translateWithIdentities(translation, translation, {}, resolve);
}

ConstraintDependencyGraph ConstraintDependencyGraph::translate(
    const SourceRefRemappings &translation, const SourceRefRemappings &identityTranslations
) const {
  return translateWithIdentities(translation, identityTranslations, identityTranslations);
}

ConstraintDependencyGraph ConstraintDependencyGraph::translateWithIdentities(
    const SourceRefRemappings &translation, const SourceRefRemappings &booleanIdentities,
    const SourceRefRemappings &storageIdentities,
    const std::function<SourceRefLatticeValue(const SourceRef &, const SourceRef &)> &resolve
) const {
  ConstraintDependencyGraph res(mod, structDef, ctx);
  auto translate = [&](const SourceRef &ref) { return translateRef(ref, translation, resolve); };
  for (const auto &[source, literals] : booleanEqualities) {
    auto translated = translateRef(source, booleanIdentities);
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
      auto translated = translateRef(member, booleanIdentities);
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
      auto translated = translate(member);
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
    auto mapped = translate(ref);
    const bool internal = !hasSignal(mapped);
    if (internal && !conditionalDependencyEdges.empty() && !equalityAliases.empty() &&
        !ref.getPath().empty()) {
      auto [cached, inserted] = translatedSubobjects.try_emplace(ref);
      if (inserted) {
        cached->second = translateInternalSubobject(ref, translate);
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
    SmallVector<GatedPath, 0> pending;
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
      auto translated = translateRef(*memberIt, storageIdentities);
      if (translated.size() != 1) {
        continue;
      }
      const SourceRef &alias = *translated.begin();
      if (isExactStorageReference(alias)) {
        translatedAliases.push_back(alias);
      }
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
    for (const auto &translatedRef : translate(ref)) {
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
            for (const SourceRef &target : it->second) {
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

  // Keep the external dependency when its preferred alias belongs to the query or contains it.
  auto isExternalAlias = [&ref](const SourceRef &alias) {
    return !alias.overlaps(ref) && !containsSelection(ref, alias) && !containsSelection(alias, ref);
  };
  SourceRefSet normalized;
  for (const SourceRef &resultRef : res) {
    // Logical inputs remain distinct dependencies even when constrained equal to each other.
    if (resultRef.isBlockArgument() && *resultRef.getInputNum() > 0) {
      normalized.insert(resultRef);
      continue;
    }
    const SourceRef *preferred = getPreferredAlias(resultRef);
    if (!preferred) {
      normalized.insert(resultRef);
    } else if (isExternalAlias(*preferred)) {
      normalized.insert(*preferred);
    } else if (isExternalAlias(resultRef)) {
      normalized.insert(resultRef);
    }
  }

  auto isStrictRangeSubset = [](const SourceRef &candidate, const SourceRef &other) {
    if (candidate.getCallContext() != other.getCallContext() ||
        candidate.getPath().size() != other.getPath().size()) {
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
      const bool exceedsUpperBound =
          !otherIndex.hasUnboundedUpperBound() &&
          (candidateIndex.hasUnboundedUpperBound() || candidateUpper > otherUpper);
      if (candidateLower < otherLower || exceedsUpperBound) {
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
