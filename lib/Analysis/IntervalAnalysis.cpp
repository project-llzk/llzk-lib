//===-- IntervalAnalysis.cpp - Interval analysis implementation -*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "llzk/Analysis/IntervalAnalysis.h"

#include "llzk/Analysis/AnalysisUtil.h"
#include "llzk/Analysis/Matchers.h"
#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Array/Util/ArrayTypeHelper.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Dialect/Verif/IR/Ops.h"
#include "llzk/Util/Debug.h"
#include "llzk/Util/StreamHelper.h"
#include "llzk/Util/SymbolHelper.h"

#include <mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h>
#include <mlir/Analysis/DataFlow/DeadCodeAnalysis.h>
#include <mlir/Analysis/SliceWalk.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Utils/StaticValueUtils.h>
#include <mlir/IR/OperationSupport.h>
#include <mlir/Interfaces/LoopLikeInterface.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>

#include <llvm/ADT/EquivalenceClasses.h>
#include <llvm/ADT/PointerUnion.h>
#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/SaveAndRestore.h>

#include <cstdint>
#include <functional>
#include <limits>
#include <map>

using namespace mlir;

namespace llzk {

using namespace array;
using namespace boolean;
using namespace cast;
using namespace component;
using namespace constrain;
using namespace felt;
using namespace function;

namespace {

/// Allocate a namespace that is never reused while the SMT solver remains alive.
/// Weak ownership keeps independent solvers independent without extending their lifetimes.
/// In particular, destroying an analysis must not reset a still-live solver's counter.
std::string allocateSymbolNamespace(const llvm::SMTSolverRef &solver) {
  using WeakSolver = std::weak_ptr<llvm::SMTSolver>;
  static std::map<WeakSolver, uint64_t, std::owner_less<WeakSolver>> nextIDs;
  static std::mutex mutex;
  std::lock_guard lock(mutex);
  std::erase_if(nextIDs, [](const auto &entry) { return entry.first.expired(); });
  auto &nextID = nextIDs[solver];
  ensure(nextID != std::numeric_limits<uint64_t>::max(), "SMT symbol namespace exhausted");
  return "llzk.interval." + std::to_string(nextID++) + ".";
}

std::optional<UnreducedInterval> mergeUnreducedIntervals(
    const std::optional<UnreducedInterval> &lhs, const std::optional<UnreducedInterval> &rhs
) {
  if (!lhs.has_value() || !rhs.has_value()) {
    return std::nullopt;
  }
  return lhs->doUnion(*rhs);
}

/// Ranges describe possible locations rather than one concrete storage identity.
bool hasRangedSelection(const SourceRef &ref) {
  return llvm::any_of(ref.getPath(), [](const SourceRefIndex &index) {
    return index.isIndexRange();
  });
}

/// Only non-singleton ranges in the selected suffix can miss a candidate write target.
bool hasNonSingletonRange(const SourceRef &ref, size_t prefixLength = 0) {
  return llvm::any_of(ref.getPath().drop_front(prefixLength), [](const SourceRefIndex &index) {
    if (!index.isIndexRange()) {
      return false;
    }
    auto [low, high] = index.getIndexRange();
    return index.hasUnboundedUpperBound() || high - low != 1;
  });
}

/// Group potentially overlapping leaves by root and field path, independent of array indices.
SourceRef getStorageGroupKey(const SourceRef &ref) {
  if (ref.isConstant()) {
    return ref;
  }
  SourceRef::Path path;
  path.reserve(ref.getPath().size());
  for (const SourceRefIndex &index : ref.getPath()) {
    path.push_back(index.isIndex() || index.isIndexRange() ? SourceRefIndex(0) : index);
  }
  Value root = *ref.getRoot();
  if (auto argument = llvm::dyn_cast<BlockArgument>(root)) {
    return SourceRef(argument, std::move(path));
  }
  return SourceRef(llvm::cast<OpResult>(root), std::move(path));
}

/// Recognize operations that preserve storage, including nested reads and assertion checks.
bool hasNoStorageWrites(Operation *op) {
  if (auto arrayAccess = llvm::dyn_cast<ArrayAccessOpInterface>(op)) {
    return arrayAccess.isRead();
  }
  // Assertions and constraint emissions are observable, but cannot change read values.
  if (llvm::isa<boolean::AssertOp, EmitEqualityOp, EmitContainmentOp>(op)) {
    return true;
  }
  const bool recursive = op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
  if (auto effectInterface = llvm::dyn_cast<MemoryEffectOpInterface>(op)) {
    SmallVector<MemoryEffects::EffectInstance> effects;
    effectInterface.getEffects(effects);
    if (llvm::any_of(effects, [](const auto &effect) {
      return !llvm::isa<MemoryEffects::Read>(effect.getEffect());
    })) {
      return false;
    }
  } else if (!recursive) {
    return false;
  }
  // Direct effects can be empty even when an operation's regions contain writes.
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      if (!llvm::all_of(block, [](Operation &nested) { return hasNoStorageWrites(&nested); })) {
        return false;
      }
    }
  }
  return true;
}

/// Recognize operations that allocate independent aggregate storage.
bool isFreshStorage(Value value) {
  return llvm::isa_and_present<CreateArrayOp, CreateStructOp, pod::NewPodOp>(value.getDefiningOp());
}

/// Return the allocation whose current slots this subarray copy observes directly.
Operation *getObservedArrayAllocation(Operation *copy, const SourceRef &ref) {
  auto access = llvm::dyn_cast<ArrayAccessOpInterface>(copy);
  if (!access) {
    return nullptr;
  }
  Value source = access.isRead() ? access.getArrRef() : copy->getOperands().back();
  auto root = ref.getRoot();
  // Component members can belong to a shared handle even when the array itself is fresh.
  if (failed(root) || *root != source ||
      llvm::any_of(ref.getPath(), [](const SourceRefIndex &index) { return index.isMember(); })) {
    return nullptr;
  }
  return source.getDefiningOp<CreateArrayOp>();
}

/// A write on an optional path or a backedge need not precede the first observation.
enum class SnapshotWriteOrder : std::uint8_t { MayPrecede, MayBeAbsent, After };

/// Prove that the first operation runs before the second, including writes inside
/// single-block execute regions that complete before the second operation.
bool isGuaranteedBefore(Operation *first, Operation *second, const DominanceInfo &dominance) {
  for (;;) {
    Region *parent = first->getParentRegion();
    if (Operation *enclosing = parent->findAncestorOpInRegion(*second)) {
      if (first->getBlock() == enclosing->getBlock()) {
        return enclosing != first && first->isBeforeInBlock(enclosing);
      }
      return dominance.hasSSADominance(parent) &&
             dominance.dominates(first->getBlock(), enclosing->getBlock());
    }
    auto region = llvm::dyn_cast<scf::ExecuteRegionOp>(first->getParentOp());
    if (!region || !llvm::hasSingleElement(region.getRegion())) {
      return false;
    }
    first = region;
  }
}

/// Order a writer and a copy in their common region, including writes from earlier iterations.
SnapshotWriteOrder
getSnapshotWriteOrder(Operation *writer, Operation *observation, const SourceRef &ref) {
  if (!writer || !observation) {
    return SnapshotWriteOrder::MayPrecede;
  }
  // The order of function definitions says nothing about the order of their calls.
  for (Operation *scope = observation; scope->getBlock() && !llvm::isa<FuncDefOp>(scope);
       scope = scope->getParentOp()) {
    Operation *enclosing = scope->getParentRegion()->findAncestorOpInRegion(*writer);
    if (!enclosing) {
      continue;
    }
    Block *observedBlock = scope->getBlock();
    Block *writtenBlock = enclosing->getBlock();
    if (writtenBlock == observedBlock) {
      if (enclosing == scope || !scope->isBeforeInBlock(enclosing)) {
        return SnapshotWriteOrder::MayPrecede;
      }
    } else if (writtenBlock->isReachable(observedBlock)) {
      return DominanceInfo().properlyDominates(writer, observation)
                 ? SnapshotWriteOrder::MayPrecede
                 : SnapshotWriteOrder::MayBeAbsent;
    }
    // The write cannot reach this observation on the current path. Test whether
    // a surrounding loop can begin another execution with the same allocation.
    for (Block *block = observedBlock; block; block = block->getParentOp()->getBlock()) {
      Operation *parent = block->getParentOp();
      bool hasBackedge = (block != observedBlock || writtenBlock == observedBlock) &&
                         !block->getParent()->hasOneBlock() &&
                         llvm::any_of(block->getSuccessors(), [block](Block *next) {
        return next == block || next->isReachable(block);
      });
      if (hasBackedge || llvm::isa<LoopLikeOpInterface>(parent)) {
        Operation *allocation = getObservedArrayAllocation(observation, ref);
        bool fresh =
            allocation && (hasBackedge ? block->findAncestorOpInBlock(*allocation) != nullptr
                                       : parent->isAncestor(allocation));
        return fresh ? SnapshotWriteOrder::After : SnapshotWriteOrder::MayBeAbsent;
      }
    }
    return SnapshotWriteOrder::After;
  }
  return SnapshotWriteOrder::MayPrecede;
}

/// An array result of a single-block execute region denotes the array in its matching yield slot.
Value getForwardedArraySource(Value value, const DominanceInfo &dominance) {
  if (!llvm::isa<ArrayType>(value.getType())) {
    return value;
  }
  while (auto execute = value.getDefiningOp<scf::ExecuteRegionOp>()) {
    // Graph regions can contain cyclic use-def chains.
    if (!llvm::hasSingleElement(execute.getRegion()) ||
        !dominance.hasSSADominance(execute->getBlock())) {
      break;
    }
    auto yield = llvm::dyn_cast<scf::YieldOp>(execute.getRegion().front().getTerminator());
    if (!yield) {
      break;
    }
    value = yield.getOperand(llvm::cast<OpResult>(value).getResultNumber());
  }
  return value;
}

/// Prove distinct allocations or storage that predates a fresh allocation disjoint.
/// Different arguments and handles loaded after an allocation may still alias it.
bool haveDisjointStorage(Value lhs, Value rhs, const DominanceInfo &dominance) {
  if (lhs == rhs) {
    return false;
  }
  Value lhsSource = getForwardedArraySource(lhs, dominance);
  Value rhsSource = getForwardedArraySource(rhs, dominance);
  if (lhsSource == rhsSource) {
    return false;
  }
  if (isFreshStorage(lhsSource) && isFreshStorage(rhsSource)) {
    return true;
  }
  auto predatesAllocation = [&](Value existing, Value source, Value fresh) {
    Operation *allocation = fresh.getDefiningOp();
    if (!isFreshStorage(fresh) || !dominance.hasSSADominance(allocation->getBlock())) {
      return false;
    }
    // A region result can dominate the allocation even when its source is local to the region.
    return dominance.properlyDominates(existing, allocation) ||
           (source != existing && dominance.properlyDominates(source, allocation));
  };
  return predatesAllocation(lhs, lhsSource, rhsSource) ||
         predatesAllocation(rhs, rhsSource, lhsSource);
}

/// Check direct effects only; callers inspect nested operations separately.
bool hasReadOnlyDirectEffects(Operation *op) {
  // These checks may terminate execution, but their direct effects cannot change read values.
  if (llvm::isa<
          boolean::AssertOp, EmitEqualityOp, EmitContainmentOp, IntToFeltOp, FeltToIndexOp,
          verif::ConditionOpInterface, verif::AssumeDetOp>(op)) {
    return true;
  }
  if (auto effectInterface = llvm::dyn_cast<MemoryEffectOpInterface>(op)) {
    SmallVector<MemoryEffects::EffectInstance> effects;
    effectInterface.getEffects(effects);
    return llvm::all_of(effects, [](const auto &effect) {
      return llvm::isa<MemoryEffects::Read>(effect.getEffect());
    });
  }
  return op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
}

/// Group array writes across indices, and named field writes by member or POD record.
Attribute getDirectStorageGroup(Operation *op) {
  if (auto access = llvm::dyn_cast<MemberRefOpInterface>(op)) {
    return access.getMemberNameAttr();
  }
  if (auto access = llvm::dyn_cast<pod::PodAccessOpInterface>(op)) {
    return access.getRecordNameAttr();
  }
  if (llvm::isa<ArrayAccessOpInterface>(op)) {
    return UnitAttr::get(op->getContext());
  }
  return {};
}

/// Collect the distinct SSA values a chain of aggregate selects can forward.
SmallVector<Value>
collectSelectedAggregateValues(Value value, llvm::function_ref<IntegerAttr(Value)> foldSelector) {
  if (!value.getDefiningOp<arith::SelectOp>()) {
    return {value};
  }
  SmallVector<Value> values;
  walkSlice(value, [&](Value candidate) {
    if (auto select = candidate.getDefiningOp<arith::SelectOp>()) {
      if (auto condition = foldSelector(select.getCondition())) {
        return WalkContinuation::advanceTo(
            condition.getValue().isZero() ? select.getFalseValue() : select.getTrueValue()
        );
      }
      return WalkContinuation::advanceTo({select.getTrueValue(), select.getFalseValue()});
    }
    values.push_back(candidate);
    return WalkContinuation::skip();
  });
  return values;
}

/// Return the base and field of a storage read that stay fixed as the worklist grows.
std::optional<std::pair<Value, Attribute>> getStableReadGroup(Operation *read, FuncDefOp fn) {
  Attribute group = getDirectStorageGroup(read);
  auto member = llvm::dyn_cast<MemberReadOp>(read);
  if (!group || (member && member.getTableOffsetAttr())) {
    return std::nullopt;
  }
  Value base = read->getOperand(0);
  if (llvm::isa<pod::ReadPodOp>(read) && base.getDefiningOp<arith::SelectOp>()) {
    // The group is cached for the whole analysis. Fold only IR constants here.
    auto pods = collectSelectedAggregateValues(base, [](Value condition) {
      IntegerAttr literal;
      (void)matchPattern(condition, m_Constant(&literal));
      return literal;
    });
    if (pods.size() != 1) {
      return std::nullopt;
    }
    base = pods.front();
  }
  auto arg = llvm::dyn_cast<BlockArgument>(base);
  if (!isFreshStorage(base) && (!arg || arg.getOwner() != &fn.getBody().front())) {
    return std::nullopt;
  }
  if (auto array = llvm::dyn_cast<ArrayAccessOpInterface>(read)) {
    for (auto [dimension, index] : llvm::enumerate(array.getIndices())) {
      if (array.getArrRefType().getDimSize(dimension) != 1 &&
          !index.getDefiningOp<arith::ConstantIndexOp>()) {
        return std::nullopt;
      }
    }
  }
  return std::make_pair(base, group);
}

/// A pure expression of values defined outside the loop is the same on every iteration.
bool dependsOnlyOnLoopInvariants(LoopLikeOpInterface loop, Value root) {
  auto dependencies = walkSlice(root, [&](Value value) {
    if (loop.isDefinedOutsideOfLoop(value)) {
      return WalkContinuation::skip();
    }
    Operation *producer = value.getDefiningOp();
    if (!producer || producer->getNumRegions() || !isMemoryEffectFree(producer)) {
      return WalkContinuation::interrupt();
    }
    return WalkContinuation::advanceTo(producer->getOperands());
  });
  return !dependencies.wasInterrupted();
}

/// Counted loops enter when every lower bound is below its upper bound, regardless of step.
bool alwaysEntersLoopRegion(LoopLikeOpInterface loop, Region *region) {
  if (auto whileOp = dyn_cast<scf::WhileOp>(loop.getOperation())) {
    if (region == &whileOp.getBefore()) {
      return true;
    }
    llvm::APInt constant;
    return matchPattern(dataflow::getInitialWhileCondition(whileOp), m_ConstantInt(&constant)) &&
           constant.getBoolValue();
  }
  if (!isa<scf::ForOp, scf::ParallelOp, scf::ForallOp>(loop.getOperation())) {
    return false;
  }
  auto forOp = dyn_cast<scf::ForOp>(loop.getOperation());
  if (forOp) {
    // This also recognizes an upper bound offset from the lower bound without wrapping.
    if (auto trips = forOp.getStaticTripCount()) {
      return !trips->isZero();
    }
  }
  bool unsignedCmp = forOp && forOp.getUnsignedCmp();
  auto lower = *loop.getLoopLowerBounds();
  auto upper = *loop.getLoopUpperBounds();
  return llvm::all_of(llvm::zip_equal(lower, upper), [&](auto bounds) {
    auto lo = getConstantAPIntValue(std::get<0>(bounds));
    auto hi = getConstantAPIntValue(std::get<1>(bounds));
    return lo && hi && (unsignedCmp ? lo->first.ult(hi->first) : lo->first.slt(hi->first));
  });
}

/// Collect the optional regions that must execute to reach this operation. Other control flow
/// can make the full path unknown, but the collected regions still scope interval bounds.
bool getConstraintPath(Operation *op, FuncDefOp fn, SmallVectorImpl<Region *> &arms) {
  bool known = llvm::hasSingleElement(fn.getBody());
  for (Region *region = op->getParentRegion(); region->getParentOp() != fn;
       region = region->getParentRegion()) {
    auto *parent = region->getParentOp();
    if (auto execute = llvm::dyn_cast<scf::ExecuteRegionOp>(parent);
        execute && llvm::hasSingleElement(execute.getRegion())) {
      continue;
    }
    if (auto indexSwitch = llvm::dyn_cast<scf::IndexSwitchOp>(parent)) {
      auto cases = indexSwitch.getCases();
      if (cases.empty()) {
        continue;
      }
      if (auto literal = indexSwitch.getArg().getDefiningOp<arith::ConstantIndexOp>()) {
        const auto *it = llvm::find(cases, literal.value());
        Region *taken = it == cases.end() ? &indexSwitch.getDefaultRegion()
                                          : &indexSwitch.getCaseRegions()[it - cases.begin()];
        if (region == taken) {
          continue;
        }
      }
      arms.push_back(region);
      continue;
    }
    if (auto loop = dyn_cast<LoopLikeOpInterface>(parent)) {
      if (!alwaysEntersLoopRegion(loop, region)) {
        arms.push_back(region);
      }
      continue;
    }
    auto branch = llvm::dyn_cast<scf::IfOp>(parent);
    if (!branch) {
      known = false;
      continue;
    }
    llvm::APInt constant;
    if (!matchPattern(branch.getCondition(), m_ConstantInt(&constant)) ||
        constant.getBoolValue() != (region == &branch.getThenRegion())) {
      arms.push_back(region);
    }
  }
  return known;
}

/// Bounds established only in one optional arm cannot restrict a read outside that arm.
Region *getReadScope(Value read) {
  Operation *op = read.getDefiningOp();
  SmallVector<Region *, 2> arms;
  getConstraintPath(op, op->getParentOfType<FuncDefOp>(), arms);
  return arms.empty() ? nullptr : arms.front();
}

/// Check whether an operation leaves the direct storage of an array/member read unchanged.
/// Aggregate writes copy values: replacing an array/POD element does not mutate a component
/// handle stored there, and replacing a component member does not mutate an earlier array copy.
bool preservesReadStorage(Operation *op, Operation *read, const DominanceInfo &dominance) {
  if (llvm::isa<MemberReadOp, pod::ReadPodOp>(op)) {
    return true;
  }
  if (auto arrayAccess = llvm::dyn_cast<ArrayAccessOpInterface>(op)) {
    if (arrayAccess.isRead()) {
      return true;
    }
    auto arrayRead = llvm::dyn_cast<ArrayAccessOpInterface>(read);
    if (!arrayRead ||
        haveDisjointStorage(arrayAccess.getArrRef(), arrayRead.getArrRef(), dominance)) {
      return true;
    }
    if (arrayAccess.getArrRef() == arrayRead.getArrRef()) {
      // One unequal constant dimension separates elements and subarray insertion prefixes.
      for (auto [written, observed] : llvm::zip(arrayAccess.getIndices(), arrayRead.getIndices())) {
        llvm::APInt writtenIndex, observedIndex;
        if (matchPattern(written, m_ConstantInt(&writtenIndex)) &&
            matchPattern(observed, m_ConstantInt(&observedIndex)) &&
            writtenIndex != observedIndex) {
          return true;
        }
      }
    }
    return false;
  }
  if (auto memberWrite = llvm::dyn_cast<MemberWriteOp>(op)) {
    auto memberRead = llvm::dyn_cast<MemberReadOp>(read);
    return !memberRead || memberWrite.getMemberNameAttr() != memberRead.getMemberNameAttr() ||
           haveDisjointStorage(memberWrite.getComponent(), memberRead.getComponent(), dominance);
  }
  if (auto podWrite = llvm::dyn_cast<pod::WritePodOp>(op)) {
    auto podRead = llvm::dyn_cast<pod::ReadPodOp>(read);
    return !podRead || podWrite.getRecordNameAttr() != podRead.getRecordNameAttr() ||
           haveDisjointStorage(podWrite.getPodRef(), podRead.getPodRef(), dominance);
  }
  if (llvm::isa<CreateArrayOp, CreateStructOp, pod::NewPodOp>(op)) {
    return true;
  }
  if (!hasReadOnlyDirectEffects(op)) {
    return false;
  }
  // Direct effects can be empty even when an operation's regions contain writes.
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      if (!llvm::all_of(block, [&](Operation &nested) {
        return preservesReadStorage(&nested, read, dominance);
      })) {
        return false;
      }
    }
  }
  return true;
}

/// Prove equal source observations across copies, allowing fresh aggregate allocations.
/// Include the earlier endpoint because an aggregate assignment can itself mutate storage.
/// Checking only the endpoints with preservesReadStorage would miss a write to the source array
/// between two pod.new initializers that copy it.
bool hasCopyPreservingSameBlockPath(Operation *first, Operation *second) {
  if (first == second) {
    return true;
  }
  if (first->getBlock() != second->getBlock() || !first->isBeforeInBlock(second)) {
    return false;
  }
  for (Operation *between = first; between != second; between = between->getNextNode()) {
    if (!llvm::isa<pod::NewPodOp, CreateArrayOp, CreateStructOp>(between) &&
        !hasNoStorageWrites(between)) {
      return false;
    }
  }
  return true;
}

bool isComparableRead(Operation *op) {
  return llvm::isa_and_present<ReadArrayOp, ExtractArrayOp, MemberReadOp, pod::ReadPodOp>(op);
}

// Constant indices compare by value. Two dynamic indices of a singleton dimension can
// only observe element zero. Keep constants distinct here because the disjoint-write
// proof uses literal index values.
using ReadIndex = llvm::PointerUnion<Value, Attribute>;
ReadIndex getReadIndex(Value index, bool singleton) {
  llvm::APInt constant;
  if (matchPattern(index, m_ConstantInt(&constant))) {
    return Attribute(IntegerAttr::get(index.getType(), constant));
  }
  return singleton ? ReadIndex() : ReadIndex(index);
}

bool sameAccess(Operation *lhs, Operation *rhs) {
  if (!OperationEquivalence::isEquivalentTo(
          lhs, rhs, OperationEquivalence::ignoreValueEquivalence, nullptr,
          OperationEquivalence::IgnoreLocations
      )) {
    return false;
  }
  if (auto access = llvm::dyn_cast<ArrayAccessOpInterface>(lhs)) {
    auto shape = access.getArrRef().getType().getShape();
    auto other = llvm::cast<ArrayAccessOpInterface>(rhs);
    for (auto [dim, indices] :
         llvm::enumerate(llvm::zip(access.getIndices(), other.getIndices()))) {
      if (getReadIndex(std::get<0>(indices), shape[dim] == 1) !=
          getReadIndex(std::get<1>(indices), shape[dim] == 1)) {
        return false;
      }
    }
    return true;
  }
  // Affine table offsets on member reads can use additional SSA operands.
  return lhs->getOperands().drop_front() == rhs->getOperands().drop_front();
}

} // namespace

const IntervalDataFlowAnalysis::PotentialStorageWrites &
IntervalDataFlowAnalysis::getPotentialStorageWrites(FuncDefOp fn) {
  auto [it, inserted] = potentialStorageWrites.try_emplace(fn);
  auto &writes = it->second;
  if (!inserted) {
    return writes;
  }
  SmallVector<Value> pending;
  fn.getBody().walk([&](Operation *op) {
    if (Attribute group = getDirectStorageGroup(op)) {
      if (!isReadOp(op)) {
        Value target = op->getOperand(0);
        writes.groups.insert({isFreshStorage(target) ? target : Value(), group});
      }
    } else if (
        !isa<CreateArrayOp, CreateStructOp, pod::NewPodOp>(op) && !hasReadOnlyDirectEffects(op)
    ) {
      writes.requiresPathProof = true;
      return WalkResult::interrupt();
    }
    if (isa<boolean::AssertOp, EmitEqualityOp, EmitContainmentOp, InvFeltOp, DivFeltOp>(op)) {
      SmallVector<Region *, 2> arms;
      bool known = getConstraintPath(op, fn, arms);
      if (!known || (!arms.empty() && !isa<boolean::AssertOp>(op))) {
        llvm::append_range(pending, op->getOperands());
      }
    }
    return WalkResult::advance();
  });

  // Optional constraints without a representable guard must retain path-based read identities.
  llvm::DenseSet<Value> seen;
  SmallVector<std::pair<Value, Attribute>> unguardedGroups;
  while (!pending.empty() && !writes.requiresPathProof) {
    Value value = pending.pop_back_val();
    if (!seen.insert(value).second) {
      continue;
    }
    Operation *def = value.getDefiningOp();
    if (!def) {
      writes.requiresPathProof =
          llvm::cast<BlockArgument>(value).getOwner() != &fn.getBody().front();
      continue;
    }
    if (isReadOp(def) && getDirectStorageGroup(def)) {
      auto group = getStableReadGroup(def, fn);
      if (!group || writes.groups.contains({{}, group->second}) || writes.groups.contains(*group)) {
        // The expression may have arrived through a store or a copied aggregate.
        writes.requiresPathProof = true;
        break;
      }
      unguardedGroups.push_back(*group);
    }
    if (def->getNumRegions() != 0) {
      writes.requiresPathProof = true;
      break;
    }
    llvm::append_range(pending, def->getOperands());
  }
  writes.groups.insert(unguardedGroups.begin(), unguardedGroups.end());
  return writes;
}

bool IntervalDataFlowAnalysis::isUnwrittenRead(
    Operation *read, const SourceRef &ref, FuncDefOp fn
) {
  auto group = getStableReadGroup(read, fn);
  auto root = ref.getRoot();
  if (!group || failed(root) || *root != group->first) {
    return false;
  }
  const auto &writes = getPotentialStorageWrites(fn);
  return !writes.requiresPathProof && !writes.groups.contains({{}, group->second}) &&
         !writes.groups.contains(*group);
}

bool IntervalDataFlowAnalysis::loopPreservesReadStorage(Operation *loop, Operation *read) {
  auto [it, inserted] = loopReadPreservation.try_emplace(std::make_pair(loop, read));
  if (inserted) {
    it->second = preservesReadStorage(loop, read, dominance);
  }
  return it->second;
}

bool IntervalDataFlowAnalysis::hasReadPreservingPath(Operation *first, Operation *second) {
  // Equivalent operands can be separate value copies; protect both read sources.
  auto preservesReads = [&](Operation *op) {
    return preservesReadStorage(op, first, dominance) &&
           preservesReadStorage(op, second, dominance);
  };
  Operation *start = first;
  Operation *enclosing = start->getBlock()->findAncestorOpInBlock(*second);
  while (!enclosing) {
    // A single-block execute region must complete before the later read. Check the
    // remaining operations in each region we exit for writes to either read's storage.
    auto execute = llvm::dyn_cast<scf::ExecuteRegionOp>(start->getParentOp());
    if (!execute || !llvm::hasSingleElement(execute.getRegion())) {
      return false;
    }
    for (Operation *after = start->getNextNode(); after; after = after->getNextNode()) {
      if (!preservesReads(after)) {
        return false;
      }
    }
    start = execute;
    enclosing = start->getBlock()->findAncestorOpInBlock(*second);
  }
  if (start == enclosing || !start->isBeforeInBlock(enclosing)) {
    return false;
  }
  for (Operation *between = start->getNextNode(); between != enclosing;
       between = between->getNextNode()) {
    if (!preservesReads(between)) {
      return false;
    }
  }
  for (Operation *cursor = second; cursor != enclosing; cursor = cursor->getParentOp()) {
    Region *region = cursor->getParentRegion();
    if (!llvm::hasSingleElement(*region)) {
      return false;
    }
    Operation *parent = region->getParentOp();
    if (llvm::isa<LoopLikeOpInterface>(parent)) {
      // Writes after this read, including in another while region, can affect a later iteration.
      if (!loopPreservesReadStorage(parent, first) || !loopPreservesReadStorage(parent, second)) {
        return false;
      }
      continue;
    }
    if (!llvm::isa<scf::IfOp, scf::IndexSwitchOp, scf::ExecuteRegionOp>(parent)) {
      return false;
    }
    // Only this branch's prefix executes between the reads; sibling regions do not.
    for (Operation &before : llvm::make_range(region->front().begin(), cursor->getIterator())) {
      if (!preservesReads(&before)) {
        return false;
      }
    }
  }
  return true;
}

IntervalDataFlowAnalysis::ReadRun IntervalDataFlowAnalysis::getReadRun(Value value) {
  if (auto it = readRuns.find(value); it != readRuns.end()) {
    return it->second;
  }
  Operation *read = value.getDefiningOp();
  if (!isComparableRead(read)) {
    return {value, value, hash_value(value)};
  }

  // Build this block in program order even if the worklist first visits a later read.
  // Only check the path from the preceding identical access, never from every earlier read.
  llvm::DenseMap<size_t, SmallVector<Value, 1>> previous;
  SmallVector<Operation *> writes;
  llvm::DenseMap<Value, size_t> writesBefore;
  auto getBase = [&](Value result) -> std::pair<Value, size_t> {
    Value base = result.getDefiningOp()->getOperand(0);
    auto prior = readRuns.find(base);
    if (prior != readRuns.end() && base.getParentBlock() == read->getBlock()) {
      // Multiple copies can be used interchangeably within a write-free region. Including
      // the region in the key prevents extending this proof past a mutation of either copy.
      size_t end = writesBefore.at(result);
      if (writesBefore.at(prior->second.start) == end) {
        return {prior->second.start, end + 1};
      }
    }
    return {base, 0};
  };
  for (Operation &op : *read->getBlock()) {
    if (!isComparableRead(&op)) {
      if (!llvm::isa<pod::NewPodOp, CreateArrayOp, CreateStructOp>(&op) &&
          !hasNoStorageWrites(&op)) {
        writes.push_back(&op);
      }
      continue;
    }
    Value result = op.getResult(0), sourceValue = op.getOperand(0);
    writesBefore.try_emplace(result, writes.size());
    auto base = getBase(result);
    size_t shape = OperationEquivalence::computeHash(
        &op, OperationEquivalence::ignoreHashValue, OperationEquivalence::ignoreHashValue,
        OperationEquivalence::IgnoreLocations
    );
    // Recursively include the source access and its indices, even for a nested field
    // whose own operation has no index. Non-read roots can only match by SSA identity.
    size_t source = isComparableRead(sourceValue.getDefiningOp())
                        ? getReadRun(sourceValue).candidateHash
                        : static_cast<size_t>(hash_value(sourceValue));
    size_t candidates = llvm::hash_combine(shape, source);
    size_t exact = llvm::hash_combine(shape, base.first, base.second);
    if (auto access = llvm::dyn_cast<ArrayAccessOpInterface>(&op)) {
      auto dims = access.getArrRef().getType().getShape();
      for (auto [dim, index] : llvm::enumerate(access.getIndices())) {
        bool singleton = dims[dim] == 1;
        auto *key = getReadIndex(index, singleton).getOpaqueValue();
        exact = llvm::hash_combine(exact, key);
        if (!singleton) {
          candidates = llvm::hash_combine(candidates, key);
        }
      }
    } else {
      for (Value operand : op.getOperands().drop_front()) {
        exact = llvm::hash_combine(exact, operand);
        candidates = llvm::hash_combine(candidates, operand);
      }
    }
    ReadRun run {result, result, candidates};
    auto &bucket = previous[exact];
    auto *found = llvm::find_if(bucket, [&](Value last) {
      return getBase(last) == base && sameAccess(last.getDefiningOp(), &op);
    });
    if (found == bucket.end()) {
      bucket.push_back(result);
    } else {
      const ReadRun &prior = readRuns.at(*found);
      run.family = prior.family;
      if (llvm::all_of(
              llvm::ArrayRef(writes).drop_front(writesBefore.at(*found)), [&](Operation *write) {
        return preservesReadStorage(write, found->getDefiningOp(), dominance) &&
               preservesReadStorage(write, &op, dominance);
      }
          )) {
        run.start = prior.start;
      }
      *found = result;
    }
    readRuns.try_emplace(result, run);
  }
  return readRuns.at(value);
}

bool IntervalDataFlowAnalysis::haveSameReadValue(Value lhs, Value rhs) {
  if (lhs == rhs) {
    return true;
  }
  Operation *left = lhs.getDefiningOp(), *right = rhs.getDefiningOp();
  if (!isComparableRead(left) || !isComparableRead(right)) {
    return false;
  }
  ReadRun a = getReadRun(lhs), b = getReadRun(rhs);
  if (a.family == b.family) {
    return a.start == b.start;
  }
  if (a.candidateHash != b.candidateHash) {
    return false;
  }
  if (std::less<const void *> {}(rhs.getAsOpaquePointer(), lhs.getAsOpaquePointer())) {
    std::swap(lhs, rhs);
  }
  auto key = std::make_pair(lhs, rhs);
  if (auto it = readComparisons.find(key); it != readComparisons.end()) {
    return it->second;
  }
  // The IR and its dominance information remain fixed across dataflow refinements.
  bool equal = proveSameReadValue(left, right);
  readComparisons.try_emplace(key, equal);
  return equal;
}

bool IntervalDataFlowAnalysis::proveSameReadValue(Operation *left, Operation *right) {
  bool equivalentArrayIndices = false;
  if (auto leftAccess = llvm::dyn_cast<ArrayAccessOpInterface>(left)) {
    auto rightAccess = llvm::dyn_cast<ArrayAccessOpInterface>(right);
    if (!rightAccess || leftAccess.getArrRef().getType() != rightAccess.getArrRef().getType() ||
        leftAccess.getIndices().size() != rightAccess.getIndices().size()) {
      return false;
    }
    // A successful access to a singleton dimension can only select index zero. Check
    // every dimension before allowing the index operands to differ in operation equivalence.
    auto shape = leftAccess.getArrRef().getType().getShape();
    for (auto [dim, indices] :
         llvm::enumerate(llvm::zip(leftAccess.getIndices(), rightAccess.getIndices()))) {
      if (std::get<0>(indices) != std::get<1>(indices) && shape[dim] != 1) {
        llvm::APInt leftIndex, rightIndex;
        if (!matchPattern(std::get<0>(indices), m_ConstantInt(&leftIndex)) ||
            !matchPattern(std::get<1>(indices), m_ConstantInt(&rightIndex)) ||
            leftIndex != rightIndex) {
          return false;
        }
      }
    }
    equivalentArrayIndices = true;
  }
  auto sameOperand = [this, left, right, equivalentArrayIndices](Value a, Value b) {
    if (a == b || (equivalentArrayIndices && a.getType().isIndex() && b.getType().isIndex())) {
      return success();
    }
    if (!llvm::isa<ArrayType, StructType, pod::PodType>(a.getType()) || !haveSameReadValue(a, b)) {
      return failure();
    }
    // Equal array or POD copies can diverge before either scalar read. Protect each copy from
    // its creation through its use, in addition to the interval between the scalar reads.
    return success(
        !llvm::isa<ArrayType, pod::PodType>(a.getType()) ||
        (hasReadPreservingPath(a.getDefiningOp(), left) &&
         hasReadPreservingPath(b.getDefiningOp(), right))
    );
  };
  if (!OperationEquivalence::isEquivalentTo(
          left, right, sameOperand, nullptr, OperationEquivalence::IgnoreLocations
      )) {
    return false;
  }
  return hasReadPreservingPath(left, right) || hasReadPreservingPath(right, left);
}

namespace {

template <typename Fn>
std::optional<UnreducedInterval>
combineUnreducedIntervals(const ExpressionValue &lhs, const ExpressionValue &rhs, Fn &&fn) {
  if (!lhs.hasUnreducedInterval() || !rhs.hasUnreducedInterval()) {
    return std::nullopt;
  }
  return fn(lhs.getUnreducedInterval(), rhs.getUnreducedInterval());
}

ExpressionValue refineReducedInterval(const ExpressionValue &expr, const Interval &newInterval) {
  ExpressionValue refined = expr.withInterval(newInterval);
  if (expr.getInterval() != newInterval) {
    refined = refined.dropUnreducedInterval();
  }
  return refined;
}

/// Multi-block execute regions can select aggregate sources at distinct exits or block arguments.
bool hasConditionalAggregateYields(Operation *op) {
  if (auto execute = llvm::dyn_cast_if_present<scf::ExecuteRegionOp>(op)) {
    return !llvm::hasSingleElement(execute.getRegion());
  }
  return llvm::isa_and_present<scf::IfOp, scf::IndexSwitchOp>(op);
}

std::optional<UnreducedInterval> getBooleanUnreducedInterval(const Interval &interval) {
  return interval.isBoolean() ? std::optional<UnreducedInterval>(interval.firstUnreduced())
                              : std::nullopt;
}

} // namespace

IntegerAttr IntervalDataFlowAnalysis::getFoldedSelector(Value value) {
  using ConstantLattice = mlir::dataflow::Lattice<mlir::dataflow::ConstantValue>;
  const auto *constant =
      getOrCreateFor<ConstantLattice>(getProgramPointAfter(currentConsumer), value);
  if (constant->getValue().isUninitialized()) {
    return {};
  }
  return llvm::dyn_cast_if_present<IntegerAttr>(constant->getValue().getConstantValue());
}

SmallVector<Value> IntervalDataFlowAnalysis::getSelectedAggregateValues(Value value) {
  return collectSelectedAggregateValues(value, [this](Value cond) {
    return getFoldedSelector(cond);
  });
}

bool IntervalDataFlowAnalysis::canTakeSuccessor(Operation *terminator, unsigned index) {
  return dataflow::canTakeSuccessor(terminator, index, [this](Value selector) {
    return getFoldedSelector(selector);
  });
}

namespace {

/// A fresh allocation yielded from the body needs a result-level summary across iterations.
scf::ForOp getFreshAggregateLoop(Value value) {
  auto loop = value.getDefiningOp<scf::ForOp>();
  if (!loop) {
    return {};
  }
  Value yielded =
      loop.getBody()->getTerminator()->getOperand(llvm::cast<OpResult>(value).getResultNumber());
  Operation *allocation = yielded.getDefiningOp();
  return llvm::isa_and_present<CreateArrayOp, pod::NewPodOp>(allocation) &&
                 loop->isProperAncestor(allocation)
             ? loop
             : scf::ForOp();
}

/// Return the region branch forwarding this aggregate argument or array result.
RegionBranchOpInterface getAggregateForwarder(Value value) {
  auto arg = llvm::dyn_cast<BlockArgument>(value);
  Operation *op = arg ? arg.getOwner()->getParentOp() : value.getDefiningOp();
  if (llvm::isa_and_present<scf::ExecuteRegionOp>(op) &&
      (llvm::isa<ArrayType>(value.getType()) ||
       (arg && llvm::isa<StructType, pod::PodType>(value.getType())))) {
    return llvm::cast<RegionBranchOpInterface>(op);
  }
  if (llvm::isa<ArrayType>(value.getType()) &&
      llvm::isa_and_present<scf::ForOp, scf::WhileOp>(op) && !getFreshAggregateLoop(value)) {
    return llvm::cast<RegionBranchOpInterface>(op);
  }
  return {};
}

bool isDirectSourceRefValue(Value value) {
  if (llvm::isa<BlockArgument>(value)) {
    return true;
  }

  Operation *definingOp = value.getDefiningOp();
  return llvm::isa_and_present<MemberReadOp, ReadArrayOp, polymorphic::ConstReadOp>(definingOp);
}

std::optional<SourceRefLatticeValue>
getIdentitySourceRefState(DataFlowSolver &solver, Value value) {
  if (isDirectSourceRefValue(value)) {
    SourceRefLatticeValue val = SourceRefAnalysis::getValueState(solver, value);
    if (val.isScalar()) {
      return val;
    }
    return std::nullopt;
  }

  auto createArray = llvm::dyn_cast_if_present<CreateArrayOp>(value.getDefiningOp());
  if (!createArray) {
    return std::nullopt;
  }

  SourceRefLatticeValue arrayVal(createArray.getType().getShape());
  for (auto [idx, element] : llvm::enumerate(createArray.getElements())) {
    std::optional<SourceRefLatticeValue> elementVal = getIdentitySourceRefState(solver, element);
    if (!elementVal.has_value()) {
      return std::nullopt;
    }
    (void)arrayVal.getElemFlatIdx(idx).setValue(*elementVal);
  }
  return arrayVal;
}

llvm::EquivalenceClasses<SourceRef>
collectDirectEqualityRefs(DataFlowSolver &solver, FuncDefOp fn) {
  llvm::EquivalenceClasses<SourceRef> eqRefs;
  fn.walk([&](EmitEqualityOp eqOp) {
    Operation *op = eqOp.getOperation();
    if (!dataflow::isOperationLive(solver, op)) {
      return;
    }

    Value lhs = eqOp.getLhs();
    Value rhs = eqOp.getRhs();
    if (!isDirectSourceRefValue(lhs) || !isDirectSourceRefValue(rhs)) {
      return;
    }

    SourceRefLatticeValue lhsState = SourceRefAnalysis::getValueState(solver, lhs);
    SourceRefLatticeValue rhsState = SourceRefAnalysis::getValueState(solver, rhs);
    if (!lhsState.isScalar() || !rhsState.isScalar() || !lhsState.isSingleValue() ||
        !rhsState.isSingleValue()) {
      return;
    }

    const SourceRef &lhsRef = lhsState.getSingleValue();
    const SourceRef &rhsRef = rhsState.getSingleValue();
    if (lhsRef.isConstant() || rhsRef.isConstant()) {
      return;
    }
    eqRefs.unionSets(lhsRef, rhsRef);
  });
  return eqRefs;
}

} // namespace

/* ExpressionValue */

/// Build the inverse relation using a symbol reserved by the calling analysis.
llvm::SMTExprRef createFieldInverseExpr(
    const llvm::SMTSolverRef &solver, const ExpressionValue &val, llvm::SMTExprRef invSym
) {
  const Field &field = val.getField();
  const Interval &iv = val.getInterval();
  if (iv.isDegenerate() && iv.lhs() != field.zero()) {
    DynamicAPInt invVal = field.inv(iv.lhs());
    return solver->mkBitvector(toAPSInt(invVal), field.bitWidth());
  }

  // The definition of an inverse X^-1 is Y s.t. XY % prime = 1.
  // Use the operation's cached symbol for Y and add the XY % prime = 1 constraint.
  llvm::SMTExprRef one = solver->mkBitvector(APSInt::get(1), field.bitWidth());
  llvm::SMTExprRef prime = solver->mkBitvector(toAPSInt(field.prime()), field.bitWidth());
  llvm::SMTExprRef mult = solver->mkBVMul(val.getExpr(), invSym);
  llvm::SMTExprRef mod = solver->mkBVURem(mult, prime);
  llvm::SMTExprRef constraint = solver->mkEqual(mod, one);
  solver->addConstraint(constraint);
  return invSym;
}

bool ExpressionValue::operator==(const ExpressionValue &rhs) const {
  if (expr == nullptr && rhs.expr == nullptr) {
    return i == rhs.i && unreduced == rhs.unreduced;
  }
  if (expr == nullptr || rhs.expr == nullptr) {
    return false;
  }
  return i == rhs.i && unreduced == rhs.unreduced && *expr == *rhs.expr;
}

ExpressionValue
boolToFelt(const llvm::SMTSolverRef &solver, const ExpressionValue &expr, unsigned bitwidth) {
  llvm::SMTExprRef zero = solver->mkBitvector(mlir::APSInt::get(0), bitwidth);
  llvm::SMTExprRef one = solver->mkBitvector(mlir::APSInt::get(1), bitwidth);
  llvm::SMTExprRef boolToFeltConv = solver->mkIte(expr.getExpr(), one, zero);
  return expr.withExpression(boolToFeltConv);
}

ExpressionValue selectValue(
    const llvm::SMTSolverRef &solver, const ExpressionValue &cond, const ExpressionValue &trueVal,
    const ExpressionValue &falseVal
) {
  const Field &f = trueVal.getField();
  const Interval &condInterval = cond.getInterval();
  Interval resultInterval;
  if (condInterval.isEmpty()) {
    resultInterval = Interval::Empty(f);
  } else if (condInterval.isDegenerate() && condInterval.rhs() == f.one()) {
    resultInterval = trueVal.getInterval();
  } else if (condInterval.isDegenerate() && condInterval.rhs() == f.zero()) {
    resultInterval = falseVal.getInterval();
  } else {
    resultInterval = trueVal.getInterval().join(falseVal.getInterval());
  }
  llvm::SMTExprRef resultExpr =
      solver->mkIte(cond.getExpr(), trueVal.getExpr(), falseVal.getExpr());
  std::optional<UnreducedInterval> resultUnreduced;
  if (condInterval.isEmpty()) {
    resultUnreduced = resultInterval.firstUnreduced();
  } else if (condInterval.isDegenerate() && condInterval.rhs() == f.one()) {
    resultUnreduced = trueVal.getOptionalUnreducedInterval();
  } else if (condInterval.isDegenerate() && condInterval.rhs() == f.zero()) {
    resultUnreduced = falseVal.getOptionalUnreducedInterval();
  } else {
    resultUnreduced = mergeUnreducedIntervals(
        trueVal.getOptionalUnreducedInterval(), falseVal.getOptionalUnreducedInterval()
    );
  }
  return ExpressionValue(resultExpr, resultInterval, std::move(resultUnreduced));
}

ExpressionValue intersection(
    const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs
) {
  Interval res = lhs.i.intersect(rhs.i);
  const auto *exprEq = solver->mkEqual(lhs.expr, rhs.expr);
  return ExpressionValue(exprEq, res);
}

ExpressionValue
add(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs) {
  ExpressionValue res;
  res.i = lhs.i + rhs.i;
  res.expr = solver->mkBVAdd(lhs.expr, rhs.expr);
  res = res.withOptionalUnreducedInterval(combineUnreducedIntervals(lhs, rhs, std::plus {}));
  return res;
}

ExpressionValue
sub(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs) {
  ExpressionValue res;
  res.i = lhs.i - rhs.i;
  res.expr = solver->mkBVSub(lhs.expr, rhs.expr);
  res = res.withOptionalUnreducedInterval(combineUnreducedIntervals(lhs, rhs, std::minus {}));
  return res;
}

ExpressionValue
mul(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs) {
  ExpressionValue res;
  res.i = lhs.i * rhs.i;
  res.expr = solver->mkBVMul(lhs.expr, rhs.expr);
  res = res.withOptionalUnreducedInterval(combineUnreducedIntervals(lhs, rhs, std::multiplies {}));
  return res;
}

ExpressionValue
div(const llvm::SMTSolverRef &solver, Operation *op, const ExpressionValue &lhs,
    const ExpressionValue &rhs, llvm::SMTExprRef inverseSymbol) {
  ExpressionValue res;
  auto divRes = feltDiv(lhs.i, rhs.i);
  if (failed(divRes)) {
    const Field &field = lhs.getField();
    const Interval &rhsInterval = rhs.getInterval();
    Interval zero = Interval::Degenerate(field, field.zero());
    if (!rhsInterval.isDegenerate()) {
      if (rhsInterval.intersect(zero).isNotEmpty()) {
        op->emitWarning(
              "non-degenerate felt.div divisors are not tracked precisely, and the divisor may "
              "contain zero. Range of division result will be treated as unbounded."
        )
            .report();
      } else {
        op->emitWarning(
              "non-degenerate felt.div divisors are not tracked precisely because precise field "
              "division over intervals would require enumerating divisor inverses. Range of "
              "division result will be treated as unbounded."
        )
            .report();
      }
    } else {
      op->emitWarning(
            "divisor is zero, leading to a divide-by-zero error. Range of division result will "
            "be treated as unbounded."
      )
          .report();
    }
    res.i = Interval::Entire(lhs.getField());
  } else {
    res.i = *divRes;
  }
  llvm::SMTExprRef invExpr = createFieldInverseExpr(solver, rhs, inverseSymbol);
  res.expr = solver->mkBVMul(lhs.expr, invExpr);
  return res;
}

ExpressionValue uintDiv(
    const llvm::SMTSolverRef &solver, Operation *op, const ExpressionValue &lhs,
    const ExpressionValue &rhs
) {
  ExpressionValue res;
  auto divRes = unsignedIntDiv(lhs.i, rhs.i);
  if (failed(divRes)) {
    op->emitWarning(
          "divisor is not restricted to non-zero values, leading to potential divide-by-zero error."
          " Range of division result will be treated as unbounded."
    )
        .report();
    res.i = Interval::Entire(lhs.getField());
  } else {
    res.i = *divRes;
  }
  res.expr = solver->mkBVUDiv(lhs.expr, rhs.expr);
  return res;
}

ExpressionValue sintDiv(
    const llvm::SMTSolverRef &solver, Operation *op, const ExpressionValue &lhs,
    const ExpressionValue &rhs
) {
  ExpressionValue res;
  auto divRes = signedIntDiv(lhs.i, rhs.i);
  if (failed(divRes)) {
    op->emitWarning(
          "divisor is not restricted to non-zero values, leading to potential divide-by-zero error."
          " Range of division result will be treated as unbounded."
    )
        .report();
    res.i = Interval::Entire(lhs.getField());
  } else {
    res.i = *divRes;
  }
  res.expr = solver->mkBVSDiv(lhs.expr, rhs.expr);
  return res;
}

ExpressionValue
mod(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs) {
  ExpressionValue res;
  res.i = lhs.i % rhs.i;
  res.expr = solver->mkBVURem(lhs.expr, rhs.expr);
  return res;
}

ExpressionValue
sintMod(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs) {
  return ExpressionValue(
      solver->mkBVSRem(lhs.getExpr(), rhs.getExpr()),
      signedMod(lhs.getInterval(), rhs.getInterval())
  );
}

ExpressionValue
bitAnd(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs) {
  ExpressionValue res;
  res.i = lhs.i & rhs.i;
  res.expr = solver->mkBVAnd(lhs.expr, rhs.expr);
  return res;
}

ExpressionValue
bitOr(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs) {
  ExpressionValue res;
  res.i = lhs.i | rhs.i;
  res.expr = solver->mkBVOr(lhs.expr, rhs.expr);
  return res;
}

ExpressionValue
bitXor(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs) {
  if (lhs.isBoolSort(solver) && rhs.isBoolSort(solver)) {
    return boolXor(solver, lhs, rhs);
  }

  ExpressionValue res;
  res.i = lhs.i ^ rhs.i;
  res.expr = solver->mkBVXor(lhs.expr, rhs.expr);
  return res;
}

ExpressionValue shiftLeft(
    const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs
) {
  ExpressionValue res;
  res.i = lhs.i << rhs.i;
  res.expr = solver->mkBVShl(lhs.expr, rhs.expr);
  return res;
}

ExpressionValue shiftRight(
    const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs
) {
  ExpressionValue res;
  res.i = lhs.i >> rhs.i;
  res.expr = solver->mkBVLshr(lhs.expr, rhs.expr);
  return res;
}

ExpressionValue
cmp(const llvm::SMTSolverRef &solver, CmpOp op, const ExpressionValue &lhs,
    const ExpressionValue &rhs) {
  ExpressionValue res;
  const Field &f = lhs.getField();
  // Default result is any boolean output for when we are unsure about the comparison result.
  res.i = Interval::Boolean(f);
  switch (op.getPredicate()) {
  case FeltCmpPredicate::EQ:
    res.expr = solver->mkEqual(lhs.expr, rhs.expr);
    if (lhs.i.isDegenerate() && rhs.i.isDegenerate()) {
      res.i = lhs.i == rhs.i ? Interval::True(f) : Interval::False(f);
    } else if (lhs.i.intersect(rhs.i).isEmpty()) {
      res.i = Interval::False(f);
    }
    break;
  case FeltCmpPredicate::NE:
    res.expr = solver->mkNot(solver->mkEqual(lhs.expr, rhs.expr));
    if (lhs.i.isDegenerate() && rhs.i.isDegenerate()) {
      res.i = lhs.i != rhs.i ? Interval::True(f) : Interval::False(f);
    } else if (lhs.i.intersect(rhs.i).isEmpty()) {
      res.i = Interval::True(f);
    }
    break;
  case FeltCmpPredicate::LT:
    res.expr = solver->mkBVUlt(lhs.expr, rhs.expr);
    if (lhs.i.toUnreduced().computeGEPart(rhs.i.toUnreduced()).reduce(f).isEmpty()) {
      res.i = Interval::True(f);
    }
    if (lhs.i.toUnreduced().computeLTPart(rhs.i.toUnreduced()).reduce(f).isEmpty()) {
      res.i = Interval::False(f);
    }
    break;
  case FeltCmpPredicate::LE:
    res.expr = solver->mkBVUle(lhs.expr, rhs.expr);
    if (lhs.i.toUnreduced().computeGTPart(rhs.i.toUnreduced()).reduce(f).isEmpty()) {
      res.i = Interval::True(f);
    }
    if (lhs.i.toUnreduced().computeLEPart(rhs.i.toUnreduced()).reduce(f).isEmpty()) {
      res.i = Interval::False(f);
    }
    break;
  case FeltCmpPredicate::GT:
    res.expr = solver->mkBVUgt(lhs.expr, rhs.expr);
    if (lhs.i.toUnreduced().computeLEPart(rhs.i.toUnreduced()).reduce(f).isEmpty()) {
      res.i = Interval::True(f);
    }
    if (lhs.i.toUnreduced().computeGTPart(rhs.i.toUnreduced()).reduce(f).isEmpty()) {
      res.i = Interval::False(f);
    }
    break;
  case FeltCmpPredicate::GE:
    res.expr = solver->mkBVUge(lhs.expr, rhs.expr);
    if (lhs.i.toUnreduced().computeLTPart(rhs.i.toUnreduced()).reduce(f).isEmpty()) {
      res.i = Interval::True(f);
    }
    if (lhs.i.toUnreduced().computeGEPart(rhs.i.toUnreduced()).reduce(f).isEmpty()) {
      res.i = Interval::False(f);
    }
    break;
  }
  res = res.withOptionalUnreducedInterval(getBooleanUnreducedInterval(res.i));
  return res;
}

ExpressionValue
boolAnd(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs) {
  ExpressionValue res;
  res.i = boolAnd(lhs.i, rhs.i);
  res.expr = solver->mkAnd(lhs.expr, rhs.expr);
  res = res.withOptionalUnreducedInterval(getBooleanUnreducedInterval(res.i));
  return res;
}

ExpressionValue
boolOr(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs) {
  ExpressionValue res;
  res.i = boolOr(lhs.i, rhs.i);
  res.expr = solver->mkOr(lhs.expr, rhs.expr);
  res = res.withOptionalUnreducedInterval(getBooleanUnreducedInterval(res.i));
  return res;
}

ExpressionValue
boolXor(const llvm::SMTSolverRef &solver, const ExpressionValue &lhs, const ExpressionValue &rhs) {
  ExpressionValue res;
  res.i = boolXor(lhs.i, rhs.i);
  // There's no Xor, so we do (L || R) && !(L && R)
  res.expr = solver->mkAnd(
      solver->mkOr(lhs.expr, rhs.expr), solver->mkNot(solver->mkAnd(lhs.expr, rhs.expr))
  );
  res = res.withOptionalUnreducedInterval(getBooleanUnreducedInterval(res.i));
  return res;
}

ExpressionValue neg(const llvm::SMTSolverRef &solver, const ExpressionValue &val) {
  ExpressionValue res;
  res.i = -val.i;
  res.expr = solver->mkBVNeg(val.expr);
  if (val.hasUnreducedInterval()) {
    res = res.withOptionalUnreducedInterval(-val.getUnreducedInterval());
  }
  return res;
}

ExpressionValue notOp(const llvm::SMTSolverRef &solver, const ExpressionValue &val) {
  ExpressionValue res;
  res.i = ~val.i;
  res.expr = solver->mkBVNot(val.expr);
  return res;
}

ExpressionValue boolNot(const llvm::SMTSolverRef &solver, const ExpressionValue &val) {
  ExpressionValue res;
  res.i = boolNot(val.i);
  res.expr = solver->mkNot(val.expr);
  res = res.withOptionalUnreducedInterval(getBooleanUnreducedInterval(res.i));
  return res;
}

ExpressionValue fallbackUnaryOp(
    const llvm::SMTSolverRef &solver, Operation *op, const ExpressionValue &val,
    llvm::SMTExprRef inverseSymbol
) {
  const Field &field = val.getField();
  ExpressionValue res;
  res.i = Interval::Entire(field);
  res.expr = TypeSwitch<Operation *, llvm::SMTExprRef>(op)
                 .Case<InvFeltOp>([&](auto) {
    return createFieldInverseExpr(solver, val, inverseSymbol);
  }).Default([](Operation *unsupported) {
    llvm::report_fatal_error(
        "no fallback provided for " + mlir::Twine(unsupported->getName().getStringRef())
    );
    return nullptr;
  });

  if (llvm::isa<InvFeltOp>(op)) {
    // We have the inverse's unreduced range to be [0, p-1] because for any integer z we can always
    // choose a conical element x \in [0, p-1] such that 1) (z * x) %p = 0 if z = 0, 2) (z * x) % p
    // = 1
    res = res.withOptionalUnreducedInterval(UnreducedInterval(field.zero(), field.maxVal()));
  }

  return res;
}

void ExpressionValue::print(mlir::raw_ostream &os) const {
  if (expr) {
    expr->print(os);
  } else {
    os << "<null expression>";
  }

  os << " ( interval: " << i << " )";
  if (unreduced.has_value()) {
    os << " ( unreduced: " << *unreduced << " )";
  }
}

/* IntervalAnalysisLattice */

ChangeResult IntervalAnalysisLattice::join(const AbstractSparseLattice & /*other*/) {
  // The update logic is handled in visitOperation; we don't support a generic
  // join operation, as it may override valid intervals.
  return ChangeResult::NoChange;
}

ChangeResult IntervalAnalysisLattice::meet(const AbstractSparseLattice & /*other*/) {
  // The update logic is handled in visitOperation; we don't support a generic
  // meet operation, as it may override valid intervals.
  return ChangeResult::NoChange;
}

void IntervalAnalysisLattice::print(mlir::raw_ostream &os) const {
  os << "IntervalAnalysisLattice { " << val << " }";
}

ChangeResult IntervalAnalysisLattice::setValue(const LatticeValue &newVal) {
  if (val == newVal) {
    return ChangeResult::NoChange;
  }
  if (readRefinements && readRefinements->readers.contains(this)) {
    readRefinements->interval.reset();
    readRefinements->expression = nullptr;
  }
  val = newVal;
  return ChangeResult::Change;
}

ChangeResult IntervalAnalysisLattice::setValue(const ExpressionValue &e) {
  LatticeValue newVal(e);
  return setValue(newVal);
}

ChangeResult IntervalAnalysisLattice::addSolverConstraint(const ExpressionValue &e) {
  if (assertedConditions) {
    assertedConditions->independent.insert(e);
  }
  return constraints.insert(e) ? ChangeResult::Change : ChangeResult::NoChange;
}

void IntervalAnalysisLattice::setAssertedCondition(
    const ExpressionValue &condition, Operation *site
) {
  if (!assertedConditions) {
    assertedConditions = std::make_unique<AssertedConditions>();
    assertedConditions->independent.insert(constraints.begin(), constraints.end());
  }
  auto &[bySite, independent] = *assertedConditions;
  auto [it, inserted] = bySite.try_emplace(site, condition);
  if (!inserted) {
    if (it->second == condition) {
      return;
    }
    ExpressionValue old = std::exchange(it->second, condition);
    if (!independent.contains(old) &&
        llvm::none_of(bySite, [&](const auto &entry) { return entry.second == old; })) {
      constraints.remove(old);
    }
  }
  constraints.insert(condition);
}

/* IntervalDataFlowAnalysis */

IntervalDataFlowAnalysis::IntervalDataFlowAnalysis(
    mlir::DataFlowSolver &dataflowSolver, llvm::SMTSolverRef smt, const Field &f,
    bool propInputConstraints, bool shouldTrackUnreducedIntervals
)
    : Base::SparseForwardDataFlowAnalysis(dataflowSolver), _dataflowSolver(dataflowSolver),
      smtSolver(std::move(smt)), symbolNamespace(allocateSymbolNamespace(smtSolver)), field(f),
      propagateInputConstraints(propInputConstraints),
      trackUnreducedIntervals(shouldTrackUnreducedIntervals) {}

SourceRefSet IntervalDataFlowAnalysis::getForwardedAggregateRoots(
    Value aggregate, bool observeResult, SourceRefSet *mergedResults
) {
  // Region exits and CFG block arguments forward the aggregate allocation. The shaped
  // SourceRef lattice can instead contain only the dependencies of its initial elements.
  SourceRefSet roots;
  if (!resolvingForwardedAggregates.insert(aggregate).second) {
    return roots;
  }
  auto cleanup = llvm::scope_exit([&] { resolvingForwardedAggregates.erase(aggregate); });
  walkSlice(aggregate, [&](Value value) {
    if (value.getDefiningOp<arith::SelectOp>()) {
      return WalkContinuation::advanceTo(getSelectedAggregateValues(value));
    }
    if (auto result = llvm::dyn_cast<OpResult>(value);
        result &&
        llvm::isa<scf::ExecuteRegionOp, scf::IfOp, scf::IndexSwitchOp>(result.getOwner())) {
      if (llvm::isa<ArrayType>(value.getType()) &&
          hasConditionalAggregateYields(result.getOwner())) {
        // Reads observe the merged array. Forwarded writes also reach the live backings.
        if (observeResult) {
          roots.insert(SourceRef(result));
          return WalkContinuation::skip();
        }
        if (mergedResults) {
          mergedResults->insert(SourceRef(result));
        }
      }
      SmallVector<Value> incoming;
      for (Region &region : result.getOwner()->getRegions()) {
        for (Block &block : region) {
          auto yield = llvm::dyn_cast<scf::YieldOp>(block.getTerminator());
          if (yield && dataflow::isOperationLive(_dataflowSolver, yield)) {
            incoming.push_back(yield.getOperand(result.getResultNumber()));
          }
        }
      }
      return WalkContinuation::advanceTo(incoming);
    }
    if (auto arg = llvm::dyn_cast<BlockArgument>(value);
        arg && llvm::isa<scf::ExecuteRegionOp>(arg.getOwner()->getParentOp())) {
      // A shared exit forwards operands only along executable incoming edges.
      Block *block = arg.getOwner();
      SmallVector<Value> incoming;
      for (auto pred = block->pred_begin(); pred != block->pred_end(); ++pred) {
        auto *edge =
            _dataflowSolver.getLatticeAnchor<mlir::dataflow::CFGEdge>(std::make_pair(*pred, block));
        Operation *terminator = (*pred)->getTerminator();
        const auto *executable =
            getOrCreateFor<mlir::dataflow::Executable>(getProgramPointAfter(currentConsumer), edge);
        if (!executable->isLive() || !canTakeSuccessor(terminator, pred.getSuccessorIndex())) {
          continue;
        }
        auto branch = llvm::dyn_cast<BranchOpInterface>(terminator);
        Value operand =
            branch ? branch.getSuccessorOperands(pred.getSuccessorIndex())[arg.getArgNumber()]
                   : Value();
        if (!operand) {
          roots.insert(SourceRef(arg));
          continue;
        }
        incoming.push_back(operand);
      }
      return WalkContinuation::advanceTo(incoming);
    }
    if (auto forwarder = getAggregateForwarder(value)) {
      auto arg = llvm::dyn_cast<BlockArgument>(value);
      // The forwarded operands exclude the for induction variable. A while condition can
      // also forward different operands to the body and result than its backedge carries.
      RegionSuccessor successor =
          arg ? RegionSuccessor(arg.getParentRegion()) : RegionSuccessor(forwarder.getOperation());
      ValueRange inputs = forwarder.getSuccessorInputs(successor);
      auto index = llvm::find(inputs, value) - inputs.begin();
      SmallVector<RegionBranchPoint> predecessors;
      forwarder.getPredecessors(successor, predecessors);
      SmallVector<Value> incoming;
      for (RegionBranchPoint predecessor : predecessors) {
        if (predecessor.isParent()) {
          incoming.push_back(forwarder.getEntrySuccessorOperands(successor)[index]);
        } else if (
            auto term = predecessor.getTerminatorPredecessorOrNull();
            dataflow::isOperationLive(_dataflowSolver, term)
        ) {
          incoming.push_back(term.getSuccessorOperands(successor)[index]);
        }
      }
      return WalkContinuation::advanceTo(incoming);
    }
    for (const SourceRef &root : getAggregateRoots(value, observeResult).first) {
      roots.insert(root);
    }
    return WalkContinuation::skip();
  });
  return roots;
}

SourceRefLatticeValue IntervalDataFlowAnalysis::getSourceRefState(Value val, bool observeResult) {
  if (llvm::isa<ArrayType, StructType, pod::PodType>(val.getType()) &&
      hasConditionalAggregateYields(val.getDefiningOp())) {
    if (llvm::isa<StructType>(val.getType())) {
      // Preserve a concrete handle's identity for constraints, using the same live incoming
      // operands as aggregate reads and writes.
      auto roots = getForwardedAggregateRoots(val, observeResult);
      if (roots.size() == 1 && !hasRangedSelection(*roots.begin())) {
        return SourceRefLatticeValue(std::move(roots));
      }
    }
    // Conditional aggregate intervals belong to the merged result, even when SourceRef
    // analysis has only propagated one branch's storage identity so far.
    return SourceRefLatticeValue(SourceRef(llvm::cast<OpResult>(val)));
  }
  if (getAggregateForwarder(val)) {
    return SourceRefLatticeValue(getForwardedAggregateRoots(val, observeResult));
  }
  // Components copy handles, so constraints must retain their original storage identity.
  if (llvm::isa<StructType>(val.getType())) {
    auto aliases = SourceRefAnalysis::getDependencyState(_dataflowSolver, val);
    if (aliases.isSingleValue()) {
      return aliases;
    }
    // An ambiguous read still needs its materialized selection, rather than a dependency set.
  }
  Operation *definition = val.getDefiningOp();
  if (auto loop = getFreshAggregateLoop(val)) {
    auto result = llvm::cast<OpResult>(val);
    Value init = loop.getInitArgs()[result.getResultNumber()];
    auto trips = loop.getStaticTripCount();
    if (trips && trips->isZero()) {
      return getSourceRefState(init, observeResult);
    }
    SourceRefLatticeValue roots {SourceRef(result)};
    if (!observeResult) {
      // Stores can reach the fresh allocation, or the original allocation if the loop is skipped.
      auto fresh = loop.getBody()->getTerminator()->getOperand(result.getResultNumber());
      (void)roots.insert(SourceRef(llvm::cast<OpResult>(fresh)));
      if (!trips) {
        for (const SourceRef &alias : getAggregateRoots(init).first) {
          (void)roots.insert(alias);
        }
      }
    }
    return roots;
  }
  if (definition && isReadOp(definition) && llvm::isa<ArrayType, pod::PodType>(val.getType())) {
    // Mutable reads own a copy of the selected storage. Scalar reads below must use
    // that copy's root, while component reads retain their captured handle identity.
    return SourceRefAnalysis::getValueState(_dataflowSolver, val);
  }
  if (llvm::isa_and_present<CreateArrayOp, pod::NewPodOp>(definition)) {
    // Interval writes live at this result root; dependency sets describe initializer inputs.
    return SourceRefLatticeValue(SourceRef(llvm::cast<OpResult>(val)));
  }
  // Scalar and aggregate reads must use the same materialized roots as their writes.
  if (auto readPod = llvm::dyn_cast_if_present<pod::ReadPodOp>(definition)) {
    SourceRefLatticeValue pods;
    for (Value pod : getSelectedAggregateValues(readPod.getPodRef())) {
      (void)pods.update(
          SourceRefLatticeValue(getAggregateRoots(pod, /*observeResult=*/true).first)
      );
    }
    auto refs = pods.referencePodRecord(readPod.getRecordNameAttr());
    ensure(succeeded(refs), "could not resolve pod read");
    return refs->first;
  }
  if (auto readArray = llvm::dyn_cast_if_present<ArrayAccessOpInterface>(definition);
      readArray && readArray.isRead()) {
    auto refs =
        getSourceRefState(readArray.getArrRef(), true).extract(getArrayAccessIndices(readArray));
    ensure(succeeded(refs), "could not resolve array read");
    return refs->first;
  }
  if (auto readMember = llvm::dyn_cast_if_present<MemberReadOp>(definition)) {
    auto member = readMember.getMemberDefOp(tables);
    ensure(succeeded(member), "could not resolve member definition");
    auto refs = getSourceRefState(readMember.getComponent()).referenceMember(*member);
    ensure(succeeded(refs), "could not resolve member read");
    return refs->first;
  }
  return SourceRefAnalysis::getValueState(_dataflowSolver, val);
}

SourceRef::Path
IntervalDataFlowAnalysis::getArrayAccessIndices(ArrayAccessOpInterface arrayAccessOp) {
  return getProvenArrayAccessIndices(arrayAccessOp, [this](Value value) {
    return getOrCreateFor<ConstantValueLattice>(getProgramPointAfter(currentConsumer), value);
  }, [&](Operation *call) {
    return getOrCreateFor<mlir::dataflow::PredecessorState>(
        getProgramPointAfter(currentConsumer), getProgramPointAfter(call)
    );
  }, &field.get());
}

mlir::FailureOr<SourceRef>
IntervalDataFlowAnalysis::getArrayAccessRef(ArrayAccessOpInterface arrayAccessOp) {
  SourceRef::Path indices = getArrayAccessIndices(arrayAccessOp);
  Value arrayVal = arrayAccessOp.getArrRef();
  if (auto blockArg = llvm::dyn_cast<BlockArgument>(arrayVal)) {
    return SourceRef(blockArg, std::move(indices));
  }
  if (auto result = llvm::dyn_cast<OpResult>(arrayVal)) {
    return SourceRef(result, std::move(indices));
  }
  return failure();
}

Interval IntervalDataFlowAnalysis::getRefInterval(const SourceRef &ref) {
  if (auto it = writeResults.find(ref); it != writeResults.end()) {
    return it->second.getInterval();
  }

  if (ref.isConstantInt()) {
    auto constVal = ref.getConstantValue(field.get());
    if (succeeded(constVal)) {
      return Interval::Degenerate(field.get(), *constVal);
    }
  }

  if (ref.isRooted() && ref.getPath().empty()) {
    auto rootVal = ref.getRoot();
    if (succeeded(rootVal) && !llvm::isa<ArrayType, StructType, pod::PodType>(rootVal->getType())) {
      const ExpressionValue &rootExpr = getLatticeElement(*rootVal)->getValue().getScalarValue();
      if (rootExpr.getExpr() != nullptr) {
        return rootExpr.getInterval();
      }
    }
  }

  return getDefaultIntervalForType(ref.getType());
}

std::optional<UnreducedInterval>
IntervalDataFlowAnalysis::getDefaultUnreducedIntervalForType(mlir::Type ty) const {
  if (!trackUnreducedIntervals) {
    return std::nullopt;
  }
  if (isBooleanType(ty)) {
    return UnreducedInterval(0, 1);
  }
  return UnreducedInterval(field.get().zero(), field.get().maxVal());
}

std::optional<UnreducedInterval>
IntervalDataFlowAnalysis::getRefUnreducedInterval(const SourceRef &ref) {
  if (!trackUnreducedIntervals) {
    return std::nullopt;
  }

  if (auto it = writeResults.find(ref); it != writeResults.end()) {
    return it->second.getOptionalUnreducedInterval();
  }

  if (ref.isConstantInt()) {
    auto constVal = ref.getConstantValue(field.get());
    if (succeeded(constVal)) {
      return UnreducedInterval(*constVal, *constVal);
    }
  }

  if (ref.isRooted() && ref.getPath().empty()) {
    auto rootVal = ref.getRoot();
    if (succeeded(rootVal) && !llvm::isa<ArrayType, StructType, pod::PodType>(rootVal->getType())) {
      const ExpressionValue &rootExpr = getLatticeElement(*rootVal)->getValue().getScalarValue();
      if (rootExpr.hasUnreducedInterval()) {
        return rootExpr.getUnreducedInterval();
      }
    }
  }

  return getRefInterval(ref).firstUnreduced();
}

SmallVector<SmallVector<Value, 1>> IntervalDataFlowAnalysis::collectSelectedMemberReads(
    MemberReadOp read, ReadArrayOp selection, CreateArrayOp array
) {
  Block *block = read->getBlock();
  // A read's lattice can include a restriction imposed by a conditional user elsewhere
  // in the function. Only use these facts where constraints execute unconditionally.
  if (!llvm::isa<FuncDefOp>(block->getParentOp()) || !llvm::hasSingleElement(*block->getParent()) ||
      llvm::any_of(*block, [](Operation &op) { return op.getNumRegions() != 0; }) ||
      !hasReadPreservingPath(array, selection)) {
    return {};
  }

  SmallVector<SmallVector<Value, 1>> sources;
  for (Value element : array.getElements()) {
    auto &observations = sources.emplace_back();
    for (Operation *user : element.getUsers()) {
      auto prior = llvm::dyn_cast<MemberReadOp>(user);
      if (prior && !prior.getTableOffsetAttr() &&
          prior.getMemberNameAttr() == read.getMemberNameAttr() &&
          hasReadPreservingPath(prior, read)) {
        observations.push_back(prior.getResult());
      }
    }
    // An unobserved alternative leaves only the ordinary storage bound.
    if (observations.empty()) {
      return {};
    }
  }
  return sources;
}

ExpressionValue
IntervalDataFlowAnalysis::refineSelectedMember(MemberReadOp read, ExpressionValue stored) {
  auto selection = read.getComponent().getDefiningOp<ReadArrayOp>();
  auto array = selection ? selection.getArrRef().getDefiningOp<CreateArrayOp>() : nullptr;
  if (!array || array.getElements().empty() || read.getTableOffsetAttr()) {
    return stored;
  }
  auto [it, inserted] = selectedMemberReads.try_emplace(read.getResult());
  if (inserted) {
    it->second = collectSelectedMemberReads(read, selection, array);
  }
  if (it->second.empty()) {
    return stored;
  }
  Interval alternatives = Interval::Empty(field.get());
  for (const auto &observations : it->second) {
    Interval candidate = Interval::Entire(field.get());
    for (Value prior : observations) {
      const auto &expr =
          getLatticeElementFor(getProgramPointAfter(read), prior)->getValue().getScalarValue();
      if (expr.getExpr()) {
        candidate = candidate.intersect(expr.getInterval());
      }
    }
    alternatives = alternatives.join(candidate);
  }
  return refineReducedInterval(stored, stored.getInterval().intersect(alternatives));
}

ExpressionValue IntervalDataFlowAnalysis::getRefValue(const SourceRef &ref, Value val) {
  Operation *definition = val.getDefiningOp();
  const bool storageRead = definition && isReadOp(definition);
  if (storageRead) {
    auto [it, inserted] = storageReaders.try_emplace(ref);
    it->second.insert(definition);
    if (inserted) {
      auto &group = storageReaderGroups[getStorageGroupKey(ref)];
      group.all.push_back(ref);
      if (hasRangedSelection(ref)) {
        group.ranged.push_back(ref);
      }
    }
  }
  const auto *selectionSymbol = getOrCreateSymbol(val);
  // A scalar read of a private POD copy observes a definite overwrite of its initial field.
  Operation *copy = nullptr;
  if (auto read = llvm::dyn_cast_if_present<pod::ReadPodOp>(definition)) {
    auto pods = getSelectedAggregateValues(read.getPodRef());
    if (pods.size() == 1) {
      copy = pods.front().getDefiningOp();
    }
  }
  const bool observeCopy = copy && isReadOp(copy);
  std::optional<SourceRef> copiedUnwrittenField;
  if (auto arrayRead = llvm::dyn_cast_if_present<ArrayAccessOpInterface>(copy)) {
    // Only a singleton selection identifies the source of an unwritten field.
    auto selection = getArrayAccessRef(arrayRead);
    if (succeeded(selection) && !hasNonSingletonRange(*selection) &&
        isFreshStorage(arrayRead.getArrRef()) && !writeResults.contains(ref)) {
      copiedUnwrittenField = selection->withSuffix(ref.getPath());
    }
  }
  auto stored = getRefValue(ref, selectionSymbol, storageRead ? definition : nullptr, observeCopy);
  // Unwritten fields have no published value. A concrete read of the same source cell
  // can still share its symbol across independent copies when neither copy was changed.
  if (copiedUnwrittenField && stored.getExpr() == getOrCreateSymbol(ref)) {
    return stored.withExpression(getOrCreateConcreteReadSymbol(val, *copiedUnwrittenField));
  }
  if (storageRead && stored.getExpr() == selectionSymbol && !ref.getPath().empty() &&
      !hasRangedSelection(ref)) {
    // A later exact write leaves earlier reads on the selection-symbol fallback.
    return stored.withExpression(getOrCreateConcreteReadSymbol(val, ref));
  }
  return stored;
}

ExpressionValue IntervalDataFlowAnalysis::getRefValue(
    const SourceRef &ref, llvm::SMTExprRef selectionSymbol, Operation *readSite, bool snapshot,
    bool *mayBeUnwritten
) {
  auto value = getStoredRefValue(ref, selectionSymbol, readSite, snapshot, mayBeUnwritten);
  if (value) {
    return *value;
  }
  auto unwritten = getUnwrittenValue(ref);
  return hasRangedSelection(ref) ? unwritten.withExpression(selectionSymbol) : unwritten;
}

std::optional<ExpressionValue> IntervalDataFlowAnalysis::getStoredRefValue(
    const SourceRef &ref, llvm::SMTExprRef selectionSymbol, Operation *readSite, bool snapshot,
    bool *mayBeUnwritten, Operation *excludedWriter
) {
  const bool rangedSelection = hasRangedSelection(ref);
  llvm::ArrayRef<SourceRef> candidates;
  if (auto it = writeGroups.find(getStorageGroupKey(ref)); it != writeGroups.end()) {
    candidates = rangedSelection ? it->second.all : it->second.ranged;
  }
  llvm::DenseMap<SourceRef, ExpressionValue> observedWrites;
  if (snapshot) {
    auto observe = [&](const SourceRef &written) {
      if (!written.hasOverlappingPrefix(ref)) {
        return;
      }
      const auto &contributions = writeContributions.at(written);
      std::optional<ExpressionValue> combined;
      bool allWritesMayBeSkipped = true;
      for (const auto &[writer, contribution] : contributions) {
        auto order = getSnapshotWriteOrder(writer, readSite, written);
        if ((excludedWriter && writer == excludedWriter) || order == SnapshotWriteOrder::After) {
          continue;
        }
        // A guaranteed intervening write replaces an earlier initialization for this
        // snapshot, including unknown fields copied from an argument. Keep the global
        // summary flow-insensitive for readers that do not request an observation point.
        const bool overwritten = writer && llvm::any_of(contributions, [&](const auto &next) {
          Operation *nextWriter = next.first;
          return nextWriter && nextWriter != excludedWriter && !next.second.mayBeSkipped &&
                 isGuaranteedBefore(writer, nextWriter, dominance) &&
                 isGuaranteedBefore(nextWriter, readSite, dominance);
        });
        if (overwritten) {
          continue;
        }
        allWritesMayBeSkipped &=
            contribution.mayBeSkipped || order == SnapshotWriteOrder::MayBeAbsent;
        combined = combined ? joinStoredValues(written, *combined, contribution.value)
                            : contribution.value;
      }
      if (!combined) {
        return;
      }
      if (allWritesMayBeSkipped && mayBeUnwritten &&
          written.getPath().size() == ref.getPath().size()) {
        *mayBeUnwritten = true;
      } else if (allWritesMayBeSkipped) {
        combined = joinStoredValues(
            written, *combined,
            ExpressionValue(
                getOrCreateSymbol(written), getDefaultIntervalForType(written.getType()),
                getDefaultUnreducedIntervalForType(written.getType())
            )
        );
      }
      observedWrites.try_emplace(written, *combined);
    };
    if (!rangedSelection && writeResults.contains(ref)) {
      observe(ref);
    }
    for (const SourceRef &written : candidates) {
      observe(written);
    }
  }
  const auto &visibleWrites = snapshot ? observedWrites : writeResults;
  Value readPod;
  if (auto read = llvm::dyn_cast_if_present<pod::ReadPodOp>(readSite); read && !rangedSelection) {
    // A select forwards a particular POD copy only when every live operand names it.
    auto pods = getSelectedAggregateValues(read.getPodRef());
    readPod = pods.size() == 1 ? pods.front() : read.getPodRef();
  }
  auto getStoredValue = [&](const SourceRef &writtenRef,
                            const ExpressionValue &writtenVal) -> std::optional<ExpressionValue> {
    const auto &contributions = writeContributions.at(writtenRef);
    if (snapshot) {
      return writtenVal;
    }
    if (mayBeUnwritten &&
        llvm::all_of(contributions, [](const auto &entry) { return entry.second.mayBeSkipped; })) {
      // Keep the unwritten alternative separate when publishing the backing allocation's
      // actual writes at a loop or conditional result.
      *mayBeUnwritten = true;
      std::optional<ExpressionValue> actual;
      for (const auto &[writer, contribution] : contributions) {
        actual =
            actual ? joinStoredValues(writtenRef, *actual, contribution.value) : contribution.value;
      }
      return actual;
    }
    if (readSite &&
        llvm::any_of(contributions, [](const auto &entry) { return !entry.second.mayBeSkipped; }) &&
        llvm::none_of(contributions, [&](const auto &entry) {
      if (entry.second.mayBeSkipped) {
        return false;
      }
      // A store into one POD copy cannot initialize a scalar field on another copy
      // of the same concrete selection, even if they share a backing SourceRef.
      if (readPod) {
        auto write = llvm::dyn_cast_if_present<pod::WritePodOp>(entry.first);
        if (write && write.getPodRef() != readPod && write.getPodRef().getDefiningOp() &&
            isReadOp(write.getPodRef().getDefiningOp())) {
          return false;
        }
      }
      return entry.first && isGuaranteedBefore(entry.first, readSite, dominance);
    })) {
      if (mayBeUnwritten) {
        *mayBeUnwritten = true;
        return writtenVal;
      }
      return ExpressionValue(
          selectionSymbol, writtenVal.getInterval().join(getDefaultIntervalForType(ref.getType())),
          mergeUnreducedIntervals(
              writtenVal.getOptionalUnreducedInterval(),
              getDefaultUnreducedIntervalForType(ref.getType())
          )
      );
    }
    return writtenVal;
  };
  std::optional<ExpressionValue> result;
  // Exact ranged entries also need coverage checks before discarding their no-write default.
  if (auto it = visibleWrites.find(ref); it != visibleWrites.end() && !rangedSelection) {
    result = getStoredValue(ref, it->second);
  } else {
    // A bounded selection needs no default if every concrete element has a stored value.
    // Count existing entries instead of enumerating potentially huge array dimensions.
    llvm::DynamicAPInt required(1);
    for (const SourceRefIndex &index : ref.getPath()) {
      if (index.isIndexRange()) {
        if (index.hasUnboundedUpperBound()) {
          required = -1;
          break;
        }
        auto [low, high] = index.getIndexRange();
        required *= high - low;
      }
    }
    auto concreteWrites = llvm::count_if(candidates, [&](const SourceRef &written) {
      return (!snapshot || observedWrites.contains(written)) &&
             written.getPath().size() == ref.getPath().size() &&
             written.hasOverlappingPrefix(ref) && !hasRangedSelection(written);
    });
    if (concreteWrites == 0 || required != llvm::DynamicAPInt(concreteWrites)) {
      // Exact singleton ranges can be guaranteed writes, so retain read-order checks.
      if (it != visibleWrites.end()) {
        result = getStoredValue(ref, it->second);
      } else if (mayBeUnwritten && !ref.getPath().empty()) {
        *mayBeUnwritten = true;
      } else {
        // Keep SSA roots' own symbols; repeated concrete storage reads share the location symbol.
        result = ExpressionValue(
            rangedSelection || ref.getPath().empty() ? selectionSymbol : getOrCreateSymbol(ref),
            snapshot ? getDefaultIntervalForType(ref.getType()) : getRefInterval(ref),
            snapshot ? getDefaultUnreducedIntervalForType(ref.getType())
                     : getRefUnreducedInterval(ref)
        );
      }
    }
  }
  auto joinWrite = [&](const ExpressionValue &writtenVal) {
    if (!result) {
      result = writtenVal;
      return;
    }
    result = joinStoredValues(ref, *result, writtenVal);
  };
  for (const SourceRef &writtenRef : candidates) {
    if ((snapshot && !observedWrites.contains(writtenRef)) ||
        writtenRef.getPath().size() != ref.getPath().size() ||
        !writtenRef.hasOverlappingPrefix(ref)) {
      continue;
    }
    // Concrete entries retain their own no-write alternatives. Ranged entries contribute
    // only actual writes; uncovered selections already received a fallback above.
    if (!hasRangedSelection(writtenRef)) {
      if (auto stored = getStoredValue(writtenRef, visibleWrites.at(writtenRef))) {
        joinWrite(*stored);
      }
    } else {
      for (const auto &[writer, contribution] : writeContributions.at(writtenRef)) {
        if (!snapshot ||
            ((!excludedWriter || writer != excludedWriter) &&
             getSnapshotWriteOrder(writer, readSite, writtenRef) != SnapshotWriteOrder::After)) {
          joinWrite(contribution.value);
        }
      }
    }
  }
  ensure(
      result || (mayBeUnwritten && *mayBeUnwritten), "covered storage selection must have a value"
  );
  // Copying an unknown location must not bypass concrete-read write barriers. Preserve
  // the source identity for its first observation, and share it with later copies only
  // when their read operations prove that the value could not have changed.
  if (snapshot && result && !rangedSelection && result->getExpr() == getOrCreateSymbol(ref)) {
    auto &observations = storageObservationSymbols[ref];
    for (const auto &[prior, symbol] : observations) {
      if (prior == readSite || (prior->getNumResults() == 1 && readSite->getNumResults() == 1 &&
                                haveSameReadValue(prior->getResult(0), readSite->getResult(0)))) {
        return result->withExpression(symbol);
      }
    }
    const auto *symbol = getOrCreateSymbol(ref);
    if (!observations.empty()) {
      std::string name =
          symbolNamespace + "observation." + std::to_string(nextStorageObservationSymbol++);
      symbol = createSymbol(ref.getType(), name.c_str());
    }
    observations.emplace_back(readSite, symbol);
    return result->withExpression(symbol);
  }
  // Equal ranges describe possible locations, not equality of independently selected values.
  if (result && rangedSelection) {
    result = result->withExpression(selectionSymbol);
  }
  return result;
}

llvm::SMTExprRef IntervalDataFlowAnalysis::getAggregateCopySymbol(
    const SourceRef &selected, const SourceRef &destination, Value sourceValue, Operation *copySite
) {
  if (!hasRangedSelection(selected)) {
    return getOrCreateSymbol(destination);
  }
  auto &observations = aggregateCopySymbols[selected];
  for (const auto &prior : observations) {
    if (prior.sourceValue == sourceValue && prior.copySite == copySite) {
      return prior.symbol;
    }
  }
  llvm::SMTExprRef symbol = nullptr;
  for (const auto &prior : observations) {
    if (!haveSameReadValue(prior.sourceValue, sourceValue) ||
        (!hasCopyPreservingSameBlockPath(prior.copySite, copySite) &&
         !hasCopyPreservingSameBlockPath(copySite, prior.copySite))) {
      continue;
    }
    // Equal reads can be mutated separately after their creation and before either copy.
    if (prior.sourceValue != sourceValue &&
        (!hasCopyPreservingSameBlockPath(prior.sourceValue.getDefiningOp(), prior.copySite) ||
         !hasCopyPreservingSameBlockPath(sourceValue.getDefiningOp(), copySite))) {
      continue;
    }
    symbol = prior.symbol;
    break;
  }
  if (!symbol) {
    std::string name = symbolNamespace + "copy." + std::to_string(nextAggregateCopySymbol++);
    symbol = createSymbol(selected.getType(), name.c_str());
  }
  observations.push_back({sourceValue, copySite, symbol});
  return symbol;
}

std::optional<Interval>
IntervalDataFlowAnalysis::getImplicitArrayDefault(const SourceRef &ref) const {
  auto root = ref.getRoot();
  if (succeeded(root)) {
    auto defaults = implicitArrayDefaults.find(*root);
    if (defaults != implicitArrayDefaults.end()) {
      for (const SourceRef &prefix : defaults->second) {
        if (ref.hasOverlappingPrefix(prefix)) {
          return getDefaultIntervalForType(ref.getType());
        }
      }
    }
  }
  return std::nullopt;
}

void IntervalDataFlowAnalysis::recordImplicitArrayDefault(const SourceRef &prefix) {
  Value root = *prefix.getRoot();
  if (!implicitArrayDefaults[root].insert(prefix).second) {
    return;
  }
  if (auto readers = aggregateReaders.find(root); readers != aggregateReaders.end()) {
    for (const auto &[source, consumers] : readers->second) {
      if (prefix.hasOverlappingPrefix(source) || source.hasOverlappingPrefix(prefix)) {
        for (Operation *consumer : consumers) {
          enqueueStorageConsumer(consumer);
        }
      }
    }
  }
}

ArrayRef<SourceRef> IntervalDataFlowAnalysis::getWritesForRoot(const SourceRef &prefix) const {
  if (auto root = prefix.getRoot(); succeeded(root)) {
    if (auto it = writesByRoot.find(*root); it != writesByRoot.end()) {
      return it->second;
    }
  }
  return {};
}

IntervalDataFlowAnalysis::AggregateCopyLeaves IntervalDataFlowAnalysis::collectAggregateCopyLeaves(
    const SourceRef &source, const SourceRef &destination, Operation *copySite, Operation *consumer,
    bool atFreshLoopExit
) {
  // Subscribe even if the source has no stored descendants yet.
  auto subscribe = [&](const SourceRef &prefix) {
    if (auto root = prefix.getRoot(); succeeded(root)) {
      auto &readers = aggregateReaders.try_emplace(*root, 1).first->second;
      readers[prefix].insert(consumer);
    }
  };
  auto selectLeaf = [](SourceRef prefix, llvm::ArrayRef<SourceRefIndex> suffix) {
    for (const SourceRefIndex &index : suffix) {
      auto child = prefix.createChild(index);
      ensure(succeeded(child), "could not select aggregate descendant");
      prefix = *child;
    }
    return prefix;
  };
  subscribe(source);
  // Carry an entire unwritten array through a copy as one prefix. A copy can select a
  // descendant of the array, or contain the array inside a larger aggregate.
  SmallVector<SourceRef> copiedDefaults;
  if (auto root = source.getRoot(); succeeded(root)) {
    if (auto defaults = implicitArrayDefaults.find(*root);
        defaults != implicitArrayDefaults.end()) {
      for (const SourceRef &prefix : defaults->second) {
        if (source.hasOverlappingPrefix(prefix)) {
          copiedDefaults.push_back(destination);
        } else if (prefix.hasOverlappingPrefix(source)) {
          copiedDefaults.push_back(
              selectLeaf(destination, prefix.getPath().drop_front(source.getPath().size()))
          );
        }
      }
    }
  }
  for (const SourceRef &prefix : copiedDefaults) {
    recordImplicitArrayDefault(prefix);
  }
  const bool overwritesArray = llvm::isa<InsertArrayOp, WriteArrayOp>(copySite);
  if (overwritesArray || !copiedDefaults.empty()) {
    // A destination field discovered later still receives an unwritten source's default.
    subscribe(destination);
  }
  AggregateCopyLeaves leaves;
  auto &[selections, rangedContributions] = leaves;
  auto executeRegion = llvm::dyn_cast<scf::ExecuteRegionOp>(copySite->getParentOp());
  const bool mergesAlternatives =
      llvm::isa<scf::YieldOp>(copySite) &&
      (!executeRegion || !llvm::hasSingleElement(executeRegion.getRegion()));
  for (const SourceRef &writtenRef : getWritesForRoot(source)) {
    if (!writtenRef.hasOverlappingPrefix(source)) {
      continue;
    }
    if (atFreshLoopExit && llvm::all_of(writeContributions.at(writtenRef), [&](const auto &entry) {
      return getSnapshotWriteOrder(entry.first, copySite, writtenRef) == SnapshotWriteOrder::After;
    })) {
      // A later write has no value to publish at this loop exit.
      continue;
    }
    SourceRef selected =
        selectLeaf(source, writtenRef.getPath().drop_front(source.getPath().size()));
    selections.insert(selected);
    // A retained range contributes actual writes, not defaults for its unwritten elements.
    // Singleton suffixes still resolve source-prefix uncertainty. Branch and loop yields
    // retain complete alternatives because each may leave different elements unwritten.
    if (!mergesAlternatives && hasNonSingletonRange(writtenRef, source.getPath().size())) {
      for (const auto &[writer, entry] : writeContributions.at(writtenRef)) {
        if (getSnapshotWriteOrder(writer, copySite, writtenRef) == SnapshotWriteOrder::After) {
          continue;
        }
        const auto &contribution = entry.value;
        auto [it, inserted] = rangedContributions.try_emplace(selected, contribution);
        if (!inserted) {
          it->second = ExpressionValue(
              nullptr, it->second.getInterval().join(contribution.getInterval()),
              mergeUnreducedIntervals(
                  it->second.getOptionalUnreducedInterval(),
                  contribution.getOptionalUnreducedInterval()
              )
          );
        }
      }
    }
  }
  if (overwritesArray || !rangedContributions.empty() || !copiedDefaults.empty()) {
    // An unwritten source element also overwrites an already known destination element.
    // Materialize its default separately, including guaranteed singleton-range entries.
    for (const SourceRef &writtenRef : getWritesForRoot(destination)) {
      if (!writtenRef.hasOverlappingPrefix(destination) ||
          hasNonSingletonRange(writtenRef, destination.getPath().size())) {
        continue;
      }
      auto coversWrittenRef = [&](const SourceRef &prefix) {
        return writtenRef.hasOverlappingPrefix(prefix);
      };
      if (overwritesArray || !rangedContributions.empty() ||
          llvm::any_of(copiedDefaults, coversWrittenRef)) {
        selections.insert(
            selectLeaf(source, writtenRef.getPath().drop_front(destination.getPath().size()))
        );
      }
    }
  }
  return leaves;
}

SmallVector<std::pair<SourceRef, ExpressionValue>> IntervalDataFlowAnalysis::getAggregateWrites(
    const SourceRef &source, const SourceRef &destination, Value sourceValue, Operation *copySite,
    SourceRefSet *possiblyUnwritten
) {
  auto [selections, rangedContributions] = collectAggregateCopyLeaves(
      source, destination, copySite, copySite, possiblyUnwritten != nullptr
  );
  SmallVector<std::pair<SourceRef, ExpressionValue>> writes;
  for (const SourceRef &selected : selections) {
    auto translated = selected.translate(source, destination);
    ensure(succeeded(translated), "could not translate aggregate descendant");
    // Resolve the complete selection once for each destination leaf.
    const auto *symbol = getAggregateCopySymbol(selected, *translated, sourceValue, copySite);
    auto contribution = rangedContributions.find(selected);
    bool mayBeUnwritten = false;
    writes.emplace_back(
        *translated, contribution == rangedContributions.end()
                         ? getRefValue(
                               selected, symbol, copySite, /*snapshot=*/true,
                               possiblyUnwritten ? &mayBeUnwritten : nullptr
                           )
                         : contribution->second.withExpression(symbol)
    );
    if (mayBeUnwritten) {
      possiblyUnwritten->insert(*translated);
    }
  }
  return writes;
}

void IntervalDataFlowAnalysis::recordAggregateRead(OpResult result, const SourceRefSet &sources) {
  Operation *read = result.getOwner();
  SourceRef target(result);
  SourceRefSet storedLeaves;
  llvm::DenseMap<SourceRef, ExpressionValue> rangedWrites;
  for (const SourceRef &source : sources) {
    auto leaves = collectAggregateCopyLeaves(source, target, read, read);
    for (const SourceRef &selected : leaves.selections) {
      auto destination = selected.translate(source, target);
      ensure(succeeded(destination), "could not translate copied interval storage");
      storedLeaves.insert(*destination);
      if (auto range = leaves.rangedContributions.find(selected);
          range != leaves.rangedContributions.end()) {
        // A retained range contributes only its actual writes. The unwritten alternative
        // belongs to each uncovered cell and must not widen its initialized neighbors.
        auto value = range->second.withExpression(
            getAggregateCopySymbol(selected, *destination, result, read)
        );
        auto [it, inserted] = rangedWrites.try_emplace(*destination, value);
        if (!inserted) {
          it->second = joinStoredValues(*destination, it->second, value);
        }
      }
    }
  }

  SourceRefSet destinations = storedLeaves;
  // Revisit publications from alternatives pruned by a folded select, including dynamic arrays.
  if (read->getOperand(0).getDefiningOp<arith::SelectOp>()) {
    for (const SourceRef &prior : getWritesForRoot(target)) {
      if (writeContributions.at(prior).contains(read)) {
        destinations.insert(prior);
      }
    }
  }
  auto module = read->getParentOfType<ModuleOp>();
  auto firstRoot = sources.begin()->getRoot();
  const bool freshSource =
      sources.size() == 1 && succeeded(firstRoot) && isFreshStorage(*firstRoot);
  SmallVector<SourceRef> fields {target};
  while (!fields.empty()) {
    SourceRef ref = fields.pop_back_val();
    if (auto array = llvm::dyn_cast<ArrayType>(ref.getType())) {
      if (sources.size() > 1) {
        recordImplicitArrayDefault(ref);
        continue;
      }
      // Stored leaves already cover writes to fresh storage. Its untouched cells keep
      // their type default, while external cells can have distinct input symbols.
      if (freshSource || !array.hasStaticShape() || getImplicitArrayDefault(ref)) {
        continue;
      }
    }
    if (llvm::isa<ArrayType, pod::PodType>(ref.getType())) {
      llvm::append_range(fields, ref.getAllChildren(tables, module));
    } else if (!llvm::isa<StructType>(ref.getType())) {
      destinations.insert(ref);
    }
  }

  for (const SourceRef &destination : destinations) {
    if (auto it = rangedWrites.find(destination); it != rangedWrites.end()) {
      recordRefWrite(destination, it->second, read);
      continue;
    }
    const bool storedLeaf = storedLeaves.contains(destination);
    // A range whose writers follow this read, or whose source was pruned, has no
    // actual contribution at the observation point.
    if (hasNonSingletonRange(destination) && (sources.size() > 1 || !storedLeaf)) {
      if (writeContributions.contains(destination)) {
        updateRefWrite(destination, nullptr, read, /*mayBeSkipped=*/true);
      }
      continue;
    }
    std::optional<ExpressionValue> merged;
    bool mayBeUnwritten = false;
    for (const SourceRef &source : sources) {
      auto selected = destination.translate(target, source);
      ensure(succeeded(selected), "could not select aggregate read alternative");
      const auto *symbol = storedLeaf ? getAggregateCopySymbol(*selected, destination, result, read)
                                      : getOrCreateSymbol(destination);
      auto root = source.getRoot();
      const bool keepUnwritten =
          (sources.size() > 1 || !storedLeaf) && succeeded(root) && isFreshStorage(*root);
      // Each alternative observes this leaf at the read, including overlapping writes
      // and the type default when another candidate has no value for the leaf.
      bool unwritten = false;
      if (auto value = getStoredRefValue(
              *selected, symbol, read, /*snapshot=*/true, keepUnwritten ? &unwritten : nullptr
          )) {
        merged = merged ? joinStoredValues(destination, *merged, *value) : *value;
      }
      mayBeUnwritten |= unwritten;
    }
    if (merged || writeContributions.contains(destination)) {
      updateRefWrite(destination, merged ? &*merged : nullptr, read, mayBeUnwritten);
    }
  }
}

std::pair<SourceRefSet, bool>
IntervalDataFlowAnalysis::getAggregateRoots(Value aggregate, bool observeResult) {
  SourceRefSet roots;
  auto refs = getSourceRefState(aggregate, observeResult);
  if (refs.isScalar()) {
    for (const SourceRef &ref : refs.getScalarValue()) {
      if (ref.isRooted() && ref.getType() == aggregate.getType()) {
        roots.insert(ref);
      }
    }
    if (!roots.empty() && roots.size() == refs.getScalarValue().size()) {
      return {std::move(roots), false};
    }
  }
  // An incoming value without a known address can still select an unwritten allocation.
  if (auto arg = llvm::dyn_cast<BlockArgument>(aggregate)) {
    roots.insert(SourceRef(arg));
  } else {
    roots.insert(SourceRef(llvm::cast<OpResult>(aggregate)));
  }
  return {std::move(roots), true};
}

void IntervalDataFlowAnalysis::visitArrayInsert(InsertArrayOp insert) {
  Value array = insert.getArrRef();
  const bool forwarded =
      hasConditionalAggregateYields(array.getDefiningOp()) || getAggregateForwarder(array);
  auto [arrays, unknownTarget] = getAggregateRoots(array, /*observeResult=*/forwarded);
  bool ambiguousTarget = unknownTarget || arrays.size() > 1;
  std::optional<SourceRef> mergedTarget;
  // A fresh loop result is written directly even when it has multiple possible backings.
  if (!unknownTarget && getFreshAggregateLoop(array)) {
    mergedTarget.emplace(llvm::cast<OpResult>(array));
  }
  if (forwarded) {
    if (!ambiguousTarget) {
      mergedTarget = *arrays.begin();
    }
    auto aliases = getForwardedAggregateRoots(array, /*observeResult=*/false, &arrays);
    ambiguousTarget = unknownTarget || aliases.size() != 1;
    arrays.insert(aliases.begin(), aliases.end());
  }
  const auto indices = getArrayAccessIndices(insert);
  const bool conditionalInsert = dataflow::isInMaybeSkippedScfRegion(insert);
  for (SourceRef destination : arrays) {
    const bool mayBeSkipped =
        conditionalInsert || (ambiguousTarget && (!mergedTarget || destination != *mergedTarget));
    for (const SourceRefIndex &index : indices) {
      auto child = destination.createChild(index);
      ensure(succeeded(child), "could not select array.insert destination");
      destination = *child;
    }
    recordAggregateArrayWrite(insert.getRvalue(), destination, insert, mayBeSkipped);
  }
}

void IntervalDataFlowAnalysis::recordAggregateArrayWrite(
    Value sourceValue, const SourceRef &destination, Operation *writeSite, bool mayBeSkipped
) {
  const auto [sources, unknownSource] = getAggregateRoots(sourceValue, /*observeResult=*/true);
  // Resolve every candidate before publishing. One operand can select a source where
  // a known leaf of another candidate has never been written.
  llvm::DenseMap<SourceRef, std::pair<ExpressionValue, size_t>> leaves;
  for (const SourceRef &source : sources) {
    for (const auto &[target, value] :
         getAggregateWrites(source, destination, sourceValue, writeSite)) {
      auto [it, added] = leaves.try_emplace(target, value, 1);
      if (!added) {
        auto &[joined, count] = it->second;
        ++count;
        joined = ExpressionValue(
            getOrCreateSymbol(target), joined.getInterval().join(value.getInterval()),
            mergeUnreducedIntervals(
                joined.getOptionalUnreducedInterval(), value.getOptionalUnreducedInterval()
            )
        );
      }
    }
  }
  for (auto &[target, leaf] : leaves) {
    auto &[value, count] = leaf;
    if (unknownSource || count != sources.size()) {
      value = joinStoredValues(target, value, getUnwrittenValue(target));
    }
    recordRefWrite(target, value, writeSite, mayBeSkipped);
  }
}

ExpressionValue IntervalDataFlowAnalysis::getUnwrittenValue(const SourceRef &ref) {
  return ExpressionValue(
      getOrCreateSymbol(ref), getDefaultIntervalForType(ref.getType()),
      getDefaultUnreducedIntervalForType(ref.getType())
  );
}

ExpressionValue IntervalDataFlowAnalysis::joinStoredValues(
    const SourceRef &ref, const ExpressionValue &lhs, const ExpressionValue &rhs
) {
  const auto *expr = lhs.getExpr();
  if (!expr || !rhs.getExpr() || *expr != *rhs.getExpr()) {
    expr = getOrCreateSymbol(ref);
  }
  return ExpressionValue(
      expr, lhs.getInterval().join(rhs.getInterval()),
      mergeUnreducedIntervals(
          lhs.getOptionalUnreducedInterval(), rhs.getOptionalUnreducedInterval()
      )
  );
}

void IntervalDataFlowAnalysis::recordRefWrite(
    const SourceRef &writtenRef, const ExpressionValue &writeVal, Operation *writeSite,
    bool mayBeSkipped
) {
  updateRefWrite(writtenRef, &writeVal, writeSite, mayBeSkipped);
}

void IntervalDataFlowAnalysis::updateRefWrite(
    const SourceRef &writtenRef, const ExpressionValue *writeVal, Operation *writeSite,
    bool mayBeSkipped
) {
  // Every publication path, including member writes and translated aggregate leaves,
  // must retain the alternative where a different element of a range was selected.
  mayBeSkipped |= hasNonSingletonRange(writtenRef);
  // Most leaves have one publisher. Avoid the default map's large first-insertion allocation.
  auto [groupIt, newRef] = writeContributions.try_emplace(writtenRef, 1);
  auto &contributions = groupIt->second;
  if (writeVal) {
    auto [it, inserted] =
        contributions.try_emplace(writeSite, WriteContribution {*writeVal, mayBeSkipped});
    if (!inserted) {
      if (it->second.value == *writeVal && it->second.mayBeSkipped == mayBeSkipped) {
        return;
      }
      it->second = {*writeVal, mayBeSkipped};
    }
  } else if (!contributions.erase(writeSite) && !newRef) {
    return;
  }

  // A prior publication is not another possible write. Recompute from current contributions,
  // retaining the no-write alternative only while every contribution may be skipped.
  std::optional<ExpressionValue> combined;
  if (llvm::all_of(contributions, [](const auto &entry) { return entry.second.mayBeSkipped; })) {
    combined = getUnwrittenValue(writtenRef);
  }
  for (const auto &[writer, contribution] : contributions) {
    combined =
        combined ? joinStoredValues(writtenRef, *combined, contribution.value) : contribution.value;
  }
  if (newRef) {
    if (auto root = writtenRef.getRoot(); succeeded(root)) {
      writesByRoot[*root].push_back(writtenRef);
    }
    auto &group = writeGroups[getStorageGroupKey(writtenRef)];
    group.all.push_back(writtenRef);
    if (hasRangedSelection(writtenRef)) {
      group.ranged.push_back(writtenRef);
    }
  }
  writeResults[writtenRef] = *combined;
  // Ranged reads can observe actual writes independently of a no-write default that
  // leaves the combined interval unchanged.
  // Several changed leaves can notify the same copy or read before it is visited.
  // Recompute from every possible source instead of intersecting with stale read bounds.
  auto notifyReaders = [&](const SourceRef &source) {
    if (writtenRef.getPath().size() == source.getPath().size() &&
        writtenRef.hasOverlappingPrefix(source)) {
      for (Operation *reader : storageReaders.at(source)) {
        enqueueStorageConsumer(reader);
      }
    }
  };
  const bool rangedWrite = hasRangedSelection(writtenRef);
  if (!rangedWrite && storageReaders.contains(writtenRef)) {
    notifyReaders(writtenRef);
  }
  if (auto group = storageReaderGroups.find(getStorageGroupKey(writtenRef));
      group != storageReaderGroups.end()) {
    for (const SourceRef &source : rangedWrite ? group->second.all : group->second.ranged) {
      notifyReaders(source);
    }
  }
  // Prefix subscriptions also catch new fields in a previously empty aggregate copy.
  if (auto root = writtenRef.getRoot(); succeeded(root)) {
    if (auto readers = aggregateReaders.find(*root); readers != aggregateReaders.end()) {
      for (const auto &[source, consumers] : readers->second) {
        if (writtenRef.hasOverlappingPrefix(source)) {
          for (Operation *consumer : consumers) {
            enqueueStorageConsumer(consumer);
          }
        }
      }
    }
  }
}

void IntervalDataFlowAnalysis::equateReadSymbols(llvm::SMTExprRef lhs, llvm::SMTExprRef rhs) {
  if (!lhs || !rhs || lhs == rhs) {
    return;
  }
  if (std::less<llvm::SMTExprRef> {}(rhs, lhs)) {
    std::swap(lhs, rhs);
  }
  if (assertedReadAliases.insert({lhs, rhs}).second) {
    smtSolver->addConstraint(smtSolver->mkEqual(lhs, rhs));
  }
}

void IntervalDataFlowAnalysis::updateComputedValue(Lattice *lattice, ExpressionValue value) {
  auto [it, inserted] = computedIntervals.try_emplace(lattice, value.getInterval());
  bool expands = !inserted && value.getInterval().intersect(it->second) != value.getInterval();
  it->second = value.getInterval();
  if (expands) {
    restoreRefinements(lattice);
    computedIntervals[lattice] = value.getInterval();
  }
  const ExpressionValue &prior = lattice->getValue().getScalarValue();
  // A carried argument is recomputed from its incoming edges. Only an explicit
  // constraint can narrow that summary to a previously observed subset.
  if (!expands && prior.getExpr() &&
      (!llvm::isa<BlockArgument>(lattice->getAnchor()) || refinementBases.contains(lattice))) {
    value = refineReducedInterval(value, value.getInterval().intersect(prior.getInterval()));
  }
  propagateIfChanged(lattice, lattice->setValue(value));
}

void IntervalDataFlowAnalysis::restoreRefinements(Lattice *expanded) {
  if (refinementBases.empty()) {
    return;
  }
  SmallVector<Lattice *> pending {expanded};
  llvm::DenseSet<Lattice *> visited;
  llvm::DenseSet<Lattice::ReadRefinements *> visitedRuns;
  llvm::DenseSet<Operation *> users;
  while (!pending.empty()) {
    Lattice *lattice = pending.pop_back_val();
    if (!visited.insert(lattice).second) {
      continue;
    }
    // A restriction on any read in a run can have narrowed all of its peers.
    auto *group = lattice->readRefinements.get();
    if (group && group->readers.contains(lattice) && visitedRuns.insert(group).second) {
      llvm::append_range(pending, group->readers);
    }
    auto base = refinementBases.find(lattice);
    Operation *producer = lattice->getAnchor().getDefiningOp();
    if (base != refinementBases.end() || computedIntervals.contains(lattice)) {
      ExpressionValue restored =
          base != refinementBases.end() ? base->second : lattice->getValue().getScalarValue();
      if (producer && !isConstOp(producer)) {
        // Forward bounds may themselves have used constrained operands. Invalidate
        // them, including unrefined intermediates, before any constraint reruns.
        restored = restored.withInterval(getDefaultIntervalForType(lattice->getAnchor().getType()))
                       .withOptionalUnreducedInterval(std::nullopt);
        computedIntervals[lattice] = restored.getInterval();
      }
      propagateIfChanged(lattice, lattice->setValue(restored));
      if (base != refinementBases.end()) {
        refinementBases.erase(base);
      }
      if (producer) {
        _dataflowSolver.enqueue({getProgramPointAfter(producer), this});
      }
    }
    for (Operation *user : lattice->getAnchor().getUsers()) {
      if (!users.insert(user).second) {
        continue;
      }
      _dataflowSolver.enqueue({getProgramPointAfter(user), this});
      for (Value result : user->getResults()) {
        pending.push_back(getLatticeElement(result));
      }
      if (auto targets = refinementTargets.find(user); targets != refinementTargets.end()) {
        llvm::append_range(pending, targets->second);
      }
    }
  }
}

ChangeResult IntervalDataFlowAnalysis::setRefinedValue(
    Operation *cause, Lattice *lattice, const ExpressionValue &value
) {
  const ExpressionValue &prior = lattice->getValue().getScalarValue();
  Operation *producer = lattice->getAnchor().getDefiningOp();
  // An unchanged constant cannot depend on a refinement. Following it backward would
  // connect otherwise independent constraints merely because they share that constant.
  if (!producer || !isConstOp(producer) || prior != value) {
    refinementTargets[cause].insert(lattice);
  }
  if (prior != value) {
    refinementBases.try_emplace(lattice, prior);
  }
  return lattice->setValue(value);
}

std::optional<ExpressionValue>
IntervalDataFlowAnalysis::getLoopCarriedValue(BlockArgument arg, Operation *user) {
  auto loop = llvm::dyn_cast<LoopLikeOpInterface>(arg.getOwner()->getParentOp());
  if (!loop || llvm::isa<ArrayType, StructType, pod::PodType>(arg.getType())) {
    return std::nullopt;
  }
  auto incoming = [&](Value value) {
    const auto &expr =
        getLatticeElementFor(getProgramPointAfter(user), value)->getValue().getScalarValue();
    return expr.getExpr() ? expr : createUnknownValue(value);
  };
  auto whileOp = llvm::dyn_cast<scf::WhileOp>(loop.getOperation());
  if (whileOp && arg.getOwner() == whileOp.getAfterBody()) {
    return incoming(whileOp.getConditionOp().getArgs()[arg.getArgNumber()]);
  }
  OpOperand *init = loop.getTiedLoopInit(arg);
  OpOperand *yielded = loop.getTiedLoopYieldedValue(arg);
  if (!init || !yielded) {
    return std::nullopt;
  }

  // A loop-dependent recurrence can keep growing. Without a closed bound its
  // summary stays unknown. A pure computation of loop-invariant operands is safe.
  Value backedge = yielded->get();
  if (auto forwarded = llvm::dyn_cast<BlockArgument>(backedge);
      whileOp && forwarded && forwarded.getOwner() == whileOp.getAfterBody()) {
    backedge = whileOp.getConditionOp().getArgs()[forwarded.getArgNumber()];
  }
  auto entry = incoming(init->get());
  if (backedge == arg || backedge == init->get()) {
    return entry;
  }
  if (!dependsOnlyOnLoopInvariants(loop, backedge)) {
    return createUnknownValue(arg);
  }
  auto next = incoming(backedge);
  return ExpressionValue(
      getOrCreateSymbol(arg), entry.getInterval().join(next.getInterval()),
      mergeUnreducedIntervals(
          entry.getOptionalUnreducedInterval(), next.getOptionalUnreducedInterval()
      )
  );
}

void IntervalDataFlowAnalysis::enqueueStorageConsumer(Operation *consumer) {
  if (pendingStorageConsumers.insert(consumer).second) {
    _dataflowSolver.enqueue({getProgramPointAfter(consumer), this});
  }
}

bool IntervalDataFlowAnalysis::awaitAggregateInitialization(
    const SourceRef &source, Operation *consumer
) {
  auto root = source.getRoot();
  if (failed(root) || initializedAggregates.contains(*root)) {
    return true;
  }
  Operation *producer = root->getDefiningOp();
  if (llvm::isa_and_present<pod::NewPodOp, CreateArrayOp, CreateStructOp>(producer) ||
      hasConditionalAggregateYields(producer)) {
    aggregateInitializationWaiters[*root].insert(consumer);
    return false;
  }
  return true;
}

void IntervalDataFlowAnalysis::markAggregateInitialized(OpResult result) {
  if (!initializedAggregates.insert(result).second) {
    return;
  }
  if (auto waiting = aggregateInitializationWaiters.find(result);
      waiting != aggregateInitializationWaiters.end()) {
    for (Operation *consumer : waiting->second) {
      enqueueStorageConsumer(consumer);
    }
    aggregateInitializationWaiters.erase(waiting);
  }
}

SmallVector<IntervalDataFlowAnalysis::YieldedSource>
IntervalDataFlowAnalysis::getConditionalYieldSources(
    OpResult result, ArrayRef<Operation *> alternatives, bool &unknownSource
) {
  SmallVector<YieldedSource> sources;
  auto appendYield = [&](OpResult incoming, Operation *alternative) {
    Value yielded = alternative->getOperand(incoming.getResultNumber());
    for (Value value : getSelectedAggregateValues(yielded)) {
      SourceRefLatticeValue refs = getSourceRefState(value, true);
      if (refs.isScalar()) {
        for (const SourceRef &ref : refs.getScalarValue()) {
          if (ref.isRooted() && ref.getType() == value.getType()) {
            sources.push_back({ref, value, alternative});
          } else {
            unknownSource = true;
          }
        }
        unknownSource |= refs.getScalarValue().empty();
      } else if (auto root = SourceRefLattice::getSourceRef(value); succeeded(root)) {
        sources.push_back({*root, value, alternative});
      } else {
        unknownSource = true;
      }
    }
  };
  for (Operation *alternative : alternatives) {
    appendYield(result, alternative);
  }
  if (!llvm::isa<ArrayType>(result.getType())) {
    return sources;
  }
  // A conditional result observed in a loop may depend on its own prior iteration through
  // other forwarded array results. Keep earlier, acyclic snapshots at their original sites.
  auto conditional = [](const SourceRef &ref) -> OpResult {
    auto root = ref.getRoot();
    if (failed(root) || !ref.getPath().empty() ||
        !hasConditionalAggregateYields(root->getDefiningOp())) {
      return {};
    }
    return llvm::cast<OpResult>(*root);
  };
  if (llvm::none_of(sources, [&](const YieldedSource &source) {
    auto root = conditional(source.ref);
    return root && !dominance.properlyDominates(root, source.yield);
  })) {
    return sources;
  }

  // Expand only merge results whose live forwarding paths lead back to this result.
  // Read independent writes on those roots, but derive their initial state from external
  // alternatives. A previous publication must not feed its own stale default back in.
  llvm::DenseMap<Value, bool> recursive;
  // The original result's live yields are already in sources.
  recursive[result] = true;
  for (size_t i = 0; i < sources.size(); ++i) {
    OpResult root = conditional(sources[i].ref);
    if (!root) {
      continue;
    }
    auto [it, firstVisit] = recursive.try_emplace(root, false);
    if (firstVisit) {
      SourceRefSet reachable;
      (void)getForwardedAggregateRoots(root, /*observeResult=*/false, &reachable);
      it->second = reachable.contains(SourceRef(result));
    }
    if (!it->second) {
      continue;
    }
    sources[i].excludedWriter = root.getOwner();
    if (firstVisit) {
      for (Region &region : root.getOwner()->getRegions()) {
        for (Block &block : region) {
          auto yield = llvm::dyn_cast<scf::YieldOp>(block.getTerminator());
          if (yield && dataflow::isOperationLive(_dataflowSolver, yield)) {
            appendYield(root, yield);
          }
        }
      }
    }
  }
  return sources;
}

void IntervalDataFlowAnalysis::recordConditionalAggregateYields(Operation *yield) {
  Operation *parent = yield->getParentOp();
  auto isAggregate = [](Type type) { return llvm::isa<ArrayType, StructType, pod::PodType>(type); };
  if (llvm::none_of(parent->getResultTypes(), isAggregate)) {
    return;
  }

  auto &visited = visitedConditionalYields[parent];
  visited.insert(yield);
  SmallVector<Operation *> alternatives;
  for (Region &region : parent->getRegions()) {
    for (Block &block : region) {
      auto terminator = llvm::dyn_cast<scf::YieldOp>(block.getTerminator());
      if (!terminator || !dataflow::isOperationLive(_dataflowSolver, terminator)) {
        continue;
      }
      // Do not publish a partial set of alternatives while another live branch's
      // initializers have not been visited yet.
      if (!visited.contains(terminator)) {
        return;
      }
      alternatives.push_back(terminator);
    }
  }

  // One storage notification remerges all live arms. The individual yields remain
  // the observation points for their values and symbols.
  Operation *consumer = visited.front();
  for (OpResult result : parent->getResults()) {
    if (!isAggregate(result.getType())) {
      continue;
    }
    SourceRef resultRef(result);
    bool unknownSource = false;
    auto sources = getConditionalYieldSources(result, alternatives, unknownSource);

    SourceRefSet destinations;
    llvm::SmallDenseSet<SourceRef, 4> seenSources;
    bool pendingSource = false;
    for (const YieldedSource &source : sources) {
      // Leaf discovery depends only on the selected path. Keep every yield's observation
      // in sources for the value merge below.
      if (!seenSources.insert(source.ref).second) {
        continue;
      }
      if (!source.excludedWriter && !awaitAggregateInitialization(source.ref, consumer)) {
        pendingSource = true;
        continue;
      }
      auto leaves = collectAggregateCopyLeaves(source.ref, resultRef, source.yield, consumer);
      for (const SourceRef &selected : leaves.selections) {
        auto destination = selected.translate(source.ref, resultRef);
        ensure(succeeded(destination), "could not translate conditional aggregate descendant");
        destinations.insert(*destination);
      }
    }
    if (pendingSource) {
      continue;
    }

    // Preserve type defaults for unwritten fields. Array dimensions stay sparse:
    // only paths discovered from the alternatives need individual publications.
    auto rootModule = getRootModule(parent);
    ensure(succeeded(rootModule), "conditional aggregate result must be within a module");
    SmallVector<SourceRef> fields {resultRef};
    while (!fields.empty()) {
      SourceRef ref = fields.pop_back_val();
      if (llvm::isa<ArrayType>(ref.getType())) {
        recordImplicitArrayDefault(ref);
      } else if (ref.isScalar()) {
        destinations.insert(ref);
      } else {
        llvm::append_range(fields, ref.getAllChildren(tables, *rootModule));
      }
    }

    for (const SourceRef &destination : destinations) {
      std::optional<ExpressionValue> merged;
      if (unknownSource) {
        merged = getUnwrittenValue(destination);
      }
      bool mayBeUnwritten = false;
      for (const YieldedSource &source : sources) {
        auto selected = destination.translate(resultRef, source.ref);
        ensure(succeeded(selected), "could not select conditional aggregate alternative");
        // Even an unwritten leaf contributes the value observed on this branch.
        const auto *symbol =
            getAggregateCopySymbol(*selected, destination, source.operand, source.yield);
        bool sourceMayBeUnwritten = false;
        if (auto written = getStoredRefValue(
                *selected, symbol, source.yield, /*snapshot=*/true, &sourceMayBeUnwritten,
                source.excludedWriter
            )) {
          merged = merged ? joinStoredValues(destination, *merged, *written) : *written;
        }
        // A backedge with no mutation retains the value contributed by its live yields.
        mayBeUnwritten |= sourceMayBeUnwritten && !source.excludedWriter;
      }
      // Preserve an unwritten alternative as a default until another site definitely
      // writes the selected result. A real unknown write still contributes its full bounds.
      updateRefWrite(destination, merged ? &*merged : nullptr, parent, mayBeUnwritten);
    }
    markAggregateInitialized(result);
  }
}

llvm::SMTExprRef IntervalDataFlowAnalysis::getGuardOperand(Value value, Operation *assertion) {
  const auto *expr = getLatticeElementFor(getProgramPointAfter(assertion), value)
                         ->getValue()
                         .getScalarValue()
                         .getExpr();
  return expr ? expr : getOrCreateSymbol(value);
}

llvm::SMTExprRef IntervalDataFlowAnalysis::getIntegerGuardOperand(
    Value value, Operation *assertion, unsigned width
) {
  auto constant = [&](const llvm::APInt &bits) {
    return smtSolver->mkBitvector(llvm::APSInt(bits.sextOrTrunc(width)), width);
  };
  llvm::APInt literal;
  if (matchPattern(value, m_ConstantInt(&literal))) {
    return constant(literal);
  }
  const auto *expr = getGuardOperand(value, assertion);
  if (isBooleanType(value.getType())) {
    return smtSolver->mkIte(
        expr, smtSolver->mkBitvector(llvm::APSInt::get(1), width),
        smtSolver->mkBitvector(llvm::APSInt::get(0), width)
    );
  }
  unsigned bits = smtSolver->getSort(expr)->getBitvectorSortSize();
  if (bits >= width) {
    return bits == width ? expr : smtSolver->mkBVExtract(width - 1, 0, expr);
  }
  // A select between literals still carries their full index values on a small field.
  if (auto select = value.getDefiningOp<arith::SelectOp>()) {
    llvm::APInt onTrue, onFalse;
    if (matchPattern(select.getTrueValue(), m_ConstantInt(&onTrue)) &&
        matchPattern(select.getFalseValue(), m_ConstantInt(&onFalse))) {
      return smtSolver->mkIte(
          getGuardOperand(select.getCondition(), assertion), constant(onTrue), constant(onFalse)
      );
    }
  }
  // A small field represents only the low bits of an index. Its unknown high bits must
  // stay consistent across cases, including other switches on this same SSA value.
  auto [it, inserted] = guardHighBits.try_emplace({value, width});
  if (inserted) {
    std::string name = symbolNamespace + "guard.high." + std::to_string(guardHighBits.size());
    it->second = smtSolver->mkSymbol(name.c_str(), smtSolver->getBitvectorSort(width - bits));
  }
  return smtSolver->mkBVConcat(it->second, expr);
}

llvm::SMTExprRef
IntervalDataFlowAnalysis::getLoopAssertionGuard(Region *region, Operation *assertion) {
  auto loop = llvm::cast<LoopLikeOpInterface>(region->getParentOp());
  if (auto whileOp = dyn_cast<scf::WhileOp>(loop.getOperation())) {
    Value initial = dataflow::getInitialWhileCondition(whileOp);
    if (dependsOnlyOnLoopInvariants(loop, initial)) {
      return getGuardOperand(initial, assertion);
    }
  } else if (isa<scf::ForOp, scf::ParallelOp, scf::ForallOp>(loop.getOperation())) {
    auto forOp = dyn_cast<scf::ForOp>(loop.getOperation());
    unsigned width = forOp && !forOp.getLowerBound().getType().isIndex()
                         ? forOp.getLowerBound().getType().getIntOrFloatBitWidth()
                         : IndexType::kInternalStorageBitWidth;
    auto asOperand = [&](OpFoldResult bound) {
      if (auto attr = dyn_cast<Attribute>(bound)) {
        return smtSolver->mkBitvector(
            llvm::APSInt(llvm::cast<IntegerAttr>(attr).getValue()), width
        );
      }
      return getIntegerGuardOperand(llvm::cast<Value>(bound), assertion, width);
    };
    auto lower = *loop.getLoopLowerBounds();
    auto upper = *loop.getLoopUpperBounds();
    const auto *enters = smtSolver->mkBoolean(true);
    for (auto [lo, hi] : llvm::zip_equal(lower, upper)) {
      const auto *lhs = asOperand(lo), *rhs = asOperand(hi);
      const auto *nonempty = forOp && forOp.getUnsignedCmp() ? smtSolver->mkBVUlt(lhs, rhs)
                                                             : smtSolver->mkBVSlt(lhs, rhs);
      enters = smtSolver->mkAnd(enters, nonempty);
    }
    return enters;
  }
  // The first evaluation of a changing while condition can differ from a later one.
  return getUnknownEntryGuard(&region->front());
}

llvm::SMTExprRef IntervalDataFlowAnalysis::getUnknownEntryGuard(Block *block) {
  auto [it, inserted] = unknownEntries.try_emplace(block);
  if (inserted) {
    auto name = symbolNamespace + "entry." + std::to_string(unknownEntries.size());
    it->second = smtSolver->mkSymbol(name.c_str(), smtSolver->getBoolSort());
  }
  return it->second;
}

llvm::SMTExprRef IntervalDataFlowAnalysis::getAssertionGuard(Region *arm, Operation *assertion) {
  if (auto branch = llvm::dyn_cast<scf::IfOp>(arm->getParentOp())) {
    const auto *guard = getGuardOperand(branch.getCondition(), assertion);
    return arm == &branch.getThenRegion() ? guard : smtSolver->mkNot(guard);
  }
  if (isa<LoopLikeOpInterface>(arm->getParentOp())) {
    return getLoopAssertionGuard(arm, assertion);
  }
  auto indexSwitch = llvm::cast<scf::IndexSwitchOp>(arm->getParentOp());
  constexpr unsigned width = IndexType::kInternalStorageBitWidth;
  const auto *selector = getIntegerGuardOperand(indexSwitch.getArg(), assertion, width);
  auto matches = [&](int64_t label) {
    return smtSolver->mkEqual(selector, smtSolver->mkBitvector(llvm::APSInt::get(label), width));
  };
  if (arm != &indexSwitch.getDefaultRegion()) {
    return matches(indexSwitch.getCases()[arm->getRegionNumber() - 1]);
  }
  const auto *isDefault = smtSolver->mkBoolean(true);
  for (int64_t label : indexSwitch.getCases()) {
    isDefault = smtSolver->mkAnd(isDefault, smtSolver->mkNot(matches(label)));
  }
  return isDefault;
}

mlir::LogicalResult IntervalDataFlowAnalysis::visitOperation(
    Operation *op, ArrayRef<const Lattice *> operands, ArrayRef<Lattice *> results
) {
  // Clear before evaluating the operation so changes during this visit can reschedule it.
  pendingStorageConsumers.erase(op);
  // We only perform the visitation on operations within functions
  FuncDefOp fn = op->getParentOfType<FuncDefOp>();
  if (!fn) {
    return success();
  }

  // If there are no operands or results, skip.
  if (operands.empty() && results.empty()) {
    return success();
  }

  llvm::SaveAndRestore consumerScope(currentConsumer, op);

  // Get the values or defaults from the operand lattices
  llvm::SmallVector<LatticeValue> operandVals;
  llvm::SmallVector<std::optional<SourceRef>> operandRefs;
  // A copied aggregate is ready only after its aggregate inputs have published, even if empty.
  const bool initializesAggregate = llvm::isa<CreateArrayOp, pod::NewPodOp>(op);
  bool pendingInitializer = false;
  auto resolveRefStateValue =
      [&](Value value, const SourceRefLatticeValue &refSet) -> std::optional<LatticeValue> {
    ensure(refSet.isScalar(), "should have ruled out array values already");

    if (refSet.getScalarValue().empty()) {
      op->emitWarning()
          .append(
              "state of ", value,
              " is empty; defining operation is unsupported by SourceRef analysis"
          )
          .report();
      return std::nullopt;
    }

    if (!refSet.isSingleValue()) {
      Interval joinedInterval = Interval::Empty(field.get());
      std::optional<UnreducedInterval> joinedUnreduced = std::nullopt;
      bool sawFirst = false;
      for (const SourceRef &ref : refSet.getScalarValue()) {
        auto refValue = getRefValue(ref, value);
        joinedInterval = joinedInterval.join(refValue.getInterval());
        const auto &refUnreduced = refValue.getOptionalUnreducedInterval();
        if (!sawFirst) {
          joinedUnreduced = refUnreduced;
          sawFirst = true;
        } else {
          joinedUnreduced = mergeUnreducedIntervals(joinedUnreduced, refUnreduced);
        }
      }
      if (isBooleanType(value.getType())) {
        joinedInterval = joinedInterval.intersect(Interval::Boolean(field.get()));
        if (trackUnreducedIntervals) {
          joinedUnreduced = getBooleanUnreducedInterval(joinedInterval);
        }
      }
      ExpressionValue anyVal = createUnknownValue(value)
                                   .withInterval(joinedInterval)
                                   .withOptionalUnreducedInterval(joinedUnreduced);
      return LatticeValue(anyVal);
    }

    const SourceRef &ref = refSet.getSingleValue();
    auto stored = getRefValue(ref, value);
    if (auto read = value.getDefiningOp<MemberReadOp>(); read && hasRangedSelection(ref)) {
      stored = refineSelectedMember(read, std::move(stored));
    }
    if (isBooleanType(value.getType())) {
      stored = refineReducedInterval(
          stored, stored.getInterval().intersect(Interval::Boolean(field.get()))
      );
      if (trackUnreducedIntervals) {
        stored =
            stored.withOptionalUnreducedInterval(getBooleanUnreducedInterval(stored.getInterval()));
      }
    }
    if (isReadOp(value.getDefiningOp()) && !ref.getPath().empty() && !hasRangedSelection(ref) &&
        stored.getExpr() == getOrCreateSymbol(ref) &&
        !isUnwrittenRead(value.getDefiningOp(), ref, fn)) {
      // Storage summaries are flow-insensitive. Their unknown/merged location symbol
      // must not equate reads separated by a write, including after worklist revisits.
      stored = stored.withExpression(getOrCreateConcreteReadSymbol(value, ref));
    }
    return LatticeValue(stored);
  };
  for (unsigned opNum = 0; opNum < op->getNumOperands(); ++opNum) {
    Value val = op->getOperand(opNum);
    if (auto arg = llvm::dyn_cast<BlockArgument>(val)) {
      if (auto carried = getLoopCarriedValue(arg, op)) {
        updateComputedValue(getLatticeElement(arg), std::move(*carried));
      }
    }
    SourceRefLatticeValue refSet = getSourceRefState(val, true);
    if (initializesAggregate && llvm::isa<ArrayType, StructType, pod::PodType>(val.getType())) {
      for (const SourceRef &source : refSet.foldToScalar()) {
        pendingInitializer |= !awaitAggregateInitialization(source, op);
      }
    }
    if (refSet.isSingleValue()) {
      operandRefs.push_back(refSet.getSingleValue());
    } else {
      operandRefs.push_back(std::nullopt);
    }
    // First, lookup the operand value after it is initialized
    auto priorState = operands[opNum]->getValue();
    if (priorState.getScalarValue().getExpr() != nullptr) {
      operandVals.push_back(priorState);
      continue;
    }

    // Else, look up the stored value by `SourceRef`.
    // We only care about scalar type values here, so ignore aggregate storage values.
    Type valTy = val.getType();
    if (llvm::isa<ArrayType, StructType, pod::PodType>(valTy)) {
      ExpressionValue anyVal(field.get(), getOrCreateSymbol(val));
      operandVals.emplace_back(anyVal);
      continue;
    }

    std::optional<LatticeValue> resolvedValue;
    if (auto argument = llvm::dyn_cast<BlockArgument>(val)) {
      resolvedValue = LatticeValue(getRefValue(SourceRef(argument), val));
    } else {
      Operation *definition = val.getDefiningOp();
      if (isReadOp(definition) || isConstOp(definition)) {
        resolvedValue = resolveRefStateValue(val, refSet);
      } else {
        // Dependency sets erase the operation that produced a value. In particular,
        // a call returning `a + a` cannot inherit the exact value or interval of `a`.
        // Without an interval expression, keep an independent unknown SSA value.
        resolvedValue = LatticeValue(createUnknownValue(val));
      }
    }
    if (!resolvedValue.has_value()) {
      if (initializesAggregate && isReadOp(val.getDefiningOp())) {
        // An unresolved read may never publish. Keep its type bounds local to this
        // initializer. A constant will revisit the constructor with its exact value.
        operandVals.emplace_back(createUnknownValue(val));
        continue;
      }
      // We still return success so we can return overapproximated and partial
      // results to the user.
      return success();
    }
    operandVals.push_back(*resolvedValue);

    // Since we initialized a value that was not found in the before lattice,
    // update that value in the lattice so we can find it later, but we don't
    // need to propagate the changes, since we already have what we need.
    Lattice *operandLattice = getLatticeElement(val);
    if (Operation *definition = val.getDefiningOp(); definition && isReadOp(definition)) {
      computedIntervals.try_emplace(
          operandLattice, operandVals[opNum].getScalarValue().getInterval()
      );
    }
    (void)operandLattice->setValue(operandVals[opNum]);
  }

  if (pendingInitializer) {
    return success();
  }

  if (isReadOp(op) && op->getNumResults() == 1) {
    Value resultVal = op->getResult(0);
    if (llvm::isa<ArrayType, pod::PodType>(resultVal.getType())) {
      // SourceRef gives mutable reads independent storage. Copy the corresponding exact
      // expressions too, so a copied `a + b` is not replaced by a union of operand intervals.
      Value base = op->getOperand(0);
      SourceRefLatticeValue sources;
      if (base.getDefiningOp<arith::SelectOp>()) {
        // Select the allocation before indexing. An array select's shaped SourceRef
        // lattice can otherwise describe the individual elements instead of the row.
        for (Value candidate : getSelectedAggregateValues(base)) {
          (void)sources.update(SourceRefLatticeValue(getAggregateRoots(candidate, true).first));
        }
      } else {
        sources = getSourceRefState(base, true);
      }
      if (auto memberRead = llvm::dyn_cast<MemberReadOp>(op)) {
        auto member = memberRead.getMemberDefOp(tables);
        if (succeeded(member)) {
          auto selected = sources.referenceMember(*member);
          if (succeeded(selected)) {
            sources = selected->first;
          }
        }
      } else if (auto podRead = llvm::dyn_cast<pod::ReadPodOp>(op)) {
        auto selected = sources.referencePodRecord(podRead.getRecordNameAttr());
        if (succeeded(selected)) {
          sources = selected->first;
        }
      } else if (auto arrayRead = llvm::dyn_cast<ArrayAccessOpInterface>(op)) {
        auto selected = sources.extract(getArrayAccessIndices(arrayRead));
        if (succeeded(selected)) {
          sources = selected->first;
        }
      }
      if (sources.isScalar() && !sources.getScalarValue().empty()) {
        recordAggregateRead(llvm::cast<OpResult>(resultVal), sources.getScalarValue());
      }
    }
    if (!llvm::isa<ArrayType, StructType, pod::PodType>(resultVal.getType())) {
      auto resolvedValue = resolveRefStateValue(resultVal, getSourceRefState(resultVal));
      if (resolvedValue.has_value()) {
        updateComputedValue(results[0], resolvedValue->getScalarValue());
      }
    }
    return success();
  }

  // Now, the way we update is dependent on the type of the operation.
  if (isConstOp(op)) {
    llvm::DynamicAPInt constVal = getConst(op);
    llvm::SMTExprRef expr;
    if (isBoolConstOp(op)) {
      expr = createConstBoolExpr(constVal != 0);
    } else {
      expr = createConstBitvectorExpr(constVal);
    }

    ExpressionValue latticeVal(field.get(), expr, constVal);
    if (trackUnreducedIntervals) {
      latticeVal = latticeVal.withUnreducedInterval(UnreducedInterval(constVal, constVal));
    }
    propagateIfChanged(results[0], results[0]->setValue(latticeVal));
  } else if (isArithmeticOp(op)) {
    ExpressionValue result;
    if (operands.size() == 2) {
      result = performBinaryArithmetic(op, operandVals[0], operandVals[1]);
    } else {
      result = performUnaryArithmetic(op, operandVals[0]);
    }

    updateComputedValue(results[0], std::move(result));
  } else if (auto selectOp = llvm::dyn_cast<arith::SelectOp>(op)) {
    ExpressionValue result = selectValue(
        smtSolver, operandVals[0].getScalarValue(), operandVals[1].getScalarValue(),
        operandVals[2].getScalarValue()
    );
    updateComputedValue(results[0], std::move(result));
  } else if (EmitEqualityOp emitEq = llvm::dyn_cast<EmitEqualityOp>(op)) {
    Value lhsVal = emitEq.getLhs(), rhsVal = emitEq.getRhs();
    ExpressionValue lhsExpr = operandVals[0].getScalarValue();
    ExpressionValue rhsExpr = operandVals[1].getScalarValue();

    // Special handling for generalized (s - c0) * (s - c1) * ... * (s - cN) = 0 patterns.
    // These patterns enforce that s is one of c0, ..., cN.
    auto res = getGeneralizedDecompInterval(op, lhsVal, rhsVal);
    if (succeeded(res)) {
      for (Value signalVal : res->first) {
        applyInterval(emitEq, signalVal, res->second);
      }
    }

    ExpressionValue constraint = intersection(smtSolver, lhsExpr, rhsExpr);
    // Update the LHS and RHS to the same value, but restricted intervals
    // based on the constraints.
    const Interval &constrainInterval = constraint.getInterval();
    applyInterval(emitEq, lhsVal, constrainInterval);
    applyInterval(emitEq, rhsVal, constrainInterval);
  } else if (auto assertOp = llvm::dyn_cast<AssertOp>(op)) {
    Value cond = assertOp.getCondition();
    SmallVector<Region *, 2> arms;
    bool known = getConstraintPath(op, fn, arms);
    llvm::SaveAndRestore scope(assertionScope, arms.empty() ? nullptr : arms.front());
    applyInterval(assertOp, cond, Interval::True(field.get()));
    auto assertExpr = operandVals[0].getScalarValue();
    if (!arms.empty()) {
      const auto *expr = assertExpr.getExpr();
      if (!known) {
        // An enclosing CFG may bypass this block even when every known arm is taken.
        expr = smtSolver->mkOr(smtSolver->mkNot(getUnknownEntryGuard(op->getBlock())), expr);
      }
      for (Region *arm : arms) {
        expr = smtSolver->mkOr(smtSolver->mkNot(getAssertionGuard(arm, op)), expr);
      }
      // A skipped arm satisfies the implication even when the condition itself is false.
      assertExpr = ExpressionValue(
          expr, Interval::Boolean(field.get()), getDefaultUnreducedIntervalForType(cond.getType())
      );
    }
    // Revisiting an assertion replaces its provisional formula as its operands resolve.
    getLatticeElement(cond)->setAssertedCondition(assertExpr, op);
  } else if (auto writePod = llvm::dyn_cast<pod::WritePodOp>(op)) {
    Value pod = writePod.getPodRef();
    SourceRefLatticeValue podRefs = getSourceRefState(pod);
    std::optional<SourceRef> mergedRoot;
    bool mayMissBacking = !podRefs.isSingleValue();
    if (hasConditionalAggregateYields(pod.getDefiningOp())) {
      mergedRoot.emplace(llvm::cast<OpResult>(pod));
      auto backings = getForwardedAggregateRoots(pod, /*observeResult=*/false);
      // A single allocation is definite. A path into another object describes the
      // source of a copied POD, so its original field may still be unwritten.
      mayMissBacking = backings.size() != 1 || !backings.begin()->getPath().empty();
      (void)podRefs.update(SourceRefLatticeValue(std::move(backings)));
    }
    if (podRefs.isScalar()) {
      auto recordRefsRes = podRefs.referencePodRecord(writePod.getRecordNameAttr());
      ensure(succeeded(recordRefsRes), "could not create SourceRef child for pod write");
      SourceRefLatticeValue recordRefs = recordRefsRes->first;
      const bool conditionalWrite = dataflow::isInMaybeSkippedScfRegion(op);
      auto publish = [&](const SourceRef &target, const ExpressionValue &value) {
        // A conditional result itself receives the write whichever backing was selected.
        const bool mayMissTarget =
            mayMissBacking && (!mergedRoot || !target.isValidPrefix(*mergedRoot));
        recordRefWrite(target, value, op, conditionalWrite || mayMissTarget);
      };
      Type valueTy = writePod.getValue().getType();
      if (!llvm::isa<ArrayType, StructType, pod::PodType>(valueTy)) {
        ExpressionValue writeVal = operandVals[1].getScalarValue();
        for (const SourceRef &recordRef : recordRefs.getScalarValue()) {
          publish(recordRef, writeVal);
        }
      } else if (operandRefs[1].has_value()) {
        llvm::SmallVector<std::pair<SourceRef, ExpressionValue>> remappedWrites;
        for (const SourceRef &recordRef : recordRefs.getScalarValue()) {
          llvm::append_range(
              remappedWrites,
              getAggregateWrites(*operandRefs[1], recordRef, writePod.getValue(), op)
          );
        }
        for (const auto &[translatedRef, translatedVal] : remappedWrites) {
          publish(translatedRef, translatedVal);
        }
      }
    }
  } else if (auto writem = llvm::dyn_cast<MemberWriteOp>(op)) {
    const bool maySkipWrite = dataflow::isInMaybeSkippedScfRegion(op);
    // Update values stored in a member
    ExpressionValue writeVal = operandVals[1].getScalarValue();
    auto cmp = writem.getComponent();
    // We also need to update the interval on the assigned symbol
    SourceRefLatticeValue refSet = getSourceRefState(cmp);
    if (refSet.isSingleValue()) {
      auto memberDefRes = writem.getMemberDefOp(tables);
      if (succeeded(memberDefRes)) {
        SourceRefIndex idx(memberDefRes.value());
        auto memberRefRes = refSet.getSingleValue().createChild(idx);
        ensure(succeeded(memberRefRes), "could not create SourceRef child for member write");
        const SourceRef &memberRef = *memberRefRes;
        Type memberTy = writem.getVal().getType();
        if (!llvm::isa<ArrayType, StructType, pod::PodType>(memberTy)) {
          // Simple scalar update
          recordRefWrite(memberRef, writeVal, op, maySkipWrite);
        } else {
          // Map the intervals of aggregates to the written member
          std::optional<SourceRef> rhsPrefix;
          if (operandRefs[1].has_value() && operandRefs[1]->isRooted()) {
            rhsPrefix = operandRefs[1];
          } else if (auto blockArg = llvm::dyn_cast<BlockArgument>(writem.getVal())) {
            rhsPrefix = SourceRef(blockArg);
          } else if (auto result = llvm::dyn_cast<OpResult>(writem.getVal())) {
            rhsPrefix = SourceRef(result);
          }

          if (rhsPrefix.has_value()) {
            for (const auto &[translatedRef, translatedVal] :
                 getAggregateWrites(*rhsPrefix, memberRef, writem.getVal(), op)) {
              recordRefWrite(translatedRef, translatedVal, op, maySkipWrite);
            }
          }
        }
      }
    }
  } else if (auto insert = llvm::dyn_cast<InsertArrayOp>(op)) {
    visitArrayInsert(insert);
  } else if (auto writeArr = llvm::dyn_cast<WriteArrayOp>(op)) {
    ExpressionValue writeVal = operandVals.back().getScalarValue();
    auto recordArrayWrite = [&](const SourceRef &target, bool mayBeSkipped) {
      if (llvm::isa<ArrayType, StructType, pod::PodType>(writeArr.getRvalue().getType())) {
        recordAggregateArrayWrite(writeArr.getRvalue(), target, op, mayBeSkipped);
      } else {
        recordRefWrite(target, writeVal, op, mayBeSkipped);
      }
    };
    auto arrayRef = getArrayAccessRef(writeArr);
    // A non-singleton range may miss each candidate even when the operation always executes.
    const bool maySkipWrite = dataflow::isInMaybeSkippedScfRegion(op) ||
                              (succeeded(arrayRef) && hasNonSingletonRange(*arrayRef));
    if (succeeded(arrayRef)) {
      recordArrayWrite(*arrayRef, maySkipWrite);
    }

    // The merged result received the write above. Live yields determine which backing
    // allocations also receive it, and whether a particular allocation can be missed.
    Value array = writeArr.getArrRef();
    SourceRefLatticeValue arrayVals =
        hasConditionalAggregateYields(array.getDefiningOp())
            ? SourceRefLatticeValue(getForwardedAggregateRoots(array, /*observeResult=*/false))
            : getSourceRefState(array);
    if (arrayVals.isScalar()) {
      SourceRef::Path indices = getArrayAccessIndices(writeArr);
      auto targetRefsRes = arrayVals.extract(indices);
      ensure(succeeded(targetRefsRes), "could not create SourceRef child for array write");
      auto [targetRefs, _] = *targetRefsRes;
      ensure(targetRefs.isScalar(), "array write must resolve to scalar references");
      for (const SourceRef &ref : targetRefs.getScalarValue()) {
        // The SSA array itself is a definite target even if it also has possible aliases.
        if (failed(arrayRef) || ref != *arrayRef) {
          recordArrayWrite(ref, maySkipWrite || !targetRefs.isSingleValue());
        }
      }
    }
  } else if (auto createArray = llvm::dyn_cast<CreateArrayOp>(op)) {
    const auto &elements = createArray.getElements();
    ArrayType arrayTy = createArray.getType();
    Type elemTy = arrayTy.getElementType();

    if (!elements.empty() && !llvm::isa<ArrayType, StructType, pod::PodType>(elemTy)) {
      ensure(arrayTy.hasStaticShape(), "array.new with explicit elements must have static shape");
      ensure(
          std::cmp_equal(elements.size(), arrayTy.getNumElements()),
          "array.new explicit initializer length must match array shape"
      );

      array::ArrayIndexGen indexGen = array::ArrayIndexGen::from(arrayTy);
      OpResult arrayRes = createArray->getResult(0);
      for (unsigned i = 0; i < elements.size(); ++i) {
        auto maybeIndices = indexGen.delinearize(i, op->getContext());
        ensure(maybeIndices.has_value(), "could not delinearize array.new element index");

        SourceRef::Path path;
        path.reserve(maybeIndices->size());
        for (Attribute attr : *maybeIndices) {
          auto idxAttr = llvm::dyn_cast<IntegerAttr>(attr);
          ensure(idxAttr != nullptr, "array.new delinearize should produce integer attributes");
          path.emplace_back(integerAttrToDynamicAPInt(idxAttr));
        }

        recordRefWrite(SourceRef(arrayRes, std::move(path)), operandVals[i].getScalarValue(), op);
      }
    } else if (!elements.empty()) {
      ensure(arrayTy.hasStaticShape(), "aggregate array.new initializer requires static shape");
      array::ArrayIndexGen indexGen = array::ArrayIndexGen::from(arrayTy);
      SourceRef arrayRoot(llvm::cast<OpResult>(createArray.getResult()));
      llvm::SmallVector<std::pair<SourceRef, ExpressionValue>> remappedWrites;
      for (auto [i, element] : llvm::enumerate(elements)) {
        SourceRefLatticeValue elementRefs = getSourceRefState(element, true);
        if (!elementRefs.isSingleValue()) {
          continue;
        }
        auto maybeIndices = indexGen.delinearize(checkedCast<int64_t>(i), op->getContext());
        ensure(maybeIndices.has_value(), "could not delinearize aggregate array.new index");
        SourceRef elementTarget = arrayRoot;
        for (Attribute attr : *maybeIndices) {
          auto child = elementTarget.createChild(
              SourceRefIndex(integerAttrToDynamicAPInt(llvm::cast<IntegerAttr>(attr)))
          );
          ensure(succeeded(child), "could not create aggregate array element SourceRef");
          elementTarget = *child;
        }
        llvm::append_range(
            remappedWrites,
            getAggregateWrites(elementRefs.getSingleValue(), elementTarget, element, op)
        );
      }
      for (const auto &[translatedRef, translatedVal] : remappedWrites) {
        recordRefWrite(translatedRef, translatedVal, op);
      }
    }
  } else if (auto newPod = llvm::dyn_cast<pod::NewPodOp>(op)) {
    SourceRef podRoot(llvm::cast<OpResult>(newPod.getResult()));
    for (auto [idx, record] : llvm::enumerate(newPod.getInitializedRecordValues())) {
      auto recordRef =
          podRoot.createChild(SourceRefIndex(StringAttr::get(op->getContext(), record.name)));
      ensure(succeeded(recordRef), "could not create SourceRef child for pod initializer");
      if (!llvm::isa<ArrayType, StructType, pod::PodType>(record.value.getType())) {
        recordRefWrite(*recordRef, operandVals[idx].getScalarValue(), op);
        continue;
      }

      SourceRefLatticeValue sourceRefs = getSourceRefState(record.value, true);
      if (!sourceRefs.isSingleValue()) {
        continue;
      }
      for (const auto &[translatedRef, translatedVal] :
           getAggregateWrites(sourceRefs.getSingleValue(), *recordRef, record.value, op)) {
        recordRefWrite(translatedRef, translatedVal, op);
      }
    }
  } else if (
      auto intToFelt = dyn_cast<IntToFeltOp>(op);
      intToFelt && intToFelt.getOverflow() != cast::OverflowSemantics::ASSERT &&
      !intToFelt.getValue().getType().isInteger(1)
  ) {
    // Non-assert casts can change the value non-monotonically (other than boolean inputs which
    // cannot overflow and retain their relation in the cast case below). Forget the operand
    // relation, but initialize the result so sparse dataflow visits its users.
    propagateIfChanged(results[0], results[0]->setValue(createUnknownValue(intToFelt.getResult())));
  } else if (
      auto feltToIndex = dyn_cast<FeltToIndexOp>(op);
      feltToIndex && feltToIndex.getOverflow() != cast::OverflowSemantics::ASSERT
  ) {
    // See the IntToFeltOp case above.
    propagateIfChanged(results[0], results[0]->setValue(createUnknownValue(op->getResult(0))));
  } else if (isa<IntToFeltOp, FeltToIndexOp>(op)) {
    // Casts don't modify the intervals, but they do modify the SMT types.
    ExpressionValue expr = operandVals[0].getScalarValue();
    // We treat all ints and indexes as felts with the exception of comparison
    // results, which are bools. So if `expr` is a bool, this cast needs to
    // upcast to a felt.
    if (expr.isBoolSort(smtSolver)) {
      expr = boolToFelt(smtSolver, expr, field.get().bitWidth());
    }
    propagateIfChanged(results[0], results[0]->setValue(expr));
  } else if (isa<scf::YieldOp, scf::ConditionOp>(op)) {
    Operation *parent = op->getParentOp();
    OperandRange forwarded = op->getOperands();
    if (auto condition = dyn_cast<scf::ConditionOp>(op)) {
      forwarded = condition.getArgs();
    } else if (isa<scf::WhileOp>(parent)) {
      // A while yield feeds the next iteration. Only scf.condition forwards loop results,
      // which can have a different arity and order from the backedge operands.
      return success();
    }
    auto forwardedVals = ArrayRef(operandVals).take_back(forwarded.size());

    // Bind scalar yielded values to the corresponding parent results.
    for (unsigned idx = 0; idx < forwarded.size(); ++idx) {
      Value parentRes = parent->getResult(idx);
      Lattice *resLattice = getLatticeElement(parentRes);
      // Merge with the existing value, if present (e.g., another branch)
      // has possible value that must be merged.
      ExpressionValue exprVal = resLattice->getValue().getScalarValue();
      ExpressionValue newResVal = forwardedVals[idx].getScalarValue();
      if (auto loopOp = llvm::dyn_cast<LoopLikeOpInterface>(parent)) {
        // We overapproximate for loops because we aren't going to try to track trip count.
        newResVal = ExpressionValue(getOrCreateSymbol(parentRes), Interval::Entire(field.get()));
      }
      if (exprVal.getExpr() != nullptr) {
        newResVal =
            exprVal.withInterval(exprVal.getInterval().join(newResVal.getInterval()))
                .withOptionalUnreducedInterval(mergeUnreducedIntervals(
                    exprVal.getOptionalUnreducedInterval(), newResVal.getOptionalUnreducedInterval()
                ));
      } else {
        newResVal = ExpressionValue(
            getOrCreateSymbol(parentRes), newResVal.getInterval(),
            newResVal.getOptionalUnreducedInterval()
        );
      }
      propagateIfChanged(resLattice, resLattice->setValue(newResVal));
    }

    if (hasConditionalAggregateYields(parent)) {
      recordConditionalAggregateYields(op);
      return success();
    }

    // Aggregate intervals are tracked in `writeResults`, so remap writes
    // rooted at each yielded aggregate onto the corresponding result.
    for (unsigned idx = 0; idx < forwarded.size(); ++idx) {
      Value parentRes = parent->getResult(idx);
      if (!llvm::isa<ArrayType, StructType, pod::PodType>(parentRes.getType())) {
        continue;
      }

      SmallVector<Value, 2> sources {forwarded[idx]};
      auto loop = getFreshAggregateLoop(parentRes);
      if (loop) {
        auto trips = loop.getStaticTripCount();
        if (trips && trips->isZero()) {
          continue;
        }
        if (!trips) {
          sources.push_back(loop.getInitArgs()[idx]);
        }
      }

      SourceRef resultRef(llvm::cast<OpResult>(parentRes));
      llvm::MapVector<SourceRef, std::pair<ExpressionValue, size_t>> remappedWrites;
      SourceRefSet possiblyUnwritten;
      size_t alternatives = 0;
      // Join all possible sources before replacing this yield's publication for each leaf.
      for (Value source : sources) {
        SourceRefLatticeValue refs = getSourceRefState(source, true);
        if (!refs.isScalar() || refs.getScalarValue().empty()) {
          ++alternatives;
          continue;
        }
        for (const SourceRef &ref : refs.getScalarValue()) {
          ++alternatives;
          for (const auto &[translatedRef, translatedVal] : getAggregateWrites(
                   ref, resultRef, source, op, loop ? &possiblyUnwritten : nullptr
               )) {
            auto [it, inserted] = remappedWrites.try_emplace(translatedRef, translatedVal, 1);
            if (inserted) {
              continue;
            }
            auto &[previous, count] = it->second;
            ++count;
            previous = joinStoredValues(translatedRef, previous, translatedVal);
          }
        }
      }
      for (auto &[translatedRef, leaf] : remappedWrites) {
        auto &[value, count] = leaf;
        const bool mayBeUnwritten =
            loop && (count != alternatives || possiblyUnwritten.contains(translatedRef));
        // The loop materializes its result before its users; distinct branch yields retain
        // their own publications, even when they share a parent result.
        recordRefWrite(translatedRef, value, loop ? parent : op, mayBeUnwritten);
      }
    }
  } else if (
      // We do not need to explicitly handle read ops since they are resolved at the operand value
      // step where `SourceRef`s are queries.
      !isReadOp(op)
      // We do not currently handle return ops as the analysis is currently limited to constrain
      // functions, which return no value.
      && !isReturnOp(op)
      // The analysis ignores definition ops.
      && !isDefinitionOp(op)
      // We do not need to analyze storage creation directly.
      && !llvm::isa<CreateArrayOp, CreateStructOp, pod::NewPodOp, NonDetOp>(op)
  ) {
    op->emitWarning("unhandled operation, analysis may be incomplete").report();
  }

  if (initializesAggregate || llvm::isa<CreateStructOp>(op)) {
    markAggregateInitialized(op->getResult(0));
  }
  return success();
}

llvm::SMTExprRef IntervalDataFlowAnalysis::getOrCreateSymbol(const SourceRef &r) {
  auto it = refSymbols.find(r);
  if (it != refSymbols.end()) {
    return it->second;
  }
  std::string name = symbolNamespace + "ref." + std::to_string(refSymbols.size());
  llvm::SMTExprRef sym = createSymbol(r.getType(), name.c_str());
  refSymbols[r] = sym;
  return sym;
}

llvm::SMTExprRef IntervalDataFlowAnalysis::createSymbol(mlir::Type ty, const char *name) const {
  if (isBooleanType(ty)) {
    return smtSolver->mkSymbol(name, smtSolver->getBoolSort());
  }
  return field.get().createSymbol(smtSolver, name);
}

llvm::SMTExprRef IntervalDataFlowAnalysis::getOrCreateSymbol(Value val) {
  auto it = valueSymbols.find(val);
  if (it != valueSymbols.end()) {
    return it->second;
  }
  std::string name = symbolNamespace + "value." + std::to_string(valueSymbols.size());
  llvm::SMTExprRef sym = createSymbol(val.getType(), name.c_str());
  valueSymbols[val] = sym;
  return sym;
}

llvm::SMTExprRef
IntervalDataFlowAnalysis::getOrCreateConcreteReadSymbol(Value value, const SourceRef &ref) {
  ReadRun run = getReadRun(value);
  auto &families = concreteReadSymbols[{ref, run.candidateHash}];
  auto &symbols = families[run.family];
  if (auto it = symbols.find(run.start); it != symbols.end()) {
    return getOrCreateSymbol(it->second);
  }
  Value representative = value;
  for (const auto &[family, other] : families) {
    if (family == run.family) {
      continue;
    }
    auto match = llvm::find_if(other, [&](const auto &entry) {
      return haveSameReadValue(value, entry.second);
    });
    if (match != other.end()) {
      representative = match->second;
      break;
    }
  }
  symbols.try_emplace(run.start, representative);
  return getOrCreateSymbol(representative);
}

llvm::SMTExprRef IntervalDataFlowAnalysis::getOrCreateInverseSymbol(Operation *op) {
  auto it = inverseSymbols.find(op);
  if (it != inverseSymbols.end()) {
    return it->second;
  }
  std::string name = symbolNamespace + "inverse." + std::to_string(inverseSymbols.size());
  llvm::SMTExprRef sym = field.get().createSymbol(smtSolver, name.c_str());
  inverseSymbols[op] = sym;
  return sym;
}

llvm::DynamicAPInt IntervalDataFlowAnalysis::getConst(Operation *op) const {
  ensure(isConstOp(op), "op is not a const op");

  // NOTE: I think clang-format makes these hard to read by default
  // clang-format off
  llvm::DynamicAPInt fieldConst = TypeSwitch<Operation *, llvm::DynamicAPInt>(op)
      .Case<FeltConstantOp>([&](auto feltConst) {
        // Preserve felt.const's declared-field meaning before reduction in the analysis field.
        // Fieldless literals instead use the raw fallback, as in SourceRef::getConstantValue.
        return field.get().reduce(feltConst.getValue().getReducedValueOrRaw());
      })
      .Case<arith::ConstantIndexOp>([&](auto indexConst) {
        return DynamicAPInt(indexConst.value());
      })
      .Case<arith::ConstantIntOp>([&](auto intConst) {
        auto valAttr = dyn_cast<IntegerAttr>(intConst.getValue());
        ensure(valAttr != nullptr, "arith::ConstantIntOp must have an IntegerAttr as its value");
        return integerAttrToDynamicAPInt(valAttr);
      })
      .Default([](auto *illegalOp) {
        std::string err;
        debug::Appender(err) << "unhandled getConst case: " << *illegalOp;
        llvm::report_fatal_error(Twine(err));
        return llvm::DynamicAPInt();
      });
  // clang-format on
  return fieldConst;
}

ExpressionValue IntervalDataFlowAnalysis::performBinaryArithmetic(
    Operation *op, const LatticeValue &a, const LatticeValue &b
) {
  ensure(isArithmeticOp(op), "is not arithmetic op");

  auto lhs = a.getScalarValue(), rhs = b.getScalarValue();
  ensure(lhs.getExpr(), "cannot perform arithmetic over null lhs smt expr");
  ensure(rhs.getExpr(), "cannot perform arithmetic over null rhs smt expr");

  // clang-format off
  auto res = TypeSwitch<Operation *, ExpressionValue>(op)
                 .Case<AddFeltOp>([&](auto) { return add(smtSolver, lhs, rhs); })
                 .Case<SubFeltOp>([&](auto) { return sub(smtSolver, lhs, rhs); })
                 .Case<MulFeltOp>([&](auto) { return mul(smtSolver, lhs, rhs); })
                 .Case<DivFeltOp>([&](auto) {
                   return div(smtSolver, op, lhs, rhs, getOrCreateInverseSymbol(op));
                 })
                 .Case<UnsignedIntDivFeltOp>([&](auto) {return uintDiv(smtSolver, op, lhs, rhs); })
                 .Case<SignedIntDivFeltOp>([&](auto) {return sintDiv(smtSolver, op, lhs, rhs); })
                 .Case<UnsignedModFeltOp>([&](auto) { return mod(smtSolver, lhs, rhs); })
                 .Case<SignedModFeltOp>([&](auto) { return sintMod(smtSolver, lhs, rhs); })
                 .Case<AndFeltOp>([&](auto) { return bitAnd(smtSolver, lhs, rhs); })
                 .Case<OrFeltOp>([&](auto) { return bitOr(smtSolver, lhs, rhs); })
                 .Case<XorFeltOp, arith::XOrIOp>([&](auto) { return bitXor(smtSolver, lhs, rhs); })
                 .Case<ShlFeltOp>([&](auto) { return shiftLeft(smtSolver, lhs, rhs); })
                 .Case<ShrFeltOp>([&](auto) { return shiftRight(smtSolver, lhs, rhs); })
                 .Case<CmpOp>([&](auto cmpOp) { return cmp(smtSolver, cmpOp, lhs, rhs); })
                 .Case<AndBoolOp>([&](auto) { return boolAnd(smtSolver, lhs, rhs); })
                 .Case<OrBoolOp>([&](auto) { return boolOr(smtSolver, lhs, rhs); })
                 .Case<XorBoolOp>([&](auto) { return boolXor(smtSolver, lhs, rhs); })
  .Default([&](auto *unsupported) {
    unsupported
        ->emitError(
            "unsupported binary arithmetic operation"
        )
        .report();
    return ExpressionValue();
  });
  // clang-format on

  ensure(res.getExpr(), "arithmetic produced null smt expr");
  return res;
}

ExpressionValue
IntervalDataFlowAnalysis::performUnaryArithmetic(Operation *op, const LatticeValue &a) {
  ensure(isArithmeticOp(op), "is not arithmetic op");

  auto val = a.getScalarValue();
  ensure(val.getExpr(), "cannot perform arithmetic over null smt expr");

  auto res = TypeSwitch<Operation *, ExpressionValue>(op)
                 .Case<NegFeltOp>([&](auto) { return neg(smtSolver, val); })
                 .Case<NotFeltOp>([&](auto) { return notOp(smtSolver, val); })
                 .Case<NotBoolOp>([&](auto) { return boolNot(smtSolver, val); })
                 // The inverse op is currently overapproximated
                 .Case<InvFeltOp>([&](auto inv) {
    return fallbackUnaryOp(smtSolver, inv, val, getOrCreateInverseSymbol(inv));
  }).Default([&](auto *unsupported) {
    unsupported
        ->emitWarning(
            "unsupported unary arithmetic operation, defaulting to over-approximated interval"
        )
        .report();
    return fallbackUnaryOp(smtSolver, unsupported, val, nullptr);
  });

  ensure(res.getExpr(), "arithmetic produced null smt expr");
  return res;
}

void IntervalDataFlowAnalysis::applyInterval(Operation *valUser, Value val, Interval newInterval) {
  Lattice *valLattice = getLatticeElement(val);
  ExpressionValue oldLatticeVal = valLattice->getValue().getScalarValue();
  // Intersect with the current value to accumulate restrictions across constraints.
  Interval intersection = oldLatticeVal.getInterval().intersect(newInterval);
  // Still visit an outer operand to discover equal read symbols, but its bounds must
  // hold even when the assertion's arm is skipped.
  bool inScope = !assertionScope || assertionScope->isAncestor(val.getParentRegion());
  ExpressionValue newLatticeVal =
      inScope ? refineReducedInterval(oldLatticeVal, intersection) : oldLatticeVal;
  ChangeResult changed =
      inScope ? setRefinedValue(valUser, valLattice, newLatticeVal) : ChangeResult::NoChange;

  if (auto blockArg = llvm::dyn_cast<BlockArgument>(val)) {
    auto fnOp = dyn_cast<FuncDefOp>(blockArg.getOwner()->getParentOp());

    // Apply the interval from the constrain function inputs to the compute function inputs
    if (inScope && propagateInputConstraints && fnOp && fnOp.isStructConstrain() &&
        blockArg.getArgNumber() > 0 && !newInterval.isEntire()) {
      auto structOp = fnOp->getParentOfType<StructDefOp>();
      FuncDefOp computeFn = structOp.getComputeFuncOp();
      BlockArgument computeArg = computeFn.getArgument(blockArg.getArgNumber() - 1);
      Lattice *computeEntryLattice = getLatticeElement(computeArg);

      SourceRef ref(computeArg);
      ExpressionValue newArgVal(
          getOrCreateSymbol(ref), newInterval,
          trackUnreducedIntervals ? std::optional<UnreducedInterval>(newInterval.firstUnreduced())
                                  : std::nullopt
      );
      propagateIfChanged(
          computeEntryLattice, setRefinedValue(valUser, computeEntryLattice, newArgVal)
      );
    }
  }

  // Now we descend into val's operands, if it has any.
  Operation *definingOp = val.getDefiningOp();
  if (!definingOp) {
    propagateIfChanged(valLattice, changed);
    return;
  }

  // A copied read can still denote exactly the original signal. Preserve interval reporting
  // for that signal only when the SMT expressions are identical; one dependency alone does
  // not imply equality (for example, a copy of `a + a` still only depends on `a`).
  if (isReadOp(definingOp) && newLatticeVal.getExpr()) {
    auto dependencies = SourceRefAnalysis::getDependencyState(_dataflowSolver, val);
    const auto *observed = newLatticeVal.getExpr();
    const auto *sort = smtSolver->getSort(observed);
    for (const SourceRef &ref : dependencies.foldToScalar()) {
      // Select predicates can influence a read while having a different sort from its value.
      const auto *symbol = getOrCreateSymbol(ref);
      if (*sort == *smtSolver->getSort(symbol) && *observed == *symbol) {
        readResults[ref].insert(valLattice);
      }
    }
  }

  const Field &f = field.get();

  // This is a rules-based operation. If we have a rule for a given operation,
  // then we can make some kind of update, otherwise we leave the intervals
  // as is.
  // - First we'll define all the rules so the type switch can be less messy

  // cmp.<pred> restricts each side of the comparison if the result is known.
  auto cmpCase = [&](CmpOp cmpOp) {
    // Cmp output range is [0, 1], so in order to do something, we must have newInterval
    // either "true" (1) or "false" (0).
    // -- In the case of a contradictory circuit, however, the cmp result is allowed
    // to be empty.
    ensure(
        newInterval.isBoolean() || newInterval.isEmpty(),
        "new interval for CmpOp is not boolean or empty"
    );
    if (!newInterval.isDegenerate()) {
      // The comparison result is unknown, so we can't update the operand ranges
      return;
    }

    bool cmpTrue = newInterval.rhs() == f.one();

    Value lhs = cmpOp.getLhs(), rhs = cmpOp.getRhs();
    auto lhsLat = getLatticeElement(lhs), rhsLat = getLatticeElement(rhs);
    ExpressionValue lhsExpr = lhsLat->getValue().getScalarValue(),
                    rhsExpr = rhsLat->getValue().getScalarValue();

    Interval newLhsInterval, newRhsInterval;
    const Interval &lhsInterval = lhsExpr.getInterval();
    const Interval &rhsInterval = rhsExpr.getInterval();

    FeltCmpPredicate pred = cmpOp.getPredicate();
    // predicate cases
    auto eqCase = [&]() {
      return (pred == FeltCmpPredicate::EQ && cmpTrue) ||
             (pred == FeltCmpPredicate::NE && !cmpTrue);
    };
    auto neCase = [&]() {
      return (pred == FeltCmpPredicate::NE && cmpTrue) ||
             (pred == FeltCmpPredicate::EQ && !cmpTrue);
    };
    auto ltCase = [&]() {
      return (pred == FeltCmpPredicate::LT && cmpTrue) ||
             (pred == FeltCmpPredicate::GE && !cmpTrue);
    };
    auto leCase = [&]() {
      return (pred == FeltCmpPredicate::LE && cmpTrue) ||
             (pred == FeltCmpPredicate::GT && !cmpTrue);
    };
    auto gtCase = [&]() {
      return (pred == FeltCmpPredicate::GT && cmpTrue) ||
             (pred == FeltCmpPredicate::LE && !cmpTrue);
    };
    auto geCase = [&]() {
      return (pred == FeltCmpPredicate::GE && cmpTrue) ||
             (pred == FeltCmpPredicate::LT && !cmpTrue);
    };

    // new intervals based on case
    if (eqCase()) {
      newLhsInterval = newRhsInterval = lhsInterval.intersect(rhsInterval);
    } else if (neCase()) {
      if (lhsInterval.isDegenerate() && rhsInterval.isDegenerate() && lhsInterval == rhsInterval) {
        // In this case, we know lhs and rhs cannot satisfy this assertion, so they have
        // an empty value range.
        newLhsInterval = newRhsInterval = Interval::Empty(f);
      } else if (lhsInterval.isDegenerate()) {
        // rhs must not overlap with lhs
        newLhsInterval = lhsInterval;
        newRhsInterval = rhsInterval.difference(lhsInterval);
      } else if (rhsInterval.isDegenerate()) {
        // lhs must not overlap with rhs
        newLhsInterval = lhsInterval.difference(rhsInterval);
        newRhsInterval = rhsInterval;
      } else {
        // Leave unchanged
        newLhsInterval = lhsInterval;
        newRhsInterval = rhsInterval;
      }
    } else if (ltCase()) {
      newLhsInterval = lhsInterval.toUnreduced().computeLTPart(rhsInterval.toUnreduced()).reduce(f);
      newRhsInterval = rhsInterval.toUnreduced().computeGEPart(lhsInterval.toUnreduced()).reduce(f);
    } else if (leCase()) {
      newLhsInterval = lhsInterval.toUnreduced().computeLEPart(rhsInterval.toUnreduced()).reduce(f);
      newRhsInterval = rhsInterval.toUnreduced().computeGTPart(lhsInterval.toUnreduced()).reduce(f);
    } else if (gtCase()) {
      newLhsInterval = lhsInterval.toUnreduced().computeGTPart(rhsInterval.toUnreduced()).reduce(f);
      newRhsInterval = rhsInterval.toUnreduced().computeLEPart(lhsInterval.toUnreduced()).reduce(f);
    } else if (geCase()) {
      newLhsInterval = lhsInterval.toUnreduced().computeGEPart(rhsInterval.toUnreduced()).reduce(f);
      newRhsInterval = rhsInterval.toUnreduced().computeLTPart(lhsInterval.toUnreduced()).reduce(f);
    } else {
      cmpOp->emitWarning("unhandled cmp predicate").report();
      return;
    }

    // Now we recurse to each operand
    applyInterval(cmpOp, lhs, newLhsInterval);
    applyInterval(cmpOp, rhs, newRhsInterval);
  };

  // Multiplication cases:
  // - If the result of a multiplication is non-zero, then both operands must be
  // non-zero.
  // - If one operand is a constant, we can propagate the new interval when multiplied
  // by the multiplicative inverse of the constant.
  auto mulCase = [&](MulFeltOp mulOp) {
    // We check for the constant case first.
    auto constCase = [&](FeltConstantOp constOperand, Value multiplicand) {
      DynamicAPInt constVal = getConst(constOperand);
      if (constVal == 0) {
        // There's no inverse for zero, so we do nothing.
        return;
      }
      Interval updatedInterval = newInterval * Interval::Degenerate(f, f.inv(constVal));
      applyInterval(mulOp, multiplicand, updatedInterval);
    };

    Value lhs = mulOp.getLhs(), rhs = mulOp.getRhs();

    auto lhsConstOp = dyn_cast_if_present<FeltConstantOp>(lhs.getDefiningOp());
    auto rhsConstOp = dyn_cast_if_present<FeltConstantOp>(rhs.getDefiningOp());
    // If both are consts, we don't need to do anything
    if (lhsConstOp && rhsConstOp) {
      return;
    } else if (lhsConstOp) {
      constCase(lhsConstOp, rhs);
      return;
    } else if (rhsConstOp) {
      constCase(rhsConstOp, lhs);
      return;
    }

    // Otherwise, try to propagate non-zero information.
    auto zeroInt = Interval::Degenerate(f, f.zero());
    if (newInterval.intersect(zeroInt).isNotEmpty()) {
      // The multiplication may be zero, so we can't reduce the operands to be non-zero
      return;
    }

    auto lhsLat = getLatticeElement(lhs), rhsLat = getLatticeElement(rhs);
    ExpressionValue lhsExpr = lhsLat->getValue().getScalarValue(),
                    rhsExpr = rhsLat->getValue().getScalarValue();
    Interval newLhsInterval = lhsExpr.getInterval().difference(zeroInt);
    Interval newRhsInterval = rhsExpr.getInterval().difference(zeroInt);
    applyInterval(mulOp, lhs, newLhsInterval);
    applyInterval(mulOp, rhs, newRhsInterval);
  };

  auto addCase = [&](AddFeltOp addOp) {
    Value lhs = addOp.getLhs(), rhs = addOp.getRhs();
    Lattice *lhsLat = getLatticeElement(lhs), *rhsLat = getLatticeElement(rhs);
    ExpressionValue lhsVal = lhsLat->getValue().getScalarValue();
    ExpressionValue rhsVal = rhsLat->getValue().getScalarValue();

    const Interval &currLhsInt = lhsVal.getInterval(), &currRhsInt = rhsVal.getInterval();

    Interval derivedLhsInt = newInterval - currRhsInt;
    Interval derivedRhsInt = newInterval - currLhsInt;

    Interval finalLhsInt = currLhsInt.intersect(derivedLhsInt);
    Interval finalRhsInt = currRhsInt.intersect(derivedRhsInt);

    applyInterval(addOp, lhs, finalLhsInt);
    applyInterval(addOp, rhs, finalRhsInt);
  };

  auto subCase = [&](SubFeltOp subOp) {
    Value lhs = subOp.getLhs(), rhs = subOp.getRhs();
    Lattice *lhsLat = getLatticeElement(lhs), *rhsLat = getLatticeElement(rhs);
    ExpressionValue lhsVal = lhsLat->getValue().getScalarValue();
    ExpressionValue rhsVal = rhsLat->getValue().getScalarValue();

    const Interval &currLhsInt = lhsVal.getInterval(), &currRhsInt = rhsVal.getInterval();

    Interval derivedLhsInt = newInterval + currRhsInt;
    Interval derivedRhsInt = currLhsInt - newInterval;

    Interval finalLhsInt = currLhsInt.intersect(derivedLhsInt);
    Interval finalRhsInt = currRhsInt.intersect(derivedRhsInt);

    applyInterval(subOp, lhs, finalLhsInt);
    applyInterval(subOp, rhs, finalRhsInt);
  };

  auto selectCase = [&](arith::SelectOp selectOp) {
    Value cond = selectOp.getCondition();
    Value trueVal = selectOp.getTrueValue();
    Value falseVal = selectOp.getFalseValue();

    ExpressionValue condExpr = getLatticeElement(cond)->getValue().getScalarValue();
    ExpressionValue trueExpr = getLatticeElement(trueVal)->getValue().getScalarValue();
    ExpressionValue falseExpr = getLatticeElement(falseVal)->getValue().getScalarValue();

    const Interval &condInterval = condExpr.getInterval();
    if (condInterval.isDegenerate() && condInterval.rhs() == f.one()) {
      applyInterval(selectOp, trueVal, newInterval);
      return;
    }
    if (condInterval.isDegenerate() && condInterval.rhs() == f.zero()) {
      applyInterval(selectOp, falseVal, newInterval);
      return;
    }

    Interval trueOverlap = trueExpr.getInterval().intersect(newInterval);
    Interval falseOverlap = falseExpr.getInterval().intersect(newInterval);
    bool truePossible = trueOverlap.isNotEmpty();
    bool falsePossible = falseOverlap.isNotEmpty();

    if (truePossible && !falsePossible) {
      applyInterval(selectOp, cond, Interval::True(f));
      applyInterval(selectOp, trueVal, newInterval);
      return;
    }
    if (!truePossible && falsePossible) {
      applyInterval(selectOp, cond, Interval::False(f));
      applyInterval(selectOp, falseVal, newInterval);
      return;
    }
    if (!truePossible && !falsePossible) {
      applyInterval(selectOp, cond, Interval::Empty(f));
    }
  };

  auto propagateRead = [&](const SourceRef &ref) {
    if (!hasRangedSelection(ref)) {
      readResults[ref].insert(valLattice);
    }
    ReadRun run = getReadRun(val);
    auto &families = refinementReaders[run.candidateHash];
    families[run.family].insert(valLattice);
    auto &leader = getLatticeElement(run.start)->readRefinements;
    if (!leader) {
      leader = std::make_shared<Lattice::ReadRefinements>();
    }
    valLattice->readRefinements = leader;
    auto &group = *leader;
    group.readers.insert(valLattice);

    Interval shared = newLatticeVal.getInterval();
    SmallVector<std::pair<Lattice *, bool>> otherAliases;
    Region *scope = families.size() > 1 ? getReadScope(val) : nullptr;
    for (const auto &[family, candidates] : families) {
      if (family == run.family) {
        continue;
      }
      for (Lattice *reader : candidates) {
        if (haveSameReadValue(val, reader->getAnchor())) {
          // Bounds flow into nested arms. The equality of the reads holds in either direction.
          Region *otherScope = getReadScope(reader->getAnchor());
          if (!otherScope || otherScope->isAncestor(val.getParentRegion())) {
            shared = shared.intersect(reader->getValue().getScalarValue().getInterval());
          }
          otherAliases.emplace_back(
              reader, !scope || scope->isAncestor(reader->getAnchor().getParentRegion())
          );
        }
      }
    }

    auto refine = [&](Lattice *reader) {
      const ExpressionValue &prior = reader->getValue().getScalarValue();
      ExpressionValue refined = refineReducedInterval(prior, prior.getInterval().intersect(shared));
      propagateIfChanged(reader, setRefinedValue(valUser, reader, refined));
    };
    if (group.interval) {
      shared = shared.intersect(*group.interval);
    } else {
      for (Lattice *reader : group.readers) {
        shared = shared.intersect(reader->getValue().getScalarValue().getInterval());
      }
    }
    llvm::SMTExprRef commonExpr = group.expression;
    if (!commonExpr) {
      commonExpr = newLatticeVal.getExpr();
    }
    if (group.interval && shared == *group.interval) {
      equateReadSymbols(commonExpr, newLatticeVal.getExpr());
      refine(valLattice);
    } else {
      for (Lattice *reader : group.readers) {
        llvm::SMTExprRef expr = reader->getValue().getScalarValue().getExpr();
        if (!commonExpr) {
          commonExpr = expr;
        }
        equateReadSymbols(commonExpr, expr);
        refine(reader);
      }
    }
    group.interval = shared;
    group.expression = commonExpr;

    for (auto [reader, canRefine] : otherAliases) {
      equateReadSymbols(newLatticeVal.getExpr(), reader->getValue().getScalarValue().getExpr());
      if (canRefine) {
        refine(reader);
      }
    }
  };

  auto readmCase = [&](MemberReadOp) {
    SourceRefLatticeValue sourceRefVal = getSourceRefState(val);

    if (sourceRefVal.isSingleValue()) {
      propagateRead(sourceRefVal.getSingleValue());
    }
  };

  auto readArrCase = [&](ReadArrayOp read) {
    auto arrayRef = getArrayAccessRef(read);
    if (succeeded(arrayRef)) {
      propagateRead(*arrayRef);
    }

    SourceRefLatticeValue sourceRefVal = getSourceRefState(val);

    // Equivalent aggregate copies have different SSA roots but the same resolved selection.
    if (sourceRefVal.isSingleValue() &&
        (failed(arrayRef) || sourceRefVal.getSingleValue() != *arrayRef)) {
      propagateRead(sourceRefVal.getSingleValue());
    }
  };

  // Pass the interval to the operand when the cast preserves its value.
  // Boolean inputs cannot overflow in any IntToFeltOp mode.
  auto castCase = [&](Operation *op) {
    if (auto intToFelt = dyn_cast<IntToFeltOp>(op);
        intToFelt && intToFelt.getOverflow() != cast::OverflowSemantics::ASSERT &&
        !intToFelt.getValue().getType().isInteger(1)) {
      return;
    }
    if (auto feltToIndex = dyn_cast<FeltToIndexOp>(op);
        feltToIndex && feltToIndex.getOverflow() != cast::OverflowSemantics::ASSERT) {
      return;
    }
    applyInterval(op, op->getOperand(0), newInterval);
  };

  // - Apply the rules given the op.
  // NOTE: disabling clang-format for this because it makes the last case statement
  // look ugly.
  // clang-format off
  TypeSwitch<Operation *>(definingOp)
            .Case<CmpOp>([&](auto op) { cmpCase(op); })
            .Case<AddFeltOp>([&](auto op) { return addCase(op); })
            .Case<SubFeltOp>([&](auto op) { return subCase(op); })
            .Case<MulFeltOp>([&](auto op) { mulCase(op); })
            .Case<arith::SelectOp>([&](auto op) { selectCase(op); })
            .Case<MemberReadOp>([&](auto op){ readmCase(op); })
            .Case<ReadArrayOp>([&](auto op){ readArrCase(op); })
            .Case<IntToFeltOp, FeltToIndexOp>([&](auto op) { castCase(op); })
            .Default([&](Operation *) { });
  // clang-format on

  // Propagate after recursion to avoid having recursive calls unset the value.
  propagateIfChanged(valLattice, changed);
}

FailureOr<std::pair<DenseSet<Value>, Interval>>
IntervalDataFlowAnalysis::getGeneralizedDecompInterval(
    Operation * /*baseOp*/, Value lhs, Value rhs
) {
  auto isZeroConst = [this](Value v) {
    Operation *op = v.getDefiningOp();
    if (!op) {
      return false;
    }
    if (!isConstOp(op)) {
      return false;
    }
    return getConst(op) == field.get().zero();
  };
  bool lhsIsZero = isZeroConst(lhs), rhsIsZero = isZeroConst(rhs);
  Value exprTree = nullptr;
  if (lhsIsZero && !rhsIsZero) {
    exprTree = rhs;
  } else if (!lhsIsZero && rhsIsZero) {
    exprTree = lhs;
  } else {
    return failure();
  }

  // We now explore the expression tree for multiplications of subtractions/signal values.
  std::optional<SourceRef> signalRef = std::nullopt;
  DenseSet<Value> signalVals;
  SmallVector<DynamicAPInt> consts;
  SmallVector<Value> frontier {exprTree};
  while (!frontier.empty()) {
    Value v = frontier.back();
    frontier.pop_back();
    Operation *op = v.getDefiningOp();

    FeltConstantOp c;
    Value signalVal;
    auto handleRefValue = [this, &signalRef, &signalVal, &signalVals]() {
      SourceRefLatticeValue refSet = getSourceRefState(signalVal);
      if (!refSet.isScalar() || !refSet.isSingleValue()) {
        return failure();
      }
      SourceRef r = refSet.getSingleValue();
      // Even a concrete address can hold different values across a write.
      // Require SSA identity or a proven read alias for every selection.
      if (signalRef.has_value() &&
          (signalRef.value() != r || !haveSameReadValue(signalVal, *signalVals.begin()))) {
        return failure();
      } else if (!signalRef.has_value()) {
        signalRef = r;
      }
      signalVals.insert(signalVal);
      return success();
    };

    auto subPattern = m_CommutativeOp<SubFeltOp>(m_RefValue(&signalVal), m_Constant(&c));
    if (op && matchPattern(op, subPattern)) {
      if (failed(handleRefValue())) {
        return failure();
      }
      consts.push_back(getConst(c));
      continue;
    } else if (m_RefValue(&signalVal).match(v)) {
      if (failed(handleRefValue())) {
        return failure();
      }
      consts.push_back(field.get().zero());
      continue;
    }

    Value a, b;
    auto mulPattern = m_CommutativeOp<MulFeltOp>(matchers::m_Any(&a), matchers::m_Any(&b));
    if (op && matchPattern(op, mulPattern)) {
      frontier.push_back(a);
      frontier.push_back(b);
      continue;
    }

    return failure();
  }

  // Now, we aggregate the Interval. If we have sparse values (e.g., 0, 2, 4),
  // we will create a larger range of [0, 4], since we don't support multiple intervals.
  std::sort(consts.begin(), consts.end());
  Interval iv = UnreducedInterval(consts.front(), consts.back()).reduce(field.get());
  return std::make_pair(std::move(signalVals), iv);
}

/* StructIntervals */

LogicalResult StructIntervals::computeIntervals(
    mlir::DataFlowSolver &solver, mlir::AnalysisManager &am, const IntervalAnalysisContext &ctx
) {
  SymbolTableCollection tables;

  auto computeIntervalsImpl =
      [&solver, &am, &ctx, &tables, this](
          FuncDefOp fn, llvm::MapVector<SourceRef, Interval> &memberRanges,
          llvm::MapVector<SourceRef, UnreducedInterval> &memberUnreducedRanges,
          llvm::SetVector<ExpressionValue> & /*solverConstraints*/
      ) {
    auto setUnreducedRange =
        [&memberUnreducedRanges](const SourceRef &ref, const UnreducedInterval &interval) {
      memberUnreducedRanges.erase(ref);
      memberUnreducedRanges.insert({ref, interval});
    };
    // Since every lattice value does not contain every value, we will traverse
    // the function backwards (from most up-to-date to least-up-to-date lattices)
    // searching for the source refs. Once a source ref is found, we remove it
    // from the search set.

    SourceRefSet searchSet;
    for (const auto &ref : SourceRef::getAllSourceRefs(structDef, fn)) {
      // We only want to compute intervals for field elements and not composite types.
      if (!ref.isScalar()) {
        continue;
      }
      searchSet.insert(ref);
    }
    SourceRefSet functionRefs = searchSet;

    auto mergeInterval = [&memberRanges, &memberUnreducedRanges](
                             const SourceRef &ref, const Interval &interval,
                             std::optional<UnreducedInterval> unreducedInterval = std::nullopt
                         ) {
      auto *existing = memberRanges.find(ref);
      if (existing != memberRanges.end()) {
        Interval mergedInterval = existing->second.intersect(interval);
        bool intervalChanged = mergedInterval != existing->second;
        existing->second = std::move(mergedInterval);

        if (unreducedInterval.has_value()) {
          auto *existingUnreduced = memberUnreducedRanges.find(ref);
          if (existingUnreduced != memberUnreducedRanges.end()) {
            existingUnreduced->second = existingUnreduced->second.intersect(*unreducedInterval);
          } else {
            memberUnreducedRanges.insert({ref, *unreducedInterval});
          }
        } else if (intervalChanged) {
          memberUnreducedRanges.erase(ref);
        }
        return;
      }

      memberRanges[ref] = interval;
      if (unreducedInterval.has_value()) {
        memberUnreducedRanges.insert({ref, *unreducedInterval});
      }
    };

    // Iterate over arguments
    for (BlockArgument arg : fn.getArguments()) {
      SourceRef ref {arg};
      if (searchSet.erase(ref)) {
        const IntervalAnalysisLattice *lattice = solver.lookupState<IntervalAnalysisLattice>(arg);
        // If we never referenced this argument, use a default value
        ExpressionValue expr = lattice->getValue().getScalarValue();
        if (!expr.getExpr()) {
          expr = expr.withInterval(Interval::Entire(ctx.getField()));
          if (ctx.doTrackUnreducedIntervals()) {
            expr = expr.withUnreducedInterval(expr.getInterval().firstUnreduced());
          }
        }
        memberRanges[ref] = expr.getInterval();
        if (expr.hasUnreducedInterval()) {
          setUnreducedRange(ref, expr.getUnreducedInterval());
        }
        assert(memberRanges[ref].getField() == ctx.getField() && "bad interval defaults");
      }
    }

    // Aggregate all read intervals for a ref. A single ref may be read at multiple program
    // points with different precision, so picking an arbitrary lattice from the DenseSet is
    // nondeterministic. Joining preserves the overapproximation regardless of iteration order.
    // Public summaries use structural argument/member paths. Captured initial components
    // have the same public path even though the dataflow keeps their slot identities apart.
    llvm::DenseMap<SourceRef, llvm::SmallVector<const IntervalAnalysisLattice *>> structuralReads;
    for (const auto &[observedRef, lattices] : ctx.intervalDFA->getReadResults()) {
      auto &reads = structuralReads[observedRef.withoutComponentCapture()];
      reads.append(lattices.begin(), lattices.end());
    }
    for (const auto &[ref, lattices] : structuralReads) {
      if (searchSet.contains(ref)) {
        Interval joinedInterval = Interval::Empty(ctx.getField());
        std::optional<UnreducedInterval> joinedUnreduced = std::nullopt;
        bool sawFirst = false;
        for (const IntervalAnalysisLattice *lattice : lattices) {
          // A case-local bound cannot describe the member on paths that skip the read.
          if (getReadScope(lattice->getAnchor())) {
            continue;
          }
          const ExpressionValue &expr = lattice->getValue().getScalarValue();
          joinedInterval = joinedInterval.join(expr.getInterval());
          if (!sawFirst) {
            joinedUnreduced = expr.getOptionalUnreducedInterval();
            sawFirst = true;
          } else {
            joinedUnreduced =
                mergeUnreducedIntervals(joinedUnreduced, expr.getOptionalUnreducedInterval());
          }
        }
        if (!sawFirst) {
          continue;
        }
        searchSet.erase(ref);
        memberRanges[ref] = joinedInterval;
        if (joinedUnreduced.has_value()) {
          setUnreducedRange(ref, *joinedUnreduced);
        }
        assert(memberRanges[ref].getField() == ctx.getField() && "bad interval defaults");
      }
    }

    llvm::DenseMap<SourceRef, ExpressionValue> structuralWrites;
    for (const auto &[writtenRef, val] : ctx.intervalDFA->getWriteResults()) {
      auto [it, inserted] = structuralWrites.try_emplace(writtenRef.withoutComponentCapture(), val);
      if (!inserted) {
        it->second =
            it->second.withInterval(it->second.getInterval().join(val.getInterval()))
                .withOptionalUnreducedInterval(mergeUnreducedIntervals(
                    it->second.getOptionalUnreducedInterval(), val.getOptionalUnreducedInterval()
                ));
      }
    }
    for (const auto &[ref, val] : structuralWrites) {
      if (searchSet.erase(ref)) {
        memberRanges[ref] = val.getInterval();
        if (val.hasUnreducedInterval()) {
          setUnreducedRange(ref, val.getUnreducedInterval());
        }
        assert(memberRanges[ref].getField() == ctx.getField() && "bad interval defaults");
      }
    }

    // Child constrain calls refine parent-visible storage, but only after the callee
    // summary is translated through the call operands. If translation cannot prove
    // which parent ref owns a child interval, the local overapproximation remains.
    if (fn.isStructConstrain()) {
      auto mergeChildConstrainIntervals = [&](CallOp fnCall) {
        if (!dataflow::isOperationLive(solver, fnCall.getOperation())) {
          return;
        }

        auto res = resolveCallableSilently<FuncDefOp>(tables, fnCall);
        if (failed(res)) {
          return;
        }

        FuncDefOp calledFn = res->get();
        if (!calledFn.isStructConstrain()) {
          return;
        }

        auto calledStruct = calledFn->getParentOfType<StructDefOp>();
        if (calledStruct == structDef) {
          return;
        }

        auto &childAnalysis = am.getChildAnalysis<StructIntervalAnalysis>(calledStruct);
        if (childAnalysis.inProgress(ctx)) {
          return;
        }
        if (!childAnalysis.constructed(ctx)) {
          ensure(
              succeeded(childAnalysis.runAnalysis(solver, am, ctx)),
              "could not construct interval analysis for child struct"
          );
        }

        // Translate callee argument refs into parent refs and capture scalar call-site intervals
        // that can refine direct equality groups inside the child constrain function.
        SourceRefRemappings identityTranslations;
        llvm::MapVector<SourceRef, Interval> callOperandIntervals;
        for (unsigned i = 0; i < calledFn.getNumArguments(); i++) {
          SourceRef prefix(calledFn.getArgument(i));
          Value operand = fnCall.getOperand(i);
          std::optional<SourceRefLatticeValue> identityVal =
              getIdentitySourceRefState(solver, operand);
          if (identityVal.has_value()) {
            identityTranslations.emplace_back(prefix, *identityVal);
          }

          if (!llvm::isa<ArrayType, StructType, pod::PodType>(operand.getType())) {
            const IntervalAnalysisLattice *lattice =
                solver.lookupState<IntervalAnalysisLattice>(operand);
            if (lattice != nullptr) {
              const ExpressionValue &expr = lattice->getValue().getScalarValue();
              callOperandIntervals[prefix] = expr.getInterval();
            }
          }
        }

        const StructIntervals &childIntervals = childAnalysis.getResult(ctx);
        const auto &constrainIntervals = childIntervals.getConstrainIntervals();
        const auto &constrainUnreducedIntervals = childIntervals.getConstrainUnreducedIntervals();
        for (const auto &[childRef, childInterval] : constrainIntervals) {
          auto translatedRefs = translateRef(childRef, identityTranslations);
          if (translatedRefs.size() != 1) {
            continue;
          }

          std::optional<UnreducedInterval> childUnreduced = std::nullopt;
          if (const auto *childUnreducedIt = constrainUnreducedIntervals.find(childRef);
              childUnreducedIt != constrainUnreducedIntervals.end()) {
            childUnreduced = childUnreducedIt->second;
          }

          const SourceRef &translatedRef = *translatedRefs.begin();
          if (functionRefs.contains(translatedRef)) {
            mergeInterval(translatedRef, childInterval, childUnreduced);
            searchSet.erase(translatedRef);
          }
        }

        // Direct equalities in the child can combine child summaries, call operand intervals, and
        // existing parent intervals before merging back into each translated parent ref.
        llvm::EquivalenceClasses<SourceRef> directEqRefs =
            collectDirectEqualityRefs(solver, calledFn);
        for (const auto *leader : directEqRefs) {
          if (!leader->isLeader()) {
            continue;
          }

          llvm::MapVector<SourceRef, Interval> translatedEqRefs;
          Interval contextualInterval = Interval::Entire(ctx.getField());
          bool hasInterval = false;
          bool ambiguousTranslation = false;

          for (const SourceRef &member : directEqRefs.members(*leader)) {
            Interval memberInterval = Interval::Entire(ctx.getField());
            if (const auto *childIntervalIt = constrainIntervals.find(member);
                childIntervalIt != constrainIntervals.end()) {
              memberInterval = memberInterval.intersect(childIntervalIt->second);
            }
            if (auto *callOperandIt = callOperandIntervals.find(member);
                callOperandIt != callOperandIntervals.end()) {
              memberInterval = memberInterval.intersect(callOperandIt->second);
              contextualInterval = contextualInterval.intersect(memberInterval);
              hasInterval = true;
            }

            auto translatedRefs = translateRef(member, identityTranslations);
            if (translatedRefs.empty()) {
              continue;
            }
            if (translatedRefs.size() != 1) {
              ambiguousTranslation = true;
              break;
            }

            const SourceRef &translatedRef = *translatedRefs.begin();
            if (!functionRefs.contains(translatedRef)) {
              continue;
            }

            if (auto *parentIntervalIt = memberRanges.find(translatedRef);
                parentIntervalIt != memberRanges.end()) {
              memberInterval = memberInterval.intersect(parentIntervalIt->second);
            }

            translatedEqRefs[translatedRef] = memberInterval;
            contextualInterval = contextualInterval.intersect(memberInterval);
            hasInterval = true;
          }

          if (ambiguousTranslation || !hasInterval || translatedEqRefs.empty()) {
            continue;
          }

          for (const auto &[translatedRef, _] : translatedEqRefs) {
            mergeInterval(translatedRef, contextualInterval);
            searchSet.erase(translatedRef);
          }
        }
      };

      fn.walk(mergeChildConstrainIntervals);
    }

    // Unwritten cells copied from a conditional array retain their type's default (including i1).
    for (const auto &ref : searchSet) {
      memberRanges[ref] =
          ctx.intervalDFA->getImplicitArrayDefault(ref).value_or(Interval::Entire(ctx.getField()));
      if (ctx.doTrackUnreducedIntervals()) {
        setUnreducedRange(ref, memberRanges[ref].firstUnreduced());
      }
    }

    // Sort the outputs since we assembled things out of order.
    //
    // `llvm::MapVector` maintains an internal key -> index map. Sorting it in
    // place corrupts lookup semantics because the backing vector is reordered
    // without rebuilding that map. Reinsert into a fresh MapVector instead.
    llvm::SmallVector<std::pair<SourceRef, Interval>> sortedRanges;
    sortedRanges.reserve(memberRanges.size());
    for (const auto &[ref, interval] : memberRanges) {
      sortedRanges.emplace_back(ref, interval);
    }
    llvm::sort(sortedRanges, [](const auto &a, const auto &b) { return a.first < b.first; });
    llvm::SmallVector<std::pair<SourceRef, UnreducedInterval>> sortedUnreducedRanges;
    sortedUnreducedRanges.reserve(memberUnreducedRanges.size());
    for (const auto &[ref, interval] : memberUnreducedRanges) {
      sortedUnreducedRanges.emplace_back(ref, interval);
    }
    llvm::sort(sortedUnreducedRanges, [](const auto &a, const auto &b) {
      return a.first < b.first;
    });
    memberRanges.clear();
    memberUnreducedRanges.clear();
    for (auto &[ref, interval] : sortedRanges) {
      memberRanges[ref] = interval;
    }
    for (auto &[ref, interval] : sortedUnreducedRanges) {
      memberUnreducedRanges.insert({ref, interval});
    }
  };

  if (auto computeFn = structDef.getComputeFuncOp()) {
    computeIntervalsImpl(
        computeFn, computeMemberRanges, computeMemberUnreducedRanges, computeSolverConstraints
    );
  }
  if (auto constrainFn = structDef.getConstrainFuncOp()) {
    computeIntervalsImpl(
        constrainFn, constrainMemberRanges, constrainMemberUnreducedRanges,
        constrainSolverConstraints
    );
  }

  return success();
}

void StructIntervals::print(
    mlir::raw_ostream &os, bool withConstraints, bool printCompute, bool printUnreduced
) const {
  auto writeIntervals =
      [&os, &withConstraints, &printUnreduced](
          const char *fnName, const llvm::MapVector<SourceRef, Interval> &memberRanges,
          const llvm::MapVector<SourceRef, UnreducedInterval> &memberUnreducedRanges,
          const llvm::SetVector<ExpressionValue> &solverConstraints, bool printName
      ) {
    int indent = 4;
    if (printName) {
      os << '\n';
      os.indent(indent) << fnName << " {";
      indent += 4;
    }

    if (memberRanges.empty()) {
      os << "}\n";
      return;
    }

    for (const auto &[ref, interval] : memberRanges) {
      os << '\n';
      os.indent(indent) << ref << " in " << interval;
      if (printUnreduced) {
        const auto *unreducedIt = memberUnreducedRanges.find(ref);
        if (unreducedIt != memberUnreducedRanges.end()) {
          os << " ( " << unreducedIt->second << " )";
        }
      }
    }

    if (withConstraints) {
      os << "\n\n";
      os.indent(indent) << "Solver Constraints { ";
      if (solverConstraints.empty()) {
        os << "}\n";
      } else {
        for (const auto &e : solverConstraints) {
          os << '\n';
          os.indent(indent + 4);
          e.getExpr()->print(os);
        }
        os << '\n';
        os.indent(indent) << '}';
      }
    }

    if (printName) {
      os << '\n';
      os.indent(indent - 4) << '}';
    }
  };

  os << "StructIntervals { ";
  if (constrainMemberRanges.empty() && (!printCompute || computeMemberRanges.empty())) {
    os << "}\n";
    return;
  }

  if (printCompute) {
    writeIntervals(
        FUNC_NAME_COMPUTE, computeMemberRanges, computeMemberUnreducedRanges,
        computeSolverConstraints, printCompute
    );
  }
  writeIntervals(
      FUNC_NAME_CONSTRAIN, constrainMemberRanges, constrainMemberUnreducedRanges,
      constrainSolverConstraints, printCompute
  );

  os << "\n}\n";
}

} // namespace llzk
