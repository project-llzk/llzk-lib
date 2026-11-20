//===-- SourceRefLattice.cpp - SourceRef lattice & utils --*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "llzk/Analysis/SourceRefLattice.h"

#include "llzk/Analysis/ConstraintDependencyGraph.h"
#include "llzk/Analysis/Matchers.h"
#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Cast/IR/Ops.h"
#include "llzk/Dialect/Cast/Util/OverflowSemantics.h"
#include "llzk/Dialect/Felt/IR/Ops.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/Global/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Util/Compare.h"
#include "llzk/Util/DynamicAPIntHelper.h"
#include "llzk/Util/Hash.h"
#include "llzk/Util/SymbolHelper.h"

#include <mlir/Analysis/DataFlow/DeadCodeAnalysis.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Utils/IndexingUtils.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/Value.h>

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/Debug.h>

#include <algorithm>
#include <numeric>

#define DEBUG_TYPE "llzk-constrain-ref-lattice"

using namespace mlir;

namespace llzk {

using namespace array;
using namespace component;
using namespace felt;
using namespace pod;
using namespace polymorphic;

/* SourceRefLatticeValue */

TranslationMap &TranslationMap::operator=(const TranslationMap &other) {
  if (this != &other) {
    entries = other.entries;
    invalidateCache();
  }
  return *this;
}

TranslationMap &TranslationMap::operator=(TranslationMap &&other) noexcept {
  if (this != &other) {
    entries = std::move(other.entries);
    invalidateCache();
    other.invalidateCache();
  }
  return *this;
}

void TranslationMap::set(SourceRef prefix, SourceRefLatticeValue replacements) {
  invalidateCache();
  entries.insert_or_assign(std::move(prefix), std::move(replacements));
}

llvm::ArrayRef<const TranslationMap::Entry *>
TranslationMap::Index::getEntriesForRoot(Value root) const {
  auto entriesForRoot = entriesByRoot.find(root);
  if (entriesForRoot == entriesByRoot.end()) {
    return {};
  }
  return entriesForRoot->second;
}

const TranslationMap::Index &TranslationMap::getIndex() const {
  if (cachedIndex) {
    return *cachedIndex;
  }

  cachedIndex.emplace();
  Index &index = *cachedIndex;
  index.entries.reserve(entries.size());
  for (const auto &[prefix, replacements] : entries) {
    FailureOr<Value> root = prefix.getRoot();
    if (failed(root)) {
      continue;
    }
    index.entries.push_back(
        {prefix, replacements.foldToScalar(), replacements.isArray() ? &replacements : nullptr}
    );
    index.entriesByRoot[*root].push_back(&index.entries.back());
  }
  return index;
}

SourceRefSet TranslationMap::Entry::resolveSuffix(
    const SourceRef &source, llvm::ArrayRef<SourceRefIndex> suffix
) const {
  if (shapedReplacement && !suffix.empty() &&
      (suffix.front().isIndex() || suffix.front().isIndexRange())) {
    return shapedReplacement->resolvePath(suffix, &source);
  }

  SourceRefSet resolved;
  for (const SourceRef &ref : replacementPrefixes) {
    resolved.insert(source.translateSuffix(suffix, ref));
  }
  return resolved;
}

mlir::ChangeResult SourceRefLatticeValue::insert(const SourceRef &rhs) {
  if (isScalar()) {
    auto &refs = getScalarValue();
    // Start singleton sets small and keep any capacity reserved by the caller.
    if (refs.getMemorySize() == 0) {
      refs = ScalarTy(1);
    }
    return refs.insert(rhs).second ? mlir::ChangeResult::Change : mlir::ChangeResult::NoChange;
  }
  return foldAndUpdate(SourceRefLatticeValue(rhs));
}

mlir::ChangeResult SourceRefLatticeValue::remove(const SourceRef &ref) {
  if (isScalar()) {
    return getScalarValue().erase(ref) != 0 ? mlir::ChangeResult::Change
                                            : mlir::ChangeResult::NoChange;
  }

  mlir::ChangeResult changed = mlir::ChangeResult::NoChange;
  for (auto &element : getArrayValue()) {
    changed |= element->remove(ref);
  }
  return changed;
}

std::pair<SourceRefLatticeValue, mlir::ChangeResult>
SourceRefLatticeValue::translate(const TranslationMap &translation) const {
  auto newVal = *this;
  auto res = mlir::ChangeResult::NoChange;
  if (newVal.isScalar()) {
    res = newVal.translateScalar(translation);
  } else {
    for (auto &elem : newVal.getArrayValue()) {
      auto [newElem, elemRes] = elem->translate(translation);
      (*elem) = newElem;
      res |= elemRes;
    }
  }
  return {newVal, res};
}

std::pair<SourceRefLatticeValue, mlir::ChangeResult> SourceRefLatticeValue::replacePrefixes(
    const TranslationMap &translation, bool preserveCaptures
) const {
  auto newVal = *this;
  auto res = mlir::ChangeResult::NoChange;
  if (newVal.isScalar()) {
    res = newVal.replacePrefixesScalar(translation, preserveCaptures);
  } else {
    for (auto &elem : newVal.getArrayValue()) {
      auto [newElem, elemRes] = elem->replacePrefixes(translation, preserveCaptures);
      *elem = std::move(newElem);
      res |= elemRes;
    }
  }
  return {newVal, res};
}

mlir::ChangeResult SourceRefLatticeValue::write(
    const std::vector<SourceRefIndex> &indices, const SourceRefLatticeValue &rhs,
    bool joinWithExisting
) {
  ensure(isArray(), "SourceRef array write requires an array-shaped value");
  ensure(indices.size() <= getNumArrayDims(), "invalid SourceRef array write indices");

  std::vector<size_t> selected {0};
  bool hasRangedIndex = false;
  for (unsigned dimIdx = 0; dimIdx < indices.size(); ++dimIdx) {
    const SourceRefIndex &idx = indices[dimIdx];
    const int64_t dim = getArrayDim(dimIdx);
    std::vector<size_t> next;
    if (idx.isIndex()) {
      const int64_t indexValue(idx.getIndex());
      for (size_t prefix : selected) {
        next.push_back(prefix * dim + indexValue);
      }
    } else {
      ensure(idx.isIndexRange(), "wrong type of index for SourceRef array write");
      hasRangedIndex = true;
      auto [low, high] = idx.getIndexRange();
      const int64_t lowValue(low), highValue = idx.hasUnboundedUpperBound() ? dim : int64_t(high);
      for (int64_t indexValue = lowValue; indexValue < highValue; ++indexValue) {
        for (size_t prefix : selected) {
          next.push_back(prefix * dim + indexValue);
        }
      }
    }
    selected = std::move(next);
  }

  ArrayRef<int64_t> selectedShape(getArrayShape());
  selectedShape = selectedShape.drop_front(indices.size());
  size_t chunkSize = 1;
  for (int64_t dim : selectedShape) {
    chunkSize *= static_cast<size_t>(dim);
  }
  ensure(
      (selectedShape.empty() && rhs.isScalar()) ||
          (rhs.isArray() && ArrayRef<int64_t>(rhs.getArrayShape()) == selectedShape),
      "SourceRef array write value shape does not match selected storage"
  );

  ChangeResult changed = ChangeResult::NoChange;
  const bool join = joinWithExisting || hasRangedIndex || selected.size() > 1;
  for (size_t chunkStart : selected) {
    for (size_t offset = 0; offset < chunkSize; ++offset) {
      SourceRefLatticeValue &dest = getElemFlatIdx(chunkStart * chunkSize + offset);
      const SourceRefLatticeValue &source = rhs.isScalar() ? rhs : rhs.getElemFlatIdx(offset);
      changed |= join ? dest.update(source) : dest.setValue(source);
    }
  }
  return changed;
}

mlir::FailureOr<std::pair<SourceRefLatticeValue, mlir::ChangeResult>>
SourceRefLatticeValue::referenceMember(SymbolLookupResult<MemberDefOp> memberRef) const {
  SourceRefIndex idx(std::move(memberRef));
  auto transform = [&idx](const SourceRef &r) -> mlir::FailureOr<SourceRef> {
    return r.createChild(idx);
  };
  return elementwiseTransform(transform);
}

mlir::FailureOr<std::pair<SourceRefLatticeValue, mlir::ChangeResult>>
SourceRefLatticeValue::referencePodRecord(mlir::StringAttr recordName) const {
  SourceRefIndex idx(recordName);
  auto transform = [&idx](const SourceRef &r) -> mlir::FailureOr<SourceRef> {
    return r.createChild(idx);
  };
  return elementwiseTransform(transform);
}

mlir::FailureOr<std::pair<SourceRefLatticeValue, mlir::ChangeResult>>
SourceRefLatticeValue::extract(llvm::ArrayRef<SourceRefIndex> indices) const {
  if (isArray()) {
    ensure(indices.size() <= getNumArrayDims(), "invalid extract array operands");

    // First, compute what chunk(s) to index
    std::vector<size_t> currIdxs {0};
    for (unsigned i = 0; i < indices.size(); i++) {
      const auto &idx = indices[i];
      auto currDim = getArrayDim(i);

      std::vector<size_t> newIdxs;
      ensure(idx.isIndex() || idx.isIndexRange(), "wrong type of index for array");
      if (idx.isIndex()) {
        int64_t idxVal(idx.getIndex());
        llvm::transform(currIdxs, std::back_inserter(newIdxs), [&currDim, &idxVal](size_t j) {
          return j * currDim + idxVal;
        });
      } else {
        auto [low, high] = idx.getIndexRange();
        int64_t lowInt(low), highInt = idx.hasUnboundedUpperBound() ? currDim : int64_t(high);
        for (int64_t idxVal = lowInt; idxVal < highInt; idxVal++) {
          llvm::transform(currIdxs, std::back_inserter(newIdxs), [&currDim, &idxVal](size_t j) {
            return j * currDim + idxVal;
          });
        }
      }

      currIdxs = newIdxs;
    }
    std::vector<int64_t> newArrayDims;
    size_t chunkSz = 1;
    for (size_t i = indices.size(); i < getNumArrayDims(); i++) {
      auto dim = getArrayDim(i);
      newArrayDims.push_back(dim);
      chunkSz *= dim;
    }
    if (newArrayDims.empty()) {
      // read case, where the return value is a scalar (single element)
      SourceRefLatticeValue extractedVal;
      for (auto idx : currIdxs) {
        (void)extractedVal.update(getElemFlatIdx(idx));
      }
      return std::make_pair(extractedVal, mlir::ChangeResult::Change);
    } else {
      // extract case, where the return value is an array of fewer dimensions.
      SourceRefLatticeValue extractedVal(newArrayDims);
      for (auto chunkStart : currIdxs) {
        for (size_t i = 0; i < chunkSz; i++) {
          (void)extractedVal.getElemFlatIdx(i).update(getElemFlatIdx(chunkStart * chunkSz + i));
        }
      }
      return std::make_pair(extractedVal, mlir::ChangeResult::Change);
    }
  } else {
    auto currVal = *this;
    auto res = mlir::ChangeResult::NoChange;
    for (const auto &idx : indices) {
      auto transform = [&idx](const SourceRef &r) -> mlir::FailureOr<SourceRef> {
        return r.createChild(idx);
      };
      auto transformedVal = currVal.elementwiseTransform(transform);
      if (failed(transformedVal)) {
        return mlir::failure();
      }
      auto [newVal, transformRes] = *transformedVal;
      currVal = std::move(newVal);
      res |= transformRes;
    }
    return std::make_pair(currVal, res);
  }
}

SourceRefSet
SourceRefLatticeValue::resolvePath(ArrayRef<SourceRefIndex> path, const SourceRef *source) const {
  if (path.empty() && !source) {
    return foldToScalar();
  }
  if (isArray()) {
    auto indices = path.take_front(getNumArrayDims()).take_while([](const SourceRefIndex &idx) {
      return idx.isIndex() || idx.isIndexRange();
    });
    if (!indices.empty()) {
      auto selected = extract(indices);
      ensure(succeeded(selected), "could not resolve translated SourceRef array element");
      return selected->first.resolvePath(path.drop_front(indices.size()), source);
    }
  }

  auto refs = foldToScalar();
  SourceRefSet resolved(refs.size());
  for (const SourceRef &ref : refs) {
    resolved.insert(source ? source->translateSuffix(path, ref) : ref.withSuffix(path));
  }
  return resolved;
}

std::optional<SourceRefIndex::IndexRange> getStaticLoopIndexRange(Value index) {
  if (auto toIndex = index.getDefiningOp<cast::FeltToIndexOp>()) {
    index = toIndex.getValue();
  }
  auto blockArg = llvm::dyn_cast<BlockArgument>(index);
  if (!blockArg) {
    return std::nullopt;
  }

  if (auto forOp = llvm::dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp())) {
    if (blockArg != forOp.getInductionVar()) {
      return std::nullopt;
    }
    auto lower = forOp.getLowerBound().getDefiningOp<arith::ConstantIndexOp>();
    auto upper = forOp.getUpperBound().getDefiningOp<arith::ConstantIndexOp>();
    if (lower && upper) {
      auto getBound = [isUnsigned = forOp.getUnsignedCmp()](arith::ConstantIndexOp bound) {
        auto attr = llvm::cast<IntegerAttr>(bound.getValue());
        return toDynamicAPInt(llvm::APSInt(attr.getValue(), isUnsigned));
      };
      return std::pair(getBound(lower), getBound(upper));
    }
    return std::nullopt;
  }

  auto whileOp = llvm::dyn_cast<scf::WhileOp>(blockArg.getOwner()->getParentOp());
  if (!whileOp) {
    return std::nullopt;
  }
  auto match = matchWhileGuard(whileOp);
  auto *guard = std::get_if<WhileGuard>(&match);
  if (!guard || blockArg != whileOp.getAfterArguments()[guard->argumentNumber] ||
      guard->argumentNumber >= whileOp.getInits().size()) {
    return std::nullopt;
  }
  auto init = whileOp.getInits()[guard->argumentNumber].getDefiningOp<felt::FeltConstantOp>();
  auto upper = guard->upperBound.getDefiningOp<felt::FeltConstantOp>();
  if (!init || !upper) {
    return std::nullopt;
  }
  auto upperBound = upper.getValue().getReducedValue();
  if (!upperBound) {
    // A fieldless literal is not a bound until its field representative is known.
    return std::nullopt;
  }
  // The backedge need not be monotone. The condition proves an upper bound, while a felt's
  // representative is nonnegative regardless of the initializer or recurrence.
  return std::pair(DynamicAPInt(0), *upperBound);
}

SourceRef::Path getArrayAccessIndices(
    ArrayAccessOpInterface access,
    llvm::function_ref<FailureOr<DynamicAPInt>(Value)> getConstantIndex,
    llvm::function_ref<std::optional<SourceRefIndex::IndexRange>(Value)> getIndexRange
) {
  SourceRef::Path indices;
  indices.reserve(access.getIndices().size());
  ArrayType arrayType = access.getArrRefType();
  for (auto [i, index] : llvm::enumerate(access.getIndices())) {
    int64_t dimSize = arrayType.getDimSize(llzk::checkedCast<unsigned>(i));
    // All iterations can depend on one constant source even when the index changes.
    if (getIndexRange && !ShapedType::isDynamic(dimSize)) {
      if (auto bounds = getIndexRange(index)) {
        // A guarded access may be valid even when the loop exceeds the array's bounds.
        auto lower = std::clamp(bounds->first, DynamicAPInt(0), DynamicAPInt(dimSize));
        auto upper = std::clamp(bounds->second, lower, DynamicAPInt(dimSize));
        indices.emplace_back(lower, upper);
        continue;
      }
    }
    if (auto constant = getConstantIndex(index);
        succeeded(constant) && *constant >= 0 &&
        (ShapedType::isDynamic(dimSize) || *constant < dimSize)) {
      indices.emplace_back(*constant);
      continue;
    }
    indices.push_back(SourceRefIndex::forArrayDimension(dimSize));
  }
  return indices;
}

SourceRef::Path getProvenArrayAccessIndices(
    ArrayAccessOpInterface access, llvm::function_ref<const ConstantValueLattice *(Value)> lookup,
    llvm::function_ref<const mlir::dataflow::PredecessorState *(Operation *)> returnSites,
    const Field *field
) {
  auto constant = [&](Value value) -> Attribute {
    Attribute literal;
    if (matchPattern(value, m_Constant(&literal))) {
      return literal;
    }
    const auto *state = lookup(value);
    return state && !state->getValue().isUninitialized() ? state->getValue().getConstantValue()
                                                         : Attribute();
  };
  auto foldedIndex = [&](Value value) -> FailureOr<DynamicAPInt> {
    if (auto attr = llvm::dyn_cast_if_present<IntegerAttr>(constant(value))) {
      return DynamicAPInt(attr.getInt());
    }
    if (auto cast = value.getDefiningOp<cast::FeltToIndexOp>(); field && cast) {
      if (auto felt = llvm::dyn_cast_if_present<FeltConstAttr>(constant(cast.getValue()));
          felt && !felt.getType().hasField()) {
        if (auto index = cast::applyFeltToIndexOverflow(
                field->reduce(felt.getRawValue()), IndexType::kInternalStorageBitWidth,
                cast.getOverflow()
            )) {
          return *index;
        }
      }
    }
    return failure();
  };
  // The free-function inliner skips calls in nested modules, and canonicalization can erase
  // source dependencies. Follow returns and forwarded arguments per call site to supplement
  // intraprocedural constant propagation. Reject recursive calls and disagreeing returns.
  auto resolve = [&](auto &self, Value value,
                     ArrayRef<function::CallOp> calls) -> FailureOr<DynamicAPInt> {
    if (auto known = foldedIndex(value); succeeded(known)) {
      return known;
    }
    if (auto arg = llvm::dyn_cast<BlockArgument>(value); arg && !calls.empty()) {
      auto caller = calls.back();
      auto callee = llvm::dyn_cast_if_present<function::FuncDefOp>(caller.resolveCallable());
      if (callee && arg.getOwner() == &callee.getBody().front()) {
        return self(self, caller.getArgOperands()[arg.getArgNumber()], calls.drop_back());
      }
    }
    auto call = value.getDefiningOp<function::CallOp>();
    if (!call || llvm::is_contained(calls, call)) {
      return failure();
    }
    const auto *returns = returnSites(call);
    if (!returns || !returns->allPredecessorsKnown()) {
      return failure();
    }
    SmallVector<function::CallOp, 4> nested(calls);
    nested.push_back(call);
    unsigned result = llvm::cast<OpResult>(value).getResultNumber();
    FailureOr<DynamicAPInt> common = failure();
    for (Operation *ret : returns->getKnownPredecessors()) {
      auto known = self(self, ret->getOperand(result), nested);
      if (failed(known) || (succeeded(common) && *common != *known)) {
        return failure();
      }
      common = known;
    }
    return common;
  };
  return getArrayAccessIndices(access, [&](Value index) {
    return resolve(resolve, index, {});
  }, getStaticLoopIndexRange);
}

SourceRefSet translateRef(
    const SourceRef &ref, const SourceRefRemappings &translations,
    const std::function<SourceRefLatticeValue(const SourceRef &, const SourceRef &)> &resolve
) {
  SourceRefSet resolved;
  for (const auto &[prefix, replacement] : translations) {
    if (auto suffix = ref.getSuffix(prefix); succeeded(suffix)) {
      SourceRefSet selected = replacement.resolvePath(*suffix, &ref);
      if (!resolve) {
        resolved.join(selected);
        continue;
      }
      for (const SourceRef &actual : selected) {
        resolved.join(resolve(prefix, actual).foldToScalar());
      }
    }
  }
  return resolved;
}

mlir::ChangeResult SourceRefLatticeValue::translateScalar(const TranslationMap &translation) {
  ScalarTy translated;
  translated.reserveForBulkInsert(getScalarValue().size());
  for (const SourceRef &currRef : getScalarValue()) {
    FailureOr<Value> root = currRef.getRoot();
    if (failed(root)) {
      continue;
    }
    llvm::ArrayRef<const TranslationMap::Entry *> entries =
        translation.getIndex().getEntriesForRoot(*root);
    if (entries.empty()) {
      continue;
    }
    for (const TranslationMap::Entry *entry : entries) {
      if (auto suffix = currRef.getSuffix(entry->prefix); succeeded(suffix)) {
        translated.join(entry->resolveSuffix(currRef, *suffix));
      }
    }
  }
  getValue() = std::move(translated);
  // Translation reports whether any references were produced.
  return getScalarValue().empty() ? ChangeResult::NoChange : ChangeResult::Change;
}

mlir::ChangeResult SourceRefLatticeValue::replacePrefixesScalar(
    const TranslationMap &translation, bool preserveCaptures
) {
  const ScalarTy &current = getScalarValue();
  ScalarTy replaced(current.size());
  for (const SourceRef &currentRef : current) {
    FailureOr<Value> root = currentRef.getRoot();
    if (failed(root)) {
      replaced.insert(currentRef);
      continue;
    }
    llvm::ArrayRef<const TranslationMap::Entry *> entries =
        translation.getIndex().getEntriesForRoot(*root);
    if (entries.empty()) {
      replaced.insert(currentRef);
      continue;
    }
    bool matched = false;
    for (const TranslationMap::Entry *entry : entries) {
      if (preserveCaptures && currentRef.protectsCapturedComponent(entry->prefix)) {
        continue;
      }
      if (auto suffix = currentRef.getSuffix(entry->prefix); succeeded(suffix)) {
        matched = true;
        replaced.join(entry->resolveSuffix(currentRef, *suffix));
      }
    }
    if (!matched) {
      replaced.insert(currentRef);
    }
  }
  if (replaced == current) {
    return ChangeResult::NoChange;
  }
  getValue() = std::move(replaced);
  return ChangeResult::Change;
}

mlir::FailureOr<std::pair<SourceRefLatticeValue, mlir::ChangeResult>>
SourceRefLatticeValue::elementwiseTransform(
    llvm::function_ref<mlir::FailureOr<SourceRef>(const SourceRef &)> transform
) const {
  auto newVal = *this;
  auto res = mlir::ChangeResult::NoChange;
  if (newVal.isScalar()) {
    ScalarTy indexed(newVal.getScalarValue().size());
    for (const auto &ref : newVal.getScalarValue()) {
      auto transformedRef = transform(ref);
      if (failed(transformedRef)) {
        return mlir::failure();
      }
      auto [_, inserted] = indexed.insert(*transformedRef);
      if (inserted) {
        res |= mlir::ChangeResult::Change;
      }
    }
    newVal.getScalarValue() = std::move(indexed);
  } else {
    for (auto &elem : newVal.getArrayValue()) {
      auto transformedElem = elem->elementwiseTransform(transform);
      if (failed(transformedElem)) {
        return mlir::failure();
      }
      auto [newElem, elemRes] = *transformedElem;
      (*elem) = std::move(newElem);
      res |= elemRes;
    }
  }
  return std::make_pair(newVal, res);
}

mlir::raw_ostream &operator<<(mlir::raw_ostream &os, const SourceRefLatticeValue &v) {
  v.print(os);
  return os;
}

/* SourceRefLattice */

bool SourceRefLattice::isCopiedAggregateRead(Value val) {
  Operation *op = val.getDefiningOp();
  if (!op || !llvm::isa<ArrayType, PodType>(val.getType())) {
    return false;
  }
  return llvm::TypeSwitch<Operation *, bool>(op)
      .Case<MemberRefOpInterface, PodAccessOpInterface, ArrayAccessOpInterface>([](auto access) {
    return access.isRead();
  }).Default(false);
}

mlir::FailureOr<SourceRef> SourceRefLattice::getSourceRef(mlir::Value val) {
  if (auto blockArg = llvm::dyn_cast<mlir::BlockArgument>(val)) {
    return SourceRef(blockArg);
  } else if (auto *defOp = val.getDefiningOp()) {
    if (auto feltConst = llvm::dyn_cast<FeltConstantOp>(defOp)) {
      return SourceRef(feltConst);
    } else if (auto constIdx = llvm::dyn_cast<mlir::arith::ConstantIndexOp>(defOp)) {
      return SourceRef(constIdx);
    } else if (auto readConst = llvm::dyn_cast<ConstReadOp>(defOp)) {
      return SourceRef(readConst);
    } else if (auto structNew = llvm::dyn_cast<CreateStructOp>(defOp)) {
      return SourceRef(structNew);
    } else if (auto nonDet = llvm::dyn_cast<NonDetOp>(defOp)) {
      return SourceRef(nonDet);
    } else if (llvm::isa<global::GlobalReadOp>(defOp)) {
      return SourceRef(llvm::cast<mlir::OpResult>(val));
    } else if (isCopiedAggregateRead(val)) {
      return SourceRef(llvm::cast<mlir::OpResult>(val));
    } else if (auto createArray = llvm::dyn_cast<CreateArrayOp>(defOp)) {
      return SourceRef(createArray->getResult(0));
    } else if (auto newPod = llvm::dyn_cast<NewPodOp>(defOp)) {
      return SourceRef(newPod->getResult(0));
    } else if (llvm::isa<function::CallOp>(defOp)) {
      auto callResult = llvm::dyn_cast<mlir::OpResult>(val);
      ensure(callResult != nullptr, "function.call value should be an OpResult");
      return SourceRef(callResult);
    }
  }
  return mlir::failure();
}

SourceRefLatticeValue SourceRefLattice::getDefaultValue(SourceRefLattice::ValueTy v) {
  if (auto asVal = llvm::dyn_cast_if_present<Value>(v)) {
    auto sourceRef = getSourceRef(asVal);
    if (mlir::succeeded(sourceRef)) {
      return SourceRefLatticeValue(*sourceRef);
    }
  }
  return SourceRefLatticeValue();
}

ChangeResult SourceRefLattice::join(const AbstractSparseLattice &rhs) {
  const auto &rhsValue = static_cast<const SourceRefLattice &>(rhs).value;
  // Region-branch block arguments and results start with an empty scalar state (bottom) so their
  // identity can come from incoming values. Do not let a join with bottom fold an array to a
  // scalar, regardless of which side was initialized first. Preserving the shape is necessary
  // for element-sensitive reads after an scf.for/scf.while join.
  if (rhsValue.isScalar() && rhsValue.getScalarValue().empty()) {
    return ChangeResult::NoChange;
  }
  if (value.isScalar() && value.getScalarValue().empty()) {
    return value.setValue(rhsValue);
  }
  if (value.isArray() != rhsValue.isArray()) {
    const auto &elements = value.isArray() ? value : rhsValue;
    const auto &refs = (value.isScalar() ? value : rhsValue).getScalarValue();
    auto arrayType = llvm::dyn_cast<ArrayType>(getAnchor().getType());
    if (arrayType && arrayType.getShape() == ArrayRef<int64_t>(elements.getArrayShape())) {
      // A join can select either explicit initializers or an allocation. Keep each initializer
      // paired with the same element of every incoming array. Other dependencies apply to
      // every element because their position is unknown.
      LatticeValue merged(elements);
      auto strides = mlir::computeStrides(elements.getArrayShape());
      for (auto [index, element] : llvm::enumerate(merged.getArrayValue())) {
        auto coordinates = mlir::delinearize(checkedCast<int64_t>(index), strides);
        for (const SourceRef &ref : refs) {
          SourceRef selected = ref;
          if (ref.isRooted() && ref.getType() == arrayType) {
            for (int64_t coordinate : coordinates) {
              auto child = selected.createChild(SourceRefIndex(coordinate));
              ensure(succeeded(child), "could not select array element during SourceRef join");
              selected = *child;
            }
          }
          (void)element->insert(selected);
        }
      }
      return value.setValue(merged);
    }
  }
  return value.update(rhsValue);
}

ChangeResult SourceRefLattice::meet(const AbstractSparseLattice & /*rhs*/) {
  llvm::report_fatal_error("meet operation is not supported for SourceRefLattice");
  return ChangeResult::NoChange;
}

void SourceRefLattice::print(mlir::raw_ostream &os) const {
  os << "SourceRefLattice { " << value << " }";
}

ChangeResult SourceRefLattice::setValue(const LatticeValue &newValue) {
  return value.setValue(newValue);
}

ChangeResult SourceRefLattice::setValue(const SourceRef &ref) {
  return value.setValue(LatticeValue(ref));
}

} // namespace llzk

namespace llvm {

raw_ostream &operator<<(raw_ostream &os, llvm::PointerUnion<mlir::Value, mlir::Operation *> ptr) {
  if (auto asVal = llvm::dyn_cast_if_present<Value>(ptr)) {
    os << asVal;
  } else if (auto *asOp = llvm::dyn_cast_if_present<Operation *>(ptr)) {
    os << *asOp;
  } else {
    os << "<<null PointerUnion>>";
  }
  return os;
}
} // namespace llvm
