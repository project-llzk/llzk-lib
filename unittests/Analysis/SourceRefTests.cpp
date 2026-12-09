//===-- SourceRefTests.cpp - Unit tests for SourceRef analysis -*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "../LLZKTestBase.h"
#include "../LLZKTestUtils.h"

#include "llzk/Analysis/ConstraintDependencyGraph.h"
#include "llzk/Analysis/IntervalAnalysis.h"
#include "llzk/Analysis/SourceRef.h"
#include "llzk/Analysis/SourceRefLattice.h"
#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Felt/IR/Ops.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/Global/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Dialect/Struct/IR/Ops.h"
#include "llzk/Util/Compare.h"
#include "llzk/Util/StreamHelper.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Parser/Parser.h>

#include <array>
#include <gtest/gtest.h>
#include <set>
#include <utility>

using namespace mlir;
using namespace llzk;
using namespace llzk::component;

template <typename Receiver>
concept CanGetSuffix =
    requires(const SourceRef &prefix) { std::declval<Receiver>().getSuffix(prefix); };

static_assert(CanGetSuffix<SourceRef &>);
static_assert(CanGetSuffix<const SourceRef &>);
static_assert(!CanGetSuffix<SourceRef &&>);
static_assert(!CanGetSuffix<const SourceRef &&>);

class SourceRefTests : public LLZKTest {
protected:
  static constexpr auto kModule = R"mlir(
module attributes {llzk.lang} {
  struct.def @SourceRefs {
    struct.member @storage : !pod.type<[@value: !felt.type]>
    struct.member @other : !felt.type

    function.def @compute() -> !struct.type<@SourceRefs> {
      %self = struct.new : !struct.type<@SourceRefs>
      %temporary = struct.new : !struct.type<@SourceRefs>
      %pod = pod.new : !pod.type<[@storage: !felt.type]>
      function.return %self : !struct.type<@SourceRefs>
    }

    function.def @constrain(%self: !struct.type<@SourceRefs>) {
      function.return
    }
  }
}
)mlir";
};

TEST_F(SourceRefTests, IndexHalfOpenOverlap) {
  SourceRefIndex range(llvm::DynamicAPInt(2), llvm::DynamicAPInt(5));
  SourceRefIndex overlappingRange(llvm::DynamicAPInt(4), llvm::DynamicAPInt(7));
  SourceRefIndex adjacentRange(llvm::DynamicAPInt(5), llvm::DynamicAPInt(8));

  EXPECT_FALSE(range.overlaps(SourceRefIndex(1)));
  EXPECT_TRUE(range.overlaps(SourceRefIndex(2)));
  EXPECT_TRUE(range.overlaps(SourceRefIndex(4)));
  EXPECT_FALSE(range.overlaps(SourceRefIndex(5)));
  EXPECT_TRUE(range.overlaps(overlappingRange));
  EXPECT_FALSE(range.overlaps(adjacentRange));
}

TEST_F(SourceRefTests, NonEmptyIndexRanges) {
  auto range = [](int64_t low, int64_t high) {
    return SourceRefIndex(DynamicAPInt(low), DynamicAPInt(high));
  };
  EXPECT_FALSE(SourceRefIndex(2).isNonEmptyRange());
  EXPECT_FALSE(range(2, 2).isNonEmptyRange());
  EXPECT_FALSE(range(3, 2).isNonEmptyRange());
  EXPECT_TRUE(range(2, 3).isNonEmptyRange());
  EXPECT_TRUE(range(2, ShapedType::kDynamic).isNonEmptyRange());
}

// Dynamic dimension bounds select every nonnegative index, including values
// beyond the old unsigned 64-bit sentinel, without changing finite ranges.
TEST_F(SourceRefTests, DynamicDimensionOverlap) {
  auto dynamic = SourceRefIndex::forArrayDimension(ShapedType::kDynamic);
  auto finite = SourceRefIndex::forArrayDimension(5);
  auto empty = SourceRefIndex::forArrayDimension(0);
  SourceRefIndex huge(toDynamicAPInt("18446744073709551616"));

  EXPECT_TRUE(dynamic.hasUnboundedUpperBound());
  EXPECT_EQ(buildStringViaPrint(dynamic), "<dynamic>");
  EXPECT_TRUE(dynamic.overlaps(dynamic));
  EXPECT_TRUE(dynamic.overlaps(SourceRefIndex(0)));
  EXPECT_TRUE(dynamic.overlaps(huge));
  EXPECT_TRUE(huge.overlaps(dynamic));
  EXPECT_FALSE(dynamic.overlaps(SourceRefIndex(-1)));
  EXPECT_TRUE(dynamic.overlaps(finite));
  EXPECT_TRUE(finite.overlaps(dynamic));
  EXPECT_FALSE(dynamic.overlaps(empty));
  EXPECT_FALSE(empty.overlaps(dynamic));
  EXPECT_FALSE(finite.overlaps(SourceRefIndex(5)));

  SourceRefIndex tail(llvm::DynamicAPInt(5), llvm::DynamicAPInt(ShapedType::kDynamic));
  EXPECT_FALSE(tail.overlaps(finite));
  EXPECT_FALSE(finite.overlaps(tail));
  EXPECT_EQ(tail.intersect(dynamic), tail);
  EXPECT_EQ(dynamic.intersect(finite), finite);
  EXPECT_EQ(finite.intersect(dynamic), finite);
  EXPECT_FALSE(tail.intersect(finite));
  EXPECT_TRUE(tail.overlaps(dynamic));
}

// Exercise the three analysis paths that construct fallback access ranges:
// source-reference reads, source-reference write targets, and interval writes.
TEST_F(SourceRefTests, SymbolicArrayAccessesRetainOverlappingReferences) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  poly.template @Arrays {
    poly.param @N : index
    function.def @access(%array: !array.type<@N x !felt.type>, %i: index, %value: !felt.type)
        -> !felt.type attributes {function.allow_witness} {
      array.write %array[%i] = %value : <@N x !felt.type>, !felt.type
      %read = array.read %array[%i] : <@N x !felt.type>, !felt.type
      function.return %read : !felt.type
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  array::ReadArrayOp read;
  array::WriteArrayOp write;
  mod->walk([&](array::ReadArrayOp op) { read = op; });
  mod->walk([&](array::WriteArrayOp op) { write = op; });
  ASSERT_TRUE(read);
  ASSERT_TRUE(write);

  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  ASSERT_TRUE(succeeded(llzk::dataflow::loadAndRunRequiredAnalyses(solver, *mod)));
  solver.load<SourceRefAnalysis>();
  auto *intervals =
      solver.load<IntervalDataFlowAnalysis, llvm::SMTSolverRef, const Field &, bool, bool>(
          llvm::CreateZ3Solver(), Field::getField("babybear"), false, false
      );
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));

  SourceRef element(llvm::cast<BlockArgument>(read.getArrRef()), {SourceRefIndex(0)});
  auto readState = SourceRefAnalysis::getValueState(solver, read.getResult());
  ASSERT_TRUE(readState.isSingleValue());
  EXPECT_TRUE(readState.getSingleValue().overlaps(element));
  auto writeState = SourceRefAnalysis::getWriteTargetState(solver, write);
  ASSERT_TRUE(succeeded(writeState));
  ASSERT_TRUE(writeState->isSingleValue());
  EXPECT_TRUE(writeState->getSingleValue().overlaps(element));
  EXPECT_TRUE(writeState->getSingleValue().overlaps(readState.getSingleValue()));

  const auto &writes = intervals->getWriteResults();
  ASSERT_EQ(writes.size(), 1);
  EXPECT_TRUE(writes.begin()->first.overlaps(element));
  EXPECT_TRUE(writes.begin()->first.overlaps(readState.getSingleValue()));
}

TEST_F(SourceRefTests, UnboundedRangesSelectMaterializedArrayElements) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  SourceRef root(llvm::cast<OpResult>(structDef.getComputeFuncOp().getSelfValueFromCompute()));
  SourceRefLatticeValue array(llvm::ArrayRef<int64_t>({3}));
  auto dynamic = SourceRefIndex::forArrayDimension(ShapedType::kDynamic);
  EXPECT_EQ(array.write({dynamic}, SourceRefLatticeValue(root)), ChangeResult::Change);
  for (int64_t i = 0; i < 3; ++i) {
    EXPECT_TRUE(array.getElemFlatIdx(i).getScalarValue().contains(root));
  }
  auto extracted = array.extract({dynamic});
  ASSERT_TRUE(succeeded(extracted));
  EXPECT_TRUE(extracted->first.getScalarValue().contains(root));
}

TEST_F(SourceRefTests, MemberOrderingUsesNamesToBreakEqualLocations) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto members = llvm::to_vector(structDef.getOps<MemberDefOp>());
  ASSERT_EQ(members.size(), 2);
  members[0]->setLoc(FileLineColLoc::get(&ctx, "same.llzk", 1, 1));
  members[1]->setLoc(FileLineColLoc::get(&ctx, "same.llzk", 1, 1));

  auto forwardLocation = isLocationLess(members[0], members[1]);
  auto reverseLocation = isLocationLess(members[1], members[0]);
  ASSERT_TRUE(succeeded(forwardLocation));
  ASSERT_TRUE(succeeded(reverseLocation));
  EXPECT_FALSE(*forwardLocation);
  EXPECT_FALSE(*reverseLocation);

  EXPECT_TRUE(NamedOpLocationLess<MemberDefOp> {}(members[1], members[0]));
  EXPECT_FALSE(NamedOpLocationLess<MemberDefOp> {}(members[0], members[1]));
}

TEST_F(SourceRefTests, LatticePrefixReplacementPreservesUnmatchedRefs) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto computeFn = structDef.getComputeFuncOp();
  auto constrainFn = structDef.getConstrainFuncOp();
  auto storage = *structDef.getOps<MemberDefOp>().begin();
  pod::NewPodOp newPod;
  computeFn.walk([&](pod::NewPodOp op) { newPod = op; });
  ASSERT_TRUE(newPod);

  SourceRef computeRoot(llvm::cast<OpResult>(computeFn.getSelfValueFromCompute()));
  SourceRef constrainRoot(llvm::cast<BlockArgument>(constrainFn.getSelfValueFromConstrain()));
  SourceRef computeMember(
      llvm::cast<OpResult>(computeFn.getSelfValueFromCompute()), {SourceRefIndex(storage)}
  );
  SourceRef expectedMember(
      llvm::cast<BlockArgument>(constrainFn.getSelfValueFromConstrain()), {SourceRefIndex(storage)}
  );
  SourceRef unrelated(llvm::cast<OpResult>(newPod.getResult()));

  SourceRefLatticeValue value;
  EXPECT_EQ(value.insert(computeMember), ChangeResult::Change);
  EXPECT_EQ(value.insert(unrelated), ChangeResult::Change);
  EXPECT_EQ(value.insert(computeMember), ChangeResult::NoChange);
  EXPECT_EQ(value.getScalarValue().size(), 2U);
  TranslationMap replacements {{computeRoot, SourceRefLatticeValue(constrainRoot)}};
  auto [replaced, changed] = value.replacePrefixes(replacements);

  EXPECT_EQ(changed, ChangeResult::Change);
  EXPECT_TRUE(replaced.getScalarValue().contains(expectedMember));
  EXPECT_TRUE(replaced.getScalarValue().contains(unrelated));
  EXPECT_FALSE(replaced.getScalarValue().contains(computeMember));

  auto [translated, translatedChanged] = value.translate(replacements);
  EXPECT_EQ(translatedChanged, ChangeResult::Change);
  EXPECT_TRUE(translated.getScalarValue().contains(expectedMember));
  EXPECT_FALSE(translated.getScalarValue().contains(unrelated));
}

TEST_F(SourceRefTests, ScalarTranslationReportsWhetherItProducedRefs) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  SourceRef root(llvm::cast<OpResult>(structDef.getComputeFuncOp().getSelfValueFromCompute()));
  SourceRefLatticeValue value(root);

  auto [identity, identityChanged] = value.translate({{root, value}});
  EXPECT_EQ(identity.getScalarValue(), value.getScalarValue());
  EXPECT_EQ(identityChanged, ChangeResult::Change);

  auto [unmatched, unmatchedChanged] = value.translate({});
  EXPECT_TRUE(unmatched.getScalarValue().empty());
  EXPECT_EQ(unmatchedChanged, ChangeResult::NoChange);

  auto [empty, emptyChanged] = value.translate({{root, SourceRefLatticeValue()}});
  EXPECT_TRUE(empty.getScalarValue().empty());
  EXPECT_EQ(emptyChanged, ChangeResult::NoChange);
}

TEST_F(SourceRefTests, LatticeWritesPointsSubarraysAndRanges) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto computeFn = structDef.getComputeFuncOp();
  auto constrainFn = structDef.getConstrainFuncOp();
  SourceRef computeRoot(llvm::cast<OpResult>(computeFn.getSelfValueFromCompute()));
  SourceRef constrainRoot(llvm::cast<BlockArgument>(constrainFn.getSelfValueFromConstrain()));

  SourceRefLatticeValue matrix(llvm::ArrayRef<int64_t>({2, 2}));
  EXPECT_EQ(
      matrix.write(
          {SourceRefIndex(llvm::DynamicAPInt(0)), SourceRefIndex(llvm::DynamicAPInt(1))},
          SourceRefLatticeValue(computeRoot)
      ),
      ChangeResult::Change
  );
  auto point = matrix.extract(
      {SourceRefIndex(llvm::DynamicAPInt(0)), SourceRefIndex(llvm::DynamicAPInt(1))}
  );
  ASSERT_TRUE(succeeded(point));
  EXPECT_EQ(point->first.getSingleValue(), computeRoot);

  SourceRefLatticeValue row(llvm::ArrayRef<int64_t>({2}));
  EXPECT_EQ(
      row.getElemFlatIdx(0).setValue(SourceRefLatticeValue(constrainRoot)), ChangeResult::Change
  );
  EXPECT_EQ(
      row.getElemFlatIdx(1).setValue(SourceRefLatticeValue(computeRoot)), ChangeResult::Change
  );
  EXPECT_EQ(matrix.write({SourceRefIndex(llvm::DynamicAPInt(1))}, row), ChangeResult::Change);
  auto writtenRow = matrix.extract({SourceRefIndex(llvm::DynamicAPInt(1))});
  ASSERT_TRUE(succeeded(writtenRow));
  ASSERT_TRUE(writtenRow->first.isArray());
  EXPECT_EQ(writtenRow->first.getElemFlatIdx(0).getSingleValue(), constrainRoot);
  EXPECT_EQ(writtenRow->first.getElemFlatIdx(1).getSingleValue(), computeRoot);

  SourceRefLatticeValue vector(llvm::ArrayRef<int64_t>({3}));
  EXPECT_EQ(
      vector.write(
          {SourceRefIndex(llvm::DynamicAPInt(1), llvm::DynamicAPInt(3))},
          SourceRefLatticeValue(constrainRoot)
      ),
      ChangeResult::Change
  );
  for (int64_t index = 1; index < 3; ++index) {
    auto ranged = vector.extract({SourceRefIndex(llvm::DynamicAPInt(index))});
    ASSERT_TRUE(succeeded(ranged));
    EXPECT_TRUE(ranged->first.getScalarValue().contains(constrainRoot));
  }

  SourceRefLatticeValue tensor(llvm::ArrayRef<int64_t>({2, 2, 3}));
  SourceRefLatticeValue matrixSlice(llvm::ArrayRef<int64_t>({2, 3}));
  EXPECT_EQ(
      matrixSlice.getElemFlatIdx(0).setValue(SourceRefLatticeValue(computeRoot)),
      ChangeResult::Change
  );
  EXPECT_EQ(
      tensor.write({SourceRefIndex(llvm::DynamicAPInt(1))}, matrixSlice), ChangeResult::Change
  );

  SourceRefLatticeValue transposedSlice(llvm::ArrayRef<int64_t>({3, 2}));
  EXPECT_DEATH(
      (void)tensor.write({SourceRefIndex(llvm::DynamicAPInt(0))}, transposedSlice),
      "SourceRef array write value shape does not match selected storage"
  );
}

// Prefix overlap permits descendants without merging distinct roots or constant references.
TEST_F(SourceRefTests, OverlappingPrefixesPreserveStorageIdentity) {
  auto mod = parseSourceString<ModuleOp>(
      R"mlir(
!P = !pod.type<[@value: !felt.type]>
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<3 x !P>, %other: !array.type<3 x !P>) {
    %zero = arith.constant 0 : index
    function.return
  }
}
)mlir",
      ParserConfig(&ctx)
  );
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<llzk::function::FuncDefOp>().begin();
  auto value = SourceRefIndex(StringAttr::get(&ctx, "value"));
  auto range = SourceRefIndex::forArrayDimension(2);
  SourceRef root(fn.getArgument(0));
  SourceRef ranged(fn.getArgument(0), {range});
  SourceRef concrete(fn.getArgument(0), {SourceRefIndex(1)});
  SourceRef rangedField(fn.getArgument(0), {range, value});
  SourceRef concreteField(fn.getArgument(0), {SourceRefIndex(1), value});
  SourceRef disjoint(fn.getArgument(0), {SourceRefIndex(2)});
  SourceRef constant(*fn.getOps<arith::ConstantIndexOp>().begin());

  EXPECT_TRUE(rangedField.hasOverlappingPrefix(root));
  EXPECT_TRUE(rangedField.hasOverlappingPrefix(concrete));
  EXPECT_TRUE(concreteField.hasOverlappingPrefix(ranged));
  EXPECT_TRUE(concreteField.overlaps(rangedField));
  EXPECT_FALSE(concrete.hasOverlappingPrefix(rangedField));
  EXPECT_FALSE(rangedField.overlaps(concrete));
  EXPECT_FALSE(rangedField.hasOverlappingPrefix(disjoint));
  EXPECT_FALSE(rangedField.hasOverlappingPrefix(SourceRef(fn.getArgument(1))));
  EXPECT_FALSE(constant.hasOverlappingPrefix(constant));
  EXPECT_FALSE(constant.hasOverlappingPrefix(root));
  EXPECT_FALSE(root.hasOverlappingPrefix(constant));
}

TEST_F(SourceRefTests, OnlyReturnedComputeStructOverlapsConstrainSelf) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto computeFn = structDef.getComputeFuncOp();
  auto constrainFn = structDef.getConstrainFuncOp();
  auto storage = *structDef.getOps<MemberDefOp>().begin();
  auto allocations = llvm::to_vector(computeFn.getOps<CreateStructOp>());
  ASSERT_EQ(allocations.size(), 2);

  Value returnedSelf = computeFn.getSelfValueFromCompute();
  CreateStructOp temporary =
      allocations[0].getResult() == returnedSelf ? allocations[1] : allocations[0];
  auto constrainSelf = llvm::cast<BlockArgument>(constrainFn.getSelfValueFromConstrain());

  SourceRef computeMember(llvm::cast<OpResult>(returnedSelf), {SourceRefIndex(storage)});
  SourceRef temporaryMember(llvm::cast<OpResult>(temporary.getResult()), {SourceRefIndex(storage)});
  SourceRef constrainMember(constrainSelf, {SourceRefIndex(storage)});

  EXPECT_TRUE(computeMember.overlaps(constrainMember));
  EXPECT_TRUE(constrainMember.overlaps(computeMember));
  EXPECT_FALSE(computeMember.hasOverlappingPrefix(constrainMember));
  EXPECT_FALSE(constrainMember.hasOverlappingPrefix(computeMember));
  EXPECT_FALSE(temporaryMember.overlaps(computeMember));
  EXPECT_FALSE(computeMember.overlaps(temporaryMember));
  EXPECT_FALSE(temporaryMember.overlaps(constrainMember));
  EXPECT_FALSE(constrainMember.overlaps(temporaryMember));
}

TEST_F(SourceRefTests, OnlyConstrainEntryArgumentOverlapsComputeSelf) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto computeFn = structDef.getComputeFuncOp();
  auto constrainFn = structDef.getConstrainFuncOp();
  auto storage = *structDef.getOps<MemberDefOp>().begin();
  auto constrainSelf = llvm::cast<BlockArgument>(constrainFn.getSelfValueFromConstrain());

  auto *successor = new Block();
  constrainFn.getBody().push_back(successor);
  auto successorArg = successor->addArgument(constrainSelf.getType(), loc);
  OpBuilder builder(&ctx);
  builder.setInsertionPointToEnd(successor);
  llzk::function::ReturnOp::create(builder, loc);

  SourceRef computeMember(
      llvm::cast<OpResult>(computeFn.getSelfValueFromCompute()), {SourceRefIndex(storage)}
  );
  SourceRef constrainMember(constrainSelf, {SourceRefIndex(storage)});
  SourceRef successorMember(successorArg, {SourceRefIndex(storage)});

  EXPECT_TRUE(computeMember.overlaps(constrainMember));
  EXPECT_TRUE(constrainMember.overlaps(computeMember));
  EXPECT_FALSE(successorMember.overlaps(computeMember));
  EXPECT_FALSE(computeMember.overlaps(successorMember));
  EXPECT_FALSE(successorMember.overlaps(constrainMember));
  EXPECT_FALSE(constrainMember.overlaps(successorMember));
}

TEST_F(SourceRefTests, PodRecordsAndMembersRemainDistinct) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto computeFn = structDef.getComputeFuncOp();
  auto storage = *structDef.getOps<MemberDefOp>().begin();
  pod::NewPodOp newPod;
  computeFn.walk([&](pod::NewPodOp op) { newPod = op; });
  ASSERT_TRUE(newPod);
  SourceRef root(llvm::cast<OpResult>(computeFn.getSelfValueFromCompute()));
  SourceRef memberRef(
      llvm::cast<OpResult>(computeFn.getSelfValueFromCompute()), {SourceRefIndex(storage)}
  );
  SourceRef podRef(
      llvm::cast<OpResult>(computeFn.getSelfValueFromCompute()),
      {SourceRefIndex(StringAttr::get(&ctx, "storage"))}
  );

  EXPECT_FALSE(memberRef.isValidPrefix(podRef));
  EXPECT_FALSE(podRef.isValidPrefix(memberRef));
  EXPECT_FALSE(memberRef.overlaps(podRef));
  EXPECT_FALSE(podRef.overlaps(memberRef));
  EXPECT_TRUE(memberRef.isValidPrefix(root));

  SourceRef arbitraryPodRef(
      llvm::cast<OpResult>(newPod.getResult()), {SourceRefIndex(StringAttr::get(&ctx, "storage"))}
  );
  EXPECT_FALSE(memberRef.isValidPrefix(arbitraryPodRef));
  EXPECT_FALSE(memberRef.overlaps(arbitraryPodRef));
}

TEST_F(SourceRefTests, ComputeSelfRebasesToConstrainSelfWithoutChangingPath) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto computeFn = structDef.getComputeFuncOp();
  auto constrainFn = structDef.getConstrainFuncOp();
  auto storage = *structDef.getOps<MemberDefOp>().begin();
  auto valueName = StringAttr::get(&ctx, "value");

  SourceRef computeSelf(llvm::cast<OpResult>(computeFn.getSelfValueFromCompute()));
  auto constrainSelfArg = llvm::cast<BlockArgument>(constrainFn.getSelfValueFromConstrain());
  SourceRef constrainSelf(constrainSelfArg);
  SourceRef computeValue(
      llvm::cast<OpResult>(computeFn.getSelfValueFromCompute()),
      {SourceRefIndex(storage), SourceRefIndex(valueName)}
  );
  SourceRef expectedConstrainValue(
      constrainSelfArg, {SourceRefIndex(storage), SourceRefIndex(valueName)}
  );

  auto suffix = computeValue.getSuffix(computeSelf);
  ASSERT_TRUE(succeeded(suffix));
  EXPECT_EQ(constrainSelf.withSuffix(*suffix), expectedConstrainValue);

  auto translated = computeValue.translate(computeSelf, constrainSelf);
  ASSERT_TRUE(succeeded(translated));
  EXPECT_EQ(*translated, expectedConstrainValue);

  SourceRef mismatchedComputeValue(
      llvm::cast<OpResult>(computeFn.getSelfValueFromCompute()),
      {SourceRefIndex(StringAttr::get(&ctx, "storage")), SourceRefIndex(valueName)}
  );
  auto mismatchedTranslation = mismatchedComputeValue.translate(computeSelf, constrainSelf);
  ASSERT_TRUE(succeeded(mismatchedTranslation));
  EXPECT_NE(*mismatchedTranslation, expectedConstrainValue);
  EXPECT_TRUE(mismatchedTranslation->getPath().front().isPodRecord());
}

TEST_F(SourceRefTests, OnlyConstrainEntryArgumentPrintsAsSelf) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto constrainFn = structDef.getConstrainFuncOp();
  auto storage = *structDef.getOps<MemberDefOp>().begin();
  auto constrainSelf = llvm::cast<BlockArgument>(constrainFn.getSelfValueFromConstrain());

  auto *successor = new Block();
  constrainFn.getBody().push_back(successor);
  auto successorArg = successor->addArgument(constrainSelf.getType(), loc);
  OpBuilder builder(&ctx);
  builder.setInsertionPointToEnd(successor);
  llzk::function::ReturnOp::create(builder, loc);

  EXPECT_EQ(buildStringViaPrint(SourceRef(constrainSelf)), "%self");
  EXPECT_EQ(
      buildStringViaPrint(SourceRef(constrainSelf, {SourceRefIndex(storage)})), "%self.storage"
  );
  EXPECT_EQ(buildStringViaPrint(SourceRef(successorArg)), "%arg0");
  EXPECT_EQ(
      buildStringViaPrint(SourceRef(successorArg, {SourceRefIndex(storage)})), "%arg0.storage"
  );
}

TEST_F(SourceRefTests, ImmutableGlobalIsNotATemplateConstant) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  global.def const @N : index = 3

  function.def @read_global() -> index {
    %value = global.read @N : index
    function.return %value : index
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto func = *mod->getOps<function::FuncDefOp>().begin();
  auto read = *func.getOps<global::GlobalReadOp>().begin();
  auto ref = SourceRefLattice::getSourceRef(read.getResult());
  ASSERT_TRUE(succeeded(ref));
  EXPECT_TRUE(ref->isRooted());
  EXPECT_FALSE(ref->isTemplateConstant());
}

TEST_F(SourceRefTests, ScfBlockArgumentsUseUnnamedFallback) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @ScfBlockArg {
    function.def @compute() -> !struct.type<@ScfBlockArg> {
      %self = struct.new : !struct.type<@ScfBlockArg>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %loop = scf.while (%i = %c0) : (index) -> index {
        %cond = arith.cmpi slt, %i, %c1 : index
        scf.condition(%cond) %i : index
      } do {
      ^bb0(%i: index):
        %next = arith.addi %i, %c1 : index
        scf.yield %next : index
      }
      function.return %self : !struct.type<@ScfBlockArg>
    }

    function.def @constrain(%self: !struct.type<@ScfBlockArg>) {
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  scf::WhileOp whileOp;
  mod->walk([&](scf::WhileOp op) { whileOp = op; });
  ASSERT_TRUE(whileOp);

  SourceRef afterArg(whileOp.getAfter().front().getArgument(0));
  EXPECT_EQ(buildStringViaPrint(afterArg), "%arg0");
}

TEST_F(SourceRefTests, ConstantFeltValueUsesFieldRepresentative) {
  Block block;
  OpBuilder builder(&ctx);
  builder.setInsertionPointToEnd(&block);
  auto attr = felt::FeltConstAttr::get(&ctx, DynamicAPInt(2013265928), "babybear");
  auto constant = felt::FeltConstantOp::create(builder, loc, attr);
  SourceRef ref(constant);
  auto value = ref.getConstantFeltValue();
  ASSERT_TRUE(succeeded(value));
  EXPECT_EQ(*value, DynamicAPInt(7));
}

/// Fieldless constants have no numeric field representative until a field is supplied.
/// Their equality, hashing, ordering, and printing must still use the raw value:
/// 2013265928 reduces to 7 in BabyBear, but remains distinct from a fieldless 7.
TEST_F(SourceRefTests, FieldlessConstantsSeparateIdentityFromEvaluation) {
  Block block;
  OpBuilder builder(&ctx);
  builder.setInsertionPointToEnd(&block);
  auto attr = felt::FeltConstAttr::get(&ctx, DynamicAPInt(2013265928));
  auto first = felt::FeltConstantOp::create(builder, loc, attr);
  auto second = felt::FeltConstantOp::create(builder, loc, attr);
  auto seven =
      felt::FeltConstantOp::create(builder, loc, felt::FeltConstAttr::get(&ctx, DynamicAPInt(7)));
  EXPECT_FALSE(first.getValue().getReducedValue());
  SourceRef a(first), b(second), c(seven);
  EXPECT_TRUE(failed(a.getConstantFeltValue()));
  EXPECT_TRUE(failed(a.getConstantValue()));
  auto value = a.getConstantValue(Field::getField("babybear"));
  ASSERT_TRUE(succeeded(value));
  EXPECT_EQ(*value, DynamicAPInt(7));
  EXPECT_EQ(a, b);
  EXPECT_EQ(SourceRef::Hash {}(a), SourceRef::Hash {}(b));
  EXPECT_NE(a, c);
  EXPECT_EQ(a <=> b, std::strong_ordering::equal);
  EXPECT_NE(a <=> c, std::strong_ordering::equal);
  EXPECT_EQ(buildStringViaPrint(a), "<felt.const: 2013265928>");
}

/// Selecting an analysis field preserves the constant's declared-field representative.
TEST_F(SourceRefTests, SuppliedFieldPreservesDeclaredConstantField) {
  Block block;
  OpBuilder builder(&ctx);
  builder.setInsertionPointToEnd(&block);
  auto attr = felt::FeltConstAttr::get(&ctx, DynamicAPInt(2013265928), "babybear");
  auto constant = felt::FeltConstantOp::create(builder, loc, attr);
  SourceRef ref(constant);
  auto declaredValue = ref.getConstantValue();
  ASSERT_TRUE(succeeded(declaredValue));
  EXPECT_EQ(*declaredValue, DynamicAPInt(7));
  auto analysisValue = ref.getConstantValue(Field::getField("koalabear"));
  ASSERT_TRUE(succeeded(analysisValue));
  EXPECT_EQ(*analysisValue, DynamicAPInt(7));
}

/// Signed literals use their declared representative before reduction into a smaller field.
TEST_F(SourceRefTests, SuppliedFieldReducesDeclaredSignedRepresentative) {
  Block block;
  OpBuilder builder(&ctx);
  builder.setInsertionPointToEnd(&block);
  auto attr = felt::FeltConstAttr::get(&ctx, DynamicAPInt(-1), "koalabear");
  auto constant = felt::FeltConstantOp::create(builder, loc, attr);
  SourceRef ref(constant);
  auto declaredValue = ref.getConstantValue();
  ASSERT_TRUE(succeeded(declaredValue));
  EXPECT_EQ(*declaredValue, DynamicAPInt(2130706432));
  auto analysisValue = ref.getConstantValue(Field::getField("babybear"));
  ASSERT_TRUE(succeeded(analysisValue));
  EXPECT_EQ(*analysisValue, DynamicAPInt(117440511));
}

// Numeric source-reference keys must hash by value, independent of whether a
// DynamicAPInt was constructed from a native integer or a 256-bit APInt. Cover
// both individual indices and ranges so equal keys work in hash containers.
TEST_F(SourceRefTests, NumericKeyHashIgnoresIntegerRepresentation) {
  DynamicAPInt narrow(7), wide(llvm::APInt(256, 7));
  SourceRefIndex a(narrow), b(wide);
  EXPECT_EQ(a, b);
  EXPECT_EQ(SourceRefIndex::Hash {}(a), SourceRefIndex::Hash {}(b));
  SourceRefIndex x(std::pair {narrow, narrow + 3});
  SourceRefIndex y(std::pair {wide, wide + 3});
  EXPECT_EQ(x, y);
  EXPECT_EQ(SourceRefIndex::Hash {}(x), SourceRefIndex::Hash {}(y));
}

/// Ordered containers retain equal numeric representatives with distinct felt types.
TEST_F(SourceRefTests, ConstantOrderingDistinguishesFeltTypes) {
  Block block;
  OpBuilder builder(&ctx);
  builder.setInsertionPointToEnd(&block);
  auto makeRef = [&](int64_t value, felt::FeltType type) {
    auto attr = felt::FeltConstAttr::get(&ctx, DynamicAPInt(value), type);
    return SourceRef(felt::FeltConstantOp::create(builder, loc, attr));
  };
  auto babybear = felt::FeltType::get(&ctx, "babybear");
  auto a = makeRef(2013265928, babybear);
  auto b = makeRef(7, felt::FeltType::get(&ctx, "koalabear"));
  auto c = makeRef(7, felt::FeltType::get(&ctx));
  auto canonical = makeRef(7, babybear);
  for (const auto &other : {b, c}) {
    EXPECT_NE(a, other);
    EXPECT_NE(a <=> other, std::strong_ordering::equal);
    EXPECT_NE(a < other, other < a);
  }
  EXPECT_NE(b, c);
  EXPECT_NE(b <=> c, std::strong_ordering::equal);
  EXPECT_EQ(a, canonical);
  EXPECT_EQ(a <=> canonical, std::strong_ordering::equal);
  std::set<SourceRef> refs {a, b, c, canonical};
  EXPECT_EQ(refs.size(), 3U);
}

// Congruent signed literals share semantic identity once their field is known.
TEST_F(SourceRefTests, SignedRepresentativesShareConstantIdentity) {
  Block block;
  OpBuilder builder(&ctx);
  builder.setInsertionPointToEnd(&block);
  auto makeRef = [&](int64_t value) {
    auto attr = felt::FeltConstAttr::get(&ctx, DynamicAPInt(value), "babybear");
    return SourceRef(felt::FeltConstantOp::create(builder, loc, attr));
  };
  auto negative = makeRef(-1);
  auto canonical = makeRef(2013265920);
  EXPECT_EQ(negative, canonical);
  EXPECT_EQ(SourceRef::Hash {}(negative), SourceRef::Hash {}(canonical));
  EXPECT_EQ(negative <=> canonical, std::strong_ordering::equal);
  EXPECT_EQ(buildStringViaPrint(negative), "<felt.const: 2013265920>");
}

TEST_F(SourceRefTests, EmptyConstraintGraphRemainsQueryableAfterMove) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  SourceRef self(structDef.getConstrainFuncOp().getArgument(0));
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  auto graph = analysis.getResult(structDef);
  EXPECT_TRUE(graph.getConstrainingValues(self).empty());
  auto moved = std::move(graph);
  EXPECT_TRUE(moved.getConstrainingValues(self).empty());
#ifndef NDEBUG
  // Intentionally query the moved-from graph to verify the diagnostic.
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_DEATH((void)graph.getConstrainingValues(self), "queries require a finalized graph");
#endif
}

TEST_F(SourceRefTests, ConstraintQueriesNarrowStaticLoopRangesPerElement) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @LoopRanges {
    struct.member @out : !array.type<3 x !felt.type> {llzk.pub, signal}

    function.def @compute(%in: !array.type<2 x !felt.type>)
        -> !struct.type<@LoopRanges> {
      %self = struct.new : !struct.type<@LoopRanges>
      %storage = array.new : !array.type<3 x !felt.type>
      struct.writem %self[@out] = %storage
          : !struct.type<@LoopRanges>, !array.type<3 x !felt.type>
      function.return %self : !struct.type<@LoopRanges>
    }

    function.def @constrain(
        %self: !struct.type<@LoopRanges>,
        %in: !array.type<2 x !felt.type>) {
      %out = struct.readm %self[@out]
          : !struct.type<@LoopRanges>, !array.type<3 x !felt.type>
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      scf.for %i = %c0 to %c3 step %c1 {
        %valid = arith.cmpi ult, %i, %c2 : index
        scf.if %valid {
          %lhs = array.read %out[%i] : !array.type<3 x !felt.type>, !felt.type
          %rhs = array.read %in[%i] : !array.type<2 x !felt.type>, !felt.type
          constrain.eq %lhs, %rhs : !felt.type
        }
      }
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto constrainFn = structDef.getConstrainFuncOp();
  auto outMember = *structDef.getOps<MemberDefOp>().begin();

  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const ConstraintDependencyGraph &graph = analysis.getResult(structDef);

  for (int64_t index = 0; index < 2; ++index) {
    SourceRef output(
        constrainFn.getArgument(0), {SourceRefIndex(outMember), SourceRefIndex(DynamicAPInt(index))}
    );
    SourceRef input(constrainFn.getArgument(1), {SourceRefIndex(DynamicAPInt(index))});
    auto dependencies = graph.getConstrainingValues(output);
    EXPECT_TRUE(dependencies.contains(input));
    EXPECT_EQ(dependencies.size(), 1U);
  }

  auto range = [](int64_t low, int64_t high) {
    return SourceRefIndex(DynamicAPInt(low), DynamicAPInt(high));
  };
  auto outputSlice = [&](int64_t low, int64_t high) {
    return SourceRef(constrainFn.getArgument(0), {SourceRefIndex(outMember), range(low, high)});
  };
  auto inputSlice = [&](int64_t low, int64_t high) {
    return SourceRef(constrainFn.getArgument(1), {range(low, high)});
  };
  // The loop bounds give out[0:3] and in[0:2]. Each direction must respect both endpoints.
  EXPECT_EQ(graph.getConstrainingValues(outputSlice(0, 1)), SourceRefSet({inputSlice(0, 1)}));
  EXPECT_EQ(graph.getConstrainingValues(outputSlice(1, 3)), SourceRefSet({inputSlice(1, 2)}));
  EXPECT_TRUE(graph.getConstrainingValues(outputSlice(2, 3)).empty());
  auto fromWholeInput = graph.getConstrainingValues(SourceRef(constrainFn.getArgument(1)));
  EXPECT_TRUE(fromWholeInput.contains(outputSlice(0, 2)));
  EXPECT_FALSE(fromWholeInput.contains(outputSlice(0, 3)));

  SourceRef omitted(
      constrainFn.getArgument(0), {SourceRefIndex(outMember), SourceRefIndex(DynamicAPInt(2))}
  );
  EXPECT_TRUE(graph.getConstrainingValues(omitted).empty());
}

TEST_F(SourceRefTests, ConstraintQueriesPreserveUncorrelatedRanges) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @UncorrelatedRanges {
    struct.member @cross : !array.type<3 x !felt.type>
    struct.member @shifted : !array.type<3 x !felt.type>
    struct.member @mixed : !array.type<3 x !felt.type>

    function.def @compute(%in: !array.type<3 x !felt.type>,
                          %shiftedIn: !array.type<3 x !felt.type>,
                          %mixedIn: !array.type<3 x !felt.type>)
        -> !struct.type<@UncorrelatedRanges> {
      %self = struct.new : !struct.type<@UncorrelatedRanges>
      function.return %self : !struct.type<@UncorrelatedRanges>
    }

    function.def @constrain(
        %self: !struct.type<@UncorrelatedRanges>, %in: !array.type<3 x !felt.type>,
        %shiftedIn: !array.type<3 x !felt.type>, %mixedIn: !array.type<3 x !felt.type>) {
      %cross = struct.readm %self[@cross]
          : !struct.type<@UncorrelatedRanges>, !array.type<3 x !felt.type>
      %shifted = struct.readm %self[@shifted]
          : !struct.type<@UncorrelatedRanges>, !array.type<3 x !felt.type>
      %mixed = struct.readm %self[@mixed]
          : !struct.type<@UncorrelatedRanges>, !array.type<3 x !felt.type>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %a = array.read %cross[%i] : !array.type<3 x !felt.type>, !felt.type
        %b = array.read %shifted[%i] : !array.type<3 x !felt.type>, !felt.type
        %c = array.read %mixed[%i] : !array.type<3 x !felt.type>, !felt.type
        %same = array.read %mixedIn[%i] : !array.type<3 x !felt.type>, !felt.type
        constrain.eq %c, %same : !felt.type
        %next = arith.addi %i, %c1 : index
        %offset = array.read %shiftedIn[%next] : !array.type<3 x !felt.type>, !felt.type
        constrain.eq %b, %offset : !felt.type
        scf.for %j = %c0 to %c2 step %c1 {
          %independent = array.read %in[%j] : !array.type<3 x !felt.type>, !felt.type
          constrain.eq %a, %independent : !felt.type
          %mixedIndependent = array.read %mixedIn[%j]
              : !array.type<3 x !felt.type>, !felt.type
          constrain.eq %c, %mixedIndependent : !felt.type
        }
      }
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto constrainFn = structDef.getConstrainFuncOp();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const ConstraintDependencyGraph &graph = analysis.getResult(structDef);

  for (auto [ordinal, member] : llvm::enumerate(structDef.getOps<MemberDefOp>())) {
    SourceRef output(constrainFn.getArgument(0), {SourceRefIndex(member), SourceRefIndex(0)});
    int64_t upper = member.getSymName() == "shifted" ? 3 : 2;
    SourceRef inputRange(
        constrainFn.getArgument(ordinal + 1), {SourceRefIndex(DynamicAPInt(0), DynamicAPInt(upper))}
    );
    EXPECT_TRUE(graph.getConstrainingValues(output).contains(inputRange))
        << member.getSymName().str();
  }
}

TEST_F(SourceRefTests, WideConstraintQueriesPreserveUncorrelatedIndexedDependencies) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Wide {
    function.def @compute(%a: !array.type<5 x !felt.type>, %b: !array.type<5 x !felt.type>,
                          %c: !array.type<5 x !felt.type>) -> !struct.type<@Wide> {
      %self = struct.new : !struct.type<@Wide>
      function.return %self : !struct.type<@Wide>
    }
    function.def @constrain(%self: !struct.type<@Wide>, %a: !array.type<5 x !felt.type>,
                            %b: !array.type<5 x !felt.type>, %c: !array.type<5 x !felt.type>) {
      %zero = felt.const 0
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %c4 = arith.constant 4 : index
      %tail = array.read %a[%c4] : !array.type<5 x !felt.type>, !felt.type
      scf.for %i = %c0 to %c3 step %c1 {
        %ai = array.read %a[%i] : !array.type<5 x !felt.type>, !felt.type
        %bi = array.read %b[%i] : !array.type<5 x !felt.type>, !felt.type
        %ci = array.read %c[%i] : !array.type<5 x !felt.type>, !felt.type
        constrain.eq %ai, %bi : !felt.type
        %left = felt.add %ai, %bi
        %right = felt.add %ci, %tail
        constrain.eq %left, %right : !felt.type
      }
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const ConstraintDependencyGraph &graph = analysis.getResult(structDef);

  SourceRefIndex loopRange(DynamicAPInt(0), DynamicAPInt(3));
  SourceRef a(fn.getArgument(1), {loopRange}), b(fn.getArgument(2), {loopRange});
  SourceRef c(fn.getArgument(3), {loopRange}), tail(fn.getArgument(1), {SourceRefIndex(4)});
  SourceRef a1(fn.getArgument(1), {SourceRefIndex(1)}), b1(fn.getArgument(2), {SourceRefIndex(1)});
  EXPECT_EQ(graph.getConstrainingValues(a1), SourceRefSet({b, c, tail}));
  EXPECT_EQ(graph.getConstrainingValues(b1), SourceRefSet({a, c, tail}));
  EXPECT_EQ(graph.getConstrainingValues(SourceRef(fn.getArgument(1))), SourceRefSet({b, c}));
  SourceRef partial(fn.getArgument(1), {SourceRefIndex(DynamicAPInt(2), DynamicAPInt(4))});
  EXPECT_EQ(graph.getConstrainingValues(partial), SourceRefSet({a, b, c, tail}));
  EXPECT_TRUE(
      graph.getConstrainingValues(SourceRef(fn.getArgument(1), {SourceRefIndex(3)})).empty()
  );

  // A caller may supply a constant for any member. The surviving signals still constrain each
  // other.
  auto zero = *fn.getOps<felt::FeltConstantOp>().begin();
  SourceRefSet members({a, b, c, tail});
  for (const SourceRef &constantMember : members) {
    SourceRefRemappings mappings;
    for (const SourceRef &member : members) {
      mappings.emplace_back(
          member, SourceRefLatticeValue(member == constantMember ? SourceRef(zero) : member)
      );
    }
    auto translated = graph.translate(mappings);
    for (const SourceRef &query : members) {
      if (query == constantMember) {
        continue;
      }
      auto expected = members;
      expected.erase(query);
      expected.erase(constantMember);
      expected.insert(SourceRef(zero));
      EXPECT_EQ(translated.getConstrainingValues(query), expected);
    }
  }

  // Two dependencies of a single actual argument do not form an edge with each other.
  SourceRefLatticeValue constant {SourceRef(zero)};
  auto oneArgument = graph.translate(
      {{a, SourceRefLatticeValue(SourceRefSet({a1, b1}))},
       {b, constant},
       {c, constant},
       {tail, constant}}
  );
  EXPECT_EQ(oneArgument.getConstrainingValues(a1), SourceRefSet({SourceRef(zero)}));
  EXPECT_EQ(oneArgument.getConstrainingValues(b1), SourceRefSet({SourceRef(zero)}));
}

TEST_F(SourceRefTests, TranslationPreservesPathsThroughConstantArguments) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Chains {
    function.def @compute(%a: !felt.type, %middle: !felt.type, %b: !felt.type,
                          %x: !felt.type, %y: !felt.type, %otherMiddle: !felt.type,
                          %z: !felt.type, %w: !felt.type) -> !struct.type<@Chains> {
      %self = struct.new : !struct.type<@Chains>
      function.return %self : !struct.type<@Chains>
    }
    function.def @constrain(%self: !struct.type<@Chains>, %a: !felt.type, %middle: !felt.type,
                            %b: !felt.type, %x: !felt.type, %y: !felt.type, %otherMiddle: !felt.type,
                            %z: !felt.type, %w: !felt.type) {
      %zero = felt.const 0
      constrain.eq %a, %middle : !felt.type
      constrain.eq %middle, %b : !felt.type
      %xy = felt.add %x, %y
      %zw = felt.add %z, %w
      constrain.eq %xy, %otherMiddle : !felt.type
      constrain.eq %otherMiddle, %zw : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  SourceRef zero(*fn.getOps<felt::FeltConstantOp>().begin());
  SourceRefRemappings actuals;
  for (auto [i, argument] : llvm::enumerate(fn.getArguments())) {
    SourceRef formal(argument);
    actuals.emplace_back(formal, SourceRefLatticeValue(i == 2 || i == 6 ? zero : formal));
  }
  auto graph = analysis.getResult(structDef).translate(actuals);
  SourceRef a(fn.getArgument(1)), b(fn.getArgument(3));
  EXPECT_EQ(graph.getConstrainingValues(a), SourceRefSet({b, zero}));
  EXPECT_EQ(graph.getConstrainingValues(b), SourceRefSet({a, zero}));

  SourceRef x(fn.getArgument(4)), y(fn.getArgument(5)), z(fn.getArgument(7)), w(fn.getArgument(8));
  EXPECT_EQ(graph.getConstrainingValues(x), SourceRefSet({y, z, w, zero}));
  EXPECT_EQ(graph.getConstrainingValues(w), SourceRefSet({x, y, z, zero}));
}

TEST_F(SourceRefTests, TranslationPreservesConstantsAcrossOverlappingHiddenReferences) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Overlap {
    function.def @compute(%a: !felt.type, %b: !felt.type, %outside: !felt.type,
                          %out: !array.type<3 x !felt.type>, %p: !felt.type) -> !struct.type<@Overlap> {
      %s = struct.new : !struct.type<@Overlap>
      function.return %s : !struct.type<@Overlap>
    }
    function.def @constrain(%s: !struct.type<@Overlap>, %a: !felt.type, %b: !felt.type,
                            %outside: !felt.type, %out: !array.type<3 x !felt.type>, %p: !felt.type) {
      %tmp = llzk.nondet : !array.type<4 x !felt.type>
      %tmp2 = llzk.nondet : !array.type<3 x !felt.type>
      %zero = felt.const 0
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %one = array.read %tmp[%c1] : !array.type<4 x !felt.type>, !felt.type
      constrain.eq %a, %one : !felt.type
      %three = array.read %tmp[%c3] : !array.type<4 x !felt.type>, !felt.type
      constrain.eq %outside, %three : !felt.type
      %middle = array.read %tmp2[%c1] : !array.type<3 x !felt.type>, !felt.type
      constrain.eq %middle, %p : !felt.type
      scf.for %i = %c0 to %c3 step %c1 {
        %elt = array.read %tmp[%i] : !array.type<4 x !felt.type>, !felt.type
        constrain.eq %elt, %b : !felt.type
        %lhs = array.read %out[%i] : !array.type<3 x !felt.type>, !felt.type
        %rhs = array.read %tmp2[%i] : !array.type<3 x !felt.type>, !felt.type
        constrain.eq %lhs, %rhs : !felt.type
      }
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  const auto &child = analysis.getResult(structDef);
  SourceRef a(fn.getArgument(1)), b(fn.getArgument(2)), outside(fn.getArgument(3));
  SourceRef zero(*fn.getOps<felt::FeltConstantOp>().begin());
  auto translate = [&](const SourceRef &actualB) {
    return child.translate(
        {{a, SourceRefLatticeValue(a)},
         {b, SourceRefLatticeValue(actualB)},
         {outside, SourceRefLatticeValue(outside)}}
    );
  };
  auto signals = translate(b);
  EXPECT_EQ(signals.getConstrainingValues(a), SourceRefSet({b}));
  EXPECT_EQ(signals.getConstrainingValues(b), SourceRefSet({a}));
  EXPECT_TRUE(signals.getConstrainingValues(outside).empty());
  auto constant = translate(zero);
  EXPECT_EQ(constant.getConstrainingValues(a), SourceRefSet({zero}));
  EXPECT_TRUE(constant.getConstrainingValues(outside).empty());

  // Only the selected element inherits %p's constant, including across a second translation.
  SourceRef out(fn.getArgument(4)), p(fn.getArgument(5));
  auto narrowed =
      child.translate({{out, SourceRefLatticeValue(out)}, {p, SourceRefLatticeValue(zero)}});
  auto forwardedOut = structDef.getComputeFuncOp().getArgument(3);
  auto forwarded = narrowed.translate({{out, SourceRefLatticeValue(SourceRef(forwardedOut))}});
  auto expectConstantAtOne = [&](const ConstraintDependencyGraph &graph, BlockArgument array) {
    auto element = [&](int64_t i) { return SourceRef(array, {SourceRefIndex(i)}); };
    EXPECT_TRUE(graph.getConstrainingValues(element(0)).empty());
    EXPECT_EQ(graph.getConstrainingValues(element(1)), SourceRefSet({zero}));
    EXPECT_TRUE(graph.getConstrainingValues(element(2)).empty());
  };
  expectConstantAtOne(narrowed, fn.getArgument(4));
  expectConstantAtOne(forwarded, forwardedOut);
}

TEST_F(SourceRefTests, TranslationPreservesOverlapsBeyondTheCacheBudget) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Overlap {
    function.def @compute(%a: !felt.type, %b: !felt.type, %c: !felt.type,
                          %x: !felt.type, %y: !felt.type, %z: !felt.type,
                          %array: !array.type<5 x !felt.type>) -> !struct.type<@Overlap> {
      %self = struct.new : !struct.type<@Overlap>
      function.return %self : !struct.type<@Overlap>
    }
    function.def @constrain(%self: !struct.type<@Overlap>, %a: !felt.type, %b: !felt.type,
                            %c: !felt.type, %x: !felt.type, %y: !felt.type, %z: !felt.type,
                            %array: !array.type<5 x !felt.type>) {
      constrain.eq %a, %x : !felt.type
      constrain.eq %b, %y : !felt.type
      constrain.eq %c, %z : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  SourceRefRemappings visible;
  for (unsigned i = 1; i <= 3; ++i) {
    SourceRef ref(fn.getArgument(i));
    visible.emplace_back(ref, SourceRefLatticeValue(ref));
  }
  auto withRanges = visible;
  for (unsigned i = 0; i < 3; ++i) {
    SourceRef range(fn.getArgument(7), {SourceRefIndex(DynamicAPInt(i), DynamicAPInt(i + 3))});
    withRanges.emplace_back(SourceRef(fn.getArgument(4 + i)), SourceRefLatticeValue(range));
  }
  auto child = analysis.getResult(structDef).translate(withRanges);
  // Each of three hidden ranges matches all three. Nine matches exceed the six edge sources.
  auto caller = child.translate(visible);
  SourceRef a(fn.getArgument(1)), b(fn.getArgument(2)), c(fn.getArgument(3));
  EXPECT_EQ(caller.getConstrainingValues(a), SourceRefSet({b, c}));
  EXPECT_EQ(caller.getConstrainingValues(b), SourceRefSet({a, c}));
  EXPECT_EQ(caller.getConstrainingValues(c), SourceRefSet({a, b}));
}

TEST_F(SourceRefTests, IndexedQueriesFindAllOverlappingSiblingRanges) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Ranges {
    function.def @compute(%v: !array.type<? x !felt.type>, %a: !felt.type, %b: !felt.type,
                          %c: !felt.type, %d: !felt.type) -> !struct.type<@Ranges> {
      %self = struct.new : !struct.type<@Ranges>
      function.return %self : !struct.type<@Ranges>
    }
    function.def @constrain(%self: !struct.type<@Ranges>, %v: !array.type<? x !felt.type>,
                            %a: !felt.type, %b: !felt.type, %c: !felt.type, %d: !felt.type) {
      %k0 = felt.const 0
      %k1 = felt.const 1
      %k2 = felt.const 2
      %k3 = felt.const 3
      constrain.eq %a, %k0 : !felt.type
      constrain.eq %b, %k1 : !felt.type
      constrain.eq %c, %k2 : !felt.type
      constrain.eq %d, %k3 : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  auto slice = [&](int64_t low, int64_t high) {
    return SourceRef(fn.getArgument(1), {SourceRefIndex(DynamicAPInt(low), DynamicAPInt(high))});
  };
  auto element = [&](int64_t i) { return SourceRef(fn.getArgument(1), {SourceRefIndex(i)}); };
  SourceRefRemappings mappings;
  const std::array ranges {slice(0, 8), slice(2, 4), slice(5, 9), slice(11, ShapedType::kDynamic)};
  for (auto [i, range] : llvm::enumerate(ranges)) {
    mappings.emplace_back(SourceRef(fn.getArgument(i + 2)), SourceRefLatticeValue(range));
  }
  auto graph = analysis.getResult(structDef).translate(mappings);
  auto constants = llvm::to_vector(fn.getOps<felt::FeltConstantOp>());
  ASSERT_EQ(constants.size(), 4U);
  SourceRef outer(constants[0]), nested(constants[1]), crossing(constants[2]), tail(constants[3]);
  EXPECT_EQ(graph.getConstrainingValues(element(6)), SourceRefSet({outer, crossing}));
  EXPECT_EQ(graph.getConstrainingValues(slice(3, 5)), SourceRefSet({outer, nested}));
  EXPECT_EQ(graph.getConstrainingValues(slice(4, 5)), SourceRefSet({outer}));
  EXPECT_TRUE(graph.getConstrainingValues(slice(4, 4)).empty());
  EXPECT_TRUE(graph.getConstrainingValues(slice(4, 3)).empty());
  EXPECT_EQ(graph.getConstrainingValues(element(8)), SourceRefSet({crossing}));
  EXPECT_TRUE(graph.getConstrainingValues(slice(9, 11)).empty());
  EXPECT_EQ(
      graph.getConstrainingValues(slice(8, ShapedType::kDynamic)), SourceRefSet({crossing, tail})
  );
  EXPECT_EQ(graph.getConstrainingValues(element(100)), SourceRefSet({tail}));
}

TEST_F(SourceRefTests, PartiallyMappedGroupKeepsCompactStorageAndBridges) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Wide {
    function.def @compute(%a: !felt.type, %b: !felt.type, %c: !felt.type, %d: !felt.type,
                          %e: !felt.type, %bridge: !felt.type, %leaf: !felt.type)
        -> !struct.type<@Wide> {
      %self = struct.new : !struct.type<@Wide>
      function.return %self : !struct.type<@Wide>
    }
    function.def @constrain(%self: !struct.type<@Wide>, %a: !felt.type, %b: !felt.type,
                            %c: !felt.type, %d: !felt.type, %e: !felt.type,
                            %bridge: !felt.type, %leaf: !felt.type) {
      %hidden = llzk.nondet : !felt.type
      %ab = felt.add %a, %b
      %abc = felt.add %ab, %c
      %de = felt.add %d, %e
      %deh = felt.add %de, %hidden
      constrain.eq %abc, %deh : !felt.type
      constrain.eq %hidden, %bridge : !felt.type
      constrain.eq %a, %leaf : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  SourceRefRemappings memberMappings;
  SourceRefSet visible;
  for (unsigned i = 1; i <= 5; ++i) {
    SourceRef member(fn.getArgument(i));
    memberMappings.emplace_back(member, SourceRefLatticeValue(member));
    visible.insert(member);
  }
  visible.insert(SourceRef(fn.getArgument(6)));
  visible.insert(SourceRef(fn.getArgument(7)));
  SourceRefRemappings mappings;
  for (BlockArgument arg : fn.getArguments()) {
    SourceRef ref(arg);
    mappings.emplace_back(ref, SourceRefLatticeValue(ref));
  }
  auto translated = analysis.getResult(structDef).translate(mappings);
  auto nested = translated.translate(mappings);
  for (const auto *graph : {&translated, &nested}) {
    auto stats = graph->getDependencyStorageStats();
    EXPECT_EQ(stats.numGroups, 1U);
    EXPECT_EQ(stats.numGroupMembers, memberMappings.size());
    // One bidirectional bridge per member and the original binary constraint.
    EXPECT_LE(stats.numExplicitPairs, 2 * memberMappings.size() + 2);

    // The same group survives when only a through e are visible.
    auto membersOnly = graph->translate(memberMappings).getDependencyStorageStats();
    EXPECT_EQ(membersOnly.numGroups, 1U);
    EXPECT_EQ(membersOnly.numGroupMembers, memberMappings.size());
    for (const SourceRef &query : visible) {
      auto expected = visible;
      expected.erase(query);
      EXPECT_EQ(graph->getConstrainingValues(query), expected);
    }
  }
}

TEST_F(SourceRefTests, ConstraintQueriesKeepDescendantsWithinSelectedSubtrees) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @ScopedDescendants {
    function.def @compute(%a: !array.type<2 x !felt.type>,
                          %b: !array.type<2 x !felt.type>,
                          %included: !felt.type, %excluded: !felt.type)
        -> !struct.type<@ScopedDescendants> {
      %self = struct.new : !struct.type<@ScopedDescendants>
      function.return %self : !struct.type<@ScopedDescendants>
    }
    function.def @constrain(%self: !struct.type<@ScopedDescendants>,
                            %a: !array.type<2 x !felt.type>,
                            %b: !array.type<2 x !felt.type>,
                            %included: !felt.type, %excluded: !felt.type) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %a0 = array.read %a[%c0] : !array.type<2 x !felt.type>, !felt.type
      %b0 = array.read %b[%c0] : !array.type<2 x !felt.type>, !felt.type
      %b1 = array.read %b[%c1] : !array.type<2 x !felt.type>, !felt.type
      constrain.eq %a0, %b0 : !felt.type
      constrain.eq %b0, %included : !felt.type
      constrain.eq %b1, %excluded : !felt.type
      %seven = felt.const 7
      constrain.eq %b1, %seven : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  felt::FeltConstantOp seven;
  fn.walk([&](felt::FeltConstantOp op) { seven = op; });
  ASSERT_TRUE(seven);
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const ConstraintDependencyGraph &graph = analysis.getResult(structDef);

  auto dependencies = graph.getConstrainingValues(SourceRef(fn.getArgument(1)));
  EXPECT_FALSE(dependencies.contains(SourceRef(fn.getArgument(1), {SourceRefIndex(0)})));
  EXPECT_TRUE(dependencies.contains(SourceRef(fn.getArgument(2), {SourceRefIndex(0)})));
  EXPECT_TRUE(dependencies.contains(SourceRef(fn.getArgument(3))));
  EXPECT_FALSE(dependencies.contains(SourceRef(fn.getArgument(2), {SourceRefIndex(1)})));
  EXPECT_FALSE(dependencies.contains(SourceRef(fn.getArgument(4))));
  EXPECT_FALSE(dependencies.contains(SourceRef(seven)));

  // Querying the second aggregate itself must still expand both of its elements.
  auto allB = graph.getConstrainingValues(SourceRef(fn.getArgument(2)));
  EXPECT_TRUE(allB.contains(SourceRef(fn.getArgument(3))));
  EXPECT_TRUE(allB.contains(SourceRef(fn.getArgument(4))));
  EXPECT_TRUE(allB.contains(SourceRef(seven)));
}

TEST_F(SourceRefTests, ConstraintQueriesIncludeParentsOfAggregateElements) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @AggregateParents {
    function.def @compute(%matrix: !array.type<2,3 x !felt.type>,
                          %other: !array.type<2,3 x !felt.type>)
        -> !struct.type<@AggregateParents> {
      %self = struct.new : !struct.type<@AggregateParents>
      function.return %self : !struct.type<@AggregateParents>
    }
    function.def @constrain(%self: !struct.type<@AggregateParents>,
                            %matrix: !array.type<2,3 x !felt.type>,
                            %other: !array.type<2,3 x !felt.type>) {
      constrain.eq %matrix, %other : !array.type<2,3 x !felt.type>
      %seven = felt.const 7
      constrain.in %matrix, %seven : !array.type<2,3 x !felt.type>, !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  felt::FeltConstantOp seven;
  fn.walk([&](felt::FeltConstantOp op) { seven = op; });
  ASSERT_TRUE(seven);
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const ConstraintDependencyGraph &graph = analysis.getResult(structDef);

  for (int64_t index = 0; index < 2; ++index) {
    SourceRef row(fn.getArgument(1), {SourceRefIndex(DynamicAPInt(index))});
    ASSERT_TRUE(llvm::isa<array::ArrayType>(row.getType()));
    auto dependencies = graph.getConstrainingValues(row);
    EXPECT_FALSE(dependencies.contains(SourceRef(fn.getArgument(1))));
    EXPECT_TRUE(dependencies.contains(SourceRef(fn.getArgument(2))));
    EXPECT_TRUE(dependencies.contains(SourceRef(seven)));
  }
}

TEST_F(SourceRefTests, ConstraintQueriesIncludeConcreteDescendantsOfRanges) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @RangeDescendants {
    function.def @compute(%matrix: !array.type<3,3 x !felt.type>,
                          %included: !felt.type, %excluded: !felt.type)
        -> !struct.type<@RangeDescendants> {
      %self = struct.new : !struct.type<@RangeDescendants>
      function.return %self : !struct.type<@RangeDescendants>
    }
    function.def @constrain(%self: !struct.type<@RangeDescendants>,
                            %matrix: !array.type<3,3 x !felt.type>,
                            %included: !felt.type, %excluded: !felt.type) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      scf.for %i = %c1 to %c3 step %c1 {
        %partial = array.read %matrix[%i, %c2] : !array.type<3,3 x !felt.type>, !felt.type
        constrain.eq %partial, %included : !felt.type
      }
      %inside = array.read %matrix[%c1, %c0] : !array.type<3,3 x !felt.type>, !felt.type
      %outside = array.read %matrix[%c2, %c0] : !array.type<3,3 x !felt.type>, !felt.type
      constrain.eq %inside, %included : !felt.type
      constrain.eq %outside, %excluded : !felt.type
      %insideConstant = array.read %matrix[%c0, %c1]
          : !array.type<3,3 x !felt.type>, !felt.type
      %outsideConstant = array.read %matrix[%c2, %c1]
          : !array.type<3,3 x !felt.type>, !felt.type
      %seven = felt.const 7
      %nine = felt.const 9
      constrain.eq %insideConstant, %seven : !felt.type
      constrain.eq %outsideConstant, %nine : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  auto constants = llvm::to_vector(fn.getBody().front().getOps<felt::FeltConstantOp>());
  ASSERT_EQ(constants.size(), 2U);
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const ConstraintDependencyGraph &graph = analysis.getResult(structDef);

  SourceRef rows(fn.getArgument(1), {SourceRefIndex(DynamicAPInt(0), DynamicAPInt(2))});
  ASSERT_TRUE(llvm::isa<array::ArrayType>(rows.getType()));
  auto dependencies = graph.getConstrainingValues(rows);
  EXPECT_FALSE(
      dependencies.contains(SourceRef(fn.getArgument(1), {SourceRefIndex(1), SourceRefIndex(0)}))
  );
  // This dependency also covers row 2, outside the queried rows.
  SourceRef partial(
      fn.getArgument(1), {SourceRefIndex(DynamicAPInt(1), DynamicAPInt(3)), SourceRefIndex(2)}
  );
  EXPECT_TRUE(dependencies.contains(partial));
  EXPECT_TRUE(dependencies.contains(SourceRef(fn.getArgument(2))));
  EXPECT_TRUE(dependencies.contains(SourceRef(constants[0])));
  EXPECT_FALSE(dependencies.contains(SourceRef(fn.getArgument(3))));
  EXPECT_FALSE(dependencies.contains(SourceRef(constants[1])));
}

TEST_F(SourceRefTests, ConstraintTranslationPreservesPathsThroughInternalReferences) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @InternalBridge {
    function.def @compute(%a: !felt.type, %b: !felt.type, %isolated: !felt.type,
                          %element: !felt.type, %range: !felt.type,
                          %values: !array.type<3 x !felt.type>)
        -> !struct.type<@InternalBridge> {
      %self = struct.new : !struct.type<@InternalBridge>
      function.return %self : !struct.type<@InternalBridge>
    }
    function.def @constrain(%self: !struct.type<@InternalBridge>,
                            %a: !felt.type, %b: !felt.type, %isolated: !felt.type,
                            %element: !felt.type, %range: !felt.type,
                            %values: !array.type<3 x !felt.type>) {
      %x = llzk.nondet : !felt.type
      %y = llzk.nondet : !felt.type
      %z = llzk.nondet : !felt.type
      constrain.eq %a, %x : !felt.type
      constrain.eq %x, %y : !felt.type
      constrain.eq %y, %b : !felt.type
      constrain.eq %isolated, %z : !felt.type

      %tmp = llzk.nondet : !array.type<4 x !felt.type>
      %copies = llzk.nondet : !array.type<3 x !felt.type>
      %relay = llzk.nondet : !array.type<3 x !felt.type>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %inside = array.read %tmp[%c1] : !array.type<4 x !felt.type>, !felt.type
      %outside = array.read %tmp[%c3] : !array.type<4 x !felt.type>, !felt.type
      constrain.eq %element, %inside : !felt.type
      constrain.eq %isolated, %outside : !felt.type
      %copy1 = array.read %copies[%c1] : !array.type<3 x !felt.type>, !felt.type
      constrain.eq %copy1, %element : !felt.type
      scf.for %i = %c0 to %c3 step %c1 {
        %entry = array.read %tmp[%i] : !array.type<4 x !felt.type>, !felt.type
        constrain.eq %entry, %range : !felt.type
        %value = array.read %values[%i] : !array.type<3 x !felt.type>, !felt.type
        %copy = array.read %copies[%i] : !array.type<3 x !felt.type>, !felt.type
        %link = array.read %relay[%i] : !array.type<3 x !felt.type>, !felt.type
        constrain.eq %value, %link : !felt.type
        constrain.eq %link, %copy : !felt.type
      }
      function.return
    }
  }
  struct.def @BridgeCaller {
    struct.member @child : !struct.type<@InternalBridge>
    function.def @compute(%a: !felt.type, %b: !felt.type, %isolated: !felt.type,
                          %element: !felt.type, %range: !felt.type,
                          %values: !array.type<3 x !felt.type>, %second: !felt.type)
        -> !struct.type<@BridgeCaller> {
      %self = struct.new : !struct.type<@BridgeCaller>
      %child = function.call @InternalBridge::@compute(%a, %b, %isolated, %element, %range, %values)
          : (!felt.type, !felt.type, !felt.type, !felt.type, !felt.type, !array.type<3 x !felt.type>)
          -> !struct.type<@InternalBridge>
      struct.writem %self[@child] = %child
          : !struct.type<@BridgeCaller>, !struct.type<@InternalBridge>
      function.return %self : !struct.type<@BridgeCaller>
    }
    function.def @constrain(%self: !struct.type<@BridgeCaller>,
                            %a: !felt.type, %b: !felt.type, %isolated: !felt.type,
                            %element: !felt.type, %range: !felt.type,
                            %values: !array.type<3 x !felt.type>, %second: !felt.type) {
      %child = struct.readm %self[@child]
          : !struct.type<@BridgeCaller>, !struct.type<@InternalBridge>
      function.call @InternalBridge::@constrain(%child, %a, %b, %isolated, %element, %range, %values)
          : (!struct.type<@InternalBridge>, !felt.type, !felt.type, !felt.type,
             !felt.type, !felt.type, !array.type<3 x !felt.type>) -> ()
      %zero = felt.const 0
      function.call @InternalBridge::@constrain(%child, %second, %zero, %isolated, %element, %range, %values)
          : (!struct.type<@InternalBridge>, !felt.type, !felt.type, !felt.type,
             !felt.type, !felt.type, !array.type<3 x !felt.type>) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto caller = mod->lookupSymbol<StructDefOp>("BridgeCaller");
  ASSERT_TRUE(caller);
  auto fn = caller.getConstrainFuncOp();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const ConstraintDependencyGraph &graph = analysis.getResult(caller);

  SourceRef a(fn.getArgument(1)), b(fn.getArgument(2)), isolated(fn.getArgument(3));
  auto fromA = graph.getConstrainingValues(a);
  EXPECT_TRUE(fromA.contains(b));
  EXPECT_EQ(fromA.size(), 1U);
  auto fromB = graph.getConstrainingValues(b);
  EXPECT_TRUE(fromB.contains(a));
  EXPECT_EQ(fromB.size(), 1U);
  EXPECT_TRUE(graph.getConstrainingValues(isolated).empty());

  // The same child path connects different actual arguments at its second call site.
  SourceRef second(fn.getArgument(7)), zero(*fn.getOps<felt::FeltConstantOp>().begin());
  EXPECT_EQ(graph.getConstrainingValues(second), SourceRefSet({zero}));

  SourceRef element(fn.getArgument(4)), range(fn.getArgument(5));
  SourceRef value1(fn.getArgument(6), {SourceRefIndex(1)});
  SourceRef value2(fn.getArgument(6), {SourceRefIndex(2)});
  EXPECT_EQ(graph.getConstrainingValues(element), SourceRefSet({range, value1}));
  EXPECT_EQ(graph.getConstrainingValues(range), SourceRefSet({element, value1}));
  EXPECT_EQ(graph.getConstrainingValues(value1), SourceRefSet({element, range}));
  EXPECT_TRUE(graph.getConstrainingValues(value2).empty());
}

TEST_F(SourceRefTests, MarkerTranslationPreservesElementsOfInternalArrayAliases) {
  static constexpr auto source = R"mlir(
!Pair = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @out : !Pair
    struct.member @helper : !felt.type
    function.def @compute() -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@Child>, !Pair
      %helper = struct.readm %self[@helper] : !struct.type<@Child>, !felt.type
      %local = llzk.nondet : !Pair
      constrain.eq %out, %local : !Pair
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %first = array.read %local[%c0] : !Pair, !felt.type
      %second = array.read %local[%c1] : !Pair, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      %condition = bool.cmp eq(%helper, %zero)
      scf.if %condition { scf.yield } else { scf.yield }
      constrain.eq %first, %zero : !felt.type
      constrain.eq %first, %one : !felt.type
      constrain.eq %second, %zero : !felt.type
      constrain.eq %second, %one : !felt.type
      function.return
    }
  }
  struct.def @Caller {
    function.def @compute(%child: !struct.type<@Child>) -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      function.call @Child::@constrain(%child) : (!struct.type<@Child>) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto child = mod->lookupSymbol<StructDefOp>("Child");
  auto caller = mod->lookupSymbol<StructDefOp>("Caller");
  auto members = llvm::to_vector(child.getOps<MemberDefOp>());
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  auto checkElements = [&](StructDefOp structDef, BlockArgument childValue) {
    SCOPED_TRACE(structDef.getName().str());
    const auto &graph = analysis.getResult(structDef);
    SourceRef helper(childValue, {SourceRefIndex(members[1])});
    for (int64_t i = 0; i < 2; ++i) {
      SourceRef element(childValue, {SourceRefIndex(members[0]), SourceRefIndex(i)});
      EXPECT_EQ(graph.getConstrainingValues(element).contains(helper), i == 0) << i;
    }
  };
  checkElements(child, child.getConstrainFuncOp().getArgument(0));
  checkElements(caller, caller.getConstrainFuncOp().getArgument(1));
}

TEST_F(SourceRefTests, TranslationPropagatesBooleanEvidenceThroughMergedAliases) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Local {
    struct.member @a : !felt.type
    struct.member @b : !felt.type
    struct.member @c : !felt.type
    struct.member @d : !felt.type
    struct.member @x : !felt.type
    struct.member @helper : !felt.type
    function.def @compute() -> !struct.type<@Local> {
      %self = struct.new : !struct.type<@Local>
      function.return %self : !struct.type<@Local>
    }
    function.def @constrain(%self: !struct.type<@Local>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %a = struct.readm %self[@a] : !struct.type<@Local>, !felt.type
      %b = struct.readm %self[@b] : !struct.type<@Local>, !felt.type
      %c = struct.readm %self[@c] : !struct.type<@Local>, !felt.type
      %d = struct.readm %self[@d] : !struct.type<@Local>, !felt.type
      %helper = struct.readm %self[@helper] : !struct.type<@Local>, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      %condition = bool.cmp eq(%helper, %zero)
      constrain.eq %a, %b : !felt.type
      scf.if %condition { scf.yield }
      constrain.eq %a, %zero : !felt.type
      constrain.eq %c, %d : !felt.type
      constrain.eq %c, %one : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto local = mod->lookupSymbol<StructDefOp>("Local");
  auto self = local.getConstrainFuncOp().getArgument(0);
  auto members = llvm::to_vector(local.getOps<MemberDefOp>());
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &original = analysis.getResult(local);
  SourceRef a(self, {SourceRefIndex(members[0])});
  SourceRef d(self, {SourceRefIndex(members[3])});
  SourceRef x(self, {SourceRefIndex(members[4])});
  SourceRef helper(self, {SourceRefIndex(members[5])});
  auto identity = original.translate({{SourceRef(self), SourceRefLatticeValue(SourceRef(self))}});
  for (const auto &ref : {a, x, d}) {
    EXPECT_FALSE(original.getConstrainingValues(ref).contains(helper));
    EXPECT_FALSE(identity.getConstrainingValues(ref).contains(helper));
  }
  SourceRefRemappings mappings;
  for (auto [i, member] : llvm::enumerate(members)) {
    SourceRef sourceRef(self, {SourceRefIndex(member)});
    mappings.emplace_back(sourceRef, SourceRefLatticeValue(i == 1 || i == 2 ? x : sourceRef));
  }
  auto translated = original.translate(mappings);
  for (const auto &ref : {a, x, d}) {
    const auto deps = translated.getConstrainingValues(ref);
    EXPECT_TRUE(deps.contains(helper)) << buildStringViaPrint(ref);
  }
}

TEST_F(SourceRefTests, ConditionalMarkersFollowCorrespondingElementsOfEqualArrays) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @EqualArrays {
    function.def @compute(%out: !array.type<2 x !felt.type>, %alias: !array.type<2 x !felt.type>,
                          %helper: !felt.type, %siblingHelper: !felt.type) -> !struct.type<@EqualArrays> {
      %self = struct.new : !struct.type<@EqualArrays>
      function.return %self : !struct.type<@EqualArrays>
    }
    function.def @constrain(%self: !struct.type<@EqualArrays>, %out: !array.type<2 x !felt.type>,
                            %alias: !array.type<2 x !felt.type>, %helper: !felt.type,
                            %siblingHelper: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      constrain.eq %out, %alias : !array.type<2 x !felt.type>
      %index = arith.constant 0 : index
      %element = array.read %alias[%index] : !array.type<2 x !felt.type>, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      %condition = bool.cmp eq(%helper, %zero)
      scf.if %condition { scf.yield } else { scf.yield }
      constrain.eq %element, %zero : !felt.type
      constrain.eq %element, %one : !felt.type
      %next = arith.constant 1 : index
      %sibling = array.read %alias[%next] : !array.type<2 x !felt.type>, !felt.type
      %otherCondition = bool.cmp eq(%siblingHelper, %zero)
      scf.if %otherCondition { scf.yield } else { scf.yield }
      constrain.eq %sibling, %zero : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(structDef);

  SourceRef out0(fn.getArgument(1), {SourceRefIndex(0)});
  SourceRef out1(fn.getArgument(1), {SourceRefIndex(1)});
  SourceRef helper(fn.getArgument(3));
  SourceRef siblingHelper(fn.getArgument(4));
  auto dependencies = graph.getConstrainingValues(out0);
  EXPECT_TRUE(dependencies.contains(helper));
  EXPECT_FALSE(dependencies.contains(siblingHelper));
  EXPECT_FALSE(graph.getConstrainingValues(out1).contains(helper));
}

TEST_F(SourceRefTests, ConditionalMarkersPreserveLoopLocalIndexCorrespondence) {
  auto runCase = [&](StringRef bound, bool corresponding) {
    SCOPED_TRACE(bound.str());
    std::string source = R"mlir(
!Pair = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Local {
    struct.member @out : !Pair
    struct.member @helpers : !Pair
    function.def @compute() -> !struct.type<@Local> {
      %self = struct.new : !struct.type<@Local>
      function.return %self : !struct.type<@Local>
    }
    function.def @constrain(%self: !struct.type<@Local>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@Local>, !Pair
      %helpers = struct.readm %self[@helpers] : !struct.type<@Local>, !Pair
      %zero = felt.const 0
      %one = felt.const 1
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %output = array.read %out[%i] : !Pair, !felt.type
        %helper = array.read %helpers[%i] : !Pair, !felt.type
        scf.for %j = %c0 to %c2 step %c1 {
          %independent = array.read %helpers[%j] : !Pair, !felt.type
          %condition = bool.cmp eq(%helper, )mlir";
    source += bound;
    source += R"mlir()
          scf.if %condition { scf.yield }
          constrain.eq %output, %zero : !felt.type
          constrain.eq %output, %one : !felt.type
        }
      }
      function.return
    }
  }
}
)mlir";
    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    auto local = mod->lookupSymbol<StructDefOp>("Local");
    auto self = local.getConstrainFuncOp().getArgument(0);
    auto members = llvm::to_vector(local.getOps<MemberDefOp>());
    ModuleAnalysisManager mam(*mod, nullptr);
    AnalysisManager am = mam;
    ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
    ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
    const auto &graph = analysis.getResult(local);
    for (int64_t i = 0; i < 2; ++i) {
      SourceRef output(self, {SourceRefIndex(members[0]), SourceRefIndex(i)});
      const auto deps = graph.getConstrainingValues(output);
      for (int64_t j = 0; j < 2; ++j) {
        SourceRef helper(self, {SourceRefIndex(members[1]), SourceRefIndex(j)});
        bool covered = llvm::any_of(deps, [&](const auto &dep) { return dep.overlaps(helper); });
        EXPECT_EQ(covered, !corresponding || i == j) << i << ", " << j;
      }
    }
  };
  runCase("%zero", true);
  // Both reads have the same source range, but only one shares the output's SSA index.
  runCase("%independent", false);
}

TEST_F(SourceRefTests, ConditionalMarkersPreserveIndependentIndexRanges) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @ConditionalRanges {
    struct.member @out : !array.type<3 x !felt.type> {llzk.pub, signal}
    struct.member @helper : !array.type<3 x !felt.type> {signal}
    function.def @compute() -> !struct.type<@ConditionalRanges> {
      %self = struct.new : !struct.type<@ConditionalRanges>
      function.return %self : !struct.type<@ConditionalRanges>
    }
    function.def @constrain(%self: !struct.type<@ConditionalRanges>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out]
          : !struct.type<@ConditionalRanges>, !array.type<3 x !felt.type>
      %helper = struct.readm %self[@helper]
          : !struct.type<@ConditionalRanges>, !array.type<3 x !felt.type>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %zero = felt.const 0
      %one = felt.const 1
      scf.for %i = %c0 to %c3 step %c1 {
        %outI = array.read %out[%i] : !array.type<3 x !felt.type>, !felt.type
        scf.for %j = %c0 to %c3 step %c1 {
          %helperJ = array.read %helper[%j] : !array.type<3 x !felt.type>, !felt.type
          %condition = bool.cmp eq(%helperJ, %zero)
          scf.if %condition {
            scf.yield
          } else {
            scf.yield
          }
          constrain.eq %outI, %zero : !felt.type
          constrain.eq %outI, %one : !felt.type
        }
      }
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto self = structDef.getConstrainFuncOp().getArgument(0);
  auto members = llvm::to_vector(structDef.getOps<MemberDefOp>());
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const ConstraintDependencyGraph &graph = analysis.getResult(structDef);

  SourceRef out2(self, {SourceRefIndex(members[0]), SourceRefIndex(2)});
  SourceRef helperRange(
      self, {SourceRefIndex(members[1]), SourceRefIndex(DynamicAPInt(0), DynamicAPInt(3))}
  );
  SourceRef helper2(self, {SourceRefIndex(members[1]), SourceRefIndex(2)});
  auto dependencies = graph.getConstrainingValues(out2);
  EXPECT_TRUE(dependencies.contains(helperRange));
  EXPECT_FALSE(dependencies.contains(helper2));

  SourceRef out(self, {SourceRefIndex(members[0])});
  auto wholeArrayDependencies = graph.getConstrainingValues(out);
  EXPECT_TRUE(wholeArrayDependencies.contains(helperRange));
  EXPECT_FALSE(
      wholeArrayDependencies.contains(*out.createChild(SourceRefIndex::forArrayDimension(3)))
  );
}

TEST_F(SourceRefTests, ConditionalMarkersRespectStridedMemberSelections) {
  for (int64_t start : {0, 1}) {
    SCOPED_TRACE(start);
    std::string source = R"mlir(
!Array = !array.type<4 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Strided {
    struct.member @out : !Array
    struct.member @helper : !felt.type
    function.def @compute() -> !struct.type<@Strided> {
      %self = struct.new : !struct.type<@Strided>
      function.return %self : !struct.type<@Strided>
    }
    function.def @constrain(%self: !struct.type<@Strided>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@Strided>, !Array
      %helper = struct.readm %self[@helper] : !struct.type<@Strided>, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %c4 = arith.constant 4 : index
      %start = arith.constant )mlir" +
                         std::to_string(start) + R"mlir( : index
      %condition = bool.cmp eq(%helper, %zero)
      scf.for %i = %c0 to %c4 step %c2 {
        %even = array.read %out[%i] : !Array, !felt.type
        scf.if %condition { scf.yield } else { scf.yield }
        constrain.eq %even, %zero : !felt.type
      }
      scf.for %j = %start to %c4 step %c2 {
        %value = array.read %out[%j] : !Array, !felt.type
        constrain.eq %value, %one : !felt.type
      }
      %c3 = arith.constant 3 : index
      %last = array.read %out[%c3] : !Array, !felt.type
      constrain.eq %last, %zero : !felt.type
      constrain.eq %last, %one : !felt.type
      function.return
    }
  }
}
)mlir";
    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    auto strided = mod->lookupSymbol<StructDefOp>("Strided");
    ModuleAnalysisManager mam(*mod, nullptr);
    AnalysisManager am = mam;
    ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
    ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
    auto self = strided.getConstrainFuncOp().getArgument(0);
    auto members = llvm::to_vector(strided.getOps<MemberDefOp>());
    SourceRef helper(self, {SourceRefIndex(members[1])});
    const auto &graph = analysis.getResult(strided);
    SourceRef out(self, {SourceRefIndex(members[0])});
    EXPECT_EQ(graph.getConstrainingValues(out).contains(helper), start == 0);
    for (int64_t i = 0; i < 4; ++i) {
      SourceRef element(self, {SourceRefIndex(members[0]), SourceRefIndex(i)});
      EXPECT_EQ(graph.getConstrainingValues(element).contains(helper), start == 0 && i % 2 == 0)
          << i;
    }
  }
}

TEST_F(SourceRefTests, ConditionalMarkersRespectStridedExtractedRows) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @StridedExtract {
    struct.member @out : !array.type<4,2 x !felt.type>
    struct.member @helper : !felt.type
    function.def @compute() -> !struct.type<@StridedExtract> {
      %self = struct.new : !struct.type<@StridedExtract>
      function.return %self : !struct.type<@StridedExtract>
    }
    function.def @constrain(%self: !struct.type<@StridedExtract>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out]
          : !struct.type<@StridedExtract>, !array.type<4,2 x !felt.type>
      %helper = struct.readm %self[@helper] : !struct.type<@StridedExtract>, !felt.type
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c4 = arith.constant 4 : index
      %zero = felt.const 0
      %one = felt.const 1
      %condition = bool.cmp eq(%helper, %zero)
      scf.for %i = %c0 to %c4 step %c2 {
        %row = array.extract %out[%i] : !array.type<4,2 x !felt.type>
        %element = array.read %row[%c0] : !array.type<2 x !felt.type>, !felt.type
        scf.if %condition { scf.yield }
        constrain.eq %element, %zero : !felt.type
        constrain.eq %element, %one : !felt.type
      }
      %odd = array.read %out[%c1, %c0] : !array.type<4,2 x !felt.type>, !felt.type
      constrain.eq %odd, %zero : !felt.type
      constrain.eq %odd, %one : !felt.type
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto self = structDef.getConstrainFuncOp().getArgument(0);
  auto members = llvm::to_vector(structDef.getOps<MemberDefOp>());
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(structDef);

  SourceRef helper(self, {SourceRefIndex(members[1])});
  for (int64_t row = 0; row < 4; ++row) {
    for (int64_t col = 0; col < 2; ++col) {
      SourceRef element(
          self, {SourceRefIndex(members[0]), SourceRefIndex(row), SourceRefIndex(col)}
      );
      EXPECT_EQ(graph.getConstrainingValues(element).contains(helper), row % 2 == 0 && col == 0)
          << "out[" << row << "," << col << "]";
    }
  }
}

TEST_F(SourceRefTests, ConditionalMarkersRespectCalculatedIndexSelections) {
  static constexpr auto source = R"mlir(
!Values = !array.type<4 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Offset {
    struct.member @out : !Values
    struct.member @helper : !felt.type
    struct.member @otherHelper : !felt.type
    function.def @compute() -> !struct.type<@Offset> {
      %self = struct.new : !struct.type<@Offset>
      function.return %self : !struct.type<@Offset>
    }
    function.def @constrain(%self: !struct.type<@Offset>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out]
          : !struct.type<@Offset>, !Values
      %helper = struct.readm %self[@helper] : !struct.type<@Offset>, !felt.type
      %other = struct.readm %self[@otherHelper] : !struct.type<@Offset>, !felt.type
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %zero = felt.const 0
      %one = felt.const 1
      %c2 = arith.constant 2 : index
      %condition = bool.cmp eq(%helper, %zero)
      %otherCondition = bool.cmp eq(%other, %zero)
      scf.for %i = %c0 to %c2 step %c1 {
        %offset = arith.addi %i, %c1 : index
        %value = array.read %out[%offset] : !Values, !felt.type
        scf.if %condition { scf.yield }
        constrain.eq %value, %zero : !felt.type
        constrain.eq %value, %one : !felt.type
        %product = arith.muli %i, %c2 : index
        %even = array.read %out[%product] : !Values, !felt.type
        scf.if %otherCondition { scf.yield }
        constrain.eq %even, %zero : !felt.type
        constrain.eq %even, %one : !felt.type
      }
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto self = structDef.getConstrainFuncOp().getArgument(0);
  auto members = llvm::to_vector(structDef.getOps<MemberDefOp>());
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(structDef);

  SourceRef helper(self, {SourceRefIndex(members[1])});
  SourceRef otherHelper(self, {SourceRefIndex(members[2])});
  for (int64_t i = 0; i < 4; ++i) {
    SourceRef element(self, {SourceRefIndex(members[0]), SourceRefIndex(i)});
    auto dependencies = graph.getConstrainingValues(element);
    EXPECT_EQ(dependencies.contains(helper), i == 1 || i == 2) << i;
    if (i % 2 == 1) {
      EXPECT_FALSE(dependencies.contains(otherHelper)) << i;
    }
  }
}

TEST_F(SourceRefTests, ConditionalMarkersRespectDiagonalMemberSelections) {
  static constexpr auto source = R"mlir(
!Matrix = !array.type<2,2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Diagonal {
    struct.member @out : !Matrix
    struct.member @helper : !felt.type
    function.def @compute() -> !struct.type<@Diagonal> {
      %self = struct.new : !struct.type<@Diagonal>
      function.return %self : !struct.type<@Diagonal>
    }
    function.def @constrain(%self: !struct.type<@Diagonal>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@Diagonal>, !Matrix
      %helper = struct.readm %self[@helper] : !struct.type<@Diagonal>, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %condition = bool.cmp eq(%helper, %zero)
      scf.for %i = %c0 to %c2 step %c1 {
        %diagonal = array.read %out[%i, %i] : !Matrix, !felt.type
        scf.if %condition { scf.yield }
        constrain.eq %diagonal, %zero : !felt.type
        constrain.eq %diagonal, %one : !felt.type
      }
      %offDiagonal = array.read %out[%c1, %c0] : !Matrix, !felt.type
      constrain.eq %offDiagonal, %zero : !felt.type
      constrain.eq %offDiagonal, %one : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto diagonal = mod->lookupSymbol<StructDefOp>("Diagonal");
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(diagonal);
  auto self = diagonal.getConstrainFuncOp().getArgument(0);
  auto members = llvm::to_vector(diagonal.getOps<MemberDefOp>());
  SourceRef helper(self, {SourceRefIndex(members[1])});
  for (int64_t row = 0; row < 2; ++row) {
    for (int64_t col = 0; col < 2; ++col) {
      SourceRef element(
          self, {SourceRefIndex(members[0]), SourceRefIndex(row), SourceRefIndex(col)}
      );
      EXPECT_EQ(graph.getConstrainingValues(element).contains(helper), row == col)
          << "out[" << row << "," << col << "]";
    }
  }
}

TEST_F(SourceRefTests, ConditionalMarkersGateArrayElementsSeparately) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @MixedGates {
    struct.member @out : !array.type<3 x !felt.type>
    struct.member @helper : !array.type<3 x !felt.type>
    struct.member @mirror : !array.type<3 x !felt.type>
    function.def @compute() -> !struct.type<@MixedGates> {
      %self = struct.new : !struct.type<@MixedGates>
      function.return %self : !struct.type<@MixedGates>
    }
    function.def @constrain(%self: !struct.type<@MixedGates>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@MixedGates>, !array.type<3 x !felt.type>
      %helper = struct.readm %self[@helper]
          : !struct.type<@MixedGates>, !array.type<3 x !felt.type>
      %mirror = struct.readm %self[@mirror]
          : !struct.type<@MixedGates>, !array.type<3 x !felt.type>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %zero = felt.const 0
      %one = felt.const 1
      %out0 = array.read %out[%c0] : !array.type<3 x !felt.type>, !felt.type
      %out1 = array.read %out[%c1] : !array.type<3 x !felt.type>, !felt.type
      %out2 = array.read %out[%c2] : !array.type<3 x !felt.type>, !felt.type
      %helper0 = array.read %helper[%c0] : !array.type<3 x !felt.type>, !felt.type
      %helper1 = array.read %helper[%c1] : !array.type<3 x !felt.type>, !felt.type
      %helper2 = array.read %helper[%c2] : !array.type<3 x !felt.type>, !felt.type
      %cond0 = bool.cmp eq(%helper0, %zero)
      scf.for %i = %c0 to %c2 step %c1 {
        %outI = array.read %out[%i] : !array.type<3 x !felt.type>, !felt.type
        %mirrorI = array.read %mirror[%i] : !array.type<3 x !felt.type>, !felt.type
        constrain.eq %outI, %mirrorI : !felt.type
        scf.if %cond0 { scf.yield } else { scf.yield }
        constrain.eq %outI, %zero : !felt.type
      }
      constrain.eq %out0, %one : !felt.type
      %cond1 = bool.cmp eq(%helper1, %zero)
      scf.if %cond1 { scf.yield } else { scf.yield }
      constrain.eq %out1, %zero : !felt.type
      %cond2 = bool.cmp eq(%helper2, %zero)
      scf.if %cond2 { scf.yield } else { scf.yield }
      constrain.eq %out2, %one : !felt.type
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto self = structDef.getConstrainFuncOp().getArgument(0);
  auto members = llvm::to_vector(structDef.getOps<MemberDefOp>());
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const ConstraintDependencyGraph &graph = analysis.getResult(structDef);

  SourceRef out(self, {SourceRefIndex(members[0])});
  SourceRef slice(
      self, {SourceRefIndex(members[0]), SourceRefIndex(DynamicAPInt(1), DynamicAPInt(3))}
  );
  auto fromWholeArray = graph.getConstrainingValues(out);
  auto fromSlice = graph.getConstrainingValues(slice);
  SourceRef mirror0(self, {SourceRefIndex(members[2]), SourceRefIndex(0)});
  SourceRef mirror1(self, {SourceRefIndex(members[2]), SourceRefIndex(1)});
  SourceRef helper0(self, {SourceRefIndex(members[1]), SourceRefIndex(0)});
  auto fromMirror0 = graph.getConstrainingValues(mirror0);
  EXPECT_TRUE(fromMirror0.contains(helper0));
  EXPECT_FALSE(
      fromMirror0.contains(SourceRef(self, {SourceRefIndex(members[1]), SourceRefIndex(1)}))
  );
  EXPECT_FALSE(graph.getConstrainingValues(mirror1).contains(helper0));
  for (int64_t i = 0; i < 3; ++i) {
    SourceRef helper(self, {SourceRefIndex(members[1]), SourceRefIndex(i)});
    EXPECT_EQ(fromWholeArray.contains(helper), i == 0) << i;
    EXPECT_FALSE(fromSlice.contains(helper)) << i;
  }
  auto &body = structDef.getConstrainFuncOp().getBody().front();
  for (auto constant : body.getOps<felt::FeltConstantOp>()) {
    EXPECT_TRUE(fromSlice.contains(SourceRef(constant)));
  }
}

TEST_F(SourceRefTests, LiteralCallOperandGatesRangedOutputElements) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @helper : !felt.type
    function.def @compute(%value: !felt.type, %bound: !felt.type) -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %value: !felt.type, %bound: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %helper = struct.readm %self[@helper] : !struct.type<@Child>, !felt.type
      %zero = felt.const 0
      %condition = bool.cmp eq(%helper, %zero)
      scf.if %condition { scf.yield } else { scf.yield }
      constrain.eq %value, %zero : !felt.type
      constrain.eq %value, %bound : !felt.type
      function.return
    }
  }
  struct.def @Caller {
    struct.member @out : !array.type<3 x !felt.type>
    function.def @compute(%child: !struct.type<@Child>) -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@Caller>, !array.type<3 x !felt.type>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %zero = felt.const 0
      %one = felt.const 1
      scf.for %i = %c0 to %c2 step %c1 {
        %elem = array.read %out[%i] : !array.type<3 x !felt.type>, !felt.type
        function.call @Child::@constrain(%child, %elem, %one)
            : (!struct.type<@Child>, !felt.type, !felt.type) -> ()
      }
      %last = array.read %out[%c2] : !array.type<3 x !felt.type>, !felt.type
      function.call @Child::@constrain(%child, %last, %zero)
          : (!struct.type<@Child>, !felt.type, !felt.type) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto child = mod->lookupSymbol<StructDefOp>("Child");
  auto caller = mod->lookupSymbol<StructDefOp>("Caller");
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(caller);
  auto fn = caller.getConstrainFuncOp();
  SourceRef helper(fn.getArgument(1), {SourceRefIndex(*child.getOps<MemberDefOp>().begin())});
  auto outMember = *caller.getOps<MemberDefOp>().begin();
  for (int64_t i = 0; i < 3; ++i) {
    SourceRef element(fn.getArgument(0), {SourceRefIndex(outMember), SourceRefIndex(i)});
    EXPECT_EQ(graph.getConstrainingValues(element).contains(helper), i < 2) << i;
  }
}

TEST_F(SourceRefTests, CallerLiteralGatesRangedMemberEqualities) {
  static constexpr auto source = R"mlir(
!Pair = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @out : !Pair
    struct.member @helper : !felt.type
    function.def @compute(%bound: !felt.type) -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %bound: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@Child>, !Pair
      %helper = struct.readm %self[@helper] : !struct.type<@Child>, !felt.type
      %zero = felt.const 0
      %condition = bool.cmp eq(%helper, %zero)
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %v = array.read %out[%i] : !Pair, !felt.type
        scf.if %condition { scf.yield }
        constrain.eq %v, %zero : !felt.type
        constrain.eq %v, %bound : !felt.type
      }
      function.return
    }
  }
  struct.def @Caller {
    function.def @compute(%ones: !struct.type<@Child>, %zeros: !struct.type<@Child>)
        -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %ones: !struct.type<@Child>,
                            %zeros: !struct.type<@Child>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %zero = felt.const 0
      %one = felt.const 1
      function.call @Child::@constrain(%zeros, %zero) : (!struct.type<@Child>, !felt.type) -> ()
      function.call @Child::@constrain(%ones, %one) : (!struct.type<@Child>, !felt.type) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto child = mod->lookupSymbol<StructDefOp>("Child");
  auto parent = mod->lookupSymbol<StructDefOp>("Caller");
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(parent);
  auto fn = parent.getConstrainFuncOp();
  auto members = llvm::to_vector(child.getOps<MemberDefOp>());
  SourceRef oneHelper(fn.getArgument(1), {SourceRefIndex(members[1])});
  SourceRef zeroHelper(fn.getArgument(2), {SourceRefIndex(members[1])});
  for (int64_t i = 0; i < 2; ++i) {
    SourceRef oneOut(fn.getArgument(1), {SourceRefIndex(members[0]), SourceRefIndex(i)});
    SourceRef zeroOut(fn.getArgument(2), {SourceRefIndex(members[0]), SourceRefIndex(i)});
    EXPECT_TRUE(graph.getConstrainingValues(oneOut).contains(oneHelper)) << i;
    EXPECT_FALSE(graph.getConstrainingValues(zeroOut).contains(zeroHelper)) << i;
  }
}

TEST_F(SourceRefTests, CallerLiteralGatesBoundedLocalInitializerReads) {
  auto runCase = [&](StringRef operands, int64_t expectedOutputs) {
    SCOPED_TRACE(operands.str());
    std::string source = R"mlir(
!Pair = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @helper : !felt.type
    function.def @compute(%out0: !felt.type, %out1: !felt.type, %bound0: !felt.type, %bound1: !felt.type)
        -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %out0: !felt.type, %out1: !felt.type,
                            %bound0: !felt.type, %bound1: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %helper = struct.readm %self[@helper] : !struct.type<@Child>, !felt.type
      %zero = felt.const 0
      %condition = bool.cmp eq(%helper, %zero)
      %values = array.new %out0, %out1 : !Pair
      %bounds = array.new %bound0, %bound1 : !Pair
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %value = array.read %values[%i] : !Pair, !felt.type
        %elementBound = array.read %bounds[%i] : !Pair, !felt.type
        scf.if %condition { scf.yield } else { scf.yield }
        constrain.eq %value, %zero : !felt.type
        constrain.eq )mlir" +
                         operands.str() + R"mlir( : !felt.type
      }
      function.return
    }
  }
  struct.def @Caller {
    struct.member @out : !array.type<3 x !felt.type>
    function.def @compute(%child: !struct.type<@Child>) -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@Caller>, !array.type<3 x !felt.type>
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %one = felt.const 1
      %zero = felt.const 0
      %out0 = array.read %out[%c0] : !array.type<3 x !felt.type>, !felt.type
      %out1 = array.read %out[%c1] : !array.type<3 x !felt.type>, !felt.type
      function.call @Child::@constrain(%child, %out0, %out1, %one, %zero)
            : (!struct.type<@Child>, !felt.type, !felt.type, !felt.type, !felt.type) -> ()
      function.return
    }
  }
}
)mlir";
    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    auto child = mod->lookupSymbol<StructDefOp>("Child");
    auto caller = mod->lookupSymbol<StructDefOp>("Caller");
    ModuleAnalysisManager mam(*mod, nullptr);
    AnalysisManager am = mam;
    ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
    ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
    const auto &graph = analysis.getResult(caller);
    auto fn = caller.getConstrainFuncOp();
    SourceRef helper(fn.getArgument(1), {SourceRefIndex(*child.getOps<MemberDefOp>().begin())});
    auto outMember = *caller.getOps<MemberDefOp>().begin();
    for (int64_t i = 0; i < 3; ++i) {
      SourceRef element(fn.getArgument(0), {SourceRefIndex(outMember), SourceRefIndex(i)});
      EXPECT_EQ(graph.getConstrainingValues(element).contains(helper), i < expectedOutputs) << i;
    }
  };
  runCase("%value, %bound0", 2);
  runCase("%value, %elementBound", 1);
  runCase("%elementBound, %value", 1);
}

TEST_F(SourceRefTests, ConditionalMarkersRequireBothBooleanConstraints) {
  auto runCase = [&](StringRef constraints, bool usesZero, bool usesOne, bool followsHelper,
                     StringRef conditional =
                         "scf.if %condition { scf.yield } else { scf.yield }\n") {
    SCOPED_TRACE(conditional.str() + constraints.str());
    std::string source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Conditional {
    struct.member @out : !felt.type {llzk.pub, signal}
    struct.member @helper : !felt.type {signal}
    function.def @compute(%out: !felt.type, %helper: !felt.type, %other: !struct.type<@Conditional>)
        -> !struct.type<@Conditional> {
      %self = struct.new : !struct.type<@Conditional>
      struct.writem %self[@out] = %out : !struct.type<@Conditional>, !felt.type
      struct.writem %self[@helper] = %helper : !struct.type<@Conditional>, !felt.type
      function.return %self : !struct.type<@Conditional>
    }
    function.def @constrain(
        %self: !struct.type<@Conditional>, %outArg: !felt.type, %helperArg: !felt.type,
        %other: !struct.type<@Conditional>
    )
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@Conditional>, !felt.type
      %helper = struct.readm %self[@helper] : !struct.type<@Conditional>, !felt.type
      %otherHelper = struct.readm %other[@helper] : !struct.type<@Conditional>, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      %helperIsZero = bool.cmp eq(%helper, %zero)
      %helpersMatch = bool.cmp eq(%helperArg, %otherHelper)
      %condition = bool.and %helperIsZero, %helpersMatch : i1, i1
)mlir";
    source += conditional;
    source += constraints;
    source += R"mlir(
      function.return
    }
  }
}
)mlir";

    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    auto structDef = *mod->getOps<StructDefOp>().begin();
    auto constrainFn = structDef.getConstrainFuncOp();
    auto members = llvm::to_vector(structDef.getOps<MemberDefOp>());
    ModuleAnalysisManager mam(*mod, nullptr);
    AnalysisManager am = mam;
    ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
    ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
    const ConstraintDependencyGraph &graph = analysis.getResult(structDef);
    SourceRef out(constrainFn.getArgument(0), {SourceRefIndex(members[0])});
    SourceRef helper(constrainFn.getArgument(0), {SourceRefIndex(members[1])});
    auto constants = llvm::to_vector(constrainFn.getOps<felt::FeltConstantOp>());
    ASSERT_EQ(constants.size(), 2u);
    auto dependencies = graph.getConstrainingValues(out);
    EXPECT_EQ(dependencies.contains(SourceRef(constants[0])), usesZero);
    EXPECT_EQ(dependencies.contains(SourceRef(constants[1])), usesOne);
    EXPECT_EQ(dependencies.contains(helper), followsHelper);
    EXPECT_EQ(dependencies.contains(SourceRef(constrainFn.getArgument(2))), followsHelper);
    SourceRef otherHelper(constrainFn.getArgument(3), {SourceRefIndex(members[1])});
    EXPECT_EQ(dependencies.contains(otherHelper), followsHelper);
    SourceRef outArg(constrainFn.getArgument(1));
    EXPECT_FALSE(graph.getConstrainingValues(outArg).contains(helper));
  };

  const std::string zero = "      constrain.eq %out, %zero : !felt.type\n";
  const std::string one = "      constrain.eq %one, %out : !felt.type\n";
  runCase(zero + one, true, true, true);
  runCase(zero + one, true, true, true, "scf.if %condition { scf.yield }\n");
  runCase(zero + one, true, true, false, R"mlir(
      %unused = scf.if %condition -> (!felt.type) {
        scf.yield %zero : !felt.type
      } else {
        scf.yield %one : !felt.type
      }
)mlir");
  runCase(zero, true, false, false);
  runCase(one, false, true, false);
  runCase(
      R"mlir(
      %sum = felt.add %out, %one
      constrain.eq %sum, %zero : !felt.type
)mlir",
      true, true, false
  );
  // Even a calculation with one distinct source does not identify its operand.
  runCase(
      zero + R"mlir(
      %double = felt.add %out, %out
      constrain.eq %double, %one : !felt.type
)mlir",
      true, true, false
  );
  const std::string readEquality = R"mlir(
      %i = arith.constant 0 : index
      %j = arith.constant 1 : index
      %selected = array.read %values[%i] : !array.type<2 x !felt.type>, !felt.type
      %literal = array.read %values[%j] : !array.type<2 x !felt.type>, !felt.type
      constrain.eq %selected, %literal : !felt.type
)mlir";
  const std::string values = "      %values = array.new %out, %one : !array.type<2 x !felt.type>\n";
  runCase(zero + values + readEquality, true, true, true);
  const std::string length = "      %len = array.len %values, %i : !array.type<2 x !felt.type>\n";
  runCase(zero + values + readEquality + length, true, true, true);
  runCase(
      zero + R"mlir(
      %double = felt.add %out, %out
      %values = array.new %double, %one : !array.type<2 x !felt.type>
)mlir" + readEquality,
      true, true, false
  );
  runCase(
      zero + values + R"mlir(
      %first = arith.constant 0 : index
      %double = felt.add %out, %out
      array.write %values[%first] = %double : !array.type<2 x !felt.type>, !felt.type
)mlir" + readEquality,
      true, true, false
  );
  const std::string extractRow = R"mlir(
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %matrix = array.new %outArg, %outArg, %out, %outArg : !array.type<2,2 x !felt.type>
      %row = array.extract %matrix[%c1] : !array.type<2,2 x !felt.type>
)mlir";
  const std::string constrainFirst = R"mlir(
      %first = array.read %row[%c0] : !array.type<2 x !felt.type>, !felt.type
      constrain.eq %first, %zero : !felt.type
      constrain.eq %first, %one : !felt.type
)mlir";
  runCase(extractRow + constrainFirst, true, true, true);
  runCase(
      extractRow + R"mlir(
      %double = felt.add %out, %out
      array.write %row[%c0] = %double : !array.type<2 x !felt.type>, !felt.type
)mlir" + constrainFirst,
      true, true, false
  );
}

TEST_F(SourceRefTests, BooleanEqualitiesThroughBoundedLocalInitializerReads) {
  static constexpr auto source = R"mlir(
!Values = !array.type<6 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Local {
    function.def @compute(%helper: !felt.type, %out0: !felt.type, %out1: !felt.type,
                          %x: !felt.type, %outside: !felt.type) -> !struct.type<@Local> {
      %self = struct.new : !struct.type<@Local>
      function.return %self : !struct.type<@Local>
    }
    function.def @constrain(%self: !struct.type<@Local>, %helper: !felt.type, %out0: !felt.type,
                            %out1: !felt.type, %x: !felt.type, %outside: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %zero = felt.const 0
      %one = felt.const 1
      %condition = bool.cmp eq(%helper, %zero)
      %double = felt.add %x, %x
      %values = array.new %outside, %out0, %outside, %double, %outside, %out1 : !Values
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c6 = arith.constant 6 : index
      scf.for %i = %c1 to %c6 step %c2 {
        %value = array.read %values[%i] : !Values, !felt.type
        scf.if %condition { scf.yield } else { scf.yield }
        constrain.eq %value, %zero : !felt.type
        constrain.eq %value, %one : !felt.type
      }
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto local = mod->lookupSymbol<StructDefOp>("Local");
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  auto fn = local.getConstrainFuncOp();
  const auto &graph = analysis.getResult(local);
  SourceRef helper(fn.getArgument(1)), out0(fn.getArgument(2)), out1(fn.getArgument(3));
  SourceRef x(fn.getArgument(4)), outside(fn.getArgument(5));
  EXPECT_TRUE(graph.getConstrainingValues(out0).contains(helper));
  EXPECT_TRUE(graph.getConstrainingValues(out1).contains(helper));
  EXPECT_FALSE(graph.getConstrainingValues(x).contains(helper));
  EXPECT_FALSE(graph.getConstrainingValues(outside).contains(helper));
}

TEST_F(SourceRefTests, BooleanEqualitiesFromPairedInitializerReads) {
  auto runCase = [&](StringRef bounds, StringRef equalityOperands, int expectedOutput) {
    SCOPED_TRACE(bounds.str());
    std::string source = R"mlir(
!Pair = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Local {
    struct.member @out0 : !felt.type
    struct.member @out1 : !felt.type
    struct.member @helper : !felt.type
    function.def @compute() -> !struct.type<@Local> {
      %self = struct.new : !struct.type<@Local>
      function.return %self : !struct.type<@Local>
    }
    function.def @constrain(%self: !struct.type<@Local>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out0 = struct.readm %self[@out0] : !struct.type<@Local>, !felt.type
      %out1 = struct.readm %self[@out1] : !struct.type<@Local>, !felt.type
      %helper = struct.readm %self[@helper] : !struct.type<@Local>, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      %sum = felt.add %one, %one
      %values = array.new %out0, %out1 : !Pair
      %bounds = array.new )mlir" +
                         bounds.str() + R"mlir( : !Pair
      %condition = bool.cmp eq(%helper, %zero)
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %v = array.read %values[%i] : !Pair, !felt.type
        %b = array.read %bounds[%i] : !Pair, !felt.type
        scf.if %condition { scf.yield }
        constrain.eq %v, %zero : !felt.type
        constrain.eq )mlir" +
                         equalityOperands.str() + R"mlir( : !felt.type
      }
      function.return
    }
  }
}
)mlir";
    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    auto local = mod->lookupSymbol<StructDefOp>("Local");
    ModuleAnalysisManager mam(*mod, nullptr);
    AnalysisManager am = mam;
    ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
    ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
    const auto &graph = analysis.getResult(local);
    auto self = local.getConstrainFuncOp().getArgument(0);
    auto members = llvm::to_vector(local.getOps<MemberDefOp>());
    SourceRef helper(self, {SourceRefIndex(members[2])});
    for (int i = 0; i < 2; ++i) {
      SourceRef out(self, {SourceRefIndex(members[i])});
      EXPECT_EQ(graph.getConstrainingValues(out).contains(helper), i == expectedOutput) << i;
    }
  };
  runCase("%one, %zero", "%v, %b", 0);
  runCase("%sum, %one", "%b, %v", 1);
}

TEST_F(SourceRefTests, BooleanEqualitiesFromBoundedInitializerLiterals) {
  static constexpr auto source = R"mlir(
!Pair = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @InitializerLiterals {
    struct.member @out : !Pair
    struct.member @helper : !felt.type
    struct.member @mixedOut : !Pair
    function.def @compute() -> !struct.type<@InitializerLiterals> {
      %self = struct.new : !struct.type<@InitializerLiterals>
      function.return %self : !struct.type<@InitializerLiterals>
    }
    function.def @constrain(%self: !struct.type<@InitializerLiterals>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out]
          : !struct.type<@InitializerLiterals>, !Pair
      %helper = struct.readm %self[@helper] : !struct.type<@InitializerLiterals>, !felt.type
      %mixedOut = struct.readm %self[@mixedOut] : !struct.type<@InitializerLiterals>, !Pair
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %zero = felt.const 0
      %one = felt.const 1
      %condition = bool.cmp eq(%helper, %zero)
      %ones = array.new %one, %one : !Pair
      %mixed = array.new %one, %zero : !Pair
      scf.for %i = %c0 to %c2 step %c1 {
        %unit = array.read %ones[%i] : !Pair, !felt.type
        %element = array.read %out[%i] : !Pair, !felt.type
        scf.if %condition { scf.yield }
        constrain.eq %element, %zero : !felt.type
        constrain.eq %element, %unit : !felt.type
        %literal = array.read %mixed[%i] : !Pair, !felt.type
        %mixedElement = array.read %mixedOut[%i] : !Pair, !felt.type
        scf.if %condition { scf.yield }
        constrain.eq %mixedElement, %zero : !felt.type
        constrain.eq %literal, %mixedElement : !felt.type
      }
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto self = structDef.getConstrainFuncOp().getArgument(0);
  auto members = llvm::to_vector(structDef.getOps<MemberDefOp>());
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(structDef);

  SourceRef helper(self, {SourceRefIndex(members[1])});
  for (int64_t i = 0; i < 2; ++i) {
    SourceRef element(self, {SourceRefIndex(members[0]), SourceRefIndex(i)});
    EXPECT_TRUE(graph.getConstrainingValues(element).contains(helper)) << i;
    SourceRef mixedElement(self, {SourceRefIndex(members[2]), SourceRefIndex(i)});
    EXPECT_EQ(graph.getConstrainingValues(mixedElement).contains(helper), i == 0) << i;
  }
}

TEST_F(SourceRefTests, BooleanEqualitiesTranslateThroughDirectArrayInitializers) {
  static constexpr auto source = R"mlir(
!Pair = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @helper : !felt.type
    function.def @compute(%pair: !Pair) -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %pair: !Pair)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %helper = struct.readm %self[@helper] : !struct.type<@Child>, !felt.type
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %first = array.read %pair[%c0] : !Pair, !felt.type
      %second = array.read %pair[%c1] : !Pair, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      %condition = bool.cmp eq(%helper, %zero)
      scf.if %condition { scf.yield } else { scf.yield }
      constrain.eq %first, %zero : !felt.type
      constrain.eq %first, %one : !felt.type
      scf.if %condition { scf.yield } else { scf.yield }
      constrain.eq %second, %zero : !felt.type
      constrain.eq %second, %one : !felt.type
      function.return
    }
  }
  struct.def @Caller {
    function.def @compute(%child: !struct.type<@Child>, %out: !felt.type, %x: !felt.type, %original: !felt.type)
        -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>,
                            %out: !felt.type, %x: !felt.type, %original: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %computed = felt.add %x, %x
      %pair = array.new %out, %computed : !Pair
      function.call @Child::@constrain(%child, %pair) : (!struct.type<@Child>, !Pair) -> ()
      %written = array.new %original, %computed : !Pair
      %c0 = arith.constant 0 : index
      array.write %written[%c0] = %computed : !Pair, !felt.type
      function.call @Child::@constrain(%child, %written) : (!struct.type<@Child>, !Pair) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto child = mod->lookupSymbol<StructDefOp>("Child");
  auto caller = mod->lookupSymbol<StructDefOp>("Caller");
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  auto callerFn = caller.getConstrainFuncOp();
  const auto &graph = analysis.getResult(caller);
  SourceRef helper(callerFn.getArgument(1), {SourceRefIndex(*child.getOps<MemberDefOp>().begin())});
  EXPECT_TRUE(graph.getConstrainingValues(SourceRef(callerFn.getArgument(2))).contains(helper));
  EXPECT_FALSE(graph.getConstrainingValues(SourceRef(callerFn.getArgument(4))).contains(helper));
  auto fromArithmetic = graph.getConstrainingValues(SourceRef(callerFn.getArgument(3)));
  EXPECT_FALSE(fromArithmetic.contains(helper));
  for (auto constant : child.getConstrainFuncOp().getOps<felt::FeltConstantOp>()) {
    EXPECT_TRUE(fromArithmetic.contains(SourceRef(constant)));
  }
}

TEST_F(SourceRefTests, BooleanEqualitiesTranslateThroughExtractedCallOperands) {
  static constexpr auto source = R"mlir(
!Matrix = !array.type<2,2 x !felt.type>
!Row = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @helper : !felt.type
    function.def @compute(%row: !Row) -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %row: !Row)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %helper = struct.readm %self[@helper] : !struct.type<@Child>, !felt.type
      %c0 = arith.constant 0 : index
      %first = array.read %row[%c0] : !Row, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      %condition = bool.cmp eq(%helper, %zero)
      scf.if %condition { scf.yield } else { scf.yield }
      constrain.eq %first, %zero : !felt.type
      constrain.eq %first, %one : !felt.type
      function.return
    }
  }
  struct.def @Caller {
    function.def @compute(%child: !struct.type<@Child>, %out0: !felt.type, %out1: !felt.type,
                          %otherRow: !felt.type, %original: !felt.type) -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>,
                            %out0: !felt.type, %out1: !felt.type, %otherRow: !felt.type,
                            %original: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %matrix = array.new %otherRow, %otherRow, %out0, %out1 : !Matrix
      %row = array.extract %matrix[%c1] : !Matrix
      function.call @Child::@constrain(%child, %row) : (!struct.type<@Child>, !Row) -> ()
      %mutableMatrix = array.new %otherRow, %otherRow, %original, %out1 : !Matrix
      %overwritten = array.extract %mutableMatrix[%c1] : !Matrix
      %one = felt.const 1
      array.write %overwritten[%c0] = %one : !Row, !felt.type
      function.call @Child::@constrain(%child, %overwritten) : (!struct.type<@Child>, !Row) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto child = mod->lookupSymbol<StructDefOp>("Child");
  auto caller = mod->lookupSymbol<StructDefOp>("Caller");
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  auto fn = caller.getConstrainFuncOp();
  const auto &graph = analysis.getResult(caller);
  SourceRef helper(fn.getArgument(1), {SourceRefIndex(*child.getOps<MemberDefOp>().begin())});
  SourceRef out0(fn.getArgument(2)), out1(fn.getArgument(3));
  SourceRef otherRow(fn.getArgument(4)), original(fn.getArgument(5));
  EXPECT_TRUE(graph.getConstrainingValues(out0).contains(helper));
  EXPECT_FALSE(graph.getConstrainingValues(out1).contains(helper));
  EXPECT_FALSE(graph.getConstrainingValues(otherRow).contains(helper));
  EXPECT_FALSE(graph.getConstrainingValues(original).contains(helper));
}

TEST_F(SourceRefTests, BooleanEqualitiesTranslateThroughForwardedArrayInitializers) {
  auto runCase = [&](StringRef beforeRead, bool expectHelper,
                     StringRef read = "%first = array.read %values[%i, %i] : !Matrix, !felt.type") {
    SCOPED_TRACE(beforeRead.str());
    std::string source = R"mlir(
!Matrix = !array.type<2,1 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Leaf {
    struct.member @helper : !felt.type
    function.def @compute(%values: !Matrix) -> !struct.type<@Leaf> {
      %self = struct.new : !struct.type<@Leaf>
      function.return %self : !struct.type<@Leaf>
    }
    function.def @constrain(%self: !struct.type<@Leaf>, %values: !Matrix)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %helper = struct.readm %self[@helper] : !struct.type<@Leaf>, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      %i = arith.constant 0 : index
)mlir" + beforeRead.str() +
                         "\n      " + read.str() +
                         R"mlir(
      %condition = bool.cmp eq(%helper, %zero)
      scf.if %condition { scf.yield } else { scf.yield }
      constrain.eq %first, %zero : !felt.type
      constrain.eq %first, %one : !felt.type
      function.return
    }
  }
  struct.def @Relay {
    function.def @compute(%leaf: !struct.type<@Leaf>, %values: !Matrix) -> !struct.type<@Relay> {
      %self = struct.new : !struct.type<@Relay>
      function.return %self : !struct.type<@Relay>
    }
    function.def @constrain(%self: !struct.type<@Relay>, %leaf: !struct.type<@Leaf>, %values: !Matrix)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      function.call @Leaf::@constrain(%leaf, %values) : (!struct.type<@Leaf>, !Matrix) -> ()
      function.return
    }
  }
  struct.def @Caller {
    function.def @compute(%leaf: !struct.type<@Leaf>, %relay: !struct.type<@Relay>,
                          %out0: !felt.type, %out1: !felt.type, %direct: !felt.type)
        -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %leaf: !struct.type<@Leaf>,
                            %relay: !struct.type<@Relay>, %out0: !felt.type,
                            %out1: !felt.type, %direct: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %directMatrix = array.new %direct, %out1 : !Matrix
      function.call @Leaf::@constrain(%leaf, %directMatrix) : (!struct.type<@Leaf>, !Matrix) -> ()
      %matrix = array.new %out0, %out1 : !Matrix
      function.call @Relay::@constrain(%relay, %leaf, %matrix)
          : (!struct.type<@Relay>, !struct.type<@Leaf>, !Matrix) -> ()
      function.return
    }
  }
}
)mlir";
    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    auto leaf = mod->lookupSymbol<StructDefOp>("Leaf");
    auto caller = mod->lookupSymbol<StructDefOp>("Caller");
    ModuleAnalysisManager mam(*mod, nullptr);
    AnalysisManager am = mam;
    ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
    ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
    const auto &graph = analysis.getResult(caller);
    auto fn = caller.getConstrainFuncOp();
    SourceRef helper(fn.getArgument(1), {SourceRefIndex(*leaf.getOps<MemberDefOp>().begin())});
    SourceRef out0(fn.getArgument(3)), out1(fn.getArgument(4)), direct(fn.getArgument(5));
    EXPECT_EQ(graph.getConstrainingValues(direct).contains(helper), expectHelper);
    EXPECT_EQ(graph.getConstrainingValues(out0).contains(helper), expectHelper);
    EXPECT_FALSE(graph.getConstrainingValues(out1).contains(helper));
  };
  runCase("", true);
  runCase(
      R"mlir(
      %row1 = arith.constant 1 : index
      %unused = array.extract %values[%row1] : !Matrix
)mlir",
      true
  );
  runCase("      array.write %values[%i, %i] = %one : !Matrix, !felt.type", false);
  runCase(
      R"mlir(
      %row0 = array.extract %values[%i] : !Matrix
      array.write %row0[%i] = %one : !array.type<1 x !felt.type>, !felt.type
)mlir",
      false, "%first = array.read %row0[%i] : !array.type<1 x !felt.type>, !felt.type"
  );
}

TEST_F(SourceRefTests, RangedBooleanEqualitiesTranslateThroughArrayInitializers) {
  static constexpr auto source = R"mlir(
!Values = !array.type<3 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @helper : !felt.type
    function.def @compute(%values: !Values) -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %values: !Values)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %helper = struct.readm %self[@helper] : !struct.type<@Child>, !felt.type
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %zero = felt.const 0
      %one = felt.const 1
      %condition = bool.cmp eq(%helper, %zero)
      scf.for %i = %c0 to %c2 step %c1 {
        %item = array.read %values[%i] : !Values, !felt.type
        scf.if %condition { scf.yield } else { scf.yield }
        constrain.eq %item, %zero : !felt.type
        constrain.eq %item, %one : !felt.type
      }
      function.return
    }
  }
  struct.def @Caller {
    function.def @compute(%child: !struct.type<@Child>,
                          %out0: !felt.type, %out1: !felt.type, %outside: !felt.type)
        -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>,
                            %out0: !felt.type, %out1: !felt.type, %outside: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %values = array.new %out0, %out1, %outside : !Values
      function.call @Child::@constrain(%child, %values) : (!struct.type<@Child>, !Values) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto child = mod->lookupSymbol<StructDefOp>("Child");
  auto caller = mod->lookupSymbol<StructDefOp>("Caller");
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  auto childFn = child.getConstrainFuncOp();
  auto callerFn = caller.getConstrainFuncOp();
  SourceRefIndex helperMember(*child.getOps<MemberDefOp>().begin());
  SourceRef childHelper(childFn.getArgument(0), {helperMember});
  SourceRef callerHelper(callerFn.getArgument(1), {helperMember});
  for (unsigned i = 0; i < 3; ++i) {
    SourceRef childElement(childFn.getArgument(1), {SourceRefIndex(i)});
    SourceRef callerInput(callerFn.getArgument(2 + i));
    EXPECT_EQ(
        analysis.getResult(child).getConstrainingValues(childElement).contains(childHelper), i < 2
    ) << "child element "
      << i;
    EXPECT_EQ(
        analysis.getResult(caller).getConstrainingValues(callerInput).contains(callerHelper), i < 2
    ) << "caller input "
      << i;
  }
}

/// Check which caller outputs depend on the helper after specializing the child's equalities.
static void checkArrayInitializerAliases(
    MLIRContext &ctx, StringRef constraints, StringRef bounds, bool expectOut0, bool expectOut1
) {
  SCOPED_TRACE(bounds.str());
  std::string source = R"mlir(
!Pair = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @helper : !felt.type
    function.def @compute(%values: !Pair, %bounds: !Pair) -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %values: !Pair, %bounds: !Pair)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %helper = struct.readm %self[@helper] : !struct.type<@Child>, !felt.type
      %zero = felt.const 0
      %condition = bool.cmp eq(%helper, %zero)
      %c0 = arith.constant 0 : index
)mlir" + constraints.str() +
                       R"mlir(
      function.return
    }
  }
  struct.def @Caller {
    function.def @compute(%child: !struct.type<@Child>, %out0: !felt.type, %out1: !felt.type)
        -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>,
                            %out0: !felt.type, %out1: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %one = felt.const 1
      %zero = felt.const 0
      %values = array.new %out0, %out1 : !Pair
      %bounds = array.new )mlir" +
                       bounds.str() + R"mlir( : !Pair
      function.call @Child::@constrain(%child, %values, %bounds) : (!struct.type<@Child>, !Pair, !Pair) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto child = mod->lookupSymbol<StructDefOp>("Child");
  auto caller = mod->lookupSymbol<StructDefOp>("Caller");
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  auto callerFn = caller.getConstrainFuncOp();
  const auto &graph = analysis.getResult(caller);
  SourceRef helper(callerFn.getArgument(1), {SourceRefIndex(*child.getOps<MemberDefOp>().begin())});
  SourceRef out0(callerFn.getArgument(2)), out1(callerFn.getArgument(3));
  EXPECT_EQ(graph.getConstrainingValues(out0).contains(helper), expectOut0);
  EXPECT_EQ(graph.getConstrainingValues(out1).contains(helper), expectOut1);
}

TEST_F(SourceRefTests, RangedEqualityAliasesTranslateThroughArrayInitializers) {
  static constexpr auto constraints = R"mlir(
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %value = array.read %values[%i] : !Pair, !felt.type
        %bound = array.read %bounds[%i] : !Pair, !felt.type
        scf.if %condition { scf.yield } else { scf.yield }
        constrain.eq %value, %zero : !felt.type
        constrain.eq %value, %bound : !felt.type
      }
)mlir";
  checkArrayInitializerAliases(ctx, constraints, "%one, %one", true, true);
  checkArrayInitializerAliases(ctx, constraints, "%one, %zero", true, false);
  checkArrayInitializerAliases(ctx, constraints, "%zero, %one", false, true);
}

TEST_F(SourceRefTests, WholeArrayEqualityAliasesTranslateThroughArrayInitializers) {
  static constexpr auto constraints = R"mlir(
      constrain.eq %values, %bounds : !Pair
      %value = array.read %values[%c0] : !Pair, !felt.type
      scf.if %condition { scf.yield } else { scf.yield }
      constrain.eq %value, %zero : !felt.type
)mlir";
  checkArrayInitializerAliases(ctx, constraints, "%one, %one", true, false);
  checkArrayInitializerAliases(ctx, constraints, "%zero, %one", false, false);
}

TEST_F(SourceRefTests, ConditionalMarkersRespectLoopIndexedScalarCallOperands) {
  static constexpr auto source = R"mlir(
!Values = !array.type<4 x !felt.type>
!Pair = !array.type<2 x !felt.type>
!Long = !array.type<257 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Child {
    function.def @compute(%val: !felt.type, %helper: !felt.type) -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %val: !felt.type, %helper: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %zero = felt.const 0
      %one = felt.const 1
      %condition = bool.cmp eq(%helper, %zero)
      scf.if %condition { scf.yield }
      constrain.eq %val, %zero : !felt.type
      constrain.eq %val, %one : !felt.type
      function.return
    }
  }
  struct.def @Caller {
    struct.member @out : !Values
    struct.member @helper : !felt.type
    struct.member @pairedOut : !Values
    struct.member @helpers : !Values
    struct.member @out0 : !felt.type
    struct.member @out1 : !felt.type
    struct.member @unitOut : !Long
    struct.member @unitHelpers : !Long
    struct.member @independentOut : !Pair
    struct.member @independentHelpers : !Pair
    function.def @compute(%child: !struct.type<@Child>) -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out]
          : !struct.type<@Caller>, !Values
      %helper = struct.readm %self[@helper] : !struct.type<@Caller>, !felt.type
      %pairedOut = struct.readm %self[@pairedOut] : !struct.type<@Caller>, !Values
      %helpers = struct.readm %self[@helpers] : !struct.type<@Caller>, !Values
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %c4 = arith.constant 4 : index
      %c1 = arith.constant 1 : index
      %h0 = array.read %helpers[%c0] : !Values, !felt.type
      %h1 = array.read %helpers[%c1] : !Values, !felt.type
      %h2 = array.read %helpers[%c2] : !Values, !felt.type
      %h3 = array.read %helpers[%c3] : !Values, !felt.type
      %localHelpers = array.new %h0, %h1, %h2, %h3 : !Values
      scf.for %i = %c0 to %c4 step %c2 {
        %value = array.read %out[%i] : !Values, !felt.type
        function.call @Child::@constrain(%child, %value, %helper)
            : (!struct.type<@Child>, !felt.type, !felt.type) -> ()
        %paired = array.read %pairedOut[%i] : !Values, !felt.type
        %pointwise = array.read %localHelpers[%i] : !Values, !felt.type
        function.call @Child::@constrain(%child, %paired, %pointwise)
            : (!struct.type<@Child>, !felt.type, !felt.type) -> ()
      }
      %out0 = struct.readm %self[@out0] : !struct.type<@Caller>, !felt.type
      %out1 = struct.readm %self[@out1] : !struct.type<@Caller>, !felt.type
      %values = array.new %out0, %out1 : !Pair
      %unitOut = struct.readm %self[@unitOut] : !struct.type<@Caller>, !Long
      %unitHelpers = struct.readm %self[@unitHelpers] : !struct.type<@Caller>, !Long
      %independentOut = struct.readm %self[@independentOut] : !struct.type<@Caller>, !Pair
      %independentHelpers = struct.readm %self[@independentHelpers] : !struct.type<@Caller>, !Pair
      scf.for %i = %c0 to %c2 step %c1 {
        %value = array.read %values[%i] : !Pair, !felt.type
        function.call @Child::@constrain(%child, %value, %helper)
            : (!struct.type<@Child>, !felt.type, !felt.type) -> ()
        %independent = array.read %independentOut[%i] : !Pair, !felt.type
        scf.for %j = %c0 to %c2 step %c1 {
          %other = array.read %independentHelpers[%j] : !Pair, !felt.type
          function.call @Child::@constrain(%child, %independent, %other)
              : (!struct.type<@Child>, !felt.type, !felt.type) -> ()
        }
        %same = array.read %independentHelpers[%i] : !Pair, !felt.type
        function.call @Child::@constrain(%child, %independent, %same)
            : (!struct.type<@Child>, !felt.type, !felt.type) -> ()
      }
      %c257 = arith.constant 257 : index
      scf.for %i = %c0 to %c257 step %c1 {
        %output = array.read %unitOut[%i] : !Long, !felt.type
        %indexedHelper = array.read %unitHelpers[%i] : !Long, !felt.type
        function.call @Child::@constrain(%child, %output, %indexedHelper)
            : (!struct.type<@Child>, !felt.type, !felt.type) -> ()
      }
      %last = array.read %out[%c3] : !Values, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      constrain.eq %last, %zero : !felt.type
      constrain.eq %last, %one : !felt.type
      function.return
    }
  }
  struct.def @Top {
    function.def @compute(%caller: !struct.type<@Caller>, %child: !struct.type<@Child>)
        -> !struct.type<@Top> {
      %self = struct.new : !struct.type<@Top>
      function.return %self : !struct.type<@Top>
    }
    function.def @constrain(%self: !struct.type<@Top>, %caller: !struct.type<@Caller>,
                            %child: !struct.type<@Child>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      function.call @Caller::@constrain(%caller, %child)
          : (!struct.type<@Caller>, !struct.type<@Child>) -> ()
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = mod->lookupSymbol<StructDefOp>("Caller");
  auto self = structDef.getConstrainFuncOp().getArgument(0);
  auto members = llvm::to_vector(structDef.getOps<MemberDefOp>());
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(structDef);

  SourceRef helper(self, {SourceRefIndex(members[1])});
  for (int64_t i = 0; i < 4; ++i) {
    SourceRef element(self, {SourceRefIndex(members[0]), SourceRefIndex(i)});
    EXPECT_EQ(graph.getConstrainingValues(element).contains(helper), i % 2 == 0) << i;
    SourceRef paired(self, {SourceRefIndex(members[2]), SourceRefIndex(i)});
    const auto deps = graph.getConstrainingValues(paired);
    for (int64_t j = 0; j < 4; ++j) {
      SourceRef pointwise(self, {SourceRefIndex(members[3]), SourceRefIndex(j)});
      EXPECT_EQ(deps.contains(pointwise), i % 2 == 0 && i == j) << i << ", " << j;
    }
  }
  for (auto member : {members[4], members[5]}) {
    SourceRef output(self, {SourceRefIndex(member)});
    EXPECT_TRUE(graph.getConstrainingValues(output).contains(helper)) << member.getSymName().str();
  }
  auto checkUnitStep = [&](const ConstraintDependencyGraph &result, BlockArgument caller) {
    SourceRef helpers(caller, {SourceRefIndex(members[7])});
    for (int64_t i = 0; i < 2; ++i) {
      SourceRef output(caller, {SourceRefIndex(members[6]), SourceRefIndex(i)});
      SourceRef matchingHelper(caller, {SourceRefIndex(members[7]), SourceRefIndex(i)});
      auto deps = result.getConstrainingValues(output);
      EXPECT_TRUE(deps.contains(matchingHelper)) << i;
      EXPECT_FALSE(llvm::any_of(deps, [&](const SourceRef &dep) {
        return dep.isValidPrefix(helpers) && dep != matchingHelper;
      })) << i;

      SourceRef independent(caller, {SourceRefIndex(members[8]), SourceRefIndex(i)});
      auto independentDeps = result.getConstrainingValues(independent);
      for (int64_t j = 0; j < 2; ++j) {
        SourceRef target(caller, {SourceRefIndex(members[9]), SourceRefIndex(j)});
        EXPECT_TRUE(
            llvm::any_of(
                independentDeps, [&](const SourceRef &dep) { return dep.overlaps(target); }
            )
        ) << i
          << ", " << j;
      }
    }
  };
  checkUnitStep(graph, self);
  auto top = mod->lookupSymbol<StructDefOp>("Top");
  checkUnitStep(analysis.getResult(top), top.getConstrainFuncOp().getArgument(1));
}

TEST_F(SourceRefTests, CallerBooleanEvidenceFollowsCorrelatedScalarAliases) {
  for (int64_t constrainedBounds : {2, 1}) {
    SCOPED_TRACE(constrainedBounds);
    std::string source = R"mlir(
!Pair = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Child {
    function.def @compute(%value: !felt.type, %bound: !felt.type, %helper: !felt.type)
        -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %value: !felt.type,
                            %bound: !felt.type, %helper: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %zero = felt.const 0
      %condition = bool.cmp eq(%helper, %zero)
      scf.if %condition { scf.yield }
      constrain.eq %value, %zero : !felt.type
      constrain.eq %value, %bound : !felt.type
      function.return
    }
  }
  struct.def @Caller {
    struct.member @out : !Pair
    struct.member @bounds : !Pair
    struct.member @helper : !felt.type
    function.def @compute(%child: !struct.type<@Child>) -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@Caller>, !Pair
      %bounds = struct.readm %self[@bounds] : !struct.type<@Caller>, !Pair
      %helper = struct.readm %self[@helper] : !struct.type<@Caller>, !felt.type
      %one = felt.const 1
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %limit = arith.constant )mlir" +
                         std::to_string(constrainedBounds) + R"mlir( : index
      scf.for %i = %c0 to %limit step %c1 {
        %bound = array.read %bounds[%i] : !Pair, !felt.type
        constrain.eq %bound, %one : !felt.type
      }
      scf.for %i = %c0 to %c2 step %c1 {
        %value = array.read %out[%i] : !Pair, !felt.type
        %bound = array.read %bounds[%i] : !Pair, !felt.type
        function.call @Child::@constrain(%child, %value, %bound, %helper)
            : (!struct.type<@Child>, !felt.type, !felt.type, !felt.type) -> ()
      }
      function.return
    }
  }
}
)mlir";
    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    auto caller = mod->lookupSymbol<StructDefOp>("Caller");
    auto self = caller.getConstrainFuncOp().getArgument(0);
    auto members = llvm::to_vector(caller.getOps<MemberDefOp>());
    ModuleAnalysisManager mam(*mod, nullptr);
    AnalysisManager am = mam;
    ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
    ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
    const auto &graph = analysis.getResult(caller);
    SourceRef helper(self, {SourceRefIndex(members[2])});
    for (int64_t i = 0; i < 2; ++i) {
      SourceRef output(self, {SourceRefIndex(members[0]), SourceRefIndex(i)});
      EXPECT_EQ(graph.getConstrainingValues(output).contains(helper), i < constrainedBounds) << i;
    }
  }
}

TEST_F(SourceRefTests, CallerBooleanEvidenceFollowsExtractedArrayAliases) {
  auto runCase = [&](StringRef equality, int64_t constrainedRows) {
    SCOPED_TRACE(equality.str());
    SCOPED_TRACE(constrainedRows);
    std::string source = R"mlir(
!Row = !array.type<2 x !felt.type>
!Matrix = !array.type<2,2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Child {
    function.def @compute(%values: !Row, %bounds: !Row, %helper: !felt.type,
                          %independentValues: !Row, %independentHelpers: !Row)
        -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %values: !Row, %bounds: !Row,
                            %helper: !felt.type, %independentValues: !Row,
                            %independentHelpers: !Row)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %zero = felt.const 0
      %condition = bool.cmp eq(%helper, %zero)
      %c0 = arith.constant 0 : index
      %value = array.read %values[%c0] : !Row, !felt.type
      %bound = array.read %bounds[%c0] : !Row, !felt.type
      constrain.eq )mlir" +
                         equality.str() + R"mlir(
      scf.if %condition { scf.yield }
      constrain.eq %value, %zero : !felt.type
      %one = felt.const 1
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %j = %c0 to %c2 step %c1 {
        %output = array.read %independentValues[%j] : !Row, !felt.type
        scf.for %k = %c0 to %c2 step %c1 {
          %other = array.read %independentHelpers[%k] : !Row, !felt.type
          %independentCondition = bool.cmp eq(%other, %zero)
          scf.if %independentCondition { scf.yield }
          constrain.eq %output, %zero : !felt.type
          constrain.eq %output, %one : !felt.type
        }
      }
      function.return
    }
  }
  struct.def @Caller {
    struct.member @out : !Matrix
    struct.member @bounds : !Matrix
    struct.member @helper : !felt.type
    struct.member @independentOut : !Matrix
    struct.member @independentHelpers : !Matrix
    function.def @compute(%child: !struct.type<@Child>) -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@Caller>, !Matrix
      %bounds = struct.readm %self[@bounds] : !struct.type<@Caller>, !Matrix
      %helper = struct.readm %self[@helper] : !struct.type<@Caller>, !felt.type
      %independentOut = struct.readm %self[@independentOut] : !struct.type<@Caller>, !Matrix
      %independentHelpers = struct.readm %self[@independentHelpers] : !struct.type<@Caller>, !Matrix
      %one = felt.const 1
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %limit = arith.constant )mlir" +
                         std::to_string(constrainedRows) + R"mlir( : index
      scf.for %i = %c0 to %limit step %c1 {
        %bound = array.read %bounds[%i, %c0] : !Matrix, !felt.type
        constrain.eq %bound, %one : !felt.type
      }
      scf.for %i = %c0 to %c2 step %c1 {
        %valuesRow = array.extract %out[%i] : !Matrix
        %boundsRow = array.extract %bounds[%i] : !Matrix
        %independentValuesRow = array.extract %independentOut[%i] : !Matrix
        %independentHelpersRow = array.extract %independentHelpers[%i] : !Matrix
        function.call @Child::@constrain(%child, %valuesRow, %boundsRow, %helper,
                                         %independentValuesRow, %independentHelpersRow)
            : (!struct.type<@Child>, !Row, !Row, !felt.type, !Row, !Row) -> ()
      }
      function.return
    }
  }
}
)mlir";
    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    auto caller = mod->lookupSymbol<StructDefOp>("Caller");
    auto self = caller.getConstrainFuncOp().getArgument(0);
    auto members = llvm::to_vector(caller.getOps<MemberDefOp>());
    ModuleAnalysisManager mam(*mod, nullptr);
    AnalysisManager am = mam;
    ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
    ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
    const auto &graph = analysis.getResult(caller);
    SourceRef helper(self, {SourceRefIndex(members[2])});
    for (int64_t i = 0; i < 2; ++i) {
      for (int64_t j = 0; j < 2; ++j) {
        SourceRef output(self, {SourceRefIndex(members[0]), SourceRefIndex(i), SourceRefIndex(j)});
        EXPECT_EQ(
            graph.getConstrainingValues(output).contains(helper), i < constrainedRows && j == 0
        ) << i
          << ", " << j;
        SourceRef independent(
            self, {SourceRefIndex(members[3]), SourceRefIndex(i), SourceRefIndex(j)}
        );
        const auto deps = graph.getConstrainingValues(independent);
        for (int64_t k = 0; k < 2; ++k) {
          SourceRef target(
              self, {SourceRefIndex(members[4]), SourceRefIndex(i), SourceRefIndex(k)}
          );
          EXPECT_TRUE(
              llvm::any_of(deps, [&](const SourceRef &dep) { return dep.overlaps(target); })
          ) << i
            << ", " << j << ", " << k;
        }
      }
    }
  };
  for (int64_t rows : {2, 1}) {
    runCase("%values, %bounds : !Row", rows);
    runCase("%value, %bound : !felt.type", rows);
  }
}

TEST_F(SourceRefTests, BooleanEqualitiesTranslateOnlyThroughDirectCallOperands) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @helper : !felt.type
    function.def @compute(%value: !felt.type) -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %value: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %helper = struct.readm %self[@helper] : !struct.type<@Child>, !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      %condition = bool.cmp eq(%helper, %zero)
      scf.if %condition { scf.yield } else { scf.yield }
      constrain.eq %value, %zero : !felt.type
      constrain.eq %value, %one : !felt.type
      function.return
    }
  }
  struct.def @Caller {
    function.def @compute(%child: !struct.type<@Child>, %direct: !felt.type, %x: !felt.type)
        -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>,
                            %direct: !felt.type, %x: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      function.call @Child::@constrain(%child, %direct) : (!struct.type<@Child>, !felt.type) -> ()
      %sum = felt.add %x, %x
      function.call @Child::@constrain(%child, %sum) : (!struct.type<@Child>, !felt.type) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto child = mod->lookupSymbol<StructDefOp>("Child");
  auto caller = mod->lookupSymbol<StructDefOp>("Caller");
  auto helperMember = *child.getOps<MemberDefOp>().begin();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  auto callerFn = caller.getConstrainFuncOp();

  // Both call operands have a single source. Only the direct argument equals that source.
  const auto &callerGraph = analysis.getResult(caller);
  SourceRef helper(callerFn.getArgument(1), {SourceRefIndex(helperMember)});
  auto fromDirect = callerGraph.getConstrainingValues(SourceRef(callerFn.getArgument(2)));
  EXPECT_TRUE(fromDirect.contains(helper));
  auto fromArithmetic = callerGraph.getConstrainingValues(SourceRef(callerFn.getArgument(3)));
  EXPECT_FALSE(fromArithmetic.contains(helper));
  for (auto literal : child.getConstrainFuncOp().getOps<felt::FeltConstantOp>()) {
    EXPECT_TRUE(fromArithmetic.contains(SourceRef(literal)));
  }
}

TEST_F(SourceRefTests, ConstraintTranslationPreservesGatedPathsThroughInternalReferences) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @out : !felt.type
    struct.member @helper : !felt.type
    struct.member @alias : !felt.type
    struct.member @negated : !felt.type
    struct.member @fromArg : !felt.type
    function.def @compute(%arg: !felt.type) -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %arg: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out] : !struct.type<@Child>, !felt.type
      %helper = struct.readm %self[@helper] : !struct.type<@Child>, !felt.type
      %alias = struct.readm %self[@alias] : !struct.type<@Child>, !felt.type
      %negated = struct.readm %self[@negated] : !struct.type<@Child>, !felt.type
      %fromArg = struct.readm %self[@fromArg] : !struct.type<@Child>, !felt.type
      %local = llzk.nondet : !felt.type
      %zero = felt.const 0
      %one = felt.const 1
      constrain.eq %out, %zero : !felt.type
      constrain.eq %out, %one : !felt.type
      constrain.eq %out, %local : !felt.type
      constrain.eq %alias, %local : !felt.type
      %negative = felt.neg %alias : !felt.type
      constrain.eq %negated, %negative : !felt.type
      constrain.eq %fromArg, %arg : !felt.type
      %condition = bool.cmp eq(%helper, %zero)
      scf.if %condition {
        scf.yield
      } else {
        scf.yield
      }
      constrain.eq %local, %zero : !felt.type
      scf.if %condition { scf.yield } else { scf.yield }
      constrain.eq %fromArg, %zero : !felt.type
      function.return
    }
  }
  struct.def @Caller {
    function.def @compute(%child: !struct.type<@Child>) -> !struct.type<@Caller> {
      %self = struct.new : !struct.type<@Caller>
      function.return %self : !struct.type<@Caller>
    }
    function.def @constrain(%self: !struct.type<@Caller>, %child: !struct.type<@Child>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %one = felt.const 1
      function.call @Child::@constrain(%child, %one) : (!struct.type<@Child>, !felt.type) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto child = mod->lookupSymbol<StructDefOp>("Child");
  auto caller = mod->lookupSymbol<StructDefOp>("Caller");
  auto members = llvm::to_vector(child.getOps<MemberDefOp>());
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  auto checkPaths = [&](StructDefOp structDef, BlockArgument childValue, bool literalArgument) {
    SCOPED_TRACE(structDef.getName().str());
    const ConstraintDependencyGraph &graph = analysis.getResult(structDef);
    SourceRef out(childValue, {SourceRefIndex(members[0])});
    SourceRef helper(childValue, {SourceRefIndex(members[1])});
    SourceRef alias(childValue, {SourceRefIndex(members[2])});
    SourceRef negated(childValue, {SourceRefIndex(members[3])});
    SourceRef fromArg(childValue, {SourceRefIndex(members[4])});
    EXPECT_TRUE(graph.getConstrainingValues(out).contains(helper));
    EXPECT_TRUE(graph.getConstrainingValues(alias).contains(helper));
    EXPECT_FALSE(graph.getConstrainingValues(negated).contains(helper));
    EXPECT_EQ(graph.getConstrainingValues(fromArg).contains(helper), literalArgument);
    // Starting from helper leaves the conditional edge disabled.
    EXPECT_FALSE(graph.getConstrainingValues(helper).contains(out));
  };
  checkPaths(child, child.getConstrainFuncOp().getArgument(0), false);
  checkPaths(caller, caller.getConstrainFuncOp().getArgument(1), true);
}
