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
#include <mlir/Dialect/ControlFlow/IR/ControlFlowOps.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/IR/Dialect.h>
#include <mlir/Interfaces/ControlFlowInterfaces.h>
#include <mlir/Parser/Parser.h>

#include <llvm/ADT/DenseSet.h>

#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <set>
#include <string>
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
  /// Initialize executable edges before computing source references for the module.
  static LogicalResult runSourceRefAnalysis(DataFlowSolver &solver, ModuleOp module) {
    if (failed(llzk::dataflow::loadAndRunRequiredAnalyses(solver, module))) {
      return failure();
    }
    solver.load<SourceRefAnalysis>();
    return solver.initializeAndRun(module);
  }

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

TEST_F(SourceRefTests, IndexEquality) {
  SourceRefIndex record(StringAttr::get(&ctx, "value"));
  EXPECT_EQ(record, SourceRefIndex(StringAttr::get(&ctx, "value")));
  EXPECT_NE(record, SourceRefIndex(StringAttr::get(&ctx, "other")));

  SourceRefIndex range(DynamicAPInt(2), DynamicAPInt(5));
  EXPECT_NE(range, SourceRefIndex(DynamicAPInt(3), DynamicAPInt(5)));
  EXPECT_NE(range, SourceRefIndex(DynamicAPInt(2), DynamicAPInt(6)));
  EXPECT_NE(range, SourceRefIndex(2));
  EXPECT_NE(record, range);
}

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

TEST_F(SourceRefTests, ArraySelectJoinsRootAndMaterializedElementsByIndex) {
  static constexpr auto source = R"mlir(
!A = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  function.def @select_element(%flag: i1, %input: !A, %x: !felt.type, %y: !felt.type)
      -> (!felt.type, !felt.type) attributes {function.allow_witness} {
    %local = array.new %x, %y : !A
    %forward = arith.select %flag, %local, %input : !A
    %reverse = arith.select %flag, %input, %local : !A
    %one = arith.constant 1 : index
    %a = array.read %forward[%one] : !A, !felt.type
    %b = array.read %reverse[%one] : !A, !felt.type
    function.return %a, %b : !felt.type, !felt.type
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  ASSERT_TRUE(succeeded(runSourceRefAnalysis(solver, *mod)));

  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto local = *fn.getOps<array::CreateArrayOp>().begin();
  SourceRef localElement(llvm::cast<OpResult>(local.getResult()), {SourceRefIndex(1)});
  SourceRef inputElement(fn.getArgument(1), {SourceRefIndex(1)});
  for (auto read : fn.getOps<array::ReadArrayOp>()) {
    auto addresses = SourceRefAnalysis::getValueState(solver, read.getResult());
    ASSERT_EQ(addresses.foldToScalar(), SourceRefSet({localElement, inputElement}));
    auto inputs = SourceRefAnalysis::getDependencyState(solver, read.getResult()).foldToScalar();
    EXPECT_TRUE(inputs.contains(inputElement));
    EXPECT_TRUE(inputs.contains(SourceRef(fn.getArgument(3))));
    EXPECT_FALSE(inputs.contains(SourceRef(fn.getArgument(2))));
  }
}

TEST_F(SourceRefTests, UninitializedStaticArrayKeepsCompactIndexedReferences) {
  constexpr auto source = R"mlir(
!A = !array.type<16,8 x !felt.type>
module attributes {llzk.lang} {
  function.def @select_element(%flag: i1, %input: !A, %value: !felt.type) {
    %local = array.new : !A
    %emptyRows = array.new : !array.type<0,128 x !felt.type>
    %emptyColumns = array.new : !array.type<128,0 x !felt.type>
    %selected = arith.select %flag, %local, %input : !A
    %zero = arith.constant 0 : index
    %row = arith.constant 15 : index
    %col = arith.constant 7 : index
    array.write %local[%row, %col] = %value : !A, !felt.type
    %first = array.read %local[%zero, %zero] : !A, !felt.type
    %last = array.read %local[%row, %col] : !A, !felt.type
    %joined = array.read %selected[%row, %col] : !A, !felt.type
    function.return
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  ASSERT_TRUE(succeeded(runSourceRefAnalysis(solver, *mod)));

  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto allocation = *fn.getOps<array::CreateArrayOp>().begin();
  auto local = llvm::cast<OpResult>(allocation.getResult());
  auto localState = SourceRefAnalysis::getValueState(solver, local);
  ASSERT_TRUE(localState.isSingleValue());
  EXPECT_EQ(localState.getSingleValue(), SourceRef(local));
  for (auto empty : llvm::drop_begin(fn.getOps<array::CreateArrayOp>())) {
    auto emptyState = SourceRefAnalysis::getValueState(solver, empty.getResult());
    ASSERT_TRUE(emptyState.isArray());
    EXPECT_EQ(emptyState.getArraySize(), 0U);
  }

  auto select = *fn.getOps<arith::SelectOp>().begin();
  auto selected = SourceRefAnalysis::getValueState(solver, select.getResult());
  ASSERT_TRUE(selected.isScalar());
  EXPECT_EQ(
      selected.getScalarValue(), SourceRefSet({SourceRef(local), SourceRef(fn.getArgument(1))})
  );

  auto reads = llvm::to_vector(fn.getOps<array::ReadArrayOp>());
  ASSERT_EQ(reads.size(), 3U);
  SourceRef first(local, {SourceRefIndex(0), SourceRefIndex(0)});
  SourceRef last(local, {SourceRefIndex(15), SourceRefIndex(7)});
  SourceRef inputLast(fn.getArgument(1), {SourceRefIndex(15), SourceRefIndex(7)});
  EXPECT_EQ(
      SourceRefAnalysis::getValueState(solver, reads[0].getResult()).foldToScalar(),
      SourceRefSet({first})
  );
  EXPECT_EQ(
      SourceRefAnalysis::getValueState(solver, reads[1].getResult()).foldToScalar(),
      SourceRefSet({last})
  );
  EXPECT_EQ(
      SourceRefAnalysis::getValueState(solver, reads[2].getResult()).foldToScalar(),
      SourceRefSet({last, inputLast})
  );
  EXPECT_EQ(
      SourceRefAnalysis::getDependencyState(solver, reads[0].getResult()).foldToScalar(),
      SourceRefSet({first})
  );
  EXPECT_EQ(
      SourceRefAnalysis::getDependencyState(solver, reads[1].getResult()).foldToScalar(),
      SourceRefSet({SourceRef(fn.getArgument(2))})
  );
}

TEST_F(SourceRefTests, ReturnedCompactArrayPreservesPointWrites) {
  constexpr auto source = R"mlir(
!A = !array.type<128 x !felt.type>
module attributes {llzk.lang} {
  function.def @make(%value: !felt.type) -> !A {
    %local = array.new : !A
    %end = arith.constant 127 : index
    array.write %local[%end] = %value : !A, !felt.type
    function.return %local : !A
  }
  function.def @caller(%initial: !felt.type, %replacement: !felt.type) {
    %array = function.call @make(%initial) : (!felt.type) -> !A
    %zero = arith.constant 0 : index
    %end = arith.constant 127 : index
    array.write %array[%zero] = %replacement : !A, !felt.type
    %first = array.read %array[%zero] : !A, !felt.type
    %last = array.read %array[%end] : !A, !felt.type
    function.return
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  ASSERT_TRUE(succeeded(runSourceRefAnalysis(solver, *mod)));
  auto caller = mod->lookupSymbol<function::FuncDefOp>("caller");
  auto call = *caller.getOps<function::CallOp>().begin();
  auto returned = SourceRefAnalysis::getValueState(solver, call.getResult(0));
  ASSERT_TRUE(returned.isSingleValue());
  EXPECT_EQ(returned.getSingleValue(), SourceRef(llvm::cast<OpResult>(call.getResult(0))));

  auto reads = llvm::to_vector(caller.getOps<array::ReadArrayOp>());
  ASSERT_EQ(reads.size(), 2U);
  EXPECT_EQ(
      SourceRefAnalysis::getDependencyState(solver, reads[0].getResult()).foldToScalar(),
      SourceRefSet({SourceRef(caller.getArgument(1))})
  );
  EXPECT_EQ(
      SourceRefAnalysis::getDependencyState(solver, reads[1].getResult()).foldToScalar(),
      SourceRefSet({SourceRef(caller.getArgument(0))})
  );
}

TEST_F(SourceRefTests, ExtractedRowIsFreshEachLoopIteration) {
  constexpr auto source = R"mlir(
!M = !array.type<1,1 x !felt.type>
!R = !array.type<1 x !felt.type>
module attributes {llzk.lang} {
  function.def @read_row(%matrix: !M, %replacement: !felt.type) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    scf.for %i = %zero to %two step %one {
      %row = array.extract %matrix[%zero] : !M
      %before = array.read %row[%zero] : !R, !felt.type
      array.write %row[%zero] = %replacement : !R, !felt.type
    }
    function.return
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  ASSERT_TRUE(succeeded(runSourceRefAnalysis(solver, *mod)));

  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto loop = *fn.getOps<scf::ForOp>().begin();
  auto row = *loop.getBody()->getOps<array::ExtractArrayOp>().begin();
  auto read = *loop.getBody()->getOps<array::ReadArrayOp>().begin();
  auto dependencies =
      SourceRefAnalysis::getDependencyState(solver, read.getResult()).foldToScalar();
  EXPECT_TRUE(
      dependencies.contains(SourceRef(fn.getArgument(0), {SourceRefIndex(0), SourceRefIndex(0)}))
  );
  EXPECT_FALSE(dependencies.contains(SourceRef(fn.getArgument(1))));
  auto root = SourceRefLattice::getSourceRef(row.getResult());
  ASSERT_TRUE(succeeded(root));
  EXPECT_EQ(*root, SourceRef(llvm::cast<OpResult>(row.getResult())));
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
  // Replacing a translation after it has been consumed must rebuild its cached index.
  replacements.set(computeRoot, SourceRefLatticeValue(computeRoot));
  auto [updatedTranslation, updatedChanged] = value.translate(replacements);
  EXPECT_EQ(updatedChanged, ChangeResult::Change);
  EXPECT_TRUE(updatedTranslation.getScalarValue().contains(computeMember));
  EXPECT_FALSE(updatedTranslation.getScalarValue().contains(expectedMember));

  // A warmed map owns its cached entries across copies, moves, and later mutations.
  auto expectTranslation = [&](const TranslationMap &map, const SourceRef &expected) {
    auto [actual, ignored] = value.translate(map);
    EXPECT_EQ(actual.getScalarValue(), SourceRefSet({expected}));
  };
  TranslationMap copied(replacements);
  expectTranslation(copied, computeMember);
  replacements.set(computeRoot, SourceRefLatticeValue(constrainRoot));
  expectTranslation(copied, computeMember);

  TranslationMap moved(std::move(copied));
  copied = TranslationMap {{computeRoot, SourceRefLatticeValue(constrainRoot)}};
  expectTranslation(moved, computeMember);
  expectTranslation(copied, expectedMember);
  copied = moved;
  expectTranslation(copied, computeMember);
  expectTranslation(moved, computeMember);

  TranslationMap assigned {{computeRoot, SourceRefLatticeValue(constrainRoot)}};
  expectTranslation(assigned, expectedMember);
  assigned = std::move(copied);
  copied = TranslationMap {{computeRoot, SourceRefLatticeValue(constrainRoot)}};
  expectTranslation(assigned, computeMember);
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

TEST_F(SourceRefTests, StorageDependenciesAreSeparateFromAddressIdentity) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @StorageDependencies {
    struct.member @storage : !pod.type<[@value: !felt.type, @missing: !felt.type]>

    function.def @compute(%initial: !felt.type, %replacement: !felt.type)
        -> !struct.type<@StorageDependencies> {
      %self = struct.new : !struct.type<@StorageDependencies>
      %storage = pod.new { @value = %initial }
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>
      pod.write %storage[@value] = %replacement
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type
      %written = pod.read %storage[@value]
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type

      %other = pod.new { @value = %written }
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>
      %transitive = pod.read %other[@value]
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type
      %unwritten = pod.read %storage[@missing]
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type

      %conditional = pod.new { @value = %initial }
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>
      %true = arith.constant true
      scf.if %true {
        pod.write %conditional[@value] = %replacement
            : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type
      }
      %maybe = pod.read %conditional[@value]
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type

      %cycleA = pod.new : !pod.type<[@value: !felt.type, @missing: !felt.type]>
      %cycleB = pod.new : !pod.type<[@value: !felt.type, @missing: !felt.type]>
      %cycleBValue = pod.read %cycleB[@value]
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type
      pod.write %cycleA[@value] = %cycleBValue
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type
      %cycleAValue = pod.read %cycleA[@value]
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type
      pod.write %cycleB[@value] = %cycleAValue
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type
      %cycle = pod.read %cycleA[@value]
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type

      struct.writem %self[@storage] = %storage
          : !struct.type<@StorageDependencies>,
            !pod.type<[@value: !felt.type, @missing: !felt.type]>
      function.return %self : !struct.type<@StorageDependencies>
    }

    function.def @constrain(
        %self: !struct.type<@StorageDependencies>,
        %initial: !felt.type,
        %replacement: !felt.type
    ) {
      %storage = struct.readm %self[@storage]
          : !struct.type<@StorageDependencies>,
            !pod.type<[@value: !felt.type, @missing: !felt.type]>
      %value = pod.read %storage[@value]
          : !pod.type<[@value: !felt.type, @missing: !felt.type]>, !felt.type
      constrain.eq %value, %replacement : !felt.type
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto computeFn = structDef.getComputeFuncOp();
  auto constrainFn = structDef.getConstrainFuncOp();
  auto storageMember = *structDef.getOps<MemberDefOp>().begin();

  llvm::SmallVector<pod::NewPodOp> pods;
  llvm::SmallVector<pod::ReadPodOp> reads;
  component::MemberWriteOp storageWrite;
  computeFn.walk([&](pod::NewPodOp op) { pods.push_back(op); });
  computeFn.walk([&](pod::ReadPodOp op) { reads.push_back(op); });
  computeFn.walk([&](component::MemberWriteOp op) { storageWrite = op; });
  ASSERT_EQ(pods.size(), 5U);
  ASSERT_EQ(reads.size(), 7U);
  ASSERT_TRUE(storageWrite);
  pod::ReadPodOp constrainRead;
  constrainFn.walk([&](pod::ReadPodOp op) { constrainRead = op; });
  ASSERT_TRUE(constrainRead);

  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  DataFlowSolver &solver = analysis.getSolver();

  auto writeTarget = SourceRefAnalysis::getWriteTargetState(solver, storageWrite);
  ASSERT_TRUE(succeeded(writeTarget));
  SourceRef expectedWriteTarget(
      mlir::cast<OpResult>(computeFn.getSelfValueFromCompute()), {SourceRefIndex(storageMember)}
  );
  EXPECT_EQ(writeTarget->foldToScalar(), SourceRefSet({expectedWriteTarget}));

  SourceRef constrainStorageValue(
      mlir::cast<BlockArgument>(constrainFn.getSelfValueFromConstrain()),
      {SourceRefIndex(storageMember), SourceRefIndex(StringAttr::get(&ctx, "value"))}
  );
  EXPECT_EQ(
      SourceRefAnalysis::getDependencyState(solver, constrainRead.getResult()).foldToScalar(),
      SourceRefSet({constrainStorageValue})
  );
  const ConstraintDependencyGraph &graph = analysis.getResult(structDef);
  SourceRef constrainStorage(
      mlir::cast<BlockArgument>(constrainFn.getSelfValueFromConstrain()),
      {SourceRefIndex(storageMember)}
  );
  EXPECT_TRUE(
      graph.getConstrainingValues(constrainStorage).contains(SourceRef(constrainFn.getArgument(2)))
  );

  auto valueName = StringAttr::get(&ctx, "value");
  auto missingName = StringAttr::get(&ctx, "missing");
  SourceRef storageValue(mlir::cast<OpResult>(pods[0].getResult()), {SourceRefIndex(valueName)});
  SourceRef storageMissing(
      mlir::cast<OpResult>(pods[0].getResult()), {SourceRefIndex(missingName)}
  );
  SourceRef otherValue(mlir::cast<OpResult>(pods[1].getResult()), {SourceRefIndex(valueName)});

  auto rawWritten = SourceRefAnalysis::getValueState(solver, reads[0].getResult());
  ASSERT_TRUE(rawWritten.isSingleValue());
  EXPECT_EQ(rawWritten.getSingleValue(), storageValue);
  auto writtenDependencies =
      SourceRefAnalysis::getDependencyState(solver, reads[0].getResult()).foldToScalar();
  EXPECT_EQ(writtenDependencies, SourceRefSet({SourceRef(computeFn.getArgument(1))}));

  auto rawTransitive = SourceRefAnalysis::getValueState(solver, reads[1].getResult());
  ASSERT_TRUE(rawTransitive.isSingleValue());
  EXPECT_EQ(rawTransitive.getSingleValue(), otherValue);
  auto transitiveDependencies =
      SourceRefAnalysis::getDependencyState(solver, reads[1].getResult()).foldToScalar();
  EXPECT_EQ(transitiveDependencies, SourceRefSet({SourceRef(computeFn.getArgument(1))}));

  auto rawUnwritten = SourceRefAnalysis::getValueState(solver, reads[2].getResult());
  ASSERT_TRUE(rawUnwritten.isSingleValue());
  EXPECT_EQ(rawUnwritten.getSingleValue(), storageMissing);
  auto unwrittenDependencies =
      SourceRefAnalysis::getDependencyState(solver, reads[2].getResult()).foldToScalar();
  EXPECT_EQ(unwrittenDependencies, SourceRefSet({storageMissing}));

  auto aggregateDependencies =
      SourceRefAnalysis::getDependencyState(solver, storageWrite.getVal(), storageWrite)
          .foldToScalar();
  EXPECT_EQ(
      aggregateDependencies, SourceRefSet({SourceRef(computeFn.getArgument(1)), storageMissing})
  );

  auto maybeDependencies =
      SourceRefAnalysis::getDependencyState(solver, reads[3].getResult()).foldToScalar();
  EXPECT_TRUE(maybeDependencies.contains(SourceRef(computeFn.getArgument(0))));
  EXPECT_TRUE(maybeDependencies.contains(SourceRef(computeFn.getArgument(1))));

  auto cycleDependencies =
      SourceRefAnalysis::getDependencyState(solver, reads[6].getResult()).foldToScalar();
  EXPECT_FALSE(cycleDependencies.empty());
}

TEST_F(SourceRefTests, ForCarriedScalarsPreserveStorageObservations) {
  constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  function.def @carry(%initial: !felt.type, %replacement: !felt.type, %bonus: !felt.type, %n: index)
      -> (!felt.type, !felt.type, !felt.type, !felt.type) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %storage = array.new %initial : !array.type<1 x !felt.type>
    %old = array.read %storage[%c0] : !array.type<1 x !felt.type>, !felt.type
    array.write %storage[%c0] = %replacement : !array.type<1 x !felt.type>, !felt.type
    %carried:2 = scf.for %i = %c0 to %n step %c1 iter_args(%same = %old, %sum = %old)
        -> (!felt.type, !felt.type) {
      %next = felt.add %sum, %bonus
      scf.yield %same, %next : !felt.type, !felt.type
    }
    %skipped = scf.for %i = %c0 to %c0 step %c1 iter_args(%arg = %old) -> (!felt.type) {
      scf.yield %bonus : !felt.type
    }
    %once = scf.for %i = %c0 to %c1 step %c1 iter_args(%arg = %old) -> (!felt.type) {
      scf.yield %bonus : !felt.type
    }
    function.return %carried#0, %carried#1, %skipped, %once
        : !felt.type, !felt.type, !felt.type, !felt.type
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  ASSERT_TRUE(succeeded(runSourceRefAnalysis(solver, *mod)));

  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto loops = llvm::to_vector(fn.getOps<scf::ForOp>());
  ASSERT_EQ(loops.size(), 3U);
  auto deps = [&](Value value) {
    return SourceRefAnalysis::getDependencyState(solver, value).foldToScalar();
  };
  SourceRef initial(fn.getArgument(0)), bonus(fn.getArgument(2));
  EXPECT_EQ(deps(loops[0].getRegionIterArg(0)), SourceRefSet({initial}));
  EXPECT_EQ(deps(loops[0].getResult(0)), SourceRefSet({initial}));
  EXPECT_EQ(deps(loops[0].getRegionIterArg(1)), SourceRefSet({initial, bonus}));
  EXPECT_EQ(deps(loops[0].getResult(1)), SourceRefSet({initial, bonus}));
  EXPECT_EQ(deps(loops[1].getResult(0)), SourceRefSet({initial}));
  EXPECT_EQ(deps(loops[2].getRegionIterArg(0)), SourceRefSet({initial}));
  EXPECT_EQ(deps(loops[2].getResult(0)), SourceRefSet({bonus}));
}

TEST_F(SourceRefTests, WhileCarriedScalarsPreserveStorageObservations) {
  constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  function.def @carry(%initial: !felt.type, %replacement: !felt.type, %bonus: !felt.type, %flag: i1)
      -> (!felt.type, !felt.type) {
    %c0 = arith.constant 0 : index
    %stop = arith.constant false
    %storage = array.new %initial : !array.type<1 x !felt.type>
    %old = array.read %storage[%c0] : !array.type<1 x !felt.type>, !felt.type
    array.write %storage[%c0] = %replacement : !array.type<1 x !felt.type>, !felt.type
    %skipped = scf.while (%value = %old) : (!felt.type) -> !felt.type {
      scf.condition(%stop) %value : !felt.type
    } do {
    ^bb0(%unused: !felt.type):
      scf.yield %bonus : !felt.type
    }
    %carried = scf.while (%again = %flag, %value = %old) : (i1, !felt.type) -> !felt.type {
      scf.condition(%again) %value : !felt.type
    } do {
    ^bb0(%current: !felt.type):
      %next = felt.add %current, %bonus
      scf.yield %stop, %next : i1, !felt.type
    }
    function.return %skipped, %carried : !felt.type, !felt.type
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  ASSERT_TRUE(succeeded(runSourceRefAnalysis(solver, *mod)));

  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto loops = llvm::to_vector(fn.getOps<scf::WhileOp>());
  ASSERT_EQ(loops.size(), 2U);
  auto deps = [&](Value value) {
    return SourceRefAnalysis::getDependencyState(solver, value).foldToScalar();
  };
  SourceRef initial(fn.getArgument(0)), bonus(fn.getArgument(2));
  EXPECT_EQ(deps(loops[0].getResult(0)), SourceRefSet({initial}));
  EXPECT_EQ(deps(loops[1].getBeforeArguments()[1]), SourceRefSet({initial, bonus}));
  EXPECT_EQ(deps(loops[1].getAfterArguments()[0]), SourceRefSet({initial, bonus}));
  EXPECT_EQ(deps(loops[1].getResult(0)), SourceRefSet({initial, bonus}));
}

/// Returned arrays retain physical addresses independently of initialized dependencies.
TEST_F(SourceRefTests, ReturnedArraysKeepAddressesSeparateFromDependencies) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  function.def @make(%value: !felt.type) -> !array.type<1 x !felt.type> {
    %array = array.new %value : !array.type<1 x !felt.type>
    function.return %array : !array.type<1 x !felt.type>
  }
  struct.def @ReturnedStorage {
    function.def @compute(%initial: !felt.type, %replacement: !felt.type)
        -> !struct.type<@ReturnedStorage> {
      %self = struct.new : !struct.type<@ReturnedStorage>
      function.return %self : !struct.type<@ReturnedStorage>
    }
    function.def @constrain(%self: !struct.type<@ReturnedStorage>,
        %initial: !felt.type, %replacement: !felt.type) {
      %first = function.call @make(%initial) : (!felt.type) -> !array.type<1 x !felt.type>
      %second = function.call @make(%initial) : (!felt.type) -> !array.type<1 x !felt.type>
      %c0 = arith.constant 0 : index
      array.write %first[%c0] = %replacement : !array.type<1 x !felt.type>, !felt.type
      %read = array.read %second[%c0] : !array.type<1 x !felt.type>, !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto constrainFn = structDef.getConstrainFuncOp();
  auto calls = llvm::to_vector(constrainFn.getOps<function::CallOp>());
  ASSERT_EQ(calls.size(), 2U);
  auto write = *constrainFn.getOps<array::WriteArrayOp>().begin();
  auto read = *constrainFn.getOps<array::ReadArrayOp>().begin();

  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  DataFlowSolver &solver = analysis.getSolver();

  SourceRef firstAddress(mlir::cast<OpResult>(calls[0].getResult(0)), {SourceRefIndex(0)});
  SourceRef secondAddress(mlir::cast<OpResult>(calls[1].getResult(0)), {SourceRefIndex(0)});
  EXPECT_NE(firstAddress, secondAddress);
  llvm::SmallVector<SourceRef> expectedAddresses {firstAddress, secondAddress};
  for (auto [call, expected] : llvm::zip(calls, expectedAddresses)) {
    auto raw = SourceRefAnalysis::getValueState(solver, call.getResult(0));
    ASSERT_TRUE(raw.isArray());
    ASSERT_EQ(raw.getArrayShape(), std::vector<int64_t>({1}));
    EXPECT_EQ(raw.foldToScalar(), SourceRefSet({expected}));
    EXPECT_EQ(
        SourceRefAnalysis::getDependencyState(solver, call.getResult(0)).foldToScalar(),
        SourceRefSet({SourceRef(constrainFn.getArgument(1))})
    );
  }
  auto target = SourceRefAnalysis::getWriteTargetState(solver, write);
  ASSERT_TRUE(succeeded(target));
  ASSERT_TRUE(target->isSingleValue());
  EXPECT_EQ(target->getSingleValue(), firstAddress);
  EXPECT_EQ(
      SourceRefAnalysis::getValueState(solver, read.getResult()).foldToScalar(),
      SourceRefSet({secondAddress})
  );
}

TEST_F(SourceRefTests, AggregateStructMemberInitializerPreservesChildPath) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @AggregateStructMemberInitializer {
    struct.member @source : !pod.type<[@left: !felt.type, @right: !felt.type]>

    function.def @compute(%left: !felt.type, %right: !felt.type)
        -> !struct.type<@AggregateStructMemberInitializer> {
      %self = struct.new : !struct.type<@AggregateStructMemberInitializer>
      %source = pod.new { @left = %left, @right = %right }
          : !pod.type<[@left: !felt.type, @right: !felt.type]>
      struct.writem %self[@source] = %source
          : !struct.type<@AggregateStructMemberInitializer>,
            !pod.type<[@left: !felt.type, @right: !felt.type]>
      %member = struct.readm %self[@source]
          : !struct.type<@AggregateStructMemberInitializer>,
            !pod.type<[@left: !felt.type, @right: !felt.type]>
      %storage = pod.new { @nested = %member }
          : !pod.type<[@nested: !pod.type<[@left: !felt.type, @right: !felt.type]>]>
      %nested = pod.read %storage[@nested]
          : !pod.type<[@nested: !pod.type<[@left: !felt.type, @right: !felt.type]>]>,
            !pod.type<[@left: !felt.type, @right: !felt.type]>
      %read = pod.read %nested[@left]
          : !pod.type<[@left: !felt.type, @right: !felt.type]>, !felt.type
      function.return %self : !struct.type<@AggregateStructMemberInitializer>
    }

    function.def @constrain(
        %self: !struct.type<@AggregateStructMemberInitializer>, %left: !felt.type,
        %right: !felt.type
    ) {
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto computeFn = structDef.getComputeFuncOp();
  auto reads = llvm::to_vector(computeFn.getOps<pod::ReadPodOp>());
  ASSERT_EQ(reads.size(), 2U);

  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  EXPECT_EQ(
      SourceRefAnalysis::getDependencyState(analysis.getSolver(), reads[1].getResult())
          .foldToScalar(),
      SourceRefSet({SourceRef(computeFn.getArgument(0))})
  );
}

// Member writes require witness code, so inspect the read through the analysis API rather
// than adding a constraint to compute. Copying the slot freezes its handle, not its members.
TEST_F(SourceRefTests, SymbolicCopyCapturesHandleButObservesLaterMemberWrite) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  poly.template @Cells {
    poly.param @N : index
    struct.def @Cell {
      struct.member @value : !pod.type<[@item: !felt.type]>
      function.def @compute(
          %source: !array.type<@N x !struct.type<@Cells::@Cell<[@N]>>>,
          %initial: !felt.type, %later: !felt.type
      ) -> !struct.type<@Cells::@Cell<[@N]>> {
        %self = struct.new : !struct.type<@Cells::@Cell<[@N]>>
        %other = struct.new : !struct.type<@Cells::@Cell<[@N]>>
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %initialPod = pod.new { @item = %initial } : !pod.type<[@item: !felt.type]>
        struct.writem %self[@value] = %initialPod
            : !struct.type<@Cells::@Cell<[@N]>>, !pod.type<[@item: !felt.type]>
        array.write %source[%c0] = %other
            : <@N x !struct.type<@Cells::@Cell<[@N]>>>, !struct.type<@Cells::@Cell<[@N]>>
        array.write %source[%c1] = %self
            : <@N x !struct.type<@Cells::@Cell<[@N]>>>, !struct.type<@Cells::@Cell<[@N]>>
        %holder = pod.new { @saved = %source }
            : !pod.type<[@saved: !array.type<@N x !struct.type<@Cells::@Cell<[@N]>>>]>
        %copy = pod.read %holder[@saved]
            : !pod.type<[@saved: !array.type<@N x !struct.type<@Cells::@Cell<[@N]>>>]>,
              !array.type<@N x !struct.type<@Cells::@Cell<[@N]>>>
        array.write %source[%c1] = %other
            : <@N x !struct.type<@Cells::@Cell<[@N]>>>, !struct.type<@Cells::@Cell<[@N]>>
        %laterPod = pod.new { @item = %later } : !pod.type<[@item: !felt.type]>
        struct.writem %self[@value] = %laterPod
            : !struct.type<@Cells::@Cell<[@N]>>, !pod.type<[@item: !felt.type]>
        %selected = array.read %copy[%c1]
            : <@N x !struct.type<@Cells::@Cell<[@N]>>>, !struct.type<@Cells::@Cell<[@N]>>
        %member = struct.readm %selected[@value]
            : !struct.type<@Cells::@Cell<[@N]>>, !pod.type<[@item: !felt.type]>
        %observed = pod.read %member[@item] : !pod.type<[@item: !felt.type]>, !felt.type
        function.return %self : !struct.type<@Cells::@Cell<[@N]>>
      }
      function.def @constrain(
          %self: !struct.type<@Cells::@Cell<[@N]>>,
          %source: !array.type<@N x !struct.type<@Cells::@Cell<[@N]>>>,
          %initial: !felt.type, %later: !felt.type
      ) { function.return }
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  pod::ReadPodOp read;
  mod->walk([&](pod::ReadPodOp op) {
    if (llvm::isa<felt::FeltType>(op.getResult().getType())) {
      read = op;
    }
  });
  ASSERT_TRUE(read);
  auto compute = read->getParentOfType<function::FuncDefOp>();

  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  auto dependencies = SourceRefAnalysis::getDependencyState(analysis.getSolver(), read.getResult());
  EXPECT_EQ(dependencies.foldToScalar(), SourceRefSet({SourceRef(compute.getArgument(2))}))
      << buildStringViaInsertionOp(dependencies);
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
  EXPECT_TRUE(ref->isImmutableGlobal());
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

/// Context is part of identity everywhere references are compared or used as storage prefixes.
TEST_F(SourceRefTests, CallContextsPreserveIdentityAndPathOperations) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  function.def @make() -> !pod.type<[@left: !felt.type, @right: !felt.type]> {
    %pod = pod.new : !pod.type<[@left: !felt.type, @right: !felt.type]>
    function.return %pod : !pod.type<[@left: !felt.type, @right: !felt.type]>
  }
  function.def @use() {
    %first = function.call @make() : () -> !pod.type<[@left: !felt.type, @right: !felt.type]>
    %second = function.call @make() : () -> !pod.type<[@left: !felt.type, @right: !felt.type]>
    %zero = felt.const 0
    function.return
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto functions = llvm::to_vector(mod->getOps<function::FuncDefOp>());
  auto allocation = *functions[0].getOps<pod::NewPodOp>().begin();
  auto calls = llvm::to_vector(functions[1].getOps<function::CallOp>());
  auto zero = *functions[1].getOps<felt::FeltConstantOp>().begin();
  SourceRef root(llvm::cast<OpResult>(allocation.getResult()));
  SourceRefIndex leftIndex(StringAttr::get(&ctx, "left"));
  SourceRefIndex rightIndex(StringAttr::get(&ctx, "right"));
  SourceRef left = *root.createChild(leftIndex);
  SourceRef firstRoot = root.inCallContext(calls[0]);
  SourceRef secondRoot = root.inCallContext(calls[1]);
  SourceRef firstLeft = left.inCallContext(calls[0]);
  SourceRef secondLeft = left.inCallContext(calls[1]);
  SourceRef firstRight = *firstRoot.createChild(rightIndex);

  EXPECT_EQ(firstLeft, *firstRoot.createChild(leftIndex));
  EXPECT_NE(firstLeft, secondLeft);
  EXPECT_EQ(*firstLeft.getParentPrefix(), firstRoot);
  EXPECT_EQ(firstLeft.getType(), left.getType());
  EXPECT_EQ(*firstLeft.getRoot(), *left.getRoot());
  EXPECT_TRUE(firstLeft.isValidPrefix(firstRoot));
  EXPECT_FALSE(firstLeft.isValidPrefix(secondRoot));
  EXPECT_FALSE(firstLeft.isValidPrefix(root));
  EXPECT_TRUE(firstLeft.hasOverlappingPrefix(firstRoot));
  EXPECT_FALSE(firstLeft.hasOverlappingPrefix(secondRoot));
  EXPECT_FALSE(firstLeft.hasOverlappingPrefix(root));
  EXPECT_TRUE(firstLeft.overlaps(firstLeft));
  EXPECT_FALSE(firstLeft.overlaps(secondLeft));
  EXPECT_FALSE(firstLeft.overlaps(firstRight));
  EXPECT_EQ(*firstLeft.translate(firstRoot, secondRoot), secondLeft);
  EXPECT_EQ(SourceRef(zero).inCallContext(calls[0]), SourceRef(zero));

  SourceRefSet hashed {left, firstLeft, secondLeft, firstRight, left.inCallContext(calls[0])};
  std::set<SourceRef> ordered(hashed.begin(), hashed.end());
  EXPECT_EQ(hashed.size(), 4U);
  EXPECT_EQ(ordered.size(), hashed.size());
  EXPECT_EQ(SourceRef::Hash {}(firstLeft), SourceRef::Hash {}(left.inCallContext(calls[0])));
  // A recursive revisit reaches the same finite identity instead of growing a call string.
  EXPECT_EQ(firstLeft.inCallContext(calls[1]).inCallContext(calls[0]), firstLeft);
}

TEST_F(SourceRefTests, CapturedComponentsHaveStableValueIdentities) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  Type cellType = structDef.getConstrainFuncOp().getArgument(0).getType();
  Block block;
  SourceRef root(block.addArgument(array::ArrayType::get(cellType, {1}), UnknownLoc::get(&ctx)));
  auto slot = root.createChild(SourceRefIndex(0));
  ASSERT_TRUE(succeeded(slot));
  SourceRef captured = slot->captureComponent();
  EXPECT_NE(captured, *slot);
  EXPECT_EQ(captured.captureComponent(), captured);
  EXPECT_EQ(captured.withoutComponentCapture(), *slot);
  EXPECT_EQ((llvm::DenseSet<SourceRef> {*slot, captured, captured.captureComponent()}).size(), 2);
  EXPECT_EQ((std::set<SourceRef> {*slot, captured, captured.captureComponent()}).size(), 2);

  auto member = captured.createChild(SourceRefIndex(*structDef.getOps<MemberDefOp>().begin()));
  ASSERT_TRUE(succeeded(member));
  EXPECT_TRUE(member->protectsCapturedComponent(*slot));
  EXPECT_TRUE(member->protectsCapturedComponent(root));
  auto rangedSlot = root.createChild(SourceRefIndex(llvm::DynamicAPInt(0), llvm::DynamicAPInt(2)));
  auto otherSlot = root.createChild(SourceRefIndex(1));
  ASSERT_TRUE(succeeded(rangedSlot));
  ASSERT_TRUE(succeeded(otherSlot));
  EXPECT_TRUE(member->protectsCapturedComponent(*rangedSlot));
  EXPECT_FALSE(member->protectsCapturedComponent(*otherSlot));
  EXPECT_FALSE(member->protectsCapturedComponent(*member));
  EXPECT_EQ(*member->getParentPrefix(), captured);
  EXPECT_EQ(*captured.getParentPrefix(), root);
}

TEST_F(SourceRefTests, CapturedComponentBoundariesSurviveTranslation) {
  auto mod = parseSourceString<ModuleOp>(kModule, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto self = structDef.getConstrainFuncOp().getArgument(0);
  Block block;
  SourceRef root(
      block.addArgument(array::ArrayType::get(self.getType(), {1}), UnknownLoc::get(&ctx))
  );
  SourceRef matrix(
      block.addArgument(array::ArrayType::get(self.getType(), {2, 1}), UnknownLoc::get(&ctx))
  );
  auto slot = root.createChild(SourceRefIndex(0));
  auto row = matrix.createChild(SourceRefIndex(1));
  ASSERT_TRUE(succeeded(slot));
  ASSERT_TRUE(succeeded(row));
  SourceRefIndex memberIndex(*structDef.getOps<MemberDefOp>().begin());
  auto member = slot->captureComponent().createChild(memberIndex);
  ASSERT_TRUE(succeeded(member));
  auto translated = member->translate(root, *row);
  ASSERT_TRUE(succeeded(translated));
  auto translatedSlot = row->createChild(SourceRefIndex(0));
  ASSERT_TRUE(succeeded(translatedSlot));
  EXPECT_TRUE(translated->protectsCapturedComponent(*translatedSlot));
  EXPECT_EQ(*translated->getParentPrefix(), translatedSlot->captureComponent());
  EXPECT_EQ(*translated->getParentPrefix()->getParentPrefix(), *row);

  OpBuilder builder(&ctx);
  builder.setInsertionPointToEnd(&block);
  SourceRef indexConstant(arith::ConstantIndexOp::create(builder, loc, 0));
  SourceRef templateConstant(
      polymorphic::ConstReadOp::create(builder, loc, builder.getIndexType(), "N")
  );
  for (const SourceRef &constant : {indexConstant, templateConstant}) {
    auto result = member->translate(root, constant);
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(*result, constant);
    EXPECT_EQ(*result <=> constant, std::strong_ordering::equal);
  }

  // Every replacement retains the capture boundary, even when the prefix depth changes.
  SourceRefLatticeValue replacementRoots(root);
  EXPECT_EQ(replacementRoots.insert(*row), ChangeResult::Change);
  TranslationMap translations {{root, replacementRoots}};
  SourceRefSet expectedMembers {*member, *translated};
  auto [translatedMembers, translationChanged] =
      SourceRefLatticeValue(*member).translate(translations);
  EXPECT_EQ(translationChanged, ChangeResult::Change);
  EXPECT_EQ(translatedMembers.getScalarValue(), expectedMembers);
  auto [replacedMembers, replacementChanged] =
      SourceRefLatticeValue(*member).replacePrefixes(translations);
  EXPECT_EQ(replacementChanged, ChangeResult::Change);
  EXPECT_EQ(replacedMembers.getScalarValue(), expectedMembers);

  TranslationMap aliases {{*slot, SourceRefLatticeValue(SourceRef(self))}};
  auto [preserved, unchanged] =
      SourceRefLatticeValue(*member).replacePrefixes(aliases, /*preserveCaptures=*/true);
  EXPECT_EQ(unchanged, ChangeResult::NoChange);
  EXPECT_EQ(preserved.getSingleValue(), *member);
  auto [rebound, changed] = SourceRefLatticeValue(*member).replacePrefixes(aliases);
  EXPECT_EQ(changed, ChangeResult::Change);
  EXPECT_EQ(rebound.getSingleValue(), *SourceRef(self).createChild(memberIndex));
}

TEST_F(SourceRefTests, ConstraintQueriesNarrowStaticLoopRangesPerElement) {
  static constexpr auto body = R"mlir(
module attributes {llzk.lang} {
  struct.def @LoopRanges {
    struct.member @out : !array.type<3 x !felt.type> {llzk.pub, signal}

    function.def @compute(%array: !array.type<3 x !felt.type>, %in: !array.type<2 x !felt.type>)
        -> !struct.type<@LoopRanges> {
      %self = struct.new : !struct.type<@LoopRanges>
      %storage = array.new : !array.type<3 x !felt.type>
      struct.writem %self[@out] = %storage
          : !struct.type<@LoopRanges>, !array.type<3 x !felt.type>
      function.return %self : !struct.type<@LoopRanges>
    }

    function.def @constrain(
        %self: !struct.type<@LoopRanges>,
        %array: !array.type<3 x !felt.type>, %in: !array.type<2 x !felt.type>) {
      %out = struct.readm %self[@out]
          : !struct.type<@LoopRanges>, !array.type<3 x !felt.type>
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      scf.for %i = %c0 to %c3 step %c1 {
        %valid = arith.cmpi ult, %i, %c2 : index
        scf.if %valid {
          %lhs = array.read ARRAY[%i] : !array.type<3 x !felt.type>, !felt.type
          %rhs = array.read %in[%i] : !array.type<2 x !felt.type>, !felt.type
          constrain.eq %lhs, %rhs : !felt.type
        }
      }
      function.return
    }
  }
}
)mlir";

  for (bool readMember : {true, false}) {
    SCOPED_TRACE(readMember ? "materialized member cells" : "argument ranges");
    std::string source = body;
    constexpr StringLiteral marker = "ARRAY";
    source.replace(source.find(marker), marker.size(), readMember ? "%out" : "%array");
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

    SourceRef outputRoot = readMember
                               ? SourceRef(constrainFn.getArgument(0), {SourceRefIndex(outMember)})
                               : SourceRef(constrainFn.getArgument(1));
    auto outputCell = [&](int64_t index) {
      return *outputRoot.createChild(SourceRefIndex(DynamicAPInt(index)));
    };
    auto inputCell = [&](int64_t index) {
      return SourceRef(constrainFn.getArgument(2), {SourceRefIndex(DynamicAPInt(index))});
    };
    for (int64_t index = 0; index < 2; ++index) {
      EXPECT_TRUE(graph.getConstrainingValues(outputCell(index)).contains(inputCell(index)));
    }
    auto range = [](int64_t low, int64_t high) {
      return SourceRefIndex(DynamicAPInt(low), DynamicAPInt(high));
    };
    auto outputSlice = [&](int64_t low, int64_t high) {
      return *outputRoot.createChild(range(low, high));
    };
    auto inputSlice = [&](int64_t low, int64_t high) {
      return SourceRef(constrainFn.getArgument(2), {range(low, high)});
    };
    // The loop bounds give out[0:3] and in[0:2]. Each direction must respect both endpoints.
    auto fromWholeInput = graph.getConstrainingValues(SourceRef(constrainFn.getArgument(2)));
    if (readMember) {
      // Reading the stored array member materializes its cells before the constraint.
      EXPECT_EQ(graph.getConstrainingValues(outputSlice(0, 1)), SourceRefSet({inputCell(0)}));
      EXPECT_EQ(graph.getConstrainingValues(outputSlice(1, 3)), SourceRefSet({inputCell(1)}));
      EXPECT_EQ(fromWholeInput, SourceRefSet({outputCell(0), outputCell(1)}));
    } else {
      // Reading two array arguments keeps the edge symbolic and clips both endpoints.
      EXPECT_EQ(graph.getConstrainingValues(outputSlice(0, 1)), SourceRefSet({inputSlice(0, 1)}));
      EXPECT_EQ(graph.getConstrainingValues(outputSlice(1, 3)), SourceRefSet({inputSlice(1, 2)}));
      EXPECT_TRUE(fromWholeInput.contains(outputSlice(0, 2)));
      EXPECT_FALSE(fromWholeInput.contains(outputSlice(0, 3)));
    }
    EXPECT_TRUE(graph.getConstrainingValues(outputSlice(2, 3)).empty());
    EXPECT_TRUE(graph.getConstrainingValues(outputCell(2)).empty());
  }
}

TEST_F(SourceRefTests, ConstraintQueriesRetainLogicalComponentPathsAlongsideInputs) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @out : !felt.type {llzk.pub, signal}
    function.def @compute(%in: !felt.type) -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      struct.writem %self[@out] = %in : !struct.type<@Child>, !felt.type
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %in: !felt.type) {
      %out = struct.readm %self[@out] : !struct.type<@Child>, !felt.type
      %sum = felt.add %in, %in : !felt.type, !felt.type
      constrain.eq %out, %sum : !felt.type
      function.return
    }
  }

  struct.def @Parent {
    struct.member @out : !array.type<4 x !felt.type> {llzk.pub, signal}
    struct.member @child : !struct.type<@Child>
    function.def @compute(%in: !felt.type, %index: index) -> !struct.type<@Parent> {
      %self = struct.new : !struct.type<@Parent>
      function.return %self : !struct.type<@Parent>
    }
    function.def @constrain(
        %self: !struct.type<@Parent>, %in: !felt.type, %index: index
    ) {
      %out = struct.readm %self[@out] : !struct.type<@Parent>, !array.type<4 x !felt.type>
      %selected = array.read %out[%index] : !array.type<4 x !felt.type>, !felt.type
      constrain.eq %selected, %in : !felt.type
      %child = struct.readm %self[@child] : !struct.type<@Parent>, !struct.type<@Child>
      %childOut = struct.readm %child[@out] : !struct.type<@Child>, !felt.type
      %c3 = arith.constant 3 : index
      %last = array.read %out[%c3] : !array.type<4 x !felt.type>, !felt.type
      constrain.eq %last, %childOut : !felt.type
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto parent = *std::next(mod->getOps<StructDefOp>().begin());
  auto constrainFn = parent.getConstrainFuncOp();
  auto members = llvm::to_vector(parent.getOps<MemberDefOp>());
  auto child = *mod->getOps<StructDefOp>().begin();
  auto childOut = *child.getOps<MemberDefOp>().begin();

  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const ConstraintDependencyGraph &graph = analysis.getResult(parent);

  SourceRef output(
      constrainFn.getArgument(0), {SourceRefIndex(members[0]), SourceRefIndex(DynamicAPInt(3))}
  );
  SourceRef logicalChild(
      constrainFn.getArgument(0), {SourceRefIndex(members[1]), SourceRefIndex(childOut)}
  );
  SourceRefSet dependencies = graph.getConstrainingValues(output);
  EXPECT_TRUE(llvm::any_of(dependencies, [&](const SourceRef &dependency) {
    return dependency.withoutComponentCapture() == logicalChild;
  })) << buildStringViaInsertionOp(dependencies);
  EXPECT_TRUE(dependencies.contains(SourceRef(constrainFn.getArgument(1))));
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

TEST_F(SourceRefTests, ConditionalMarkersPreserveIndependentIndexRanges) {
  static constexpr auto body = R"mlir(
module attributes {llzk.lang} {
  struct.def @ConditionalRanges {
    struct.member @out : !array.type<3 x !felt.type> {llzk.pub, signal}
    struct.member @helper : !array.type<3 x !felt.type> {signal}
    struct.member @nested : !array.type<1 x !pod.type<[@cells: !array.type<3 x !felt.type>]>>
    function.def @compute(%array: !array.type<3 x !felt.type>) -> !struct.type<@ConditionalRanges> {
      %self = struct.new : !struct.type<@ConditionalRanges>
      function.return %self : !struct.type<@ConditionalRanges>
    }
    function.def @constrain(%self: !struct.type<@ConditionalRanges>,
                            %array: !array.type<3 x !felt.type>)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %out = struct.readm %self[@out]
          : !struct.type<@ConditionalRanges>, !array.type<3 x !felt.type>
      %helper = struct.readm %self[@helper]
          : !struct.type<@ConditionalRanges>, !array.type<3 x !felt.type>
      %fresh = llzk.nondet : !array.type<3 x !felt.type>
      %c0 = arith.constant 0 : index
      %rows = struct.readm %self[@nested] : !struct.type<@ConditionalRanges>,
          !array.type<1 x !pod.type<[@cells: !array.type<3 x !felt.type>]>>
      %row = array.read %rows[%c0] : !array.type<1 x !pod.type<[@cells: !array.type<3 x !felt.type>]>>,
          !pod.type<[@cells: !array.type<3 x !felt.type>]>
      %cells = pod.read %row[@cells] : !pod.type<[@cells: !array.type<3 x !felt.type>]>,
          !array.type<3 x !felt.type>
      %c1 = arith.constant 1 : index
      %c3 = arith.constant 3 : index
      %zero = felt.const 0
      %one = felt.const 1
      scf.for %i = %c0 to %c3 step %c1 {
        %outI = array.read OUT[%i] : !array.type<3 x !felt.type>, !felt.type
        scf.for %j = %c0 to %c3 step %c1 {
          %helperJ = array.read HELPER[%j] : !array.type<3 x !felt.type>, !felt.type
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

  for (StringRef array : {"%out", "%cells", "%array"}) {
    SCOPED_TRACE(array.str());
    const bool readMembers = array != "%array";
    std::string source = body;
    constexpr StringLiteral outMarker = "OUT";
    source.replace(source.find(outMarker), outMarker.size(), array.str());
    constexpr StringLiteral helperMarker = "HELPER";
    source.replace(
        source.find(helperMarker), helperMarker.size(), readMembers ? "%helper" : "%fresh"
    );
    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    auto structDef = *mod->getOps<StructDefOp>().begin();
    auto constrainFn = structDef.getConstrainFuncOp();
    auto self = constrainFn.getArgument(0);
    auto members = llvm::to_vector(structDef.getOps<MemberDefOp>());
    ModuleAnalysisManager mam(*mod, nullptr);
    AnalysisManager am = mam;
    ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
    ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
    const ConstraintDependencyGraph &graph = analysis.getResult(structDef);

    SourceRef output = readMembers ? SourceRef(self, {SourceRefIndex(members[0])})
                                   : SourceRef(constrainFn.getArgument(1));
    if (array == "%cells") {
      output = SourceRef(
          self, {SourceRefIndex(members[2]), SourceRefIndex(0),
                 SourceRefIndex(StringAttr::get(&ctx, "cells"))}
      );
    }
    auto fresh = *constrainFn.getOps<NonDetOp>().begin();
    SourceRef helper =
        readMembers ? SourceRef(self, {SourceRefIndex(members[1])}) : SourceRef(fresh);
    auto helperRange = *helper.createChild(SourceRefIndex(DynamicAPInt(0), DynamicAPInt(3)));
    auto wholeArrayDependencies = graph.getConstrainingValues(output);
    EXPECT_EQ(wholeArrayDependencies.contains(helperRange), !readMembers);
    EXPECT_FALSE(
        wholeArrayDependencies.contains(*output.createChild(SourceRefIndex::forArrayDimension(3)))
    );
    for (int64_t j = 0; j < 3; ++j) {
      auto helperCell = *helper.createChild(SourceRefIndex(DynamicAPInt(j)));
      EXPECT_EQ(wholeArrayDependencies.contains(helperCell), readMembers);
    }
    // The loop indices are independent. Every output cell depends on all three helper cells.
    for (int64_t i = 0; i < 3; ++i) {
      SCOPED_TRACE(i);
      auto dependencies =
          graph.getConstrainingValues(*output.createChild(SourceRefIndex(DynamicAPInt(i))));
      EXPECT_EQ(dependencies.contains(helperRange), !readMembers);
      for (int64_t j = 0; j < 3; ++j) {
        SCOPED_TRACE(j);
        auto helperCell = *helper.createChild(SourceRefIndex(DynamicAPInt(j)));
        EXPECT_EQ(dependencies.contains(helperCell), readMembers);
      }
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

TEST_F(SourceRefTests, ConditionalMarkersRequireBothBooleanConstraints) {
  auto runCase = [&](StringRef constraints, bool usesZero, bool usesOne, bool followsHelper) {
    SCOPED_TRACE(constraints.str());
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
      scf.if %condition {
        scf.yield
      } else {
        scf.yield
      }
)mlir";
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
  };

  const std::string zero = "      constrain.eq %out, %zero : !felt.type\n";
  const std::string one = "      constrain.eq %one, %out : !felt.type\n";
  runCase(zero + one, true, true, true);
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

TEST_F(SourceRefTests, ArrayElementDependsOnExplicitlyConstrainedPodRecord) {
  static constexpr auto source = R"mlir(
!Pair = !pod.type<[@a: !felt.type, @b: !felt.type]>
module attributes {llzk.lang} {
  struct.def @PodInput {
    struct.member @out : !array.type<2 x !felt.type>
    function.def @compute(%input: !Pair) -> !struct.type<@PodInput> {
      %self = struct.new : !struct.type<@PodInput>
      function.return %self : !struct.type<@PodInput>
    }
    function.def @constrain(%self: !struct.type<@PodInput>, %input: !Pair) {
      %out = struct.readm %self[@out] : !struct.type<@PodInput>, !array.type<2 x !felt.type>
      %c0 = arith.constant 0 : index
      %first = array.read %out[%c0] : !array.type<2 x !felt.type>, !felt.type
      %b = pod.read %input[@b] : !Pair, !felt.type
      constrain.eq %first, %b : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  auto out = *structDef.getOps<MemberDefOp>().begin();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(structDef);

  SourceRef first(fn.getArgument(0), {SourceRefIndex(out), SourceRefIndex(0)});
  SourceRef record(fn.getArgument(1), {SourceRefIndex(StringAttr::get(&ctx, "b"))});
  auto dependencies = graph.getConstrainingValues(first);
  EXPECT_TRUE(dependencies.contains(record)) << buildStringViaInsertionOp(dependencies);
}

TEST_F(SourceRefTests, ConstraintQueriesKeepUnboundedInputRange) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @RangeUnion {
    struct.member @out : !array.type<4 x !felt.type>
    function.def @compute(%in: !array.type<? x !felt.type>, %i: index, %j: index)
        -> !struct.type<@RangeUnion> {
      %self = struct.new : !struct.type<@RangeUnion>
      function.return %self : !struct.type<@RangeUnion>
    }
    function.def @constrain(%self: !struct.type<@RangeUnion>,
                            %in: !array.type<? x !felt.type>, %i: index, %j: index) {
      %out = struct.readm %self[@out] : !struct.type<@RangeUnion>, !array.type<4 x !felt.type>
      %lhs = array.read %out[%i] : !array.type<4 x !felt.type>, !felt.type
      %rhs = array.read %in[%i] : !array.type<? x !felt.type>, !felt.type
      constrain.eq %lhs, %rhs : !felt.type
      %c0 = arith.constant 0 : index
      %first = array.read %out[%c0] : !array.type<4 x !felt.type>, !felt.type
      %any = array.read %in[%j] : !array.type<? x !felt.type>, !felt.type
      constrain.eq %first, %any : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  auto outMember = *structDef.getOps<MemberDefOp>().begin();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(structDef);
  auto dependencies =
      graph.getConstrainingValues(SourceRef(fn.getArgument(0), {SourceRefIndex(outMember)}));
  SourceRef unbounded(fn.getArgument(1), {SourceRefIndex::forArrayDimension(ShapedType::kDynamic)});
  SourceRef bounded(fn.getArgument(1), {SourceRefIndex::forArrayDimension(4)});
  EXPECT_TRUE(dependencies.contains(unbounded))
      << "The independent read can select any input element";
  EXPECT_FALSE(dependencies.contains(bounded))
      << "The unbounded range already covers the elementwise read";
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
  EXPECT_EQ(graph.getConstrainingValues(element(8)), SourceRefSet({crossing}));
  EXPECT_TRUE(graph.getConstrainingValues(slice(9, 11)).empty());
  EXPECT_EQ(
      graph.getConstrainingValues(slice(8, ShapedType::kDynamic)), SourceRefSet({crossing, tail})
  );
  EXPECT_EQ(graph.getConstrainingValues(element(100)), SourceRefSet({tail}));
}

namespace llzk {

class ConstraintGroupTranslationTest : public LLZKTest {
protected:
  static void expectCompactProjection(
      const ConstraintDependencyGraph &graph, llvm::ArrayRef<SourceRef> members
  ) {
    EXPECT_TRUE(llvm::any_of(graph.dependencyGroups, [&](const auto &group) {
      return llvm::all_of(members, [&](const SourceRef &ref) {
        return llvm::is_contained(group, ref);
      });
    }));
    size_t pairs = 0;
    for (const auto &[_, targets] : graph.dependencyEdges) {
      pairs += targets.pairs.size();
    }
    // At most one bidirectional bridge per projected member, plus the original binary constraint.
    EXPECT_LE(pairs, 2 * members.size() + 2);
  }
};

TEST_F(ConstraintGroupTranslationTest, PartiallyMappedGroupKeepsCompactStorageAndBridges) {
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

  llvm::SmallVector<SourceRef> members;
  for (unsigned i = 1; i <= 5; ++i) {
    members.emplace_back(fn.getArgument(i));
  }
  SourceRefSet visible(members.begin(), members.end());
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
    expectCompactProjection(*graph, members);
    for (const SourceRef &query : visible) {
      auto expected = visible;
      expected.erase(query);
      EXPECT_EQ(graph->getConstrainingValues(query), expected);
    }
  }
}

} // namespace llzk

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

TEST_F(SourceRefTests, IntraproceduralWitnessQueriesExcludeDisconnectedInputs) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Disconnected {
    struct.member @out : !felt.type
    function.def @compute(%unrelated: !felt.type) -> !struct.type<@Disconnected> {
      %self = struct.new : !struct.type<@Disconnected>
      function.return %self : !struct.type<@Disconnected>
    }
    function.def @constrain(%self: !struct.type<@Disconnected>, %unrelated: !felt.type) {
      %out = struct.readm %self[@out] : !struct.type<@Disconnected>, !felt.type
      %x = llzk.nondet : !felt.type
      %y = llzk.nondet : !felt.type
      constrain.eq %out, %x : !felt.type
      constrain.eq %unrelated, %y : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  auto out = *structDef.getOps<MemberDefOp>().begin();
  auto witnesses = llvm::to_vector(fn.getOps<NonDetOp>());
  ASSERT_EQ(witnesses.size(), 2U);
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  analysis.setIntraprocedural(true);
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(structDef);

  auto dependencies =
      graph.getConstrainingValues(SourceRef(fn.getArgument(0), {SourceRefIndex(out)}));
  EXPECT_TRUE(dependencies.contains(SourceRef(witnesses[0])));
  EXPECT_FALSE(dependencies.contains(SourceRef(fn.getArgument(1))));
  EXPECT_FALSE(dependencies.contains(SourceRef(witnesses[1])));
}

TEST_F(SourceRefTests, ConstraintQueriesPreserveIndependentWitnessAlongsideInput) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Sum {
    struct.member @out : !felt.type
    function.def @compute(%in: !felt.type) -> !struct.type<@Sum> {
      %self = struct.new : !struct.type<@Sum>
      function.return %self : !struct.type<@Sum>
    }
    function.def @constrain(%self: !struct.type<@Sum>, %in: !felt.type) {
      %out = struct.readm %self[@out] : !struct.type<@Sum>, !felt.type
      %witness = llzk.nondet : !felt.type
      %sum = felt.add %in, %witness : !felt.type, !felt.type
      constrain.eq %out, %sum : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  auto out = *structDef.getOps<MemberDefOp>().begin();
  auto witness = *fn.getOps<NonDetOp>().begin();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  const auto &graph = analysis.getResult(structDef);

  auto dependencies =
      graph.getConstrainingValues(SourceRef(fn.getArgument(0), {SourceRefIndex(out)}));
  EXPECT_EQ(dependencies, SourceRefSet({SourceRef(fn.getArgument(1)), SourceRef(witness)}));
}

TEST_F(SourceRefTests, LocalComputedArrayReadDoesNotAliasItsWitness) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @LocalComputedRead {
    struct.member @out : !felt.type
    function.def @compute(%input: !felt.type) -> !struct.type<@LocalComputedRead> {
      %self = struct.new : !struct.type<@LocalComputedRead>
      function.return %self : !struct.type<@LocalComputedRead>
    }
    function.def @constrain(%self: !struct.type<@LocalComputedRead>, %input: !felt.type) {
      %witness = llzk.nondet : !felt.type
      %double = felt.add %witness, %witness : !felt.type, !felt.type
      %array = array.new %double : !array.type<1 x !felt.type>
      %zero = arith.constant 0 : index
      %element = array.read %array[%zero] : !array.type<1 x !felt.type>, !felt.type
      constrain.eq %input, %element : !felt.type
      // A direct initializer still identifies its original source.
      %forwarded = llzk.nondet : !felt.type
      %directArray = array.new %forwarded : !array.type<1 x !felt.type>
      %direct = array.read %directArray[%zero] : !array.type<1 x !felt.type>, !felt.type
      constrain.eq %input, %direct : !felt.type
      %out = struct.readm %self[@out] : !struct.type<@LocalComputedRead>, !felt.type
      constrain.eq %out, %witness : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = mod->lookupSymbol<StructDefOp>("LocalComputedRead");
  auto fn = structDef.getConstrainFuncOp();
  auto out = *structDef.getOps<MemberDefOp>().begin();
  auto witness = *fn.getOps<NonDetOp>().begin();

  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  SourceRef output(fn.getArgument(0), {SourceRefIndex(out)});
  auto dependencies = analysis.getResult(structDef).getConstrainingValues(output);
  EXPECT_EQ(dependencies, SourceRefSet({SourceRef(fn.getArgument(1)), SourceRef(witness)}))
      << buildStringViaInsertionOp(dependencies);
}

TEST_F(SourceRefTests, WholeArrayQueryRetainsAliasedWitnessElement) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Arrays {
    struct.member @out : !array.type<2 x !felt.type>
    function.def @compute() -> !struct.type<@Arrays> {
      %self = struct.new : !struct.type<@Arrays>
      function.return %self : !struct.type<@Arrays>
    }
    function.def @constrain(%self: !struct.type<@Arrays>) {
      %out = struct.readm %self[@out] : !struct.type<@Arrays>, !array.type<2 x !felt.type>
      %witness = llzk.nondet : !array.type<2 x !felt.type>
      %i = arith.constant 0 : index
      %lhs = array.read %out[%i] : !array.type<2 x !felt.type>, !felt.type
      %rhs = array.read %witness[%i] : !array.type<2 x !felt.type>, !felt.type
      constrain.eq %lhs, %rhs : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto arrays = mod->lookupSymbol<StructDefOp>("Arrays");
  auto fn = arrays.getConstrainFuncOp();
  auto witness = *fn.getOps<NonDetOp>().begin();
  SourceRefIndex out(*arrays.getOps<MemberDefOp>().begin());
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  SourceRef output(fn.getArgument(0), {out});
  SourceRef witnessElement(witness, {SourceRefIndex(0)});
  auto dependencies = analysis.getResult(arrays).getConstrainingValues(output);
  EXPECT_EQ(dependencies, SourceRefSet({witnessElement}))
      << buildStringViaInsertionOp(dependencies);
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

TEST_F(SourceRefTests, ConstraintTranslationRetainsAliasesOnlyForIdentityArguments) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Child {
    struct.member @out : !felt.type
    function.def @compute(%in: !felt.type) -> !struct.type<@Child> {
      %self = struct.new : !struct.type<@Child>
      function.return %self : !struct.type<@Child>
    }
    function.def @constrain(%self: !struct.type<@Child>, %in: !felt.type) {
      %out = struct.readm %self[@out] : !struct.type<@Child>, !felt.type
      constrain.eq %out, %in : !felt.type
      function.return
    }
  }
  struct.def @Parent {
    struct.member @sumChild : !struct.type<@Child>
    struct.member @elementChild : !struct.type<@Child>
    struct.member @directChild : !struct.type<@Child>
    function.def @compute(%in: !felt.type) -> !struct.type<@Parent> {
      %self = struct.new : !struct.type<@Parent>
      function.return %self : !struct.type<@Parent>
    }
    function.def @constrain(%self: !struct.type<@Parent>, %in: !felt.type) {
      %sumChild = struct.readm %self[@sumChild] : !struct.type<@Parent>, !struct.type<@Child>
      %elementChild = struct.readm %self[@elementChild] : !struct.type<@Parent>, !struct.type<@Child>
      %directChild = struct.readm %self[@directChild] : !struct.type<@Parent>, !struct.type<@Child>
      %witness = llzk.nondet : !felt.type
      %sum = felt.add %in, %witness : !felt.type, !felt.type
      function.call @Child::@constrain(%sumChild, %sum) : (!struct.type<@Child>, !felt.type) -> ()

      %double = felt.add %in, %in : !felt.type, !felt.type
      %array = array.new %double : !array.type<1 x !felt.type>
      %zero = arith.constant 0 : index
      %element = array.read %array[%zero] : !array.type<1 x !felt.type>, !felt.type
      function.call @Child::@constrain(%elementChild, %element)
          : (!struct.type<@Child>, !felt.type) -> ()
      function.call @Child::@constrain(%directChild, %in) : (!struct.type<@Child>, !felt.type) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto parent = mod->lookupSymbol<StructDefOp>("Parent");
  auto child = mod->lookupSymbol<StructDefOp>("Child");
  auto out = *child.getOps<MemberDefOp>().begin();
  auto fn = parent.getConstrainFuncOp();
  auto witness = *fn.getOps<NonDetOp>().begin();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  auto childOut = [&](StringRef name) {
    auto member = parent.getMemberDef(StringAttr::get(&ctx, name));
    return SourceRef(fn.getArgument(0), {SourceRefIndex(member), SourceRefIndex(out)});
  };
  auto deps = analysis.getResult(parent).getConstrainingValues(childOut("sumChild"));
  EXPECT_TRUE(deps.contains(SourceRef(fn.getArgument(1))));
  EXPECT_TRUE(deps.contains(SourceRef(witness)));
  SourceRefSet logicalDeps;
  for (const SourceRef &dep : deps) {
    logicalDeps.insert(dep.withoutComponentCapture());
  }
  // The initialized element depends only on %in, but its value is %in + %in.
  EXPECT_TRUE(logicalDeps.contains(childOut("elementChild")));
  // The direct child's output is represented by the caller input.
  EXPECT_FALSE(logicalDeps.contains(childOut("directChild")));
}

TEST_F(SourceRefTests, ScalarCFGArgumentsKeepIncomingSSAObservations) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  constexpr auto source = R"mlir(
!A = !array.type<1 x !felt.type>
module attributes {llzk.lang} {
  function.def @forward(%seed: !felt.type, %replacement: !felt.type, %delta: !felt.type) {
    %result = scf.execute_region -> !felt.type {
      %zero = arith.constant 0 : index
      %array = array.new %seed : !A
      %old = array.read %array[%zero] : !A, !felt.type
      array.write %array[%zero] = %replacement : !A, !felt.type
      cf.br ^loop(%old : !felt.type)
    ^loop(%carried: !felt.type):
      %again = bool.cmp eq(%carried, %seed) : !felt.type, !felt.type
      cf.cond_br %again, ^step, ^exit
    ^step:
      %next = felt.add %carried, %delta : !felt.type, !felt.type
      cf.br ^loop(%next : !felt.type)
    ^exit:
      %true = arith.constant true
      cf.cond_br %true, ^done(%carried : !felt.type), ^done(%replacement : !felt.type)
    ^done(%incoming: !felt.type):
      scf.yield %incoming : !felt.type
    }
    function.return
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  ASSERT_TRUE(succeeded(runSourceRefAnalysis(solver, *mod)));

  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto region = *fn.getOps<scf::ExecuteRegionOp>().begin();
  SourceRefSet expected({SourceRef(fn.getArgument(0)), SourceRef(fn.getArgument(2))});
  for (Value value : {Value(region.getRegion().back().getArgument(0)), region.getResult(0)}) {
    EXPECT_EQ(SourceRefAnalysis::getDependencyState(solver, value).foldToScalar(), expected);
  }
}

TEST_F(SourceRefTests, SelectedArrayCFGArgumentsRetainOnlyLiveSelectorDependencies) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  constexpr auto source = R"mlir(
!A = !array.type<2 x !felt.type>
!Child = !struct.type<@Child>
!Parent = !struct.type<@Parent>
module attributes {llzk.lang} {
  struct.def @Child {
    function.def @compute(%row: !A, %witness: !felt.type) -> !Child {
      %self = struct.new : !Child
      function.return %self : !Child
    }
    function.def @constrain(%self: !Child, %row: !A, %witness: !felt.type) {
      %zero = arith.constant 0 : index
      %cell = array.read %row[%zero] : !A, !felt.type
      constrain.eq %cell, %witness : !felt.type
      function.return
    }
  }
  struct.def @Parent {
    struct.member @child : !Child
    function.def @compute(%route: i1, %first: i1, %second: i1, %dead: i1, %a: !A, %b: !A,
                          %c: !A, %witness: !felt.type) -> !Parent {
      %self = struct.new : !Parent
      function.return %self : !Parent
    }
    function.def @constrain(%self: !Parent, %route: i1, %first: i1, %second: i1, %dead: i1,
                            %a: !A, %b: !A, %c: !A, %witness: !felt.type) {
      %left = arith.select %first, %a, %b : !A
      %right = arith.select %second, %b, %c : !A
      cf.cond_br %route, ^join(%left : !A), ^join(%right : !A)
    ^join(%candidate: !A):
      %unused = arith.select %dead, %a, %c : !A
      %true = arith.constant true
      cf.cond_br %true, ^use(%candidate : !A), ^use(%unused : !A)
    ^use(%row: !A):
      %one = arith.constant 1 : index
      %observed = array.read %row[%one] : !A, !felt.type
      %child = struct.readm %self[@child] : !Parent, !Child
      function.call @Child::@constrain(%child, %row, %witness) : (!Child, !A, !felt.type) -> ()
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  ASSERT_TRUE(succeeded(runSourceRefAnalysis(solver, *mod)));

  auto parent = mod->lookupSymbol<StructDefOp>("Parent");
  auto fn = parent.getConstrainFuncOp();
  auto read = *fn.getBody().back().getOps<array::ReadArrayOp>().begin();
  auto expected = [&](int index) -> SourceRefSet {
    return {
        SourceRef(fn.getArgument(2)), SourceRef(fn.getArgument(3)),
        SourceRef(fn.getArgument(5), {SourceRefIndex(index)}),
        SourceRef(fn.getArgument(6), {SourceRefIndex(index)}),
        SourceRef(fn.getArgument(7), {SourceRefIndex(index)})
    };
  };
  EXPECT_EQ(
      SourceRefAnalysis::getDependencyState(solver, read.getResult()).foldToScalar(), expected(1)
  );

  // The module pass requires structured control flow. Exercise child translation directly.
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  auto graph = ConstraintDependencyGraph::compute(*mod, parent, solver, am, {});
  ASSERT_TRUE(succeeded(graph));
  EXPECT_EQ(graph->getConstrainingValues(SourceRef(fn.getArgument(8))), expected(0));
}

/// Separate a branch's write from later observations by more than one replay checkpoint.
static void crossCheckpointAfterFirstWrite(ModuleOp module) {
  pod::WritePodOp firstWrite;
  module.walk([&](pod::WritePodOp write) {
    firstWrite = write;
    return WalkResult::interrupt();
  });
  ASSERT_TRUE(firstWrite);
  OpBuilder builder(firstWrite);
  builder.setInsertionPointAfter(firstWrite);
  for (int64_t i = 0; i < 80; ++i) {
    arith::ConstantIndexOp::create(builder, firstWrite.getLoc(), i);
  }
}

TEST_F(SourceRefTests, StorageReplayFollowsCFGPaths) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  constexpr auto source = R"mlir(
!P = !pod.type<[@value: !felt.type]>
module attributes {llzk.lang} {
  function.def @observe(%initial: !felt.type, %seed: !felt.type, %replacement: !felt.type,
                        %flag: i1) {
    %pod = pod.new { @value = %initial } : !P
    scf.execute_region {
      cf.br ^seed
    ^write:
      pod.write %pod[@value] = %replacement : !P, !felt.type
      %written = pod.read %pod[@value] : !P, !felt.type
      cf.br ^join
    ^skip:
      %skipped = pod.read %pod[@value] : !P, !felt.type
      cf.br ^join
    ^join:
      %joined = pod.read %pod[@value] : !P, !felt.type
      scf.yield
    ^seed:
      pod.write %pod[@value] = %seed : !P, !felt.type
      cf.cond_br %flag, ^write, ^skip
    }
    %after = pod.read %pod[@value] : !P, !felt.type
    scf.execute_region {
      cf.br ^header
    ^header:
      %carried = pod.read %pod[@value] : !P, !felt.type
      cf.cond_br %flag, ^body, ^done
    ^body:
      pod.write %pod[@value] = %initial : !P, !felt.type
      cf.br ^header
    ^done:
      scf.yield
    }
    function.return
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  crossCheckpointAfterFirstWrite(*mod);
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  ASSERT_TRUE(succeeded(runSourceRefAnalysis(solver, *mod)));

  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  SmallVector<SourceRefSet> observations;
  fn.walk([&](pod::ReadPodOp read) {
    observations.push_back(
        SourceRefAnalysis::getDependencyState(solver, read.getResult()).foldToScalar()
    );
  });
  ASSERT_EQ(observations.size(), 5U);
  SourceRef seed(fn.getArgument(1)), replacement(fn.getArgument(2));
  EXPECT_EQ(observations[0], SourceRefSet({replacement}));
  EXPECT_EQ(observations[1], SourceRefSet({seed}));
  EXPECT_EQ(observations[2], SourceRefSet({seed, replacement}));
  EXPECT_EQ(observations[3], SourceRefSet({seed, replacement}));
  EXPECT_EQ(observations[4], SourceRefSet({seed, replacement, SourceRef(fn.getArgument(0))}));
}

TEST_F(SourceRefTests, SiblingWritesReachOnlyJoinedAndLoopCarriedObservations) {
  constexpr auto source = R"mlir(
!P = !pod.type<[@value: !felt.type]>
module attributes {llzk.lang} {
  function.def @observe(%initial: !felt.type, %replacement: !felt.type, %flag: i1, %pivot: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %pod = pod.new { @value = %initial } : !P
    scf.if %flag {
      pod.write %pod[@value] = %replacement : !P, !felt.type
    } else {
      scf.for %i = %c0 to %c2 step %c1 {
        %inside = pod.read %pod[@value] : !P, !felt.type
      }
    }
    %joined = pod.read %pod[@value] : !P, !felt.type

    %once = pod.new { @value = %initial } : !P
    scf.for %i = %c0 to %c1 step %c1 {
      scf.if %flag {
        pod.write %once[@value] = %replacement : !P, !felt.type
      } else {
        %only = pod.read %once[@value] : !P, !felt.type
      }
    }
    %false = arith.constant false
    %tested = pod.new { @value = %initial } : !P
    scf.while (%condition = %false) : (i1) -> () {
      scf.if %flag {
        pod.write %tested[@value] = %replacement : !P, !felt.type
      } else {
        %first = pod.read %tested[@value] : !P, !felt.type
      }
      scf.condition(%condition)
    } do {
      scf.yield %flag : i1
    }
    %carried = pod.new { @value = %initial } : !P
    scf.for %i = %c0 to %c2 step %c1 {
      %write = arith.cmpi eq, %i, %pivot : index
      scf.if %write {
        pod.write %carried[@value] = %replacement : !P, !felt.type
      } else {
        %later = pod.read %carried[@value] : !P, !felt.type
      }
    }
    function.return
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  crossCheckpointAfterFirstWrite(*mod);
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  ASSERT_TRUE(succeeded(runSourceRefAnalysis(solver, *mod)));

  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  SmallVector<pod::ReadPodOp> reads;
  fn.walk([&](pod::ReadPodOp read) { reads.push_back(read); });
  ASSERT_EQ(reads.size(), 5U);
  // Query after the join first, then inside the earlier arm, and repeat in program order.
  for (bool reverse : {true, false}) {
    SmallVector<SourceRefSet> observations(reads.size());
    for (size_t i = 0; i < reads.size(); ++i) {
      size_t index = reverse ? reads.size() - i - 1 : i;
      observations[index] =
          SourceRefAnalysis::getDependencyState(solver, reads[index].getResult()).foldToScalar();
    }
    SourceRef initial(fn.getArgument(0)), replacement(fn.getArgument(1));
    // Only the multi-trip loop surrounding both arms can revisit its sibling's write.
    EXPECT_EQ(observations[0], SourceRefSet({initial}));
    EXPECT_EQ(observations[1], SourceRefSet({initial, replacement}));
    EXPECT_EQ(observations[2], SourceRefSet({initial}));
    EXPECT_EQ(observations[3], SourceRefSet({initial}));
    EXPECT_EQ(observations[4], SourceRefSet({initial, replacement}));
  }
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
                          %values: !array.type<3 x !felt.type>)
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
                            %values: !array.type<3 x !felt.type>) {
      %child = struct.readm %self[@child]
          : !struct.type<@BridgeCaller>, !struct.type<@InternalBridge>
      function.call @InternalBridge::@constrain(%child, %a, %b, %isolated, %element, %range, %values)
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

  SourceRef element(fn.getArgument(4)), range(fn.getArgument(5));
  SourceRef value1(fn.getArgument(6), {SourceRefIndex(1)});
  SourceRef value2(fn.getArgument(6), {SourceRefIndex(2)});
  EXPECT_EQ(graph.getConstrainingValues(element), SourceRefSet({range, value1}));
  EXPECT_EQ(graph.getConstrainingValues(range), SourceRefSet({element, value1}));
  EXPECT_EQ(graph.getConstrainingValues(value1), SourceRefSet({element, range}));
  EXPECT_TRUE(graph.getConstrainingValues(value2).empty());
}

TEST_F(SourceRefTests, ZeroTripSumDependsOnlyOnItsInitializer) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @ZeroTripSum {
    function.def @compute(%out: !felt.type, %in: !felt.type) -> !struct.type<@ZeroTripSum> {
      %self = struct.new : !struct.type<@ZeroTripSum>
      function.return %self : !struct.type<@ZeroTripSum>
    }
    function.def @constrain(%self: !struct.type<@ZeroTripSum>, %out: !felt.type, %in: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %zero = felt.const 0
      %false = arith.constant false
      %sum = scf.while (%acc = %zero) : (!felt.type) -> !felt.type {
        scf.condition(%false) %acc : !felt.type
      } do {
      ^bb0(%acc: !felt.type):
        %next = felt.add %acc, %in : !felt.type, !felt.type
        scf.yield %next : !felt.type
      }
      constrain.eq %out, %sum : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  auto loop = *fn.getOps<scf::WhileOp>().begin();
  auto zero = *fn.getOps<felt::FeltConstantOp>().begin();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  const SourceRefSet expected {SourceRef(zero)};
  EXPECT_EQ(
      SourceRefAnalysis::getDependencyState(analysis.getSolver(), loop.getResult(0)).foldToScalar(),
      expected
  );
  const auto &graph = analysis.getResult(structDef);
  EXPECT_EQ(graph.getConstrainingValues(SourceRef(fn.getArgument(1))), expected);
}

/// Check the sum and its constrained output after a single iteration starting at zero.
static void expectLoopSumDependsOnlyOnZero(MLIRContext &ctx, const std::string &addition) {
  const std::string source = R"mlir(
module attributes {llzk.lang} {
  struct.def @ZeroSum {
    function.def @compute(%out: !felt.type) -> !struct.type<@ZeroSum> {
      %self = struct.new : !struct.type<@ZeroSum>
      function.return %self : !struct.type<@ZeroSum>
    }
    function.def @constrain(%self: !struct.type<@ZeroSum>, %out: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %zero = felt.const 0
      %true = arith.constant true
      %false = arith.constant false
      %sum:2 = scf.while (%acc = %zero, %run = %true) : (!felt.type, i1) -> (!felt.type, i1) {
        scf.condition(%run) %acc, %run : !felt.type, i1
      } do {
      ^bb0(%acc: !felt.type, %run: i1):
        %next = )mlir" + addition +
                             R"mlir( : !felt.type, !felt.type
        scf.yield %next, %false : !felt.type, i1
      }
      constrain.eq %out, %sum#0 : !felt.type
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto structDef = *mod->getOps<StructDefOp>().begin();
  auto fn = structDef.getConstrainFuncOp();
  auto loop = *fn.getOps<scf::WhileOp>().begin();
  auto zero = *fn.getOps<felt::FeltConstantOp>().begin();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));

  const SourceRefSet expected {SourceRef(zero)};
  EXPECT_EQ(
      SourceRefAnalysis::getDependencyState(analysis.getSolver(), loop.getResult(0)).foldToScalar(),
      expected
  );
  const auto &graph = analysis.getResult(structDef);
  EXPECT_EQ(graph.getConstrainingValues(SourceRef(fn.getArgument(1))), expected);
}

TEST_F(SourceRefTests, LoopSumPreservesExplicitZeroAddend) {
  expectLoopSumDependsOnlyOnZero(ctx, "felt.add %acc, %zero");
}

TEST_F(SourceRefTests, DoubledAccumulatorRetainsZeroInitializer) {
  expectLoopSumDependsOnlyOnZero(ctx, "felt.add %acc, %acc");
}

namespace {
/// Count dependency queries that follow the branch to the original addend.
class CountedBranchOp
    : public Op<
          CountedBranchOp, OpTrait::OneOperand, OpTrait::ZeroResults, OpTrait::OneSuccessor,
          OpTrait::IsTerminator, BranchOpInterface::Trait> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CountedBranchOp)
  using Op::Op;
  inline static thread_local unsigned queries = 0;
  static StringRef getOperationName() { return "sum_test.branch"; }
  static ArrayRef<StringRef> getAttributeNames() { return {}; }

  SuccessorOperands getSuccessorOperands(unsigned) {
    ++queries;
    return SuccessorOperands(MutableOperandRange(getOperation()));
  }
};

/// Register the branch used to measure repeated addend traversal.
class SumTestDialect : public Dialect {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SumTestDialect)
  explicit SumTestDialect(MLIRContext *ctx)
      : Dialect(getDialectNamespace(), ctx, TypeID::get<SumTestDialect>()) {
    addOperations<CountedBranchOp>();
  }
  static StringRef getDialectNamespace() { return "sum_test"; }
};
} // namespace

TEST_F(SourceRefTests, ChainedNeutralSumsPreserveAddendDependencies) {
  ctx.getOrLoadDialect<SumTestDialect>();
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @ChainedSums {
    function.def @compute(%out: !felt.type, %in: !felt.type) -> !struct.type<@ChainedSums> {
      %self = struct.new : !struct.type<@ChainedSums>
      function.return %self : !struct.type<@ChainedSums>
    }
    function.def @constrain(%self: !struct.type<@ChainedSums>, %out: !felt.type, %in: !felt.type)
        attributes {function.allow_constraint, function.allow_non_native_field_ops} {
      %input = scf.execute_region -> !felt.type {
        "sum_test.branch"(%in)[^join] : (!felt.type) -> ()
      ^join(%value: !felt.type):
        scf.yield %value : !felt.type
      }
      %zero = felt.const 0
      %true = arith.constant true
      %false = arith.constant false
      %first:2 = scf.while (%acc = %zero, %run = %true) : (!felt.type, i1) -> (!felt.type, i1) {
        scf.condition(%run) %acc, %run : !felt.type, i1
      } do {
      ^bb0(%acc: !felt.type, %run: i1):
        %addend = felt.add %acc, %input : !felt.type, !felt.type
        %next = felt.add %acc, %addend : !felt.type, !felt.type
        scf.yield %next, %false : !felt.type, i1
      }
      %second:2 = scf.while (%acc = %zero, %run = %true) : (!felt.type, i1) -> (!felt.type, i1) {
        scf.condition(%run) %acc, %run : !felt.type, i1
      } do {
      ^bb0(%acc: !felt.type, %run: i1):
        %next = felt.add %first#0, %acc : !felt.type, !felt.type
        scf.yield %next, %false : !felt.type, i1
      }
      constrain.eq %out, %second#0 : !felt.type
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

  // The first addend reads the accumulator, so its initializer remains an observed dependency.
  auto zero = *fn.getOps<felt::FeltConstantOp>().begin();
  const SourceRefSet expected {SourceRef(zero), SourceRef(fn.getArgument(2))};
  auto queryCount = [&](scf::WhileOp loop) {
    CountedBranchOp::queries = 0;
    auto result = SourceRefAnalysis::getDependencyState(analysis.getSolver(), loop.getResult(0));
    EXPECT_EQ(result.foldToScalar(), expected);
    return CountedBranchOp::queries;
  };
  auto loops = llvm::to_vector(fn.getOps<scf::WhileOp>());
  ASSERT_EQ(loops.size(), 2U);
  unsigned firstCount = queryCount(loops[0]);
  ASSERT_GT(firstCount, 0U);
  EXPECT_EQ(queryCount(loops[1]), firstCount);
  const auto &graph = analysis.getResult(structDef);
  EXPECT_EQ(graph.getConstrainingValues(SourceRef(fn.getArgument(1))), expected);
}

TEST_F(SourceRefTests, CompleteCopyOfArraySlicePreservesUnknownRow) {
  static constexpr auto source = R"mlir(
!F = !felt.type<"babybear">
!R = !array.type<2 x !F>
!M = !array.type<2,2 x !F>
module attributes {llzk.lang} {
  struct.def @SliceCopy {
    function.def @compute(%input: !M, %row: index) -> !struct.type<@SliceCopy>
        attributes {function.allow_non_native_field_ops} {
      %self = struct.new : !struct.type<@SliceCopy>
      %slice = array.extract %input[%row] : !M
      %storage = llzk.nondet : !R
      %zero = felt.const 0 : !F
      %one = felt.const 1 : !F
      %upper = felt.const 2 : !F
      %column = arith.constant 1 : index
      array.write %storage[%column] = %zero : !R, !F
      %loop:2 = scf.while (%array = %storage, %index = %zero) : (!R, !F) -> (!R, !F) {
        %condition = bool.cmp lt(%index, %upper) : !F, !F
        scf.condition(%condition) %array, %index : !R, !F
      } do {
      ^bb0(%array: !R, %index: !F):
        %i = cast.toindex %index : !F
        %element = array.read %slice[%i] : !R, !F
        array.write %array[%i] = %element : !R, !F
        %next = felt.add %index, %one : !F, !F
        scf.yield %array, %next : !R, !F
      }
      %observed = array.read %loop#0[%column] : !R, !F
      function.return %self : !struct.type<@SliceCopy>
    }
    function.def @constrain(%self: !struct.type<@SliceCopy>, %input: !M, %row: index) {
      function.return
    }
  }
}
)mlir";
  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  auto fn = mod->lookupSymbol<StructDefOp>("SliceCopy").getComputeFuncOp();
  auto observed = *fn.getOps<array::ReadArrayOp>().begin();
  ModuleAnalysisManager mam(*mod, nullptr);
  AnalysisManager am = mam;
  ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
  ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
  auto deps = SourceRefAnalysis::getDependencyState(analysis.getSolver(), observed.getResult())
                  .foldToScalar();
  SourceRef possibleRows(
      fn.getArgument(0), {SourceRefIndex::forArrayDimension(2), SourceRefIndex(1)}
  );
  EXPECT_TRUE(deps.contains(possibleRows)) << buildStringViaInsertionOp(deps);
}

TEST_F(SourceRefTests, DependencyStateDropsFullyOverwrittenLoopArrayZeros) {
  enum class CopyCase : std::uint8_t {
    Complete,
    Partial,
    UnresolvedField,
    ConditionWrite,
    BodyInsert
  };
  auto runCase = [&](CopyCase testCase) {
    std::string source = R"mlir(
module attributes {llzk.lang} {
  struct.def @LoopArray {
    function.def @compute(%in: !array.type<2 x !felt.type<"babybear">>) -> !struct.type<@LoopArray>
        attributes {function.allow_non_native_field_ops} {
      %self = struct.new : !struct.type<@LoopArray>
      %storage = llzk.nondet : !array.type<2 x !felt.type<"babybear">>
      %zero0 = felt.const 0 : !felt.type<"babybear">
      %index0 = arith.constant 0 : index
      array.write %storage[%index0] = %zero0 : !array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">
      %zero1 = felt.const 0 : !felt.type<"babybear">
      %index1 = arith.constant 1 : index
      array.write %storage[%index1] = %zero1 : !array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">
      %lower = felt.const 0 : !felt.type<"babybear">
      %loop:2 = scf.while (%array = %storage, %index = %lower)
          : (!array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">)
          -> (!array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">) {
        %upper = felt.const 2 : !felt.type<"babybear">
        %condition = bool.cmp lt(%index, %upper) : !felt.type<"babybear">, !felt.type<"babybear">
        scf.condition(%condition) %array, %index
            : !array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">
      } do {
      ^bb0(%array: !array.type<2 x !felt.type<"babybear">>, %index: !felt.type<"babybear">):
        %arrayIndex = cast.toindex %index : !felt.type<"babybear">
        %value = array.read %in[%arrayIndex] : !array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">
        array.write %array[%arrayIndex] = %value : !array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">
        %one = felt.const 1 : !felt.type<"babybear">
        %next = felt.add %index, %one : !felt.type<"babybear">, !felt.type<"babybear">
        scf.yield %array, %next : !array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">
      }
      %readIndex = arith.constant 0 : index
      %value = array.read %loop#0[%readIndex] : !array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">
      array.write %loop#0[%index0] = %zero0 : !array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">
      %afterWrite = array.read %loop#0[%index0] : !array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">
      function.return %self : !struct.type<@LoopArray>
    }
    function.def @constrain(
        %self: !struct.type<@LoopArray>, %in: !array.type<2 x !felt.type<"babybear">>) {
      function.return
    }
  }
}
)mlir";

    if (testCase == CopyCase::ConditionWrite) {
      // The final condition writes the original zero to the observed element after the last copy.
      source.insert(
          source.find("        %upper ="),
          R"(        array.write %array[%index0] = %zero0 : )"
          R"(!array.type<2 x !felt.type<"babybear">>, !felt.type<"babybear">)"
          "\n"
      );
    }
    if (testCase == CopyCase::BodyInsert) {
      source.insert(
          source.find("      %loop:2"),
          R"(      %zeros = array.new %zero0, %zero0 : !array.type<2 x !felt.type<"babybear">>)"
          "\n"
      );
      source.insert(
          source.find("        %one ="),
          R"(        array.insert %array[] = %zeros : !array.type<2 x !felt.type<"babybear">>, )"
          R"(!array.type<2 x !felt.type<"babybear">>)"
          "\n"
      );
    }
    if (testCase == CopyCase::Partial) {
      // A stride of two leaves element one at its initialized value.
      source.replace(
          source.find("%one = felt.const 1"), std::string("%one = felt.const 1").size(),
          "%one = felt.const 2"
      );
      source.replace(
          source.find("%readIndex = arith.constant 0"),
          std::string("%readIndex = arith.constant 0").size(), "%readIndex = arith.constant 1"
      );
    }
    if (testCase == CopyCase::UnresolvedField) {
      // An unresolved upper bound cannot prove the loop overwrites every element.
      const std::string fieldName = "<\"babybear\">";
      for (size_t pos = source.find(fieldName); pos != std::string::npos;
           pos = source.find(fieldName, pos)) {
        source.erase(pos, fieldName.size());
      }
    }
    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    auto structDef = *mod->getOps<StructDefOp>().begin();
    auto computeFn = structDef.getComputeFuncOp();
    llvm::SmallVector<array::ReadArrayOp> reads;
    computeFn.walk([&](array::ReadArrayOp op) { reads.push_back(op); });
    ASSERT_EQ(reads.size(), 3U);

    ModuleAnalysisManager mam(*mod, nullptr);
    AnalysisManager am = mam;
    ConstraintDependencyGraphModuleAnalysis analysis(mod->getOperation());
    ASSERT_TRUE(succeeded(analysis.ensureAnalysisRun(am)));
    SourceRefSet dependencies =
        SourceRefAnalysis::getDependencyState(analysis.getSolver(), reads[1].getResult())
            .foldToScalar();

    if (testCase == CopyCase::Complete) {
      EXPECT_TRUE(dependencies.contains(
          SourceRef(computeFn.getArgument(0), {SourceRefIndex(DynamicAPInt(0))})
      )) << buildStringViaInsertionOp(dependencies);
    }
    bool hasZero = llvm::any_of(dependencies, [](const SourceRef &dependency) {
      auto constant = dependency.getConstantValue(Field::getField("babybear"));
      return succeeded(constant) && *constant == 0;
    });
    EXPECT_EQ(hasZero, testCase != CopyCase::Complete) << buildStringViaInsertionOp(dependencies);

    SourceRef zero0(*computeFn.getOps<felt::FeltConstantOp>().begin());
    if (testCase == CopyCase::BodyInsert) {
      EXPECT_TRUE(dependencies.contains(zero0)) << buildStringViaInsertionOp(dependencies);
    }
    auto afterWrite =
        SourceRefAnalysis::getDependencyState(analysis.getSolver(), reads.back().getResult());
    EXPECT_EQ(afterWrite.foldToScalar(), SourceRefSet({zero0}));
  };
  runCase(CopyCase::Complete);
  runCase(CopyCase::Partial);
  runCase(CopyCase::UnresolvedField);
  runCase(CopyCase::ConditionWrite);
  runCase(CopyCase::BodyInsert);
}

TEST_F(SourceRefTests, SourceRefSetHandlesConstantRefs) {
  static constexpr auto source = R"mlir(
module attributes {llzk.lang} {
  struct.def @ConstantRef {
    function.def @compute() -> !struct.type<@ConstantRef> {
      %self = struct.new : !struct.type<@ConstantRef>
      function.return %self : !struct.type<@ConstantRef>
    }

    function.def @constrain(%self: !struct.type<@ConstantRef>) {
      %zero = felt.const 0
      function.return
    }
  }
}
)mlir";

  auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  ASSERT_TRUE(mod);
  felt::FeltConstantOp constant;
  mod->walk([&](felt::FeltConstantOp op) { constant = op; });
  ASSERT_TRUE(constant);

  SourceRefSet refs {SourceRef(constant)};
  EXPECT_TRUE(refs.contains(SourceRef(constant)));
}
