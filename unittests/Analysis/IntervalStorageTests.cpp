//===-- IntervalStorageTests.cpp - Interval storage regressions -*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "../LLZKTestBase.h"
#include "../LLZKTestUtils.h"

#include "llzk/Analysis/AnalysisUtil.h"
#include "llzk/Analysis/IntervalAnalysis.h"
#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Bool/IR/Ops.h"
#include "llzk/Dialect/Felt/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Ops.h"
#include "llzk/Dialect/Struct/IR/Ops.h"
#include "llzk/Util/Compare.h"
#include "llzk/Util/StreamHelper.h"

#include <mlir/Analysis/DataFlowFramework.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/ControlFlow/IR/ControlFlowOps.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>

#include <llvm/ADT/STLFunctionalExtras.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <functional>
#include <gtest/gtest.h>
#include <string>
#include <tuple>
#include <utility>

using namespace mlir;
using namespace llzk;

namespace {

/// Observe real solver visits without changing their order, operands, or results.
class ObservedIntervalAnalysis : public IntervalDataFlowAnalysis {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ObservedIntervalAnalysis)

  /// Attach an observer to the production transfer function.
  ObservedIntervalAnalysis(
      DataFlowSolver &dataflowSolver, llvm::SMTSolverRef smt, const Field &prime,
      std::function<void(Operation *, ArrayRef<IntervalAnalysisLattice *>)> observer
  )
      : IntervalDataFlowAnalysis(dataflowSolver, std::move(smt), prime, false, true),
        observe(std::move(observer)) {}

  /// Record the result of each normal visit without changing solver scheduling.
  LogicalResult visitOperation(
      Operation *op, ArrayRef<const IntervalAnalysisLattice *> operands,
      ArrayRef<IntervalAnalysisLattice *> results
  ) override {
    auto status = IntervalDataFlowAnalysis::visitOperation(op, operands, results);
    observe(op, results);
    return status;
  }

private:
  std::function<void(Operation *, ArrayRef<IntervalAnalysisLattice *>)> observe;
};

/// Exercise stored intervals and symbolic identities through the public analysis API.
class IntervalStorageTests : public LLZKTest {
protected:
  const Field &field = Field::getField("babybear");

  OwningOpRef<ModuleOp> parseModule(llvm::StringRef source) {
    return parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
  }

  /// Check asserted inequality or conflicting constants on the two returned reads.
  void checkReadConstraints(std::string source, bool constants, bool shouldAlias) {
    SCOPED_TRACE(constants ? "conflicting constants" : "inequality");
    source.replace(
        source.find("// CONSTRAINTS"), StringRef("// CONSTRAINTS").size(),
        constants ? R"mlir(
    %leftCheck = bool.cmp eq(%left, %seven)
    bool.assert %leftCheck
    %rightCheck = bool.cmp eq(%right, %nine)
    bool.assert %rightCheck
)mlir"
                  : R"mlir(
    %different = bool.cmp ne(%left, %right)
    bool.assert %different
)mlir"
    );
    auto mod = parseModule(source);
    ASSERT_TRUE(mod);
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    for (auto comparison : fn.getOps<boolean::CmpOp>()) {
      const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(comparison.getResult());
      ASSERT_NE(lattice, nullptr);
      ASSERT_FALSE(lattice->getConstraints().empty());
      for (const ExpressionValue &constraint : lattice->getConstraints()) {
        smt->addConstraint(constraint.getExpr());
      }
    }
    if (constants) {
      for (auto [i, value] : llvm::enumerate(fn.getBody().front().getTerminator()->getOperands())) {
        const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
        ASSERT_NE(lattice, nullptr);
        auto expected = shouldAlias ? Interval::Empty(field)
                                    : Interval::Degenerate(field, field.felt(i == 0 ? 7 : 9));
        EXPECT_EQ(lattice->getValue().getScalarValue().getInterval(), expected);
      }
    }
    EXPECT_EQ(smt->check(), std::optional<bool>(!shouldAlias));
  }

  /// Check definite and optional writes through arrays yielded by live conditional branches.
  void checkConditionalArrayMutation(
      StringRef mutation, int64_t replacement, StringRef observed = "%selected"
  );

  /// Complete references, then initialize interval analysis normally through the solver.
  void
  run(ModuleOp mod,
      const std::function<void(IntervalDataFlowAnalysis &, DataFlowSolver &)> &check) {
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    ASSERT_TRUE(succeeded(solver.initializeAndRun(mod)));
    auto *analysis = solver.load<IntervalDataFlowAnalysis>(smt, field, false, true);
    ASSERT_TRUE(succeeded(solver.initializeAndRun(mod, [&](DataFlowAnalysis &candidate) {
      return &candidate == analysis;
    })));
    check(*analysis, solver);
  }

  /// Run the production analysis initialization sequence and observe transfers after they finish.
  void runObserved(
      ModuleOp mod,
      llvm::function_ref<void(Operation *, IntervalDataFlowAnalysis &, DataFlowSolver &)> observe,
      llvm::function_ref<void(IntervalDataFlowAnalysis &, DataFlowSolver &)> check,
      const std::function<void(DataFlowSolver &)> &seedReferences = {}
  ) {
    ASSERT_TRUE(succeeded(verify(mod)));
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    ASSERT_TRUE(succeeded(llzk::dataflow::loadAndRunRequiredAnalyses(solver, mod)));
    if (seedReferences) {
      seedReferences(solver);
    } else {
      solver.load<SourceRefAnalysis>();
    }
    ObservedIntervalAnalysis *analysis = nullptr;
    analysis = solver.load<ObservedIntervalAnalysis>(
        smt, field,
        [&](Operation *op, ArrayRef<IntervalAnalysisLattice *>) { observe(op, *analysis, solver); }
    );
    ASSERT_TRUE(succeeded(solver.initializeAndRun(mod)));
    check(*analysis, solver);
  }

  /// Check the consumers' first pass and their settled bounds. For the delayed case, list
  /// the consumer block before its dominating producer so the solver discovers its value later.
  void runWithProducerOrder(
      ModuleOp mod, Operation *producer, bool delayProducer,
      llvm::function_ref<void(IntervalDataFlowAnalysis &, DataFlowSolver &)> checkFirstPass,
      llvm::function_ref<void(IntervalDataFlowAnalysis &, DataFlowSolver &)> checkFinal
  ) {
    Block *entry = producer->getBlock();
    Operation *endOfConsumers = entry->getTerminator();
    if (delayProducer) {
      ctx.getOrLoadDialect<cf::ControlFlowDialect>();
      Block *producerBlock = entry->splitBlock(producer);
      Block *consumers = producerBlock->splitBlock(producer->getNextNode());
      consumers->moveBefore(producerBlock);
      OpBuilder builder(mod.getContext());
      builder.setInsertionPointToEnd(entry);
      cf::BranchOp::create(builder, producer->getLoc(), producerBlock);
      builder.setInsertionPointToEnd(producerBlock);
      cf::BranchOp::create(builder, producer->getLoc(), consumers);
    }

    bool sawProducer = false;
    bool checkedFirstPass = false;
    runObserved(
        mod, [&](Operation *op, IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
      if (producer->isAncestor(op)) {
        sawProducer = true;
      }
      if (op == endOfConsumers && !checkedFirstPass) {
        checkedFirstPass = true;
        EXPECT_EQ(sawProducer, !delayProducer);
        checkFirstPass(analysis, solver);
      }
    }, checkFinal
    );
    EXPECT_TRUE(checkedFirstPass);
    EXPECT_TRUE(sawProducer);
  }

  /// Check a scalar result after the solver has propagated storage changes to its users.
  void expectValue(
      DataFlowSolver &solver, Value value, const UnreducedInterval &expected,
      bool checkUnreduced = true
  ) {
    const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
    ASSERT_NE(lattice, nullptr);
    const auto &actual = lattice->getValue().getScalarValue();
    auto reduced = expected.reduce(field);
    EXPECT_TRUE(checkCond(reduced, actual.getInterval(), reduced == actual.getInterval()));
    if (checkUnreduced) {
      EXPECT_EQ(actual.getOptionalUnreducedInterval(), expected);
    }
  }

  /// Check both reduced and unreduced storage bounds without relying on aggregate SSA lattices.
  void
  expectStored(IntervalDataFlowAnalysis &analysis, const SourceRef &ref, const Interval &expected) {
    auto it = analysis.getWriteResults().find(ref);
    ASSERT_NE(it, analysis.getWriteResults().end()) << debug::toStringOne(ref);
    const auto &actual = it->second.getInterval();
    EXPECT_TRUE(checkCond(expected, actual, expected == actual));
    EXPECT_EQ(it->second.getOptionalUnreducedInterval(), expected.firstUnreduced());
  }
};

// A formula added independently stays in the lattice after an assertion stops using it.
TEST_F(IntervalStorageTests, RefreshingAssertedConditionPreservesExplicitConstraints) {
  Block block;
  auto condition = block.addArgument(IntegerType::get(&ctx, 1), UnknownLoc::get(&ctx));
  DataFlowSolver solver;
  auto *lattice = solver.getOrCreateState<IntervalAnalysisLattice>(condition);
  auto smt = llvm::CreateZ3Solver();
  auto makeFormula = [&](const char *name) {
    return ExpressionValue(smt->mkSymbol(name, smt->getBoolSort()), Interval::Boolean(field));
  };
  auto first = makeFormula("first"), second = makeFormula("second"), third = makeFormula("third");
  EXPECT_EQ(lattice->addSolverConstraint(first), ChangeResult::Change);
  lattice->setAssertedCondition(first);
  lattice->setAssertedCondition(second);
  EXPECT_EQ(lattice->addSolverConstraint(second), ChangeResult::NoChange);
  lattice->setAssertedCondition(third);
  lattice->setAssertedCondition(first);
  const auto &constraints = lattice->getConstraints();
  EXPECT_EQ(constraints.size(), 2U);
  EXPECT_TRUE(constraints.contains(first));
  EXPECT_TRUE(constraints.contains(second));
}

// The consumer block is listed first, so its assertion initially sees a provisional symbol.
TEST_F(IntervalStorageTests, UnguardedAssertionKeepsOnlyResolvedComparison) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  auto mod = parseModule(R"mlir(
module attributes {llzk.lang} {
  function.def @test(%lhs: !felt.type, %rhs: !felt.type) {
    cf.br ^producer
  ^consumer:
    bool.assert %equal
    function.return
  ^producer:
    %equal = bool.cmp eq(%lhs, %rhs)
    cf.br ^consumer
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto condition = (*fn.getOps<boolean::AssertOp>().begin()).getCondition();
  run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
    const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(condition);
    ASSERT_NE(lattice, nullptr);
    const auto &constraints = lattice->getConstraints();
    ASSERT_EQ(constraints.size(), 1U);
    const auto *formula = constraints.front().getExpr();
    const auto *resolved = lattice->getValue().getScalarValue().getExpr();
    ASSERT_NE(formula, nullptr);
    ASSERT_NE(resolved, nullptr);
    EXPECT_NE(*formula, *analysis.getOrCreateSymbol(condition));
    EXPECT_EQ(*formula, *resolved);
  });
}

// A later exact write preserves earlier read identities; an intervening write can separate them.
TEST_F(IntervalStorageTests, ConcreteReadsBeforeLaterExactWrite) {
  auto mod = parseModule(R"mlir(
!A = !array.type<2 x !felt.type>
!P = !pod.type<[@value: !felt.type]>
module attributes {llzk.lang} {
  function.def @test(%array: !A, %pod: !P, %input: !felt.type, %cond: i1) -> (!felt.type, !felt.type, !felt.type, !felt.type, !felt.type) {
    %zero = arith.constant 0 : index
    %a = array.read %array[%zero] : !A, !felt.type
    %b = array.read %array[%zero] : !A, !felt.type
    array.write %array[%zero] = %input : !A, !felt.type
    %p = pod.read %pod[@value] : !P, !felt.type
    %q = pod.read %pod[@value] : !P, !felt.type
    scf.if %cond {
      pod.write %pod[@value] = %input : !P, !felt.type
    }
    %r = pod.read %pod[@value] : !P, !felt.type
    pod.write %pod[@value] = %input : !P, !felt.type
    function.return %a, %b, %p, %q, %r : !felt.type, !felt.type, !felt.type, !felt.type, !felt.type
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto smt = llvm::CreateZ3Solver();
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  solver.load<IntervalDataFlowAnalysis>(smt, field, false, true);
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  SmallVector<llvm::SMTExprRef> expressions;
  for (Value value : fn.getBody().front().getTerminator()->getOperands()) {
    const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
    ASSERT_NE(lattice, nullptr);
    const auto *expr = lattice->getValue().getScalarValue().getExpr();
    ASSERT_NE(expr, nullptr);
    expressions.push_back(expr);
  }
  EXPECT_TRUE(*expressions[0] == *expressions[1]);
  EXPECT_TRUE(*expressions[2] == *expressions[3]);
  smt->addConstraint(smt->mkNot(smt->mkEqual(expressions[3], expressions[4])));
  EXPECT_EQ(smt->check(), std::optional<bool>(true));
}

// Repeated concrete reads share storage identity even before a value has been written.
TEST_F(IntervalStorageTests, UnwrittenConcreteReadsShareStorageSymbols) {
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type, @other: !felt.type]>
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<2 x !felt.type>, %pod: !P, %input: !felt.type) -> (!felt.type, !felt.type, !felt.type, !felt.type, !felt.type, !felt.type, !felt.type) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %left = array.read %array[%zero] : !array.type<2 x !felt.type>, !felt.type
    %right = array.read %array[%zero] : !array.type<2 x !felt.type>, !felt.type
    %other = array.read %array[%one] : !array.type<2 x !felt.type>, !felt.type
    %podLeft = pod.read %pod[@value] : !P, !felt.type
    %podRight = pod.read %pod[@value] : !P, !felt.type
    %podOther = pod.read %pod[@other] : !P, !felt.type
    function.return %left, %right, %other, %podLeft, %podRight, %podOther, %input : !felt.type, !felt.type, !felt.type, !felt.type, !felt.type, !felt.type, !felt.type
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto smt = llvm::CreateZ3Solver();
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  auto *analysis = solver.load<IntervalDataFlowAnalysis>(smt, field, false, true);
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  SmallVector<llvm::SMTExprRef> expressions;
  for (Value value : fn.getBody().front().getTerminator()->getOperands()) {
    const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
    ASSERT_NE(lattice, nullptr);
    const auto &stored = lattice->getValue().getScalarValue();
    EXPECT_EQ(stored.getInterval(), Interval::Entire(field));
    EXPECT_EQ(stored.getOptionalUnreducedInterval(), Interval::Entire(field).firstUnreduced());
    ASSERT_NE(stored.getExpr(), nullptr);
    expressions.push_back(stored.getExpr());
  }
  for (unsigned first : {0U, 3U}) {
    EXPECT_TRUE(*expressions[first] == *expressions[first + 1]);
    EXPECT_FALSE(*expressions[first] == *expressions[first + 2]);
  }
  EXPECT_EQ(expressions.back(), analysis->getOrCreateSymbol(fn.getArgument(2)));
  smt->addConstraint(smt->mkOr(
      smt->mkNot(smt->mkEqual(expressions[0], expressions[1])),
      smt->mkNot(smt->mkEqual(expressions[3], expressions[4]))
  ));
  EXPECT_EQ(smt->check(), std::optional<bool>(false));
}

// Sibling branches observe the same unwritten member of an argument or a local allocation.
TEST_F(IntervalStorageTests, UnwrittenMemberReadsInSiblingBranchesShareStorageSymbol) {
  for (bool barrier : {false, true}) {
    SCOPED_TRACE(barrier);
    auto mod = parseModule(R"mlir(
module attributes {llzk.lang} {
  function.def @opaque(%cell: !struct.type<@Cell>) { function.return }
  struct.def @Cell {
    struct.member @x : !felt.type
    struct.member @other : !felt.type
    function.def @compute(%cond: i1, %input: !felt.type) -> !struct.type<@Cell> {
      %self = struct.new : !struct.type<@Cell>
      %v = scf.if %cond -> (!felt.type) {
        struct.writem %self[@other] = %input : !struct.type<@Cell>, !felt.type
        %x = struct.readm %self[@x] : !struct.type<@Cell>, !felt.type
        scf.yield %x : !felt.type
      } else {
        %x = struct.readm %self[@x] : !struct.type<@Cell>, !felt.type
        scf.yield %x : !felt.type
      }
      function.return %self : !struct.type<@Cell>
    }
    function.def @constrain(%self: !struct.type<@Cell>, %cond: i1, %input: !felt.type) {
      %v = scf.if %cond -> (!felt.type) {
        function.call @opaque(%self) : (!struct.type<@Cell>) -> ()
        %x = struct.readm %self[@x] : !struct.type<@Cell>, !felt.type
        scf.yield %x : !felt.type
      } else {
        %x = struct.readm %self[@x] : !struct.type<@Cell>, !felt.type
        scf.yield %x : !felt.type
      }
      function.return
    }
  }
}
)mlir");
    ASSERT_TRUE(mod);
    if (barrier) {
      mod->walk([](component::MemberWriteOp write) { write.setMemberName("x"); });
    } else {
      mod->walk([](function::CallOp call) { call.erase(); });
    }
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    auto *analysis = solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    mod->walk([&](scf::IfOp branch) {
      SmallVector<llvm::SMTExprRef> expressions;
      for (Region &arm : branch->getRegions()) {
        auto read = *arm.front().getOps<component::MemberReadOp>().begin();
        const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(read.getResult());
        ASSERT_NE(lattice, nullptr);
        const auto *expr = lattice->getValue().getScalarValue().getExpr();
        ASSERT_NE(expr, nullptr);
        if (!barrier) {
          const auto *refs = solver.lookupState<SourceRefLattice>(read.getResult());
          ASSERT_TRUE(refs && refs->getValue().isSingleValue());
          EXPECT_EQ(expr, analysis->getOrCreateSymbol(refs->getValue().getSingleValue()));
        }
        expressions.push_back(expr);
      }
      smt->push();
      smt->addConstraint(smt->mkNot(smt->mkEqual(expressions.front(), expressions.back())));
      EXPECT_EQ(smt->check(), std::optional<bool>(barrier));
      smt->pop();
    });
  }
}

// Exclusive assertions constrain one shared member only on their own arm. An optional
// inverse writes an unguarded solver formula, so its operand still needs separate symbols.
TEST_F(IntervalStorageTests, ConditionalMemberConstraintsRespectWhichArmExecutes) {
  auto mod = parseModule(R"mlir(
module attributes {llzk.lang} {
  struct.def @Cell {
    struct.member @x : !felt.type
    struct.member @y : !felt.type
    function.def @compute(%cond: i1) -> !struct.type<@Cell> {
      %self = struct.new : !struct.type<@Cell>
      function.return %self : !struct.type<@Cell>
    }
    function.def @constrain(%self: !struct.type<@Cell>, %cond: i1) attributes {function.allow_non_native_field_ops} {
      scf.if %cond {
        %x = struct.readm %self[@x] : !struct.type<@Cell>, !felt.type
        %seven = felt.const 7
        %check = bool.cmp eq(%x, %seven)
        bool.assert %check
        %y = struct.readm %self[@y] : !struct.type<@Cell>, !felt.type
        %inv = felt.inv %y
      } else {
        %x = struct.readm %self[@x] : !struct.type<@Cell>, !felt.type
        %nine = felt.const 9
        %check = bool.cmp eq(%x, %nine)
        bool.assert %check
        %y = struct.readm %self[@y] : !struct.type<@Cell>, !felt.type
      }
      function.return
    }
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto smt = llvm::CreateZ3Solver();
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  auto *analysis = solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
  auto fn = mod->lookupSymbol<component::StructDefOp>("Cell").getConstrainFuncOp();
  SmallVector<llvm::SMTExprRef> x, y;
  fn.walk([&](component::MemberReadOp read) {
    const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(read.getResult());
    ASSERT_TRUE(lattice && lattice->getValue().getScalarValue().getExpr());
    (read.getMemberName() == "x" ? x : y).push_back(lattice->getValue().getScalarValue().getExpr());
  });
  ASSERT_EQ(x.size(), 2U);
  ASSERT_EQ(y.size(), 2U);
  EXPECT_EQ(x.front(), x.back());
  EXPECT_NE(y.front(), y.back());
  fn.walk([&](boolean::CmpOp comparison) {
    const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(comparison.getResult());
    ASSERT_TRUE(lattice && !lattice->getConstraints().empty());
    for (const auto &constraint : lattice->getConstraints()) {
      smt->addConstraint(constraint.getExpr());
    }
  });
  const auto *cond = analysis->getOrCreateSymbol(fn.getArgument(1));
  auto equals = [&](llvm::SMTExprRef expr, int value) {
    return smt->mkEqual(expr, smt->mkBitvector(llvm::APSInt::get(value), field.bitWidth()));
  };
  for (bool thenArm : {false, true}) {
    smt->push();
    smt->addConstraint(thenArm ? cond : smt->mkNot(cond));
    // The other arm's inverse does not prevent y from being zero on the else arm.
    smt->addConstraint(equals(y.back(), 0));
    EXPECT_EQ(smt->check(), std::optional<bool>(true));
    smt->addConstraint(equals(x.front(), thenArm ? 9 : 7));
    EXPECT_EQ(smt->check(), std::optional<bool>(false));
    smt->pop();
  }
}

// A concrete location retains its value only along paths without an overlapping write.
TEST_F(IntervalStorageTests, ConcreteReadSymbolsRespectWriteBarriers) {
  for (unsigned write : {0U, 1U, 2U, 3U}) {
    SCOPED_TRACE(write); // No write, disjoint element, ranged write, conditional ranged write.
    auto mod = parseModule(R"mlir(
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<2 x !felt.type>, %i: index, %input: !felt.type, %condition: i1) -> (!felt.type, !felt.type, !felt.type) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %before = array.read %array[%zero] : !array.type<2 x !felt.type>, !felt.type
    scf.if %condition {
      array.write %array[%i] = %input : !array.type<2 x !felt.type>, !felt.type
    }
    %otherZero = arith.constant 0 : index
    %after = array.read %array[%otherZero] : !array.type<2 x !felt.type>, !felt.type
    %again = array.read %array[%zero] : !array.type<2 x !felt.type>, !felt.type
    function.return %before, %after, %again : !felt.type, !felt.type, !felt.type
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto conditional = *fn.getOps<scf::IfOp>().begin();
    auto store = *conditional.thenBlock()->getOps<array::WriteArrayOp>().begin();
    if (write < 3) {
      if (write != 0) {
        store->moveBefore(conditional);
        if (write == 1) {
          auto indices = llvm::to_vector(fn.getOps<arith::ConstantIndexOp>());
          store->setOperand(1, indices[1].getResult());
        }
      }
      conditional.erase();
    }
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    solver.load<IntervalDataFlowAnalysis>(smt, field, false, true);
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    SmallVector<llvm::SMTExprRef> expressions;
    for (Value value : fn.getBody().front().getTerminator()->getOperands()) {
      const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
      ASSERT_NE(lattice, nullptr);
      const auto &stored = lattice->getValue().getScalarValue();
      EXPECT_EQ(stored.getInterval(), Interval::Entire(field));
      EXPECT_EQ(stored.getOptionalUnreducedInterval(), Interval::Entire(field).firstUnreduced());
      ASSERT_NE(stored.getExpr(), nullptr);
      expressions.push_back(stored.getExpr());
    }
    EXPECT_EQ(*expressions[0] == *expressions[1], write < 2);
    EXPECT_TRUE(*expressions[1] == *expressions[2]);
    smt->addConstraint(smt->mkNot(smt->mkEqual(expressions[0], expressions[1])));
    EXPECT_EQ(smt->check(), std::optional<bool>(write >= 2));
  }
}

// Copied unknown fields retain read barriers when their containing aggregate is replaced.
TEST_F(IntervalStorageTests, CopiedConcreteReadsRespectWriteBarriers) {
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type, @other: !felt.type]>
!W = !pod.type<[@child: !P]>
module attributes {llzk.lang} {
  function.def @test(%parent: !W, %input: !felt.type, %condition: i1) -> (!felt.type, !felt.type, !felt.type, !felt.type) {
    %first = pod.read %parent[@child] : !W, !P
    %before = pod.read %first[@value] : !P, !felt.type
    scf.if %condition {
      %replacement = pod.new { @value = %input, @other = %input } : !P
      pod.write %parent[@child] = %replacement : !W, !P
    }
    %second = pod.read %parent[@child] : !W, !P
    %after = pod.read %second[@value] : !P, !felt.type
    %third = pod.read %parent[@child] : !W, !P
    %again = pod.read %third[@value] : !P, !felt.type
    %other = pod.read %third[@other] : !P, !felt.type
    function.return %before, %after, %again, %other : !felt.type, !felt.type, !felt.type, !felt.type
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto smt = llvm::CreateZ3Solver();
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  solver.load<IntervalDataFlowAnalysis>(smt, field, false, true);
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  SmallVector<llvm::SMTExprRef> expressions;
  for (Value value : fn.getBody().front().getTerminator()->getOperands()) {
    const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
    ASSERT_NE(lattice, nullptr);
    const auto &stored = lattice->getValue().getScalarValue();
    EXPECT_EQ(stored.getInterval(), Interval::Entire(field));
    ASSERT_NE(stored.getExpr(), nullptr);
    expressions.push_back(stored.getExpr());
  }
  EXPECT_FALSE(*expressions[0] == *expressions[1]);
  EXPECT_TRUE(*expressions[1] == *expressions[2]);
  EXPECT_FALSE(*expressions[2] == *expressions[3]);
  smt->addConstraint(smt->mkNot(smt->mkEqual(expressions[0], expressions[1])));
  EXPECT_EQ(smt->check(), std::optional<bool>(true));
}

// POD fields also need separate identities across a conditional overwrite of that field.
TEST_F(IntervalStorageTests, ConcretePodReadSymbolsRespectWriteBarriers) {
  for (bool sameField : {false, true}) {
    SCOPED_TRACE(sameField ? "same field" : "disjoint field");
    auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type, @other: !felt.type]>
module attributes {llzk.lang} {
  function.def @test(%pod: !P, %input: !felt.type, %condition: i1) -> (!felt.type, !felt.type) {
    %before = pod.read %pod[@value] : !P, !felt.type
    scf.if %condition {
      pod.write %pod[@value] = %input : !P, !felt.type
    }
    %after = pod.read %pod[@value] : !P, !felt.type
    function.return %before, %after : !felt.type, !felt.type
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    if (!sameField) {
      fn.walk([&](pod::WritePodOp write) { write.setRecordName("other"); });
    }
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    solver.load<IntervalDataFlowAnalysis>(smt, field, false, true);
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    SmallVector<llvm::SMTExprRef> expressions;
    for (Value value : fn.getBody().front().getTerminator()->getOperands()) {
      const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
      ASSERT_NE(lattice, nullptr);
      const auto &stored = lattice->getValue().getScalarValue();
      EXPECT_EQ(stored.getInterval(), Interval::Entire(field));
      EXPECT_EQ(stored.getOptionalUnreducedInterval(), Interval::Entire(field).firstUnreduced());
      ASSERT_NE(stored.getExpr(), nullptr);
      expressions.push_back(stored.getExpr());
    }
    EXPECT_EQ(*expressions[0] == *expressions[1], !sameField);
    smt->addConstraint(smt->mkNot(smt->mkEqual(expressions[0], expressions[1])));
    EXPECT_EQ(smt->check(), std::optional<bool>(sameField));
  }
}

// An overwrite of a nested POD snapshot leaves a sibling free to satisfy a different constraint.
TEST_F(IntervalStorageTests, NestedPodCopiesKeepFieldConstraintsIndependentAfterWrite) {
  checkReadConstraints(
      R"mlir(
!P = !pod.type<[@value: !felt.type]>
!Outer = !pod.type<[@child: !P]>
module attributes {llzk.lang} {
  function.def @test(%outer: !Outer) -> (!felt.type, !felt.type) {
    %seven = felt.const 7
    %nine = felt.const 9
    %p = pod.read %outer[@child] : !Outer, !P
    %q = pod.read %outer[@child] : !Outer, !P
    pod.write %p[@value] = %seven : !P, !felt.type
    %left = pod.read %p[@value] : !P, !felt.type
    %right = pod.read %q[@value] : !P, !felt.type
    // CONSTRAINTS
    function.return %left, %right : !felt.type, !felt.type
  }
}
)mlir",
      /*constants=*/true, /*shouldAlias=*/false
  );
}

// A POD read returns a mutable copy. An overwrite can distinguish its field from a sibling copy.
TEST_F(IntervalStorageTests, EquivalentPodCopiesRespectFieldWrites) {
  auto check = [&](StringRef write, bool fresh) {
    SCOPED_TRACE(fresh ? "local array" : "argument array");
    SCOPED_TRACE(write.str());
    auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type, @other: !felt.type]>
module attributes {llzk.lang} {
  function.def @test(%pods: !array.type<2 x !P>, %cond: i1) -> (!felt.type, !felt.type) {
    %local = array.new : !array.type<2 x !P>
    %index = arith.constant 0 : index
    %seven = felt.const 7
    %p = array.read %pods[%index] : !array.type<2 x !P>, !P
    %q = array.read %pods[%index] : !array.type<2 x !P>, !P
    scf.if %cond {
      pod.write %p[@value] = %seven : !P, !felt.type
    }
    %left = pod.read %p[@value] : !P, !felt.type
    %right = pod.read %q[@value] : !P, !felt.type
    function.return %left, %right : !felt.type, !felt.type
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    if (fresh) {
      auto local = *fn.getOps<array::CreateArrayOp>().begin();
      fn.getArgument(0).replaceAllUsesWith(local.getResult());
    }
    auto branch = *fn.getOps<scf::IfOp>().begin();
    auto store = *branch.thenBlock()->getOps<pod::WritePodOp>().begin();
    if (write != "conditional") {
      if (write != "none") {
        store->moveBefore(branch);
        store.setRecordName(write);
      }
      branch.erase();
    }
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    auto returned = fn.getBody().front().getTerminator()->getOperands();
    const auto *left = solver.lookupState<IntervalAnalysisLattice>(returned[0]);
    const auto *right = solver.lookupState<IntervalAnalysisLattice>(returned[1]);
    ASSERT_NE(left, nullptr);
    ASSERT_NE(right, nullptr);
    const auto &written = left->getValue().getScalarValue();
    const auto &sibling = right->getValue().getScalarValue();
    EXPECT_EQ(
        written.getInterval(),
        write == "value" ? Interval::Degenerate(field, field.felt(7)) : Interval::Entire(field)
    );
    EXPECT_EQ(sibling.getInterval(), Interval::Entire(field));
    smt->addConstraint(smt->mkNot(smt->mkEqual(written.getExpr(), sibling.getExpr())));
    EXPECT_EQ(smt->check(), std::optional<bool>(write == "value" || write == "conditional"));
  };
  for (StringRef write : {"none", "other", "value", "conditional"}) {
    check(write, false);
    check(write, true);
  }
}

// Revisiting a conditional write must update the asserted field expression of its POD copy.
TEST_F(IntervalStorageTests, ConditionalNestedPodWriteRefreshesAssertedConstraints) {
  checkReadConstraints(
      R"mlir(
!P = !pod.type<[@value: !felt.type]>
!Outer = !pod.type<[@child: !P]>
module attributes {llzk.lang} {
  function.def @test(%outer: !Outer, %cond: i1) -> (!felt.type, !felt.type) {
    %seven = felt.const 7
    %nine = felt.const 9
    %p = pod.read %outer[@child] : !Outer, !P
    %q = pod.read %outer[@child] : !Outer, !P
    scf.if %cond {
      pod.write %p[@value] = %seven : !P, !felt.type
    }
    %left = pod.read %p[@value] : !P, !felt.type
    %right = pod.read %q[@value] : !P, !felt.type
    // CONSTRAINTS
    function.return %left, %right : !felt.type, !felt.type
  }
}
)mlir",
      /*constants=*/true, /*shouldAlias=*/false
  );
}

// Writes to the same field of sibling POD copies each reach only their own copy.
TEST_F(IntervalStorageTests, SiblingPodCopiesRetainIndependentWrites) {
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
!A = !array.type<2 x !P>
module attributes {llzk.lang} {
  function.def @test(%pods: !A) -> (!felt.type, !felt.type) {
    %zero = arith.constant 0 : index
    %p = array.read %pods[%zero] : !A, !P
    %q = array.read %pods[%zero] : !A, !P
    %seven = felt.const 7
    %nine = felt.const 9
    pod.write %p[@value] = %seven : !P, !felt.type
    pod.write %q[@value] = %nine : !P, !felt.type
    %left = pod.read %p[@value] : !P, !felt.type
    %right = pod.read %q[@value] : !P, !felt.type
    function.return %left, %right : !felt.type, !felt.type
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto values = fn.getBody().front().getTerminator()->getOperands();
  run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    expectValue(solver, values[0], UnreducedInterval(7, 7));
    expectValue(solver, values[1], UnreducedInterval(9, 9));
  });
}

// A runtime index selects the initial POD contents. Each copy owns subsequent field writes.
TEST_F(IntervalStorageTests, RuntimeIndexPodCopyObservesItsOwnOverwrite) {
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
!A = !array.type<2 x !P>
module attributes {llzk.lang} {
  function.def @test(%i: index) -> (!felt.type, !felt.type, !felt.type) {
    %three = felt.const 3
    %nine = felt.const 9
    %initial = pod.new { @value = %three } : !P
    %array = array.new %initial, %initial : !A
    %p = array.read %array[%i] : !A, !P
    %q = array.read %array[%i] : !A, !P
    %before = pod.read %q[@value] : !P, !felt.type
    pod.write %q[@value] = %nine : !P, !felt.type
    %after = pod.read %q[@value] : !P, !felt.type
    %sibling = pod.read %p[@value] : !P, !felt.type
    function.return %before, %after, %sibling : !felt.type, !felt.type, !felt.type
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto values = fn.getBody().front().getTerminator()->getOperands();
  run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    expectValue(solver, values[0], UnreducedInterval(3, 3));
    expectValue(solver, values[1], UnreducedInterval(9, 9));
    expectValue(solver, values[2], UnreducedInterval(3, 3));
  });
}

// A single-block execute_region completes its write before a following field read.
TEST_F(IntervalStorageTests, PodCopyObservesExecuteRegionOverwrite) {
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
!A = !array.type<1 x !P>
module attributes {llzk.lang} {
  function.def @test(%cond: i1) -> (!felt.type, !felt.type, !felt.type) {
    %zero = arith.constant 0 : index
    %three = felt.const 3
    %seven = felt.const 7
    %nine = felt.const 9
    %initial = pod.new { @value = %three } : !P
    %array = array.new %initial : !A
    %copy = array.read %array[%zero] : !A, !P
    %before = pod.read %copy[@value] : !P, !felt.type
    scf.execute_region {
      pod.write %copy[@value] = %nine : !P, !felt.type
      scf.yield
    }
    %after = pod.read %copy[@value] : !P, !felt.type
    scf.if %cond {
      scf.execute_region {
        pod.write %copy[@value] = %seven : !P, !felt.type
        scf.yield
      }
    }
    %afterIf = pod.read %copy[@value] : !P, !felt.type
    function.return %before, %after, %afterIf : !felt.type, !felt.type, !felt.type
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto values = fn.getBody().front().getTerminator()->getOperands();
  run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    expectValue(solver, values[0], UnreducedInterval(3, 3));
    expectValue(solver, values[1], UnreducedInterval(9, 9));
    expectValue(solver, values[2], UnreducedInterval(7, 9));
  });
}

// Refining one concrete read must not constrain a different value read after a write.
TEST_F(IntervalStorageTests, ConcreteReadConstraintsRespectWriteBarriers) {
  for (bool overlappingWrite : {false, true}) {
    SCOPED_TRACE(overlappingWrite ? "overlapping write" : "disjoint write");
    std::string source = R"mlir(
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<2 x !felt.type>, %i: index, %input: !felt.type) -> (!felt.type, !felt.type) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seven = felt.const 7
    %nine = felt.const 9
    %before = array.read %array[%zero] : !array.type<2 x !felt.type>, !felt.type
    array.write %array[WRITE_INDEX] = %input : !array.type<2 x !felt.type>, !felt.type
    %after = array.read %array[%zero] : !array.type<2 x !felt.type>, !felt.type
    %left = bool.cmp eq(%before, %seven)
    bool.assert %left
    %right = bool.cmp eq(%after, %nine)
    bool.assert %right
    function.return %before, %after : !felt.type, !felt.type
  }
}
)mlir";
    source.replace(
        source.find("WRITE_INDEX"), StringRef("WRITE_INDEX").size(),
        overlappingWrite ? "%i" : "%one"
    );
    auto mod = parseModule(source);
    ASSERT_TRUE(mod);
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    for (auto [i, value] : llvm::enumerate(fn.getBody().front().getTerminator()->getOperands())) {
      const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
      ASSERT_NE(lattice, nullptr);
      auto expected = overlappingWrite ? Interval::Degenerate(field, field.felt(i == 0 ? 7 : 9))
                                       : Interval::Empty(field);
      EXPECT_EQ(lattice->getValue().getScalarValue().getInterval(), expected);
    }
    for (auto comparison : fn.getOps<boolean::CmpOp>()) {
      const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(comparison.getResult());
      ASSERT_NE(lattice, nullptr);
      for (const ExpressionValue &constraint : lattice->getConstraints()) {
        smt->addConstraint(constraint.getExpr());
      }
    }
    EXPECT_EQ(smt->check(), std::optional<bool>(overlappingWrite));
  }
}

// A ranged write does not make independent selections equal to its stored expression.
TEST_F(IntervalStorageTests, RangedReadsKeepIndependentSymbols) {
  for (bool storedRange : {false, true}) {
    SCOPED_TRACE(storedRange ? "ranged writes" : "unwritten ranges");
    std::string source = R"mlir(
!P = !pod.type<[@value: !felt.type]>
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<2 x !felt.type>, %pods: !array.type<2 x !P>, %i: index, %j: index, %input: !felt.type) -> (!felt.type, !felt.type, !felt.type, !felt.type, !felt.type, !felt.type) {
    %zero = arith.constant 0 : index
    array.write %array[%zero] = %input : !array.type<2 x !felt.type>, !felt.type
    %leftPod = array.read %pods[%i] : !array.type<2 x !P>, !P
    %rightPod = array.read %pods[%j] : !array.type<2 x !P>, !P
    // WRITES
    %left = array.read %array[%i] : !array.type<2 x !felt.type>, !felt.type
    %right = array.read %array[%j] : !array.type<2 x !felt.type>, !felt.type
    %nestedLeft = pod.read %leftPod[@value] : !P, !felt.type
    %nestedRight = pod.read %rightPod[@value] : !P, !felt.type
    %exactLeft = array.read %array[%zero] : !array.type<2 x !felt.type>, !felt.type
    %exactRight = array.read %array[%zero] : !array.type<2 x !felt.type>, !felt.type
    function.return %left, %right, %nestedLeft, %nestedRight, %exactLeft, %exactRight : !felt.type, !felt.type, !felt.type, !felt.type, !felt.type, !felt.type
  }
}
)mlir";
    if (storedRange) {
      source.replace(
          source.find("// WRITES"), std::string("// WRITES").size(),
          "array.write %array[%i] = %input : !array.type<2 x !felt.type>, !felt.type\n"
          "    pod.write %leftPod[@value] = %input : !P, !felt.type"
      );
    }
    auto mod = parseModule(source);
    ASSERT_TRUE(mod);
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    auto *analysis = solver.load<IntervalDataFlowAnalysis>(smt, field, false, true);
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto returned = fn.getBody().front().getTerminator()->getOperands();
    SmallVector<llvm::SMTExprRef> expressions;
    for (Value value : returned) {
      const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
      ASSERT_NE(lattice, nullptr);
      const auto &stored = lattice->getValue().getScalarValue();
      EXPECT_EQ(stored.getInterval(), Interval::Entire(field));
      EXPECT_EQ(
          stored.getOptionalUnreducedInterval(), UnreducedInterval(field.zero(), field.maxVal())
      );
      expressions.push_back(stored.getExpr());
      ASSERT_NE(expressions.back(), nullptr);
    }
    for (unsigned first : {0U, 2U}) {
      EXPECT_FALSE(*expressions[first] == *expressions[first + 1]);
      // The direct write to leftPod's private field stores the input for every source index.
      Value expectedLeft = storedRange && first == 2 ? fn.getArgument(4) : returned[first];
      EXPECT_EQ(expressions[first], analysis->getOrCreateSymbol(expectedLeft));
      EXPECT_EQ(expressions[first + 1], analysis->getOrCreateSymbol(returned[first + 1]));
      smt->addConstraint(smt->mkEqual(
          expressions[first], smt->mkBitvector(toAPSInt(field.felt(7)), field.bitWidth())
      ));
      smt->addConstraint(smt->mkEqual(
          expressions[first + 1], smt->mkBitvector(toAPSInt(field.felt(9)), field.bitWidth())
      ));
    }
    EXPECT_EQ(smt->check(), std::optional<bool>(true));
    EXPECT_TRUE(*expressions[4] == *expressions[5]);
    EXPECT_EQ(expressions[4], analysis->getOrCreateSymbol(fn.getArgument(4)));
  }
}

// The same address does not imply the same value when a write separates the reads.
TEST_F(IntervalStorageTests, DynamicReadConstraintsDoNotCrossWrites) {
  auto mod = parseModule(R"mlir(
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<2 x !felt.type>, %i: index, %input: !felt.type) -> (!felt.type, !felt.type) {
    %seven = felt.const 7
    %nine = felt.const 9
    %left = array.read %array[%i] : !array.type<2 x !felt.type>, !felt.type
    array.write %array[%i] = %input : !array.type<2 x !felt.type>, !felt.type
    %right = array.read %array[%i] : !array.type<2 x !felt.type>, !felt.type
    %leftCheck = bool.cmp eq(%left, %seven)
    bool.assert %leftCheck
    %rightCheck = bool.cmp eq(%right, %nine)
    bool.assert %rightCheck
    function.return %left, %right : !felt.type, !felt.type
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto smt = llvm::CreateZ3Solver();
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  auto *analysis = solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  for (auto [i, value] : llvm::enumerate(fn.getBody().front().getTerminator()->getOperands())) {
    const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
    ASSERT_NE(lattice, nullptr);
    const auto &actual = lattice->getValue().getScalarValue();
    auto expected = Interval::Degenerate(field, field.felt(i == 0 ? 7 : 9));
    EXPECT_TRUE(checkCond(expected, actual.getInterval(), expected == actual.getInterval()));
    EXPECT_EQ(actual.getExpr(), analysis->getOrCreateSymbol(value));
  }
}

// Relational constraints need equal solver values for proven aliases, even with entire bounds.
TEST_F(IntervalStorageTests, ProvenRangedAliasesHaveEqualSolverValues) {
  for (bool memberReads : {false, true}) {
    SCOPED_TRACE(memberReads ? "component members" : "array elements");
    for (unsigned selection : {0U, 1U, 2U, 3U}) {
      // Same index, independent indices, intervening writes, or one repeated SSA value.
      SCOPED_TRACE(selection);
      std::string source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Cell {
    struct.member @value : !felt.type {llzk.pub}
    function.def @compute() -> !struct.type<@Cell> {
      %self = struct.new : !struct.type<@Cell>
      function.return %self : !struct.type<@Cell>
    }
    function.def @constrain(%self: !struct.type<@Cell>) {
      function.return
    }
  }
  function.def @test(%array: !array.type<2 x !felt.type>, %cells: !array.type<2 x !struct.type<@Cell>>, %i: index, %j: index, %input: !felt.type, %replacement: !struct.type<@Cell>) {
    %left = array.read %array[%i] : !array.type<2 x !felt.type>, !felt.type
    // ARRAY_WRITE
    %right = array.read %array[%j] : !array.type<2 x !felt.type>, !felt.type
    %leftCell = array.read %cells[%i] : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
    // COMPONENT_WRITE
    %rightCell = array.read %cells[%j] : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
    %leftMember = struct.readm %leftCell[@value] : !struct.type<@Cell>, !felt.type
    %rightMember = struct.readm %rightCell[@value] : !struct.type<@Cell>, !felt.type
    %different = bool.cmp ne(%left, %right)
    // Revisit both reads in opposite directions without changing their intervals.
    bool.assert %different
    bool.assert %different
    bool.assert %different
    function.return
  }
}
)mlir";
      if (selection == 2) {
        source.replace(
            source.find("// ARRAY_WRITE"), std::string("// ARRAY_WRITE").size(),
            "array.write %array[%i] = %input : !array.type<2 x !felt.type>, !felt.type"
        );
        source.replace(
            source.find("// COMPONENT_WRITE"), std::string("// COMPONENT_WRITE").size(),
            "array.write %cells[%i] = %replacement : !array.type<2 x !struct.type<@Cell>>, "
            "!struct.type<@Cell>"
        );
      }
      auto mod = parseModule(source);
      ASSERT_TRUE(mod);
      auto fn = *mod->getOps<function::FuncDefOp>().begin();
      if (selection != 1) {
        for (auto read : fn.getOps<array::ReadArrayOp>()) {
          read->setOperand(1, fn.getArgument(2));
        }
      }
      auto comparison = *fn.getOps<boolean::CmpOp>().begin();
      if (memberReads) {
        auto members = llvm::to_vector(fn.getOps<component::MemberReadOp>());
        comparison->setOperand(0, members[0]->getResult(0));
        comparison->setOperand(1, members[1]->getResult(0));
      }
      if (selection == 3) {
        comparison->setOperand(1, comparison.getLhs());
      }
      auto smt = llvm::CreateZ3Solver();
      DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
      llzk::dataflow::loadRequiredAnalyses(solver);
      solver.load<SourceRefAnalysis>();
      solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
      ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
      const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(comparison.getResult());
      ASSERT_NE(lattice, nullptr);
      ASSERT_FALSE(lattice->getConstraints().empty());
      if (selection == 0) {
        for (Value read : comparison->getOperands()) {
          const auto *readLattice = solver.lookupState<IntervalAnalysisLattice>(read);
          ASSERT_NE(readLattice, nullptr);
          EXPECT_EQ(
              readLattice->getValue().getScalarValue().getInterval(), Interval::Entire(field)
          );
        }
      }
      // Inspect before check(), which may simplify duplicate solver assertions.
      std::string assertions = buildStringViaPrint(*smt);
      EXPECT_EQ(StringRef(assertions).count("(assert "), selection == 0 ? 1U : 0U) << assertions;
      for (const ExpressionValue &constraint : lattice->getConstraints()) {
        smt->addConstraint(constraint.getExpr());
      }
      EXPECT_EQ(smt->check(), std::optional<bool>(selection == 1 || selection == 2));
    }
  }
}

// Repeated nested reads need only a spanning tree of solver equalities. A different
// table-offset operand selects an independent member even when the operation's attributes match.
TEST_F(IntervalStorageTests, UnrolledMemberReadsUseLinearSolverEqualities) {
  std::string source = R"mlir(
!C = !struct.type<@Cell>
!A = !array.type<2 x !C>
module attributes {llzk.lang} {
  struct.def @Cell {
    struct.member @value : !felt.type {column, llzk.pub}
    function.def @compute() -> !C {
      %self = struct.new : !C
      function.return %self : !C
    }
    function.def @constrain(%self: !C) {
      function.return
    }
  }
  function.def @test(%cells: !A, %i: index, %j: index) {
)mlir";
  llvm::raw_string_ostream os(source);
  constexpr unsigned repeats = 8;
  for (unsigned i = 0; i <= repeats; ++i) {
    os << "    %cell" << i << " = array.read %cells[%i] : !A, !C\n"
       << "    %v" << i << " = struct.readm %cell" << i << "[@value] {()[%"
       << (i == repeats ? "j" : "i") << "]} : !C, !felt.type "
       << "{tableOffset = affine_map<()[s0] -> (s0 - 1)>}\n"
       << "    %test" << i << " = bool.cmp eq(%v" << i << ", %v" << i << ")\n"
       << "    bool.assert %test" << i << "\n";
  }
  os << "    function.return\n  }\n}\n";
  auto mod = parseModule(source);
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto members = llvm::to_vector(fn.getOps<component::MemberReadOp>());
  auto smt = llvm::CreateZ3Solver();
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
  EXPECT_EQ(StringRef(buildStringViaPrint(*smt)).count("(assert "), repeats - 1);
  auto expr = [&](unsigned i) {
    return solver.lookupState<IntervalAnalysisLattice>(members[i].getResult())
        ->getValue()
        .getScalarValue()
        .getExpr();
  };
  smt->addConstraint(smt->mkNot(smt->mkEqual(expr(0), expr(repeats))));
  EXPECT_EQ(smt->check(), std::optional<bool>(true));
  smt->addConstraint(smt->mkNot(smt->mkEqual(expr(0), expr(repeats - 1))));
  EXPECT_EQ(smt->check(), std::optional<bool>(false));
}

// Missing read expressions defer only the SMT equality, which a later visit can still assert.
TEST_F(IntervalStorageTests, RangedAliasesWithMissingExpressionsCanBeRevisited) {
  for (unsigned initializedReads : {0U, 1U, 2U}) {
    // Neither expression initialized, only the left initialized, or only the right initialized.
    SCOPED_TRACE(initializedReads);
    auto mod = parseModule(R"mlir(
module attributes {llzk.lang} {
  function.def @test(%i: index, %bound: !felt.type) {
    %array = "builtin.unrealized_conversion_cast"() : () -> !array.type<2 x !felt.type>
    %left = array.read %array[%i] : !array.type<2 x !felt.type>, !felt.type
    %right = array.read %array[%i] : !array.type<2 x !felt.type>, !felt.type
    %leftCheck = bool.cmp eq(%left, %bound)
    bool.assert %leftCheck
    %rightCheck = bool.cmp eq(%right, %right)
    bool.assert %rightCheck
    function.return
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto reads = llvm::to_vector(fn.getOps<array::ReadArrayOp>());
    auto asserts = llvm::to_vector(fn.getOps<boolean::AssertOp>());
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    auto *analysis = solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
    SmallVector<IntervalAnalysisLattice *> readLattices;
    for (auto [i, read] : llvm::enumerate(reads)) {
      auto *lattice = solver.getOrCreateState<IntervalAnalysisLattice>(read.getResult());
      ExpressionValue value(field);
      if (initializedReads & (1U << i)) {
        value = value.withExpression(analysis->getOrCreateSymbol(read.getResult()));
      }
      (void)lattice->setValue(value);
      readLattices.push_back(lattice);
    }
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    EXPECT_EQ(StringRef(buildStringViaPrint(*smt)).count("(assert "), 0U);
    for (auto [i, lattice] : llvm::enumerate(readLattices)) {
      const auto &value = lattice->getValue().getScalarValue();
      EXPECT_EQ(value.getExpr() != nullptr, (initializedReads & (1U << i)) != 0);
      EXPECT_EQ(value.getInterval(), Interval::Entire(field));
    }

    // Replay an assertion on the live worklist without reinitializing the analysis states.
    // This deliberately tests explicit revisits, not automatic retry of a deferred equality.
    auto revisit = [&](boolean::AssertOp assertOp) {
      solver.enqueue({solver.getProgramPointAfter(assertOp), analysis});
      return solver.initializeAndRun(*mod, [](DataFlowAnalysis &) { return false; });
    };

    // Narrow one read while expressions are still missing. Its alias must narrow as well.
    Interval narrowed = UnreducedInterval(0, 7).reduce(field);
    auto *boundLattice = solver.getOrCreateState<IntervalAnalysisLattice>(fn.getArgument(1));
    (void)boundLattice->setValue(
        ExpressionValue(analysis->getOrCreateSymbol(fn.getArgument(1)), narrowed)
    );
    ASSERT_TRUE(succeeded(revisit(asserts.front())));
    EXPECT_EQ(StringRef(buildStringViaPrint(*smt)).count("(assert "), 0U);
    for (auto [i, lattice] : llvm::enumerate(readLattices)) {
      const auto &value = lattice->getValue().getScalarValue();
      EXPECT_EQ(value.getExpr() != nullptr, (initializedReads & (1U << i)) != 0);
      EXPECT_EQ(value.getInterval(), narrowed);
    }

    // Initialize the missing symbols without changing the bounds, then revisit repeatedly.
    for (auto [read, lattice] : llvm::zip(reads, readLattices)) {
      (void)lattice->setValue(lattice->getValue().getScalarValue().withExpression(
          analysis->getOrCreateSymbol(read.getResult())
      ));
    }
    for (unsigned visit = 0; visit < 3; ++visit) {
      ASSERT_TRUE(succeeded(revisit(asserts.back())));
      EXPECT_EQ(StringRef(buildStringViaPrint(*smt)).count("(assert "), 1U);
      for (auto *lattice : readLattices) {
        EXPECT_EQ(lattice->getValue().getScalarValue().getInterval(), narrowed);
      }
    }

    // Once equality is cached, further interval restrictions must still reach both aliases.
    Interval singleton = Interval::Degenerate(field, field.felt(3));
    (void)boundLattice->setValue(boundLattice->getValue().getScalarValue().withInterval(singleton));
    ASSERT_TRUE(succeeded(revisit(asserts.front())));
    EXPECT_EQ(StringRef(buildStringViaPrint(*smt)).count("(assert "), 1U);
    for (auto [read, lattice] : llvm::zip(reads, readLattices)) {
      const auto &value = lattice->getValue().getScalarValue();
      EXPECT_EQ(value.getInterval(), singleton);
      EXPECT_EQ(value.getExpr(), analysis->getOrCreateSymbol(read.getResult()));
    }
    smt->addConstraint(smt->mkNot(smt->mkEqual(
        readLattices.front()->getValue().getScalarValue().getExpr(),
        readLattices.back()->getValue().getScalarValue().getExpr()
    )));
    EXPECT_EQ(smt->check(), std::optional<bool>(false));
  }
}

// Unrelated array reads cannot change repeated reads of the same dynamic selection.
TEST_F(IntervalStorageTests, InterveningArrayReadsPreserveDynamicAliases) {
  for (bool memberReads : {false, true}) {
    SCOPED_TRACE(memberReads ? "component members" : "array elements");
    for (bool relational : {false, true}) {
      SCOPED_TRACE(relational ? "inequality" : "conflicting constants");
      std::string source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Cell {
    struct.member @value : !felt.type {llzk.pub}
    function.def @compute() -> !struct.type<@Cell> {
      %self = struct.new : !struct.type<@Cell>
      function.return %self : !struct.type<@Cell>
    }
    function.def @constrain(%self: !struct.type<@Cell>) {
      function.return
    }
  }
  function.def @test(%array: !array.type<2 x !felt.type>, %cells: !array.type<2 x !struct.type<@Cell>>, %other: !array.type<2 x !felt.type>, %i: index, %j: index) {
    %seven = felt.const 7
    %nine = felt.const 9
    %left = array.read %array[%i] : !array.type<2 x !felt.type>, !felt.type
    %betweenElements = array.read %other[%j] : !array.type<2 x !felt.type>, !felt.type
    %right = array.read %array[%i] : !array.type<2 x !felt.type>, !felt.type
    %leftCell = array.read %cells[%i] : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
    %betweenCells = array.read %other[%j] : !array.type<2 x !felt.type>, !felt.type
    %rightCell = array.read %cells[%i] : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
    %leftMember = struct.readm %leftCell[@value] : !struct.type<@Cell>, !felt.type
    %betweenMembers = array.read %other[%j] : !array.type<2 x !felt.type>, !felt.type
    %rightMember = struct.readm %rightCell[@value] : !struct.type<@Cell>, !felt.type
    // CONSTRAINTS
    function.return
  }
}
)mlir";
      source.replace(
          source.find("// CONSTRAINTS"), std::string("// CONSTRAINTS").size(),
          relational ? R"mlir(
    %different = bool.cmp ne(%left, %right)
    bool.assert %different
)mlir"
                     : R"mlir(
    %leftCheck = bool.cmp eq(%left, %seven)
    bool.assert %leftCheck
    %rightCheck = bool.cmp eq(%right, %nine)
    bool.assert %rightCheck
)mlir"
      );
      auto mod = parseModule(source);
      ASSERT_TRUE(mod);
      auto fn = *mod->getOps<function::FuncDefOp>().begin();
      auto comparisons = llvm::to_vector(fn.getOps<boolean::CmpOp>());
      if (memberReads) {
        auto members = llvm::to_vector(fn.getOps<component::MemberReadOp>());
        comparisons[0]->setOperand(0, members[0]->getResult(0));
        if (relational) {
          comparisons[0]->setOperand(1, members[1]->getResult(0));
        } else {
          comparisons[1]->setOperand(0, members[1]->getResult(0));
        }
      }
      auto smt = llvm::CreateZ3Solver();
      DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
      llzk::dataflow::loadRequiredAnalyses(solver);
      solver.load<SourceRefAnalysis>();
      solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
      ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
      for (auto comparison : comparisons) {
        const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(comparison.getResult());
        ASSERT_NE(lattice, nullptr);
        ASSERT_FALSE(lattice->getConstraints().empty());
        for (const ExpressionValue &constraint : lattice->getConstraints()) {
          smt->addConstraint(constraint.getExpr());
        }
        if (!relational) {
          const auto *read = solver.lookupState<IntervalAnalysisLattice>(comparison.getLhs());
          ASSERT_NE(read, nullptr);
          EXPECT_EQ(read->getValue().getScalarValue().getInterval(), Interval::Empty(field));
        }
      }
      EXPECT_EQ(smt->check(), std::optional<bool>(false));
    }
  }
}

// Constraints on separate dynamic selections must not flow through equal-looking ranges.
TEST_F(IntervalStorageTests, RangedReadConstraintsStayIndependent) {
  for (unsigned selection : {0U, 1U, 2U}) {
    SCOPED_TRACE(selection); // Independent indices, same concrete index, same SSA index.
    auto mod = parseModule(R"mlir(
module attributes {llzk.lang} {
  struct.def @Cell {
    struct.member @value : !felt.type {llzk.pub}
    function.def @compute() -> !struct.type<@Cell> {
      %self = struct.new : !struct.type<@Cell>
      function.return %self : !struct.type<@Cell>
    }
    function.def @constrain(%self: !struct.type<@Cell>) {
      function.return
    }
  }
  function.def @test(%array: !array.type<2 x !felt.type>, %cells: !array.type<2 x !struct.type<@Cell>>, %i: index, %j: index) -> (!felt.type, !felt.type, !felt.type, !felt.type) attributes {function.allow_constraint} {
    %zero = arith.constant 0 : index
    %seven = felt.const 7
    %nine = felt.const 9
    %left = array.read %array[%i] : !array.type<2 x !felt.type>, !felt.type
    %right = array.read %array[%j] : !array.type<2 x !felt.type>, !felt.type
    %leftCell = array.read %cells[%i] : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
    %rightCell = array.read %cells[%j] : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
    %leftMember = struct.readm %leftCell[@value] : !struct.type<@Cell>, !felt.type
    %rightMember = struct.readm %rightCell[@value] : !struct.type<@Cell>, !felt.type
    // Register aliases with entire intervals before narrowing either read.
    constrain.eq %left, %left : !felt.type
    constrain.eq %right, %right : !felt.type
    constrain.eq %leftMember, %leftMember : !felt.type
    constrain.eq %rightMember, %rightMember : !felt.type
    %leftCheck = bool.cmp eq(%left, %seven)
    bool.assert %leftCheck
    %rightCheck = bool.cmp eq(%right, %nine)
    bool.assert %rightCheck
    %leftMemberCheck = bool.cmp eq(%leftMember, %seven)
    bool.assert %leftMemberCheck
    %rightMemberCheck = bool.cmp eq(%rightMember, %nine)
    bool.assert %rightMemberCheck
    function.return %left, %right, %leftMember, %rightMember : !felt.type, !felt.type, !felt.type, !felt.type
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    if (selection != 0) {
      Value index = fn.getArgument(2);
      if (selection == 1) {
        index = fn.getBody().front().front().getResult(0);
      }
      for (auto read : fn.getOps<array::ReadArrayOp>()) {
        read->setOperand(1, index);
      }
    }
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    auto *analysis = solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    for (auto [i, value] : llvm::enumerate(fn.getBody().front().getTerminator()->getOperands())) {
      SCOPED_TRACE(i);
      const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
      ASSERT_NE(lattice, nullptr);
      const auto &actual = lattice->getValue().getScalarValue().getInterval();
      auto expected = selection != 0 ? Interval::Empty(field)
                                     : Interval::Degenerate(field, field.felt(i % 2 == 0 ? 7 : 9));
      EXPECT_TRUE(checkCond(expected, actual, expected == actual));
      if (selection != 1) {
        EXPECT_EQ(
            lattice->getValue().getScalarValue().getExpr(), analysis->getOrCreateSymbol(value)
        );
      }
      if (selection == 0) {
        const auto *expr = lattice->getValue().getScalarValue().getExpr();
        ASSERT_NE(expr, nullptr);
        auto constant = field.felt(i % 2 == 0 ? 7 : 9);
        smt->addConstraint(
            smt->mkEqual(expr, smt->mkBitvector(toAPSInt(constant), field.bitWidth()))
        );
      }
    }
    if (selection == 0) {
      EXPECT_EQ(smt->check(), std::optional<bool>(true));
    }
  }
}

// Emitting equality or containment constraints cannot change a previously read element.
TEST_F(IntervalStorageTests, ConstraintEmissionsPreserveReadAliases) {
  for (bool containment : {false, true}) {
    SCOPED_TRACE(containment ? "constrain.in" : "constrain.eq");
    for (unsigned selection : {0U, 1U, 2U}) {
      SCOPED_TRACE(selection); // Same index, independent indices, or an intervening write.
      std::string source = R"mlir(
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<2 x !felt.type>, %i: index, %j: index, %input: !felt.type) -> (!felt.type, !felt.type) attributes {function.allow_constraint} {
    %seven = felt.const 7
    %nine = felt.const 9
    %left = array.read %array[%i] : !array.type<2 x !felt.type>, !felt.type
    // EMISSION
    // WRITE
    %right = array.read %array[RIGHT_INDEX] : !array.type<2 x !felt.type>, !felt.type
    // CONSTRAINTS
    function.return %left, %right : !felt.type, !felt.type
  }
}
)mlir";
      source.replace(
          source.find("// EMISSION"), StringRef("// EMISSION").size(),
          containment ? "constrain.in %array, %left : !array.type<2 x !felt.type>, !felt.type"
                      : "constrain.eq %left, %seven : !felt.type"
      );
      source.replace(
          source.find("RIGHT_INDEX"), StringRef("RIGHT_INDEX").size(), selection == 1 ? "%j" : "%i"
      );
      if (selection == 2) {
        source.replace(
            source.find("// WRITE"), StringRef("// WRITE").size(),
            "array.write %array[%i] = %input : !array.type<2 x !felt.type>, !felt.type"
        );
      }
      for (bool constants : {false, true}) {
        checkReadConstraints(source, constants, selection == 0);
      }
    }
  }
}

// Equal extractions retain equal contents only until a write changes either observed copy.
TEST_F(IntervalStorageTests, EquivalentSubarrayReadsShareConstraints) {
  for (unsigned selection : {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U}) {
    // Equal extractions, one row SSA value, independent row/column indices, or writes
    // between extractions, before both scalar reads (to either copy), or between scalar reads.
    SCOPED_TRACE(selection);
    std::string source = R"mlir(
module attributes {llzk.lang} {
  function.def @test(%matrix: !array.type<2,2 x !felt.type>, %i: index, %j: index, %k: index, %input: !felt.type) -> (!felt.type, !felt.type) {
    %seven = felt.const 7
    %nine = felt.const 9
    %row1 = array.extract %matrix[%i] : !array.type<2,2 x !felt.type>
    // BETWEEN_COPIES
    %row2 = array.extract %matrix[ROW_INDEX] : !array.type<2,2 x !felt.type>
    // BEFORE_READS
    %left = array.read %row1[%j] : !array.type<2 x !felt.type>, !felt.type
    // BETWEEN_READS
    %right = array.read ROW_VALUE[COLUMN_INDEX] : !array.type<2 x !felt.type>, !felt.type
    // CONSTRAINTS
    function.return %left, %right : !felt.type, !felt.type
  }
}
)mlir";
    source.replace(
        source.find("ROW_INDEX"), StringRef("ROW_INDEX").size(), selection == 2 ? "%k" : "%i"
    );
    source.replace(
        source.find("ROW_VALUE"), StringRef("ROW_VALUE").size(), selection == 1 ? "%row1" : "%row2"
    );
    source.replace(
        source.find("COLUMN_INDEX"), StringRef("COLUMN_INDEX").size(), selection == 3 ? "%k" : "%j"
    );
    if (selection == 4) {
      source.replace(
          source.find("// BETWEEN_COPIES"), StringRef("// BETWEEN_COPIES").size(),
          "array.write %matrix[%i, %j] = %input : !array.type<2,2 x !felt.type>, !felt.type"
      );
    } else if (selection >= 5) {
      StringRef location = selection == 7 ? "// BETWEEN_READS" : "// BEFORE_READS";
      source.replace(
          source.find(location.str()), location.size(),
          selection == 5
              ? "array.write %row1[%j] = %input : !array.type<2 x !felt.type>, !felt.type"
              : "array.write %row2[%j] = %input : !array.type<2 x !felt.type>, !felt.type"
      );
    }
    for (bool constants : {false, true}) {
      checkReadConstraints(source, constants, selection < 2);
    }
  }
}

// Independent valid indices select the same element only along singleton dimensions.
TEST_F(IntervalStorageTests, SingletonDimensionsPreserveReadAliases) {
  const std::tuple<StringRef, StringRef, StringRef, bool> cases[] = {
      {"1", "%i", "%j", true},           {"2", "%i", "%j", false},
      {"1,2", "%i, %j", "%k, %j", true}, {"1,2", "%i, %j", "%k, %l", false},
      {"2,1", "%i, %j", "%i, %k", true}, {"2,1", "%i, %j", "%k, %l", false},
      {"1,1", "%i, %j", "%k, %l", true}
  };
  for (auto [shape, leftIndices, rightIndices, sameElement] : cases) {
    SCOPED_TRACE(shape.str() + ": " + leftIndices.str() + " vs " + rightIndices.str());
    for (bool write : {false, true}) {
      SCOPED_TRACE(write ? "intervening write" : "no write");
      std::string source = R"mlir(
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<SHAPE x !felt.type>, %i: index, %j: index, %k: index, %l: index, %input: !felt.type) -> (!felt.type, !felt.type) {
    %seven = felt.const 7
    %nine = felt.const 9
    %left = array.read %array[LEFT_INDICES] : !array.type<SHAPE x !felt.type>, !felt.type
    // WRITE
    %right = array.read %array[RIGHT_INDICES] : !array.type<SHAPE x !felt.type>, !felt.type
    // CONSTRAINTS
    function.return %left, %right : !felt.type, !felt.type
  }
}
)mlir";
      if (write) {
        source.replace(
            source.find("// WRITE"), StringRef("// WRITE").size(),
            "array.write %array[LEFT_INDICES] = %input : !array.type<SHAPE x !felt.type>, "
            "!felt.type"
        );
      }
      for (auto [token, replacement] :
           {std::pair<StringRef, StringRef> {"SHAPE", shape},
            {"LEFT_INDICES", leftIndices},
            {"RIGHT_INDICES", rightIndices}}) {
        while (source.find(token.str()) != std::string::npos) {
          source.replace(source.find(token.str()), token.size(), replacement.str());
        }
      }
      for (bool constants : {false, true}) {
        checkReadConstraints(source, constants, sameElement && !write);
      }
    }
  }
}

// The singleton-index proof also applies to the prefix selected by an extraction.
TEST_F(IntervalStorageTests, SingletonSubarrayIndicesShareConstraints) {
  for (bool singleton : {false, true}) {
    SCOPED_TRACE(singleton ? "one row" : "independent rows");
    std::string source = R"mlir(
module attributes {llzk.lang} {
  function.def @test(%matrix: !array.type<ROWS,2 x !felt.type>, %i: index, %j: index, %k: index) -> (!felt.type, !felt.type) {
    %seven = felt.const 7
    %nine = felt.const 9
    %row1 = array.extract %matrix[%i] : !array.type<ROWS,2 x !felt.type>
    %row2 = array.extract %matrix[%k] : !array.type<ROWS,2 x !felt.type>
    %left = array.read %row1[%j] : !array.type<2 x !felt.type>, !felt.type
    %right = array.read %row2[%j] : !array.type<2 x !felt.type>, !felt.type
    // CONSTRAINTS
    function.return %left, %right : !felt.type, !felt.type
  }
}
)mlir";
    while (source.find("ROWS") != std::string::npos) {
      source.replace(source.find("ROWS"), StringRef("ROWS").size(), singleton ? "1" : "2");
    }
    for (bool constants : {false, true}) {
      checkReadConstraints(source, constants, singleton);
    }
  }
}

// Exact ranged writes lose their defaults only when concrete writes cover every candidate.
TEST_F(IntervalStorageTests, ExactRangedWritesRecomputeDefaultsFromConcreteCoverage) {
  for (bool rangedFirst : {false, true}) {
    SCOPED_TRACE(rangedFirst ? "ranged writes first" : "concrete writes first");
    auto mod = parseModule(R"mlir(
!Arrays = !pod.type<[@full: !array.type<2 x !felt.type>, @partial: !array.type<2 x !felt.type>, @optional: !array.type<2 x !felt.type>, @unbounded: !array.type<? x !felt.type>]>
!Values = !pod.type<[@full: !felt.type, @partial: !felt.type, @optional: !felt.type, @unbounded: !felt.type]>
module attributes {llzk.lang} {
  function.def @test(%full: !array.type<2 x !felt.type>, %partial: !array.type<2 x !felt.type>, %optional: !array.type<2 x !felt.type>, %unbounded: !array.type<? x !felt.type>, %i: index, %condition: i1) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seven = felt.const 7
    %nine = felt.const 9
    array.write %full[%i] = %nine : !array.type<2 x !felt.type>, !felt.type
    array.write %partial[%i] = %nine : !array.type<2 x !felt.type>, !felt.type
    array.write %optional[%i] = %nine : !array.type<2 x !felt.type>, !felt.type
    array.write %unbounded[%i] = %nine : !array.type<? x !felt.type>, !felt.type
    array.write %full[%zero] = %seven : !array.type<2 x !felt.type>, !felt.type
    array.write %full[%one] = %seven : !array.type<2 x !felt.type>, !felt.type
    array.write %partial[%zero] = %seven : !array.type<2 x !felt.type>, !felt.type
    array.write %optional[%zero] = %seven : !array.type<2 x !felt.type>, !felt.type
    array.write %unbounded[%zero] = %seven : !array.type<? x !felt.type>, !felt.type
    array.write %unbounded[%one] = %seven : !array.type<? x !felt.type>, !felt.type
    scf.if %condition {
      array.write %optional[%one] = %seven : !array.type<2 x !felt.type>, !felt.type
    }
    %fullRead = array.read %full[%i] : !array.type<2 x !felt.type>, !felt.type
    %partialRead = array.read %partial[%i] : !array.type<2 x !felt.type>, !felt.type
    %optionalRead = array.read %optional[%i] : !array.type<2 x !felt.type>, !felt.type
    %unboundedRead = array.read %unbounded[%i] : !array.type<? x !felt.type>, !felt.type
    %reads = pod.new { @full = %fullRead, @partial = %partialRead, @optional = %optionalRead, @unbounded = %unboundedRead } : !Values
    %copies = pod.new { @full = %full, @partial = %partial, @optional = %optional, @unbounded = %unbounded } : !Arrays
    %copiedFull = pod.read %copies[@full] : !Arrays, !array.type<2 x !felt.type>
    %copiedFullRead = array.read %copiedFull[%i] : !array.type<2 x !felt.type>, !felt.type
    function.return
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto firstRead = *fn.getOps<array::ReadArrayOp>().begin();
    auto pods = llvm::to_vector(fn.getOps<pod::NewPodOp>());
    auto copiedRead = llvm::to_vector(fn.getOps<array::ReadArrayOp>()).back();
    llvm::DenseSet<Operation *> pendingFirst, pendingSecond;
    fn.walk([&](array::WriteArrayOp write) {
      bool ranged = write.getIndices().front() == fn.getArgument(4);
      (ranged == rangedFirst ? pendingFirst : pendingSecond).insert(write);
    });
    ASSERT_FALSE(pendingFirst.empty());
    ASSERT_FALSE(pendingSecond.empty());
    if (!rangedFirst) {
      // Move the four dynamic-index writes after the conditional concrete write, before the reads.
      for (auto write : llvm::to_vector(fn.getOps<array::WriteArrayOp>())) {
        if (pendingSecond.contains(write)) {
          write->moveBefore(firstRead);
        }
      }
    }
    runObserved(*mod, [&](Operation *op, IntervalDataFlowAnalysis &, DataFlowSolver &) {
      pendingFirst.erase(op);
      if (pendingSecond.erase(op)) {
        EXPECT_TRUE(pendingFirst.empty());
      }
      if (isa<array::ReadArrayOp, pod::ReadPodOp, pod::NewPodOp>(op)) {
        EXPECT_TRUE(pendingFirst.empty());
        EXPECT_TRUE(pendingSecond.empty());
      }
    }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
      llvm::StringRef names[] = {"full", "partial", "optional", "unbounded"};
      for (auto [i, name] : llvm::enumerate(names)) {
        SourceRefIndex record(StringAttr::get(&ctx, name));
        auto range = SourceRefIndex::forArrayDimension(i == 3 ? ShapedType::kDynamic : 2);
        auto expected = i == 0 ? UnreducedInterval(7, 9).reduce(field) : Interval::Entire(field);
        expectStored(analysis, SourceRef(pods[0]->getResult(0), {record}), expected);
        // Stored ranges retain defaults; reads use concrete coverage to remove them.
        expectStored(
            analysis, SourceRef(pods[1]->getResult(0), {record, range}), Interval::Entire(field)
        );
      }
      expectValue(solver, copiedRead.getResult(), UnreducedInterval(7, 9));
    });
  }
}

// Neither a ranged target nor one of several possible aliases is guaranteed to be written.
TEST_F(IntervalStorageTests, AmbiguousArrayWritesKeepNoWriteDefaults) {
  for (bool optionalFirst : {false, true}) {
    SCOPED_TRACE(optionalFirst ? "optional writes first" : "unconditional writes first");
    auto mod = parseModule(R"mlir(
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<2 x !felt.type>, %matrix: !array.type<2,2 x !felt.type>, %left: !array.type<2 x !felt.type>, %right: !array.type<2 x !felt.type>, %condition: i1, %chooseLeft: i1, %i: index, %j: index) {
    %zero = arith.constant 0 : index
    %seven = felt.const 7
    %nine = felt.const 9
    %firstRow = array.extract %matrix[%i] : !array.type<2,2 x !felt.type>
    %secondRow = array.extract %matrix[%j] : !array.type<2,2 x !felt.type>
    %choice = scf.if %chooseLeft -> (!array.type<2 x !felt.type>) {
      scf.yield %left : !array.type<2 x !felt.type>
    } else {
      scf.yield %right : !array.type<2 x !felt.type>
    }
    scf.if %condition {
      array.write %array[%i] = %seven : !array.type<2 x !felt.type>, !felt.type
      array.write %firstRow[%zero] = %seven : !array.type<2 x !felt.type>, !felt.type
      array.write %left[%zero] = %seven : !array.type<2 x !felt.type>, !felt.type
      array.write %right[%zero] = %seven : !array.type<2 x !felt.type>, !felt.type
    }
    array.write %array[%j] = %nine : !array.type<2 x !felt.type>, !felt.type
    array.write %secondRow[%zero] = %nine : !array.type<2 x !felt.type>, !felt.type
    array.write %choice[%zero] = %nine : !array.type<2 x !felt.type>, !felt.type
    function.return
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto conditional = llvm::to_vector(fn.getOps<scf::IfOp>()).back();
    if (!optionalFirst) {
      for (auto write : llvm::make_early_inc_range(fn.getOps<array::WriteArrayOp>())) {
        write->moveBefore(conditional);
      }
    }
    run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
      auto range = SourceRefIndex::forArrayDimension(2);
      expectStored(analysis, SourceRef(fn.getArgument(0), {range}), Interval::Entire(field));
      // The two row writes update their independent extracts and leave the parent untouched.
      EXPECT_FALSE(analysis.getWriteResults().contains(
          SourceRef(fn.getArgument(1), {range, SourceRefIndex(0)})
      ));
      for (unsigned arg : {2U, 3U}) {
        expectStored(
            analysis, SourceRef(fn.getArgument(arg), {SourceRefIndex(0)}), Interval::Entire(field)
        );
      }
    });
  }
}

// A write through a merged POD can miss either candidate, including aggregate-valued fields.
TEST_F(IntervalStorageTests, AmbiguousPodWritesKeepNoWriteDefaults) {
  for (bool optionalFirst : {false, true}) {
    SCOPED_TRACE(optionalFirst ? "optional writes first" : "unconditional writes first");
    auto mod = parseModule(R"mlir(
!Inner = !pod.type<[@value: !felt.type]>
!P = !pod.type<[@value: !felt.type, @nested: !Inner]>
module attributes {llzk.lang} {
  function.def @test(%left: !P, %right: !P, %condition: i1, %chooseLeft: i1) {
    %seven = felt.const 7
    %nine = felt.const 9
    %sevenPod = pod.new { @value = %seven } : !Inner
    %ninePod = pod.new { @value = %nine } : !Inner
    %choice = scf.if %chooseLeft -> (!P) {
      scf.yield %left : !P
    } else {
      scf.yield %right : !P
    }
    scf.if %condition {
      pod.write %left[@value] = %seven : !P, !felt.type
      pod.write %right[@value] = %seven : !P, !felt.type
      pod.write %left[@nested] = %sevenPod : !P, !Inner
      pod.write %right[@nested] = %sevenPod : !P, !Inner
    }
    pod.write %choice[@value] = %nine : !P, !felt.type
    pod.write %choice[@nested] = %ninePod : !P, !Inner
    function.return
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto conditional = llvm::to_vector(fn.getOps<scf::IfOp>()).back();
    if (!optionalFirst) {
      for (auto write : llvm::make_early_inc_range(fn.getOps<pod::WritePodOp>())) {
        write->moveBefore(conditional);
      }
    }
    run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
      SourceRefIndex value(StringAttr::get(&ctx, "value"));
      SourceRefIndex nested(StringAttr::get(&ctx, "nested"));
      for (unsigned arg : {0U, 1U}) {
        expectStored(analysis, SourceRef(fn.getArgument(arg), {value}), Interval::Entire(field));
        expectStored(
            analysis, SourceRef(fn.getArgument(arg), {nested, value}), Interval::Entire(field)
        );
      }
    });
  }
}

// An unconditional write must remove the no-write alternative in either visitation order.
TEST_F(IntervalStorageTests, UnconditionalWritesRemoveNoWriteDefaults) {
  for (bool optionalFirst : {false, true}) {
    SCOPED_TRACE(optionalFirst ? "optional writes first" : "unconditional writes first");
    auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type, @other: !felt.type]>
module attributes {llzk.lang} {
  function.def @test(%condition: i1) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seven = felt.const 7
    %nine = felt.const 9
    %pod = pod.new : !P
    %array = array.new : !array.type<2 x !felt.type>
    scf.if %condition {
      pod.write %pod[@value] = %seven : !P, !felt.type
      pod.write %pod[@other] = %seven : !P, !felt.type
      array.write %array[%zero] = %seven : !array.type<2 x !felt.type>, !felt.type
      array.write %array[%one] = %seven : !array.type<2 x !felt.type>, !felt.type
    }
    pod.write %pod[@value] = %nine : !P, !felt.type
    array.write %array[%zero] = %nine : !array.type<2 x !felt.type>, !felt.type
    function.return
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto podValue = *fn.getOps<pod::NewPodOp>().begin();
    auto arrayValue = *fn.getOps<array::CreateArrayOp>().begin();
    auto conditional = *fn.getOps<scf::IfOp>().begin();
    auto isWrite = [](Operation *op) { return isa<pod::WritePodOp, array::WriteArrayOp>(op); };
    if (!optionalFirst) {
      for (Operation &op : llvm::make_early_inc_range(fn.getBody().front())) {
        if (isWrite(&op)) {
          op.moveBefore(conditional);
        }
      }
    }
    run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
      auto joined = UnreducedInterval(7, 9).reduce(field);
      expectStored(
          analysis,
          SourceRef(podValue->getResult(0), {SourceRefIndex(StringAttr::get(&ctx, "value"))}),
          joined
      );
      expectStored(analysis, SourceRef(arrayValue->getResult(0), {SourceRefIndex(0)}), joined);
      // A guaranteed write to one field does not eliminate defaults at other locations.
      expectStored(
          analysis,
          SourceRef(podValue->getResult(0), {SourceRefIndex(StringAttr::get(&ctx, "other"))}),
          Interval::Entire(field)
      );
      expectStored(
          analysis, SourceRef(arrayValue->getResult(0), {SourceRefIndex(1)}),
          Interval::Entire(field)
      );
    });
  }
}

// A later contribution must re-expand existing reads and every dependent calculation.
TEST_F(IntervalStorageTests, GrowingWritesReexpandReadersAndUsers) {
  for (bool optional : {false, true}) {
    SCOPED_TRACE(optional ? "optional third write" : "unconditional third write");
    for (bool late : {false, true}) {
      SCOPED_TRACE(late ? "third write after readers" : "third write before readers");
      auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
module attributes {llzk.lang} {
  function.def @test(%pod: !P, %array: !array.type<1 x !felt.type>, %condition: i1) {
    %zero = arith.constant 0 : index
    %one = felt.const 1
    %seven = felt.const 7
    %nine = felt.const 9
    %eleven = felt.const 11
    scf.if %condition {
      pod.write %pod[@value] = %seven : !P, !felt.type
      array.write %array[%zero] = %seven : !array.type<1 x !felt.type>, !felt.type
    }
    pod.write %pod[@value] = %nine : !P, !felt.type
    array.write %array[%zero] = %nine : !array.type<1 x !felt.type>, !felt.type
    scf.if %condition {
      pod.write %pod[@value] = %eleven : !P, !felt.type
      array.write %array[%zero] = %eleven : !array.type<1 x !felt.type>, !felt.type
    }
    %podRead = pod.read %pod[@value] : !P, !felt.type
    %arrayRead = array.read %array[%zero] : !array.type<1 x !felt.type>, !felt.type
    %podSum = felt.add %podRead, %one
    %arraySum = felt.add %arrayRead, %one
    %podNeg = felt.neg %podSum
    %arrayNeg = felt.neg %arraySum
    %podSelect = arith.select %condition, %podSum, %one : !felt.type
    %arraySelect = arith.select %condition, %arraySum, %one : !felt.type
    %podNext = felt.add %podSelect, %one
    %arrayNext = felt.add %arraySelect, %one
    function.return
  }
}
)mlir");
      ASSERT_TRUE(mod);
      auto fn = *mod->getOps<function::FuncDefOp>().begin();
      auto branches = llvm::to_vector(fn.getOps<scf::IfOp>());
      auto isWrite = [](Operation *op) { return isa<pod::WritePodOp, array::WriteArrayOp>(op); };
      SmallVector<Operation *> thirdWrites, calculations;
      for (Operation &op : fn.getBody().front()) {
        if (isa<pod::ReadPodOp, array::ReadArrayOp, felt::AddFeltOp, felt::NegFeltOp,
                arith::SelectOp>(op)) {
          calculations.push_back(&op);
        }
      }
      for (Operation &op : *branches.back().thenBlock()) {
        if (isWrite(&op)) {
          thirdWrites.push_back(&op);
        }
      }
      if (!optional) {
        for (Operation *op : thirdWrites) {
          op->moveBefore(branches.back());
        }
      }
      auto checkValues = [&](DataFlowSolver &solver, int high) {
        SmallVector<UnreducedInterval> expected {
            {7, high}, {8, high + 1}, {-high - 1, -8}, {1, high + 1}, {2, high + 2}
        };
        ASSERT_EQ(calculations.size(), 2 * expected.size());
        for (auto [i, op] : llvm::enumerate(calculations)) {
          SCOPED_TRACE(debug::toStringOne(*op));
          expectValue(solver, op->getResult(0), expected[i / 2]);
        }
      };
      if (late) {
        if (optional) {
          branches.back()->moveBefore(fn.getBody().front().getTerminator());
        } else {
          for (Operation *write : thirdWrites) {
            write->moveBefore(fn.getBody().front().getTerminator());
          }
        }
      }
      run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
        auto joined = UnreducedInterval(7, 11).reduce(field);
        expectStored(
            analysis,
            SourceRef(fn.getArgument(0), {SourceRefIndex(StringAttr::get(&ctx, "value"))}), joined
        );
        expectStored(analysis, SourceRef(fn.getArgument(1), {SourceRefIndex(0)}), joined);
        checkValues(solver, 11);
      });
    }
  }
}

// The public worklist API may revisit a read without any new forward information.
TEST_F(IntervalStorageTests, RevisitedReadsPreserveConstraintRefinements) {
  auto mod = parseModule(R"mlir(
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<1 x !felt.type>, %condition: i1)
      attributes {function.allow_constraint} {
    %zero = arith.constant 0 : index
    %feltZero = felt.const 0
    %seven = felt.const 7
    %nine = felt.const 9
    array.write %array[%zero] = %seven : !array.type<1 x !felt.type>, !felt.type
    scf.if %condition {
      array.write %array[%zero] = %nine : !array.type<1 x !felt.type>, !felt.type
    }
    %read = array.read %array[%zero] : !array.type<1 x !felt.type>, !felt.type
    %nonzero = bool.cmp ne(%read, %feltZero)
    bool.assert %nonzero
    %alias = array.read %array[%zero] : !array.type<1 x !felt.type>, !felt.type
    %check = bool.cmp eq(%alias, %seven)
    bool.assert %check
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto read = *fn.getOps<array::ReadArrayOp>().begin();
  run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
    expectValue(solver, read.getResult(), UnreducedInterval(7, 7), false);
    solver.enqueue({solver.getProgramPointAfter(read), &analysis});
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod, [](DataFlowAnalysis &) { return false; })));
    expectValue(solver, read.getResult(), UnreducedInterval(7, 7), false);
  });
}

// Expansion must not restore constraints in a function with no dependency on that storage.
TEST_F(IntervalStorageTests, GrowingReadsDoNotRevisitUnrelatedConstraints) {
  SmallVector<unsigned> unrelatedVisits;
  for (bool expands : {false, true}) {
    SCOPED_TRACE(expands);
    auto mod = parseModule(R"mlir(
module attributes {llzk.lang} {
  function.def @unrelated(%input: !felt.type) attributes {function.allow_constraint} {
    %seven = felt.const 7
    %check = bool.cmp eq(%input, %seven)
    bool.assert %check
    function.return
  }
  function.def @test(%array: !array.type<1 x !felt.type>, %input: !felt.type, %independent: !felt.type)
      attributes {function.allow_constraint} {
    %zero = arith.constant 0 : index
    %seven = felt.const 7
    %nine = felt.const 9
    %twenty = felt.const 20
    %independentCheck = bool.cmp eq(%independent, %twenty)
    bool.assert %independentCheck
    array.write %array[%zero] = %seven : !array.type<1 x !felt.type>, !felt.type
    %read = array.read %array[%zero] : !array.type<1 x !felt.type>, !felt.type
    %sum = felt.add %read, %input
    constrain.eq %sum, %twenty : !felt.type
    array.write %array[%zero] = %nine : !array.type<1 x !felt.type>, !felt.type
    function.return
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto functions = llvm::to_vector(mod->getOps<function::FuncDefOp>());
    auto fn = functions.back();
    auto writes = llvm::to_vector(fn.getOps<array::WriteArrayOp>());
    if (!expands) {
      writes.back().setOperand(writes.back()->getNumOperands() - 1, writes.front().getRvalue());
    }
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    unsigned visits = 0;
    bool sawInitialRead = false, sawExpandedRead = false;
    auto *analysis = solver.load<ObservedIntervalAnalysis>(
        smt, field, [&](Operation *op, ArrayRef<IntervalAnalysisLattice *> results) {
      visits += op->getParentOfType<function::FuncDefOp>() == functions.front() ||
                isa<boolean::CmpOp, boolean::AssertOp>(op);
      if (isa<array::ReadArrayOp>(op)) {
        const auto &interval = results.front()->getValue().getScalarValue().getInterval();
        sawInitialRead |= interval == Interval::Degenerate(field, field.felt(7));
        sawExpandedRead |= interval == UnreducedInterval(7, 9).reduce(field);
      }
    }
    );
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod, [&](DataFlowAnalysis &candidate) {
      return &candidate == analysis;
    })));
    EXPECT_TRUE(sawInitialRead);
    EXPECT_EQ(sawExpandedRead, expands);
    unrelatedVisits.push_back(visits);
    expectValue(solver, functions.front().getArgument(0), UnreducedInterval(7, 7), false);
    expectValue(solver, fn.getArgument(2), UnreducedInterval(20, 20), false);
    expectValue(solver, fn.getArgument(1), UnreducedInterval(expands ? 11 : 13, 13), false);
  }
  ASSERT_EQ(unrelatedVisits.size(), 2U);
  EXPECT_EQ(unrelatedVisits[0], unrelatedVisits[1]);
}

// A copied unknown must overwrite a known destination tracked through a singleton range.
TEST_F(IntervalStorageTests, AggregateAssignmentsPreserveSingletonDefaults) {
  auto mod = parseModule(R"mlir(
!A = !array.type<1,2 x !felt.type>
!W = !pod.type<[@values: !A]>
module attributes {llzk.lang} {
  function.def @test(%source: !A, %assigned: !W, %i: index, %j: index) {
    %zero = arith.constant 0 : index
    %seven = felt.const 7
    %nine = felt.const 9
    array.write %source[%i, %j] = %nine : !A, !felt.type
    %old = pod.read %assigned[@values] : !W, !A
    array.write %old[%i, %zero] = %seven : !A, !felt.type
    pod.write %assigned[@values] = %old : !W, !A
    pod.write %assigned[@values] = %source : !W, !A
    %copied = pod.read %assigned[@values] : !W, !A
    %value = array.read %copied[%i, %zero] : !A, !felt.type
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
    SourceRefIndex values(StringAttr::get(&ctx, "values"));
    expectStored(
        analysis,
        SourceRef(
            fn.getArgument(1), {values, SourceRefIndex::forArrayDimension(1), SourceRefIndex(0)}
        ),
        Interval::Entire(field)
    );
    auto read = *fn.getOps<array::ReadArrayOp>().begin();
    expectValue(solver, read.getResult(), UnreducedInterval(field.zero(), field.maxVal()));
  });
}

// Writes following a region cannot change a row extracted or inserted inside it.
TEST_F(IntervalStorageTests, NestedSubarrayCopiesExcludeLaterWrites) {
  auto mod = parseModule(R"mlir(
!M = !array.type<2,1 x !felt.type>
!R = !array.type<1 x !felt.type>
module attributes {llzk.lang} {
  function.def @test() {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %five = felt.const 5
    %seven = felt.const 7
    %nine = felt.const 9
    %matrix = array.new : !M
    %row = array.new %seven : !R
    array.write %row[%zero] = %five : !R, !felt.type
    %target = array.new : !M
    scf.execute_region {
      %copy = array.extract %matrix[%one] : !M
      array.insert %target[%one] = %row : !M, !R
      %element = array.read %copy[%zero] : !R, !felt.type
      scf.yield
    }
    array.write %matrix[%one, %zero] = %nine : !M, !felt.type
    array.write %row[%zero] = %nine : !R, !felt.type
    %inserted = array.read %target[%one, %zero] : !M, !felt.type
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto region = *fn.getOps<scf::ExecuteRegionOp>().begin();
  auto extracted = *region.getRegion().front().getOps<array::ReadArrayOp>().begin();
  auto inserted = *fn.getOps<array::ReadArrayOp>().begin();
  run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    expectValue(solver, extracted.getResult(), Interval::Entire(field).firstUnreduced());
    expectValue(solver, inserted.getResult(), UnreducedInterval(5, 5));
  });
}

// Only storage carried into the next iteration can expose a later write to an extract.
TEST_F(IntervalStorageTests, NestedExtractDistinguishesLoopCarriedStorage) {
  auto mod = parseModule(R"mlir(
!M = !array.type<1,1 x !felt.type>
!R = !array.type<1 x !felt.type>
module attributes {llzk.lang} {
  function.def @test(%limit: index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %five = felt.const 5
    %seven = felt.const 7
    %nine = felt.const 9
    %matrix = array.new %five : !M
    scf.for %i = %zero to %limit step %one {
      %local = array.new %five : !M
      scf.execute_region {
        %row = array.extract %matrix[%zero] : !M
        %element = array.read %row[%zero] : !R, !felt.type
        %localRow = array.extract %local[%zero] : !M
        %localElement = array.read %localRow[%zero] : !R, !felt.type
        scf.yield
      }
      array.write %matrix[%zero, %zero] = %seven : !M, !felt.type
      array.write %local[%zero, %zero] = %seven : !M, !felt.type
    }
    array.write %matrix[%zero, %zero] = %nine : !M, !felt.type
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto loop = *fn.getOps<scf::ForOp>().begin();
    auto region = *loop.getBody()->getOps<scf::ExecuteRegionOp>().begin();
    auto reads = llvm::to_vector(region.getRegion().front().getOps<array::ReadArrayOp>());
    ASSERT_EQ(reads.size(), 2u);
    expectValue(solver, reads[0].getResult(), UnreducedInterval(5, 7));
    expectValue(solver, reads[1].getResult(), UnreducedInterval(5, 5));
  });
}

// A CFG backedge can expose a later write on subsequent entries to the copy's block.
TEST_F(IntervalStorageTests, SubarraySnapshotsAcrossBlockBackedges) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  for (bool backedge : {false, true}) {
    SCOPED_TRACE(backedge);
    std::string source = R"mlir(
!M = !array.type<1,2 x !felt.type>
!R = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  function.def @test(%repeat: i1) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %five = felt.const 5
    %nine = felt.const 9
    %matrix = array.new : !M
    array.write %matrix[%zero, %zero] = %five : !M, !felt.type
    scf.execute_region {
      cf.br ^body
    ^body:
      %row = array.extract %matrix[%zero] : !M
      %known = array.read %row[%zero] : !R, !felt.type
      %unknown = array.read %row[%one] : !R, !felt.type
      array.write %matrix[%zero, %zero] = %nine : !M, !felt.type
      cf.br ^write
    ^write:
      array.write %matrix[%zero, %one] = %nine : !M, !felt.type
      // BRANCH
    ^done:
      scf.yield
    }
    function.return
  }
}
)mlir";
    source.replace(
        source.find("// BRANCH"), StringRef("// BRANCH").size(),
        backedge ? "cf.cond_br %repeat, ^body, ^done" : "cf.br ^done"
    );
    auto mod = parseModule(source);
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto region = *fn.getOps<scf::ExecuteRegionOp>().begin();
    auto &body = *std::next(region.getRegion().begin());
    auto reads = llvm::to_vector(body.getOps<array::ReadArrayOp>());
    ASSERT_EQ(reads.size(), 2u);
    run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
      expectValue(solver, reads[0].getResult(), UnreducedInterval(5, backedge ? 9 : 5));
      expectValue(solver, reads[1].getResult(), Interval::Entire(field).firstUnreduced());
    });
  }
}

TEST_F(IntervalStorageTests, SubarraySnapshotPreservesBypassedCFGWrite) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  auto mod = parseModule(R"mlir(
!M = !array.type<1,2 x !felt.type>
!R = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  function.def @test(%condition: i1) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seven = felt.const 7
    %matrix = array.new : !M
    scf.execute_region {
      cf.cond_br %condition, ^write, ^done
    ^write:
      array.write %matrix[%zero, %zero] = %seven : !M, !felt.type
      cf.br ^done
    ^done:
      array.write %matrix[%zero, %one] = %seven : !M, !felt.type
      scf.yield
    }
    %row = array.extract %matrix[%zero] : !M
    %optional = array.read %row[%zero] : !R, !felt.type
    %definite = array.read %row[%one] : !R, !felt.type
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto reads = llvm::to_vector(fn.getOps<array::ReadArrayOp>());
    ASSERT_EQ(reads.size(), 2u);
    expectValue(solver, reads[0].getResult(), Interval::Entire(field).firstUnreduced());
    expectValue(solver, reads[1].getResult(), UnreducedInterval(7, 7));
  });
}

TEST_F(IntervalStorageTests, ExtractedStaticRowStaysSparse) {
  auto mod = parseModule(R"mlir(
!Matrix = !array.type<1,256 x i1>
!Row = !array.type<256 x i1>
module attributes {llzk.lang} {
  function.def @test(%column: index) -> i1 {
    %zero = arith.constant 0 : index
    %last = arith.constant 255 : index
    %true = arith.constant true
    %matrix = array.new : !Matrix
    array.write %matrix[%zero, %column] = %true : !Matrix, i1
    %row = array.extract %matrix[%zero] : !Matrix
    %cell = array.read %row[%last] : !Row, i1
    function.return %cell : i1
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto row = *fn.getOps<array::ExtractArrayOp>().begin();
  auto read = *fn.getOps<array::ReadArrayOp>().begin();
  auto checkRow = [&](unsigned expectedWrites) {
    run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
      SourceRef rowRoot(row->getResult(0));
      auto copiedCells = llvm::count_if(analysis.getWriteResults(), [&](const auto &entry) {
        return entry.first.isValidPrefix(rowRoot);
      });
      EXPECT_EQ(copiedCells, expectedWrites);
      expectValue(solver, read.getResult(), UnreducedInterval(0, 1));
    });
  };
  checkRow(1);
  (*fn.getOps<array::WriteArrayOp>().begin()).erase();
  checkRow(0);
}

// Only written indices need storage entries when a conditional array is copied into a POD.
TEST_F(IntervalStorageTests, ConditionalArrayDefaultsStaySparse) {
  auto mod = parseModule(R"mlir(
!Flags = !array.type<256 x i1>
!P = !pod.type<[@flags: !Flags]>
module attributes {llzk.lang} {
  function.def @test(%condition: i1) -> (i1, i1, i1, i1) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %three = arith.constant 3 : index
    %true = arith.constant true
    %left = array.new : !Flags
    %right = array.new : !Flags
    array.write %left[%zero] = %true : !Flags, i1
    array.write %right[%zero] = %true : !Flags, i1
    array.write %left[%one] = %true : !Flags, i1
    %chosen = scf.if %condition -> (!Flags) {
      scf.yield %left : !Flags
    } else {
      scf.yield %right : !Flags
    }
    %initial = array.new : !Flags
    array.write %initial[%two] = %true : !Flags, i1
    %copy = pod.new { @flags = %initial } : !P
    pod.write %copy[@flags] = %chosen : !P, !Flags
    %flags = pod.read %copy[@flags] : !P, !Flags
    %known = array.read %flags[%zero] : !Flags, i1
    %maybe = array.read %flags[%one] : !Flags, i1
    %overwritten = array.read %flags[%two] : !Flags, i1
    %unwritten = array.read %flags[%three] : !Flags, i1
    function.return %known, %maybe, %overwritten, %unwritten : i1, i1, i1, i1
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto values = fn.getBody().front().getTerminator()->getOperands();
  run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
    expectValue(solver, values[0], UnreducedInterval(1, 1));
    expectValue(solver, values[1], UnreducedInterval(0, 1));
    expectValue(solver, values[2], UnreducedInterval(0, 1));
    expectValue(solver, values[3], UnreducedInterval(0, 1));
    // The pod.read owns a copy of at most the three materialized destination cells.
    auto read = *fn.getOps<pod::ReadPodOp>().begin();
    SourceRef copy(read->getResult(0));
    const auto &writes = analysis.getWriteResults();
    auto copiedCells =
        llvm::count_if(writes, [&](const auto &entry) { return entry.first.isValidPrefix(copy); });
    EXPECT_LE(copiedCells, 3);
    // Four written backing cells, two conditional result cells and three POD cells.
    EXPECT_LE(writes.size() - copiedCells, 9u);
  });
}

// An inserted row contributes its written leaf and the unknown value of its unwritten leaf.
TEST_F(IntervalStorageTests, InsertedRowIncludesUnwrittenLeaves) {
  auto mod = parseModule(R"mlir(
!M = !array.type<2,2 x !felt.type>
!R = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  function.def @test(%row: !R) -> (!felt.type, !felt.type, !felt.type) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seven = felt.const 7
    %nine = felt.const 9
    %matrix = array.new %seven, %seven, %seven, %seven : !M
    array.write %row[%zero] = %nine : !R, !felt.type
    array.insert %matrix[%one] = %row : !M, !R
    %written = array.read %matrix[%one, %zero] : !M, !felt.type
    %unwritten = array.read %matrix[%one, %one] : !M, !felt.type
    %disjoint = array.read %matrix[%zero, %one] : !M, !felt.type
    function.return %written, %unwritten, %disjoint : !felt.type, !felt.type, !felt.type
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto checkReads = [&](function::ReturnOp ret, DataFlowSolver &solver) {
    auto values = ret->getOperands();
    expectValue(solver, values[0], UnreducedInterval(7, 9));
    expectValue(solver, values[1], Interval::Entire(field).firstUnreduced());
    expectValue(solver, values[2], UnreducedInterval(7, 7));
  };
  run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    checkReads(*fn.getOps<function::ReturnOp>().begin(), solver);
  });

  // The initializer executes first. Listing the insert block first makes the solver discover
  // destination cells after the insert has subscribed to their storage.
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  auto delayed = parseModule(R"mlir(
!M = !array.type<2,2 x !felt.type>
!R = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  function.def @test(%row: !R, %matrix: !M) -> (!felt.type, !felt.type, !felt.type) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seven = felt.const 7
    %nine = felt.const 9
    cf.br ^init
  ^insert:
    array.write %row[%zero] = %nine : !R, !felt.type
    array.insert %matrix[%one] = %row : !M, !R
    %written = array.read %matrix[%one, %zero] : !M, !felt.type
    %unwritten = array.read %matrix[%one, %one] : !M, !felt.type
    %disjoint = array.read %matrix[%zero, %one] : !M, !felt.type
    function.return %written, %unwritten, %disjoint : !felt.type, !felt.type, !felt.type
  ^init:
    array.write %matrix[%zero, %zero] = %seven : !M, !felt.type
    array.write %matrix[%zero, %one] = %seven : !M, !felt.type
    array.write %matrix[%one, %zero] = %seven : !M, !felt.type
    array.write %matrix[%one, %one] = %seven : !M, !felt.type
    cf.br ^insert
  }
}
)mlir");
  ASSERT_TRUE(delayed);
  auto delayedFn = *delayed->getOps<function::FuncDefOp>().begin();
  auto insert = *delayedFn.getOps<array::InsertArrayOp>().begin();
  auto matrix = delayedFn.getArgument(1);
  bool destinationVisited = false;
  bool sawInsertBeforeWrite = false;
  bool revisitedAfterWrite = false;
  runObserved(*delayed, [&](Operation *op, IntervalDataFlowAnalysis &, DataFlowSolver &) {
    if (auto write = dyn_cast<array::WriteArrayOp>(op); write && write.getArrRef() == matrix) {
      destinationVisited = true;
    }
    if (op == insert) {
      if (destinationVisited) {
        revisitedAfterWrite = true;
      } else {
        sawInsertBeforeWrite = true;
      }
    }
  }, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    EXPECT_TRUE(sawInsertBeforeWrite);
    EXPECT_TRUE(revisitedAfterWrite);
    checkReads(*delayedFn.getOps<function::ReturnOp>().begin(), solver);
  });
}

// Both the select and the parallel CFG edges change their selected pod on the second iteration.
TEST_F(IntervalStorageTests, WideningSelectorsRevisitAggregateReads) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@v: !felt.type]>
module attributes {llzk.lang} {
  function.def @test() {
    %true = arith.constant true
    %false = arith.constant false
    %two = felt.const 2
    %five = felt.const 5
    %left = pod.new { @v = %two } : !P
    %right = pod.new { @v = %five } : !P
    scf.execute_region {
      cf.br ^loop(%true : i1)
    ^loop(%first: i1):
      %selected = arith.select %first, %left, %right : !P
      %fromSelect = pod.read %selected[@v] : !P, !felt.type
      cf.cond_br %first, ^read(%left : !P), ^read(%right : !P)
    ^read(%forwarded: !P):
      %fromBranch = pod.read %forwarded[@v] : !P, !felt.type
      cf.cond_br %first, ^again, ^done
    ^again:
      cf.br ^loop(%false : i1)
    ^done:
      scf.yield
    }
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  ASSERT_TRUE(succeeded(verify(*mod)));

  // Let constant propagation and interval analysis discover the backedge in the same run.
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  solver.load<IntervalDataFlowAnalysis>(llvm::CreateZ3Solver(), field, false, true);
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto region = *fn.getOps<scf::ExecuteRegionOp>().begin();
  auto reads = llvm::to_vector(region.getRegion().getOps<pod::ReadPodOp>());
  ASSERT_EQ(reads.size(), 2u);
  for (auto read : reads) {
    SCOPED_TRACE(debug::toStringOne(*read));
    expectValue(solver, read.getResult(), UnreducedInterval(2, 5));
  }
}

/// Each form selects the same SSA operand twice or two different backing allocations.
constexpr StringLiteral conditionalAggregateSelections[] = {
    R"mlir(%selected = scf.if %condition -> (!T) {
      scf.yield %lhs : !T
    } else {
      scf.yield OTHER : !T
    })mlir",
    R"mlir(%selected = scf.index_switch %selector -> !T
    case 0 { scf.yield %lhs : !T }
    default { scf.yield OTHER : !T })mlir",
    R"mlir(%selected = scf.execute_region -> !T {
      cf.cond_br %condition, ^left, ^right
    ^left:
      scf.yield %lhs : !T
    ^right:
      scf.yield OTHER : !T
    })mlir",
};

void IntervalStorageTests::checkConditionalArrayMutation(
    StringRef mutation, int64_t replacement, StringRef observed
) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  for (StringRef selection : conditionalAggregateSelections) {
    SCOPED_TRACE(selection.str());
    for (bool sameMatrix : {false, true}) {
      SCOPED_TRACE(sameMatrix ? "same matrix" : "distinct matrices");
      std::string source = R"mlir(
!T = !array.type<2,2 x !felt.type>
!R = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  function.def @test(%condition: i1, %selector: index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %five = felt.const 5
    %seven = felt.const 7
    %replacement = felt.const REPLACEMENT
    %eleven = felt.const 11
    %lhs = array.new : !T
    %rhs = array.new : !T
    array.write %lhs[%zero, %zero] = %five : !T, !felt.type
    array.write %rhs[%zero, %zero] = %eleven : !T, !felt.type
    array.write %lhs[%one, %zero] = %seven : !T, !felt.type
    // SELECT
    // MUTATE
    %merged = array.read OBSERVED[%zero, %zero] : !T, !felt.type
    %left = array.read %lhs[%zero, %zero] : !T, !felt.type
    %right = array.read %rhs[%zero, %zero] : !T, !felt.type
    %leftUnwritten = array.read %lhs[%zero, %one] : !T, !felt.type
    %rightUnwritten = array.read %rhs[%zero, %one] : !T, !felt.type
    %untouched = array.read %lhs[%one, %zero] : !T, !felt.type
    function.return
  }
}
)mlir";
      source.replace(
          source.find("REPLACEMENT"), StringRef("REPLACEMENT").size(), std::to_string(replacement)
      );
      source.replace(source.find("// SELECT"), StringRef("// SELECT").size(), selection.str());
      source.replace(source.find("// MUTATE"), StringRef("// MUTATE").size(), mutation.str());
      source.replace(source.find("OBSERVED"), StringRef("OBSERVED").size(), observed.str());
      source.replace(source.find("OTHER"), StringRef("OTHER").size(), sameMatrix ? "%lhs" : "%rhs");
      auto mod = parseModule(source);
      ASSERT_TRUE(mod);
      auto fn = *mod->getOps<function::FuncDefOp>().begin();
      auto reads = llvm::to_vector(fn.getOps<array::ReadArrayOp>());
      ASSERT_EQ(reads.size(), 6u);
      run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
        const int64_t rightInitial = 11;
        auto [rightMin, rightMax] = std::minmax(rightInitial, replacement);
        expectValue(
            solver, reads[0].getResult(), UnreducedInterval(5, sameMatrix ? replacement : rightMax)
        );
        expectValue(solver, reads[1].getResult(), UnreducedInterval(5, replacement));
        expectValue(
            solver, reads[2].getResult(),
            sameMatrix ? UnreducedInterval(rightInitial, rightInitial)
                       : UnreducedInterval(rightMin, rightMax)
        );
        // Only a unique target is guaranteed to initialize its previously unwritten element.
        auto unknown = Interval::Entire(field).firstUnreduced();
        expectValue(
            solver, reads[3].getResult(),
            sameMatrix ? UnreducedInterval(replacement, replacement) : unknown
        );
        expectValue(solver, reads[4].getResult(), unknown);
        expectValue(solver, reads[5].getResult(), UnreducedInterval(7, 7));
      });
    }
  }
}

TEST_F(IntervalStorageTests, InsertThroughConditionalArrayUpdatesYieldedAllocations) {
  constexpr StringLiteral inserts[] = {
      "array.insert %selected",
      R"mlir(%forwarded = scf.for %i = %zero to %one step %one
        iter_args(%carry = %selected) -> (!T) {
      scf.yield %carry : !T
    }
    array.insert %forwarded)mlir",
      R"mlir(%forwarded = scf.while (%carry = %selected, %again = %condition)
        : (!T, i1) -> (!T) {
      scf.condition(%again) %carry : !T
    } do {
    ^bb0(%current: !T):
      %stop = arith.constant false
      scf.yield %current, %stop : !T, i1
    }
    array.insert %forwarded)mlir",
  };
  for (StringRef insert : inserts) {
    SCOPED_TRACE(insert.str());
    std::string mutation = "%row = array.new %replacement, %replacement : !R\n    ";
    mutation += insert.str();
    mutation += "[%zero] = %row : !T, !R";
    checkConditionalArrayMutation(mutation, 13);
  }
}

TEST_F(IntervalStorageTests, ScalarWriteThroughConditionalArrayUpdatesYieldedAllocations) {
  checkConditionalArrayMutation(
      R"mlir(
    array.write %selected[%zero, %zero] = %replacement : !T, !felt.type
    array.write %selected[%zero, %one] = %replacement : !T, !felt.type
)mlir",
      9
  );
}

TEST_F(IntervalStorageTests, ScalarWriteThroughForwardedConditionalArray) {
  checkConditionalArrayMutation(
      R"mlir(
    %forwarded = scf.for %i = %zero to %one step %one
        iter_args(%carry = %selected) -> (!T) {
      scf.yield %carry : !T
    }
    array.write %forwarded[%zero, %zero] = %replacement : !T, !felt.type
    array.write %forwarded[%zero, %one] = %replacement : !T, !felt.type
)mlir",
      13, "%forwarded"
  );
}

TEST_F(IntervalStorageTests, ScalarWriteThroughSelectedStaticArrays) {
  auto mod = parseModule(R"mlir(
!A = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  function.def @test(%condition: i1) {
    %zero = arith.constant 0 : index
    %five = felt.const 5
    %nine = felt.const 9
    %left = array.new : !A
    %right = array.new : !A
    array.write %left[%zero] = %five : !A, !felt.type
    array.write %right[%zero] = %five : !A, !felt.type
    %selected = arith.select %condition, %left, %right : !A
    array.write %selected[%zero] = %nine : !A, !felt.type
    %value = array.read %selected[%zero] : !A, !felt.type
    %lhs = array.read %left[%zero] : !A, !felt.type
    %rhs = array.read %right[%zero] : !A, !felt.type
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto reads = llvm::to_vector(fn.getOps<array::ReadArrayOp>());
    ASSERT_EQ(reads.size(), 3u);
    for (auto read : reads) {
      expectValue(solver, read.getResult(), UnreducedInterval(5, 9));
    }
  });
}

TEST_F(IntervalStorageTests, PodWriteThroughConditionalResultUpdatesYieldedObjects) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  for (StringRef selection : conditionalAggregateSelections) {
    SCOPED_TRACE(selection.str());
    for (bool samePod : {false, true}) {
      SCOPED_TRACE(samePod ? "same POD" : "distinct PODs");
      std::string source = R"mlir(
!Child = !pod.type<[@n: !felt.type]>
!T = !pod.type<[@v: !felt.type, @fresh: !felt.type, @child: !Child]>
module attributes {llzk.lang} {
  function.def @test(%condition: i1, %selector: index) {
    %seven = felt.const 7
    %nine = felt.const 9
    %old = pod.new { @n = %seven } : !Child
    %new = pod.new { @n = %nine } : !Child
    %lhs = pod.new { @v = %seven, @child = %old } : !T
    %rhs = pod.new { @v = %seven, @child = %old } : !T
    // SELECT
    pod.write %selected[@v] = %nine : !T, !felt.type
    pod.write %selected[@fresh] = %nine : !T, !felt.type
    pod.write %selected[@child] = %new : !T, !Child
    %merged = pod.read %selected[@v] : !T, !felt.type
    %left = pod.read %lhs[@v] : !T, !felt.type
    %right = pod.read %rhs[@v] : !T, !felt.type
    %leftFresh = pod.read %lhs[@fresh] : !T, !felt.type
    %rightFresh = pod.read %rhs[@fresh] : !T, !felt.type
    %leftChild = pod.read %lhs[@child] : !T, !Child
    %rightChild = pod.read %rhs[@child] : !T, !Child
    %leftNested = pod.read %leftChild[@n] : !Child, !felt.type
    %rightNested = pod.read %rightChild[@n] : !Child, !felt.type
    %selectedFresh = pod.read %selected[@fresh] : !T, !felt.type
    function.return
  }
}
)mlir";
      source.replace(source.find("// SELECT"), StringRef("// SELECT").size(), selection.str());
      source.replace(source.find("OTHER"), StringRef("OTHER").size(), samePod ? "%lhs" : "%rhs");
      auto mod = parseModule(source);
      ASSERT_TRUE(mod);
      auto fn = *mod->getOps<function::FuncDefOp>().begin();
      SmallVector<Value> reads;
      for (auto read : fn.getOps<pod::ReadPodOp>()) {
        if (llvm::isa<felt::FeltType>(read.getType())) {
          reads.push_back(read.getResult());
        }
      }
      ASSERT_EQ(reads.size(), 8u);
      run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
        UnreducedInterval updated(7, 9), right(7, samePod ? 7 : 9);
        auto unknown = Interval::Entire(field).firstUnreduced();
        expectValue(solver, reads[0], updated);
        expectValue(solver, reads[1], updated);
        expectValue(solver, reads[2], right);
        // A unique backing definitely receives the write to its previously unwritten field.
        expectValue(solver, reads[3], samePod ? UnreducedInterval(9, 9) : unknown);
        expectValue(solver, reads[4], unknown);
        // The later read copies the new child if both arms selected the left POD.
        expectValue(solver, reads[5], samePod ? UnreducedInterval(9, 9) : updated);
        expectValue(solver, reads[6], right);
        expectValue(solver, reads[7], UnreducedInterval(9, 9));
      });
    }
  }
}

TEST_F(IntervalStorageTests, InsertsThroughLoopArraysUpdateTheirBackingAllocations) {
  for (bool useWhile : {false, true}) {
    SCOPED_TRACE(useWhile ? "scf.while" : "scf.for");
    std::string source = R"mlir(
!M = !array.type<3,1 x !felt.type>
!R = !array.type<1 x !felt.type>
module attributes {llzk.lang} {
  function.def @test(%count: index, %enter: i1) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %five = felt.const 5
    %seven = felt.const 7
    %nine = felt.const 9
    %eleven = felt.const 11
    %thirteen = felt.const 13
    %first = array.new %five, %seven, %five : !M
    %second = array.new %eleven, %seven, %eleven : !M
    %alternate = array.new %five, %seven, %thirteen : !M
    %bodyRow = array.new %nine : !R
    %resultRow = array.new %thirteen : !R
    // LOOP
    array.insert %result[%zero] = %resultRow : !M, !R
    // The third result is the second matrix on zero trips and the alternate otherwise.
    array.insert %candidate[%two] = %bodyRow : !M, !R
    %bodyWrite = array.read %first[%zero, %zero] : !M, !felt.type
    %bodyDisjoint = array.read %first[%one, %zero] : !M, !felt.type
    %resultWrite = array.read %second[%zero, %zero] : !M, !felt.type
    %resultDisjoint = array.read %second[%one, %zero] : !M, !felt.type
    %zeroTrips = array.read %second[%two, %zero] : !M, !felt.type
    %nonzeroTrips = array.read %alternate[%two, %zero] : !M, !felt.type
    function.return
  }
}
)mlir";
    source.replace(
        source.find("// LOOP"), StringRef("// LOOP").size(),
        useWhile ? R"mlir(%no = arith.constant false
    %fromBody, %result, %candidate = scf.while
        (%c = %second, %a = %first, %b = %second, %more = %enter)
        : (!M, !M, !M, i1) -> (!M, !M, !M) {
      scf.condition(%more) %a, %b, %c : !M, !M, !M
    } do {
    ^bb0(%left: !M, %right: !M, %previous: !M):
      array.insert %left[%zero] = %bodyRow : !M, !R
      scf.yield %alternate, %left, %right, %no : !M, !M, !M, i1
    })mlir"
                 : R"mlir(%fromBody, %result, %candidate = scf.for %i = %zero to %count step %one
        iter_args(%left = %first, %right = %second, %previous = %second) -> (!M, !M, !M) {
      array.insert %left[%zero] = %bodyRow : !M, !R
      scf.yield %left, %right, %alternate : !M, !M, !M
    })mlir"
    );
    auto mod = parseModule(source);
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto reads = llvm::to_vector(fn.getOps<array::ReadArrayOp>());
    ASSERT_EQ(reads.size(), 6u);
    run(*mod, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
      expectValue(solver, reads[0].getResult(), UnreducedInterval(5, 9));
      expectValue(solver, reads[1].getResult(), UnreducedInterval(7, 7));
      expectValue(solver, reads[2].getResult(), UnreducedInterval(11, 13));
      expectValue(solver, reads[3].getResult(), UnreducedInterval(7, 7));
      expectValue(solver, reads[4].getResult(), UnreducedInterval(9, 11));
      expectValue(solver, reads[5].getResult(), UnreducedInterval(9, 13));
    });
  }
}

// Writes must revisit initialized concrete and ranged readers in the same storage group.
TEST_F(IntervalStorageTests, IndexedWritesNotifyOverlappingReaders) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  for (bool rangedWrite : {false, true}) {
    SCOPED_TRACE(rangedWrite ? "ranged write" : "concrete write");
    auto mod = parseModule(R"mlir(
!A = !array.type<2,2 x !felt.type>
module attributes {llzk.lang} {
  function.def @test(%array: !A, %unrelated: !A, %index: index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seven = felt.const 7
    %nine = felt.const 9
    %eleven = felt.const 11
    array.write %array[%zero, %zero] = %seven : !A, !felt.type
    array.write %array[%one, %zero] = %seven : !A, !felt.type
    array.write %array[%zero, %one] = %eleven : !A, !felt.type
    array.write %unrelated[%zero, %zero] = %eleven : !A, !felt.type
    // Execute the writer before the readers, but list the readers first for analysis.
    scf.execute_region {
      cf.br ^write
    ^read:
      %first = array.read %array[%zero, %zero] : !A, !felt.type
      %second = array.read %array[%one, %zero] : !A, !felt.type
      %dynamic = array.read %array[%index, %zero] : !A, !felt.type
      %duplicate = array.read %array[%zero, %zero] : !A, !felt.type
      %other = array.read %array[%zero, %one] : !A, !felt.type
      %independent = array.read %unrelated[%zero, %zero] : !A, !felt.type
      scf.yield
    ^write:
      array.write %array[%index, %zero] = %nine : !A, !felt.type
      cf.br ^read
    }
    function.return
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto region = *fn.getOps<scf::ExecuteRegionOp>().begin();
    auto lateWrite = *region.getRegion().getOps<array::WriteArrayOp>().begin();
    if (!rangedWrite) {
      lateWrite.setOperand(1, lateWrite.getIndices()[1]);
    }
    auto reads = llvm::to_vector(region.getRegion().getOps<array::ReadArrayOp>());
    llvm::DenseSet<Operation *> initialReaders, notifiedReaders;
    bool sawWrite = false;
    runObserved(*mod, [&](Operation *op, IntervalDataFlowAnalysis &, DataFlowSolver &) {
      if (op == lateWrite.getOperation()) {
        sawWrite = true;
      } else if (isa<array::ReadArrayOp>(op)) {
        (sawWrite ? notifiedReaders : initialReaders).insert(op);
      }
    }, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
      EXPECT_TRUE(sawWrite);
      EXPECT_EQ(initialReaders.size(), reads.size());
      const bool overlaps[] = {true, rangedWrite, true, true, false, false};
      SmallVector<UnreducedInterval> expected {{7, 9},   {7, rangedWrite ? 9 : 7},
                                               {7, 9},   {7, 9},
                                               {11, 11}, {11, 11}};
      ASSERT_EQ(reads.size(), expected.size());
      for (auto [read, bounds, shouldNotify] : llvm::zip_equal(reads, expected, overlaps)) {
        SCOPED_TRACE(debug::toStringOne(*read));
        EXPECT_EQ(notifiedReaders.contains(read), shouldNotify);
        expectValue(solver, read.getResult(), bounds);
      }
    });
  }
}

// Root buckets must retain concrete and ranged prefix subscriptions before any leaf exists.
TEST_F(IntervalStorageTests, IndexedWritesNotifyAggregatePrefixesAcrossRoots) {
  constexpr unsigned count = 64;
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  for (bool rangedWrite : {false, true}) {
    SCOPED_TRACE(rangedWrite ? "ranged write" : "concrete write");
    std::string source;
    llvm::raw_string_ostream os(source);
    os << R"mlir(
!P = !pod.type<[@value: !felt.type]>
!A = !array.type<2,1 x !felt.type>
!W = !pod.type<[@child: !array.type<1 x !felt.type>]>
module attributes {llzk.lang} {
  function.def @test(%index: index)mlir";
    for (unsigned i = 0; i < count; i += 2) {
      os << ", %root" << i << ": !A";
    }
    os << R"mlir() {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %zeroFelt = felt.const 0
    %seven = felt.const 7
    %nine = felt.const 9
    %input = pod.new { @value = %seven } : !P
)mlir";
    for (unsigned i = 0; i < count; ++i) {
      if (i % 2 != 0) {
        os << "    %root" << i << " = array.new : !A\n";
      }
      os << "    %value" << i << " = felt.const " << i + 7 << "\n";
    }
    // The copies subscribe before the solver visits the initializer block. The addition
    // then propagates the independent input's widening after those copies have caught up.
    os << "    scf.execute_region {\n      cf.br ^initialize\n    ^copies:\n";
    os << "      %read = pod.read %input[@value] : !P, !felt.type\n"
          "      %updated = felt.add %read, %zeroFelt\n"
          "      array.write %root0["
       << (rangedWrite ? "%index" : "%zero") << ", %zero] = %updated : !A, !felt.type\n";
    for (unsigned i = 0; i < count; ++i) {
      for (auto [name, index] :
           {std::pair {"left", "%zero"}, {"right", "%one"}, {"dynamic", "%index"}}) {
        os << "    %" << name << i << " = array.extract %root" << i << "[" << index << "] : !A\n";
      }
      for (StringRef name : {"left", "right", "dynamic"}) {
        os << "      %" << name << "Copy" << i << " = pod.new { @child = %" << name << i
           << " } : !W\n";
      }
    }
    os << "      scf.yield\n    ^initialize:\n";
    for (unsigned i = 0; i < count; ++i) {
      for (StringRef index : {"%zero", "%one"}) {
        os << "      array.write %root" << i << "[" << index << ", %zero] = %value" << i
           << " : !A, !felt.type\n";
      }
    }
    os << R"mlir(      pod.write %input[@value] = %nine : !P, !felt.type
      cf.br ^copies
    }
    function.return
  }
}
)mlir";
    auto mod = parseModule(source);
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto region = *fn.getOps<scf::ExecuteRegionOp>().begin();
    Block *initialize = region.getRegion().front().getTerminator()->getSuccessor(0);
    Block *consumers = initialize->getTerminator()->getSuccessor(0);
    auto firstWrite = *initialize->getOps<array::WriteArrayOp>().begin();
    auto update = *consumers->getOps<array::WriteArrayOp>().begin();
    auto copies = llvm::to_vector(consumers->getOps<pod::NewPodOp>());
    ASSERT_EQ(copies.size(), 3U * count);
    SourceRefIndex child(StringAttr::get(&ctx, "child"));
    SourceRefIndex value(0);
    llvm::DenseMap<Operation *, unsigned> visits, initialVisits;
    bool sawFirstWrite = false;
    runObserved(
        *mod, [&](Operation *op, IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
      if (op->getBlock() == consumers && isa<pod::NewPodOp>(op)) {
        ++visits[op];
      } else if (op == firstWrite && !sawFirstWrite) {
        sawFirstWrite = true;
        EXPECT_EQ(visits.size(), copies.size());
      } else if (op == update && initialVisits.empty()) {
        const auto *rhs = solver.lookupState<IntervalAnalysisLattice>(update.getRvalue());
        ASSERT_NE(rhs, nullptr);
        if (rhs->getValue().getScalarValue().getInterval() !=
            UnreducedInterval(7, 9).reduce(field)) {
          return;
        }
        initialVisits = visits;
        for (auto [i, copy] : llvm::enumerate(copies)) {
          SCOPED_TRACE(i);
          expectStored(
              analysis, SourceRef(copy->getResult(0), {child, value}),
              Interval::Degenerate(field, field.felt(static_cast<int>(i / 3 + 7)))
          );
        }
      }
    }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
      ASSERT_TRUE(sawFirstWrite);
      ASSERT_EQ(initialVisits.size(), copies.size());
      for (auto [i, copy] : llvm::enumerate(copies)) {
        SCOPED_TRACE(i);
        bool overlaps = i < 3 && (i != 1 || rangedWrite);
        int64_t low = static_cast<int64_t>(i) / 3 + 7;
        expectStored(
            analysis, SourceRef(copy->getResult(0), {child, value}),
            UnreducedInterval(low, overlaps ? 9 : low).reduce(field)
        );
        if (overlaps) {
          EXPECT_GT(visits[copy], initialVisits[copy]);
        } else {
          EXPECT_EQ(visits[copy], initialVisits[copy]);
        }
      }
    }
    );
  }
}

// A burst of writes needs bounded revisits, and a later burst must still refresh its consumers.
TEST_F(IntervalStorageTests, StorageNotificationsBoundRevisits) {
  constexpr unsigned count = 256;
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  for (bool delayWrites : {false, true}) {
    SCOPED_TRACE(delayWrites ? "copy before analyzed writes" : "copy after analyzed writes");
    std::string source;
    llvm::raw_string_ostream os(source);
    os << "!A = !array.type<" << count + 1 << R"mlir( x !felt.type>
!W = !pod.type<[@array: !A]>
module attributes {llzk.lang} {
  function.def @test(%array: !A) -> (!felt.type, !felt.type) {
    %seven = felt.const 7
    %two = felt.const 2
    %zero = felt.const 0
)mlir";
    for (unsigned i = 0; i < count; ++i) {
      os << "    %c" << i << " = arith.constant " << i << " : index\n";
    }
    os << "    %lateIndex = arith.constant " << count << R"mlir( : index
    cf.br ^burst
  ^burst:
)mlir";
    for (unsigned i = 0; i < count; ++i) {
      os << "    array.write %array[%c" << i << "] = %seven : !A, !felt.type\n";
    }
    os << R"mlir(    %sum = felt.add %seven, %two
    cf.br ^late
  ^consumer:
    %copy = pod.new { @array = %array } : !W
    %copied = pod.read %copy[@array] : !W, !A
    %first = array.read %copied[%c0] : !A, !felt.type
    %last = array.read %copied[%lateIndex] : !A, !felt.type
    function.return %first, %last : !felt.type, !felt.type
  ^late:
    %partial = felt.add %sum, %zero
    %nine = felt.add %partial, %zero
    array.write %array[%lateIndex] = %nine : !A, !felt.type
    cf.br ^consumer
  }
}
)mlir";
    auto mod = parseModule(source);
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    Block *burst = fn.getBody().front().getTerminator()->getSuccessor(0);
    Block *late = burst->getTerminator()->getSuccessor(0);
    Block *consumer = late->getTerminator()->getSuccessor(0);
    if (delayWrites) {
      // Discover the copy before the burst. The final addition lets those notifications drain
      // before the last write refines its cell to 9.
      burst->moveBefore(&fn.getBody(), fn.getBody().end());
    }
    auto lateWrite = *late->getOps<array::WriteArrayOp>().begin();
    auto copy = *consumer->getOps<pod::NewPodOp>().begin();
    auto returned = consumer->getTerminator()->getOperands();
    SourceRefIndex array(StringAttr::get(&ctx, "array"));
    unsigned writerVisits = 0, copyVisits = 0, readVisits = 0;
    bool sawLastRead = false, sawPreciseLateWrite = false;
    runObserved(
        *mod, [&](Operation *op, IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
      if (op == copy && copyVisits == 0) {
        EXPECT_EQ(writerVisits, delayWrites ? 0U : count);
      }
      writerVisits += isa<array::WriteArrayOp>(op);
      copyVisits += op == copy;
      readVisits += isa<array::ReadArrayOp, pod::ReadPodOp>(op);
      sawLastRead |= op == returned[1].getDefiningOp();
      if (op != lateWrite || sawPreciseLateWrite) {
        return;
      }
      const auto *rhs = solver.lookupState<IntervalAnalysisLattice>(lateWrite.getRvalue());
      ASSERT_NE(rhs, nullptr);
      if (rhs->getValue().getScalarValue().getInterval() !=
          Interval::Degenerate(field, field.felt(9))) {
        return;
      }
      // The late write has published 9, but the copy has only observed the initial burst.
      sawPreciseLateWrite = true;
      EXPECT_TRUE(sawLastRead);
      expectValue(solver, returned[0], UnreducedInterval(7, 7));
      expectValue(solver, returned[1], Interval::Entire(field).firstUnreduced());
      expectStored(
          analysis, SourceRef(copy->getResult(0), {array, SourceRefIndex(0)}),
          Interval::Degenerate(field, field.felt(7))
      );
    }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
      EXPECT_TRUE(sawPreciseLateWrite);
      expectValue(solver, returned[0], UnreducedInterval(7, 7));
      expectValue(solver, returned[1], UnreducedInterval(9, 9));
      expectStored(
          analysis, SourceRef(copy->getResult(0), {array, SourceRefIndex(count)}),
          Interval::Degenerate(field, field.felt(9))
      );
    }
    );
    // Allow scheduling variation without accepting work proportional to the square of count.
    EXPECT_LE(writerVisits, 4U * (count + 1));
    EXPECT_LE(copyVisits, 8U);
    EXPECT_LE(readVisits, 16U);
  }
}

// Large copies and concrete writes must avoid scanning every stored write or reader per leaf.
TEST_F(IntervalStorageTests, LargeConcreteAggregateCopies) {
  constexpr unsigned stressCount = 65536;
  for (unsigned count : {64U, stressCount}) {
    SCOPED_TRACE(count);
    std::string source;
    llvm::raw_string_ostream os(source);
    os << "!A = !array.type<" << count << R"mlir( x !felt.type>
!W = !pod.type<[@array: !A]>
module attributes {llzk.lang} {
  function.def @test(%array: !A) -> (!felt.type, !felt.type) {
    %seven = felt.const 7
    %nine = felt.const 9
)mlir";
    for (unsigned i = 0; i < count; ++i) {
      os << "    %c" << i << " = arith.constant " << i << " : index\n";
    }
    // The writes dominate every read through the whole-array view. Listing the reader block
    // first makes every source cell subscribe before the solver processes any write.
    os << R"mlir(
    scf.execute_region {
      cf.br ^write
    ^read:
)mlir";
    for (unsigned i = 0; i < count; ++i) {
      os << "      %read" << i << " = array.read %view[%c" << i << "] : !A, !felt.type\n";
    }
    os << "      scf.yield\n    ^write:\n";
    for (unsigned i = 0; i < count; ++i) {
      os << "      array.write %array[%c" << i << "] = " << (i % 2 == 0 ? "%seven" : "%nine")
         << " : !A, !felt.type\n";
    }
    os << R"mlir(
      %view = array.extract %array[] : !A
      cf.br ^read
    }
    %copy = pod.new { @array = %array } : !W
    %copied = pod.read %copy[@array] : !W, !A
    %first = array.read %copied[%c0] : !A, !felt.type
    %last = array.read %copied[%c)mlir"
       << count - 1 << R"mlir(] : !A, !felt.type
    function.return %first, %last : !felt.type, !felt.type
  }
}
)mlir";
    ctx.getOrLoadDialect<cf::ControlFlowDialect>();
    auto mod = parseModule(source);
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto copy = *fn.getOps<pod::NewPodOp>().begin();
    SourceRefIndex array(StringAttr::get(&ctx, "array"));
    auto region = *fn.getOps<scf::ExecuteRegionOp>().begin();
    auto reads = llvm::to_vector(region.getRegion().getOps<array::ReadArrayOp>());
    ASSERT_EQ(reads.size(), count);
    // Exercise source-reference analysis on the small case. At full scale the two mutable
    // aggregate reads own their storage and the scalar reads use literal indices.
    std::function<void(DataFlowSolver &)> seedReferences;
    if (count == stressCount) {
      seedReferences = [&](DataFlowSolver &solver) {
        auto view = *region.getRegion().getOps<array::ExtractArrayOp>().begin();
        auto copied = *fn.getOps<pod::ReadPodOp>().begin();
        for (auto result : {view->getResult(0), copied->getResult(0)}) {
          (void)solver.getOrCreateState<SourceRefLattice>(result)->setValue(SourceRef(result));
        }
        fn.walk([&](array::ReadArrayOp read) {
          auto index = read.getIndices().front().getDefiningOp<arith::ConstantIndexOp>();
          ASSERT_TRUE(index);
          auto root = llvm::cast<OpResult>(read.getArrRef());
          ASSERT_TRUE(root == view->getResult(0) || root == copied->getResult(0));
          (void)solver.getOrCreateState<SourceRefLattice>(read.getResult())
              ->setValue(SourceRef(root, {SourceRefIndex(index.value())}));
        });
      };
    }
    llvm::DenseSet<Operation *> initialReaders, notifiedReaders;
    bool sawWrite = false;
    runObserved(*mod, [&](Operation *op, IntervalDataFlowAnalysis &, DataFlowSolver &) {
      if (isa<array::WriteArrayOp>(op)) {
        sawWrite = true;
      } else if (op->getParentOp() == region.getOperation() && isa<array::ReadArrayOp>(op)) {
        (sawWrite ? notifiedReaders : initialReaders).insert(op);
      }
    }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
      EXPECT_EQ(initialReaders.size(), count);
      EXPECT_EQ(notifiedReaders.size(), count);
      for (unsigned i = 0; i < count; ++i) {
        SCOPED_TRACE(i);
        ASSERT_NO_FATAL_FAILURE(expectStored(
            analysis, SourceRef(copy->getResult(0), {array, SourceRefIndex(i)}),
            Interval::Degenerate(field, field.felt(i % 2 == 0 ? 7 : 9))
        ));
        const int expected = i % 2 == 0 ? 7 : 9;
        expectValue(solver, reads[i].getResult(), UnreducedInterval(expected, expected));
      }
      auto returned = fn.getBody().front().getTerminator()->getOperands();
      expectValue(solver, returned[0], UnreducedInterval(7, 7));
      expectValue(solver, returned[1], UnreducedInterval(9, 9));
    }, seedReferences);
  }
}

// Ranged copies should inspect only overlapping writes for each named POD field.
TEST_F(IntervalStorageTests, LargeRangedAggregateCopies) {
  constexpr unsigned count = 1024;
  std::string source;
  llvm::raw_string_ostream os(source);
  os << "!P = !pod.type<[";
  for (unsigned i = 0; i < count; ++i) {
    os << (i == 0 ? "" : ", ") << "@field" << i << ": !felt.type";
  }
  os << R"mlir(]>
!A = !array.type<2 x !P>
!W = !pod.type<[@pod: !P]>
module attributes {llzk.lang} {
  function.def @test(%array: !A, %index: index, %left: !P, %right: !P) -> (!felt.type, !felt.type) {
    %seven = felt.const 7
    %nine = felt.const 9
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
)mlir";
  for (unsigned i = 0; i < count; ++i) {
    os << "    pod.write %left[@field" << i << "] = %seven : !P, !felt.type\n"
       << "    pod.write %right[@field" << i << "] = %nine : !P, !felt.type\n";
  }
  os << R"mlir(
    array.write %array[%zero] = %left : !A, !P
    array.write %array[%one] = %right : !A, !P
    %selected = array.read %array[%index] : !A, !P
    %copy = pod.new { @pod = %selected } : !W
    %copied = pod.read %copy[@pod] : !W, !P
    %first = pod.read %copied[@field0] : !P, !felt.type
    %last = pod.read %copied[@field)mlir"
     << count - 1 << R"mlir(] : !P, !felt.type
    function.return %first, %last : !felt.type, !felt.type
  }
}
)mlir";
  auto mod = parseModule(source);
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto copy = *fn.getOps<pod::NewPodOp>().begin();
  SourceRefIndex pod(StringAttr::get(&ctx, "pod"));
  run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
    for (unsigned i = 0; i < count; ++i) {
      SCOPED_TRACE(i);
      SourceRefIndex member(StringAttr::get(&ctx, "field" + std::to_string(i)));
      ASSERT_NO_FATAL_FAILURE(expectStored(
          analysis, SourceRef(copy->getResult(0), {pod, member}),
          UnreducedInterval(7, 9).reduce(field)
      ));
    }
    for (Value returned : fn.getBody().front().getTerminator()->getOperands()) {
      expectValue(solver, returned, UnreducedInterval(7, 9));
    }
  });
}

// Copying two independent dynamic selections must preserve their separate value identities.
TEST_F(IntervalStorageTests, RangedAggregateCopiesKeepIndependentSymbols) {
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
!W = !pod.type<[@child: !P]>
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<2 x !P>, %i: index, %j: index, %input: !felt.type) {
    %left = array.read %array[%i] : !array.type<2 x !P>, !P
    %right = array.read %array[%j] : !array.type<2 x !P>, !P
    pod.write %left[@value] = %input : !P, !felt.type
    %leftCopy = pod.new { @child = %left } : !W
    %rightCopy = pod.new { @child = %right } : !W
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto copies = llvm::to_vector(fn.getOps<pod::NewPodOp>());
  SourceRef::Path path {
      SourceRefIndex(StringAttr::get(&ctx, "child")), SourceRefIndex(StringAttr::get(&ctx, "value"))
  };
  run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
    SmallVector<llvm::SMTExprRef> expressions;
    for (auto copy : copies) {
      SourceRef ref(copy->getResult(0), path);
      expectStored(analysis, ref, Interval::Entire(field));
      auto it = analysis.getWriteResults().find(ref);
      ASSERT_NE(it, analysis.getWriteResults().end());
      expressions.push_back(it->second.getExpr());
      ASSERT_NE(expressions.back(), nullptr);
    }
    EXPECT_FALSE(*expressions[0] == *expressions[1]);
  });
}

// Repeated aggregate values share leaf symbols only while their source storage is unchanged.
TEST_F(IntervalStorageTests, RangedAggregateCopiesPreserveSourceIdentity) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  for (unsigned selection : {0U, 1U, 2U, 3U, 4U, 5U, 6U}) {
    // Same SSA value, equivalent reads, independent reads, or source mutations before use.
    SCOPED_TRACE(selection);
    for (bool reverse : {false, true}) {
      SCOPED_TRACE(reverse ? "right copy first" : "left copy first");
      auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type, @other: !felt.type]>
!W = !pod.type<[@child: !P, @duplicate: !P, @ready: i1]>
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<2 x !P>, %i: index, %j: index, %input: !felt.type) {
    %early = arith.constant true
    cf.br ^initialize
  ^copies:
    %zero = arith.constant 0 : index
    %seed = array.read %array[%zero] : !array.type<2 x !P>, !P
    pod.write %seed[@value] = %input : !P, !felt.type
    pod.write %seed[@other] = %input : !P, !felt.type
    array.write %array[%zero] = %seed : !array.type<2 x !P>, !P
    %left = array.read %array[%i] : !array.type<2 x !P>, !P
    %right = array.read %array[%i] : !array.type<2 x !P>, !P
    %leftCopy = pod.new { @child = %left, @duplicate = %left, @ready = %early } : !W
    pod.write %left[@value] = %input : !P, !felt.type
    %rightCopy = pod.new { @child = %right, @duplicate = %right, @ready = %early } : !W
    function.return
  ^initialize:
    %late = arith.constant true
    cf.br ^copies
  }
}
)mlir");
      ASSERT_TRUE(mod);
      auto fn = *mod->getOps<function::FuncDefOp>().begin();
      Block *initialize = fn.getBody().front().getTerminator()->getSuccessor(0);
      Block *copyBlock = initialize->getTerminator()->getSuccessor(0);
      auto reads = llvm::to_vector(copyBlock->getOps<array::ReadArrayOp>());
      auto copies = llvm::to_vector(copyBlock->getOps<pod::NewPodOp>());
      auto interveningWrite = llvm::to_vector(copyBlock->getOps<pod::WritePodOp>()).back();
      // The solver discovers %late after visiting the copies. Delay one publication while
      // preserving the same-block paths between the reads, copies, and intervening write.
      copies[reverse ? 0 : 1]->setOperand(2, initialize->front().getResult(0));
      if (selection == 0 || selection == 3) {
        copies[1]->setOperand(0, reads[1].getResult());
        copies[1]->setOperand(1, reads[1].getResult());
      }
      if (selection == 2) {
        reads[2]->setOperand(1, fn.getArgument(2));
      }
      if (selection < 3) {
        interveningWrite.erase();
      } else if (selection >= 5) {
        interveningWrite->moveBefore(copies.front());
        if (selection == 6) {
          interveningWrite->setOperand(0, reads[2].getResult());
        }
      }
      SourceRefIndex child(StringAttr::get(&ctx, "child"));
      SourceRefIndex duplicate(StringAttr::get(&ctx, "duplicate"));
      SourceRefIndex value(StringAttr::get(&ctx, "value"));
      SourceRefIndex other(StringAttr::get(&ctx, "other"));
      llvm::DenseMap<Operation *, llvm::SMTExprRef> initial;
      llvm::DenseMap<Operation *, unsigned> visits;
      runObserved(*mod, [&](Operation *op, IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
        if (!isa<pod::NewPodOp>(op)) {
          return;
        }
        const auto &writes = analysis.getWriteResults();
        auto leaf = writes.find(SourceRef(op->getResult(0), {child, value}));
        if (leaf == writes.end()) {
          return;
        }
        if (initial.empty()) {
          EXPECT_EQ(op, copies[reverse ? 1 : 0].getOperation());
        }
        const auto *expr = leaf->second.getExpr();
        ASSERT_NE(expr, nullptr);
        auto first = initial.try_emplace(op, expr).first;
        EXPECT_EQ(first->second, expr);
        ++visits[op];
      }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
        ASSERT_EQ(initial.size(), copies.size());
        // Revisit both copies after both original symbols have been published.
        auto initialVisits = visits;
        for (auto copy : copies) {
          solver.enqueue({solver.getProgramPointAfter(copy), &analysis});
        }
        ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod, [](DataFlowAnalysis &) {
          return false;
        })));
        SmallVector<llvm::SMTExprRef> expressions;
        for (auto copy : copies) {
          EXPECT_GT(visits[copy], initialVisits[copy]);
          SourceRef ref(copy->getResult(0), {child, value});
          expectStored(analysis, ref, Interval::Entire(field));
          const auto *expr = analysis.getWriteResults().at(ref).getExpr();
          ASSERT_NE(expr, nullptr);
          EXPECT_EQ(expr, initial.lookup(copy));
          expressions.push_back(expr);
          EXPECT_EQ(
              expr, analysis.getWriteResults()
                        .at(SourceRef(copy->getResult(0), {duplicate, value}))
                        .getExpr()
          );
          const auto *otherExpr = analysis.getWriteResults()
                                      .at(SourceRef(copy->getResult(0), {child, other}))
                                      .getExpr();
          ASSERT_NE(otherExpr, nullptr);
          EXPECT_FALSE(*expr == *otherExpr);
        }
        // In case 4 the two row reads captured the same value. Mutating the first row
        // after copying it leaves both the earlier copy and the independent second row intact.
        const bool sameValue = selection < 2 || selection == 4;
        EXPECT_EQ(*expressions[0] == *expressions[1], sameValue);
      });
    }
  }
}

// A dynamic index on a singleton array makes both copies observe the same element, first at 7
// and then at 9, while exercising the symbol used for a ranged selection.
TEST_F(IntervalStorageTests, ArrayCopiesAcrossWriteKeepDistinctSymbols) {
  auto mod = parseModule(R"mlir(
!A = !array.type<1 x !felt.type>
!Box = !pod.type<[@cells: !A]>
module attributes {llzk.lang} {
  function.def @test(%a: !A, %i: index) {
    %seven = felt.const 7
    %nine = felt.const 9
    array.write %a[%i] = %seven : !A, !felt.type
    %before = pod.new { @cells = %a } : !Box
    array.write %a[%i] = %nine : !A, !felt.type
    %after = pod.new { @cells = %a } : !Box
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  SourceRef::Path path {
      SourceRefIndex(StringAttr::get(&ctx, "cells")), SourceRefIndex::forArrayDimension(1)
  };
  run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
    const auto &writes = analysis.getWriteResults();
    SmallVector<llvm::SMTExprRef, 2> expressions;
    for (auto copy : fn.getOps<pod::NewPodOp>()) {
      auto it = writes.find(SourceRef(copy->getResult(0), path));
      ASSERT_NE(it, writes.end());
      const auto *expr = it->second.getExpr();
      ASSERT_NE(expr, nullptr);
      expressions.push_back(expr);
    }
    ASSERT_EQ(expressions.size(), 2u);
    EXPECT_FALSE(*expressions[0] == *expressions[1]);
  });
}

// Storage notifications must cross every copy, including materialized array roots and reads.
TEST_F(IntervalStorageTests, DelayedWritesReachEveryAggregateCopy) {
  for (bool delayedWrite : {false, true}) {
    SCOPED_TRACE(delayedWrite);
    auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
!W = !pod.type<[@child: !P]>
!V = !pod.type<[@values: !array.type<2 x !W>]>
module attributes {llzk.lang} {
  function.def @test() {
    %index = arith.constant 1 : index
    %seven = felt.const 7
    %source = pod.new : !P
    pod.write %source[@value] = %seven : !P, !felt.type
    %copy1 = pod.new { @child = %source } : !W
    %alias = pod.read %copy1[@child] : !W, !P
    %copy2 = pod.new { @child = %alias } : !W
    %array = array.new %copy2, %copy2 : !array.type<2 x !W>
    %copy3 = pod.new { @values = %array } : !V
    %values = pod.read %copy3[@values] : !V, !array.type<2 x !W>
    %element = array.read %values[%index] : !array.type<2 x !W>, !W
    %child = pod.read %element[@child] : !W, !P
    %value = pod.read %child[@value] : !P, !felt.type
    %scalarCopy = pod.new { @value = %value } : !P
    function.return
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto write = *fn.getOps<pod::WritePodOp>().begin();
    auto pods = llvm::to_vector(fn.getOps<pod::NewPodOp>());
    auto array = *fn.getOps<array::CreateArrayOp>().begin();
    SourceRefIndex child(StringAttr::get(&ctx, "child"));
    SourceRefIndex value(StringAttr::get(&ctx, "value"));
    SourceRefIndex values(StringAttr::get(&ctx, "values"));
    auto read = llvm::to_vector(fn.getOps<pod::ReadPodOp>()).back();
    runWithProducerOrder(
        *mod, write, delayedWrite, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
      expectValue(
          solver, read.getResult(),
          delayedWrite ? Interval::Entire(field).firstUnreduced() : UnreducedInterval(7, 7)
      );
    }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
      expectValue(solver, read.getResult(), UnreducedInterval(7, 7));
      auto expected = Interval::Degenerate(field, field.felt(7));
      expectStored(analysis, SourceRef(pods[0]->getResult(0), {value}), expected);
      for (unsigned i : {1U, 2U}) {
        expectStored(analysis, SourceRef(pods[i]->getResult(0), {child, value}), expected);
      }
      for (int64_t index : {0, 1}) {
        expectStored(
            analysis, SourceRef(array->getResult(0), {SourceRefIndex(index), child, value}),
            expected
        );
        expectStored(
            analysis,
            SourceRef(pods[3]->getResult(0), {values, SourceRefIndex(index), child, value}),
            expected
        );
      }
      expectStored(analysis, SourceRef(pods[4]->getResult(0), {value}), expected);
    }
    );
  }
}

// A copied leaf that expands must also widen its scalar users and their publications.
TEST_F(IntervalStorageTests, GrowingCopiesReexpandDownstreamCalculations) {
  for (bool late : {false, true}) {
    SCOPED_TRACE(late ? "write after calculations" : "write before calculations");
    auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
!W = !pod.type<[@child: !P]>
module attributes {llzk.lang} {
  function.def @test(%condition: i1) {
    %zero = arith.constant 0 : index
    %one = felt.const 1
    %seven = felt.const 7
    %nine = felt.const 9
    %source = pod.new { @value = %seven } : !P
    %copy = pod.new { @child = %source } : !W
    %alias = pod.read %copy[@child] : !W, !P
    scf.if %condition {
      pod.write %alias[@value] = %nine : !P, !felt.type
    }
    %array = array.new %alias : !array.type<1 x !P>
    %element = array.read %array[%zero] : !array.type<1 x !P>, !P
    %read = pod.read %element[@value] : !P, !felt.type
    %sum = felt.add %read, %one
    %negative = felt.neg %sum
    %selected = arith.select %condition, %sum, %one : !felt.type
    %out = pod.new { @value = %selected } : !P
    function.return
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto conditional = *fn.getOps<scf::IfOp>().begin();
    auto pods = llvm::to_vector(fn.getOps<pod::NewPodOp>());
    auto array = *fn.getOps<array::CreateArrayOp>().begin();
    auto read = llvm::to_vector(fn.getOps<pod::ReadPodOp>()).back();
    auto sum = *fn.getOps<felt::AddFeltOp>().begin();
    auto negative = *fn.getOps<felt::NegFeltOp>().begin();
    auto selected = *fn.getOps<arith::SelectOp>().begin();
    SourceRefIndex child(StringAttr::get(&ctx, "child"));
    SourceRefIndex value(StringAttr::get(&ctx, "value"));
    auto checkValues = [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver, int high) {
      auto stored = UnreducedInterval(7, high).reduce(field);
      expectStored(
          analysis, SourceRef(pods.front()->getResult(0), {value}),
          Interval::Degenerate(field, field.felt(7))
      );
      // Reading a POD copies its value; writes to the read do not mutate the source copy.
      expectStored(
          analysis, SourceRef(pods[1]->getResult(0), {child, value}),
          Interval::Degenerate(field, field.felt(7))
      );
      expectStored(analysis, SourceRef(array->getResult(0), {SourceRefIndex(0), value}), stored);
      expectValue(solver, read.getResult(), UnreducedInterval(7, high));
      expectValue(solver, sum.getResult(), UnreducedInterval(8, high + 1));
      expectValue(solver, negative.getResult(), UnreducedInterval(-high - 1, -8));
      expectValue(solver, selected.getResult(), UnreducedInterval(1, high + 1));
      expectStored(
          analysis, SourceRef(pods.back()->getResult(0), {value}),
          UnreducedInterval(1, high + 1).reduce(field)
      );
    };
    runWithProducerOrder(
        *mod, conditional, late, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
      checkValues(analysis, solver, late ? 7 : 9);
    }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
      checkValues(analysis, solver, 9);
    }
    );
  }
}

// Replace a copy's stale default without discarding independent writes to its destination.
TEST_F(IntervalStorageTests, RecomputedCopiesReplaceDefaultsAndPreserveOtherWrites) {
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
!W = !pod.type<[@child: !P]>
module attributes {llzk.lang} {
  function.def @test(%condition: i1) {
    %seven = felt.const 7
    %nine = felt.const 9
    %source = pod.new : !P
    scf.if %condition {
      pod.write %source[@value] = %seven : !P, !felt.type
    }
    pod.write %source[@value] = %seven : !P, !felt.type
    %array = array.new %source : !array.type<1 x !P>
    %copy = pod.new { @child = %source } : !W
    %alias = pod.read %copy[@child] : !W, !P
    scf.if %condition {
      pod.write %alias[@value] = %nine : !P, !felt.type
      pod.write %copy[@child] = %alias : !W, !P
    }
    %out = pod.new { @child = %alias } : !W
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto guaranteed = *fn.getOps<pod::WritePodOp>().begin();
  auto pods = llvm::to_vector(fn.getOps<pod::NewPodOp>());
  auto array = *fn.getOps<array::CreateArrayOp>().begin();
  SourceRefIndex child(StringAttr::get(&ctx, "child"));
  SourceRefIndex value(StringAttr::get(&ctx, "value"));
  SourceRef arrayLeaf(array->getResult(0), {SourceRefIndex(0), value});
  runWithProducerOrder(
      *mod, guaranteed, /*delayProducer=*/true,
      [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
    expectStored(analysis, arrayLeaf, Interval::Entire(field));
    expectStored(
        analysis, SourceRef(pods.back()->getResult(0), {child, value}), Interval::Entire(field)
    );
  }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
    expectStored(analysis, arrayLeaf, Interval::Degenerate(field, field.felt(7)));
    expectStored(
        analysis, SourceRef(pods.front()->getResult(0), {value}),
        Interval::Degenerate(field, field.felt(7))
    );
    for (unsigned i : {1U, 2U}) {
      expectStored(
          analysis, SourceRef(pods[i]->getResult(0), {child, value}),
          UnreducedInterval(7, 9).reduce(field)
      );
    }
  }
  );
}

// A revisited yield replaces its stale default while preserving the other branch's contribution.
TEST_F(IntervalStorageTests, RecomputedYieldsReplaceDefaultsAndPreserveOtherBranches) {
  for (bool separateSource : {false, true}) {
    SCOPED_TRACE(separateSource ? "distinct branch sources" : "same branch source");
    std::string source = R"mlir(
!P = !pod.type<[@value: !felt.type]>
module attributes {llzk.lang} {
  function.def @test(%condition: i1) {
    %seven = felt.const 7
    %nine = felt.const 9
    %source = pod.new : !P
    scf.if %condition {
      pod.write %source[@value] = %seven : !P, !felt.type
    }
    pod.write %source[@value] = %seven : !P, !felt.type
    %other = pod.new { @value = %nine } : !P
    %result = scf.if %condition -> (!P) {
      scf.yield %source : !P
    } else {
      scf.yield ELSE_SOURCE : !P
    }
    function.return
  }
}
)mlir";
    source.replace(
        source.find("ELSE_SOURCE"), std::string("ELSE_SOURCE").size(),
        separateSource ? "%other" : "%source"
    );
    auto mod = parseModule(source);
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto guaranteed = *fn.getOps<pod::WritePodOp>().begin();
    auto conditionals = llvm::to_vector(fn.getOps<scf::IfOp>());
    auto sourcePod = *fn.getOps<pod::NewPodOp>().begin();
    SourceRefIndex value(StringAttr::get(&ctx, "value"));
    SourceRef resultRef(conditionals.back()->getResult(0), {value});
    runWithProducerOrder(
        *mod, guaranteed, /*delayProducer=*/true,
        [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
      expectStored(analysis, resultRef, Interval::Entire(field));
    }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
      expectStored(
          analysis, SourceRef(sourcePod->getResult(0), {value}),
          Interval::Degenerate(field, field.felt(7))
      );
      expectStored(
          analysis, resultRef,
          separateSource ? UnreducedInterval(7, 9).reduce(field)
                         : Interval::Degenerate(field, field.felt(7))
      );
    }
    );
  }
}

// One yield can forward several possible sources; all must contribute to each result leaf.
TEST_F(IntervalStorageTests, YieldRemapsPreserveAliasedSources) {
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
!A = !array.type<1 x !felt.type>
module attributes {llzk.lang} {
  function.def @test(%condition: i1) {
    %zero = arith.constant 0 : index
    %seven = felt.const 7
    %nine = felt.const 9
    %left = pod.new { @value = %seven } : !P
    %right = pod.new { @value = %nine } : !P
    %leftArray = array.new : !A
    %rightArray = array.new : !A
    array.write %leftArray[%zero] = %seven : !A, !felt.type
    array.write %rightArray[%zero] = %nine : !A, !felt.type
    %selected, %selectedArray = scf.if %condition -> (!P, !A) {
      scf.yield %left, %leftArray : !P, !A
    } else {
      scf.yield %right, %rightArray : !P, !A
    }
    %result, %resultArray = scf.execute_region -> (!P, !A) {
      scf.yield %selected, %selectedArray : !P, !A
    }
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto result = *fn.getOps<scf::ExecuteRegionOp>().begin();
  run(*mod, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
    auto expected = UnreducedInterval(7, 9).reduce(field);
    SourceRefIndex value(StringAttr::get(&ctx, "value"));
    expectStored(analysis, SourceRef(result->getResult(0), {value}), expected);
    expectStored(analysis, SourceRef(result->getResult(1), {SourceRefIndex(0)}), expected);
  });
}

// Notify overlapping prefixes in both directions; disjoint writes must not alter copies.
TEST_F(IntervalStorageTests, AggregateSubscribersObserveOverlappingWrites) {
  for (unsigned selection : {0U, 1U, 2U}) {
    SCOPED_TRACE(selection); // Ranged reader, ranged writer, disjoint concrete selections.
    auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type, @other: !felt.type]>
!W = !pod.type<[@child: !P]>
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<2 x !P>, %i: index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seven = felt.const 7
    %nine = felt.const 9
    %first = array.read %array[%zero] : !array.type<2 x !P>, !P
    %second = array.read %array[%one] : !array.type<2 x !P>, !P
    pod.write %first[@value] = %seven : !P, !felt.type
    pod.write %second[@value] = %seven : !P, !felt.type
    pod.write %first[@other] = %seven : !P, !felt.type
    pod.write %second[@other] = %seven : !P, !felt.type
    array.write %array[%zero] = %first : !array.type<2 x !P>, !P
    array.write %array[%one] = %second : !array.type<2 x !P>, !P
    pod.write %second[@value] = %nine : !P, !felt.type
    array.write %array[%one] = %second : !array.type<2 x !P>, !P
    %dynamic = array.read %array[%i] : !array.type<2 x !P>, !P
    %copy = pod.new { @child = %dynamic } : !W
    %alias = pod.read %copy[@child] : !W, !P
    %out = pod.new { @child = %alias } : !W
    function.return
  }
}
)mlir");
    ASSERT_TRUE(mod);
    auto fn = *mod->getOps<function::FuncDefOp>().begin();
    auto reads = llvm::to_vector(fn.getOps<array::ReadArrayOp>());
    auto lateWrite = llvm::to_vector(fn.getOps<array::WriteArrayOp>()).back();
    auto copies = llvm::to_vector(fn.getOps<pod::NewPodOp>());
    if (selection != 0) {
      reads.back()->setOperand(1, reads.front().getIndices().front());
    }
    if (selection == 1) {
      lateWrite->setOperand(1, fn.getArgument(1));
    }
    SourceRefIndex child(StringAttr::get(&ctx, "child"));
    SourceRefIndex value(StringAttr::get(&ctx, "value"));
    SourceRefIndex other(StringAttr::get(&ctx, "other"));
    runWithProducerOrder(
        *mod, lateWrite, /*delayProducer=*/true,
        [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
      for (auto copy : copies) {
        expectStored(
            analysis, SourceRef(copy->getResult(0), {child, value}),
            Interval::Degenerate(field, field.felt(7))
        );
      }
    }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
      auto expected = selection == 2 ? Interval::Degenerate(field, field.felt(7))
                                     : UnreducedInterval(7, 9).reduce(field);
      for (auto copy : copies) {
        expectStored(analysis, SourceRef(copy->getResult(0), {child, value}), expected);
        expectStored(
            analysis, SourceRef(copy->getResult(0), {child, other}),
            Interval::Degenerate(field, field.felt(7))
        );
      }
    }
    );
  }
}

// Scalar initializer publications must refine when their SSA producer is analyzed later.
TEST_F(IntervalStorageTests, ScalarInitializersReplaceRecomputedValues) {
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
!W = !pod.type<[@child: !P, @values: !array.type<1 x !felt.type>]>
module attributes {llzk.lang} {
  function.def @test() {
    %three = felt.const 3
    %four = felt.const 4
    %sum = felt.add %three, %four
    %pod = pod.new { @value = %sum } : !P
    %array = array.new %sum : !array.type<1 x !felt.type>
    %out = pod.new { @child = %pod, @values = %array } : !W
    function.return
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto sum = *fn.getOps<felt::AddFeltOp>().begin();
  auto pods = llvm::to_vector(fn.getOps<pod::NewPodOp>());
  auto array = *fn.getOps<array::CreateArrayOp>().begin();
  SourceRefIndex child(StringAttr::get(&ctx, "child"));
  SourceRefIndex value(StringAttr::get(&ctx, "value"));
  SourceRefIndex values(StringAttr::get(&ctx, "values"));
  runWithProducerOrder(
      *mod, sum, /*delayProducer=*/true, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
    expectStored(analysis, SourceRef(pods.front()->getResult(0), {value}), Interval::Entire(field));
  }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &) {
    auto expected = Interval::Degenerate(field, field.felt(7));
    expectStored(analysis, SourceRef(pods.front()->getResult(0), {value}), expected);
    expectStored(analysis, SourceRef(array->getResult(0), {SourceRefIndex(0)}), expected);
    expectStored(analysis, SourceRef(pods.back()->getResult(0), {child, value}), expected);
    expectStored(
        analysis, SourceRef(pods.back()->getResult(0), {values, SourceRefIndex(0)}), expected
    );
  }
  );
}

// A delayed field reaches copies of its subtree without revisiting other users of the component.
TEST_F(IntervalStorageTests, DelayedFieldsReachAggregateAssignments) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
!W = !pod.type<[@child: !P]>
module attributes {llzk.lang} {
  struct.def @Box {
    struct.member @stored : !W
    struct.member @sibling : !P
    function.def @compute() -> !struct.type<@Box> {
      %self = struct.new : !struct.type<@Box>
      %seven = felt.const 7
      %zero = felt.const 0
      %input = pod.new : !P
      scf.execute_region {
        cf.br ^initialize
      ^assign:
        // Reading through the copy lets this block start with an unknown field.
        // The addition propagates the later 7 to the observed writer.
        %wrapped = pod.new { @child = %input } : !W
        %childInput = pod.read %wrapped[@child] : !W, !P
        %read = pod.read %childInput[@value] : !P, !felt.type
        %updated = felt.add %read, %zero
        %source = pod.new : !P
        pod.write %source[@value] = %updated : !P, !felt.type
        %assigned = pod.new : !W
        pod.write %assigned[@child] = %source : !W, !P
        struct.writem %self[@stored] = %assigned : !struct.type<@Box>, !W
        %member = struct.readm %self[@stored] : !struct.type<@Box>, !W
        %child = pod.read %member[@child] : !W, !P
        %copy = pod.new { @child = %child } : !W
        %copied = pod.read %copy[@child] : !W, !P
        %value = pod.read %copied[@value] : !P, !felt.type
        %independent = pod.new { @value = %seven } : !P
        struct.writem %self[@sibling] = %independent : !struct.type<@Box>, !P
        %sibling = struct.readm %self[@sibling] : !struct.type<@Box>, !P
        %siblingCopy = pod.new { @child = %sibling } : !W
        scf.yield
      ^initialize:
        pod.write %input[@value] = %seven : !P, !felt.type
        cf.br ^assign
      }
      function.return %self : !struct.type<@Box>
    }
    function.def @constrain(%self: !struct.type<@Box>) {
      function.return
    }
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto box = *mod->getOps<component::StructDefOp>().begin();
  auto member = *box.getOps<component::MemberDefOp>().begin();
  auto fn = *box.getOps<function::FuncDefOp>().begin();
  auto self = *fn.getOps<component::CreateStructOp>().begin();
  auto region = *fn.getOps<scf::ExecuteRegionOp>().begin();
  Block *initialize = region.getRegion().front().getTerminator()->getSuccessor(0);
  Block *assign = initialize->getTerminator()->getSuccessor(0);
  auto writes = llvm::to_vector(assign->getOps<pod::WritePodOp>());
  auto memberWrites = llvm::to_vector(assign->getOps<component::MemberWriteOp>());
  auto siblingCopy = llvm::to_vector(assign->getOps<pod::NewPodOp>()).back();
  auto podReads = llvm::to_vector(assign->getOps<pod::ReadPodOp>());
  auto lastRead = podReads.back();
  auto assigned = writes.back().getPodRef().getDefiningOp<pod::NewPodOp>();
  auto copy = lastRead.getPodRef()
                  .getDefiningOp<pod::ReadPodOp>()
                  .getPodRef()
                  .getDefiningOp<pod::NewPodOp>();
  SourceRefIndex child(StringAttr::get(&ctx, "child"));
  SourceRefIndex value(StringAttr::get(&ctx, "value"));
  const auto seven = Interval::Degenerate(field, field.felt(7));
  bool sawPreciseWrite = false;
  llvm::DenseSet<Operation *> visited;
  runObserved(*mod, [&](Operation *op, IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    if (sawPreciseWrite) {
      visited.insert(op);
    } else if (op == writes.front()) {
      const auto *rhs = solver.lookupState<IntervalAnalysisLattice>(writes.front().getValue());
      ASSERT_NE(rhs, nullptr);
      if (rhs->getValue().getScalarValue().getInterval() == seven) {
        // The precise field has been published, but its consumers have not yet revisited.
        expectValue(solver, lastRead.getResult(), Interval::Entire(field).firstUnreduced());
        sawPreciseWrite = true;
      }
    }
  }, [&](IntervalDataFlowAnalysis &analysis, DataFlowSolver &solver) {
    ASSERT_TRUE(sawPreciseWrite);
    for (auto aggregate : {assigned, copy}) {
      expectStored(analysis, SourceRef(aggregate->getResult(0), {child, value}), seven);
    }
    expectStored(
        analysis, SourceRef(self->getResult(0), {SourceRefIndex(member), child, value}), seven
    );
    expectValue(solver, lastRead.getResult(), UnreducedInterval(7, 7));
    EXPECT_TRUE(visited.contains(writes.back()));
    EXPECT_TRUE(visited.contains(memberWrites.front()));
    EXPECT_TRUE(visited.contains(copy));
    EXPECT_TRUE(visited.contains(lastRead));
    auto members = llvm::to_vector(assign->getOps<component::MemberReadOp>());
    EXPECT_TRUE(visited.contains(members.front()));
    EXPECT_FALSE(visited.contains(members.back()));
    // Mutable aggregate reads materialize their own copy of the changed storage.
    for (auto read : llvm::drop_begin(podReads, 2)) {
      EXPECT_TRUE(visited.contains(read));
    }
    EXPECT_FALSE(visited.contains(memberWrites.back()));
    EXPECT_FALSE(visited.contains(siblingCopy));
    EXPECT_FALSE(visited.contains(fn.getBody().front().getTerminator()));
  });
}

// Materializing array value storage must not replace known component handle identities.
TEST_F(IntervalStorageTests, ArrayCopiesPreserveComponentConstraintIdentity) {
  auto mod = parseModule(R"mlir(
module attributes {llzk.lang} {
  struct.def @Cell {
    struct.member @value : !felt.type {llzk.pub}
    function.def @compute() -> !struct.type<@Cell> {
      %self = struct.new : !struct.type<@Cell>
      function.return %self : !struct.type<@Cell>
    }
    function.def @constrain(%self: !struct.type<@Cell>) {
      function.return
    }
  }
  function.def @test(%a: !struct.type<@Cell>, %b: !struct.type<@Cell>) -> (!felt.type, !felt.type)
      attributes {function.allow_constraint} {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seven = felt.const 7
    %nine = felt.const 9
    %array = array.new %a, %b : !array.type<2 x !struct.type<@Cell>>
    %left = array.read %array[%zero] : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
    %right = array.read %array[%one] : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
    %x = struct.readm %left[@value] : !struct.type<@Cell>, !felt.type
    %y = struct.readm %right[@value] : !struct.type<@Cell>, !felt.type
    %leftCheck = bool.cmp eq(%x, %seven)
    bool.assert %leftCheck
    %rightCheck = bool.cmp eq(%y, %nine)
    bool.assert %rightCheck
    function.return %x, %y : !felt.type, !felt.type
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto smt = llvm::CreateZ3Solver();
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  auto *analysis = solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
  auto fn = *mod->getOps<function::FuncDefOp>().begin();
  auto cell = *mod->getOps<component::StructDefOp>().begin();
  auto member = *cell.getOps<component::MemberDefOp>().begin();
  for (auto [i, value] : llvm::enumerate(fn.getBody().front().getTerminator()->getOperands())) {
    const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(value);
    ASSERT_NE(lattice, nullptr);
    auto expected = Interval::Degenerate(field, field.felt(i == 0 ? 7 : 9));
    const auto &actual = lattice->getValue().getScalarValue().getInterval();
    EXPECT_TRUE(checkCond(expected, actual, expected == actual));
    auto readers =
        analysis->getReadResults().find(SourceRef(fn.getArgument(i), {SourceRefIndex(member)}));
    ASSERT_NE(readers, analysis->getReadResults().end());
    EXPECT_TRUE(llvm::any_of(readers->second, [&](const IntervalAnalysisLattice *reader) {
      return reader == lattice;
    }));
  }
}

// Revisited scalar stores replace their own provisional value and retain other writers.
TEST_F(IntervalStorageTests, ScalarWritesRefineAfterAggregateCopy) {
  auto mod = parseModule(R"mlir(
!P = !pod.type<[@value: !felt.type]>
!W = !pod.type<[@child: !P]>
!A = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  struct.def @Box {
    struct.member @value : !felt.type
    function.def @product(%array: !A, %ranged: !A, %index: index) -> !struct.type<@Box> {
      %self = struct.new : !struct.type<@Box>
      %zero = arith.constant 0 : index
      %seven = felt.const 7
      %nine = felt.const 9
      %source = pod.new : !P
      pod.write %source[@value] = %seven : !P, !felt.type
      %copy = pod.new { @child = %source } : !W
      %child = pod.read %copy[@child] : !W, !P
      %rhs = pod.read %child[@value] : !P, !felt.type
      %sink = pod.new : !P
      pod.write %sink[@value] = %rhs : !P, !felt.type
      pod.write %sink[@value] = %nine : !P, !felt.type
      struct.writem %self[@value] = %rhs : !struct.type<@Box>, !felt.type
      array.write %array[%zero] = %rhs : !A, !felt.type
      array.write %ranged[%zero] = %nine : !A, !felt.type
      array.write %ranged[%index] = %rhs : !A, !felt.type
      %exact = array.read %array[%zero] : !A, !felt.type
      %overlap = array.read %ranged[%zero] : !A, !felt.type
      %podValue = pod.read %sink[@value] : !P, !felt.type
      %member = struct.readm %self[@value] : !struct.type<@Box>, !felt.type
      function.return %self : !struct.type<@Box>
    }
  }
}
)mlir");
  ASSERT_TRUE(mod);
  auto box = *mod->getOps<component::StructDefOp>().begin();
  auto fn = *box.getOps<function::FuncDefOp>().begin();
  auto delayed = *fn.getOps<pod::WritePodOp>().begin();
  auto reads = llvm::to_vector(fn.getOps<array::ReadArrayOp>());
  auto podRead = llvm::to_vector(fn.getOps<pod::ReadPodOp>()).back();
  auto memberRead = *fn.getOps<component::MemberReadOp>().begin();
  runWithProducerOrder(
      *mod, delayed, /*delayProducer=*/true,
      [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    for (auto read : reads) {
      expectValue(solver, read.getResult(), Interval::Entire(field).firstUnreduced());
    }
  }, [&](IntervalDataFlowAnalysis &, DataFlowSolver &solver) {
    expectValue(solver, reads.front().getResult(), UnreducedInterval(7, 7));
    expectValue(solver, reads.back().getResult(), UnreducedInterval(7, 9));
    expectValue(solver, podRead.getResult(), UnreducedInterval(7, 9));
    expectValue(solver, memberRead.getResult(), UnreducedInterval(7, 7));
  }
  );
}

} // namespace
