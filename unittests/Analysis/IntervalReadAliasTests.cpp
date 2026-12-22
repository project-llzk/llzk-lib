//===-- IntervalReadAliasTests.cpp ------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "../LLZKTestBase.h"

#include "llzk/Analysis/AnalysisUtil.h"
#include "llzk/Analysis/IntervalAnalysis.h"
#include "llzk/Analysis/SourceRefAnalysis.h"
#include "llzk/Dialect/Bool/IR/Ops.h"
#include "llzk/Dialect/Function/IR/Ops.h"

#include <mlir/Dialect/ControlFlow/IR/ControlFlowOps.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Parser/Parser.h>

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/STLExtras.h>

#include <gtest/gtest.h>
#include <tuple>

using namespace mlir;
using namespace llzk;

namespace {

/// Check interval restrictions and SMT equalities for reads along structured control flow.
class IntervalReadAliasTests : public LLZKTest {
protected:
  /// Return the conditions that select the enclosing if arms at this query point.
  SmallVector<llvm::SMTExprRef> getIfGuards(
      Operation *site, DataFlowSolver &solver, IntervalDataFlowAnalysis &analysis,
      const llvm::SMTSolverRef &smt
  ) {
    SmallVector<llvm::SMTExprRef> guards;
    for (Region *arm = site->getParentRegion(); arm; arm = arm->getParentRegion()) {
      if (auto branch = llvm::dyn_cast<scf::IfOp>(arm->getParentOp())) {
        Value condition = branch.getCondition();
        const auto *state = solver.lookupState<IntervalAnalysisLattice>(condition);
        const auto *guard = state ? state->getValue().getScalarValue().getExpr() : nullptr;
        if (!guard) {
          guard = analysis.getOrCreateSymbol(condition);
        }
        guards.push_back(arm == &branch.getThenRegion() ? guard : smt->mkNot(guard));
      }
    }
    return guards;
  }

  /// Instantiate a nested read scenario and query its asserted comparison constraints.
  void checkAliases(
      StringRef body, bool memberReads, bool sameIndex, bool constants, bool shouldAlias,
      StringRef setup = {}, StringRef leftIndex = "%i", std::optional<bool> loopEnteredWhen = {},
      ArrayRef<std::pair<int64_t, bool>> switchPaths = {}, StringRef fieldName = "babybear"
  ) {
    SCOPED_TRACE(body.str());
    SCOPED_TRACE(memberReads ? "component members" : "array elements");
    SCOPED_TRACE(sameIndex ? "same index" : "independent indices");
    SCOPED_TRACE(constants ? "conflicting constants" : "inequality");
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
  function.def @opaque(%array: !array.type<2 x !felt.type>, %cells: !array.type<2 x !struct.type<@Cell>>, %i: index, %input: !felt.type, %replacement: !struct.type<@Cell>) {
    array.write %array[%i] = %input : !array.type<2 x !felt.type>, !felt.type
    array.write %cells[%i] = %replacement : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
    function.return
  }
  function.def @test(%array: !array.type<2 x !felt.type>, %cells: !array.type<2 x !struct.type<@Cell>>, %i: index, %j: index, %condition: i1, %input: !felt.type, %replacement: !struct.type<@Cell>, %otherArray: !array.type<2 x !felt.type>, %otherCells: !array.type<2 x !struct.type<@Cell>>) attributes {function.allow_constraint, function.allow_non_native_field_ops, function.allow_verif_ops} {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %seven = felt.const 7
    %nine = felt.const 9
    // SETUP
    // LEFT_READ
    // LEFT_CONSTRAINT
    // BODY
    function.return
  }
}
)mlir";
    auto replace = [&](StringRef marker, StringRef replacement) {
      for (size_t pos; (pos = source.find(marker)) != std::string::npos;) {
        source.replace(pos, marker.size(), replacement.data(), replacement.size());
      }
    };
    replace("// BODY", body);
    replace("// SETUP", setup);
    replace(
        "// LEFT_READ", memberReads ? R"mlir(
    %leftCell = array.read %cells[LEFT_INDEX] : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
    %left = struct.readm %leftCell[@value] : !struct.type<@Cell>, !felt.type
)mlir"
                                    : R"mlir(
    %left = array.read %array[LEFT_INDEX] : !array.type<2 x !felt.type>, !felt.type
)mlir"
    );
    replace(
        "// READ", memberReads ? R"mlir(
    %rightCell = array.read %cells[RIGHT_INDEX] : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
    %right = struct.readm %rightCell[@value] : !struct.type<@Cell>, !felt.type
    // RIGHT_CONSTRAINT
)mlir"
                               : R"mlir(
    %right = array.read %array[RIGHT_INDEX] : !array.type<2 x !felt.type>, !felt.type
    // RIGHT_CONSTRAINT
)mlir"
    );
    replace("LEFT_INDEX", leftIndex);
    replace("RIGHT_INDEX", sameIndex ? leftIndex : "%j");
    replace(
        "// LEFT_CONSTRAINT", constants ? R"mlir(
    %leftCheck = bool.cmp eq(%left, %seven)
    bool.assert %leftCheck
)mlir"
                                        : ""
    );
    replace(
        "// RIGHT_CONSTRAINT", constants ? R"mlir(
    %rightCheck = bool.cmp eq(%right, %nine)
    bool.assert %rightCheck
)mlir"
                                         : R"mlir(
    %different = bool.cmp ne(%left, %right)
    bool.assert %different
)mlir"
    );
    replace(
        "// WRITE", memberReads ? R"mlir(
    array.write %cells[%i] = %replacement : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
)mlir"
                                : R"mlir(
    array.write %array[%i] = %input : !array.type<2 x !felt.type>, !felt.type
)mlir"
    );
    replace("// CALL", R"mlir(
    function.call @opaque(%array, %cells, %i, %input, %replacement) : (!array.type<2 x !felt.type>, !array.type<2 x !struct.type<@Cell>>, index, !felt.type, !struct.type<@Cell>) -> ()
)mlir");
    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    const Field &field = Field::getField(fieldName);
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    auto *analysis = solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    auto fn = mod->lookupSymbol<function::FuncDefOp>("test");
    SmallVector<boolean::CmpOp> comparisons;
    fn.walk([&](boolean::CmpOp comparison) { comparisons.push_back(comparison); });
    ASSERT_EQ(comparisons.size(), constants ? 2U : 1U);
    // Establish the path to the second read. The dynamic loop cases use %condition
    // to select bounds or initialize a loop-carried flag.
    auto second = comparisons.back();
    auto guards = getIfGuards(second, solver, *analysis, smt);
    llvm::SMTExprRef loopGuard = nullptr;
    if (loopEnteredWhen) {
      const auto *flag = analysis->getOrCreateSymbol(fn.getArgument(4));
      loopGuard = *loopEnteredWhen ? flag : smt->mkNot(flag);
      guards.push_back(loopGuard);
    } else if (
        auto loop = second->getParentOfType<scf::WhileOp>();
        loop && loop.getAfter().isAncestor(second->getParentRegion())
    ) {
      guards.push_back(analysis->getOrCreateSymbol(loop.getConditionOp().getCondition()));
    }
    for (auto comparison : comparisons) {
      const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(comparison.getResult());
      ASSERT_NE(lattice, nullptr);
      ASSERT_FALSE(lattice->getConstraints().empty());
      for (const ExpressionValue &constraint : lattice->getConstraints()) {
        smt->addConstraint(constraint.getExpr());
      }
      if (constants && shouldAlias) {
        const auto *read = solver.lookupState<IntervalAnalysisLattice>(comparison.getLhs());
        ASSERT_NE(read, nullptr);
        bool beforeOptionalRead =
            comparison == comparisons.front() && (!guards.empty() || !switchPaths.empty());
        EXPECT_EQ(
            read->getValue().getScalarValue().getInterval(),
            beforeOptionalRead ? Interval::Degenerate(field, field.felt(7)) : Interval::Empty(field)
        );
      }
    }
    if (loopGuard) {
      smt->push();
      smt->addConstraint(smt->mkNot(loopGuard));
      EXPECT_EQ(smt->check(), std::optional<bool>(true));
      smt->pop();
    }
    for (const auto *guard : guards) {
      smt->addConstraint(guard);
    }
    if (switchPaths.empty()) {
      EXPECT_EQ(smt->check(), std::optional<bool>(!shouldAlias));
      return;
    }
    auto indexSwitch = comparisons.back()->getParentOfType<scf::IndexSwitchOp>();
    ASSERT_TRUE(indexSwitch);
    const auto *selector = analysis->getOrCreateSymbol(indexSwitch.getArg());
    for (auto [value, mustExecute] : switchPaths) {
      SCOPED_TRACE(value);
      smt->push();
      smt->addConstraint(
          smt->mkEqual(selector, smt->mkBitvector(llvm::APSInt::get(value), field.bitWidth()))
      );
      EXPECT_EQ(smt->check(), std::optional<bool>(!mustExecute || !shouldAlias));
      smt->pop();
    }
  }

  /// Query each asserted read inequality independently against the same analysis result.
  void checkInequalities(StringRef source, ArrayRef<bool> expectedAliases) {
    auto mod = parseSourceString<ModuleOp>(source, ParserConfig(&ctx));
    ASSERT_TRUE(mod);
    auto smt = llvm::CreateZ3Solver();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    llzk::dataflow::loadRequiredAnalyses(solver);
    solver.load<SourceRefAnalysis>();
    auto *analysis =
        solver.load<IntervalDataFlowAnalysis>(smt, Field::getField("babybear"), false, false);
    ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
    SmallVector<boolean::CmpOp> comparisons;
    mod->walk([&](boolean::CmpOp comparison) { comparisons.push_back(comparison); });
    ASSERT_EQ(comparisons.size(), expectedAliases.size());
    for (auto [comparison, shouldAlias] : llvm::zip(comparisons, expectedAliases)) {
      SCOPED_TRACE(shouldAlias ? "expect equal reads" : "expect potentially different reads");
      const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(comparison.getResult());
      ASSERT_NE(lattice, nullptr);
      ASSERT_FALSE(lattice->getConstraints().empty());
      smt->push();
      for (const auto *guard : getIfGuards(comparison, solver, *analysis, smt)) {
        smt->addConstraint(guard);
      }
      for (const ExpressionValue &constraint : lattice->getConstraints()) {
        smt->addConstraint(constraint.getExpr());
      }
      EXPECT_EQ(smt->check(), std::optional<bool>(!shouldAlias));
      smt->pop();
    }
  }
};

TEST_F(IntervalReadAliasTests, UnwrittenPodFieldsThroughSelect) {
  checkInequalities(
      R"mlir(
!P = !pod.type<[@value: !felt.type]>
module attributes {llzk.lang} {
  function.def @test(%p: !P, %q: !P, %cond: i1) {
    %direct = pod.read %p[@value] : !P, !felt.type
    %same = arith.select %cond, %p, %p : !P
    %false = arith.constant false
    %literal = arith.select %false, %q, %p : !P
    %nested = arith.select %cond, %same, %literal : !P
    %either = arith.select %cond, %p, %q : !P
    %forwarded = pod.read %same[@value] : !P, !felt.type
    %nestedField = pod.read %nested[@value] : !P, !felt.type
    %maybe = pod.read %either[@value] : !P, !felt.type
    %different = bool.cmp ne(%direct, %forwarded)
    bool.assert %different
    %nestedDiff = bool.cmp ne(%direct, %nestedField)
    bool.assert %nestedDiff
    %mayDiffer = bool.cmp ne(%direct, %maybe)
    bool.assert %mayDiffer
    function.return
  }
}
)mlir",
      {true, true, false}
  );
}

// An outer read remains equal along a write-free path, including every loop iteration.
TEST_F(IntervalReadAliasTests, NestedReadAliasesShareConstraints) {
  const std::pair<StringRef, StringRef> cases[] = {
      {"if then", "scf.if %condition { // READ\n }"},
      {"if else", "scf.if %condition { } else { // READ\n }"},
      {"nested if", "scf.if %condition { scf.if %condition { // READ\n } }"},
      {"write in other branch", "scf.if %condition { // WRITE\n } else { // READ\n }"},
      {"write after branch read", "scf.if %condition { // READ\n // WRITE\n }"},
      {"for", "scf.for %iv = %zero to %two step %one { // READ\n }"},
      {"if in for", "scf.for %iv = %zero to %two step %one { scf.if %condition { // READ\n } }"},
      {"for in if", "scf.if %condition { scf.for %iv = %zero to %two step %one { // READ\n } }"},
      {"while before", R"mlir(
        scf.while : () -> () {
          // READ
          scf.condition(%condition)
        } do {
          scf.yield
        }
      )mlir"},
      {"while after", R"mlir(
        scf.while : () -> () {
          scf.condition(%condition)
        } do {
          // READ
          scf.yield
        }
      )mlir"},
      {"parallel", "scf.parallel (%iv) = (%zero) to (%two) step (%one) { // READ\n scf.reduce }"},
      {"forall", "scf.forall (%iv) in (%two) { // READ\n scf.forall.in_parallel { } }"},
      {"execute region", "scf.execute_region { // READ\n scf.yield }"},
      {"intervening read-only region", R"mlir(
        scf.if %condition {
          %unused = array.read %array[%j] : !array.type<2 x !felt.type>, !felt.type
        }
        scf.if %condition { // READ
        }
      )mlir"}
  };
  for (auto [name, body] : cases) {
    SCOPED_TRACE(name.str());
    for (bool memberReads : {false, true}) {
      for (bool constants : {false, true}) {
        checkAliases(body, memberReads, true, constants, true);
      }
    }
  }
}

// Labels that agree in their low 31 bits select different cases. The default executes
// only when the selector misses both labels.
TEST_F(IntervalReadAliasTests, SwitchReadConstraintsFollowSelectedArm) {
  constexpr StringLiteral largeCase = R"mlir(
    scf.index_switch %j
    case 0 { scf.yield }
    case 2147483648 {
      // READ
      scf.yield
    }
    default { scf.yield }
  )mlir";
  for (bool memberReads : {false, true}) {
    for (bool constants : {false, true}) {
      checkAliases(
          largeCase, memberReads, true, constants, true, {}, "%i", {},
          {{0, false}, {2147483648, true}, {1, false}}, "bn128"
      );
      checkAliases(
          R"mlir(
        scf.index_switch %j
        case 0 { scf.yield }
        case 2147483648 { scf.yield }
        default {
          // READ
          scf.yield
        }
      )mlir",
          memberReads, true, constants, true, {}, "%i", {},
          {{0, false}, {2147483648, false}, {1, true}}, "bn128"
      );
    }
  }
  // On babybear the SMT query constrains only the low 31 bits. Zero still admits both labels.
  checkAliases(largeCase, true, true, true, true, {}, "%i", {}, {{0, false}});
}

// Conflicting read assertions are compatible when a loop can take zero trips.
TEST_F(IntervalReadAliasTests, OptionalLoopAssertionsRespectEntry) {
  StringRef bounds = R"mlir(
    %zero8 = arith.constant 0 : i8
    %one8 = arith.constant 1 : i8
    %minusOne8 = arith.constant -1 : i8
  )mlir";
  checkAliases(
      R"mlir(
        %upper = arith.select %condition, %minusOne8, %one8 : i8
        scf.for %iv = %zero8 to %upper step %one8 : i8 { // READ
        }
      )mlir",
      false, true, true, true, bounds, "%zero", /*loopEnteredWhen=*/false
  );
  checkAliases(
      R"mlir(
        %upper = arith.select %condition, %minusOne8, %zero8 : i8
        scf.for unsigned %iv = %zero8 to %upper step %one8 : i8 { // READ
        }
      )mlir",
      false, true, true, true, bounds, "%zero", /*loopEnteredWhen=*/true
  );
  checkAliases(
      R"mlir(
        %false = arith.constant false
        %result = scf.while (%running = %condition) : (i1) -> i1 {
          scf.condition(%running) %running : i1
        } do {
        ^bb0(%previous: i1):
          // READ
          scf.yield %false : i1
        }
      )mlir",
      false, true, true, true, {}, "%zero", /*loopEnteredWhen=*/true
  );
  StringRef dynamicExtent = "%extent = arith.select %condition, %two, %zero : index";
  checkAliases(
      R"mlir(
        scf.parallel (%i0, %i1) = (%zero, %zero) to (%two, %extent) step (%one, %one) {
          // READ
          scf.reduce
        }
      )mlir",
      false, true, true, true, dynamicExtent, "%zero", /*loopEnteredWhen=*/true
  );
  checkAliases(
      R"mlir(
        scf.forall (%i0, %i1) in (2, %extent) {
          // READ
          scf.forall.in_parallel {}
        }
      )mlir",
      false, true, true, true, dynamicExtent, "%zero", /*loopEnteredWhen=*/true
  );
  // The before region is always entered, even when the after region is skipped.
  checkAliases(
      R"mlir(
        %false = arith.constant false
        scf.while : () -> () {
          // READ
          scf.condition(%false)
        } do { scf.yield }
      )mlir",
      false, true, true, true
  );
}

TEST_F(IntervalReadAliasTests, BypassedLoopInMultiBlockExecuteRegion) {
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  auto mod = parseSourceString<ModuleOp>(
      R"mlir(
module attributes {llzk.lang} {
  function.def @test(%bypass: i1, %enter: i1) {
    %false = arith.constant false
    scf.execute_region {
      cf.cond_br %bypass, ^exit, ^loop
    ^loop:
      scf.while : () -> () {
        scf.condition(%enter)
      } do {
        bool.assert %false
        scf.yield
      }
      cf.br ^exit
    ^exit:
      scf.yield
    }
    function.return
  }
}
)mlir",
      ParserConfig(&ctx)
  );
  ASSERT_TRUE(mod);
  auto smt = llvm::CreateZ3Solver();
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  auto *analysis =
      solver.load<IntervalDataFlowAnalysis>(smt, Field::getField("babybear"), false, false);
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
  auto fn = mod->lookupSymbol<function::FuncDefOp>("test");
  Value condition;
  fn.walk([&](boolean::AssertOp assertion) { condition = assertion.getCondition(); });
  ASSERT_TRUE(condition);
  const auto *state = solver.lookupState<IntervalAnalysisLattice>(condition);
  ASSERT_TRUE(state && !state->getConstraints().empty());
  for (const auto &constraint : state->getConstraints()) {
    smt->addConstraint(constraint.getExpr());
  }
  const auto *bypass = analysis->getOrCreateSymbol(fn.getArgument(0));
  const auto *enter = analysis->getOrCreateSymbol(fn.getArgument(1));
  // Both bypassing the whole loop and reaching it with a false test are feasible.
  for (bool bypassLoop : {false, true}) {
    smt->push();
    smt->addConstraint(bypassLoop ? bypass : smt->mkNot(bypass));
    smt->addConstraint(bypassLoop ? enter : smt->mkNot(enter));
    EXPECT_EQ(smt->check(), std::optional<bool>(true));
    smt->pop();
  }
}

// Exact reads can share constraints across a guaranteed region exit if their storage survives.
TEST_F(IntervalReadAliasTests, ConcreteReadsAcrossExecuteRegionExits) {
  auto checkExit = [&](StringRef prefix, StringRef suffix, bool shouldAlias) {
    SCOPED_TRACE(prefix.str() + "\n" + suffix.str());
    checkAliases(suffix, false, true, true, shouldAlias, prefix, "%zero");
  };
  checkExit("scf.execute_region {", "scf.yield }\n // READ", true);
  checkExit("scf.execute_region {", "// WRITE\n scf.yield }\n // READ", false);
  checkExit("scf.execute_region {", "scf.yield }\n // WRITE\n // READ", false);
  checkExit(
      "scf.execute_region { scf.execute_region {", "scf.yield }\n scf.yield }\n // READ", true
  );
  checkExit(
      "scf.execute_region { scf.execute_region {", "scf.yield }\n // WRITE\n scf.yield }\n // READ",
      false
  );
  checkExit("scf.if %condition { scf.execute_region {", "scf.yield } }\n // READ", false);
}

// A dynamic read can keep its identity across an execute-region exit without applying
// a later conditional assertion on paths that skip it.
TEST_F(IntervalReadAliasTests, ConditionalRangedReadAfterExecuteRegion) {
  auto mod = parseSourceString<ModuleOp>(
      R"mlir(
!A = !array.type<2 x !felt.type>
module attributes {llzk.lang} {
  function.def @test(%array: !A, %i: index, %enabled: i1, %blocked: i1) attributes {function.allow_non_native_field_ops} {
    scf.execute_region {
      %a = array.read %array[%i] : !A, !felt.type
      %seven = felt.const 7
      %first = bool.cmp eq(%a, %seven)
      bool.assert %first
      scf.yield
    }
    %allowed = bool.not %blocked
    scf.if %enabled {
      scf.if %allowed {
        %b = array.read %array[%i] : !A, !felt.type
        %nine = felt.const 9
        %second = bool.cmp eq(%b, %nine)
        bool.assert %second
      }
    }
    function.return
  }
}
)mlir",
      ParserConfig(&ctx)
  );
  ASSERT_TRUE(mod);
  auto smt = llvm::CreateZ3Solver();
  const Field &field = Field::getField("babybear");
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  auto *analysis = solver.load<IntervalDataFlowAnalysis>(smt, field, false, false);
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
  auto fn = mod->lookupSymbol<function::FuncDefOp>("test");
  SmallVector<boolean::AssertOp> assertions;
  fn.walk([&](boolean::AssertOp assertion) { assertions.push_back(assertion); });
  ASSERT_EQ(assertions.size(), 2U);
  for (unsigned visit = 0; visit < 2; ++visit) {
    smt->push();
    for (auto assertion : assertions) {
      const auto *lattice = solver.lookupState<IntervalAnalysisLattice>(assertion.getCondition());
      ASSERT_TRUE(lattice && !lattice->getConstraints().empty());
      for (const auto &constraint : lattice->getConstraints()) {
        if (assertion == assertions.back()) {
          EXPECT_TRUE(constraint.getInterval().intersect(Interval::True(field)).isNotEmpty());
        }
        smt->addConstraint(constraint.getExpr());
      }
    }
    Value first = assertions.front().getCondition().getDefiningOp<boolean::CmpOp>().getLhs();
    const auto *read = solver.lookupState<IntervalAnalysisLattice>(first);
    ASSERT_NE(read, nullptr);
    EXPECT_EQ(
        read->getValue().getScalarValue().getInterval(), Interval::Degenerate(field, field.felt(7))
    );
    const auto *enable = analysis->getOrCreateSymbol(fn.getArgument(2));
    const auto *block = analysis->getOrCreateSymbol(fn.getArgument(3));
    for (bool enabled : {false, true}) {
      for (bool blocked : {false, true}) {
        smt->push();
        smt->addConstraint(enabled ? enable : smt->mkNot(enable));
        smt->addConstraint(blocked ? block : smt->mkNot(block));
        EXPECT_EQ(smt->check(), std::optional<bool>(!enabled || blocked));
        smt->pop();
      }
    }
    smt->pop();
    if (visit == 0) {
      for (auto assertion : llvm::reverse(assertions)) {
        solver.enqueue({solver.getProgramPointAfter(assertion), analysis});
      }
      ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod, [](DataFlowAnalysis &) {
        return false;
      })));
    }
  }
}

// A guard can change from an unknown symbol to an existing guard on another assertion.
// Revisiting either site preserves the other assertion and independently added formulas.
TEST_F(IntervalReadAliasTests, GuardedAssertionsReplaceOnlyTheirOwnFormula) {
  auto mod = parseSourceString<ModuleOp>(
      R"mlir(
module attributes {llzk.lang} {
  function.def @test(%left: i1, %right: i1, %check: i1) {
    scf.if %left { bool.assert %check }
    scf.if %right { bool.assert %check }
    function.return
  }
}
)mlir",
      ParserConfig(&ctx)
  );
  ASSERT_TRUE(mod);
  auto smt = llvm::CreateZ3Solver();
  DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
  llzk::dataflow::loadRequiredAnalyses(solver);
  solver.load<SourceRefAnalysis>();
  auto *analysis =
      solver.load<IntervalDataFlowAnalysis>(smt, Field::getField("babybear"), false, false);
  ASSERT_TRUE(succeeded(solver.initializeAndRun(*mod)));
  auto fn = mod->lookupSymbol<function::FuncDefOp>("test");
  auto *check = solver.getOrCreateState<IntervalAnalysisLattice>(fn.getArgument(2));
  auto *right = solver.getOrCreateState<IntervalAnalysisLattice>(fn.getArgument(1));
  const auto &constraints = check->getConstraints();
  ASSERT_EQ(constraints.size(), 2U);
  auto second = *llvm::to_vector(fn.getOps<scf::IfOp>())
                     .back()
                     .thenBlock()
                     ->getOps<boolean::AssertOp>()
                     .begin();
  auto revisit = [&](Value guard) {
    (void)right->setValue(
        right->getValue().getScalarValue().withExpression(analysis->getOrCreateSymbol(guard))
    );
    solver.enqueue({solver.getProgramPointAfter(second), analysis});
    return solver.initializeAndRun(*mod, [](DataFlowAnalysis &) { return false; });
  };
  ASSERT_TRUE(succeeded(revisit(fn.getArgument(0))));
  ASSERT_EQ(constraints.size(), 1U);
  auto shared = constraints.front();
  ASSERT_TRUE(succeeded(revisit(fn.getArgument(1))));
  ASSERT_EQ(constraints.size(), 2U);
  EXPECT_TRUE(constraints.contains(shared));
  auto other = constraints[constraints.front() == shared ? 1 : 0];
  EXPECT_EQ(check->addSolverConstraint(other), ChangeResult::NoChange);
  ASSERT_TRUE(succeeded(revisit(fn.getArgument(0))));
  EXPECT_EQ(constraints.size(), 2U);
  EXPECT_TRUE(constraints.contains(other));
}

// Possible writes anywhere on a crossed loop's backedge invalidate the equality proof.
TEST_F(IntervalReadAliasTests, NestedReadAliasesRespectWriteBarriers) {
  const std::pair<StringRef, StringRef> cases[] = {
      {"outer block write", "// WRITE\n scf.if %condition { // READ\n }"},
      {"branch write", "scf.if %condition { // WRITE\n // READ\n }"},
      {"nested branch write", "scf.if %condition { // WRITE\n scf.if %condition { // READ\n } }"},
      {"intervening conditional write",
       "scf.if %condition { // WRITE\n } scf.if %condition { // READ\n }"},
      {"outer call", "// CALL\n scf.if %condition { // READ\n }"},
      {"nested call", "scf.if %condition { // CALL\n // READ\n }"},
      {"loop write before read", "scf.for %iv = %zero to %two step %one { // WRITE\n // READ\n }"},
      {"loop write after read", "scf.for %iv = %zero to %two step %one { // READ\n // WRITE\n }"},
      {"loop call after read", "scf.for %iv = %zero to %two step %one { // READ\n // CALL\n }"},
      {"nested loop backedge write", R"mlir(
        scf.for %iv = %zero to %two step %one {
          scf.if %condition { // READ
          }
          // WRITE
        }
      )mlir"},
      {"while other region write", R"mlir(
        scf.while : () -> () {
          // READ
          scf.condition(%condition)
        } do {
          // WRITE
          scf.yield
        }
      )mlir"},
      {"while before region write", R"mlir(
        scf.while : () -> () {
          // WRITE
          scf.condition(%condition)
        } do {
          // READ
          scf.yield
        }
      )mlir"}
  };
  for (auto [name, body] : cases) {
    SCOPED_TRACE(name.str());
    for (bool memberReads : {false, true}) {
      for (bool constants : {false, true}) {
        checkAliases(body, memberReads, true, constants, false);
      }
    }
  }
  for (bool memberReads : {false, true}) {
    for (bool constants : {false, true}) {
      checkAliases("scf.if %condition { // READ\n }", memberReads, false, constants, false);
    }
  }
}

// Quantifiers report no direct effects, but their verifier permits writes in the body.
TEST_F(IntervalReadAliasTests, QuantifierWritesBlockNestedReadAliases) {
  const std::pair<StringRef, StringRef> cases[] = {
      {"forall", R"mlir(
        %quantified = bool.forall %element in %array : !array.type<2 x !felt.type> {
          // WRITE
          bool.yield %condition
        }
        scf.if %condition { // READ
        }
      )mlir"},
      {"exists", R"mlir(
        %quantified = bool.exists %element in %array : !array.type<2 x !felt.type> {
          // WRITE
          bool.yield %condition
        }
        scf.if %condition { // READ
        }
      )mlir"}
  };
  for (auto [name, body] : cases) {
    SCOPED_TRACE(name.str());
    for (bool memberReads : {false, true}) {
      for (bool constants : {false, true}) {
        checkAliases(body, memberReads, true, constants, false);
      }
    }
  }
}

// A check may terminate execution, but reads on continuing paths still see the same storage.
TEST_F(IntervalReadAliasTests, TerminationOnlyChecksPreserveReadAliases) {
  const StringRef checks[] = {
      "%checked = cast.tofelt %i : index", "%checked = cast.toindex %input",
      "verif.assert %condition",           "verif.prove %condition",
      "verif.ensure_constrain %condition", "verif.det.assume %input : !felt.type"
  };
  const StringRef paths[] = {
      "// CHECK\n // READ", "// CHECK\n scf.if %condition { // READ\n }",
      "scf.if %condition { // CHECK\n // READ\n }",
      "scf.if %condition { // CHECK\n } scf.if %condition { // READ\n }",
      "scf.for %iv = %zero to %two step %one { // READ\n // CHECK\n }"
  };
  for (StringRef check : checks) {
    SCOPED_TRACE(check.str());
    for (StringRef path : paths) {
      SCOPED_TRACE(path.str());
      std::string body = path.str();
      body.replace(body.find("// CHECK"), StringRef("// CHECK").size(), check.str());
      for (bool memberReads : {false, true}) {
        for (bool constants : {false, true}) {
          checkAliases(body, memberReads, true, constants, true);
        }
      }
    }
    // A termination-only check must not hide a subsequent storage mutation.
    std::string body = check.str() + "\n // WRITE\n scf.if %condition { // READ\n }";
    for (bool memberReads : {false, true}) {
      for (bool constants : {false, true}) {
        checkAliases(body, memberReads, true, constants, false);
      }
    }
  }
}

// Fresh allocations and writes to them cannot clobber earlier array/component storage.
TEST_F(IntervalReadAliasTests, DisjointWritesPreserveReadAliases) {
  const StringRef setup = R"mlir(
    %scratch = array.new : !array.type<2 x !felt.type>
    %scratchCells = array.new %replacement, %replacement : !array.type<2 x !struct.type<@Cell>>
)mlir";
  const std::pair<StringRef, StringRef> cases[] = {
      {"same block", "// DISJOINT_WRITE\n // READ"},
      {"nested branch", "scf.if %condition { // DISJOINT_WRITE\n // READ\n }"},
      {"intervening region", "scf.if %condition { // DISJOINT_WRITE\n } // READ"},
      {"loop prefix", "scf.for %iv = %zero to %two step %one { // DISJOINT_WRITE\n // READ\n }"},
      {"loop backedge", "scf.for %iv = %zero to %two step %one { // READ\n // DISJOINT_WRITE\n }"},
      {"while other region", R"mlir(
        scf.while : () -> () {
          // READ
          scf.condition(%condition)
        } do {
          // DISJOINT_WRITE
          scf.yield
        }
      )mlir"},
      {"allocation between reads", R"mlir(
        %temporary = array.new : !array.type<2 x !felt.type>
        array.write %temporary[%i] = %input : !array.type<2 x !felt.type>, !felt.type
        // READ
      )mlir"},
      {"subarray insertion", R"mlir(
        %matrix = array.new : !array.type<2,2 x !felt.type>
        array.insert %matrix[%zero] = %array : !array.type<2,2 x !felt.type>, !array.type<2 x !felt.type>
        // READ
      )mlir"},
      {"POD record write", R"mlir(
        %record = pod.new : !pod.type<[@value: !felt.type]>
        pod.write %record[@value] = %input : !pod.type<[@value: !felt.type]>, !felt.type
        // READ
      )mlir"}
  };
  for (auto [name, body] : cases) {
    SCOPED_TRACE(name.str());
    std::string source = body.str();
    const StringRef marker = "// DISJOINT_WRITE";
    if (size_t pos = source.find(marker); pos != std::string::npos) {
      source.replace(pos, marker.size(), R"mlir(
        array.write %scratch[%i] = %input : !array.type<2 x !felt.type>, !felt.type
        array.write %scratchCells[%i] = %replacement : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
      )mlir");
    }
    for (bool memberReads : {false, true}) {
      for (bool constants : {false, true}) {
        checkAliases(source, memberReads, true, constants, true, setup);
      }
    }
  }
}

// Different SSA names or dynamic indices do not prove that writes are disjoint.
TEST_F(IntervalReadAliasTests, PotentiallyAliasingWritesRemainBarriers) {
  const std::pair<StringRef, StringRef> cases[] = {
      {"different arguments", R"mlir(
        array.write %otherArray[%i] = %input : !array.type<2 x !felt.type>, !felt.type
        array.write %otherCells[%i] = %replacement : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
        // READ
      )mlir"},
      {"independent index in same storage", R"mlir(
        array.write %array[%j] = %input : !array.type<2 x !felt.type>, !felt.type
        array.write %cells[%j] = %replacement : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
        // READ
      )mlir"}
  };
  for (auto [name, body] : cases) {
    SCOPED_TRACE(name.str());
    for (bool memberReads : {false, true}) {
      for (bool constants : {false, true}) {
        checkAliases(body, memberReads, true, constants, false);
      }
    }
  }
}

// Constant dimensions can separate ranged accesses; dynamic dimensions and aliases cannot.
TEST_F(IntervalReadAliasTests, ArrayWriteFootprintsRespectIndicesAndAliases) {
  const std::tuple<StringRef, StringRef, bool> cases[] = {
      {"disjoint element",
       "array.write %array[%one, %j] = %input : !array.type<2,2 x !felt.type>, !felt.type", true},
      {"possibly overlapping element",
       "array.write %array[%zero, %j] = %input : !array.type<2,2 x !felt.type>, !felt.type", false},
      {"dynamic row",
       "array.write %array[%j, %i] = %input : !array.type<2,2 x !felt.type>, !felt.type", false},
      {"disjoint subarray",
       "array.insert %array[%one] = %row : !array.type<2,2 x !felt.type>, !array.type<2 x "
       "!felt.type>",
       true},
      {"overlapping subarray",
       "array.insert %array[%zero] = %row : !array.type<2,2 x !felt.type>, !array.type<2 x "
       "!felt.type>",
       false},
      {"two fresh allocations", R"mlir(
        %other = array.new : !array.type<2,2 x !felt.type>
        array.write %other[%zero, %j] = %input : !array.type<2,2 x !felt.type>, !felt.type
      )mlir",
       true},
      {"argument predates fresh read storage",
       "array.write %source[%zero, %j] = %input : !array.type<2,2 x !felt.type>, !felt.type", true}
  };
  for (auto [name, write, shouldAlias] : cases) {
    SCOPED_TRACE(name.str());
    std::string source = R"mlir(
module attributes {llzk.lang} {
  function.def @test(%source: !array.type<2,2 x !felt.type>, %row: !array.type<2 x !felt.type>, %i: index, %j: index, %input: !felt.type, %condition: i1) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %array = array.new : !array.type<2,2 x !felt.type>
    %left = array.read %array[%zero, %i] : !array.type<2,2 x !felt.type>, !felt.type
    // WRITE
    %right = array.read %array[%zero, %i] : !array.type<2,2 x !felt.type>, !felt.type
    %different = bool.cmp ne(%left, %right)
    bool.assert %different
    function.return
  }
}
)mlir";
    source.replace(source.find("// WRITE"), std::string("// WRITE").size(), write.str());
    checkInequalities(source, {shouldAlias});
  }
}

TEST_F(IntervalReadAliasTests, LoopPreservesOnlyDisjointReadInEitherQueryOrder) {
  for (bool firstReadPreserved : {true, false}) {
    SCOPED_TRACE(firstReadPreserved ? "preserved read first" : "invalidated read first");
    std::string source = R"mlir(
module attributes {llzk.lang} {
  function.def @test(%array: !array.type<2,2 x !felt.type>, %i: index, %input: !felt.type, %checkFirst: i1) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %outer0 = array.read %array[%zero, %i] : !array.type<2,2 x !felt.type>, !felt.type
    %outer1 = array.read %array[%one, %i] : !array.type<2,2 x !felt.type>, !felt.type
    scf.for %iv = %zero to %two step %one {
      %firstIteration = arith.cmpi eq, %iv, %zero : index
      scf.if %firstIteration {
        array.write %array[WRITE_ROW, %i] = %input : !array.type<2,2 x !felt.type>, !felt.type
      } else {
        scf.if %checkFirst {
          %inner0 = array.read %array[%zero, %i] : !array.type<2,2 x !felt.type>, !felt.type
          %different0 = bool.cmp ne(%outer0, %inner0)
          bool.assert %different0
        } else {
          %inner1 = array.read %array[%one, %i] : !array.type<2,2 x !felt.type>, !felt.type
          %different1 = bool.cmp ne(%outer1, %inner1)
          bool.assert %different1
        }
      }
    }
    function.return
  }
}
)mlir";
    constexpr StringLiteral writeRow = "WRITE_ROW";
    source.replace(source.find(writeRow), writeRow.size(), firstReadPreserved ? "%one" : "%zero");
    checkInequalities(source, {firstReadPreserved, !firstReadPreserved});
  }
}

// Only proven distinct component identities or different members bypass the write barrier.
TEST_F(IntervalReadAliasTests, MemberWriteFootprintsUseProvenIdentityOrDifferentFields) {
  for (bool freshTarget : {false, true}) {
    for (bool otherMember : {false, true}) {
      SCOPED_TRACE(freshTarget ? "fresh component" : "unproven component identity");
      SCOPED_TRACE(otherMember ? "different member" : "same member");
      std::string source = R"mlir(
module attributes {llzk.lang} {
  struct.def @Cell {
    struct.member @value : !felt.type {llzk.pub}
    struct.member @other : !felt.type {llzk.pub}
    function.def @compute(%cells: !array.type<2 x !struct.type<@Cell>>, %i: index, %input: !felt.type) -> !struct.type<@Cell> {
      %self = struct.new : !struct.type<@Cell>
      %cell = array.read %cells[%i] : !array.type<2 x !struct.type<@Cell>>, !struct.type<@Cell>
      %left = struct.readm %cell[@value] : !struct.type<@Cell>, !felt.type
      %fresh = struct.new : !struct.type<@Cell>
      struct.writem TARGET[MEMBER] = %input : !struct.type<@Cell>, !felt.type
      %right = struct.readm %cell[@value] : !struct.type<@Cell>, !felt.type
      %different = bool.cmp ne(%left, %right)
      bool.assert %different
      function.return %self : !struct.type<@Cell>
    }
    function.def @constrain(%self: !struct.type<@Cell>, %cells: !array.type<2 x !struct.type<@Cell>>, %i: index, %input: !felt.type) {
      function.return
    }
  }
}
)mlir";
      source.replace(
          source.find("TARGET"), std::string("TARGET").size(), freshTarget ? "%fresh" : "%self"
      );
      source.replace(
          source.find("MEMBER"), std::string("MEMBER").size(), otherMember ? "@other" : "@value"
      );
      checkInequalities(source, {freshTarget || otherMember});
    }
  }
}

} // namespace
