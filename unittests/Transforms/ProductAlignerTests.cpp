//===-- ProductAlignerTests.cpp -------------------------------------------===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "../LLZKTestBase.h"

#include "llzk/Transforms/LLZKComputeConstrainToProductPass.h"
#include "llzk/Transforms/LLZKTransformationPasses.h"

#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>

using namespace mlir;
using namespace llzk;
using namespace llzk::component;
using namespace llzk::function;

namespace {
class ProductAlignerTests : public LLZKTest {};

// Exercise alignCalls directly on a product: reserved compute/constrain functions
// cannot contain both witness and constraint operations in verified input IR.
TEST_F(ProductAlignerTests, PreserveUnprovenChildObligations) {
  constexpr llvm::StringLiteral source = R"mlir(
module attributes {llzk.lang} {
  struct.def @B {
    struct.member @val : !felt.type {llzk.pub, signal}
    function.def @compute(%x: !felt.type) -> !struct.type<@B> {
      %self = struct.new : <@B>
      %c1 = felt.const 1
      %val = felt.add %x, %c1
      struct.writem %self[@val] = %val: <@B>, !felt.type
      function.return %self : !struct.type<@B>
    }
    function.def @constrain(%self : !struct.type<@B>, %x: !felt.type) {
      %c1 = felt.const 1
      %val = felt.add %x, %c1
      %self_val = struct.readm %self[@val] : <@B>, !felt.type
      constrain.eq %val, %self_val : !felt.type
      function.return
    }

  }
  function.def @touch(%buffer: !array.type<1 x !felt.type>, %x: !felt.type) attributes {function.allow_witness} {
    %i = arith.constant 0 : index
    array.write %buffer[%i] = %x : <1 x !felt.type>, !felt.type
    function.return
  }
  struct.def @Main {
    struct.member @b : !struct.type<@B>
    function.def @product(%x: !felt.type, %cond: i1, %buffer: !array.type<1 x !felt.type>) -> !struct.type<@Main> {
      %self = struct.new : <@Main>
      // Positive: two independent instances with equal inputs, several result users.
      %a = function.call @B::@compute(%x) : (!felt.type) -> !struct.type<@B>
      function.call @B::@constrain(%a, %x) : (!struct.type<@B>, !felt.type) -> ()
      %av = struct.readm %a[@val] : <@B>, !felt.type
      struct.writem %self[@b] = %a : <@Main>, !struct.type<@B>
      %b = function.call @B::@compute(%x) : (!felt.type) -> !struct.type<@B>
      function.call @B::@constrain(%b, %x) : (!struct.type<@B>, !felt.type) -> ()
      %bv = struct.readm %b[@val] : <@B>, !felt.type
      // Adjacent identity alone does not establish input equivalence.
      %different = function.call @B::@compute(%x) : (!felt.type) -> !struct.type<@B>
      function.call @B::@constrain(%different, %av) : (!struct.type<@B>, !felt.type) -> ()
      // Wrong child with equal inputs: keep the constrain on a, not c.
      %c = function.call @B::@compute(%x) : (!felt.type) -> !struct.type<@B>
      function.call @B::@constrain(%a, %x) : (!struct.type<@B>, !felt.type) -> ()
      // A reaching-write or handle proof must not ignore a field overwrite.
      struct.writem %self[@b] = %c : <@Main>, !struct.type<@B>
      %old = struct.readm %self[@b] : <@Main>, !struct.type<@B>
      struct.writem %self[@b] = %a : <@Main>, !struct.type<@B>
      %new = struct.readm %self[@b] : <@Main>, !struct.type<@B>
      function.call @B::@constrain(%new, %x) : (!struct.type<@B>, !felt.type) -> ()
      // Reloading a stored handle is not an SSA identity proof.
      %d = function.call @B::@compute(%x) : (!felt.type) -> !struct.type<@B>
      struct.writem %self[@b] = %d : <@Main>, !struct.type<@B>
      %alias = struct.readm %self[@b] : <@Main>, !struct.type<@B>
      struct.writem %self[@b] = %alias : <@Main>, !struct.type<@B>
      function.call @B::@constrain(%d, %x) : (!struct.type<@B>, !felt.type) -> ()
      // Even a direct handle cannot move constrain across a side-effecting call.
      %e = function.call @B::@compute(%x) : (!felt.type) -> !struct.type<@B>
      function.call @touch(%buffer, %x) : (!array.type<1 x !felt.type>, !felt.type) -> ()
      function.call @B::@constrain(%e, %x) : (!struct.type<@B>, !felt.type) -> ()
      // Compute always executes; constrain executes only on the selected path.
      %f = function.call @B::@compute(%x) : (!felt.type) -> !struct.type<@B>
      scf.if %cond {
        function.call @B::@constrain(%f, %x) : (!struct.type<@B>, !felt.type) -> ()
      }
      // Compute once, constrain in a potentially empty loop.
      %g = function.call @B::@compute(%x) : (!felt.type) -> !struct.type<@B>
      %lo = arith.constant 0 : index
      %hi = arith.index_cast %cond : i1 to index
      %step = arith.constant 1 : index
      scf.for %i = %lo to %hi step %step {
        function.call @B::@constrain(%g, %x) : (!struct.type<@B>, !felt.type) -> ()
      }
      function.return %self : !struct.type<@Main>
    }
  }
}
  )mlir";
  DialectRegistry registry;
  registerInliningExtensions(registry);
  ctx.appendDialectRegistry(registry);
  auto module = parseSourceString<ModuleOp>(source, &ctx);
  ASSERT_TRUE(module);
  auto product = module->lookupSymbol<StructDefOp>("Main").getProductFuncOp();
  SmallVector<CallOp> constraints;
  SmallVector<Value> targets;
  product.walk([&](CallOp call) {
    if (call.calleeIsStructConstrain()) {
      constraints.push_back(call);
      targets.push_back(call.getArgOperands().front());
    }
  });
  ASSERT_EQ(constraints.size(), 9U);
  SymbolTableCollection tables;
  LightweightSignalEquivalenceAnalysis equivalence(*module);
  ProductAligner aligner(tables, equivalence);
  ASSERT_TRUE(succeeded(aligner.alignCalls(product)));
  ASSERT_TRUE(succeeded(verify(*module)));

  SmallVector<CallOp> retained;
  SmallVector<CallOp> products;
  product.walk([&](CallOp call) {
    if (call.calleeIsStructConstrain()) {
      retained.push_back(call);
    } else if (call.calleeIsStructProduct()) {
      products.push_back(call);
    }
  });
  ASSERT_EQ(products.size(), 2U);
  EXPECT_NE(products[0].getResult(0), products[1].getResult(0));
  ASSERT_EQ(retained.size(), constraints.size() - 2);
  for (auto [i, call] : llvm::enumerate(retained)) {
    EXPECT_EQ(call, constraints[i + 2]);
    // A retained obligation on the first safe child follows its new product result.
    Value expected = i == 1 ? products[0].getResult(0) : targets[i + 2];
    EXPECT_EQ(call.getArgOperands().front(), expected);
  }
}
} // namespace
