//===-- StructDialectTests.cpp ----------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "../LLZKTestBase.h"

#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/Shared/Builders.h"
#include "llzk/Dialect/Struct/IR/Ops.h"

#include <mlir/Parser/Parser.h>

namespace {

class StructDialectTests : public LLZKTest {};

TEST_F(StructDialectTests, FunctionLookupsDuringConstruction) {
  auto module = llzk::createLLZKModule(&ctx, loc);
  llzk::ModuleBuilder builder(module.get());
  auto structDef = builder.insertEmptyStruct("S").getStruct("S");
  ASSERT_TRUE(mlir::succeeded(structDef));

  EXPECT_FALSE(structDef->getComputeFuncOp());
  EXPECT_FALSE(structDef->getConstrainFuncOp());
  EXPECT_FALSE(structDef->getProductFuncOp());
  EXPECT_FALSE(structDef->getWitnessGenFuncOp());
  EXPECT_FALSE(structDef->hasComputeConstrain());

  auto compute = llzk::ModuleBuilder::buildComputeFn(*structDef, loc);
  EXPECT_EQ(structDef->getComputeFuncOp(), compute);
  EXPECT_FALSE(structDef->getConstrainFuncOp());
  EXPECT_EQ(structDef->getWitnessGenFuncOp(), compute);
  EXPECT_FALSE(structDef->hasComputeConstrain());

  auto constrain = llzk::ModuleBuilder::buildConstrainFn(*structDef, loc);
  EXPECT_EQ(structDef->getConstrainFuncOp(), constrain);
  EXPECT_FALSE(structDef->getProductFuncOp());
  EXPECT_EQ(structDef->getWitnessGenFuncOp(), compute);
  EXPECT_TRUE(structDef->hasComputeConstrain());

  compute.erase();
  EXPECT_FALSE(structDef->getComputeFuncOp());
  EXPECT_EQ(structDef->getConstrainFuncOp(), constrain);
  EXPECT_FALSE(structDef->getWitnessGenFuncOp());
  EXPECT_FALSE(structDef->hasComputeConstrain());
}

TEST_F(StructDialectTests, HasComputeConstrainIgnoresMembers) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(
      R"mlir(
    module attributes {llzk.lang} {
      struct.def @S {
        struct.member @compute : !felt.type
        struct.member @constrain : !felt.type
        function.def @product() -> !struct.type<@S> {
          %self = struct.new : <@S>
          function.return %self : !struct.type<@S>
        }
      }
    }
  )mlir",
      &ctx
  );
  ASSERT_TRUE(module);

  auto structDef = module->lookupSymbol<llzk::component::StructDefOp>("S");
  ASSERT_TRUE(structDef);
  EXPECT_FALSE(structDef.getComputeFuncOp());
  EXPECT_FALSE(structDef.getConstrainFuncOp());
  EXPECT_FALSE(structDef.hasComputeConstrain());
  auto product = structDef.getProductFuncOp();
  ASSERT_TRUE(product);
  EXPECT_EQ(structDef.getWitnessGenFuncOp(), product);
}

TEST_F(StructDialectTests, WitnessGenPrefersComputeOverProduct) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(
      R"mlir(
    module attributes {llzk.lang} {
      struct.def @S {
        function.def private @product() -> !struct.type<@S>
        function.def private @compute() -> !struct.type<@S> attributes {llzk.derived}
        function.def private @constrain(!struct.type<@S>) attributes {llzk.derived}
      }
    }
  )mlir",
      &ctx
  );
  ASSERT_TRUE(module);

  auto structDef = module->lookupSymbol<llzk::component::StructDefOp>("S");
  ASSERT_TRUE(structDef);
  ASSERT_TRUE(structDef.getProductFuncOp());
  ASSERT_TRUE(structDef.getComputeFuncOp());
  EXPECT_TRUE(structDef.hasComputeConstrain());
  EXPECT_EQ(structDef.getWitnessGenFuncOp(), structDef.getComputeFuncOp());
}

} // namespace
