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
#include "llzk/Dialect/Struct/IR/Ops.h"

#include <mlir/Parser/Parser.h>

namespace {

class StructDialectTests : public LLZKTest {};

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
}

} // namespace
