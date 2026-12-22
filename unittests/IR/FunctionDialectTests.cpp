//===-- FunctionDialectTests.cpp --------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "OpTestBase.h"

#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/Shared/Builders.h"
#include "llzk/Dialect/Struct/IR/Ops.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Parser/Parser.h>

using namespace mlir;
using namespace llzk;
using namespace llzk::component;
using namespace llzk::function;

//===------------------------------------------------------------------===//
// CallOp::build(..., TypeRange, SymbolRefAttr, ValueRange = {})
//===------------------------------------------------------------------===//

TEST_F(OpTests, testCallNoAffine_GoodNoArgs) {
  ModuleBuilder llzkBldr = newBasicFunctionsExample(0);

  auto funcA = llzkBldr.getFreeFunc(funcNameA);
  ASSERT_TRUE(succeeded(funcA));
  auto funcB = llzkBldr.getFreeFunc(funcNameB);
  ASSERT_TRUE(succeeded(funcB));

  OpBuilder bldr(funcA->getBody());
  CallOp op = CallOp::create(bldr, loc, funcB->getResultTypes(), funcB->getFullyQualifiedName());
  // module attributes {llzk.lang} {
  //   function.def @FuncA() -> index {
  //     %0 = call @FuncB() : () -> index
  //   }
  //   function.def @FuncB() -> index {
  //   }
  // }
  ASSERT_TRUE(verify(mod.get()));
  ASSERT_TRUE(verify(op, true));
}

TEST_F(OpTests, testCallNoAffine_GoodWithArgs) {
  ModuleBuilder llzkBldr = newBasicFunctionsExample(2);

  auto funcA = llzkBldr.getFreeFunc(funcNameA);
  ASSERT_TRUE(succeeded(funcA));
  auto funcB = llzkBldr.getFreeFunc(funcNameB);
  ASSERT_TRUE(succeeded(funcB));

  OpBuilder bldr(funcA->getBody());
  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 5);
  auto v2 = arith::ConstantIndexOp::create(bldr, loc, 2);
  CallOp op = CallOp::create(
      bldr, loc, funcB->getResultTypes(), funcB->getFullyQualifiedName(), ValueRange {v1, v2}
  );
  // module attributes {llzk.lang} {
  //   function.def @FuncA(%arg0: index, %arg1: index) -> index {
  //     %idx5 = arith.constant 5 : index
  //     %idx2 = arith.constant 2 : index
  //     %0 = call @FuncB(%idx5, %idx2) : (index, index) -> index
  //   }
  //   function.def @FuncB(%arg0: index, %arg1: index) -> index {
  //   }
  // }
  ASSERT_TRUE(verify(mod.get()));
  ASSERT_TRUE(verify(op, true));
}

TEST_F(OpTests, testCallNoAffine_TooFewValues) {
  ModuleBuilder llzkBldr = newBasicFunctionsExample(2);

  auto funcA = llzkBldr.getFreeFunc(funcNameA);
  ASSERT_TRUE(succeeded(funcA));
  auto funcB = llzkBldr.getFreeFunc(funcNameB);
  ASSERT_TRUE(succeeded(funcB));

  OpBuilder bldr(funcA->getBody());
  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 5);
  CallOp op = CallOp::create(
      bldr, loc, funcB->getResultTypes(), funcB->getFullyQualifiedName(), ValueRange {v1}
  );
  // module attributes {llzk.lang} {
  //   function.def @FuncA(%arg0: index, %arg1: index) -> index {
  //     %idx5 = arith.constant 5 : index
  //     %0 = call @FuncB(%idx5) : (index) -> index
  //   }
  //   function.def @FuncB(%arg0: index, %arg1: index) -> index {
  //   }
  // }
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op incorrect number of operands for callee, expected 2"
  );
}

TEST_F(OpTests, testCallNoAffine_WrongRetTy) {
  ModuleBuilder llzkBldr = newBasicFunctionsExample(1, 1);

  auto funcA = llzkBldr.getFreeFunc(funcNameA);
  ASSERT_TRUE(succeeded(funcA));
  auto funcB = llzkBldr.getFreeFunc(funcNameB);
  ASSERT_TRUE(succeeded(funcB));

  OpBuilder bldr(funcA->getBody());
  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 5);
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {bldr.getI1Type()}, funcB->getFullyQualifiedName(), ValueRange {v1}
  );
  // module attributes {llzk.lang} {
  //   function.def @FuncA(%arg0: index) -> index {
  //     %idx5 = arith.constant 5 : index
  //     %0 = call @FuncB(%idx5) : (index) -> i1
  //   }
  //   function.def @FuncB(%arg0: index) -> index {
  //   }
  // }
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op result type mismatch: expected type 'index', but found 'i1' for "
      "result number 0"
  );
}

TEST_F(OpTests, testCallNoAffine_InvalidCalleeName) {
  ModuleBuilder llzkBldr = newBasicFunctionsExample(0);

  auto funcA = llzkBldr.getFreeFunc(funcNameA);
  ASSERT_TRUE(succeeded(funcA));

  OpBuilder bldr(funcA->getBody());
  CallOp op = CallOp::create(bldr, loc, TypeRange {}, FlatSymbolRefAttr::get(&ctx, "invalidName"));
  // module attributes {llzk.lang} {
  //   function.def @FuncA() -> index {
  //     call @invalidName() : () -> ()
  //   }
  //   function.def @FuncB() -> index {
  //   }
  // }
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op references unknown symbol \"@invalidName\""
  );
}

TEST_F(OpTests, testCallNoAffine_InvalidTemplateParam) {
  auto [modBldr, tmplBldr] = newTemplateFunctionsExample(1);

  auto funcA = tmplBldr->getFreeFunc(funcNameA);
  ASSERT_TRUE(succeeded(funcA));
  auto funcB = tmplBldr->getFreeFunc(funcNameB);
  ASSERT_TRUE(succeeded(funcB));

  // create an 256-bit IntegerAttr with larger value than IndexType can hold
  APInt bigValue = APInt::getMaxValue(256);
  IntegerAttr a = IntegerAttr::get(IntegerType::get(&ctx, 256), bigValue);

  OpBuilder bldr(funcA->getBody());
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {bldr.getIndexType()}, funcB->getFullyQualifiedName(), ValueRange {},
      ArrayRef<Attribute> {a}
  );
  // module attributes {llzk.lang} {
  //   poly.template @ExampleTemplate {
  //     poly.param @T0
  //     function.def @FuncA() -> index {
  //       %0 = call @FuncB<[-1 : i256]>() : () -> index
  //     }
  //     function.def @FuncB() -> index {
  //     }
  //   }
  // }
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "'function.call' op value is too large for `index` type: -1"
  );
}

//===------------------------------------------------------------------===//
// CallOp::build(..., TypeRange, SymbolRefAttr, ArrayRef<ValueRange>,
//                    ArrayRef<int32_t>, ValueRange = {})
//===------------------------------------------------------------------===//

TEST_F(OpTests, testCallWithAffine_Good) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structB = tmplBldr->getStruct(structNameB);
  ASSERT_TRUE(succeeded(structB));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structB->getFullyQualifiedName(), bldr.getArrayAttr({m, m})
  ); // !struct.type<@StructB<[affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>]>>

  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 2);
  auto v2 = arith::ConstantIndexOp::create(bldr, loc, 4);
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef {ValueRange {v1}, ValueRange {v2}}, ArrayRef<int32_t> {1, 1}
  );
  ASSERT_TRUE(verify(mod.get()));
  ASSERT_TRUE(verify(op, true));
}

TEST_F(OpTests, testCallWithAffine_WrongStructNameInResultType) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structA = tmplBldr->getStruct(structNameA);
  ASSERT_TRUE(succeeded(structA));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structA->getFullyQualifiedName(), bldr.getArrayAttr({m, m})
  ); // !struct.type<@StructA<[affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>]>>

  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 2);
  auto v2 = arith::ConstantIndexOp::create(bldr, loc, 4);
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef {ValueRange {v1}, ValueRange {v2}}, ArrayRef<int32_t> {1, 1}
  );
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op result type mismatch: expected type "
      "'!struct.type<@ExampleTemplate::@StructB<\\[@T0, @T1\\]>>', but found "
      "'!struct.type<@ExampleTemplate::@StructA<\\[affine_map<\\(d0\\) -> \\(d0\\)>, "
      "affine_map<\\(d0\\) -> \\(d0\\)>\\]>>' for result number 0"
  );
}

TEST_F(OpTests, testCallWithAffine_TooFewMapsInResultType) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structB = tmplBldr->getStruct(structNameB);
  ASSERT_TRUE(succeeded(structB));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structB->getFullyQualifiedName(), bldr.getArrayAttr({m})
  ); // !struct.type<@StructB<[#m]>>

  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 2);
  auto v2 = arith::ConstantIndexOp::create(bldr, loc, 4);
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef {ValueRange {v1}, ValueRange {v2}}, ArrayRef<int32_t> {1, 1}
  );
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'struct.type' type has 1 parameters but \"StructB\" expects 2"
  );
}

TEST_F(OpTests, testCallWithAffine_TooManyMapsInResultType) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structB = tmplBldr->getStruct(structNameB);
  ASSERT_TRUE(succeeded(structB));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structB->getFullyQualifiedName(), bldr.getArrayAttr({m, m, m})
  ); // !struct.type<@StructB<[#m,#m,#m]>>

  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 2);
  auto v2 = arith::ConstantIndexOp::create(bldr, loc, 4);
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef {ValueRange {v1}, ValueRange {v2}}, ArrayRef<int32_t> {1, 1}
  );
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'struct.type' type has 3 parameters but \"StructB\" expects 2"
  );
}

TEST_F(OpTests, testCallWithAffine_OpGroupCountLessThanDimSizeCount) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structB = tmplBldr->getStruct(structNameB);
  ASSERT_TRUE(succeeded(structB));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structB->getFullyQualifiedName(), bldr.getArrayAttr({m, m})
  ); // !struct.type<@StructB<[affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>]>>

  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 2);
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef {ValueRange {v1}}, ArrayRef<int32_t> {1, 1}
  );
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op length of 'numDimsPerMap' attribute \\(2\\) does not match with "
      "length of 'mapOpGroupSizes' attribute \\(1\\)"
  );
}

TEST_F(OpTests, testCallWithAffine_OpGroupCountMoreThanDimSizeCount) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structB = tmplBldr->getStruct(structNameB);
  ASSERT_TRUE(succeeded(structB));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structB->getFullyQualifiedName(), bldr.getArrayAttr({m, m})
  ); // !struct.type<@StructB<[affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>]>>

  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 2);
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef {ValueRange {v1}, ValueRange {v1}, ValueRange {v1}}, ArrayRef<int32_t> {1, 1}
  );
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op length of 'numDimsPerMap' attribute \\(2\\) does not match with "
      "length of 'mapOpGroupSizes' attribute \\(3\\)"
  );
}

TEST_F(OpTests, testCallWithAffine_OpGroupCount0) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structB = tmplBldr->getStruct(structNameB);
  ASSERT_TRUE(succeeded(structB));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structB->getFullyQualifiedName(), bldr.getArrayAttr({m, m})
  ); // !struct.type<@StructB<[affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>]>>

  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef<ValueRange> {}, ArrayRef<int32_t> {1, 1}
  );
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op length of 'numDimsPerMap' attribute \\(2\\) does not match with "
      "length of 'mapOpGroupSizes' attribute \\(0\\)"
  );
}

TEST_F(OpTests, testCallWithAffine_DimSizeCount0) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structB = tmplBldr->getStruct(structNameB);
  ASSERT_TRUE(succeeded(structB));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structB->getFullyQualifiedName(), bldr.getArrayAttr({m, m})
  ); // !struct.type<@StructB<[affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>]>>

  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 2);
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef {ValueRange {v1}, ValueRange {v1}}, ArrayRef<int32_t> {}
  );
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op length of 'numDimsPerMap' attribute \\(0\\) does not match with "
      "length of 'mapOpGroupSizes' attribute \\(2\\)"
  );
}

TEST_F(OpTests, testCallWithAffine_OpGroupCount0DimSizeCount0) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structB = tmplBldr->getStruct(structNameB);
  ASSERT_TRUE(succeeded(structB));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structB->getFullyQualifiedName(), bldr.getArrayAttr({m, m})
  ); // !struct.type<@StructB<[affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>]>>

  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef<ValueRange> {}, ArrayRef<int32_t> {}
  );
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op map instantiation group count \\(0\\) does not match the number "
      "of affine map instantiations \\(2\\) required by the type"
  );
}

TEST_F(OpTests, testCallWithAffine_OpGroupSizeLessThanDimSize) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structB = tmplBldr->getStruct(structNameB);
  ASSERT_TRUE(succeeded(structB));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structB->getFullyQualifiedName(), bldr.getArrayAttr({m, m})
  ); // !struct.type<@StructB<[#m,#m]>>

  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 2);
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef {ValueRange {v1}, ValueRange {}}, ArrayRef<int32_t> {1, 1}
  );
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op map instantiation group 1 dimension count \\(1\\) exceeds group 1 "
      "size in 'mapOpGroupSizes' attribute \\(0\\)"
  );
}

TEST_F(OpTests, testCallWithAffine_OpGroupSizeMoreThanDimSize) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structB = tmplBldr->getStruct(structNameB);
  ASSERT_TRUE(succeeded(structB));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structB->getFullyQualifiedName(), bldr.getArrayAttr({m, m})
  ); // !struct.type<@StructB<[#m,#m]>>

  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 2);
  auto v2 = arith::ConstantIndexOp::create(bldr, loc, 4);
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef {ValueRange {v1}, ValueRange {v1, v2}}, ArrayRef<int32_t> {1, 1}
  );
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op instantiation of map 1 expected 0 but found 1 symbol values in "
      "\\[\\]"
  );
}

TEST_F(OpTests, testCallWithAffine_OpGroupCountAndDimSizeCountMoreThanType) {
  auto [modBldr, tmplBldr] = newTemplateStructExample(2);

  auto funcComputeA = tmplBldr->getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto funcComputeB = tmplBldr->getComputeFn(structNameB);
  ASSERT_TRUE(succeeded(funcComputeB));

  auto structB = tmplBldr->getStruct(structNameB);
  ASSERT_TRUE(succeeded(structB));

  OpBuilder bldr(funcComputeA->getBody());
  AffineMapAttr m = AffineMapAttr::get(bldr.getDimIdentityMap()); // (d0) -> (d0)
  StructType affineStructType = StructType::get(
      structB->getFullyQualifiedName(), bldr.getArrayAttr({m, m})
  ); // !struct.type<@StructB<[affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>]>>

  auto v1 = arith::ConstantIndexOp::create(bldr, loc, 2);
  auto v2 = arith::ConstantIndexOp::create(bldr, loc, 4);
  CallOp op = CallOp::create(
      bldr, loc, TypeRange {affineStructType}, funcComputeB->getFullyQualifiedName(),
      ArrayRef {ValueRange {v1}, ValueRange {v2}, ValueRange {v2}}, ArrayRef<int32_t> {1, 1, 1}
  );
  EXPECT_DEATH(
      {
        verifyOrDie(mod.get());
        verifyOrDie(op, true);
      },
      "error: 'function.call' op map instantiation group count \\(3\\) does not match the number "
      "of affine map instantiations \\(2\\) required by the type"
  );
}

//===------------------------------------------------------------------===//
// FuncDefOp classification and self values
//===------------------------------------------------------------------===//

TEST_F(OpTests, testFuncDefOpClassification) {
  auto llzkBldr = newBasicFunctionsExample(0, 0, {"compute", "constrain", "product"});
  llzkBldr.insertFullStruct(structNameA).insertProductStruct(structNameB);

  for (bool inStruct : {false, true}) {
    SCOPED_TRACE(inStruct ? "struct functions" : "free functions");
    auto compute = inStruct ? llzkBldr.getComputeFn(structNameA) : llzkBldr.getFreeFunc("compute");
    ASSERT_TRUE(succeeded(compute));
    EXPECT_TRUE(compute->nameIsCompute());
    EXPECT_FALSE(compute->nameIsConstrain());
    EXPECT_FALSE(compute->nameIsProduct());
    EXPECT_EQ(compute->isInStruct(), inStruct);
    EXPECT_EQ(compute->isStructCompute(), inStruct);
    EXPECT_FALSE(compute->isStructConstrain());
    EXPECT_FALSE(compute->isStructProduct());
    EXPECT_EQ(compute->containsStructWitnessGen(), inStruct);

    auto constrain =
        inStruct ? llzkBldr.getConstrainFn(structNameA) : llzkBldr.getFreeFunc("constrain");
    ASSERT_TRUE(succeeded(constrain));
    EXPECT_FALSE(constrain->nameIsCompute());
    EXPECT_TRUE(constrain->nameIsConstrain());
    EXPECT_FALSE(constrain->nameIsProduct());
    EXPECT_EQ(constrain->isInStruct(), inStruct);
    EXPECT_FALSE(constrain->isStructCompute());
    EXPECT_EQ(constrain->isStructConstrain(), inStruct);
    EXPECT_FALSE(constrain->isStructProduct());
    EXPECT_FALSE(constrain->containsStructWitnessGen());

    auto product = inStruct ? llzkBldr.getProductFn(structNameB) : llzkBldr.getFreeFunc("product");
    ASSERT_TRUE(succeeded(product));
    EXPECT_FALSE(product->nameIsCompute());
    EXPECT_FALSE(product->nameIsConstrain());
    EXPECT_TRUE(product->nameIsProduct());
    EXPECT_EQ(product->isInStruct(), inStruct);
    EXPECT_FALSE(product->isStructCompute());
    EXPECT_FALSE(product->isStructConstrain());
    EXPECT_EQ(product->isStructProduct(), inStruct);
    EXPECT_EQ(product->containsStructWitnessGen(), inStruct);
  }
}

TEST_F(OpTests, testFuncDefOpSelfValues) {
  auto llzkBldr = newEmptyExample();
  llzkBldr.insertFullStruct(structNameA).insertProductStruct(structNameB);
  auto structA = llzkBldr.getStruct(structNameA);
  auto structB = llzkBldr.getStruct(structNameB);
  ASSERT_TRUE(succeeded(structA));
  ASSERT_TRUE(succeeded(structB));

  auto compute = structA->getComputeFuncOp();
  auto constrain = structA->getConstrainFuncOp();
  auto product = structB->getProductFuncOp();
  ASSERT_TRUE(compute);
  ASSERT_TRUE(constrain);
  ASSERT_TRUE(product);

  OpBuilder bldr(compute.getBody());
  Value computeSelf = CreateStructOp::create(bldr, loc, structA->getType());
  ReturnOp::create(bldr, loc, computeSelf);
  EXPECT_EQ(compute.getSingleResultTypeOfCompute(), structA->getType());
  EXPECT_EQ(compute.getSelfValueFromCompute(), computeSelf);
  EXPECT_EQ(compute.getSelfValueFromWitnessGen(), computeSelf);

  bldr.setInsertionPointToStart(&constrain.getBody().front());
  ReturnOp::create(bldr, loc);
  EXPECT_EQ(constrain.getSelfValueFromConstrain(), constrain.getArgument(0));

  bldr.setInsertionPointToStart(&product.getBody().front());
  Value productSelf = CreateStructOp::create(bldr, loc, structB->getType());
  ReturnOp::create(bldr, loc, productSelf);
  EXPECT_EQ(product.getSelfValueFromProduct(), productSelf);
  EXPECT_EQ(product.getSelfValueFromWitnessGen(), productSelf);
}

//===------------------------------------------------------------------===//
// CallOp classification and self values
//===------------------------------------------------------------------===//

TEST_F(OpTests, test_calleeIs_withStructCompute) {
  ModuleBuilder llzkBldr = newStructExample();
  llzkBldr.insertComputeCall(structNameA, structNameB);
  // module attributes {llzk.lang} {
  //   struct.def @StructB {
  //     function.def @constrain(%arg0: !struct.type<@StructB>) {
  //     }
  //     function.def @compute() -> !struct.type<@StructB> {
  //     }
  //   }
  //   struct.def @StructA {
  //     function.def @constrain(%arg0: !struct.type<@StructA>) {
  //     }
  //     function.def @compute() -> !struct.type<@StructA> {
  //       %0 = call @StructB::@compute() : () -> !struct.type<@StructB>
  //     }
  //   }
  // }

  auto funcComputeA = llzkBldr.getComputeFn(structNameA);
  ASSERT_TRUE(succeeded(funcComputeA));
  auto ops = funcComputeA->getBody().getOps();
  ASSERT_FALSE(ops.empty());
  CallOp call = llvm::dyn_cast_if_present<CallOp>(*ops.begin());
  ASSERT_FALSE(call == nullptr);

  ASSERT_TRUE(call.calleeIsCompute());
  ASSERT_FALSE(call.calleeIsConstrain());
  EXPECT_FALSE(call.calleeIsProduct());
  EXPECT_TRUE(call.calleeContainsWitnessGen());

  EXPECT_TRUE(call.calleeIsInStruct());
  ASSERT_TRUE(call.calleeIsStructCompute());
  ASSERT_FALSE(call.calleeIsStructConstrain());
  EXPECT_FALSE(call.calleeIsStructProduct());
  ASSERT_TRUE(call.calleeContainsStructWitnessGen());

  EXPECT_EQ(call.getSelfValue(), call.getResult(0));
  EXPECT_EQ(call.getSelfValueFromCompute(), call.getResult(0));
  EXPECT_EQ(call.getSelfValueFromWitnessGen(), call.getResult(0));
  EXPECT_EQ(call.getSingleResultTypeOfCompute(), call.getResult(0).getType());
  EXPECT_EQ(call.getSingleResultTypeOfWitnessGen(), call.getResult(0).getType());
}

TEST_F(OpTests, test_calleeIs_withStructProduct) {
  ModuleBuilder llzkBldr = newEmptyExample();
  llzkBldr.insertProductStruct(structNameA).insertProductStruct(structNameB);
  auto caller = llzkBldr.getProductFn(structNameA);
  ASSERT_TRUE(succeeded(caller));
  auto callee = llzkBldr.getProductFn(structNameB);
  ASSERT_TRUE(succeeded(callee));

  OpBuilder bldr(caller->getBody());
  CallOp call = CallOp::create(bldr, loc, *callee);
  ASSERT_FALSE(call == nullptr);

  EXPECT_FALSE(call.calleeIsCompute());
  EXPECT_FALSE(call.calleeIsConstrain());
  ASSERT_TRUE(call.calleeIsProduct());
  EXPECT_TRUE(call.calleeContainsWitnessGen());
  EXPECT_TRUE(call.calleeIsInStruct());
  EXPECT_FALSE(call.calleeIsStructCompute());
  EXPECT_FALSE(call.calleeIsStructConstrain());
  ASSERT_TRUE(call.calleeIsStructProduct());
  ASSERT_TRUE(call.calleeContainsStructWitnessGen());

  EXPECT_EQ(call.getSelfValue(), call.getResult(0));
  EXPECT_EQ(call.getSelfValueFromProduct(), call.getResult(0));
  EXPECT_EQ(call.getSelfValueFromWitnessGen(), call.getResult(0));
  EXPECT_EQ(call.getSingleResultTypeOfProduct(), callee->getResultTypes().front());
  EXPECT_EQ(call.getSingleResultTypeOfWitnessGen(), callee->getResultTypes().front());
}

TEST_F(OpTests, test_calleeIs_withStructConstrain) {
  ModuleBuilder llzkBldr = newStructExample();
  llzkBldr.insertConstrainCall(structNameA, structNameB);
  // module attributes {llzk.lang} {
  //   struct.def @StructB {
  //     function.def @constrain(%arg0: !struct.type<@StructB>) {
  //     }
  //     function.def @compute() -> !struct.type<@StructB> {
  //     }
  //   }
  //   struct.def @StructA {
  //     member @StructB1 : !struct.type<@StructB>
  //     function.def @constrain(%arg0: !struct.type<@StructA>) {
  //       %0 = readm %arg0[@StructB1] : <@StructA>, !struct.type<@StructB>
  //       call @StructB::@constrain(%0) : (!struct.type<@StructB>) -> ()
  //     }
  //     function.def @compute() -> !struct.type<@StructA> {
  //     }
  //   }
  // }

  auto funcConstrainA = llzkBldr.getConstrainFn(structNameA);
  ASSERT_TRUE(succeeded(funcConstrainA));
  auto ops = funcConstrainA->getBody().getOps();
  ASSERT_FALSE(ops.empty());
  CallOp call = llvm::dyn_cast_if_present<CallOp>(*std::next(ops.begin()));
  ASSERT_FALSE(call == nullptr);

  ASSERT_FALSE(call.calleeIsCompute());
  ASSERT_TRUE(call.calleeIsConstrain());
  EXPECT_FALSE(call.calleeIsProduct());
  EXPECT_FALSE(call.calleeContainsWitnessGen());

  EXPECT_TRUE(call.calleeIsInStruct());
  ASSERT_FALSE(call.calleeIsStructCompute());
  ASSERT_TRUE(call.calleeIsStructConstrain());
  EXPECT_FALSE(call.calleeIsStructProduct());
  EXPECT_FALSE(call.calleeContainsStructWitnessGen());
  EXPECT_EQ(call.getSelfValue(), call.getArgOperands().front());
  EXPECT_EQ(call.getSelfValueFromConstrain(), call.getArgOperands().front());
}

TEST_F(OpTests, test_calleeIs_withGlobalCompute) {
  ModuleBuilder llzkBldr = newBasicFunctionsExample(0, 1, {"compute", "entry"});
  auto funcEntry = llzkBldr.getFreeFunc("entry");
  ASSERT_TRUE(succeeded(funcEntry));
  llzkBldr.insertFreeCall(*funcEntry, "compute");
  // module attributes {llzk.lang} {
  //   function.def @entry() -> index {
  //     %0 = call @compute() : () -> index
  //   }
  //   function.def @compute() -> index {
  //   }
  // }

  auto ops = funcEntry->getBody().getOps();
  ASSERT_FALSE(ops.empty());
  CallOp call = llvm::dyn_cast_if_present<CallOp>(*ops.begin());
  ASSERT_FALSE(call == nullptr);

  ASSERT_TRUE(call.calleeIsCompute());
  ASSERT_FALSE(call.calleeIsConstrain());
  ASSERT_TRUE(call.calleeContainsWitnessGen());
  EXPECT_FALSE(call.getSingleResultTypeOfCompute());
  EXPECT_FALSE(call.getSingleResultTypeOfWitnessGen());

  ASSERT_FALSE(call.calleeIsStructCompute());
  ASSERT_FALSE(call.calleeIsStructConstrain());
  EXPECT_FALSE(call.calleeContainsStructWitnessGen());
}

TEST_F(OpTests, test_calleeIs_withGlobalConstrain) {
  ModuleBuilder llzkBldr = newBasicFunctionsExample(0, 1, {"constrain", "entry"});
  auto funcEntry = llzkBldr.getFreeFunc("entry");
  ASSERT_TRUE(succeeded(funcEntry));
  llzkBldr.insertFreeCall(*funcEntry, "constrain");
  // module attributes {llzk.lang} {
  //   function.def @entry() -> index {
  //     %0 = call @constrain() : () -> index
  //   }
  //   function.def @constrain() -> index {
  //   }
  // }

  auto ops = funcEntry->getBody().getOps();
  ASSERT_FALSE(ops.empty());
  CallOp call = llvm::dyn_cast_if_present<CallOp>(*ops.begin());
  ASSERT_FALSE(call == nullptr);

  ASSERT_FALSE(call.calleeIsCompute());
  ASSERT_TRUE(call.calleeIsConstrain());
  EXPECT_FALSE(call.calleeContainsWitnessGen());

  ASSERT_FALSE(call.calleeIsStructCompute());
  ASSERT_FALSE(call.calleeIsStructConstrain());
  EXPECT_FALSE(call.calleeContainsStructWitnessGen());
}

TEST_F(OpTests, test_calleeIs_withGlobalStructTypes) {
  ModuleBuilder llzkBldr = newEmptyExample();
  llzkBldr.insertFullStruct("S");
  auto structS = llzkBldr.getStruct("S");
  ASSERT_TRUE(succeeded(structS));

  OpBuilder bldr(mod->getBodyRegion());
  auto producerType = bldr.getFunctionType({}, {structS->getType()});
  auto consumerType = bldr.getFunctionType({structS->getType()}, {});
  auto compute = FuncDefOp::create(bldr, loc, "compute", producerType);
  auto product = FuncDefOp::create(bldr, loc, "product", producerType);
  auto constrain = FuncDefOp::create(bldr, loc, "constrain", consumerType);
  auto entry = FuncDefOp::create(bldr, loc, "entry", bldr.getFunctionType({}, {}));
  bldr.setInsertionPointToStart(entry.addEntryBlock());

  CallOp computeCall = CallOp::create(bldr, loc, compute);
  ASSERT_TRUE(verify(computeCall, true));
  ASSERT_TRUE(computeCall.calleeIsCompute());
  ASSERT_TRUE(computeCall.calleeContainsWitnessGen());
  EXPECT_FALSE(computeCall.calleeIsStructCompute());
  EXPECT_FALSE(computeCall.calleeContainsStructWitnessGen());
  EXPECT_FALSE(computeCall.calleeIsInStruct());
  EXPECT_FALSE(computeCall.getSelfValue());
  EXPECT_EQ(computeCall.getSingleResultTypeOfCompute(), structS->getType());
  EXPECT_EQ(computeCall.getSingleResultTypeOfWitnessGen(), structS->getType());

  CallOp productCall = CallOp::create(bldr, loc, product);
  ASSERT_TRUE(verify(productCall, true));
  ASSERT_TRUE(productCall.calleeIsProduct());
  ASSERT_TRUE(productCall.calleeContainsWitnessGen());
  EXPECT_FALSE(productCall.calleeIsStructProduct());
  EXPECT_FALSE(productCall.calleeContainsStructWitnessGen());
  EXPECT_FALSE(productCall.calleeIsInStruct());
  EXPECT_FALSE(productCall.getSelfValue());
  EXPECT_EQ(productCall.getSingleResultTypeOfProduct(), structS->getType());
  EXPECT_EQ(productCall.getSingleResultTypeOfWitnessGen(), structS->getType());

  CallOp constrainCall = CallOp::create(bldr, loc, constrain, productCall.getResults());
  ASSERT_TRUE(verify(constrainCall, true));
  EXPECT_TRUE(constrainCall.calleeIsConstrain());
  EXPECT_FALSE(constrainCall.calleeContainsWitnessGen());
  EXPECT_FALSE(constrainCall.calleeIsStructConstrain());
  EXPECT_FALSE(constrainCall.calleeContainsStructWitnessGen());
  EXPECT_FALSE(constrainCall.calleeIsInStruct());
  EXPECT_FALSE(constrainCall.getSelfValue());
}

TEST_F(OpTests, test_calleeIs_withNestedFreeFunctions) {
  auto module = parseSourceString<ModuleOp>(
      R"mlir(
    module attributes {llzk.lang} {
      struct.def @S {
        function.def private @product() -> !struct.type<@S>
      }
      module @M {
        function.def nested @compute() -> index
        function.def nested @product() -> !struct.type<@S>
        function.def nested @constrain(!struct.type<@S>)
      }
      function.def @entry() {
        %i = function.call @M::@compute() : () -> index
        %s = function.call @M::@product() : () -> !struct.type<@S>
        function.call @M::@constrain(%s) : (!struct.type<@S>) -> ()
        function.return
      }
    }
  )mlir",
      &ctx
  );
  ASSERT_TRUE(module);
  auto entry = module->lookupSymbol<FuncDefOp>("entry");
  ASSERT_TRUE(entry);
  auto calls = llvm::to_vector(entry.getOps<CallOp>());
  ASSERT_EQ(calls.size(), 3u);
  EXPECT_TRUE(calls[0].calleeIsCompute());
  EXPECT_TRUE(calls[1].calleeIsProduct());
  EXPECT_TRUE(calls[2].calleeIsConstrain());

  // The prefix names a module, even when the call produces or consumes a struct.
  for (CallOp call : calls) {
    EXPECT_FALSE(call.calleeIsInStruct());
    EXPECT_FALSE(call.calleeContainsStructWitnessGen());
    EXPECT_FALSE(call.getSelfValue());
  }
}

//===------------------------------------------------------------------===//
// FuncDefOp function.arg_name attribute tests
//===------------------------------------------------------------------===//

TEST_F(OpTests, testFuncDefOpArgNameAccessors) {
  mlir::OpBuilder opBuilder(&ctx);
  opBuilder.setInsertionPointToStart(mod->getBody());

  auto funcType = opBuilder.getFunctionType({opBuilder.getI1Type(), opBuilder.getI1Type()}, {});
  auto func = function::FuncDefOp::create(opBuilder, loc, "test", funcType);

  ASSERT_FALSE(func.hasArgName(0));
  ASSERT_FALSE(func.getArgNameAttr(0));

  func.setArgName(0, "input");
  func.setArgNameAttr(1, opBuilder.getStringAttr("input/1"));

  ASSERT_TRUE(func.hasArgName(0));
  ASSERT_EQ(func.getArgNameAttr(0)->getValue(), "input");
  ASSERT_TRUE(func.hasArgName(1));
  ASSERT_EQ(func.getArgNameAttr(1)->getValue(), "input/1");
  ASSERT_FALSE(func.hasArgName(2));
  ASSERT_FALSE(func.getArgNameAttr(2));
}
