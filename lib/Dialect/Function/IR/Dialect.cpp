//===-- Dialect.cpp - Dialect method implementations ------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "llzk/Dialect/Function/IR/Dialect.h"

#include "llzk/Dialect/Function/IR/Attrs.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/LLZK/IR/Versioning.h"

#include <mlir/IR/DialectImplementation.h>

#include <llvm/ADT/TypeSwitch.h>

// TableGen'd implementation files
#include "llzk/Dialect/Function/IR/Dialect.cpp.inc"

// Need a complete declaration of storage classes for below
#define GET_ATTRDEF_CLASSES
#include "llzk/Dialect/Function/IR/Attrs.cpp.inc"

//===------------------------------------------------------------------===//
// LLZK FunctionDialect
//===------------------------------------------------------------------===//

auto llzk::function::FunctionDialect::initialize() -> void {
  // clang-format off
  addOperations<
    #define GET_OP_LIST
    #include "llzk/Dialect/Function/IR/Ops.cpp.inc"
  >();

  addAttributes<
    #define GET_ATTRDEF_LIST
    #include "llzk/Dialect/Function/IR/Attrs.cpp.inc"
  >();
  // clang-format on
  addInterfaces<LLZKDialectBytecodeInterface<FunctionDialect>>();
}

mlir::LogicalResult llzk::function::FunctionDialect::verifyOperationAttribute(
    mlir::Operation *op, mlir::NamedAttribute attr
) {
  if (attr.getName() == DeterministicAttr::name) {
    if (!llvm::isa<FuncDefOp>(op)) {
      return op->emitError() << '\'' << DeterministicAttr::name << "' attribute is only valid on '"
                             << FuncDefOp::getOperationName() << '\'';
    }
    if (!llvm::isa<mlir::UnitAttr>(attr.getValue())) {
      return op->emitError() << '\'' << DeterministicAttr::name
                             << "' attribute must be a unit attribute";
    }
  }
  return mlir::success();
}
