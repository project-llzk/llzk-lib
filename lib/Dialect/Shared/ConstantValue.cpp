//===-- ConstantValue.cpp ---------------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "llzk/Dialect/Shared/ConstantValue.h"

#include "llzk/Dialect/Felt/IR/Ops.h"

#include <mlir/Dialect/Arith/IR/Arith.h>

using namespace mlir;

namespace llzk {
using mlir::IntegerAttr;

FailureOr<DynamicAPInt> getConstantValue(mlir::Value value) {
  if (auto feltConst = value.getDefiningOp<felt::FeltConstantOp>()) {
    return feltConst.getValue().getReducedValueOrRaw();
  }
  if (auto indexConst = value.getDefiningOp<arith::ConstantIndexOp>()) {
    return toDynamicAPInt(cast<IntegerAttr>(indexConst.getValue()).getValue());
  }
  if (auto intConst = value.getDefiningOp<arith::ConstantIntOp>()) {
    return toDynamicAPInt(cast<mlir::IntegerAttr>(intConst.getValue()).getValue());
  }
  return failure();
}
} // namespace llzk
