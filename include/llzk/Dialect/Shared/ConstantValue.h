//===-- ConstantValue.h -----------------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
/// \file
/// This file implements helpers for extracting constants from SSA values
//===----------------------------------------------------------------------===//

#pragma once

#include <mlir/IR/Value.h>

#include <llvm/ADT/DynamicAPInt.h>
#include <llvm/Support/LogicalResult.h>

namespace llzk {

/// If `value` is the result of a constant op, return the associated constant
llvm::FailureOr<llvm::DynamicAPInt> getConstantValue(mlir::Value value);

} // namespace llzk
