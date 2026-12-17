//===-- PCL.h ---------------------------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#pragma once

#include <mlir/IR/BuiltinOps.h>
#include <mlir/Support/LogicalResult.h>

namespace pcl {
/// Configuration parameters for the PCL to Lisp translation.
struct PCLTargetConfig {
  bool compressedLines = false;
};

mlir::LogicalResult
moduleToPcl(mlir::ModuleOp mod, llvm::raw_ostream &os, PCLTargetConfig config = {});
} // namespace pcl
