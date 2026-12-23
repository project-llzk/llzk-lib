//===-- LLZKEnforceNoOverwritePass.cpp --------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2026 Project LLZK
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements the `-llzk-enforce-no-overwrite` pass.
///
//===----------------------------------------------------------------------===//

#include "llzk/Analysis/AnalysisUtil.h"
#include "llzk/Analysis/MemberOverwriteAnalysis.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/Struct/IR/Ops.h"
#include "llzk/Transforms/LLZKTransformationPasses.h"

#include <mlir/Analysis/DataFlowFramework.h>

#include <llvm/Support/Debug.h>

#include <memory>

namespace llzk {
#define GEN_PASS_DEF_ENFORCENOMEMBEROVERWRITEPASS
#include "llzk/Transforms/LLZKTransformationPasses.h.inc"
} // namespace llzk

#define DEBUG_TYPE "llzk-enforce-no-overwrites-pass"

namespace {

using namespace llzk;

class PassImpl : public llzk::impl::EnforceNoMemberOverwritePassBase<PassImpl> {
  using Base = EnforceNoMemberOverwritePassBase<PassImpl>;
  using Base::Base;

  void runOnOperation() override {
    getOperation()->walk([this](component::StructDefOp structDef) {
      auto result = analyzeStruct(structDef);
      if (failed(result)) {
        signalPassFailure();
        return;
      }
      const auto &[overwrites, written] = *result;
      auto func = structDef.getComputeFuncOp();
      if (!func) {
        func = structDef.getProductFuncOp();
      }
      mlir::Value self;
      if (!func.getBody().empty()) {
        self =
            func.nameIsCompute() ? func.getSelfValueFromCompute() : func.getSelfValueFromProduct();
      }

      for (auto member : structDef.getMemberDefs()) {
        if (!written.contains({self, member.getSymName()})) {
          signalPassFailure();
        }
      }

      if (!overwrites.empty()) {
        signalPassFailure();
      }
    });
  }
};

} // namespace
