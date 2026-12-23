//===-- LLZKValidationPasses.cpp - LLZK validation passes -------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for the `-llzk-validate-member-writes`
/// pass.
///
//===----------------------------------------------------------------------===//

#include "llzk/Validators/LLZKValidationPasses.h"

#include "llzk/Analysis/AnalysisUtil.h"
#include "llzk/Analysis/MemberOverwriteAnalysis.h"
#include "llzk/Dialect/Function/IR/Ops.h"

#include <mlir/IR/BuiltinOps.h>

// Include the generated base pass class definitions.
namespace llzk {
#define GEN_PASS_DEF_MEMBERWRITEVALIDATORPASS
#include "llzk/Validators/LLZKValidationPasses.h.inc"
} // namespace llzk

using namespace llzk::component;

namespace {

class PassImpl : public llzk::impl::MemberWriteValidatorPassBase<PassImpl> {
  using Base = MemberWriteValidatorPassBase<PassImpl>;
  using Base::Base;

  void runOnOperation() override {
    StructDefOp structDef = getOperation();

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
      self = func.nameIsCompute() ? func.getSelfValueFromCompute() : func.getSelfValueFromProduct();
    }

    for (auto member : structDef.getMemberDefs()) {
      if (!written.contains({self, member.getSymName()})) {
        member->emitWarning("member may not be written to").report();
      }
    }

    for (auto [first, over] : overwrites) {
      auto diag = over->emitWarning() << "may overwrite '" << MemberDefOp::getOperationName()
                                      << "' \"@" << over.getMemberName() << '"';
      diag.attachNote(first.getLoc()) << "previously written to here";
      diag.report();
    }

    markAllAnalysesPreserved();
  }
};

} // namespace
