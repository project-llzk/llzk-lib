//===-- Matchers.h ----------------------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#pragma once

#include "llzk/Dialect/Bool/IR/Ops.h"
#include "llzk/Dialect/Felt/IR/Ops.h"
#include "llzk/Dialect/Struct/IR/Ops.h"

#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/Operation.h>
#include <mlir/IR/Value.h>

#include <variant>

namespace llzk {

/// The before/body argument position and exclusive upper bound of a felt while-loop guard.
struct WhileGuard {
  unsigned argumentNumber;
  mlir::Value upperBound;
};

/// Identifies the part of a while-loop guard that did not match.
enum class WhileGuardFailure : std::uint8_t { Comparison, InductionArgument };

/// Match `bool.cmp lt(%i, %upper)` when `scf.condition` forwards the before argument
/// `%i` to the same position in the body. Other arguments and the backedge are unrestricted.
inline std::variant<WhileGuard, WhileGuardFailure> matchWhileGuard(mlir::scf::WhileOp op) {
  auto condition = op.getConditionOp();
  if (condition->getNumOperands() == 0) {
    return WhileGuardFailure::Comparison;
  }
  auto cmp = condition.getCondition().getDefiningOp<boolean::CmpOp>();
  if (!cmp || cmp->getNumOperands() != 2 || cmp.getPredicate() != boolean::FeltCmpPredicate::LT) {
    return WhileGuardFailure::Comparison;
  }

  auto argument = llvm::dyn_cast<mlir::BlockArgument>(cmp.getLhs());
  if (!argument || argument.getOwner() != op.getBeforeBody()) {
    return WhileGuardFailure::InductionArgument;
  }
  unsigned position = argument.getArgNumber();
  auto forwarded = condition.getArgs();
  if (position >= forwarded.size() || position >= op.getAfterArguments().size() ||
      forwarded[position] != argument) {
    return WhileGuardFailure::InductionArgument;
  }
  return WhileGuard {position, cmp.getRhs()};
}

/// @brief This matcher will either match on `lhs op rhs` or `rhs op lhs`. If
/// `LhsMatcher` == `RhsMatcher`, using this matcher is unnecessary.
/// @tparam ...OpTypes The types of ops that can be matched.
template <typename LhsMatcher, typename RhsMatcher, typename... OpTypes> struct CommutativeMatcher {

  CommutativeMatcher(LhsMatcher lhs, RhsMatcher rhs) : lhsMatcher(lhs), rhsMatcher(rhs) {}

  bool match(mlir::Operation *op) {
    using namespace mlir::detail;
    if (!isa<OpTypes...>(op) || op->getNumOperands() != 2) {
      return false;
    }
    bool res = matchOperandOrValueAtIndex(op, 0, lhsMatcher) &&
               matchOperandOrValueAtIndex(op, 1, rhsMatcher);
    if (!res) {
      res = matchOperandOrValueAtIndex(op, 1, lhsMatcher) &&
            matchOperandOrValueAtIndex(op, 0, rhsMatcher);
    }
    return res;
  }

  LhsMatcher lhsMatcher;
  RhsMatcher rhsMatcher;
};

template <typename OpType, typename LhsMatcher, typename RhsMatcher>
auto m_CommutativeOp(LhsMatcher lhs, RhsMatcher rhs) {
  return CommutativeMatcher<LhsMatcher, RhsMatcher, OpType>(lhs, rhs);
}

/// @brief Matches and optionally captures a SourceRef base value, which is either a member
/// read or a block argument (i.e., an input to a `@constrain` or `@compute` function).
struct RefValueCapture {
  mlir::Value *what;
  RefValueCapture(mlir::Value *capture) : what(capture) {}

  bool match(mlir::Value v) const {
    if (isa<mlir::BlockArgument>(v) ||
        isa_and_present<component::MemberReadOp>(v.getDefiningOp())) {
      if (what) {
        *what = v;
      }
      return true;
    }
    return false;
  }
};

inline RefValueCapture m_RefValue() { return RefValueCapture(nullptr); }

inline RefValueCapture m_RefValue(mlir::Value *capture) { return RefValueCapture(capture); }

/// @brief Matches and optionally captures a felt constant.
struct ConstantCapture {
  felt::FeltConstantOp *what;
  ConstantCapture(felt::FeltConstantOp *capture) : what(capture) {}

  bool match(mlir::Value v) const {
    if (auto match = dyn_cast_if_present<felt::FeltConstantOp>(v.getDefiningOp())) {
      if (what) {
        *what = match;
      }
      return true;
    }
    return false;
  }
};

inline ConstantCapture m_Constant() { return ConstantCapture(nullptr); }

inline ConstantCapture m_Constant(felt::FeltConstantOp *capture) {
  return ConstantCapture(capture);
}

} // namespace llzk
