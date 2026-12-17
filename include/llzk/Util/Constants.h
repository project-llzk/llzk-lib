//===-- Constants.h ---------------------------------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#pragma once

namespace llzk {

/// Symbol name for the witness generation (and resp. constraint generation) functions within a
/// component.
constexpr char FUNC_NAME_COMPUTE[] = "compute";
constexpr char FUNC_NAME_CONSTRAIN[] = "constrain";
constexpr char FUNC_NAME_PRODUCT[] = "product";

/// Name of the attribute on the top-level ModuleOp that identifies the ModuleOp as the
/// root module and specifies the frontend language name that the IR was compiled from, if
/// available.
constexpr char LANG_ATTR_NAME[] = "llzk.lang";

/// Name of the attribute on a `@product` func that has been automatically aligned from
/// `@compute` + `@constrain` funcs, or on `@compute` and `@constrain` funcs that have been
/// automatically projected from a `@product` func
constexpr char DERIVED_ATTR_NAME[] = "llzk.derived";

/// Name of the attribute on the top-level ModuleOp that defines prime fields
/// used in the circuit.
constexpr char FIELD_ATTR_NAME[] = "llzk.fields";

/// Name of the attribute on the top-level ModuleOp that specifies the type of the main struct.
/// This attribute can appear zero or one times on the top-level ModuleOp and is associated with
/// a `TypeAttr` specifying the `StructType` of the main struct.
constexpr char MAIN_ATTR_NAME[] = "llzk.main";

/// Name of the attribute on aligned product program ops that specifies where they came from.
constexpr char PRODUCT_SOURCE[] = "product_source";

/// Name of the optional attribute on calls to a struct's `@compute` and `@constrain` functions that
/// identifies which two calls belong to the same child instance. The value is an arbitrary
/// attribute, compared for equality; an integer is recommended.
///
/// A matching id replaces the check that the operands of the two calls are equivalent, so whoever
/// emits it must guarantee that:
/// - the `@constrain` call reads the child instance and its inputs from the same member slots that
///   hold the result and operands of the `@compute` call,
/// - neither the inputs nor the child are modified between the two calls, and
/// - both calls execute under the same conditions and, inside loops, for the same iterations.
///
/// Give each pair of calls its own id within the parent struct. An id that is repeated for the same
/// child struct (e.g. after unrolling a loop) is ambiguous and its calls are left unaligned.
constexpr char CALL_SITE_ATTR_NAME[] = "llzk.call_site";

} // namespace llzk
