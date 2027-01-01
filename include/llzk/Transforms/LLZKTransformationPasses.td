//===-- LLZKTransformationPasses.td ------------------------*- tablegen -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef LLZK_TRANSFORMATION_PASSES_TD
#define LLZK_TRANSFORMATION_PASSES_TD

include "llzk/Pass/PassBase.td"

def InferDeterminismAttributePass : LLZKPass<"infer-determinism-attribute"> {
  let summary = "Infer the function.deterministic function attribute";
  let description = [{
    Infer and preserve `function.deterministic` when the function has no
    nondeterministic operations, reads, or calls. Reject recursive functions
    and require definite writes to every returned record, member, or array
    element at function exit. The write lattice cannot prove full coverage
    for dynamic arrays or nested aggregates. Warn when removing an existing
    annotation. Leave external declarations unchanged.
  }];
}

def RedundantReadAndWriteEliminationPass
    : LLZKPass<"llzk-duplicate-read-write-elim"> {
  let summary = "Remove redundant reads and writes";
  let description = [{
    Remove redundant or unnecessary reads and writes to struct members, arrays,
    globals, and RAM. Global writes are removed when they are overwritten or
    write an already-known value. RAM stores require the same translated address
    SSA value.

    Struct-member accesses match only when the base, member, table offset,
    affine map metadata, and translated affine operands match. Omitted
    member-read offsets and member writes denote the current row.

    Stateful reads are reused when the current analysis state proves the read
    observes the same value. Writes and stores update that known state, while
    unknown or non-read state effects invalidate it.
  }];
}

def RedundantOperationEliminationPass : LLZKPass<"llzk-duplicate-op-elim"> {
  let summary = "Remove redundant operations";
  let description = [{
    Remove equivalent memory-effect-free operations and duplicate LLZK constraints.

    Pass should be run after `llzk-duplicate-read-write-elim` for maximum effect.
  }];
}

def UnusedDeclarationEliminationPass
    : LLZKPass<"llzk-unused-declaration-elim"> {
  let summary = "Remove unused member and struct declarations";
  let description = [{
    Remove member and struct declarations that are unused within the current compilation
    unit. Note that this pass may cause linking issues with external modules that
    depend on any unused member and struct declarations from this compilation unit.

    Pass should be run after `llzk-duplicate-read-write-elim`
    and `llzk-duplicate-op-elim` for maximum effect.
  }];
  let options = [Option<"removeStructs", "remove-structs", "bool",
                        /* default */ "false",
                        "Whether to remove unused struct definitions as well. "
                        "Requires module to declare a Main component, "
                        "otherwise all components will appear unused.">,
  ];
}

def RemoveUnusedDiscardableAllocationsPass
    : LLZKPass<"llzk-remove-unused-discardable-allocations"> {
  let summary = "Remove unread discardable allocations and their dead stores";
  let description = [{
    Remove ops with the selected allocator operation name when they are marked with
    `MemAlloc<DiscardableAllocationResource>`, the allocation has no reads, and every direct user is
    a discardable allocation accessor that can be erased as a dead store.
  }];
  let options = [Option<
      "allocatorOpName", "allocator-op", "std::string",
      /* default */ "\"\"",
      "Operation name of the discardable allocator to remove">];
}

def PolyLoweringPass : LLZKPass<"llzk-poly-lowering-pass"> {
  let summary =
      "Lower the degree of all polynomial equations to a specified maximum";
  let description = [{
    Rewrites constraint expressions into an (observationally) equivalent system where the degree of
    every polynomial is less than or equal to the specified maximum.

    High-degree subexpressions are factored into auxiliary struct members. The pass also recurses
    through degree-neutral roots such as `felt.add`, `felt.sub`, and `felt.neg`, so composite
    equality operands and struct constrain call arguments satisfy their degree bounds.

    The pass expects an already-flattened, straight-line `constrain` body. Run `llzk-flatten` or
    another control-flow lowering pass before this pass; nested-region, successor-bearing, or
    multi-block constrain functions are rejected instead of being rewritten with
    component-lifetime auxiliary members. Compute functions may contain control flow; auxiliary
    computations and writes are materialized on every return path. When auxiliaries are needed,
    each returned component must resolve through CFG or region-branch forwarding to one local
    `struct.new` result that dominates that return. Different returns may use different allocations.
    Unknown or ambiguous origins and non-dominating allocations are rejected. Auxiliary writes
    target the resolved allocation immediately before the return, after preceding member updates.

    Rebuilding aggregate reads requires stable storage. The pass checks preceding constrain
    operations and compute input mutations using one storage-origin and effect analysis,
    including helper bodies. Read-only helpers and disjoint allocations are supported.
    Unknown effects, external helpers, recursive call cycles, and uncertain storage origins
    are conservatively rejected when they may affect a reconstructed read. Different
    subpaths and aggregate copies are not proven disjoint by this analysis.

    With `main-only=true`, only llzk.main is processed and generated auxiliaries
    are marked as signals so a subsequent signal layout includes them. This is
    used after constraint flattening, which retains source definitions and
    aggregate storage reads. `mark-auxiliary-signals=true` also marks auxiliaries
    when lowering all components.

    This pass is best used on already-flattened input as part of the `-llzk-full-poly-lowering`
    pipeline, which includes additional cleanup passes to ensure correctness and optimal
    performance.
  }];
  let options =
      [Option<"mainOnly", "main-only", "bool", "false",
              "Lower only llzk.main and mark generated auxiliaries as signals">,
       Option<"markAuxiliarySignals", "mark-auxiliary-signals", "bool", "false",
              "Mark generated auxiliaries as signals for R1CS layout">,
       Option<"maxDegree", "max-degree", "unsigned",
              /* default */ "2",
              "Maximum degree of constraint polynomials "
              "(default 2, minimum 2)">,
  ];
}

def ComputeConstrainToProductPass
    : LLZKPass<"llzk-compute-constrain-to-product"> {
  let summary = "Replace separate `@compute` and `@constrain` functions in a "
                "struct with a single `@product` function";
  let description = summary;
  let options =
      [Option<"rootStruct", "root-struct", "std::string",
              /* default */ "\"Main\"",
              "Root struct at which to start alignment "
              "(default to `@Main`)">,
       Option<"assumeSubcomponentSoundness", "assume-subcomponent-soundness",
              "bool", "false",
              "Assume sound subcomponents and forward aligned product results "
              "to dominated uses of constraint self in both compute and "
              "constrain">];
}

def FuseProductControlFlowPass : LLZKPass<"llzk-fuse-product-control-flow"> {
  let summary =
      "Fuse matching compute/constrain control flow in a `@product` function";
  let description = [{
    Fuse uniquely matched compute/constrain `scf.for` and `scf.if` siblings in `@product`
    functions. A pair must contain one compute-side candidate and one constrain-side candidate.
    The pass determines the side from each candidate operation rather than inferring it from nested
    operations. Unmatched, ambiguous, or unsafe pairs remain unchanged.

    **Loops.** Loop pairs must be in the same block with the compute loop first.
    Each lower bound, upper bound, and step must be the same SSA value, equal integer constants,
    or same-block `poly.read_const` operations naming the same binding; the pass does not infer
    arithmetic equivalence. Both loops must use the same signed or unsigned comparison mode;
    the fused loop preserves SCF's `unsignedCmp` unit attribute when present.

    Fusion interleaves the loop bodies, so the compute loop must be
    memory-effect-free and speculatable. The constrain loop may contain `constrain.eq`,
    `constrain.in`, `llzk.nondet`, nested conditionals, speculatable `scf.for` operations, and other
    operations that MLIR proves pure. Storage effects, calls, allocation, traps, `scf.while`, and
    unknown effects prevent fusion.

    Compute-side operations moved after the constrain loop retain their relative order and must be
    direct member writes or operations that MLIR proves pure; every other intervening operation
    must be pure. A member write cannot move across observable effects in the constrain loop, and
    moving any result must preserve dominance.

    **Conditionals.** Conditional pairs must be in the same block with the compute op first, use
    the exact same SSA condition, both have or both omit an else region, have compatible attributes,
    and have a resultless constrain op. After ignoring whether a conditional is compute-side or
    constrain-side, all remaining attributes on the conditionals and each pair of corresponding
    `scf.yield` operations must be exactly equal and are retained on the fused operations. Each
    fused branch keeps compute operations before constrain operations and preserves the compute
    results.

    Between the pair, the pass permits only direct member writes of compute-if results and
    matching constrain-side signal member reads without a table offset. Each such read must have
    operands available before the compute op and at least one use, all within the constrain-side
    conditional, and must match exactly one intervening write. The read remains the constraint
    operand rather than being replaced by the compute result. Hoisting also requires MLIR to prove
    the entire compute conditional pure; nested effects or non-speculatable operations prevent
    fusion. Other intervening operations prevent fusion.

    Fused conditionals and their `scf.yield` operations combine source locations.
  }];
}

def EnforceNoMemberOverwritePass : LLZKPass<"llzk-enforce-no-overwrite"> {
  let summary = "Checks that every struct member is written exactly once";
  let description = [{
      This pass currently reports an error if any struct member may not be written
      exactly once (i.e. overwritten or left uninitialized), and does not
      attempt to perform any repairs (e.g. SSA-ifying overwritten struct
      members, or default-initializing unwritten members). This pass
      overapproximates conditionals, and can result in false positives.
  }];
}

def InlineFreeFunctionsPass : LLZKPass<"llzk-inline-free-functions"> {
  let summary = "Inline calls to free functions";
  let description = [{
    Inlines `function.call` operations inside `function.def` bodies when the
    target is a free `function.def` directly inside the pass's root
    `builtin.module` or within a nested module or template if every symbol
    reference in the function can be resolved from the root module. Calls
    to other nested functions, included functions, and calls outside
    `function.def` bodies are left unchanged.

    After inlining, free functions that have no remaining symbol uses anywhere
    in the module are erased. This cleanup applies to every non-external free
    function within the pass's root module, regardless of its symbol visibility
    or whether any call to it was inlined.

    Inlining is best effort: free functions that participate in a call
    cycle are skipped (inlining one would re-materialize its calls
    forever). If inlining a callee fails, its remaining calls are left in
    place with a warning while processing continues with other callees.
  }];
}

def WhileToForPass : LLZKPass<"llzk-while-to-for"> {
  let summary =
      "Converts scf.while loops to equivalent scf.for loops when possible";
  let description = [{
    This pass identifies scf.while loops that have an induction variable and
    a uniform step, and converts them to equivalent scf.for loops, which are
    preferred by some analyses.

    Annotated loopbounds must have nonnegative bounds and a positive step,
    all within the nonnegative index range. The induction value after the
    final increment must also fit in index; otherwise the annotated loop is
    left unchanged with a warning. Annotated values are materialized directly
    as index constants without field reduction. However, when the original
    variable is a felt, the conversion to its field representative is necessary
    and the cast uses `assert` overflow semantics for empty loops or when every
    executed induction value is within the known field, and `wrap` otherwise.

    Condition regions containing non-pure operations also execute after
    the scf.for loop using the final loop-carried values.

    Internal bound and step dependencies are cloned in dependency order when
    they are pure, regionless, and independent of loop-carried values. External
    dependencies must dominate the loop. Unsupported dependencies leave the
    while loop unchanged with a warning.

    This pass may introduce some spurious felt/index casts which should be
    cleaned up by --canonicalize.
  }];
}

#endif // LLZK_TRANSFORMATION_PASSES_TD
