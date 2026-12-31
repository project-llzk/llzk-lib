//===-- TransformationPasses.td ------------------------*- tablegen -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef LLZK_POLYMORPHIC_TRANSFORMATION_PASSES_TD
#define LLZK_POLYMORPHIC_TRANSFORMATION_PASSES_TD

include "llzk/Pass/PassBase.td"
include "mlir/IR/EnumAttr.td"

def FlatteningCleanupModeDescription {
  string r =
      "Specifies the extent to which unused parameterized definitions (i.e. "
      "structs or free functions within a `poly.template`) are removed during "
      "the flattening pass.";
}

def FlatteningCleanupMode
    : I32EnumAttr<"FlatteningCleanupMode", FlatteningCleanupModeDescription.r,
                  [
                      // Unspecified: Leave the cleanup choice to the caller
                      // (defaults to `preimage` if not specified).
                      I32EnumAttrCase<"Unspecified", 0, "unspecified">,
                      // Disabled: No definitions are deleted.
                      I32EnumAttrCase<"Disabled", 1, "disabled">,
                      // Preimage: Only definitions that were replaced with
                      // concrete instantiations are deleted.
                      I32EnumAttrCase<"Preimage", 2, "preimage">,
                      // ConcreteAsRoot: All definitions that cannot be reached
                      // by a use-def chain from some concrete definition are
                      // deleted.
                      I32EnumAttrCase<"ConcreteAsRoot", 3, "concrete-as-root">,
                      // MainAsRoot: All definitions that cannot be reached by a
                      // use-def chain from the main struct are deleted.
                      I32EnumAttrCase<"MainAsRoot", 4, "main-as-root">,
]> {
  let cppNamespace = "::llzk::polymorphic";
  let genSpecializedAttr = 0;
}

def EmptyTemplateRemovalPass : LLZKPass<"llzk-drop-empty-templates"> {
  let summary = "Remove empty templates";
  let description = [{
    Performs the following transformations:
    - Convert templates with no constant parameters or expressions into modules.
    - Remove templates with no struct or function definitions.
  }];
}

def TemplateMonomorphizationPass : LLZKPass<"llzk-monomorphize-templates"> {
  let summary =
      "Specialize structs and free functions reachable from llzk.main";
  let description = [{
    Starting with a concrete `llzk.main`, discover and instantiate struct and
    free-function dependencies until every requested specialization has been
    processed. Reuse definitions by source symbol and concrete argument list,
    including reachable definitions with no template parameters. Free-function
    arguments may be explicit on a call or inferred from its type signature.
    Preserve source templates and control flow, and update direct type uses and
    calls to their concrete definitions. A free-function call retained in an
    unselected branch receives a concrete callee only when struct type rewriting
    changes its signature.

    Loops remain in the IR rather than being unrolled; discovery evaluates their
    iterations to identify specializations without expanding the loop bodies.
    "Rolled" calls and struct types below retain affine parameters that depend on
    those iterations or on array element indices.

    Affine calls and array values retain their parameterized types. Their
    `poly.family_specializations` and `poly.family` attributes identify the
    concrete definitions needed by later elaboration; definitions carry
    `poly.specialization_id`, `poly.origin` and `poly.arguments` attributes.
    Free-function clones carry `poly.origin` and `poly.arguments`; their
    identities are separate from the struct IDs used by families.
    `poly.family` appears on members and operations producing an array value,
    including `struct.readm` and `array.new`. Each entry names the rolled struct
    type, the enclosing array's index tuple, and the matching specialization.
    The `type` entry retains the original affine-parameterized family type; it
    identifies which struct field is being specialized within a POD element.
    `specialization` identifies the concrete clone through its
    `poly.specialization_id`. For example, an element at index 2 of a Child<i>
    family retains Child<i> in `type` and names the clone whose `poly.arguments`
    are [2]. Concrete sibling fields have no family entry.
    On a rolled call, `poly.family_specializations` lists candidates collected
    from all matching arrays and affine calls in the source instance. The list
    may be empty only when a known array has an empty dimension. A consumer
    selects a target by evaluating the argument type's affine map using the
    value's affine inputs, often an array element's indices, and matching the
    resulting arguments to `poly.arguments`.
    `poly.origin` and every struct name nested in `poly.arguments` are relative
    to the outermost `llzk.lang` root, which is also the lookup anchor when
    reloading this metadata. Cache keys use the same argument spelling, so
    requests from different roots reuse the same specialization. Substitution
    re-spells type arguments relative to the clone's root; an argument whose
    definition is outside that root is diagnosed at the instantiation site.
    Arguments to typed `poly.param` declarations are converted to the declared
    type using the conversions below, before forming a cache key. An
    incompatible argument is diagnosed. Felt-to-index conversion requires a
    known field and a reduced representative in the nonnegative signed 64-bit
    index range. Fieldless felt literals cannot determine an index. Arguments to felt
    parameters with a known field are reduced modulo its prime before forming
    the cache key and substituting uses. A felt literal with no specified field
    acquires the parameter's declared field; a different explicit field is
    rejected. A fielded argument to a fieldless felt parameter preserves its field
    and refines all fieldless felt types in the specialized definition.
    Equivalent normalized values share a specialization. With no known field,
    index-to-felt conversion requires a nonnegative value and preserves it.
    Untyped parameters retain their input
    attributes, so differently spelled numeric values can create distinct
    specializations. An `i1` parameter accepts only boolean arguments or index
    zero and one, which become false and true. Other index values fail type
    conversion at the instantiation site. The normalized boolean binding
    determines specialization identity and is used for every read and forwarded
    argument.
    Forwarding that value to an index parameter produces zero or one.
    A felt binding must be read with its exact felt type, including its field,
    even for untyped parameters. Mismatched felt types are diagnosed at
    `poly.read_const`.
    Reading it as index or i1 is diagnosed at `poly.read_const`; use an explicit
    cast after a felt read for numeric conversion. Integer bindings read as i1
    must be zero or one. Integer-to-felt reads use the same modular conversion
    as typed arguments, and negative values require a known field modulus.
    Reads whose type is a type variable use its concrete binding.

    Discovered methods and free functions must be defined and single-block.
    Supported regions are `scf.if`, signed `scf.for` with known bounds and
    positive steps, and `scf.while` with a known condition at every check.
    Unstructured branches are diagnosed. Constant evaluation uses template
    bindings and fold hooks; global and aggregate reads and call results remain
    unknown. Function arguments also begin unknown, even when a caller passes
    a constant. Required specialization arguments must resolve.
    External free functions retain their declared signatures. Calls with struct
    types rewritten to distinct clone types are diagnosed, including plain
    structs, because the declaration would otherwise have a mismatched type.
    Includes must be inlined before running this pass.
  }];
  let options = [Option<
      "specializationLimit", "max-specializations", "unsigned", "1000",
      "Maximum number of concrete struct and free-function definitions">];
}

def ConstraintFlatteningPass : LLZKPass<"llzk-flatten-constraints"> {
  let summary = "Expand main constrain into straight-line constraints";
  let description = [{
    After template monomorphization and child-member visibility preparation,
    expand main's constrain function and reachable single-block callees.
    Resolve static branches, signed `for` loops with positive steps, and `while`
    loops directly, including field-valued iterators and comparisons.

    Local arrays and PODs exist only as concrete paths bound to scalar SSA
    values. Reads resolve bindings; writes and aggregate assignments update
    local bindings without emitting allocations, copies, or writes. Aggregate
    arguments preserve identity and remain read-only during each call. Returned
    aggregates alias their original roots: caller-local roots remain shared and
    writable after the call, while function inputs and original storage remain
    read-only. Component handles preserve identity. Every array access index
    must resolve at compile time and be in bounds. Reads of uninitialized local
    leaves and writes to function inputs or original storage are diagnosed.

    Replace only main's constrain body, retaining its signature, original
    component storage, compute functions, and other definitions. Signal leaves
    are read through paths rooted in the original arguments. Live non-signal
    scalar storage is rejected; no witness variables or definitions are inferred
    from equations or compute functions. Ordinary field arithmetic remains SSA.

    Diagnose symbolic control flow, recursion, unsupported effects, and
    non-native constraint arithmetic that cannot be constant evaluated (including
    division and inversion). Non-native field operations are evaluated using the
    current call and iteration bindings and replaced with constants when foldable.
    Static integer arithmetic, affine maps, casts, and comparisons are evaluated only
    as structural facts using their fold hooks and declared overflow semantics;
    pure symbolic computations must be dead after expansion. Both felt-to-index
    and integer-to-felt casts in assert mode must fold to statically valid
    conversions even when unused. Unresolved or failing range checks for either
    cast are diagnosed, never discarded.

    Every surviving operation is checked independently. The pass permits felt
    constants, felt add/subtract/multiply/negate expressions, the equalities
    described below, original storage reads, index/i1 constants, and conversions
    of constant integers to felt. Validated integer-to-felt assertions are retained
    even when their results are unused. Any failed expansion or validation fails the
    entire pass.

    Equality constraints accept scalars of type `felt`, `index` or `i1` and arrays
    of these types with matching static shapes. Array equality expands to one
    scalar equality per pair of elements in row-major order. The same rules apply
    to each pair and to direct scalar equalities. The pass preserves `felt`
    equalities. For `index` and `i1`, it drops comparisons of the same SSA value
    or equal constants. It preserves unequal constants as a constraint of the
    original type and rejects distinct operands that cannot be evaluated at
    compile time. The pass rejects `constrain.in` and symbolic if/select conditions.
    Callees must be concrete, defined, and single-block. Recursion is unsupported
    and call nesting is limited to 256. Signed integer and `index` induction
    variables are supported. Original family handles retain their rolled types.
    Member reads use the concrete specialization's field types, which must unify
    with the exposed rolled declarations. Specialization selection and concrete
    path validation stay inside the pass; no new handle operations are emitted.
  }];
}

def FlatteningPass : LLZKPass<"llzk-flatten"> {
  let summary = "Flatten structs and unroll loops";
  let description = [{
    Performs the following transformations:
    - Instantiate the main struct, when one is specified.
    - Instantiate parameterized structs and free functions when concrete
      template arguments are available at use sites.
    - Substitute known parameters and folded template expressions in explicit
      arguments to nested calls. Preserve unresolved arguments for later instantiation.
    - Replace instantiated `poly.read_const` uses, symbolic member table
      offsets, wildcard array reads/writes, and callees rooted at concrete
      template parameters inside cloned bodies.
    - Unroll loops with statically-known trip counts. When present, trusted
      `llzk.loopbounds` annotations determine the trip count. A warning is
      emitted if this differs from a statically computed count, but the
      annotation still takes precedence. Loops exceeding `max-unroll` remain
      rolled. Array type instantiation and propagation still run inside their
      bodies.
    - Fold `affine_map` parameters of StructType and ArrayType to constant
      values using the operands at the instantiation site.
    - Scalarize pseudo-homogeneous arrays whose static elements refine to
      different concrete types after instantiation.
    - Propagate refined types through arrays, members, calls, returns, inferred
      result types, and unifiable casts until a fixpoint is reached.
    - Clean up unused parameterized definitions according to the selected
      cleanup mode, remove empty templates, and remove unused discardable
      array allocations.

    Note: Adding IR after this pass and rerunning it is not a supported
    instantiation workflow.
  }];
  // Implementation note: These options should be kept in sync with
  // `StructInliningFlatteningOptions` in `LLZKTransformationPassPipelines.h`.
  let options =
      [Option<"iterationLimit", "max-iter", "unsigned",
              /* default */ "1000",
              "Maximum number of times the pass will run if a fixpoint "
              "is not reached earlier. Unrolling loops can provide more "
              "opportunities for instantiating structs but the converse "
              "is true as well. Thus, the pass will run multiple times "
              "until no further changes can be made or the upper limit "
              "provided in this option is reached.">,
       Option<
           "unrollIterationLimit", "max-unroll", "uint64_t",
           /* default */ "100000",
           "Maximum trip count for each loop unrolled, including annotated "
           "loops. Exceeding this limit warns and leaves the loop unchanged. "
           "A value of zero only permits removal of zero-trip loops.">,
       Option<"cleanupMode", "cleanup",
              "::llzk::polymorphic::FlatteningCleanupMode",
              /* default */
              "::llzk::polymorphic::FlatteningCleanupMode::Unspecified",
              FlatteningCleanupModeDescription.r, [{::llvm::cl::values(
                clEnumValN(::llzk::polymorphic::FlatteningCleanupMode::Unspecified,
                           stringifyFlatteningCleanupMode(::llzk::polymorphic::FlatteningCleanupMode::Unspecified),
                           "Use the cleanup mode specified by the calling pipeline (defaults to `preimage` if not specified)."),
                clEnumValN(::llzk::polymorphic::FlatteningCleanupMode::Disabled,
                           stringifyFlatteningCleanupMode(::llzk::polymorphic::FlatteningCleanupMode::Disabled),
                           "No definitions are deleted."),
                clEnumValN(::llzk::polymorphic::FlatteningCleanupMode::Preimage,
                           stringifyFlatteningCleanupMode(::llzk::polymorphic::FlatteningCleanupMode::Preimage),
                           "Only definitions that were replaced with concrete instantiations are deleted."),
                clEnumValN(::llzk::polymorphic::FlatteningCleanupMode::ConcreteAsRoot,
                           stringifyFlatteningCleanupMode(::llzk::polymorphic::FlatteningCleanupMode::ConcreteAsRoot),
                           "All definitions that cannot be reached by a use-def chain from some concrete definition are deleted."),
                clEnumValN(::llzk::polymorphic::FlatteningCleanupMode::MainAsRoot,
                           stringifyFlatteningCleanupMode(::llzk::polymorphic::FlatteningCleanupMode::MainAsRoot),
                           "All definitions that cannot be reached by a use-def chain from the \"Main\" struct are deleted.")
          )}]>,
  ];
}

def WildcardArraySpecializationPass
    : LLZKPass<"llzk-specialize-wildcard-arrays"> {
  let summary =
      "Refine wildcard array casts and specialize concrete call targets";
  let description = [{
    Refines `poly.unifiable_cast` results when wildcard `array.type` dimensions can be replaced
    with concrete integer sizes from the input type. Then specializes free functions, extern
    declarations, and whole structs for calls whose wildcard array dimensions have become concrete.

    This pass is intended to run after `llzk-flatten`. It iterates to a fixpoint so newly-refined
    cast result types can enable further callable specialization in later iterations.
  }];
  let options = [Option<"iterationLimit", "max-iter", "unsigned",
                        /* default */ "1000",
                        "Maximum number of iterations before the pass gives up "
                        "reaching a fixpoint.">];
}

def TypeVarInferencePass : LLZKPass<"llzk-infer-tvar"> {
  let summary = "Infer concrete function types for polymorphic type variables";
  let description = [{
    Infers concrete replacements for `!poly.tvar` template parameters from operations in
    `function.def` or `poly.expr` bodies, such as `poly.unifiable_cast` between a type variable
    and a more concrete type (which means for maximum effect you should run it before other
    optimization passes that can remove `poly.unifiable_cast`). Rewrites affected function
    signatures and body types, removes redundant casts, drops resolved `poly.param` declarations,
    and updates call-site template parameter lists.

    The pass also creates template-local instantiated versions of functions for each
    type-variable replacement. The `llzk-flatten` pass performs similar instantiation of type
    variables but only as part of its more extensive lowering and flattening, all of which may
    not be desired in some cases (hence the utility of this pass).

    This pass may result in `poly.template` containing no `poly.param` or `poly.expr`. Run
    `llzk-drop-empty-templates` after this pass to simplify these templates.
  }];
}

#endif // LLZK_POLYMORPHIC_TRANSFORMATION_PASSES_TD
