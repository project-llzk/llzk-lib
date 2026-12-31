//===-- Types.td -------------------------------------------*- tablegen -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#ifndef LLZK_STRUCT_TYPES
#define LLZK_STRUCT_TYPES

include "llzk/Dialect/Shared/Types.td"
include "llzk/Dialect/Struct/IR/Dialect.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypes.td"
include "mlir/Interfaces/MemorySlotInterfaces.td"
include "mlir/IR/BuiltinTypeInterfaces.td"

class StructDialectType<string name, string typeMnemonic,
                        list<Trait> traits = []>
    : TypeDef<StructDialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def LLZK_StructType : StructDialectType<"Struct", "type"> {
  let summary = "circuit component";
  let description = [{
    Type of a `struct.def` instance. Struct values are identity-bearing, pointer-like
    handles to mutable component instances rather than bags of member values. Copying
    a struct value copies the handle and preserves the identity of the referenced
    component; it does not duplicate the component's members, signals, or tables.

    A supplied argument list has one entry per `poly.param` in the `poly.template`
    containing the referenced `struct.def`, in declaration order. For a definition
    with no template parameters, the list may be omitted or written as `[]`.
    Each argument must be one of the following:
      - IntegerAttr (with index or i1 type), specifying a fixed parameter value; the
        wildcard (`?`) is not allowed
      - FeltConstAttr, specifying a finite-field parameter value.
      - SymbolRefAttr, referencing a template binding or a constant `global.def`.
      - AffineMapAttr, for a varying parameter that is unrestricted or restricted
        to `index`, `i1`, or felt. Its integer result is converted to the declared
        parameter type during specialization using the same rules as a concrete integer argument.
      - TypeAttr, specifying a type; a `!poly.tvar` restriction also accepts a
        symbol naming a type-valued `poly.param`.

    Symbolic arguments referencing template bindings without a type restriction are checked during
    instantiation, once their values are resolved; the resolved arguments must then satisfy the
    parameter restrictions. A type variable within the `poly.template` body can only reference
    parameters with a `!poly.tvar` restriction or no restriction.
    A constant global used as a parameter must match the declared parameter type, allowing a specific felt field
    to refine a fieldless felt restriction; they do not use the cross-type numeric conversions
    described below.
    A local `poly.param` or `poly.expr` binding typed as `i1` or felt may still be passed as an
    argument to an `index` parameter (and an `index` binding to an `i1` or felt parameter),
    deferring value conversion and range checks to monomorphization.
    Monomorphization checks conversion values: felt-to-index requires a known field and a reduced
    value in the nonnegative signed 64-bit range, and index-to-`i1` requires zero or one.

    A felt restriction accepts integer literals. A fieldless felt restriction also accepts
    fieldless or explicitly fielded felt constants and symbols. A concrete field supplied
    to a fieldless parameter refines every fieldless felt type in the specialized definition,
    including nested aggregate types, constants, function signatures, and region arguments.
    A felt constant resolved from an untyped binding can also select this field. The concrete
    field remains part of the specialized arguments and types, distinguishing specializations
    using different fields. Conflicting fields for a shared fieldless type are rejected.
    Partial instantiations retain this default type by adding a `poly.felt_type` attribute so later
    instantiation passes also refine newly resolved type arguments.
    A fielded felt restriction accepts a fieldless felt literal by assigning it the required field.
    Explicitly fielded constants and typed felt symbols must already have the matching field;
    a symbol declared with a fieldless felt type therefore cannot satisfy a fielded restriction.
    Restrictions also apply recursively to type arguments, including in `llzk.main`.

    ```llzk
    // Type for struct `A` with no parameters.
    !struct.type<@A>

    // Type for struct `B` with IntegerAttr and SymbolRefAttr parameters.
    !struct.type<@B<[5, @C]>>

    // Type for struct `C` with TypeAttr and IntegerAttr parameters.
    !struct.type<@C<[!felt.type, 24]>>
    ```
  }];

  let parameters =
      (ins TypeParameter<
           "::mlir::SymbolRefAttr",
           "Fully-qualified name of the struct definition.">:$nameRef,
          OptionalParameter<"::mlir::ArrayAttr", "Struct parameters">:$params);

  let assemblyFormat =
      [{ `<` $nameRef ( `<` custom<TemplateParams>($params)^ `>` )? `>` }];

  let genVerifyDecl = 1;

  let skipDefaultBuilders = 1;
  let builders = [TypeBuilderWithInferredContext<
                      (ins "::mlir::SymbolRefAttr":$structName), [{
                    return $_get(structName.getContext(), structName, ::mlir::ArrayAttr());
                  }]>,
                  TypeBuilderWithInferredContext<
                      (ins "::mlir::SymbolRefAttr":$structName,
                          "::mlir::ArrayAttr":$params),
                      [{
                    ::mlir::MLIRContext *ctx = structName.getContext();
                    if (params) {
                      OwningEmitErrorFn emitErrorFn = ::llzk::wrapNullableInFlightDiagnostic(emitError, ctx);
                      auto paramsRes = forceIntAttrTypes(params.getValue(), emitErrorFn);
                      if(::mlir::failed(paramsRes)) { return StructType(); }
                      params = ::mlir::ArrayAttr::get(ctx, *paramsRes);
                    }
                    return $_get(ctx, structName, params);
                  }]>,
                  TypeBuilderWithInferredContext<
                      (ins "::mlir::SymbolRefAttr":$structName,
                          "::llvm::ArrayRef<::mlir::Attribute>":$paramsRef),
                      [{
                    ::mlir::MLIRContext *ctx = structName.getContext();
                    OwningEmitErrorFn emitErrorFn = ::llzk::wrapNullableInFlightDiagnostic(emitError, ctx);
                    auto paramsRes = forceIntAttrTypes(paramsRef, emitErrorFn);
                    if(::mlir::failed(paramsRes)) { return StructType(); }
                    return $_get(ctx, structName, ::mlir::ArrayAttr::get(ctx, *paramsRes));
                  }]>];

  let extraClassDeclaration = [{
    /// Gets the `struct` op that defines this struct. Provided `op` is
    /// used as a starting point for the lookup. Should not be assumed to
    /// be non-`null` as we don't verify all types during verification.
    ::mlir::FailureOr<SymbolLookupResult<StructDefOp>> getDefinition
        (::mlir::SymbolTableCollection &symbolTable, ::mlir::Operation *op, bool reportMissing = true) const;

    // Verifies that this type references a valid struct, relative to the given `op`.
    ::mlir::LogicalResult verifySymbolRef(::mlir::SymbolTableCollection &symbolTable, ::mlir::Operation *op) const;

    /// Returns wether the struct this type refers to has members marked as columns.
    /// A lookup is necessary first and will forward the failure state if it fails.
    mlir::LogicalResult hasColumns(mlir::SymbolTableCollection &symbolTable, mlir::Operation *op) const;
  }];

  let extraClassDefinition = [{
    namespace {
      /// This definition of `emitError` is used by the `get()` functions generated by the
      /// custom builders for this type. The `getChecked()` functions generated by those same
      /// builders have a parameter with this same name that shadows this definition so the
      /// `getChecked()` versions will use the function supplied via the parameter. Regardless,
      /// `wrapNullableInFlightDiagnostic()` checks for `nullptr` and generates a default if
      /// necessary. This approach, although a bit hacky, allows a legitimate error function to
      /// be used whenever available, only reverting to a default in the `get()` function.
      const ::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError = nullptr;
    }
  }];
}

#endif // LLZK_STRUCT_TYPES
