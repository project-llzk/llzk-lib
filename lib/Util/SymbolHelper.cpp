//===-- SymbolHelper.cpp - LLZK Symbol Helpers ------------------*- C++ -*-===//
//
// Part of the LLZK Project, under the Apache License v2.0.
// See LICENSE.txt for license information.
// Copyright 2025 Veridise Inc.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementations for symbol helper functions.
///
//===----------------------------------------------------------------------===//

#include "llzk/Util/SymbolHelper.h"

#include "llzk/Dialect/Array/IR/Ops.h"
#include "llzk/Dialect/Felt/IR/Attrs.h"
#include "llzk/Dialect/Felt/IR/Types.h"
#include "llzk/Dialect/Function/IR/Ops.h"
#include "llzk/Dialect/Global/IR/Ops.h"
#include "llzk/Dialect/POD/IR/Types.h"
#include "llzk/Dialect/Polymorphic/IR/Ops.h"
#include "llzk/Dialect/Polymorphic/IR/Types.h"
#include "llzk/Dialect/Verif/IR/Ops.h"
#include "llzk/Util/SymbolLookup.h"
#include "llzk/Util/SymbolTableLLZK.h"
#include "llzk/Util/TypeHelper.h"

#include <mlir/AsmParser/AsmParser.h>
#include <mlir/IR/AttrTypeSubElements.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Operation.h>

#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/Debug.h>

#include <algorithm>

#define DEBUG_TYPE "llzk-symbol-helpers"

using namespace mlir;

namespace llzk {

using namespace array;
using namespace component;
using namespace felt;
using namespace function;
using namespace global;
using namespace polymorphic;

void eraseEmptyNestedModules(ModuleOp rootModule) {
  SmallVector<ModuleOp> emptyModules;
  rootModule.walk<WalkOrder::PostOrder>([&](ModuleOp module) {
    if (module == rootModule) {
      return;
    }
    Region &region = module.getBodyRegion();
    if (region.empty() || region.front().empty()) { // ModuleOp has the SingleBlock trait.
      emptyModules.push_back(module);
    }
  });

  for (ModuleOp module : emptyModules) {
    LLVM_DEBUG(llvm::dbgs() << "Removing empty module " << module.getName() << '\n');
    module.erase();
  }
}

namespace {

// NOTE: These may be used in SymbolRefAttr instances returned from these functions but there is no
// restriction that the same value cannot be used as a symbol name in user code so these should not
// be used in such a way that relies on that assumption. That's why they are (currently) defined in
// this anonymous namespace rather than within the header file.
constexpr char POSITION_IS_ROOT_INDICATOR[] = "<<symbol lookup root>>";
constexpr char UNNAMED_SYMBOL_INDICATOR[] = "<<unnamed symbol>>";

enum RootSelector : std::uint8_t { CLOSEST, FURTHEST };

class RootPathBuilder {
  RootSelector _whichRoot;
  Operation *_origin;
  ModuleOp *_foundRoot;

public:
  RootPathBuilder(RootSelector whichRoot, Operation *origin, ModuleOp *foundRoot)
      : _whichRoot(whichRoot), _origin(origin), _foundRoot(foundRoot) {}

  /// Collect module and template names into \p path while finding a module with
  /// the LANG_ATTR_NAME attribute starting at \p from. CLOSEST stops before adding
  /// that root's name. FURTHEST traverses all ancestors and includes named roots
  /// and named modules above them, returning the outermost module with the
  /// LANG_ATTR_NAME attribute. An unnamed module before finding a root, or the
  /// absence of any root, produces an error at the origin operation.
  FailureOr<ModuleOp> collectPathToRoot(Operation *from, std::vector<FlatSymbolRefAttr> &path) {
    Operation *check = from;
    ModuleOp currRoot = nullptr;
    do {
      if (ModuleOp m = llvm::dyn_cast_if_present<ModuleOp>(check)) {
        // Parsing may wrap the input in an extra module; llzk.lang identifies
        // the program's lookup root independently of that wrapper.
        if (m->hasAttr(LANG_ATTR_NAME)) {
          if (_whichRoot == RootSelector::CLOSEST) {
            return m;
          }
          currRoot = m;
        }
        if (StringAttr modName = m.getSymNameAttr()) {
          path.push_back(FlatSymbolRefAttr::get(modName));
        } else if (!currRoot) {
          return _origin->emitOpError()
              .append(
                  "has ancestor '", ModuleOp::getOperationName(), "' without \"", LANG_ATTR_NAME,
                  "\" attribute or a name"
              )
              .attachNote(m.getLoc())
              .append("unnamed '", ModuleOp::getOperationName(), "' here");
        }
      } else if (TemplateOp t = llvm::dyn_cast_if_present<TemplateOp>(check)) {
        StringAttr name = t.getSymNameAttr();
        assert(name && "per ODS");
        path.push_back(FlatSymbolRefAttr::get(name));
      }
    } while ((check = check->getParentOp()));

    if (_whichRoot == RootSelector::FURTHEST && currRoot) {
      return currRoot;
    }

    return _origin->emitOpError().append(
        "has no ancestor '", ModuleOp::getOperationName(), "' with \"", LANG_ATTR_NAME,
        "\" attribute"
    );
  }

  /// Appends to the `path` argument via `collectPathToRoot()` starting from `position` and then
  /// convert that path into a SymbolRefAttr.
  FailureOr<SymbolRefAttr>
  buildPathFromRootToAnyOp(Operation *position, std::vector<FlatSymbolRefAttr> &&path) {
    // Collect the rest of the path to the root module
    FailureOr<ModuleOp> rootMod = collectPathToRoot(position, path);
    if (failed(rootMod)) {
      return failure();
    }
    if (_foundRoot) {
      *_foundRoot = rootMod.value();
    }
    // Special case for empty path (because asSymbolRefAttr() cannot handle it).
    if (path.empty()) {
      // ASSERT: This can only occur when the given `position` is the discovered root ModuleOp
      // itself.
      assert(position == rootMod.value().getOperation() && "empty path only at root itself");
      return getFlatSymbolRefAttr(_origin->getContext(), POSITION_IS_ROOT_INDICATOR);
    }
    //  Reverse the vector and convert it to a SymbolRefAttr
    std::vector<FlatSymbolRefAttr> reversedVec(path.rbegin(), path.rend());
    return asSymbolRefAttr(reversedVec);
  }

  /// For cases where the current op name will already be added by `buildPathFromRootToAnyOp()`.
  FailureOr<SymbolRefAttr> getPathFromRootToAnyOp(Operation *op) {
    std::vector<FlatSymbolRefAttr> path;
    return buildPathFromRootToAnyOp(op, std::move(path));
  }

  /// Appends the `path` via `collectPathToRoot()` starting from the given `StructDefOp` and then
  /// convert that path into a SymbolRefAttr.
  FailureOr<SymbolRefAttr>
  buildPathFromRootToStruct(StructDefOp to, std::vector<FlatSymbolRefAttr> &&path) {
    // Add the name of the struct (its name is not optional) and then delegate to helper
    path.push_back(FlatSymbolRefAttr::get(to.getSymNameAttr()));
    return buildPathFromRootToAnyOp(to, std::move(path));
  }

  FailureOr<SymbolRefAttr> getPathFromRootToStruct(StructDefOp to) {
    std::vector<FlatSymbolRefAttr> path;
    return buildPathFromRootToStruct(to, std::move(path));
  }

  FailureOr<SymbolRefAttr> getPathFromRootToMember(MemberDefOp to) {
    std::vector<FlatSymbolRefAttr> path;
    // Add the name of the member (its name is not optional)
    path.push_back(FlatSymbolRefAttr::get(to.getSymNameAttr()));
    // Delegate to the parent handler (must be StructDefOp per ODS)
    return buildPathFromRootToStruct(to.getParentOp<StructDefOp>(), std::move(path));
  }

  FailureOr<SymbolRefAttr> getPathFromRootToFunc(FuncDefOp to) {
    std::vector<FlatSymbolRefAttr> path;
    // Add the name of the function (its name is not optional)
    path.push_back(FlatSymbolRefAttr::get(to.getSymNameAttr()));

    // Delegate based on the type of the parent op
    Operation *current = to.getOperation();
    Operation *parent = current->getParentOp();
    if (StructDefOp parentStruct = llvm::dyn_cast_if_present<StructDefOp>(parent)) {
      return buildPathFromRootToStruct(parentStruct, std::move(path));
    } else if (ModuleOp parentMod = llvm::dyn_cast_if_present<ModuleOp>(parent)) {
      return buildPathFromRootToAnyOp(parentMod, std::move(path));
    } else if (TemplateOp parentTemplate = llvm::dyn_cast_if_present<TemplateOp>(parent)) {
      return buildPathFromRootToAnyOp(parentTemplate, std::move(path));
    } else {
      // This is an error in the compiler itself. In current implementation,
      //  FuncDefOp must have module, struct, or template as its parent.
      return current->emitError().append("orphaned '", FuncDefOp::getOperationName(), '\'');
    }
  }

  FailureOr<SymbolRefAttr> getPathFromRootToAnySymbol(SymbolOpInterface to) {
    // clang-format off
    return TypeSwitch<Operation *, FailureOr<SymbolRefAttr>>(to.getOperation())
      // This more general function must check for the specific cases first.
      .Case<FuncDefOp>([this](auto toOp) { return getPathFromRootToFunc(toOp); })
      .Case<MemberDefOp>([this](auto toOp) { return getPathFromRootToMember(toOp); })
      .Case<StructDefOp>([this](auto toOp) { return getPathFromRootToStruct(toOp); })
      .Case<TemplateOp>([this](auto toOp) { return getPathFromRootToAnyOp(toOp); })
      .Case<ModuleOp>([this](auto toOp) { return getPathFromRootToAnyOp(toOp); })

      // For any other symbol, append the name of the symbol and then delegate to
      // `buildPathFromRootToAnyOp()`.
      .Default([this, &to](auto) {
        std::vector<FlatSymbolRefAttr> path;
        if (StringAttr name = llzk::getSymbolName(to)) {
          path.push_back(FlatSymbolRefAttr::get(name));
        } else {
          // This can only happen if the symbol is optional. Add a placeholder name.
          assert(to.isOptionalSymbol());
          path.push_back(FlatSymbolRefAttr::get(to.getContext(), UNNAMED_SYMBOL_INDICATOR));
        }
        return buildPathFromRootToAnyOp(to, std::move(path));
      });
    // clang-format on
  }
};

LogicalResult verifyTemplateSymbolType(
    TemplateSymbolBindingOpInterface binding, SymbolRefAttr param, Type parameterizedType,
    Operation *origin, std::optional<Type> requiredParamType
) {
  if (requiredParamType) {
    std::optional<Type> actualType = binding.getTypeOpt();
    if (!actualType) {
      return origin->emitError().append(
          "ref \"", param, "\" in type ", parameterizedType, " refers to a '", binding->getName(),
          "' that must have type ", *requiredParamType
      );
    }
    if (*actualType != *requiredParamType) {
      return origin->emitError().append(
          "ref \"", param, "\" in type ", parameterizedType, " refers to a '", binding->getName(),
          "' with type ", *actualType, " but expected ", *requiredParamType
      );
    }
  }
  return success();
}

} // namespace

llvm::SmallVector<StringRef> getNames(SymbolRefAttr ref) {
  llvm::SmallVector<StringRef> names;
  names.push_back(ref.getRootReference().getValue());
  for (const FlatSymbolRefAttr &r : ref.getNestedReferences()) {
    names.push_back(r.getValue());
  }
  return names;
}

llvm::SmallVector<FlatSymbolRefAttr> getPieces(SymbolRefAttr ref) {
  llvm::SmallVector<FlatSymbolRefAttr> pieces;
  pieces.push_back(FlatSymbolRefAttr::get(ref.getRootReference()));
  for (const FlatSymbolRefAttr &r : ref.getNestedReferences()) {
    pieces.push_back(r);
  }
  return pieces;
}

namespace {

SymbolRefAttr changeLeafImpl(
    StringAttr origRoot, ArrayRef<FlatSymbolRefAttr> origTail, FlatSymbolRefAttr newLeaf,
    size_t drop = 1
) {
  llvm::SmallVector<FlatSymbolRefAttr> newTail;
  newTail.append(origTail.begin(), origTail.drop_back(drop).end());
  newTail.push_back(newLeaf);
  return SymbolRefAttr::get(origRoot, newTail);
}

} // namespace

SymbolRefAttr replaceLeaf(SymbolRefAttr orig, FlatSymbolRefAttr newLeaf) {
  ArrayRef<FlatSymbolRefAttr> origTail = orig.getNestedReferences();
  if (origTail.empty()) {
    // If there is no tail, the root is the leaf so replace the whole thing
    return newLeaf;
  } else {
    return changeLeafImpl(orig.getRootReference(), origTail, newLeaf);
  }
}

SymbolRefAttr appendLeaf(SymbolRefAttr orig, FlatSymbolRefAttr newLeaf) {
  return changeLeafImpl(orig.getRootReference(), orig.getNestedReferences(), newLeaf, 0);
}

SymbolRefAttr appendLeafName(SymbolRefAttr orig, const Twine &newLeafSuffix) {
  ArrayRef<FlatSymbolRefAttr> origTail = orig.getNestedReferences();
  if (origTail.empty()) {
    // If there is no tail, the root is the leaf so append on the root instead
    return getFlatSymbolRefAttr(
        orig.getContext(), orig.getRootReference().getValue() + newLeafSuffix
    );
  } else {
    return changeLeafImpl(
        orig.getRootReference(), origTail,
        getFlatSymbolRefAttr(orig.getContext(), origTail.back().getValue() + newLeafSuffix)
    );
  }
}

FailureOr<SymbolRefAttr> getPathRelativeToAncestor(
    SymbolOpInterface symbol, ModuleOp ancestor, llvm::function_ref<InFlightDiagnostic()> emitError
) {
  Operation *definition = symbol.getOperation();
  if (definition == ancestor || !ancestor->isAncestor(definition)) {
    if (emitError) {
      auto diagnostic = emitError();
      if (definition == ancestor) {
        diagnostic << " cannot be named relative to itself; a strict descendant is required";
        diagnostic.attachNote(ancestor.getLoc())
            << "symbol and supplied module are the same operation";
      } else {
        diagnostic << " is not visible from module \""
                   << ancestor.getSymName().value_or("<unnamed>") << '"';
        diagnostic.attachNote(definition->getLoc())
            << "symbol is defined outside the supplied module";
        diagnostic.attachNote(ancestor.getLoc()) << "symbol path must start from this module";
      }
    }
    return failure();
  }
  SmallVector<FlatSymbolRefAttr> path;
  for (Operation *current = definition; current != ancestor; current = current->getParentOp()) {
    if (current != definition && !current->hasTrait<OpTrait::SymbolTable>()) {
      continue;
    }
    auto name = llzk::getSymbolName(current);
    if (!name) {
      if (emitError) {
        auto diagnostic = emitError();
        diagnostic << " cannot be named relative to module \""
                   << ancestor.getSymName().value_or("<unnamed>")
                   << "\" because an intervening symbol table is unnamed";
        diagnostic.attachNote(current->getLoc())
            << "unnamed symbol table prevents forming a symbol path";
        diagnostic.attachNote(ancestor.getLoc()) << "symbol path must start from this module";
      }
      return failure();
    }
    path.push_back(FlatSymbolRefAttr::get(name));
  }
  std::reverse(path.begin(), path.end());
  return asSymbolRefAttr(path);
}

FailureOr<ModuleOp> getRootModule(Operation *from) {
  std::vector<FlatSymbolRefAttr> path;
  return RootPathBuilder(RootSelector::CLOSEST, from, nullptr).collectPathToRoot(from, path);
}

FailureOr<SymbolRefAttr> getPathFromRoot(SymbolOpInterface to, ModuleOp *foundRoot) {
  return RootPathBuilder(RootSelector::CLOSEST, to, foundRoot).getPathFromRootToAnySymbol(to);
}

FailureOr<SymbolRefAttr> getPathFromRoot(TemplateOp &to, ModuleOp *foundRoot) {
  return RootPathBuilder(RootSelector::CLOSEST, to, foundRoot).getPathFromRootToAnyOp(to);
}

FailureOr<SymbolRefAttr> getPathFromRoot(StructDefOp &to, ModuleOp *foundRoot) {
  return RootPathBuilder(RootSelector::CLOSEST, to, foundRoot).getPathFromRootToStruct(to);
}

FailureOr<SymbolRefAttr> getPathFromRoot(MemberDefOp &to, ModuleOp *foundRoot) {
  return RootPathBuilder(RootSelector::CLOSEST, to, foundRoot).getPathFromRootToMember(to);
}

FailureOr<SymbolRefAttr> getPathFromRoot(FuncDefOp &to, ModuleOp *foundRoot) {
  return RootPathBuilder(RootSelector::CLOSEST, to, foundRoot).getPathFromRootToFunc(to);
}

FailureOr<ModuleOp> getTopRootModule(Operation *from) {
  std::vector<FlatSymbolRefAttr> path;
  return RootPathBuilder(RootSelector::FURTHEST, from, nullptr).collectPathToRoot(from, path);
}

FailureOr<SymbolRefAttr> getPathFromTopRoot(SymbolOpInterface to, ModuleOp *foundRoot) {
  return RootPathBuilder(RootSelector::FURTHEST, to, foundRoot).getPathFromRootToAnySymbol(to);
}

FailureOr<SymbolRefAttr> getPathFromTopRoot(TemplateOp &to, ModuleOp *foundRoot) {
  return RootPathBuilder(RootSelector::FURTHEST, to, foundRoot).getPathFromRootToAnyOp(to);
}

FailureOr<SymbolRefAttr> getPathFromTopRoot(StructDefOp &to, ModuleOp *foundRoot) {
  return RootPathBuilder(RootSelector::FURTHEST, to, foundRoot).getPathFromRootToStruct(to);
}

FailureOr<SymbolRefAttr> getPathFromTopRoot(MemberDefOp &to, ModuleOp *foundRoot) {
  return RootPathBuilder(RootSelector::FURTHEST, to, foundRoot).getPathFromRootToMember(to);
}

FailureOr<SymbolRefAttr> getPathFromTopRoot(FuncDefOp &to, ModuleOp *foundRoot) {
  return RootPathBuilder(RootSelector::FURTHEST, to, foundRoot).getPathFromRootToFunc(to);
}

FailureOr<StructType> getMainInstanceType(Operation *lookupFrom) {
  FailureOr<ModuleOp> rootOpt = getRootModule(lookupFrom);
  if (failed(rootOpt)) {
    return failure();
  }
  ModuleOp root = rootOpt.value();
  if (Attribute a = root->getAttr(MAIN_ATTR_NAME)) {
    return getTypeFromLlzkMainAttr(root, a);
  }
  // The attribute is optional so it's okay if not present.
  return success(nullptr);
}

FailureOr<SymbolLookupResult<StructDefOp>>
getMainInstanceDef(SymbolTableCollection &symbolTable, Operation *lookupFrom) {
  FailureOr<StructType> mainStructTypeOpt = getMainInstanceType(lookupFrom);
  if (failed(mainStructTypeOpt)) {
    return failure();
  }
  if (StructType st = mainStructTypeOpt.value()) {
    return st.getDefinition(symbolTable, lookupFrom);
  } else {
    return success(nullptr);
  }
}

FailureOr<SymbolLookupResult<StructDefOp>>
getRootStructDef(SymbolTableCollection &tables, Operation *lookupFrom, StringRef symbolPath) {
  symbolPath = symbolPath.trim();
  if (symbolPath.empty()) {
    return getMainInstanceDef(tables, lookupFrom);
  }
  std::string symbolText = symbolPath.str();
  if (symbolText.front() != '@') {
    symbolText.insert(symbolText.begin(), '@');
  }
  SymbolRefAttr symbol;
  std::string parseError;
  {
    // Report parser details at the caller's location instead of the temporary buffer.
    ScopedDiagnosticHandler handler(lookupFrom->getContext(), [&](Diagnostic &diagnostic) {
      if (diagnostic.getSeverity() == DiagnosticSeverity::Error) {
        parseError = diagnostic.str();
      }
      return success();
    });
    symbol = dyn_cast_or_null<SymbolRefAttr>(parseAttribute(symbolText, lookupFrom->getContext()));
  }
  if (!symbol) {
    auto diagnostic = lookupFrom->emitError();
    diagnostic << "invalid root struct symbol path '" << symbolPath << '\'';
    if (!parseError.empty()) {
      diagnostic << ": " << parseError;
    }
    return diagnostic;
  }
  auto found = lookupTopLevelSymbol(tables, symbol, lookupFrom, false);
  if (failed(found)) {
    return lookupFrom->emitError()
           << "root struct symbol path '" << symbolPath << "' does not resolve to a symbol";
  }
  Operation *definition = found->get();
  SymbolLookupResult<StructDefOp> root(std::move(*found));
  if (!root) {
    return lookupFrom->emitError()
           << "root struct symbol path '" << symbolPath << "' references a '"
           << definition->getName() << "'; expected a 'struct.def'";
  }
  return root;
}

FailureOr<TemplateOp> getConstResolutionTemplate(SymbolTableCollection &tables, Operation *origin) {
  if (auto contract = origin->getParentOfType<verif::ContractOp>()) {
    FailureOr<SymbolLookupResultUntyped> targetRes =
        lookupTopLevelSymbol(tables, contract.getTargetAttr(), origin);
    if (failed(targetRes)) {
      return failure(); // lookupTopLevelSymbol() already emits a sufficient error message
    }

    if (TemplateOp targetTemplate = targetRes->get()->getParentOfType<TemplateOp>()) {
      return targetTemplate;
    }
  }

  return getParentOfType<TemplateOp>(origin);
}

namespace {

/// Resolve a template argument to a binding in the applicable template or a constant global.
/// Keep the lookup result alive while inspecting a global from an included module.
FailureOr<SymbolLookupResultUntyped>
resolveTemplateParamSymbol(SymbolTableCollection &tables, SymbolRefAttr symbol, Operation *origin) {
  if (symbol.getNestedReferences().empty()) {
    FailureOr<TemplateOp> parent = getConstResolutionTemplate(tables, origin);
    if (failed(parent)) {
      return failure();
    }
    if (*parent) {
      if (auto binding =
              parent->getConstNamed<TemplateSymbolBindingOpInterface>(symbol.getRootReference())) {
        return SymbolLookupResultUntyped(binding.getOperation());
      }
    }
  }

  auto lookupRes = lookupTopLevelSymbol(tables, symbol, origin);
  if (failed(lookupRes)) {
    return failure();
  }
  auto global = llvm::dyn_cast<GlobalDefOp>(lookupRes->get());
  if (!global) {
    return origin->emitOpError() << "template argument '" << symbol << "' refers to a '"
                                 << lookupRes->get()->getName() << "' which is not allowed";
  }
  if (!global.isConstant()) {
    return origin->emitOpError() << "template argument '" << symbol
                                 << "' refers to a global that is not marked as 'const'";
  }
  return std::move(*lookupRes);
}

/// Check a resolved template symbol's role, type, and field against a parameter restriction.
/// The caller keeps the lookup result alive through inspection and diagnostic construction.
LogicalResult verifyResolvedTemplateParamSymbolCompatibility(
    Operation *origin, SymbolRefAttr value, TemplateParamOp targetParam, Operation *symbolDef
) {
  std::optional<Type> declaredType = targetParam.getTypeOpt();
  if (!declaredType) {
    return success();
  }
  // Fielded symbols refine a fieldless felt restriction during specialization.
  // Other resolved symbol restrictions retain ordinary type unification.
  auto compatibleType = [&](Type type) {
    auto feltRestriction = dyn_cast<FeltType>(*declaredType);
    return (feltRestriction && !feltRestriction.hasField() && isa<FeltType>(type)) ||
           typesUnify(type, *declaredType);
  };
  bool compatible = false;
  if (auto binding = llvm::dyn_cast<TemplateSymbolBindingOpInterface>(symbolDef)) {
    std::optional<Type> bindingType = binding.getTypeOpt();
    // A poly.expr is a value even if its result has a type-variable type.
    bool typeBinding = bindingType && llvm::isa<TemplateParamOp>(symbolDef) &&
                       llvm::isa<TypeVarType>(*bindingType);
    compatible = !bindingType || (typeBinding == llvm::isa<TypeVarType>(*declaredType) &&
                                  compatibleType(*bindingType));
  } else {
    auto global = llvm::cast<GlobalDefOp>(symbolDef);
    compatible = !llvm::isa<TypeVarType>(*declaredType) && compatibleType(global.getType());
  }
  if (!compatible) {
    auto diag = origin->emitOpError().append(
        "instantiation argument '", value, "' is not compatible with parameter \"@",
        targetParam.getName(), "\" type restriction ", *declaredType
    );
    diag.attachNote(symbolDef->getLoc()).append("instantiation argument symbol defined here");
    diag.attachNote(targetParam.getLoc()).append("parameter restriction declared here");
    return diag;
  }
  return success();
}

} // namespace

FailureOr<Type> refineTemplateFeltType(
    Type type, TemplateOp source, ArrayRef<Attribute> arguments, Operation *origin
) {
  if (!source || arguments.size() != llvm::range_size(source.getConstOps<TemplateParamOp>())) {
    return type;
  }
  FeltType fieldType;
  if (Attribute saved = source->getAttr(TEMPLATE_FELT_TYPE_ATTR)) {
    auto savedType = dyn_cast<TypeAttr>(saved);
    fieldType = savedType ? dyn_cast<FeltType>(savedType.getValue()) : FeltType();
    if (!fieldType || !fieldType.hasField()) {
      return origin->emitError("invalid specialized template felt type: ") << saved;
    }
  }
  SymbolTableCollection tables;
  for (auto [parameter, argument] :
       llvm::zip_equal(source.getConstOps<TemplateParamOp>(), arguments)) {
    auto declared = dyn_cast_if_present<FeltType>(parameter.getTypeOpt().value_or(Type()));
    if (parameter.getTypeOpt() && (!declared || declared.hasField())) {
      continue;
    }
    Type valueType;
    if (auto value = dyn_cast_or_null<TypedAttr>(argument)) {
      valueType = value.getType();
    } else if (auto symbol = dyn_cast_or_null<SymbolRefAttr>(argument)) {
      auto definition = resolveTemplateParamSymbol(tables, symbol, origin);
      if (failed(definition)) {
        return failure();
      }
      if (auto binding = dyn_cast<TemplateSymbolBindingOpInterface>(definition->get())) {
        valueType = binding.getTypeOpt().value_or(Type());
      } else {
        valueType = cast<GlobalDefOp>(definition->get()).getType();
      }
    }
    auto feltType = dyn_cast_if_present<FeltType>(valueType);
    if (!feltType || !feltType.hasField()) {
      continue;
    }
    if (fieldType && fieldType != feltType) {
      return origin->emitError("conflicting fields for fieldless felt parameters: ")
             << fieldType << " and " << feltType;
    }
    fieldType = feltType;
  }
  if (!fieldType) {
    return type;
  }
  AttrTypeReplacer replacer;
  // A fieldless value argument acquires its receiving parameter's field, which
  // can differ from this template's default field.
  replacer.addReplacement([](FeltConstAttr value) {
    return std::make_pair(Attribute(value), WalkResult::skip());
  });
  replacer.addReplacement([fieldType](FeltType current) -> Type {
    return current.hasField() ? current : fieldType;
  });
  return replacer.replace(type);
}

LogicalResult
verifyTemplateParamSymbol(SymbolTableCollection &tables, SymbolRefAttr symbol, Operation *origin) {
  return succeeded(resolveTemplateParamSymbol(tables, symbol, origin)) ? success() : failure();
}

LogicalResult verifyTemplateParamValueCompatibility(
    Operation *origin, Attribute value, TemplateParamOp targetParam
) {
  std::optional<Type> declaredType = targetParam.getTypeOpt();

  if (auto intAttr = llvm::dyn_cast<IntegerAttr>(value); intAttr && isDynamic(intAttr)) {
    if (!declaredType || !llvm::isa<TypeVarType>(*declaredType)) {
      auto diag = origin->emitOpError().append(
          "wildcard `?` can only be used for template parameters with `!poly.tvar` "
          "type restriction, but parameter \"@",
          targetParam.getName(), "\" has "
      );
      if (declaredType) {
        diag.append("type restriction ", *declaredType);
      } else {
        diag.append("no type restriction");
      }
      return diag;
    }
    return success();
  }

  if (auto symbol = llvm::dyn_cast<SymbolRefAttr>(value)) {
    SymbolTableCollection tables;
    FailureOr<SymbolLookupResultUntyped> symbolRes =
        resolveTemplateParamSymbol(tables, symbol, origin);
    if (failed(symbolRes)) {
      return failure();
    }
    return verifyResolvedTemplateParamSymbolCompatibility(
        origin, symbol, targetParam, symbolRes->get()
    );
  }

  if (!declaredType) {
    return success();
  }
  bool compatible = false;
  if (llvm::isa<TypeVarType>(*declaredType)) {
    compatible = llvm::isa<TypeAttr>(value);
  } else if (llvm::isa<FeltType>(*declaredType)) {
    compatible = llvm::isa<FeltConstAttr, IntegerAttr>(value) &&
                 isValidConstReadType(llvm::cast<TypedAttr>(value).getType());
  } else if (llvm::isa<IndexType, IntegerType>(*declaredType)) {
    compatible = llvm::isa<IntegerAttr>(value) &&
                 isValidConstReadType(llvm::cast<TypedAttr>(value).getType());
  } else {
    llvm_unreachable("inconsistent with `isValidConstReadType()`");
  }
  if (!compatible) {
    return origin->emitOpError().append(
        "instantiation argument '", value, "' is not compatible with parameter \"@",
        targetParam.getName(), "\" type restriction ", *declaredType
    );
  }
  return success();
}

LogicalResult verifyTemplateParamValuesCompatibility(
    Operation *origin, ArrayAttr explicitParams,
    llvm::iterator_range<Region::op_iterator<TemplateParamOp>> targetParamDefs
) {
  assert(!isNullOrEmpty(explicitParams) && "pre-condition");
  assert(explicitParams.size() == llvm::range_size(targetParamDefs) && "pre-condition");
  for (auto [targetParam, value] : llvm::zip_equal(targetParamDefs, explicitParams.getValue())) {
    if (failed(verifyTemplateParamValueCompatibility(origin, value, targetParam))) {
      return failure();
    }
  }
  return success();
}

LogicalResult verifyTemplateParamsMatchInferred(
    Operation *origin, ArrayAttr explicitParams,
    llvm::iterator_range<Region::op_iterator<TemplateParamOp>> targetParamDefs,
    const UnificationMap &unifications
) {
  assert(!isNullOrEmpty(explicitParams) && "pre-condition");
  assert((explicitParams.size() == llvm::range_size(targetParamDefs)) && "pre-condition");

  for (auto [paramOp, attr] : llvm::zip_equal(targetParamDefs, explicitParams.getValue())) {
    // Skip wildcards (`?` / kDynamic) - their value will be resolved by a later inference pass.
    if (auto intAttr = llvm::dyn_cast<IntegerAttr>(attr)) {
      if (isDynamic(intAttr)) {
        continue;
      }
    }
    auto it = unifications.find({FlatSymbolRefAttr::get(paramOp.getNameAttr()), Side::RHS});
    // A null entry represents conflicting inferred bindings. It may include symbolic values
    // that become equal after instantiating an enclosing template, so defer validation.
    if (it != unifications.end() && it->second && !typeParamsUnify({attr}, {it->second})) {
      return origin->emitOpError().append(
          "template instantiation argument '", attr, "' for parameter \"@", paramOp.getName(),
          "\" conflicts with value '", it->second, "' inferred from function type signature"
      );
    }
  }
  return success();
}

LogicalResult verifyParamOfType(
    SymbolTableCollection &tables, SymbolRefAttr param, Type parameterizedType, Operation *origin,
    std::optional<Type> requiredParamType
) {
  // Most often, StructType and ArrayType SymbolRefAttr parameters will be defined as parameters of
  // the template that the current Operation is nested within. These are always flat references
  // (i.e., contain no nested references).
  if (param.getNestedReferences().empty()) {
    FailureOr<TemplateOp> parent = getConstResolutionTemplate(tables, origin);
    if (failed(parent)) {
      return failure(); // getConstResolutionTemplate() failure cases emit a sufficient error
                        // message
    }
    if (*parent) {
      if (auto b =
              parent->getConstNamed<TemplateSymbolBindingOpInterface>(param.getRootReference())) {
        return verifyTemplateSymbolType(b, param, parameterizedType, origin, requiredParamType);
      }
    }
  }
  // Otherwise, see if the symbol can be found via lookup from the `origin` Operation.
  auto lookupRes = lookupTopLevelSymbol(tables, param, origin);
  if (failed(lookupRes)) {
    return failure(); // lookupTopLevelSymbol() already emits a sufficient error message
  }
  auto global = llvm::dyn_cast<GlobalDefOp>(lookupRes->get());
  if (!global) {
    return origin->emitError() << "ref \"" << param << "\" in type " << parameterizedType
                               << " refers to a '" << lookupRes->get()->getName()
                               << "' which is not allowed";
  }
  if (!global.isConstant()) {
    return origin->emitError() << "ref \"" << param << "\" in type " << parameterizedType
                               << " refers to a global that is not marked as 'const'";
  }
  return success();
}

LogicalResult verifyParamsOfType(
    SymbolTableCollection &tables, ArrayRef<Attribute> tyParams, Type parameterizedType,
    Operation *origin, std::optional<Type> requiredParamType
) {
  // Rather than immediately returning on failure, we check all params and aggregate to provide as
  // many errors are possible in a single verifier run.
  LogicalResult paramCheckResult = success();
  LLVM_DEBUG({
    llvm::dbgs() << "[verifyParamOfType] parameterizedType = " << parameterizedType << '\n';
  });
  for (Attribute attr : tyParams) {
    LLVM_DEBUG({ llvm::dbgs() << "[verifyParamOfType]   checking attribute " << attr << '\n'; });
    assertValidAttrForParamOfType(attr);
    if (SymbolRefAttr symRefParam = llvm::dyn_cast<SymbolRefAttr>(attr)) {
      auto r = verifyParamOfType(tables, symRefParam, parameterizedType, origin, requiredParamType);
      if (failed(r)) {
        LLVM_DEBUG({
          llvm::dbgs() << "[verifyParamOfType]     failed to verify symbol attribute\n";
        });
        paramCheckResult = failure();
      }
    } else if (TypeAttr typeParam = llvm::dyn_cast<TypeAttr>(attr)) {
      if (failed(verifyTypeResolution(tables, origin, typeParam.getValue()))) {
        LLVM_DEBUG({
          llvm::dbgs() << "[verifyParamOfType]     failed to verify type attribute\n";
        });
        paramCheckResult = failure();
      }
    }
    LLVM_DEBUG({ llvm::dbgs() << "[verifyParamOfType]     verified attribute\n"; });
    // IntegerAttr and AffineMapAttr cannot contain symbol references
  }
  return paramCheckResult;
}

FailureOr<StructDefOp>
verifyStructTypeResolution(SymbolTableCollection &tables, StructType ty, Operation *origin) {
  auto res = ty.getDefinition(tables, origin);
  if (failed(res)) {
    return failure();
  }
  StructDefOp defForType = res.value().get();
  if (!structTypesUnify(ty, defForType.getType({}), res->getNamespace())) {
    return origin->emitError()
        .append(
            "Cannot unify parameters of type ", ty, " with parameters of '",
            StructDefOp::getOperationName(), "' \"", defForType.getHeaderString(), '"'
        )
        .attachNote(defForType.getLoc())
        .append("type parameters must unify with parameters defined here");
  }
  // If there are any SymbolRefAttr parameters on the StructType, ensure those refs are valid.
  if (ArrayAttr tyParams = ty.getParams()) {
    if (TemplateOp parent = getParentOfType<TemplateOp>(defForType.getOperation())) {
      for (auto [targetParam, value] :
           llvm::zip_equal(parent.getConstOps<TemplateParamOp>(), tyParams.getValue())) {
        std::optional<Type> restriction = targetParam.getTypeOpt();
        auto symbol = llvm::dyn_cast<SymbolRefAttr>(value);
        if (!restriction || !symbol) {
          continue;
        }
        auto symbolRes = resolveTemplateParamSymbol(tables, symbol, origin);
        if (failed(symbolRes)) {
          return failure();
        }
        if (auto binding = llvm::dyn_cast<TemplateSymbolBindingOpInterface>(symbolRes->get())) {
          std::optional<Type> sourceType = binding.getTypeOpt();
          // Local numeric bindings reach normalizeTypedArguments after evaluation. Keep value-
          // dependent conversion errors there; globals and same-kind felt fields stay strict.
          if (sourceType &&
              ((llvm::isa<IndexType>(*restriction) &&
                (llvm::isa<FeltType>(*sourceType) || sourceType->isSignlessInteger(1))) ||
               (llvm::isa<IndexType>(*sourceType) &&
                (llvm::isa<FeltType>(*restriction) || restriction->isSignlessInteger(1))))) {
            continue;
          }
        }
        if (failed(verifyResolvedTemplateParamSymbolCompatibility(
                origin, symbol, targetParam, symbolRes->get()
            ))) {
          return failure();
        }
      }
    }
    if (failed(verifyParamsOfType(tables, tyParams.getValue(), ty, origin))) {
      return failure(); // verifyParamsOfType() already emits a sufficient error message
    }
  }
  return defForType;
}

LogicalResult verifyTypeResolution(SymbolTableCollection &tables, Operation *origin, Type ty) {
  if (StructType sTy = llvm::dyn_cast<StructType>(ty)) {
    return verifyStructTypeResolution(tables, sTy, origin);
  } else if (ArrayType aTy = llvm::dyn_cast<ArrayType>(ty)) {
    auto r = verifyParamsOfType(
        tables, aTy.getDimensionSizes(), aTy, origin, IndexType::get(aTy.getContext())
    );
    if (failed(r)) {
      return failure();
    }
    return verifyTypeResolution(tables, origin, aTy.getElementType());
  } else if (auto pTy = llvm::dyn_cast<pod::PodType>(ty)) {
    for (pod::RecordAttr record : pTy.getRecords()) {
      if (failed(verifyTypeResolution(tables, origin, record.getType()))) {
        return failure();
      }
    }
    return success();
  } else if (TypeVarType vTy = llvm::dyn_cast<TypeVarType>(ty)) {
    // Unlike other type parameters, a type variable may only name a parameter
    // of the enclosing template; it cannot resolve to a global.
    FailureOr<TemplateOp> parent = getConstResolutionTemplate(tables, origin);
    if (failed(parent)) {
      return failure();
    }
    TemplateOp templateOp = *parent;
    if (templateOp) {
      if (auto param = templateOp.getConstNamed<TemplateParamOp>(vTy.getNameRef())) {
        // Untyped parameters may still bind a type when their template is instantiated.
        if (auto restriction = param.getTypeOpt();
            restriction && !llvm::isa<TypeVarType>(*restriction)) {
          return origin->emitError()
              .append(
                  "type variable ", vTy, " cannot reference parameter \"@", param.getName(),
                  "\" with value type ", *restriction
              )
              .attachNote(param.getLoc())
              .append("parameter declared here");
        }
        return success();
      }
    }
    return origin->emitError() << "type variable " << vTy
                               << " must reference a parameter of its enclosing " << '\''
                               << TemplateOp::getOperationName() << '\'';
  } else {
    return success();
  }
}

} // namespace llzk
