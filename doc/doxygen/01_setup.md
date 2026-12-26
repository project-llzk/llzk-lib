# Setup {#setup}

\tableofcontents

There are two options for setting up the environment:

- Nix (recommended)
- manual (does not require Nix)

Tip: Following the manual setup steps through cloning the LLVM project in the `third-party` directory may enable code exploration in your IDE.

# Nix Setup

This repository is already configured with a Nix flakes environment. The flake was built using nix version 2.24.11 and may not be compatible with newer versions, so if you encounter issues, consider downgrading/upgrading to 2.24.

To use the LLZK derivation to build and test the project, you can run `nix build` from the repository root (add `-L` if you want to print the logs while building).

Alternatively, to launch a developer shell, run the following command:

```bash
nix develop
```

Within the developer shell, run the following command to generate the CMake configuration:

```bash
phases=configurePhase genericBuild
```

or (since v23.11)

```bash
runPhase configurePhase
```

By default, the developer shell is set up to build in debug mode. If you want to generate a release build, append `-DCMAKE_BUILD_TYPE=Release` to `cmakeFlags`:

```
phases=configurePhase cmakeFlags="$cmakeFlags -DCMAKE_BUILD_TYPE=Release" genericBuild
```

Notes:

- Nix flakes are required for this to work.
- Nix 2.13 is assumed. Compatibility with other versions has not been checked yet, but they should work.

# Manual Build Setup

Note that the manual build instructions may be out of date; if you encounter issues, look at the build options as configured in Nix. LLZK requires the following to be installed:

- CMake 3.18 or newer
- Ninja
- Z3
- Clang 16 or higher (use the same compiler for both LLVM and LLZK repos)

To optionally generate API documentation, you need:

- Doxygen (tested on 1.10 and newer)

To run tests, you also need:

- Python 3
- llvm-lit
- gtest

Note that tests are enabled by default; they can be disabled by setting `-DBUILD_TESTING=off` when invoking CMake.

Once you have CMake, Ninja, and Python3, you can use the following script to build the rest of the dependencies and LLZK:

```bash
# Start from llzk repo top level.

# LLVM's install tree must be outside the LLZK source tree.
export INSTALL_ROOT="$(dirname "$(pwd -P)")/llzk-llvm-install-root"
mkdir -p "$INSTALL_ROOT"

# First, build LLVM + MLIR
rm -rf third-party
mkdir third-party
pushd third-party
export THIRD_PARTY="$PWD"

# Configure LLVM build
git clone https://github.com/llvm/llvm-project.git -b llvmorg-23.1.3 --depth 1
pushd llvm-project
mkdir build
pushd build
cmake ../llvm -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS="mlir;clang" \
  -DLLVM_INCLUDE_BENCHMARKS=off \
  -DLLVM_INCLUDE_EXAMPLES=off \
  -DLLVM_BUILD_TESTS=off \
  -DLLVM_TARGETS_TO_BUILD=host \
  -DCMAKE_INSTALL_PREFIX="$INSTALL_ROOT" \
  -DLLVM_ENABLE_RTTI=on \
  -DLLVM_ENABLE_EH=on \
  -DLLVM_ENABLE_ASSERTIONS=on \
  -DLLVM_INSTALL_UTILS=on \
  -DLLVM_ENABLE_Z3_SOLVER=on

# Build LLVM (note that this will take a while, around 10 minutes on a Mac M1)
cmake --build .
cmake --build . --target install
popd # back to llvm-project
popd # back to third-party
popd # back to top level

export LIT_PATH=$PWD/third-party/llvm-project/llvm/utils/lit/lit.py

# Generate LLZK build configuration.
# You can set BUILD_TESTING=off if you don't want to enable tests.
# You can set CMAKE_BUILD_TYPE=DebWithSans if you want to enable sanitizers.
rm -rf build
mkdir build
pushd build
cmake .. -GNinja \
  -DLLVM_ROOT="$INSTALL_ROOT" \
  -DLLVM_DIR="$INSTALL_ROOT"/lib/cmake/llvm \
  -DMLIR_DIR="$INSTALL_ROOT"/lib/cmake/mlir \
  -DClang_DIR="$INSTALL_ROOT"/lib/cmake/clang \
  -DLLVM_EXTERNAL_LIT="$LIT_PATH" \
  -DLLZK_BUILD_DEVTOOLS=ON
```

# Building with PCL

The bundled \ref pcl-backend "PCL backend" is enabled by default (`LLZK_WITH_PCL=AUTO`), including with `nix build`. To enable it explicitly, add `-DLLZK_WITH_PCL=ON` to the LLZK CMake configuration command above. For an existing build, run from the repository root (inside `nix develop` when using Nix):

```bash
cmake -S . -B build -DLLZK_WITH_PCL=ON
cmake --build build
```

Use `-DLLZK_WITH_PCL=OFF` to disable the backend.

# Formatting and linting hooks {#formatting-hooks}

The repository uses [pre-commit](https://pre-commit.com/) to run [cpp-linter-hooks](https://github.com/cpp-linter/cpp-linter-hooks) and [mdformat](https://github.com/hukkin/mdformat).

- On commit, `clang-format` formats staged C and C++ sources, headers, and TableGen files. If it modifies a file, review the diff, stage the changes, and retry the commit.
- On push, `clang-tidy` checks changes to C and C++ sources and headers in the commits being pushed. If linting fails, Git blocks the push. Fix the reported issues, commit the fixes, and push again.
- On push, `mdformat` checks the committed versions of changed Markdown files and blocks the push if any need formatting. The hook edits a local file only when you push `HEAD` and the file matches the committed version. Review and commit the formatting fixes on the branch you are pushing, then push again.

The repository's `.mdformat.toml` joins soft-wrapped lines within paragraphs and keeps numbered lists sequential. Use the `mdformat` hook to preserve GitHub alerts, tables, and task lists. Its wrapper, `scripts/format_markdown.py`, also protects Doxygen commands, links, and literal blocks under `doc/`.

Install both Git hooks once per clone. If you only installed the `pre-commit` hook, **rerun `pre-commit install`** to add the `pre-push` hook. The hooks download and cache any missing tools on first use.

The Nix development shell includes `pre-commit`. Use the shell to build, commit, and push. Run the following command from the repository root to install both hooks.

```bash
nix develop --command bash -c "pre-commit install --install-hooks"
```

Without Nix, use Python 3.10 or newer to install `pre-commit` in a virtual environment, then install both hooks from the repository root.

```bash
python3 -m venv ~/.venvs/llzk-pre-commit
source ~/.venvs/llzk-pre-commit/bin/activate
python -m pip install pre-commit
pre-commit install --install-hooks
```

Configuring CMake in `build/` generates `build/clang-tidy-includes.cfg` and `build/compile_commands.json`. The `clang-tidy` hook and CI use the former to locate source and generated headers for every enabled backend. To generate or refresh the TableGen headers without a full build, run `cmake --build build --target llzk-headers` from the root.

To run a tool manually on staged files, use the corresponding command below. Add `--all-files` to process all matching tracked files. This can take several minutes with `clang-tidy`.

```bash
nix develop --command bash -c "pre-commit run clang-format"
nix develop --command bash -c "pre-commit run clang-tidy --hook-stage pre-push"
nix develop --command bash -c "pre-commit run mdformat --hook-stage pre-push"
```

To lint the changes committed on your branch since it diverged from `origin/main`, specify the commit range.

```bash
nix develop --command bash -c "pre-commit run clang-tidy --hook-stage pre-push --from-ref origin/main --to-ref HEAD"
```

Without Nix, run the `pre-commit` commands directly in the virtual environment.

The `cpp-linter-hooks` revision (`rev`) and tool versions (`--version`) are pinned separately in `.pre-commit-config.yaml`. When upgrading LLVM, keep both tool versions aligned with the Nix tools used by CI.

```bash
nix develop .#debugClang --command bash -c "clang-format --version"
nix develop .#debugClang --command bash -c "clang-tidy --version"
```

# Development Workflow {#dev-workflow}

Once you have generated the build configuration and are in the `build` directory, you can run the following commands:

- Compile: `cmake --build .`
- Run all tests: `cmake --build . --target check`
  - To run only unit tests: `cmake --build . --target check-unit`
  - To run only lit tests: `cmake --build . --target check-lit`
- Generate API docs (in `doc/html`): `cmake --build . --target doc`
- Run install target (requires `CMAKE_INSTALL_PREFIX` to be set):\
  `cmake --build . --target install`
- Run clang-format on C++ and tablegen files:\
  `pre-commit run clang-format`\
  or\
  `clang-format -i $(find include lib tools backends unittests -name '*.h' -o -name '*.cpp' -o -name '*.td' -type f)`
- Run the clang-tidy hook on all tracked C and C++ sources and headers:\
  `pre-commit run clang-tidy --hook-stage pre-push --all-files`\
  or\
  `clang-tidy -p build/compile_commands.json $(find include/llzk lib tools backends unittests -name '*.h' -o -name '*.cpp' -type f)`

The build configuration will automatically export `compile_commands.json`, so LSP servers such as `clangd` should be able to pick up helpful IDE information like include paths, etc.

# Python Bindings

The Python-enabled package uses the Python, nanobind, and LLVM/MLIR versions from the pinned Nix dependencies. Build and test both the build-tree and installed bindings with:

```sh
nix build -L .#llzk-with-python
nix build -L .#checks.aarch64-darwin.llzk-installcheck-python
```

Use `x86_64-linux` instead of `aarch64-darwin` on Linux. The normal LLZK build does not enable Python; its passing tests alone do not validate these bindings.

For development, use the dedicated shell and a separate build directory:

```sh
nix develop .#python
cmake -S . -B build-python -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLZK_ENABLE_BINDINGS_PYTHON=ON -DLLZK_BUILD_DEVTOOLS=ON
cmake --build build-python --target check-lit
```

The shell puts `build-python/python` and the matching installed MLIR package on `PYTHONPATH`. LLZK installs its packages under `<prefix>/python`; add that directory to `PYTHONPATH` to use an installed build with the same MLIR environment. Outside Nix, install nanobind and MLIR's Python dependencies, build MLIR with `MLIR_ENABLE_BINDINGS_PYTHON=ON`, and configure LLZK against that installation. The MLIR Python package must be importable by the configured Python interpreter.

```python
from mlir import ir
from mlir.dialects import llzk as core
import llzk

with ir.Context() as context, ir.Location.unknown():
    llzk.add_dialects_to_context(context)
    context.load_all_available_dialects()
    felt_type = ir.Type.parse("!felt.type")
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
        core.NonDetOp(felt_type)
    assert module.operation.verify()
```

Operation classes are generated from TableGen for the `array`, `bool`, `cast`, `constrain`, `felt`, `function`, `global`, `include`, `llzk`, `pod`, `poly`, `ram`, `smt_info`, `string`, `struct`, and `verif` namespaces. Import them from `mlir.dialects.<namespace>`; use `importlib.import_module("mlir.dialects.global")` for the Python keyword `global`. The earlier `mlir.dialects.llzk_dialect` import remains an alias for the core `llzk` module.

Custom types and attributes support generic `ir.Type.parse` and `ir.Attribute.parse`, printing, equality, and use in generated builders. Dedicated Python subclasses and convenience constructors for every custom type/attribute are not provided. Backend dialect wrappers are also outside this package's current scope.

For explicit registration, create an `ir.DialectRegistry`, call `llzk.registration.register_dialects(registry)`, and append it to a context. Call `llzk.registration.register_passes(registry)` once before creating pass pipelines to register core LLZK passes and their context extensions. Append that registry to the context used by the pass manager. Registration makes dialects available for lazy loading during parsing; call `context.load_all_available_dialects()` before constructing operations directly or querying operation registration.

<div class="section_buttons">
| Previous          |                              Next |
|:------------------|----------------------------------:|
| \ref overview | \ref tools |
</div>
