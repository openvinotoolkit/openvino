# OpenVINO Coding Guidelines

## Fix order

When bringing a set of changes into compliance, address the checks in the following order:

1. **Copyright headers** — fast, no build required
2. **clang-tidy** — requires a clean build; fix compilation errors first, then apply tidy auto-fixes
3. **Naming style (ncc)** — requires clang, but no full rebuild; fix after tidy to avoid redundant churn
4. **clang-format** — purely cosmetic; run last so tidy auto-fixes don't reintroduce formatting issues

## Copyright headers

All source files must carry the standard OpenVINO copyright header.

C++ (`.cpp`, `.hpp`, `.h`):
```cpp
// Copyright (C) 2018-<current_year> Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
```

Python (`.py`):
```python
# Copyright (C) 2018-<current_year> Intel Corporation
# SPDX-License-Identifier: Apache-2.0
```

In Python files the header may be preceded by a shebang and/or an encoding declaration.

To check and fix headers automatically, the script at `.github/scripts/check_copyright.py` can be used. If it exits non-zero it writes `copyright_fixes.diff`, which can be applied with `patch -p1 < copyright_fixes.diff`.

Note: automatically generated patch can occasionally produce incorrect changes — in some cases, the manual fix is required.

## Static analysis (clang-tidy)

`clang-tidy-18` is used for static analysis and enforcing modern C++ patterns.

**Prerequisites:** `clang-tidy-18` must be installed, and the project must be compiled with clang as the compiler. Before enabling it, verify that an existing build directory already uses clang:
```bash
grep "CMAKE_CXX_COMPILER" <build_dir>/CMakeCache.txt | grep -i clang
```

**If it does**, re-run cmake in it to append the style flags (preserves the existing configuration):
```bash
cmake -DENABLE_CLANG_FORMAT=ON -DENABLE_CLANG_TIDY=ON <build_dir>
```

**If it doesn't** (or no build directory exists), set `<build_dir>=build-clang` and configure it:
```bash
cmake -B <build_dir> -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_C_COMPILER=clang-18 \
      -DENABLE_CLANG_FORMAT=ON -DENABLE_CLANG_TIDY=ON \
      -DCMAKE_BUILD_TYPE=Release
```

Build a target to run checks (warnings appear inline during compilation):
```bash
cmake --build  <build_dir> --target <your_target> -- -j$(nproc)
```

To auto-fix diagnostics, enable the fix mode and rebuild:
```bash
cmake -DENABLE_CLANG_TIDY_FIX=ON <build_dir>
cmake --build  <build_dir> --target <your_target> -- -j$(nproc)
```

Notes:
- Compilation errors must be resolved before clang-tidy diagnostics can be applied.
- Auto-fix can occasionally produce incorrect changes — in some cases, the manual fix is required.
- It is better to use a dedicated build directory for clang-tidy (e.g. `build-clang/`) — clang-tidy rewrites compilation databases and can interfere with incremental builds in a shared directory.
- Do not use `// NOLINT` suppressions to silence diagnostics. A suppression hides the issue without fixing it and can mask real problems in future code. It is strongly recommended to  suppress if if the check is a confirmed false positive with no correct alternative, and document the reason inline.

## Naming style (ncc)

OpenVINO has strict rules for naming style in public API. All classes must start with a capital letter, and methods and functions should be named in `snake_case` style.
To check the naming style, `ncc` tool is integrated in the OpenVINO. Read the detailed information about the naming style can be found in the [configuration file](../../cmake/developer_package/ncc_naming_style/openvino.style).
To activate this tool, you need to have `clang` on the local machine and enable the CMake option `ENABLE_NCC_STYLE`.
After that, you can use the `ncc_all` target to check the naming style.

## Coding style (clang-format)

The majority of OpenVINO components use `clang-format-18` for code style checks.

**Prerequisites:** `clang-format-18` must be installed. No specific compiler is required — clang-format runs as a standalone tool independent of how the project was compiled.

The code style is based on the Google Code style with some differences. All the differences are described in the configuration file:
https://github.com/openvinotoolkit/openvino/blob/69f709028a5f8da596d1d0df9a0101e517c35708/src/.clang-format#L1-L28

To enable clang-format checks in the build, set the corresponding CMake flag:
```bash
cmake -DENABLE_CLANG_FORMAT=ON <other flags> ..
```

Check and fix targets:
```bash
cmake --build  <build_dir> --target clang_format_check_all   # report violations
cmake --build  <build_dir> --target clang_format_fix_all     # auto-fix violations
```

## C++ conventions

C++20 is the baseline. A target may pin an older standard in its CMake; do not use C++20 features there.

These are common rules. A component may override them in its own documentation or `.clang-tidy`, and a check that a
component disables is not requested there.

### Errors

- In runtime code, raise errors through the project's assertion and throw macros (follow the macro used in the
  surrounding code and its shape-inference variant where one exists), not by throwing standard exception types directly
  or through legacy macros. A standard exception type is fine where an interface requires it or the macros are not
  available.
- Messages name the violated condition and the offending values; do not repeat values the macro already prints.

### Ownership in signatures

- Take a `std::shared_ptr<T>` parameter only to store or share it. Otherwise take `const T&`, `T&`, or a raw pointer.
- Use `std::unique_ptr` for sole ownership.

### Language and library practices

- Use `constexpr` for constants and tables (`inline constexpr` in headers, `static constexpr std::array`) instead of
  `#define`, function-local statics, or `const char*` arrays.
- Use `enum class` for new enums.
- Prefer `if constexpr` for body-level dispatch when it is equivalent to `enable_if` or tag dispatch; keep constraints
  (`requires` or `enable_if`) that decide overload participation, detection, or specialization selection. Use the
  project's variant-visitor helper for `std::visit` if it exists, and structured bindings and `if`/`switch`
  initializers where they narrow scope.
- Use standard algorithms where they state the intent (`std::any_of`, `std::find_if`, `std::copy_n`, `std::equal`,
  `std::iota`, `std::fill_n`), including their range versions.
- Prefer C++20 facilities where they replace manual code: `std::bit_cast` for type punning, `std::span` for
  pointer-and-size pairs, `std::erase_if` for conditional erasure, and `std::cmp_*` for intended mixed signed and
  unsigned comparison.
- Use `std::string_view` for read-only strings, `std::filesystem::path` or the project's path type for paths,
  `std::optional` instead of sentinel values and out parameters, `std::array` for fixed sizes.
- Do not inherit from STL containers. Add declarations to `std` only where the standard permits it, such as
  specializations of standard templates for program-defined types.
- A `switch` over an enum handles every enumerator or has a deliberate `default`; mark intended fall-through with
  `[[fallthrough]]`.
- Do not shadow members, parameters, or outer locals. Remove unused variables, includes, and private functions; mark
  unused parameters `[[maybe_unused]]`.
- Make new status-returning APIs `[[nodiscard]]`. Do not repeat validation done by an earlier layer or add unreachable
  error branches.
- Declare locals at first use, in the narrowest scope (`if (auto it = ...; it != end)`).

### Headers, namespaces, and includes

- Non-trivial non-template function bodies live in the source file; header-inline bodies are for trivial or
  `constexpr` members and for code that must be visible for template instantiation or inlining.
- Headers include only what they need, forward declare where possible, and do not expose third-party types.
- Read-only text and contiguous-data parameters in new signatures are non-owning views, not owning copies.
- New code uses nested one-line namespaces (`namespace a::b {`) that follow the component's existing names; tests live
  in the component's test namespace; names are singular like existing ones; no legacy namespaces from older APIs.
- Include project headers with quotes; each file includes what it uses and nothing else.
- A generic utility lives in a generic namespace, not in the feature that first needed it.

### Test style

- Parameterize with value-parameterized or typed tests instead of loops over cases; compare containers with gtest
  matchers; assert exceptions with the project's exception-assertion macros, not `try`/`catch`; use the shared test
  fixtures and builders where they exist.
- Test names are meaningful and use one style; comments do not repeat the name.

### Comments

- Prefer comments that state the non-obvious why and stay short; avoid restating code and long explanatory or doxygen
  blocks on internal code. Public headers keep concise doxygen. Components may require more detail in their own docs.
- Comments describe the current code, not the development history (what was changed, fixed or tried): that belongs
  to the PR description.

## See also
 * [OpenVINO™ README](../../README.md)
 * [Developer documentation](../../docs/dev/index.md)
