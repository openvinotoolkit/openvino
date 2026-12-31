# OpenVINO Runtime Extension

`libopenvino_runtime_extension.so` ships new operations, plugin-side
transformations and GPU kernels on top of an **unmodified, released**
OpenVINO. OpenVINO never depends on this directory.

## Layout

```text
src/extension/
├── AGENTS.md, README.md, ops.yaml        ops.yaml is empty in PR #30 (framework only)
├── cmake/                 embed_kernels.py (kernels -> C++ strings + hash), version_script.map
├── docs/                  architecture, add_new_op, release_maintenance, upstream_ledger (ops/ appears with the
│                          first op)
├── include/openvino/extension/dev/   developer API: visibility.hpp; ops/ve<N>/<op>.hpp when an op exists (installed)
├── src/                   the shipped framework: no operation in PR #30
│   ├── extension_entry.cpp                OPENVINO_RUNTIME_EXTENSION_ENTRY (framework only)
│   └── gpu/binder/                        the GPU adapter layer, no version conditional at all
├── tests/
│   ├── mocks/sample/      the sample extension (SampleScaleAdd, provider, two PRE passes), MODULE + unit tests
│   ├── mocks/complex/     a multi-input / multi-output multi-stage extension (pair extension), host-read scalar, cache
│   ├── mocks/protocol/    one mock library per C ABI handshake case (mismatch, reentrancy, legacy entry point,
│   │                      entry points of a dependency)
│   └── *.cpp              handshake, loading, lifecycle, sample op, provider logic, SPI binding
├── tools/                 check_purity.py, check_op_completeness.py, check_exports.py, test_version_script.py,
│                          test_embed_kernels.py
└── .agents/skills/        ov-runtime-extension-add-op
```

## Build

In-tree (the library is built into the directory of `libopenvino`; it is never loaded implicitly, see [Use](#use)):

```bash
cmake -S . -B build -DENABLE_OV_RUNTIME_EXTENSION=ON
cmake --build build --target openvino_runtime_extension ov_runtime_extension_tests -j
```

Standalone against an OpenVINO developer package of the **same** version (this is how the extension package is built for
a released OpenVINO; the release must already contain the OpenVINO-side support, see [docs/upstream_ledger.md](docs/upstream_ledger.md)):

```bash
cmake -S src/extension -B build_ext -DOpenVINODeveloperPackage_DIR=<ov>/developer_package/cmake
cmake --build build_ext -j
cmake --install build_ext --prefix <extension package dir> --component runtime_extension
```

The install uses the layout of the OpenVINO archive (`runtime/lib/<arch>`, `runtime/include`, `runtime/cmake`), so the extension
package is two packages in use: install the OpenVINO package, then unpack the extension package over it. The library lands next to
`libopenvino`; `find_package(OpenVINORuntimeExtension)` (exact OpenVINO version) provides `openvino::runtime::extension`.
Verified on Linux: OpenVINO package + separately built extension package, a consumer that links the library and loads
it by path. PR #30 ships the framework only: the library registers no operation of its own (the sample operation used by
the tests lives in `tests/mocks/sample/`).

## Use

Extensions are loaded only through `ov::Core::add_extension()`. Nothing is loaded implicitly: the directory next to
`libopenvino` is not scanned and no environment variable selects a library.

- `core.add_extension("<path>/libopenvino_runtime_extension.so")`
  (e.g. `benchmark_app -extensions <path>`). The library is registered in that
  `ov::Core` object only; other `ov::Core` objects in the process are not affected.

Loading performs a two-phase C ABI handshake: `ov_query_runtime_extension` reports the identity of the library
(OpenVINO version, C ABI version, toolchain), `ov_create_runtime_extensions` returns the extension objects and is only
called after the first phase passed. A mismatch is reported as an `ov::Exception` with the reason.

The library is a `SHARED` library with a SONAME, installed next to `libopenvino` (component `runtime_extension`, CMake
package `OpenVINORuntimeExtension`, target `openvino::runtime::extension`, the OpenVINO version must match exactly). The
SONAME follows the one of `libopenvino` (`libopenvino.so.<soversion>` and `libopenvino_runtime_extension.so.<soversion>`,
`ov_add_library_version` is called unconditionally, the `ENABLE_LIBRARY_VERSIONING` switch of OpenVINO decides). It
exports the two entry points (`ov_query_runtime_extension`, `ov_create_runtime_extensions`, used by
`ov::Core::add_extension(path)`) and, when an operation exists, the developer API classes
`ov::op::extension::ve<N>::*` (headers in `openvino/extension/dev/ops/ve<N>/`, EXPERIMENTAL: guaranteed for the current
OpenVINO release and N-1 only). Everything else is hidden: `INTERFACE_LINK_LIBRARIES` of the target exposes
`openvino::runtime` only, never a dev-internal target. Extension operations can be obtained in these ways:

- C++ graph construction with the class of the developer API, e.g.
  `#include "openvino/extension/dev/ops/ve1/<op>.hpp"` and link `openvino::runtime::extension`. The consumer's own
  RPATH (or `LD_LIBRARY_PATH`) must point to the OpenVINO library directory; the RPATH of this library only locates
  `libopenvino`;
- loaders that open the library themselves (for example the GenAI extension loader): register it with
  `ov::Core::add_extension(resolved_path)` (the library has no other entry point, so the ABI handshake, the pin and the
  per-Core deduplication apply once; opening it earlier, e.g. as a dependency of another extension, is fine). The loader
  never `dlclose`s the library;

- IR: `core.read_model(...)` of an IR with `version="ve<N>"` operations;
- Python: `NodeFactory.add_extension(path)` and `create(type, inputs, attributes)`.

IR reading fails with an `ov::Exception` naming the operation when the extension is not
loaded in that core. Adding an operation to the extension needs no OpenVINO change.

## Operations

See [ops.yaml](ops.yaml); the per-op specs live in `docs/ops/<op>.md` and appear with the first op. Ops live in the
`ov::op::extension::ve<N>` namespace and use IR version `ve<N>`. **PR #30 ships none**: `ops.yaml` is `ops: []`, the
library is a pure framework skeleton. An operation is added to `ops.yaml`, to `src/extension_entry.cpp` and to the
binder (see [docs/add_new_op.md](docs/add_new_op.md)). The sample operation of the tests
(`ve1::SampleScaleAdd` in `tests/mocks/sample/sample_extension.cpp`) is deliberately *not* registered there, carries no
export macro and is never installed.

## GPU

Kernel providers implement `ov::intel_gpu::ext::IGpuKernelProvider`; everything the extension adds is registered in
`ov::intel_gpu::ext::GpuExtension::bind()`, which receives one `IGpuExtensionRegistry`
(`IGpuKernelRegistry::register_kernel_provider()` for providers, `IGpuPassRegistry::register_pass()` for
plugin-side passes — PRE transformations only). The GPU plugin executes providers through its
generic `external_op` primitive (the exec graph reports the extension op type, e.g. `SampleScaleAdd` for the sample,
with `ext_provider`, `ext_attr.*` and the fused op names), supports static and dynamic shapes, and stores
the operation type (`"<Op>@ve<N>"`, from which the provider identity is derived) + `content_hash` in exported blobs so
cached models are rebuilt when the kernels change. The adapter `src/gpu/binder/` has no version conditional: it is
built for exactly the SPI of this tree.

## Tests

```bash
bin/intel64/Release/ov_runtime_extension_tests       # functional: OpenVINO API only (handshake, loading, sample op)
bin/intel64/Release/ov_runtime_extension_unit_tests  # white-box: framework binder + sample provider logic and passes
(cd build && ctest -L OV_EXT --output-on-failure)    # every extension gate: checks, exports, SONAME, tests
```

GPU tests are skipped when no GPU device is available. `ov_runtime_extension_devapi_tests` and the header compile tests
are built only when a developer API operation header exists; in PR #30 they are skipped by design.
