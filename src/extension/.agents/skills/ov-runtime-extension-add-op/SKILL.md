---
name: ov-runtime-extension-add-op
description: Add a new public operation (ve<N>) with a GPU OpenCL (ocl) kernel to the OpenVINO runtime extension (src/extension) end to end - ops.yaml, spec, op class, entry registration, CMake, GPU provider, kernel, binder, tests and checks. Use when asked to add, implement, or scaffold a new extension op / kernel / provider, or to understand which files an extension op touches. Do NOT use for OpenVINO release or backport work (see `docs/release_maintenance.md`), for changing semantics of an existing op (needs a new ve<N>), or for ops inside the OpenVINO core/plugin (outside src/extension).
---

# Add a public op with a GPU OCL kernel to the runtime extension

Scope: everything happens under `src/extension/`. **OpenVINO needs no change
for a new op** (a change to the generic infrastructure, e.g. execution graph
reporting of `external_op`, is not part of adding an op and must be recorded in
[docs/upstream_ledger.md](../../../docs/upstream_ledger.md)): `OpExtension`, the GPU `external_op` path and the
IR reader are generic (red lines R1, R7 in [AGENTS.md](../../../AGENTS.md)).
Reference implementation: the **sample extension `tests/mocks/sample/sample_extension.cpp`** (one file: op
`ve1::SampleScaleAdd`, provider, two PRE passes, literal content hash) - copy its blocks into the production layout below
and adapt. It is a test artifact: it is not installed, not listed in `ops.yaml` and carries no export macro.
Short checklist: [docs/add_new_op.md](../../../docs/add_new_op.md).

Paths below are relative to the repository root (`<repo_root>`), so `src/extension/` is spelled
out everywhere. `<Op>` = CamelCase type (`ScaleAdd`), `<op>` = snake_case
(`scale_add`), `<N>` = IR version. **NEW** = create the file, **EDIT** =
modify an existing file. PR #30 ships the framework only (`ops.yaml` is `ops: []`, the binder binds nothing), so the
first op of a release starts from an empty registry and an empty binder.

## Steps overview

| # | Step | Files | Required |
|---|---|---|---|
| 0 | Define the contract (inputs, outputs, attributes, dtypes, devices) | none (design) | yes |
| 1 | Register in `ops.yaml` | EDIT `src/extension/ops.yaml` | yes |
| 2 | Write the spec (`docs/ops/` is created with the first op) | NEW `src/extension/docs/ops/<op>.md` | yes |
| 3 | Op class (header + source) | NEW `src/extension/include/openvino/extension/dev/ops/ve<N>/<op>.hpp`, NEW `src/extension/src/ops/ve<N>/<op>.cpp` | yes |
| 4 | Build lists | none: sources, kernels and the hash input are globbed (`CONFIGURE_DEPENDS`) | no |
| 5 | Register `OpExtension<Op>` | EDIT `src/extension/src/extension_entry.cpp` | yes |
| 6 | GPU provider | NEW `src/extension/src/gpu/ve1/providers/<op>_provider.{hpp,cpp}` | if GPU |
| 7 | OCL kernel | NEW `src/extension/src/gpu/ve1/kernels/ocl/<op>.cl` | if GPU |
| 8 | Bind provider in `GpuRuntimeKernelExtension::bind()` | EDIT `src/extension/src/gpu/binder/gpu_runtime_kernel_extension.cpp` | if GPU |
| 9 | Plugin-side PRE pass (bound through `GpuExtension::bind()`) | NEW `src/extension/src/gpu/ve1/passes/<pass>.{hpp,cpp}`, EDIT `GpuRuntimeKernelExtension::bind()` in `src/extension/src/gpu/binder/gpu_runtime_kernel_extension.cpp` | optional |
| 10 | Tests (public op, provider logic, GPU) + test CMake | EDIT `src/extension/tests/{test_utils.hpp,test_public_op.cpp,test_provider_logic.cpp,CMakeLists.txt}`, NEW `src/extension/tests/test_<op>_gpu.cpp` | yes |
| 11 | Build and run checks | none (commands) | yes |

Adding an op touches nothing outside `src/extension/` (R1). OpenVINO itself
(`src/inference`, `src/core`, `src/plugins/intel_gpu`) stays unchanged for it.

Order matters only loosely; the build breaks between steps 4 and 6-8 if
CMake lists a file that does not exist yet, so create the files first.

## Step 0 - Define the contract

Decide before coding: input order and dtypes, output shapes/dtypes, attribute
names and types (the canonical set of `openvino/runtime/extension/op_attributes.hpp`, what `ov::read_attributes` returns: `bool`, `int64_t`, `double`, `std::string`,
`std::vector<int64_t>`/`<double>`/`<std::string>`; integers, `float`, enums,
`ov::element::Type` and `ov::Shape` map onto these), supported devices, and the
IR version `ve<N>`. This is the interface seen by IR, the op class and the
GPU provider. Changing it later requires a new `ve<N>`.

## Step 1 - `ops.yaml`

File: EDIT [src/extension/ops.yaml](../../../ops.yaml).
Add an entry to the empty `ops: []` (flat format). Paths inside the
entry are relative to `src/extension/` (that is how the checker resolves them):

```yaml
  - type: <Op>
    ve: <N>
    base: ov::op::Op
    min_ov: <release>
    devices: [GPU]
    status: experimental
    header: include/openvino/extension/dev/ops/ve<N>/<op>.hpp
    source: src/ops/ve<N>/<op>.cpp
    gpu_provider: src/gpu/ve1/providers/<op>_provider.cpp
    spec: docs/ops/<op>.md
    tests: [tests/test_public_op.cpp, tests/test_provider_logic.cpp, tests/test_<op>_gpu.cpp]
```

Meaning: source of truth for R6. `src/extension/tools/check_op_completeness.py` verifies that
every listed file exists, the header declares `OPENVINO_OP("<Op>", "ve<N>")` in
`namespace ov::op::extension::ve<N>`, the op is in `extension_entry.cpp`, and
the type name is referenced by its tests.

## Step 2 - Spec

File: NEW `src/extension/docs/ops/<op>.md`.
Inputs, outputs, attributes (type, default), shape/dtype rules, devices, the
kernel path and its JIT constants. Meaning: the human-readable contract that
callers (who cannot include the op class, V2 in the design) rely on. The registry ships no spec to copy: take the
op documentation of the sample (`ve1::SampleScaleAdd` in `tests/mocks/sample/sample_extension.cpp`) and
`docs/add_new_op.md` as the shape of the document.

## Step 3 - Op class

Files:
- NEW `src/extension/include/openvino/extension/dev/ops/ve<N>/<op>.hpp` (developer
  API header: installed and exported; the class carries `OV_RUNTIME_EXTENSION_API`, only `openvino/**` types in the
  signatures, see R12 / R13; the Linux export patterns are in `cmake/version_script.map`)
- NEW `src/extension/src/ops/ve<N>/<op>.cpp`
- `ops.yaml`: `dev_api` defaults to true (the op is exported and `tools/check_exports.py` requires its vtable and typeinfo)

Example: the op class of `tests/mocks/sample/sample_extension.cpp` (`ve1::SampleScaleAdd`) - same namespace and
`OPENVINO_OP` contract, without the export macro because it is not part of the library.

Requirements:
- `class <Op> : public ov::op::Op`, `OPENVINO_OP("<Op>", "ve<N>");`. Always
  derive **directly** from `ov::op::Op`, never from a built-in op: the GPU
  plugin would bind the op to the ancestor's factory (it throws "derives from
  built-in operation" when a provider exists) and `check_op_completeness.py`
  fails.
- default constructor (required by the IR reader) plus a
  constructor that calls `constructor_validate_and_infer_types()`
- `validate_and_infer_types()`: validate input count/dtypes with
  `NODE_VALIDATION_CHECK` (allow `is_dynamic()` element types), call
  `set_output_type`. This is the shape inference and the only place where
  required attributes are validated (the IR reader does not know which are
  required).
- `visit_attributes()`: `visitor.on_attribute("name", m_member)` for **all**
  attributes. It drives IR (de)serialization, `NodeFactory` attribute setting
  and the attributes the GPU plugin reads with `ov::read_attributes`. A missing attribute is silently lost everywhere.
- `clone_with_new_inputs()`: `check_new_args_count` then copy attributes.
- `has_evaluate()` returns `false` for GPU-only ops (CPU then reports the op
  as unsupported).

## Step 4 - Build lists

Nothing to edit: `src/extension/CMakeLists.txt` derives the source list
(`src/**/*.cpp`), the kernel list (`src/gpu/*/kernels/ocl/*.cl`) and the hash
input with `file(GLOB_RECURSE ... CONFIGURE_DEPENDS)`.
Meaning: `embed_kernels.py --hash-dir` hashes every file under `src/` and
`include/` into `kernels::sources_hash` - it covers provider and pass logic and
every header (the kernel hash covers only `.cl` content). It is part of the
provider hash (cached models with the op), so no file can be forgotten.
`ctest -L OV_EXT` runs `tools/test_embed_kernels.py`, which proves the coverage.

## Step 5 - Entry registration

File: EDIT `src/extension/src/extension_entry.cpp`.
Include the op header and add
`std::make_shared<ov::OpExtension<ov::op::extension::ve<N>::<Op>>>(),`
to `OPENVINO_RUNTIME_EXTENSION_ENTRY(...)`, before the
`GpuRuntimeKernelExtension` entry. Meaning: makes the op known to the IR
frontend and to `NodeFactory`; without it the op
is not public. `check_op_completeness.py` greps for it.

## Step 6 - GPU provider

Files: NEW `src/extension/src/gpu/ve1/providers/<op>_provider.hpp`, NEW
`src/extension/src/gpu/ve1/providers/<op>_provider.cpp`; class `<Op>Provider final :
ov::intel_gpu::ext::IGpuKernelProvider`. API header (read only, do not edit):
`src/inference/dev_api/openvino/runtime/extension/gpu_extension_api.hpp`
(include as `openvino/runtime/extension/gpu_extension_api.hpp`; the only GPU
header you may use, R3).
Copy the provider of `tests/mocks/sample/sample_extension.cpp` (`SampleScaleAddProvider`) into the library layout.
Methods and their meaning:

| Method | What to do |
|---|---|
| `content_hash()` | return `std::string(kernels::sources_hash) + ":" + kernels::<op>_cl_hash` (provider logic + kernel source; both **generated**, never hand written; name rule: file `<op>.cl` -> `<op>_cl`; add every further kernel hash with `+`). It is stored in exported blobs: a change recompiles cached models that contain the op (models without it are not affected). A provider that also needs a pass of the same release must include that pass in the hash too (the hash must change when the pass changes) |
| attributes (`view.attrs`) | nothing to implement: the plugin reads them with `ov::read_attributes` through `visit_attributes` (R4). They arrive with the canonical types of `openvino/runtime/extension/op_attributes.hpp`: float as `double`, integers as `int64_t`, `ov::Shape` and integer vectors as `std::vector<int64_t>`, enums and `ov::element::Type` as `std::string` |
| `validate(NodeView)` | dtype/rank/device checks (`view.device.supports_fp16`); `false` = op unsupported on this device |
| `infer_outputs(NodeView)` | output `TensorDesc`s from inputs only, no values; `view.outputs` is empty here (`provider_id`, `attrs`, `inputs`, `device` are valid); in every other callback `view.outputs` is valid. `view.provider_id` is filled by the plugin (`"<Op>@ve<N>"`, derived from the registered operation type) for diagnostics and exported compiled models; the provider does not declare it |
| `make_stages(NodeView)` | one `StageSpec` per kernel: name, `KernelLanguage::OCL`, `source = kernels::<op>_cl`, JIT `defines`, `build_options`, `args` |
| `dispatch(stage, RuntimeView, DispatchSpec&)` | `gws`, `lws`, `scalars` (all shapes static here) |
| optional `internal_buffers`, `execution_order`, `host_read_inputs` | scratch buffers (shape/attr dependent only), multi-stage order, small host-read inputs (a provider that declares any gets its dispatch recomputed on every execution) |

Dynamic shapes: for a node with a dynamic dimension the plugin builds the
stages of `make_stages()` once and reuses them for every later shape. Kernel
sources, JIT defines, build options and `args` must therefore not depend on a
dynamic dimension: pass such an extent as a runtime scalar from `dispatch()` and
read it with `TensorDesc::static_dim()` where it must be known (it throws instead
of yielding 0 for a `-1`). A provider that cannot work shape-agnostically returns
`false` from `validate()` for that view.

Rules (R4, R10): providers only see `NodeView`/`RuntimeView` (serializable, so
the impl can be rebuilt on cache import); no global mutable state; keep
geometry/dispatch math in pure functions so it is testable without a GPU.

`ArgBinding` order in `StageSpec::args` **must equal the kernel parameter
order**. `{ArgKind::INPUT, i}`, `{ArgKind::INOUT, i}` (an input also written in place), `{ArgKind::OUTPUT, i}`,
`{ArgKind::INTERNAL, i}` (index into `internal_buffers`), `{ArgKind::SCALAR, i}`
(index into `DispatchSpec::scalars`), `{ArgKind::INOUT, i}` (an input the kernel also writes in place).

`ArgKind::INOUT` (KV cache style operations): the kernel may write an input only when the argument is declared `INOUT`,
and the GPU plugin enforces the three-layer rule (producer must be a `Parameter` / `ReadValueBase`, final graph and
inference checks, see AGENTS.md). A provider that needs it must never degrade the input to `ArgKind::INPUT`. The SPI
carries `INOUT`, so production code never branches on the SPI. See
`src/plugins/intel_gpu/tests/unit/passes/external_op_inout_test.cpp` for the plugin-side contract of an `INOUT` input.

## Step 7 - OCL kernel

Files:
- NEW `src/extension/src/gpu/ve1/kernels/ocl/<op>.cl`
  (the kernel of the sample is an inline string, `kScaleAddKernel` in `tests/mocks/sample/sample_extension.cpp`; the
  library embeds its kernels from `.cl` files, and with 0 `.cl` files `embed_kernels.py` still emits a valid
  `kernels::sources_hash`)
- generated (do not edit): `build/src/extension/generated/embedded_kernels.hpp`
  by `src/extension/cmake/embed_kernels.py`

`src/extension/cmake/embed_kernels.py` turns it into the C++ string
`kernels::<op>_cl` and constant `kernels::<op>_cl_hash`
(from `embedded_kernels.hpp`, generated in the build dir; include it in the
provider as `"embedded_kernels.hpp"`).

Template, modeled on the kernel of the sample:

```c
// y = x * ALPHA + BETA. T, ALPHA, BETA are JIT constants set by <Op>Provider.
__kernel void KERNEL_NAME(const __global T* restrict x, __global T* restrict y, uint n) {
    const uint i = get_global_id(0);
    if (i < n) {
        y[i] = (T)((float)x[i] * (float)(ALPHA) + (float)(BETA));
    }
}
```

Corresponding provider parts (from `SampleScaleAddProvider`):

```cpp
StageSpec stage;
stage.name = "main";
stage.language = KernelLanguage::OCL;
stage.source = kernels::<op>_cl;
stage.defines = {{"T", f16 ? "half" : "float"}, {"ALPHA", format_float(...)}};
if (f16) stage.source = "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n" + stage.source;
stage.build_options = "-cl-mad-enable";
stage.args = {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};  // x, y, n
// dispatch:
out.gws = {round_up(n, 64), 1, 1};  out.lws = {64, 1, 1};
out.scalars = {Scalar::make_u32(n)};
```

Kernel rules:
- The kernel function must be named `KERNEL_NAME` (the plugin defines it as a
  unique entry point; the embed script fails the build otherwise, R8).
- Self-contained: no `#include "..."`; a quoted include fails the build (the
  embed script does not inline headers).
- Tensors are dense, planar (bfyx-like); no padding, no layout reorders to
  handle.
- Constants (dtype, attributes, tile sizes) are JIT `defines`; format floats
  with the classic locale and enough precision (`format_float`). A different
  define set = a different kernel compile.
- `gws` must be a multiple of `lws`; guard with `if (i < n)`.
- Never write to an input unless its `ArgKind` is `INOUT` (`INPUT` arguments are read only). `INOUT` is an input the
  kernel also writes in place (KV cache); the GPU plugin enforces a direct `Parameter` / `ReadValue` producer, no
  conversion or padding, and ordered sibling readers, and at inference rejects a bound tensor it has to copy (use a
  remote tensor or a USM host tensor of the same context). Declare it as `ArgKind::INOUT` — the released SPI always has
  it, so no version conditional is needed (R9). See `src/plugins/intel_gpu/tests/unit/passes/external_op_inout_test.cpp`
  for the plugin-side contract of an `INOUT` input.
- Different dtype needs `half` pragma (`cl_khr_fp16`) and `validate()` must check
  `device.supports_fp16`.
- Only OpenCL C kernels are built and tested in this tree: `KernelLanguage` of the SPI has `OCL` only, there is no CM
  kernel or build support yet.

## Step 8 - Bind the provider

File: EDIT `src/extension/src/gpu/binder/gpu_runtime_kernel_extension.cpp`, `GpuRuntimeKernelExtension::bind()` (the
framework binder that PR #30 ships binds nothing and returns `true`). This is the only place an operation of the library
binds its provider: there is no per-`ve<N>` registration file. Include the op and provider headers and register through
the `IGpuExtensionRegistry` handed to `bind()`:

```cpp
return registry.register_provider(ve<N>::<Op>::get_type_info_static(),
                                  std::make_shared<<Op>Provider>(),
                                  error);
```

Meaning: this maps the op type to the provider; the GPU plugin lowers every
`<Op>` node to a generic `external_op` primitive driven by the provider. The
plugin needs no change. In the execution graph (`get_runtime_model`,
`benchmark_app -exec_graph_path`) the node is reported with `layerType = <Op>`,
`ext_provider`, one `ext_attr.<name>` per captured attribute and
`originalLayersNames` (main op first, then fused ops), never as `external_op`.

## Step 9 - Optional plugin-side pass

Files: NEW `src/extension/src/gpu/ve1/passes/<pass>.{hpp,cpp}`, EDIT `GpuRuntimeKernelExtension::bind()` in
`src/extension/src/gpu/binder/gpu_runtime_kernel_extension.cpp`.
Only if the op is produced by a fusion/decomposition. Two examples live in `tests/mocks/sample/sample_extension.cpp`:
`FuseSampleScaleAdd` (`Add(Mul(x, alpha), beta) -> SampleScaleAdd`) and `FuseSampleScaleAddRelu`
(`Relu(SampleScaleAdd) -> SampleScaleAdd(relu)`), registered right after it.
Passes are registered through `IGpuPassRegistry::register_pass()`, reached from `GpuExtension::bind()`, at `PRE_GPU_TRANSFORMATIONS` only (`POST_GPU_TRANSFORMATIONS`
does not exist in the SPI). **The execution order is `(GpuPassDescriptor::priority, name)` over all loaded extensions,
not the registration order**: a lower `priority` runs first and ties are broken by `name`, so a pass that consumes what
another pass produces gets a higher `priority` (the sample uses 0 and 1, see `kFuseScaleAddPriority` and
`kFuseScaleAddReluPriority` in its `bind()`). `name` and `priority` are inputs of the pass fingerprint, so a different
pass set or order never shares a model cache entry. `GpuExtension::content_hash()` must change when any pass changes.
The passes run only for a compilation that sets `ov::internal::enable_runtime_extension_passes`
(`ENABLE_RUNTIME_EXTENSION_PASSES`); tests must pass it in the compile config.
Naming convention of a fused node (same as built-in fusions): keep the friendly
name of the **main** op (not the absorbed one), copy the output tensor names of
the replaced node with `output(0).set_names(...)`, and call
`ov::copy_runtime_info({main, absorbed...}, fused)` so `FusedNames` ends up in
`originalLayersNames` of the execution graph. The pass runs on every
model compiled with the extension: match only what you fully recognize
(gate with an rt_info flag if in doubt). Add the pass `.cpp` to the unit test
target.

## Step 10 - Tests

All test files live in `src/extension/tests/`. Reference: `test_ext_scale_add_gpu.cpp` (the GPU tests of the sample op).

| File | Purpose | Notes |
|---|---|---|
| EDIT `src/extension/tests/test_utils.hpp` | add a `make_<op>_model(...)` helper using `create_op(extension_library(), "<Op>", "ve<N>", {x}, {{"attr", v}})` of `test_attributes_helper.hpp` | tests of `ov_runtime_extension_tests` create the op by name from the library's extension objects (no extension sources) |
| EDIT `src/extension/tests/test_public_op.cpp` | IR round trip (`type="<Op>" version="ve<N>"`), `read_model` fails without the extension and works with an explicit one (`add_extension`), `create_op` (test helper) vs `read_model` equivalence, bad attribute rejected, CPU reports unsupported; keep the test of the framework skeleton: the shipped library registers no operation | model on the `SampleScaleAdd` cases (the test helper creates it by name from the sample library) |
| EDIT `src/extension/tests/test_provider_logic.cpp` | provider unit tests without a GPU: `Validate`, `StagesAndDispatch` (defines, args, gws/lws, scalars), `infer_outputs`; pass tests if any | built into `ov_runtime_extension_unit_tests`; that target compiles the sample source in as a whole (`test_<file>_sample_under_test.cpp`), which is how it reaches the providers declared in its anonymous namespace - the production provider lives in the library OBJECT library and is tested through the binder (`test_spi_binding.cpp`) |
| NEW `src/extension/tests/test_<op>_gpu.cpp` | GPU vs reference: static, dynamic shape, default precision, f16, `query_model`, cache round trip (`ov::loaded_from_cache == true`), pass isolation; execution graph: runtime model node has rt_info `layerType == "<Op>"` (not `external_op`), the expected `ext_attr.<name>` values and, for fused nodes, all fused op names in `originalLayersNames` (give the model nodes explicit friendly names) | skip with `GTEST_SKIP` when no GPU; use `add_extension(sample_library())` (or the path of the library under test) on a fresh `ov::Core` as in `test_ext_scale_add_gpu.cpp` (extensions are never loaded implicitly) |
| EDIT `src/extension/tests/CMakeLists.txt` | add `test_<op>_gpu.cpp` to `ov_runtime_extension_tests`; the library sources are globbed into the OBJECT library already | unit tests compile the library sources through `${OBJS_TARGET}` |

## Step 11 - Build and validate

Run from the repository root (`<repo_root>`;
build dir `build/`, binaries in `bin/intel64/Release/`):

```bash
cmake --build build --target openvino_runtime_extension ov_ext_sample_extension ov_runtime_extension_tests \
      ov_runtime_extension_unit_tests openvino_intel_gpu_plugin -j
bin/intel64/Release/ov_runtime_extension_tests
bin/intel64/Release/ov_runtime_extension_unit_tests
python3 src/extension/tools/check_purity.py --all
python3 src/extension/tools/check_op_completeness.py
(cd build && ctest -L OV_EXT --output-on-failure)   # every gate, incl. exports, SONAME and hash tests
```

Also check `git diff --stat`: adding an op should change only `src/extension/**`
(R1). If a change outside is truly needed, make it a separate commit and record it in
[docs/upstream_ledger.md](../../../docs/upstream_ledger.md).

## File map (the sample extension as reference)

PR #30 ships no operation: the registry is empty and the binder binds nothing. The blocks to copy into the production
layout below are all in `tests/mocks/sample/sample_extension.cpp`.

| Layer | File |
|---|---|
| Registry | `src/extension/ops.yaml` (empty in PR #30) |
| Spec | `src/extension/docs/ops/<op>.md` |
| Op class | `src/extension/include/openvino/extension/dev/ops/ve<N>/<op>.hpp`, `src/extension/src/ops/ve<N>/<op>.cpp` |
| Entry | `src/extension/src/extension_entry.cpp` (framework only in PR #30) |
| Provider | `src/extension/src/gpu/ve<N>/providers/<op>_provider.{hpp,cpp}` |
| Kernel | `src/extension/src/gpu/ve<N>/kernels/ocl/<op>.cl` |
| Registration | `src/extension/src/gpu/binder/gpu_runtime_kernel_extension.cpp` (`GpuRuntimeKernelExtension::bind`) |
| Pass (optional) | `src/extension/src/gpu/ve<N>/passes/<pass>.{hpp,cpp}`, bound in `GpuRuntimeKernelExtension::bind` |
| Build | `src/extension/CMakeLists.txt` (globs, no per-file edits), `src/extension/tests/CMakeLists.txt` |
| Tests | `src/extension/tests/test_public_op.cpp`, `src/extension/tests/test_provider_logic.cpp`, `src/extension/tests/test_spi_binding.cpp`, `src/extension/tests/test_ext_scale_add_gpu.cpp`, `src/extension/tests/test_utils.hpp` |
| Sample (reference, test only) | `src/extension/tests/mocks/sample/sample_extension.cpp` |
| Checks | `src/extension/tools/check_op_completeness.py`, `src/extension/tools/check_purity.py`, `src/extension/tools/test_embed_kernels.py` (all run by `ctest -L OV_EXT`) |
| Read only (OV side, do not edit) | `src/inference/dev_api/openvino/runtime/extension/{gpu_extension_api,kernel_provider_extension}.hpp` |

## Common mistakes

- Attribute missing in `visit_attributes()`: lost in IR, `NodeFactory` and GPU.
- `StageSpec::args` order differs from the kernel parameter order.
- Kernel not named `KERNEL_NAME` or not under `src/gpu/ve<N>/kernels/ocl/` (not embedded).
- Op not registered in `GpuRuntimeKernelExtension::bind()` (and the `ve<N>` registrations header it delegates to): `check_op_completeness.py` fails (it reads
  `src/gpu/binder/gpu_runtime_kernel_extension.cpp`).
- Hand written `content_hash()`.
- `internal_buffers()` or `infer_outputs()` depending on tensor values.
- `gws` not a multiple of `lws`.
- Tests that include the op class in `ov_runtime_extension_tests` (belongs in the unit target).
- Adding a version conditional on the SPI to any source: the tree is built for exactly one SPI (R9).
- Registering a pass at `POST_GPU_TRANSFORMATIONS`: the SPI has PRE only.
- Expecting the registration order to be the execution order: the passes run by `(priority, name)`, so a pass that
  consumes the output of another one needs a higher `priority`, not a later `register_pass()`.
- Reading the dimensions of a `TensorDesc` directly: its storage is private. Use `rank()`, `is_dynamic(i)`,
  `static_dim(i)` and `element_count()` (`static_dim()` and `element_count()` throw on a dynamic dimension).
- Changing an existing op's semantics instead of adding a new `ve<N>`.
- Registering a provider for an OpenVINO op type (e.g. `ov::op::v1::Add`) to replace its kernel: the GPU plugin
  uses built-in factories first, so it is never called. Rewrite the op into a `ve<N>` op with a plugin pass instead.
