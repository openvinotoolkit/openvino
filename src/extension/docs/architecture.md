# Architecture

```mermaid
flowchart LR
    subgraph EXT[libopenvino_runtime_extension.so]
        Q[ov_query_runtime_extension] --> E[ov_create_runtime_extensions]
        E --> OPS[OpExtension ve&lt;N&gt; ops]
        E --> KPE[GpuExtension]
        KPE -- bind --> B[IGpuExtensionRegistry]
        B --> P[IGpuKernelProvider]
        B --> PS[PRE plugin passes]
    end
    subgraph OV[OpenVINO]
        C[ov::Core] -- phase 1 query + pin + phase 2 create --> Q
        C -- get_extensions_copy --> GPU[GPU plugin]
        GPU --> R[GpuExtensionRegistry]
        R --> T[TransformationsPipeline PRE]
        R --> PB[ProgramBuilder fallback -> external_op]
        PB --> I[ocl_v2 ExternalImpl stages]
    end
```

## Loading

1. Extensions are loaded only through `core.add_extension(path)` (e.g.
   `benchmark_app -extensions <path>`). Nothing is loaded implicitly: no default
   directory is scanned and no environment variable selects a library. The
   library is registered in that `ov::Core` object only. A failure is reported
   as an `ov::Exception` from `add_extension`.
2. `ov_query_runtime_extension` returns an info struct, `ov_create_runtime_extensions`
   returns the extension objects (`openvino/core/extension_abi.h`, core dev API). The loader
   validates the frozen prefix of the info, the C ABI version, the toolchain flags, the
   OpenVINO version, the info/payload size and the extension name/version, then pins the
   library (`RTLD_NODELETE`) so objects created by it stay valid for the process lifetime.
   A process-wide registry keyed by the canonical module base runs the second phase once
   per module, so several `ov::Core` objects share the same extension objects and the same
   library loaded twice through different paths is refused.
3. Op extensions are registered in the Core (IR reader, `read_model`). C++ consumers build graphs with the op
   classes of the developer API (`openvino/extension/dev/ops/`, linked against the shared library), Python with
   `NodeFactory`; OpenVINO has no operation factory of its own. Device
   extensions (`ov::intel_gpu::ext::GpuExtension` for the GPU plugin) are exposed to plugins through
   `ICore::get_extensions_copy()`, which each plugin filters by extension type; `ICore::get_extensions_epoch()` lets
   plugins cache what they built from them.

## GPU plugin

- `Plugin::get_config_for_device()` attaches a frozen `GpuExtensionRegistry`
  (providers keyed by `ov::DiscreteTypeInfo` — the operation type is the only
  key —, passes, content hash) to every
  `ExecutionConfig` used for compile / import / query.
- Every load of the library goes through `ov::Core::add_extension(path)`, which deduplicates by library handle, so the
  registry binds an extension once per `ov::Core`. Every extension is bound in isolation: one that fails, throws,
  registers passes without a content hash, or registers an operation type or a pass name that is already bound (two different
  extensions, or two different copies of the library) is skipped and reported, while the healthy extensions stay usable;
  the error is reported by the compilations that need the extension.
- Transformations: the passes registered through `GpuExtension::bind()` run at
  `PRE_GPU_TRANSFORMATIONS` (the only stage) before the GPU pipeline, ordered by `(GpuPassDescriptor::priority, name)`
  independent of the registration order. They run only for a compilation that sets
  `ov::internal::enable_runtime_extension_passes` (`ENABLE_RUNTIME_EXTENSION_PASSES`, default
  `false`), so loading an extension does not change other compilations, even in
  the same `ov::Core`. Operations of a loaded extension compile without it. The
  passes must only rewrite subgraphs they fully recognize. Extensions cannot
  reconfigure built-in GPU passes.
- Ops without a built-in factory whose type has a provider become
  `cldnn::external_op` (provider id, typed attribute blob, host-read
  inputs). Built-in factories are looked up first, so a provider registered for
  an OpenVINO op type is never called (known limitation): to run an existing
  op with an extension kernel, rewrite it into a `ve<N>` extension op with a
  plugin pass (the sample extension shows it: `FuseSampleScaleAdd`). Extension ops derive directly from
  `ov::op::Op`: when an op found only through the parent chain of a built-in
  factory also has a provider for its exact type, `ProgramBuilder` throws
  ("derives from built-in operation") instead of silently using the built-in
  implementation, and `check_op_completeness.py` rejects such a base class. The provider's `validate()` is checked when the program is built, so
  `query_model` reports unsupported nodes. New shape inference is forced for
  such models.
- `ocl_v2::ExternalImpl` builds one stage per `StageSpec` (OpenCL C or CM,
  compiled as separate programs), calls `dispatch()` when the shapes change and,
  once any host input is declared, before every execution of every stage,
  allocates `internal_buffers()` (shape dependent only, host values are not
  available there) and follows `execution_order()`.
- Export stores the name and version_id of the operation type (the only registry key, from which the provider identity
  `"<name>@<version_id>"` is derived), `content_hash` and the stage count; import fails (and Core recompiles) if the provider is missing or its hash
  changed.
- Extension op types and provider ids are also reported in the execution-graph
  info of the compiled model (`graph.cpp`), not only in the blob.
- Model cache compatibility, two independent mechanisms:
  - Models that contain extension operations are protected by the provider hash
    stored in the blob (see above).
  - `ENABLE_RUNTIME_EXTENSION_PASSES` is a caching property, so a model compiled with
    and without the passes is cached separately, and until the opt-in is set no extension pass runs at all: loading an
    extension does not change the cache key of any compilation that does not ask for the passes. When the passes are
    requested, the plugin additionally serves `ov::intel_gpu::runtime_extension_pass_fingerprint`, a read-only caching
    property computed in `Plugin::get_metric()` from `GpuExtensionRegistry::pass_fingerprint()`: FNV-1a-64 over the
    extensions' pass content hashes, pass names, priorities and stages in execution order, empty when the passes are not
    enabled or no loaded extension provides any. Different pass sets therefore produce different model cache keys
    instead of sharing a blob. The fingerprint is never serialized: the exported compiled model has the same layout and
    the same `runtime_requirements_version` with and without the passes, and the import does not compare it against
    anything (a stale pass set is excluded by the cache key, not detected on import).

## One source per OpenVINO release

Each release branch carries its own `src/extension/` source and is built against the SDK of the release it is meant for:
`master` for master OV, `extension/releases/<N>` for OV N and `extension/releases/<N-1>` for OV N-1. Every source of the
tree, the tests included, is written against exactly one SPI: the SPI has no version macro and the code carries no
version conditional (`check_purity.py`: R9). N-1 is a release branch of its own, so the tree keeps no simulation of an
older SPI. The SONAME of the library follows the one of `libopenvino`.

## Lifetime

The extension library is pinned after a successful handshake and is never
unloaded: nodes, models and compiled models may outlive the `ov::Core` that
loaded it. A new extension version requires a new process.
