# CPU Plugin Review

Apply to changes under `src/plugins/intel_cpu/`, including CPU plugin tests, together
with [Plugins](plugins.md). The CPU conventions are documented next to the code; read
the documents for the changed paths in full and review the diff against them. Report a
deviation only when you can show its consequence, and give it the severity of that
consequence. When a document and the code disagree, trust the code at the reviewed
revision and say so.

| Changed paths or behavior | Read |
| --- | --- |
| Nodes (`src/node.{h,cpp}`, `src/nodes/*.{h,hpp,cpp}`), `nodes_factory.cpp`, `cpu_types.*`, `shape_inference/`, executors (`nodes/executors/`), type mappings | [nodes/README.md](../../../../src/plugins/intel_cpu/src/nodes/README.md), [executors/README.md](../../../../src/plugins/intel_cpu/src/nodes/executors/README.md), [runtime_parameters_cache.md](../../../../src/plugins/intel_cpu/docs/runtime_parameters_cache.md) |
| Kernels (`nodes/kernels/`), SIMD helpers, `cross_compiled_file` sources, emitters, `cpu_parallel.*` | [simd/README.md](../../../../src/plugins/intel_cpu/src/nodes/kernels/simd/README.md), [executors/README.md](../../../../src/plugins/intel_cpu/src/nodes/executors/README.md), [max_isa.md](../../../../src/plugins/intel_cpu/docs/debug_capabilities/max_isa.md), [selective_build.md](../../../../src/plugins/intel_cpu/docs/selective_build.md) |
| CPU transformations (`src/transformations/`), the passes that run on `ov::Model` | [transformations/README.md](../../../../src/plugins/intel_cpu/src/transformations/README.md), [transformations.md](transformations.md), and the `ov-write-transformations` / `ov-transformation-tests` skills |
| CPU graph optimizer (`graph_optimizer.*`), which runs on the CPU graph (`Node`/`Edge`) | [selective_build.md](../../../../src/plugins/intel_cpu/docs/selective_build.md), [nodes/README.md](../../../../src/plugins/intel_cpu/src/nodes/README.md) for fusion |
| Debug capabilities (`utils/debug_capabilities.*`, code under `CPU_DEBUG_CAPS`) | [debug_capabilities/README.md](../../../../src/plugins/intel_cpu/docs/debug_capabilities/README.md) |
| CPU tests (`src/plugins/intel_cpu/tests/`) | [tests/README.md](../../../../src/plugins/intel_cpu/tests/README.md) |
| `CMakeLists.txt`, `sources.cmake` under the CPU plugin | [cmake.md](cmake.md) |

Check precision and ISA behavior against `config.cpp`, `utils/precision_support.cpp`, and
`src/inference/src/system_conf.cpp` at the reviewed revision. For a new internal op, also review
the op itself (in `src/core/`, or `src/transformations/cpu_opset/*/op/` for a CPU-specific
op), its shape inference, and its fusion with [runtime.md](runtime.md) and
[transformations.md](transformations.md).

## Procedure

Apply during the `code-review` steps "Map scope and coverage" and "Investigate changed
behavior".

- **Build a matrix** for every kernel: **build configuration** (default,
  `ENABLE_AVX512F=OFF`, ARM/RISC-V) × **host ISA** (SSE4.1, AVX2, AVX2_VNNI(_2), AVX-512,
  AVX-512 BF16/FP16, AMX) × **precision** (f32, bf16, f16, compressed or quantized
  weights, KV cache). Each reachable cell must run a correct kernel or be rejected before
  `compile_model` reports success; don't infer one cell from a similar one, and cover
  each reachable cell with a test or a verified shared invariant.
- **Map each new test instance to its cell**, one per `Values`/`Combine` expansion: name
  the implementation it selects. `getPrimitiveType()` and `filterCPUInfo*` depend on the
  host ISA, so the same instance can run another kernel, or nothing, on another host.
  Flag an instance as redundant only when another instance covers the same cell and the
  same shape and layout cases (unaligned sizes, shape changes, layouts).
- **Give the command for an uncovered cell** instead of asking for more testing: the test
  or `benchmark_app` run with `OV_CPU_MAX_ISA` and `ONEDNN_MAX_CPU_ISA` set to the same
  value for a lower x86 ISA ([max_isa.md](../../../../src/plugins/intel_cpu/docs/debug_capabilities/max_isa.md)),
  or under SDE ([cpu_emulation.md](../../../../src/plugins/intel_cpu/docs/cpu_emulation.md)) for a higher one.
- **Leave tooling-enforced style to tooling.** clang-tidy runs on pull requests
  (`.github/workflows/clang_tidy.yml`, target `openvino_intel_cpu_plugin`) with
  `src/plugins/intel_cpu/src/.clang-tidy`; don't assume it checks `tests/`. Disabled
  checks such as `bugprone-implicit-widening-of-multiplication-result` don't protect size
  computations from overflow, so keep looking for those.
- **Ask for before/after performance and accuracy data** when a change can affect either:
  a new or replaced kernel, executor, or fusion on a hot path, or changed threading,
  scratchpad, or shared infrastructure (performance); or changed precision, quantization, or
  accumulation order (accuracy). The data covers the affected ISA and precisions
  (`benchmark_app` for performance, `who_what_benchmark` for LLM accuracy). Report missing
  data as **Needs verification**.
