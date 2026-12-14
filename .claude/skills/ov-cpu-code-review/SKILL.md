---
name: ov-cpu-code-review
description: Review OpenVINO Intel CPU plugin changes (src/plugins/intel_cpu) for node, executor, kernel (JIT/intrinsics/oneDNN), CPU transformation-pipeline, and test issues. Use when reviewing a CPU plugin pull request, branch, commit, or diff, or before marking your own CPU PR ready for review.
---

# OpenVINO CPU Plugin Code Review

## Purpose

Find CPU-plugin-specific defects that generic review misses: query-time
support contracts, precision negotiation against the host ISA, build-time vs
runtime ISA dispatch, shape inference and memory binding, scratchpad and
threading contracts, kernel bounds and performance, and test placement and
cost.

This skill extends [code-review](../code-review/SKILL.md). Load it first and
follow its review workflow, its evidence rules ("Challenge each candidate
finding"), its severity and confidence rules, and its
[delivery contract](../code-review/references/delivery.md). This file adds the
CPU review procedure. It does not define its own rules or severity levels.

## Where the CPU rules live

The CPU plugin conventions are documented next to the code. Read the
documents that match the changed paths in full, then review the diff against
them. Report a deviation only when you can show its consequence, and rate it
with the `code-review` severity rules. When a document and the code disagree,
trust the code at the reviewed revision and say so.

| Changed paths or behavior | Read |
| --- | --- |
| Nodes (`src/plugins/intel_cpu/src/nodes/*.{h,cpp}`), `nodes_factory.cpp`, `cpu_types.*`, `shape_inference/` | [nodes/README.md](../../../src/plugins/intel_cpu/src/nodes/README.md) |
| Executors (`nodes/executors/`), implementation lists, type mappings, `cpu_parallel.*` | [nodes/executors/README.md](../../../src/plugins/intel_cpu/src/nodes/executors/README.md) |
| Kernels (`nodes/kernels/`), SIMD helpers | [nodes/kernels/simd/README.md](../../../src/plugins/intel_cpu/src/nodes/kernels/simd/README.md), plus the executors README for JIT kernels |
| ISA dispatch, ISA limits | [max_isa.md](../../../src/plugins/intel_cpu/docs/debug_capabilities/max_isa.md) |
| Conditional compilation, selective build | [selective_build.md](../../../src/plugins/intel_cpu/docs/selective_build.md) |
| CPU tests (`src/plugins/intel_cpu/tests/`) | [tests/README.md](../../../src/plugins/intel_cpu/tests/README.md) |
| CPU transformations and graph optimizer (`src/transformations/`, `graph_optimizer.*`) | [transformations](../code-review/references/transformations.md) and the `ov-write-transformations` / `ov-transformation-tests` skills |
| `CMakeLists.txt`, `sources.cmake` under the CPU plugin | [CMake](../code-review/references/cmake.md) |
| Any other CPU plugin path | [Plugins](../code-review/references/plugins.md) only |

Precision and ISA behavior is defined by the code, not by a document. For
anything that depends on it, read `config.cpp`, `utils/precision_support.cpp`,
and `src/inference/src/system_conf.cpp` at the reviewed revision.

## Adding a new CPU op

When the PR adds a new CPU node or op, also check it against the
[add-cpu-op skill](../../../.github/agents-prototype/skills/add-cpu-op/SKILL.md).
It is an informational prototype checklist. Don't report deviations from it
as findings by themselves.

For a new internal op, also review the core op (`src/core/`), its shape
inference, and its fusion transformation with the
[runtime](../code-review/references/runtime.md) and
[transformations](../code-review/references/transformations.md) references.

## CPU-specific workflow additions

Apply these during the `code-review` steps "Map scope and coverage" and
"Investigate changed behavior".

### Map the CPU execution path

For each changed or new node, trace and record:

```
query_model / isSupportedOperation
  -> initSupportedPrimitiveDescriptors (port precisions, layouts)
  -> executor/impl selection (supports(), TypeMapping, priority)
  -> createPrimitive / prepareParams (shape-dependent setup, caches)
  -> execute / executeDynamicImpl (memory binding, scratchpad, parallel)
  -> kernel variant (build flags x runtime ISA x precision)
  -> fallback or explicit rejection
  -> tests that hit each variant
```

Build a matrix of **build configuration × host ISA × precision** for every
kernel:

- builds: default, `ENABLE_AVX512F=OFF`, ARM/RISC-V, `cross_compiled_file`
  variants;
- host ISA: SSE4.1, AVX2, AVX2_VNNI(_2), AVX-512, AVX-512 BF16/FP16, AMX;
- precision: f32, bf16, f16, plus compressed or quantized weights and
  KV cache.

Check that each reachable cell either runs a correct kernel or is rejected
before `compile_model` reports success. Don't infer one cell from a similar
one.

### Leave tooling-enforced style to tooling

clang-tidy runs on pull requests (`.github/workflows/clang_tidy.yml`, build
target `openvino_intel_cpu_plugin`) with the config in
`src/plugins/intel_cpu/src/.clang-tidy`. Don't report what it catches, or what
the config disables on purpose; the comments in the config say why. The config
sits under `src/`, so don't assume it checks `src/plugins/intel_cpu/tests/`.
Checks that are turned off, such as
`bugprone-implicit-widening-of-multiplication-result`, don't protect against
overflow in size computations, so keep looking for those.

### Check reuse before accepting new code

For every new helper, kernel, executor, pass, pattern, or test class, search
the CPU plugin and the shared test code for an existing component that
already does the job. Name the existing component and the concrete risk of
the duplicate. The fix is to reuse or extend the existing code or, when a
real gap exists, to share one implementation.

### Check code comments

Read each comment that the PR adds or changes next to the code it describes.
It must match the current names, conditions, constants, types, ports, and
execution order, and it must give the real reason for a constraint. Flag
comments that went stale after an edit, comments copied from another node or
op, and comments that describe behavior the code doesn't have.

### Evaluate performance and accuracy impact

For every PR, estimate how much the change can affect performance and
accuracy. Base the estimate on the code, not on the PR title.

The impact is likely big when the change does any of the following:

- adds or replaces a kernel, executor, or fusion on a hot path (attention,
  MatMul/FC, KV cache, MoE, recurrent or state-space ops), or changes
  implementation priority or selection;
- changes the default precision, precision mapping, quantization, or
  decompression, including KV cache or weight compression;
- changes accumulation order, the reduction method, approximations (exp,
  softmax, normalization), or the handling of NaN, Inf, and tails;
- changes threading, partitioning, tiling, scratchpad size, or memory reuse,
  or touches shared infrastructure that every node uses;
- adds work to every inference, such as validation loops, copies, reorders,
  locks, or shape-dependent setup moved into `execute()`;
- changes the transformation pipeline so that a fusion appears or disappears
  on real models;
- adds a new op on a hot path, or enables a new path that existing models
  take.

When the impact is likely big, ask the author for results that match the
changed path, if the PR doesn't already include them:

- **Performance:** before/after numbers on the affected ISA. Use AVX2,
  AVX-512, or AMX as relevant, and ARM if the change touches it. Give
  `benchmark_app` latency and throughput for affected models. For LLMs, give
  first- and second-token latency for prefill and decode. For new kernels,
  add kernel-level timings compared with the previous or decomposed path.
  Include compile time and peak memory when setup or scratch changes, and
  multi-stream throughput when per-stream resources grow.
- **Accuracy:** before/after results on affected models, at each changed
  precision (f32 and the bf16/f16 hint). For LLMs, use a similarity or
  perplexity tool such as who_what_benchmark. Otherwise use the model's
  standard accuracy metric. State the threshold the results should meet.
  Functional tests with loosened thresholds are not enough.

Report missing results as **Needs verification**. Name the scenario, the
models or shapes, the ISA, and the metric that would resolve the concern.
Don't claim a regression or speedup that wasn't measured. When the estimated
impact is small, say so in one line and don't ask for measurements.
