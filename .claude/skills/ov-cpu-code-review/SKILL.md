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
[delivery contract](../code-review/references/delivery.md). This file adds
the CPU checks and references. It does not replace those rules.

## Adding a new CPU op

When the PR adds a new CPU node or op, also check it against the
[add-cpu-op skill](../../../.github/agents-prototype/skills/add-cpu-op/SKILL.md):

- [step 1](../../../.github/agents-prototype/skills/add-cpu-op/step1-analysis.md):
  implementation strategy, precisions, layouts;
- [step 2](../../../.github/agents-prototype/skills/add-cpu-op/step2-implementation.md):
  node, registration, executor pattern;
- [step 3](../../../.github/agents-prototype/skills/add-cpu-op/step3-optimization.md):
  JIT/oneDNN path, `CpuParallel`;
- [step 4](../../../.github/agents-prototype/skills/add-cpu-op/step4-testing.md):
  tests.

`add-cpu-op` is a prototype checklist and is informational only. Don't
report deviations from it as mandatory findings. Where it conflicts with
this skill or with [cmake.md](../code-review/references/cmake.md) (for
example on ISA checks, how bf16 is tested, or test file placement), this
skill and `cmake.md` take precedence. `add-cpu-op` says new files need no
CMake edits; x64-only node sources still belong in `CPU_PLUGIN_X64_SRCS`
(see [node.md](references/node.md)).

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

- builds: default, ARM/RISC-V, `cross_compiled_file`
  variants;
- host ISA: SSE4.1, AVX2, AVX2_VNNI(_2), AVX-512, AVX-512 BF16/FP16, AMX;
- precision: f32, bf16, f16, plus compressed or quantized weights and
  KV cache.

Check that each reachable cell either runs a correct kernel or is rejected
before `compile_model` reports success. Don't infer one cell from a similar
one.

### Know the defaults that make paths reachable

- Which precisions the plugin selects, and on which hosts, is described once
  in "Which precisions the plugin selects" in [node.md](references/node.md).
  Verify it against `config.cpp` and `utils/precision_support.cpp` at the
  reviewed revision.
- Functional test configs force f32 inference precision unless the test sets
  `inference_precision` or uses `ACCURACY` mode, so a test that builds a
  bf16 model doesn't exercise the main bf16 path. Details are in "Precision
  coverage" in [tests.md](references/tests.md).
- Throughput mode multiplies per-stream resources (scratchpad, caches) by the
  number of streams.

### Check reuse before accepting new code

For every new helper, kernel, executor, pass, pattern, or test class,
search the CPU plugin and the shared test code for an existing component that
already does the job. This is a **Check**. Name the existing component and the
concrete risk of the duplicate. The fix is to reuse or extend the existing
code or, when a real gap exists, to share one implementation. The reference files
([nodes](references/node.md), [kernels](references/kernels.md),
[pipeline](references/pipeline.md), [tests](references/tests.md)) hold the
detailed reuse rules for each component.

The in-repo architecture docs are the source of truth for the existing
abstractions: [nodes/README.md](../../../src/plugins/intel_cpu/src/nodes/README.md),
[nodes/executors/README.md](../../../src/plugins/intel_cpu/src/nodes/executors/README.md),
and [nodes/kernels/simd/README.md](../../../src/plugins/intel_cpu/src/nodes/kernels/simd/README.md).

Search the places below. The named abstractions and the rules for using them
are listed once, in the reference for each component.

| Component | Where to look | Rules |
| --- | --- | --- |
| Nodes and executors | Similar nodes, `ExecutorFactory`, implementation lists, `ShapeInferFactory` | [node.md](references/node.md) |
| Kernels | Existing emitters, `nodes/kernels/simd`, shared attention helpers, scratchpad, `CpuParallel` | [kernels.md](references/kernels.md) |
| Transformations | Common passes, pattern predicates, existing CPU pipeline stages | [pipeline.md](references/pipeline.md) |
| Tests | Shared single-layer and subgraph test classes (shared between CPU and GPU where possible), `cpu_test_utils`, `filter_cpu_info`, existing suites a new instance can extend | [tests.md](references/tests.md) |
| Build | Existing `sources.cmake` lists and `cross_compiled_file` entries | [cmake.md](../code-review/references/cmake.md) |

When the PR adds a new abstraction anyway, the PR description should say
which existing component was considered and why it doesn't fit. If it
doesn't, ask.

### Leave tooling-enforced style to tooling

clang-format and clang-tidy (`src/plugins/intel_cpu/src/.clang-tidy`) gate
every PR under `src/plugins/intel_cpu/src/`. Don't report what they catch,
or what the config disables on purpose (its comments say why). They don't
run on `src/plugins/intel_cpu/tests/`, so the style rules in
[tests.md](references/tests.md) apply there. clang-tidy also ignores
`size_t` narrowing and implicit widening, so the overflow checks in
[node.md](references/node.md) still apply.

### Check code comments

Apply this rule to every comment that the PR adds or changes, in all
components (nodes, kernels, passes, tests, CMake).

- **Check.** The comment and the code agree. Read each comment next to the
  code it describes. It must match the current names, conditions, constants,
  types, ports, and execution order, and it must give the real reason for a
  constraint. Flag comments that went stale after an edit, comments copied
  from another node or op, and comments that describe behavior the code
  doesn't have.

The fix is to update or delete the comment so that it matches the code.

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

## Component references

Load the references that match the changed behavior:

| Changed paths or behavior | Reference |
| --- | --- |
| `src/plugins/intel_cpu/src/nodes/*.{h,cpp}`, `nodes_factory.cpp`, `cpu_types.*`, `shape_inference/`, executors (`nodes/executors/`), implementation lists and type mappings | [Nodes and executors](references/node.md) |
| `nodes/kernels/` (JIT, intrinsics, `scaled_attn`, `simd`, `x64`, `aarch64`), emitters, `cross_compiled_file` entries, `cpu_parallel.*`, `dnnl_scratch_pad.h`, memory blocks | [Kernels](references/kernels.md) |
| `src/plugins/intel_cpu/tests/` (functional `custom/`, `shared_tests_instances/`, `unit/`), shared tests used by CPU | [Tests](references/tests.md) |
| `src/plugins/intel_cpu/src/transformations/` (`transformation_pipeline.cpp`, `cpu_opset/`), `graph_optimizer.*`, common passes registered for CPU | [CPU pipeline and graph optimizer](references/pipeline.md), plus [transformations](../code-review/references/transformations.md) and the `ov-write-transformations` / `ov-transformation-tests` skills |
| `CMakeLists.txt`, `sources.cmake` under the CPU plugin | [CMake](../code-review/references/cmake.md), and the build-variant checks in [Kernels](references/kernels.md) |
| Other CPU plugin paths (`plugin.cpp`, `config.cpp`, `compiled_model.cpp`, `infer_request.cpp`, `graph.cpp`, `edge.cpp`, `memory_state.cpp`, `weights_cache.cpp`, `cpu_memory.*`, `transformations/snippets/`) | [Plugins](../code-review/references/plugins.md); no CPU-specific guidance |

The reference files contain two kinds of rules. This narrows the parent
skill's "Mandatory requirements" to rules a reviewer can apply mechanically:

- **Mandatory** rules state a trigger that is visible in the diff, the
  documented exceptions, and one prescribed fix. Verify them from the diff
  and the surrounding code alone (by reading or grepping). A verified
  violation is at least a medium finding: cite the rule, state the
  consequence, and give the prescribed fix. A rule doesn't apply when one of
  its exceptions holds. If the PR documents a justified deviation, treat it
  as a question, not a defect. Existing code that predates a rule is not a
  finding unless the PR changes it.
- **Check** items need judgement or measurement. They are investigative
  prompts. If you find no evidence for them, that doesn't make the code
  defective. Rate a finding from a Check by the `code-review` severity rules,
  from its demonstrated impact.

## CPU priority checklist (summary)

This list is an index, not a rule set. Apply the rules, their markers, and
their exceptions as written in the references:

1. **Query-time contract and precision vs ISA:** [node.md](references/node.md)
   "Query-time support contract" and "Precision negotiation".
2. **Build vs runtime ISA dispatch:** [kernels.md](references/kernels.md)
   "Build-time vs runtime ISA dispatch".
3. **Shape inference, input validation, memory binding:**
   [node.md](references/node.md) "Shape inference", "Input validation at
   execution", and "Node lifecycle and memory binding".
4. **Scratchpad, threading, caches, kernel quality:**
   [kernels.md](references/kernels.md).
5. **Transformations and compressed weights:**
   [pipeline.md](references/pipeline.md).
6. **Tests:** [tests.md](references/tests.md).
7. **Scope.** Unrelated refactors are split out (e.g. a standalone node's
   precision change, `scaled_attn` edits, or changes to a generic node made
   "for" a new kernel). So are changes to shared infrastructure that affect
   all nodes, unless they are justified and tested.
8. **Reuse:** "Check reuse before accepting new code" above.
9. **Performance and accuracy impact:** "Evaluate performance and accuracy
   impact" above.
10. **Comments:** "Check code comments" above.
