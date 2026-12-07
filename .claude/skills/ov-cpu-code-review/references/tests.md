# CPU Plugin Tests Review

Applies to `src/plugins/intel_cpu/tests/` (`functional/custom/`,
`functional/shared_tests_instances/`, `unit/`) and to shared tests that CPU
instantiates. For new ops,
[add-cpu-op step 4](../../../../.github/agents-prototype/skills/add-cpu-op/step4-testing.md)
is an informational prototype checklist. Where it conflicts with this file
(bf16 testing, namespaces, file placement), this file takes precedence. Don't
report deviations from it as mandatory findings.
For transformation unit tests, apply the `ov-transformation-tests` skill and
`src/common/transformations/docs/writing_tests.md`.

## Test structure

- **Check.** When a CPU fusion produces an internal op from standard
  ops, test it through that subgraph, not by building the internal op
  directly. This exercises the real fusion, and the TEMPLATE plugin can
  compute the reference from standard ops. Assert that the fused node was
  created (`CheckNumberOfNodesWithType` from `ov_subgraph.hpp`, or
  `ov::exec_model_info::LAYER_TYPE`).
  Build the internal op directly only when no fusion produces it, for example
  ops created by a frontend or GenAI (PagedAttention). Then the reference
  must be either an op that TEMPLATE can evaluate
  (`src/plugins/template/backend/ops/`) or an explicit `functionRefs` built
  from standard ops.
- **Mandatory.** Don't run the fusion manually in `SetUp`, and don't add
  markup in the test to force a pattern (`keep_const_precision`,
  `mark_as_decompression`, or similar rt_info). If the plugin
  doesn't fuse the pattern by itself, the pipeline has a defect (wrong pass
  placement, or earlier passes rewriting the pattern).
- **Mandatory.** Precommit CI runs CPU functional tests with
  `--gtest_filter=*smoke*`, so a functional suite runs in precommit only if
  its full name contains `smoke` (use the `smoke_` prefix). Suites without it
  (e.g. `nightly_`) run only in nightly or manually dispatched runs. If that
  is intentional, the PR must say why. Unit tests (`ov_cpu_unit_tests`) run
  unfiltered.
- **Mandatory.** When the diff adds an entry to
  `shared_tests_instances/skip_tests_config.cpp` that skips a failing test,
  the entry needs a ticket or TODO comment. Exception: permanent entries for
  configurations the CPU plugin doesn't support (e.g. dynamic rank), whose
  comment states that. Fix: add the ticket.
- **Check.** Skip regexes are narrow, and no existing or new regex silently
  disables the new suite.
- **Check.** The PR doesn't delete an existing regression test to get the
  PR green, unless the feature it tests was removed. Rename or fix it
  instead. If it failed, ask the author to explain the failure.
- **Check.** Prefer kernel and executor coverage through functional or
  single-layer tests. Add kernel unit tests only for what a functional test
  can't reach. Don't add exhaustive conversion tests (e.g. all 65536 bf16
  encodings) for platforms where the CPU plugin never selects that
  precision.
- **Check.** Tests that CPU and GPU could share should go in the shared
  test classes.
- **Check.** Make the config a test parameter instead of branching inside
  the test body.
- **Check.** New test files use the concise nested form
  `namespace ov::test {`. Don't reformat existing files in unrelated PRs.
- **Check.** Place tests by architecture. Portable cases go in `common/`
  folders (`custom/single_layer_tests/instances/common`,
  `custom/subgraph_tests/src/common`). ISA-specific cases go in `x64/`,
  `arm/`, or `riscv64/`. Placement alone isn't enough for ARM: custom
  functional tests are disabled on ARM except for files listed in the
  matching `TMP_LIST_OF_COMMON_*` / `TMP_LIST_OF_*` lists in
  `src/plugins/intel_cpu/tests/functional/sources.cmake`. On ARM, those
  directories are also excluded from the source-listing check, so an
  unlisted file is skipped silently.

## Precision coverage

- **Mandatory.** When the diff adds a CPU test or a CPU instantiation of
  a shared test with a bf16/f16 parameter or suite name (i.e. it claims to
  cover the bf16/f16 path of a node), exercise that path through
  `hint::inference_precision` in the test `configuration` (e.g.
  `cpu_bf16_plugin_config` from `cpu_test_utils.hpp`). Building a bf16/f16
  model without the hint doesn't count. Exception: tests of ops whose
  subject is the element type itself (e.g. Convert), which need bf16 model
  tensors. Fix: set the hint from the precision parameter, or drop the
  bf16/f16 instances.
  `core_configuration` (`shared_tests_instances/core_config.cpp`) runs for
  every CPU functional test that derives from `SubgraphBaseTest`, `custom/`
  tests included. It forces `inference_precision=f32` unless the test sets
  the hint or uses `execution_mode=ACCURACY`. So a test that only builds a
  bf16 model doesn't cover the production bf16 path.
- **Check.** Build the model as a real IR looks: f32 Parameters, and f32
  or f16/bf16-compressed weights (f16/bf16 constant plus a decompression
  `Convert`). The plugin picks the compute precision from the hint. A
  bf16/f16 model plus the hint tests a less common input form (fully f16
  IRs exist, e.g. fp16 ONNX models) and misses the f32↔bf16/f16 conversion
  at the graph boundary.
- **Check.** Filter bf16/f16 configs by the requirements of the
  implementation under test and by the applicable ISA caps
  (`filterCPUInfo*`). `ov::with_cpu_x86_bfloat16()` fits only kernels that
  need native AVX512_BF16. As a general bf16 filter it skips the
  software-conversion paths on plain AVX-512 and AVX2_VNNI_2 (see "Which
  precisions the plugin selects" in [node.md](node.md)).
- **Check.** By default, `core_configuration` converts bf16/f16 to f32 in
  the reference model (`convert_precisions`). If a test builds bf16/f16
  tensors and disables that, uses `ACCURACY` mode, or provides its own
  reference, check that the reference evaluates them. Otherwise the
  reference throws and the CPU result is never checked.
- **Check.** Loosened `abs_threshold` / `rel_threshold` values need a
  justification, should be scoped per precision (bf16/f16 vs f32), and must
  not hide a real accuracy bug.
- **Check.** For compressed weights, assert that the fused node's weight
  inputs keep the exact compressed type.
- **Check.** When weights can be f16/bf16-compressed, test them with each
  hint (e.g. f16 weights with a bf16 hint, bf16 weights with an f16 or f32
  hint), since the decompression `Convert` then targets a different type
  than the stored weights.
- **Check.** `GTEST_SKIP` must not hide a reachable failure, such as a
  configuration that `isSupportedOperation` accepts but `compile_model`
  rejects.

## Shapes and variants

- **Check.** Cover these shape cases:
  - uneven and odd sizes that don't align to SIMD width (e.g. a sequence
    length of 39, head sizes 3, 7, 17);
  - unequal head counts or dims where the op allows them (`K != V`,
    `qk_heads != v_heads`), or a negative test if it doesn't;
  - batch > 1;
  - lengths that stress the parallel split.
- **Check.** Dynamic-shape suites include a shape change between inferences
  that crosses tile and bucket boundaries, and a run after
  `release_memory()` where memory reuse matters.
- **Check.** Code paths that are gated only by host ISA (e.g. a fallback that
  runs only without AVX-512) need a test hook, or an explicit statement that
  they aren't covered on AVX-512 CI.
- **Check.** Add negative tests for invalid metadata (page tables,
  `subsequence_begins`, rejected group sizes) that the node validates.
- **Check.** Kernels with NaN/Inf-sensitive logic have NaN, Inf, and
  tiny-range tests.
- **Check.** Input data (`InputGenerateData` ranges, custom
  `generate_inputs`) matches the op's valid domain, reaches the edge regions,
  and is deterministic (no unseeded random sources), so failures reproduce.
- **Check.** Changes to node state, weights, or properties extend the
  export/import and model cache tests (`custom/behavior/`,
  `shared_tests_instances/behavior/`).
- **Check.** A suite that compiles one model per run shouldn't multiply runs
  over parameters that don't affect the outcome. Give a narrow check its own
  instantiation with only the relevant parameters.

## Test cost

- **Check.** Estimate the runtime of each new suite (instances × reference
  MACs). Drop redundant axes, such as modes that the fusion never emits,
  options that are always false, or configs that have no effect for a group
  size. Shrink shapes to the minimum that still hits each tile and bucket.
- **Check.** Machine-dependent cases (e.g. ones that hit a tile clamp only
  at 45–49 threads per stream) must pin the thread count through
  `ov::inference_num_threads`, or be removed. Comments must match what the
  test actually pins.

## Hygiene

- **Mandatory.** Remove debug artifacts from tests: `ov::serialize(...)` to
  the CWD. Remove parameters that are created but never connected to the
  model.
- **Check.** Helpers use the parameters passed to them instead of re-reading
  globals or fixture fields.
