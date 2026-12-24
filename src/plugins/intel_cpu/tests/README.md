# CPU plugin functional tests

## Structure of the platform specific tests

Taken CPU plugin specific single layer tests as an example:

``` shell
single_layer_tests/
├── classes # test classes
│   ├── activation.cpp # test class with common parameters
│   ├── activation.h
│   ├── convolution.cpp
│   └── convolution.h
└── instances # test instances
    ├── arm # arch specific instances if any
    │   ├── acl # backend specific instances if any
    │   │   └── actication.cpp 
    │   └── onednn
    │       └── convolution.cpp
    ├── common # common instances across all the architecture
    │   ├── activation.cpp
    │   └── onednn
    │       └── convolution.cpp
    ├── _some_new_arch
    │   ├── activation.cpp
    │   └── convolution.cpp
    └── x64 # arch specific instances if any
        ├── activation.cpp # native instances for the arch (no backend involved)
        ├── onednn # backend specific instances if any
        │   └── convolution.cpp
        └── _some_new_backend
            └── convolution.cpp
```

## Which tests run in CI

The CPU functional test job (`.github/workflows/job_cpu_functional_tests.yml`)
always runs with `--gtest_filter=*smoke*`: its expression
`inputs.scope == 'nightly' && '' || '--gtest_filter=*smoke*'` also gives the smoke
filter for the `nightly` scope, because an empty string is false in a GitHub
Actions expression. A test suite whose full name does not contain `smoke` is
therefore not run by this job. Name suites that should run in CI with the
`smoke_` prefix.

## Inference precision in functional tests

`core_configuration()`
([core_config.cpp](functional/shared_tests_instances/core_config.cpp)) is
called from `SubgraphBaseTest::compile_model()`. It sets
`ov::hint::inference_precision` to f32 unless the test sets the inference
precision itself (or uses the accuracy execution mode). It also converts bf16 and
f16 to f32 in the reference model, except when the test's inference precision is
`dynamic`, or when the test sets no inference precision and uses the accuracy
mode. With the accuracy mode and an explicit bf16 or f16 precision, the
conversion still happens. Giving a test model an f16 element type therefore
does not make the plugin infer in f16: with the f32 hint the plugin converts it to f32.
A bf16 element type stays in bf16 on hosts with `avx512_core` or AVX2_VNNI_2 and is
converted to f32 only on other hosts, so derive the expected precision with
`deduce_expected_precision()`. To test bf16 or f16 inference of an f32 model, set
`ov::hint::inference_precision` in the test configuration, for example
`cpu_bf16_plugin_config` in [cpu_test_utils.hpp](functional/utils/cpu_test_utils.hpp).

## Writing tests

For transformation unit tests, follow
[writing_tests.md](../../../common/transformations/docs/writing_tests.md).

### Structure

- Test a CPU fusion that produces an internal op through the standard-op subgraph, not
  through the internal op built directly. This exercises the real fusion, and the TEMPLATE
  plugin can compute the reference. Assert that the fused node was created
  (`CheckNumberOfNodesWithType` from the shared `ov_subgraph.hpp`, or
  `ov::exec_model_info::LAYER_TYPE`). Build the internal op directly only when no fusion
  produces it (ops created by a frontend or GenAI, such as PagedAttention). Then the
  reference is either an op that TEMPLATE can evaluate (`src/plugins/template/backend/ops/`)
  or an explicit `functionRefs` built from standard ops.
- Don't run the fusion manually in `SetUp`, and don't add markup that forces a pattern
  (`keep_const_precision`, a hand-placed `mark_as_decompression`). If the plugin doesn't
  fuse the pattern by itself on a configuration where the fusion is registered and its
  callback accepts the node, the pipeline has a defect. Some fusions are registered only
  for particular hosts and precisions: `MLPFusion` and `QKVProjFusion` need
  `avx512_core_amx` with the bf16 hint, or `avx512_core_amx_fp16` with the f16 hint.
  `QKVProjFusion` also declines unless the threads per stream are at least 3 and close to a
  multiple of 3 (for example 4 or 8 threads are rejected), so a test that pins
  `ov::inference_num_threads` can see the unfused graph. Metadata that frontends or model
  preparation normally supply is fine when the test reproduces that input contract; for
  example, `CompressFloatConstants` creates the decompression marks.
- A new entry in `shared_tests_instances/skip_tests_config.cpp` that skips a failing test
  has a ticket or a TODO. A permanent entry for a configuration the plugin doesn't support
  (for example dynamic rank) says so in a comment. Keep skip regexes narrow so that they
  don't disable the new suite.
- Cover kernels and executors with functional or single-layer tests, and add kernel unit
  tests only for what those can't reach.

### Precision

- Build the model like a real IR: f32 Parameters, and f32 or f16/bf16-compressed
  weights (a constant plus a decompression `Convert`), with the compute precision coming
  from the hint.
- Filter bf16/f16 configurations by the requirements of the implementation under test and
  by the applicable ISA caps (`filterCPUInfo*`). `ov::with_cpu_x86_bfloat16()` fits only
  kernels that need native AVX512_BF16; used as a general filter it skips the conversion
  paths on plain AVX-512 and AVX2_VNNI_2.
- Justify loosened `abs_threshold` and `rel_threshold` values and scope them per precision,
  so that they don't hide an accuracy bug.
- For compressed weights, assert that the fused node's weight inputs keep the exact
  compressed type. Test f16/bf16-compressed weights with each hint (f16 weights with a bf16
  hint, bf16 weights with an f16 or f32 hint), because the decompression `Convert` then
  targets a different type than the stored weights.
- Don't use `GTEST_SKIP` to hide a failure that can happen, such as a configuration that
  `isSupportedOperation` accepts but `compile_model` rejects.

### Shapes and variants

- Cover sizes that don't align to the SIMD width.
- In dynamic-shape suites, change the shape between inferences across tile and bucket
  boundaries, and run again after `release_memory()` where memory reuse matters.
- Add negative tests for invalid metadata that the node validates (page tables,
  `subsequence_begins`, rejected group sizes), and NaN, Inf, and tiny-range tests for
  kernels that are sensitive to them.
- Make input data (`InputGenerateData` ranges, custom `generate_inputs`) match the valid
  domain of the op, reach the edge regions, and be deterministic, with no unseeded random
  sources.

### Cost and hygiene

- Estimate the runtime of each new suite (instances times reference MACs). Drop redundant
  axes and use the smallest shapes that still cover the code.
- Pin the thread count with `ov::inference_num_threads` in cases where the code depends on
  the number of threads.
- Remove debug artifacts (`ov::serialize(...)` to the current directory).

