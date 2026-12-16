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
conversion still happens. Giving a test model a bf16 or f16 element
type therefore does not make the plugin infer in that precision. To test bf16 or
f16 inference, set `ov::hint::inference_precision` in the test configuration, for
example `cpu_bf16_plugin_config` in
[cpu_test_utils.hpp](functional/utils/cpu_test_utils.hpp).
