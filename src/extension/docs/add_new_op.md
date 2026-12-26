# Adding a new operation

1. **Register** the op in [../ops.yaml](../ops.yaml): `type`, `ve`, `base`,
   `min_ov`, `devices`, file paths, tests.
2. **Spec**: `docs/ops/<op>.md` (inputs, outputs, attributes, shape rules,
   devices).
3. **Op class**: `include/openvino/extension/dev/ops/ve<N>/<op>.hpp` and
   `src/ops/ve<N>/<op>.cpp`; `OPENVINO_OP("<Type>", "ve<N>")`, derive
   **directly** from `ov::op::Op` (never from a built-in op such as `Relu` or
   `MatMul`: `check_op_completeness.py` rejects it and the GPU plugin throws
   "derives from built-in operation" for such an op with a provider),
   implement `visit_attributes` for **all** attributes.
4. **Entry**: add `std::make_shared<ov::OpExtension<...>>()` to
   `src/extension_entry.cpp`.
5. **Tests**: public op tests (IR round trip through `ov::Core::read_model` and
   creation by name through `create_op` of `tests/test_attributes_helper.hpp`) in `tests/test_public_op.cpp`. Functional
   tests use the OpenVINO API only; tests that need the op class belong to
   `ov_runtime_extension_unit_tests`.
6. **GPU provider** (`src/gpu/ve1/providers/<op>_provider.{hpp,cpp}`):
   - the provider declares no id: the only registry key is the
     `ov::DiscreteTypeInfo` passed to `register_provider`, and the plugin
     derives `"<Type>@ve<N>"` from it for `NodeView::provider_id` (diagnostics,
     exported compiled models);
   - `content_hash()` = `kernels::sources_hash` + generated
     `kernels::<kernel>_hash` (provider logic + kernel source; add every
     further kernel hash);
   - attributes need no provider code: the plugin reads them with
     `ov::read_attributes` through the op's `visit_attributes` and hands them to
     the provider in `NodeView::attrs`, with the canonical types listed in
     `openvino/runtime/extension/op_attributes.hpp` (e.g. `float` becomes
     `double`);
   - keep geometry / dispatch math in pure functions testable without GPU;
   - bind it in `GpuRuntimeKernelExtension::bind()` of
     `src/gpu/binder/gpu_runtime_kernel_extension.cpp` with
     `registry.register_provider(<Type>::get_type_info_static(),
     std::make_shared<<Type>Provider>(), error)`.
7. **Kernels**: `src/gpu/ve1/kernels/ocl/...` (found by the glob in
   `CMakeLists.txt`; sources and headers are globbed too, no list to edit). Name
   the kernel `KERNEL_NAME`. A kernel source is self-contained (a quoted
   `#include` fails the build); only OpenCL C is supported.
8. **GPU tests**: provider logic test + GPU vs reference test (static, dynamic,
   cache round trip with `ov::loaded_from_cache == true`).
   **Dynamic shapes**: for a node with a dynamic dimension the plugin builds
   the stages of `make_stages()` once and reuses them for every later shape, so
   kernel sources, JIT defines, build options and argument lists must not depend
   on a dynamic dimension. Pass such an extent as a runtime scalar from
   `dispatch()` and read it with `TensorDesc::static_dim()` where it must be
   known (it throws instead of yielding 0 for a `-1`); a provider that cannot
   work shape-agnostically must return `false` from `validate()` for that view.
9. Run `tools/check_op_completeness.py` and `tools/check_purity.py --all`, or
   `ctest -L OV_EXT` in the build directory (also runs the `sources_hash`
   coverage test).
