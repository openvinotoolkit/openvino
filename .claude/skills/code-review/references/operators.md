# Operator Review

Apply to new or changed public Core ops (`src/core/include/openvino/op/`) and internal ops
(`src/core/dev_api/openvino/op/`, `src/common/transformations/include/ov_ops/`), including their shape inference,
reference implementations, and tests.

## Op definition / API

- For a public Core op, require clear justification and a real model/framework example showing why the op is needed.
- For an internal op, require clear implementation-level justification, typically a measurable performance or memory
  optimization. Ideally include a real model example demonstrating the pattern and benefit.
- Check whether the operation can be decomposed into existing OpenVINO ops. Prefer decomposition for initial
  enablement when it preserves semantics. Introduce a dedicated op or fusion when decomposition is insufficient or not
  performant enough.
- Do not introduce attributes for dimensions that can be derived from input shapes.
- Do not expose output shape as an attribute when it can be inferred. Explicit target shape is appropriate when it is
  part of the op semantics, for example `Reshape`.
- If output type is not derived from the input type, expose it explicitly in the op API.
- Ops returning indices, positions, or counts should support `i32` and `i64` when applicable.
- Normalize negative axes against the input rank using the existing helpers (`openvino/core/validation_util.hpp`) and
  reject out-of-range axes.
- Do not force unrelated inputs to share one element type (for example, via `element::Type::merge` across all
  floating-point inputs) unless the op semantics require it. Check the real execution precisions: caches or weights
  may be `f16`/`bf16`/quantized while activations are `f32`. Constrain only inputs that must match and use separate type
  placeholders in the spec.

## Registration and class structure

- Register a new public op only in the latest opset (`opsetX_tbl.hpp`), using the matching `ov::op::vX` namespace.
  Do not edit older opset tables or existing registrations. Internal ops (`ov::op::internal`) are not registered in
  opsets.
- Check that `ops.hpp`, `ops_decl.hpp`, and the op count in `src/core/tests/opset.cpp` are updated consistently.
- `visit_attributes` must visit every attribute; cover it with visitor tests in `src/core/tests/visitors/op/`.
- `clone_with_new_inputs` must call `check_new_args_count` and preserve all attribute values.
- Every method in the related op `.cpp` file starts with a conditional compilation scope:
  `OV_OP_SCOPE(<version>_<OpName>_<method>)` for ops in `src/core`,
  `INTERNAL_OP_SCOPE(internal_<OpName>_<method>)` for `ov_ops`.
- A new public op needs a specification `.rst` file under
  `docs/articles_en/documentation/openvino-ir-format/operation-sets/operation-specs/`; internal op specifications go
  under `operation-specs/internal/`.

## Reference / Core implementation

- By default, do not implement `evaluate` / `has_evaluate` in the op class, to keep the core binary small; implement
  `evaluate` in the Template plugin (`src/plugins/template/backend/ops/`) instead. Add them to the op class only if the
  op is on the constant-folding path (for example, shape-related ops with constant inputs); then `has_evaluate` must
  return `true` only for element types handled by `evaluate`.
- A Template plugin `evaluate` must be registered in `src/plugins/template/backend/ops/ops_evaluates.hpp` and
  `src/plugins/template/backend/opset_int_tbl.hpp`.
- `evaluate` (in the op class or the Template plugin) must compute output shapes by calling the shared `shape_infer()`
  on the actual input tensor shapes, even when the logic is simple. Shapes may be dynamic at op creation, so do not
  reuse the op's output `PartialShape` or duplicate shape logic.
- Reference implementation should follow the op specification.
- Keep reference code simple and correctness-oriented.
- Use `NODE_VALIDATION_CHECK` for Core op contract and input validation.
- Use `OPENVINO_ASSERT` for internal invariants and programming assumptions, not user-facing op validation.
- Check signed to unsigned conversions, especially before `size_t`.
- Check narrowing conversions, especially `i64` to `i32`.
- Check intermediate arithmetic for overflow before casts.
- Cover zero and empty inputs, as well as min, max, and boundary values.
- For `i64` outputs safely representable as `i32`, check whether the op should be handled by `ConvertPrecision`
  (`src/common/transformations/include/transformations/convert_precision.hpp`) rather than restricting the public
  op API.
- Prefer independently calculated expected values in reference tests.
- Reference test input values and shapes must be representative: not trivially small and not unnecessarily large.
- Reference tests cover supported element types.
- A reference implementation is not mandatory in the same PR as the op definition; do not report its absence as a
  defect unless the op is on the constant-folding path.

## Shape inference

- Prefer a shared `shape_infer()` in `src/core/shape_inference/include/` rather than implementing shape logic directly
  in `validate_and_infer_types()`.
- Call `shape_infer()` from `validate_and_infer_types()` and reuse the same shape-inference logic where needed.
- Validate the number of input shapes before accessing `input_shapes[i]`.
- Use `NODE_SHAPE_INFER_CHECK` for shape-related validation inside `shape_infer()`.
- Read constant inputs in `shape_infer()` through `get_input_const_data_as` / `get_input_const_data_as_shape` with a
  tensor accessor (`make_tensor_accessor`), not by casting the input to `Constant`, so plugins can reuse it with
  runtime data.
- Preserve dynamic and partially dynamic dimensions.
- Preserve interval bounds and symbols where possible.
- For ops used in shape subgraphs (shapes, axes, indices), check `evaluate_lower`, `evaluate_upper`, and
  `evaluate_symbol` where bounds and symbols should propagate.
- Do not call `get_shape()` unless the `PartialShape` is fully static. It will throw otherwise.
- Check `rank().is_static()` before indexing dimensions or making rank-dependent assumptions.
- Do not call `Dimension::get_length()` unless the dimension is static.
- Do not calculate the number of elements when the rank or required dimensions are dynamic.
- Put shape-dependent validation in shared `shape_infer()` where possible.
- Cover static, partially dynamic, fully dynamic, and invalid cases in `type_prop` tests (`src/core/tests/type_prop/`).
- `type_prop` tests should use the common `TypePropOpTest<Op>` fixture and its `make_op()`
  (`common_test_utils/type_prop.hpp`) instead of plain `TEST`.

## Compatibility / regression

- Any change to an existing op should preserve backward compatibility unless the change explicitly requires a new op
  version.
- Add regression coverage for the exact scope being changed.
- For op contract, shape, and type propagation changes, cover the change in `type_prop` tests
  (`src/core/tests/type_prop/`).
- For reference implementation changes, cover the change in reference or Template tests
  (`src/plugins/template/tests/functional/op_reference/`); these tests should use the common infrastructure (`CommonReferenceTest`).
- For execution and op implementation changes, add corresponding functional tests and ensure compatibility with plugins.
- For a new public op, require conformance coverage in
  `src/tests/functional/plugin/conformance/test_runner/op_conformance_runner/src/op_impl_check/single_op_graph.cpp`.
- A bug fix should include a regression test reproducing the previously failing case.
- If the change targets or fixes a specific model, confirm in the PR description that an end-to-end model test was
  performed, including the relevant model/configuration and device/precision where applicable.
