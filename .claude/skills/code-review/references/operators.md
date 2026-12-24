# Operators Review

Apply to new or changed public Core ops (`src/core/include/openvino/op/`) and internal ops
(`src/core/dev_api/openvino/op/`, `src/common/transformations/include/ov_ops/`), including their shape inference,
reference implementations, and tests. For general C++ checks (conversions, narrowing, overflow) follow the [C++ conventions](../../../../docs/dev/coding_style.md#c-conventions).

## Specification

- A new public op must have a specification `.rst` file under
  `docs/articles_en/documentation/openvino-ir-format/operation-sets/operation-specs/` and relevant category; for internal op specifications
  the directory is `operation-specs/internal/`. Verify that a new op does not duplicate an existing one under a
  different name.
- For a change to an existing op, compare the new behavior with the current specification first; if they differ,
  require a the op specification `.rst` file update or a new op version for breaking changes.
- The specification follows the structure of existing ones: **Versioned name**, **Category**, **Short description**,
  **Detailed description**, **Attributes**, **Inputs**, **Outputs**, **Types**, and **Examples**.
- The detailed description defines the semantics precisely enough to reimplement the op (formula or pseudocode),
  including output shape rules.
- Each attribute lists **Description**, **Range of values**, **Type**, **Default value** (when optional), and
  **Required**.
- Each input and output lists its index, name, type placeholder, shape, and whether it is required or optional.
- Inputs whose element types may differ should use separate type placeholders in the specification.
- The spec must define behavior for every edge case, for example `min == max` or empty inputs if applicable.
- Examples are IR XML snippets consistent with the described shape rules.
- The `operation-specs.rst` toctree and the opset page
  ([available-opsets](../../../../docs/articles_en/documentation/openvino-ir-format/operation-sets/available-opsets/))
  are expected to be updated when the opset is finalized, not within the same PR.
  Including internal op specifications in the toctree is not mandatory.
- If the specification changes are not part of the implementation change PR, request including them or a link to the separate PR with the
  specification.

## Op definition / API

- For a public Core op, require clear justification and a real model/framework example showing why the op is needed.
- For an internal op, require clear implementation-level justification, typically a measurable performance or memory
  optimization. Ideally include a real model example demonstrating the pattern and benefit.
- Check whether the operation can be decomposed into existing OpenVINO ops. Decomposition is preferred for initial
  enablement when it preserves semantics. A dedicated op or fusion is justified when decomposition is insufficient or
  not performant enough.
- Attributes must not be introduced for dimensions that can be derived from input shapes.
- Output shape must not be exposed as an attribute when it can be inferred. Explicit target shape is appropriate when
  it is part of the op semantics, for example `Reshape`.
- If output type is neither fixed by the op specification nor derived from the input types, it must be exposed
  explicitly in the op API.
- Ops returning indices, positions, or counts should support `i32` and `i64` when applicable.
- Negative axes must be normalized against the corresponding shape rank using the existing helpers
  (`openvino/core/validation_util.hpp`), and out-of-range axes must be rejected.
- Unrelated inputs must not be forced to share one element type (for example, via `element::Type::merge` across all
  floating-point inputs) unless the op semantics require it. Check the real execution precisions: caches or weights
  may be `f16`/`bf16`/quantized while activations are `f32`. Only inputs that must match should be constrained, with
  separate type placeholders in the spec.
- For ops that provide counts or sums check that the accumulator can hold the result within the expected range.

## Registration and class structure

- A new public op must be registered only in the latest opset (`opsetX_tbl.hpp`), using the matching `ov::op::vX`
  namespace. Older opset tables and existing registrations must not be edited. Internal ops (`ov::op::internal`) are
  not registered in opsets.
- Check that `ops.hpp` and `ops_decl.hpp` are updated consistently.
- `visit_attributes` must visit every attribute; check that it is covered by visitor tests in
  `src/core/tests/visitors/op/`.
- `clone_with_new_inputs` must call `check_new_args_count` and preserve all attribute values.
- Every method in the related op `.cpp` file must start with a conditional compilation scope:
  `OV_OP_SCOPE(<version>_<OpName>_<method>)` for ops in `src/core`,
  `INTERNAL_OP_SCOPE(internal_<OpName>_<method>)` for `ov_ops`.

## Reference / Core implementation

- By default, `evaluate` / `has_evaluate` must not be implemented in the op class, to keep the core binary small;
  `evaluate` belongs in the Template plugin (`src/plugins/template/backend/ops/`) instead. They are allowed to be
  added to the op class only if the op is on the constant-folding path (for example, shape-related ops with constant
  inputs); then `has_evaluate` must return `true` only for element types handled by `evaluate`.
- A Template plugin `evaluate` must be registered in `src/plugins/template/backend/ops/ops_evaluates.hpp` and
  `src/plugins/template/backend/opset_int_tbl.hpp`.
- `evaluate` (in the op class or the Template plugin) must compute output shapes by calling the shared `shape_infer()`
  on the actual input tensor shapes, even when the logic is simple. Shapes may be dynamic at op creation, so the op's
  output `PartialShape` must not be reused and shape logic must not be duplicated. For data-dependent output sizes
  (for example, `Unique`), the actual sizes may be determined during execution.
- Reference implementation should follow the op specification and match the existing plugin implementations of the op.
- Reference code should be correctness-oriented, not overcomplicated.
- Core op contract and input validation must use `NODE_VALIDATION_CHECK`.
- Check that zero and empty inputs, as well as min, max, and boundary values, are handled and covered by tests.
- For `i64` outputs safely representable as `i32`, check whether the op should be handled by `ConvertPrecision`
  (`src/common/transformations/include/transformations/convert_precision.hpp`) rather than restricting the public
  op API.
- Reference tests should use independently calculated expected values.
- Reference test input values and shapes must be representative: not trivially small and not unnecessarily large.
- Check that reference tests cover relevant supported element types.
- A reference implementation is not mandatory in the same PR as the op definition;
  do not report its absence as a defect unless the op is on the constant-folding path.

## Shape inference

- Shape logic and shape-dependent validation should be implemented in a shared `shape_infer()` in
  `src/core/shape_inference/include/` rather than implemented directly in `validate_and_infer_types()`.
- `validate_and_infer_types()` must call `shape_infer()`; the same shape-inference logic should be reused where needed.
- The number of input shapes must be validated before accessing `input_shapes[i]`.
- Shape-related validation inside `shape_infer()` must use `NODE_SHAPE_INFER_CHECK`.
- Constant inputs in `shape_infer()` must be read through `get_input_const_data_as` / `get_input_const_data_as_shape`
  with a tensor accessor (`make_tensor_accessor`), not by casting the input to `Constant`, so plugins can reuse it with
  runtime data.
- Dynamic and partially dynamic dimensions must be preserved.
- Interval bounds and symbols should be preserved where possible.
- For ops used in shape subgraphs (shapes, axes, indices), check `evaluate_lower`, `evaluate_upper`, and
  `evaluate_symbol` where bounds and symbols should propagate.
- `get_shape()` must not be called unless the `PartialShape` is fully static. It will throw otherwise.
- `rank().is_static()` must be checked before indexing dimensions or making rank-dependent assumptions.
- `Dimension::get_length()` must not be called unless the dimension is static.
- The number of elements must not be calculated when the rank or required dimensions are dynamic.
- Check that `type_prop` tests (`src/core/tests/type_prop/`) cover static, partially dynamic, fully dynamic, and
  invalid cases.
- `type_prop` tests should use the common `TypePropOpTest<Op>` fixture and its `make_op()`
  (`common_test_utils/type_prop.hpp`) instead of plain `TEST`.

## Compatibility / regression

- A change to an existing op must preserve backward compatibility unless it is a proven bug fix that aligns the op with
  its specification; any other semantic change requires a new op version. General compatibility of public op API
  changes is reviewed according to the [Public API review skill](../../ov-public-api-review/SKILL.md).
- Check that attributes, defaults, supported types, ranges and errors in the spec match `validate_and_infer_types()`, `shape_infer()` and the reference.
- For op contract, shape, and type propagation changes, check that the change is covered in `type_prop` tests
  (`src/core/tests/type_prop/`).
- For reference implementation changes, check that the change is covered in reference or Template tests
  (`src/plugins/template/tests/functional/op_reference/`); these tests should use the common infrastructure
  (`CommonReferenceTest`).
- For execution and op implementation changes, check that corresponding functional tests are added and ensure
  compatibility with plugins.
- For a new public op, require conformance coverage in
  `src/tests/functional/plugin/conformance/test_runner/op_conformance_runner/src/op_impl_check/single_op_graph.cpp`.
- If the change targets or fixes a specific model, confirm in the PR description that an end-to-end model test was
  performed, including the relevant model/configuration and device/precision where applicable.
