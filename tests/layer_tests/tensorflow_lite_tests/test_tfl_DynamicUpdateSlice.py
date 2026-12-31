# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os

import numpy as np
import pytest
from tensorflow.lite.python import schema_py_generated as schema_fb
from tensorflow.lite.tools import flatbuffer_utils as fb_utils

import openvino as ov

_TENSOR_TYPES = {
    np.float32: schema_fb.TensorType.FLOAT32,
    np.float16: schema_fb.TensorType.FLOAT16,
    np.int32: schema_fb.TensorType.INT32,
    np.int64: schema_fb.TensorType.INT64,
    np.int8: schema_fb.TensorType.INT8,
    np.bool_: schema_fb.TensorType.BOOL,
}

test_params = [
    # operand shape, update shape, start indices
    {'shape': [10], 'update_shape': [4], 'start': [3]},
    {'shape': [5, 6], 'update_shape': [2, 3], 'start': [1, 2]},
    {'shape': [3, 4, 5], 'update_shape': [1, 2, 5], 'start': [2, 1, 0]},
    # Update spanning all axes but one (size 1 there), written at a runtime position
    {'shape': [1, 4, 64, 16], 'update_shape': [1, 4, 1, 16], 'start': [0, 0, 37, 0]},
    {'shape': [2, 3, 4, 5, 6], 'update_shape': [1, 2, 2, 3, 6], 'start': [1, 0, 2, 1, 0]},
    # Out-of-range starts are clamped so the update window stays inside the operand
    {'shape': [5, 6], 'update_shape': [2, 3], 'start': [-3, -1]},
    {'shape': [5, 6], 'update_shape': [2, 3], 'start': [9, 100]},
    {'shape': [3, 4], 'update_shape': [3, 4], 'start': [1, 1]},
]


def build_dynamic_update_slice_model(shape, update_shape, start, dtype, index_dtype, const_start,
                                     update_signature=None, quantization=None):
    """Build a TFLite model with a single DYNAMIC_UPDATE_SLICE op.

    Inputs: operand, update and (unless const_start) the start indices.
    quantization: optional parameters per tensor name (b"Operand", b"Update", b"DynamicUpdateSlice"): either
    (scale, zero_point) for per-tensor or (scales, zero_points, axis) for per-channel quantization.
    """
    start = np.asarray(start, dtype=index_dtype)
    model = schema_fb.ModelT()
    model.version = 3
    model.description = "DYNAMIC_UPDATE_SLICE test model"

    model.buffers = [schema_fb.BufferT() for _ in range(5)]
    if const_start:
        model.buffers[3].data = list(start.tobytes())

    opcode = schema_fb.OperatorCodeT()
    opcode.builtinCode = schema_fb.BuiltinOperator.DYNAMIC_UPDATE_SLICE
    opcode.deprecatedBuiltinCode = schema_fb.BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES
    opcode.version = 1
    model.operatorCodes = [opcode]

    def make_tensor(name, tensor_shape, tensor_dtype, buffer, signature=None):
        tensor = schema_fb.TensorT()
        tensor.shape = list(tensor_shape)
        if signature is not None:
            tensor.shapeSignature = list(signature)
        tensor.type = _TENSOR_TYPES[tensor_dtype]
        tensor.buffer = buffer
        tensor.name = name
        if quantization and name in quantization:
            scale, zero_point, *axis = quantization[name]
            tensor.quantization = schema_fb.QuantizationParametersT()
            tensor.quantization.scale = [float(v) for v in np.atleast_1d(scale)]
            tensor.quantization.zeroPoint = [int(v) for v in np.atleast_1d(zero_point)]
            tensor.quantization.quantizedDimension = axis[0] if axis else 0
        return tensor

    op = schema_fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0, 1, 2]
    op.outputs = [3]

    subgraph = schema_fb.SubGraphT()
    subgraph.tensors = [
        make_tensor(b"Operand", shape, dtype, 1),
        make_tensor(b"Update", update_shape, dtype, 2, update_signature),
        make_tensor(b"StartIndices", [len(start)], index_dtype, 3),
        make_tensor(b"DynamicUpdateSlice", shape, dtype, 4),
    ]
    subgraph.inputs = [0, 1] if const_start else [0, 1, 2]
    subgraph.outputs = [3]
    subgraph.operators = [op]
    subgraph.name = b"main"
    model.subgraphs = [subgraph]
    return model


def dynamic_update_slice_reference(operand, update, start):
    """NumPy port of the TFLite kernel, including start index clamping."""
    max_start = np.array(operand.shape) - np.array(update.shape)
    start = np.minimum(np.maximum(np.asarray(start, dtype=np.int64), 0), max_start)
    result = operand.copy()
    result[tuple(slice(s, s + n) for s, n in zip(start, update.shape))] = update
    return result


def _random(rng, shape, dtype):
    if dtype == np.bool_:
        return rng.random(shape) < 0.5
    if np.issubdtype(dtype, np.integer):
        return rng.integers(-9, 9, shape).astype(dtype)
    return rng.normal(size=shape).astype(dtype)


class TestTFLiteDynamicUpdateSlice:
    def _run(self, params, ie_device, precision, temp_dir, dtype=np.float32, index_dtype=np.int32,
             const_start=False, update_signature=None):
        shape, update_shape, start = params['shape'], params['update_shape'], params['start']
        model_obj = build_dynamic_update_slice_model(shape, update_shape, start, dtype, index_dtype,
                                                     const_start, update_signature)
        model_path = os.path.join(temp_dir, 'dynamic_update_slice.tflite')
        fb_utils.write_model(model_obj, model_path)

        core = ov.Core()
        ov_model = core.read_model(model_path)
        op_types = [op.get_type_name() for op in ov_model.get_ordered_ops()]
        if shape:
            assert "ScatterNDUpdate" in op_types, f"Expected ScatterNDUpdate in translated model, got: {op_types}"
        # The model inputs keep their names (the op must not rename the tensors it reads).
        expected_inputs = ["Operand", "Update"] + ([] if const_start else ["StartIndices"])
        assert [port.get_any_name() for port in ov_model.inputs] == expected_inputs

        # Pure data movement compared exactly: f32 data is kept at f32 precision on GPU and the FP16
        # compression of the precision fixture is not applied.
        config = {}
        if ie_device == 'GPU':
            config = {'INFERENCE_PRECISION_HINT': 'f32'}
        compiled_model = core.compile_model(ov_model, ie_device, config)

        rng = np.random.default_rng(42)
        operand = _random(rng, shape, dtype)
        update = _random(rng, update_shape, dtype)
        inputs = [operand, update] + ([] if const_start else [np.asarray(start, dtype=index_dtype)])
        ov_output = compiled_model(inputs)[compiled_model.output(0)]

        expected = dynamic_update_slice_reference(operand, update, start)
        # A pure data-movement op: results must match exactly.
        assert np.array_equal(ov_output, expected), (
            f"DYNAMIC_UPDATE_SLICE mismatch, max diff: "
            f"{np.max(np.abs(ov_output.astype(np.float64) - expected.astype(np.float64)))}"
        )

    @pytest.mark.parametrize("params", test_params)
    @pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_dynamic_update_slice(self, params, index_dtype, ie_device, precision, temp_dir):
        self._run(params, ie_device, precision, temp_dir, index_dtype=index_dtype)

    @pytest.mark.parametrize("params", test_params)
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_dynamic_update_slice_const_start(self, params, ie_device, precision, temp_dir):
        self._run(params, ie_device, precision, temp_dir, const_start=True)

    @pytest.mark.parametrize("params,update_signature", [
        ({'shape': [4, 6], 'update_shape': [1, 3], 'start': [1, 2]}, [-1, 3]),
        ({'shape': [4, 6], 'update_shape': [3, 3], 'start': [1, 2]}, [-1, 3]),
        # rank 4 with dynamic dimensions and clamped starts
        ({'shape': [2, 5, 6, 3], 'update_shape': [1, 2, 4, 3], 'start': [5, -2, 4, 0]}, [1, -1, -1, 3]),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_dynamic_update_slice_dynamic_update_shape(self, params, update_signature, ie_device, precision,
                                                       temp_dir):
        # The update has dynamic dimensions, so the index grid is built at runtime.
        self._run(params, ie_device, precision, temp_dir, update_signature=update_signature)

    @pytest.mark.parametrize("case,message", [
        ("rank_mismatch", "the update rank must match the operand rank"),
        ("update_too_large", "the update is larger than the operand in dimension 1"),
        ("bad_start_length", r"start_indices must have shape \[2\]"),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_dynamic_update_slice_invalid_model(self, case, message, ie_device, precision, temp_dir):
        shape, update_shape, start = {
            "rank_mismatch": ([4, 6], [6], [0, 0]),
            "update_too_large": ([4, 6], [2, 7], [0, 0]),
            "bad_start_length": ([4, 6], [2, 3], [0, 0, 0]),
        }[case]
        model_path = os.path.join(temp_dir, 'dynamic_update_slice_invalid.tflite')
        fb_utils.write_model(build_dynamic_update_slice_model(shape, update_shape, start, np.float32, np.int32,
                                                              const_start=False), model_path)
        with pytest.raises(Exception, match=message):
            ov.Core().read_model(model_path)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_dynamic_update_slice_scalar(self, ie_device, precision, temp_dir):
        # Rank 0: the update replaces the operand and start_indices is empty.
        self._run({'shape': [], 'update_shape': [], 'start': []}, ie_device, precision, temp_dir)

    @pytest.mark.parametrize("shape,update_shape,start,quantization", [
        # same parameters everywhere
        ([4, 6], [2, 3], [1, 2], {b"Operand": (0.5, 3), b"Update": (0.5, 3), b"DynamicUpdateSlice": (0.5, 3)}),
        # the update and the output differ: the encoded update values are copied, not rescaled
        ([4, 6], [2, 3], [1, 2], {b"Operand": (1.0, 0), b"Update": (2.0, 0), b"DynamicUpdateSlice": (1.0, 0)}),
        ([4, 6], [2, 3], [1, 2], {b"Operand": (0.25, -4), b"Update": (0.5, 7), b"DynamicUpdateSlice": (0.25, -4)}),
        # tensors without quantization parameters hold the codes themselves
        ([4, 6], [2, 3], [1, 2], {b"Operand": (0.5, 3), b"DynamicUpdateSlice": (0.5, 3)}),
        ([4, 6], [2, 3], [1, 2], {b"Operand": (0.5, 3), b"Update": (0.25, -2)}),
        ([4, 6], [2, 3], [1, 2], {b"Update": (2.0, 1)}),
        ([4, 6], [2, 3], [1, 2], {b"DynamicUpdateSlice": (0.5, -1)}),
        # per-channel parameters on the same axis everywhere
        ([4, 6], [4, 3], [0, 2], {name: ([0.5, 1.0, 2.0, 0.25], [0, 0, 0, 0], 0)
                                  for name in (b"Operand", b"Update", b"DynamicUpdateSlice")}),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_dynamic_update_slice_quantized(self, shape, update_shape, start, quantization, ie_device, precision,
                                            temp_dir):
        # The TFLite kernel copies the int8 codes; with quantized model outputs OpenVINO may return the dequantized
        # values, so the expected output is the reference on codes dequantized with the output parameters.
        rng = np.random.default_rng(42)
        operand = rng.integers(-60, 60, shape).astype(np.int8)
        update = rng.integers(-60, 60, update_shape).astype(np.int8)
        start = np.array(start, dtype=np.int32)
        model_path = os.path.join(temp_dir, 'dynamic_update_slice_quantized.tflite')
        fb_utils.write_model(build_dynamic_update_slice_model(shape, update_shape, start, np.int8, np.int32, False,
                                                              quantization=quantization), model_path)
        core = ov.Core()
        compiled_model = core.compile_model(core.read_model(model_path), ie_device)
        ov_output = compiled_model([operand, update, start])[compiled_model.output(0)]
        codes = dynamic_update_slice_reference(operand, update, start)
        if np.issubdtype(ov_output.dtype, np.integer):
            np.testing.assert_array_equal(ov_output, codes)
        else:
            out_scale, out_zero_point, *axis = quantization[b"DynamicUpdateSlice"]
            quant_shape = [1] * len(shape)
            if axis:
                quant_shape[axis[0]] = shape[axis[0]]
            out_scale = np.reshape(np.asarray(out_scale, dtype=np.float32), quant_shape)
            out_zero_point = np.reshape(np.asarray(out_zero_point, dtype=np.float32), quant_shape)
            expected = (codes.astype(np.float32) - out_zero_point) * out_scale
            np.testing.assert_allclose(ov_output, np.broadcast_to(expected, ov_output.shape), rtol=0,
                                       atol=float(np.max(out_scale)) * 0.5)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_dynamic_update_slice_per_channel_axis_mismatch(self, ie_device, precision, temp_dir):
        # Equal per-channel scales on different axes are different parameters: copying the codes would need a
        # per-element rescale, which is rejected rather than converted to wrong values.
        quantization = {b"Operand": ([1.0, 2.0], [0, 0], 1), b"Update": ([1.0, 2.0], [0, 0], 0),
                        b"DynamicUpdateSlice": ([1.0, 2.0], [0, 0], 1)}
        model_path = os.path.join(temp_dir, 'dynamic_update_slice_axis_mismatch.tflite')
        fb_utils.write_model(build_dynamic_update_slice_model([2, 2], [2, 2], [0, 0], np.int8, np.int32, False,
                                                              quantization=quantization), model_path)
        with pytest.raises(Exception, match="different per-channel quantization parameters are not supported"):
            ov.Core().read_model(model_path)

    @pytest.mark.parametrize("dtype", [np.float16, np.int32, np.int8, np.bool_])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_dynamic_update_slice_dtypes(self, dtype, ie_device, precision, temp_dir):
        self._run({'shape': [4, 6], 'update_shape': [2, 2], 'start': [1, 3]}, ie_device, precision, temp_dir,
                  dtype=dtype)
