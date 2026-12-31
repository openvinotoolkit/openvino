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
    np.uint8: schema_fb.TensorType.UINT8,
    np.uint32: schema_fb.TensorType.UINT32,
    np.bool_: schema_fb.TensorType.BOOL,
}

_DIRECTIONS = {
    'EQ': (schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_EQ, np.equal),
    'NE': (schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_NE, np.not_equal),
    'GE': (schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_GE, np.greater_equal),
    'GT': (schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_GT, np.greater),
    'LE': (schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_LE, np.less_equal),
    'LT': (schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_LT, np.less),
}

_COMPARE_TYPES = {
    'NOTYPE': schema_fb.StablehloComparisonType.STABLEHLO_COMPARISON_TYPE_NOTYPE,
    'FLOAT': schema_fb.StablehloComparisonType.STABLEHLO_COMPARISON_TYPE_FLOAT,
    'TOTALORDER': schema_fb.StablehloComparisonType.STABLEHLO_COMPARISON_TYPE_FLOAT_TOTAL_ORDER,
    'SIGNED': schema_fb.StablehloComparisonType.STABLEHLO_COMPARISON_TYPE_SIGNED,
    'UNSIGNED': schema_fb.StablehloComparisonType.STABLEHLO_COMPARISON_TYPE_UNSIGNED,
}

# Values covering the IEEE special cases: signed zeros, infinities and NaN.
_FLOAT_EDGE_VALUES = {
    np.float32: [-np.inf, -1e30, -1.5, -0.0, 0.0, 1.5, 2.0, 1e30, np.inf, np.nan],
    np.float16: [-np.inf, -65504.0, -1.5, -0.0, 0.0, 1.5, 2.0, 65504.0, np.inf, np.nan],
}


def build_stablehlo_compare_model(shape, dtype, direction, compare_type, quantization=None, rhs_constant=None,
                                  rhs_dtype=None, with_options=True):
    """Build a TFLite model with a single STABLEHLO_COMPARE op: compare(lhs, rhs) -> bool.

    rhs_constant: if given, rhs is a constant tensor with these values instead of a model input.
    """
    model = schema_fb.ModelT()
    model.version = 3
    model.description = "STABLEHLO_COMPARE test model"
    model.buffers = [schema_fb.BufferT() for _ in range(4)]
    if rhs_constant is not None:
        model.buffers[2].data = list(np.ascontiguousarray(rhs_constant).tobytes())

    opcode = schema_fb.OperatorCodeT()
    opcode.builtinCode = schema_fb.BuiltinOperator.STABLEHLO_COMPARE
    opcode.deprecatedBuiltinCode = schema_fb.BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES
    opcode.version = 1
    model.operatorCodes = [opcode]

    def make_tensor(name, tensor_type, buffer, quant=None):
        tensor = schema_fb.TensorT()
        tensor.shape = list(shape)
        tensor.type = tensor_type
        tensor.buffer = buffer
        tensor.name = name
        if quant is not None:
            tensor.quantization = schema_fb.QuantizationParametersT()
            tensor.quantization.scale = [float(quant[0])]
            tensor.quantization.zeroPoint = [int(quant[1])]
        return tensor

    lhs_quant, rhs_quant = quantization if quantization is not None else (None, None)
    options = schema_fb.StablehloCompareOptionsT()
    options.comparisonDirection = _DIRECTIONS[direction][0] if isinstance(direction, str) else direction
    options.compareType = _COMPARE_TYPES[compare_type] if isinstance(compare_type, str) else compare_type

    op = schema_fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0, 1]
    op.outputs = [2]
    if with_options:
        op.builtinOptions2Type = schema_fb.BuiltinOptions2.StablehloCompareOptions
        op.builtinOptions2 = options

    subgraph = schema_fb.SubGraphT()
    subgraph.tensors = [
        make_tensor(b"Lhs", _TENSOR_TYPES[dtype], 1, lhs_quant),
        make_tensor(b"Rhs", _TENSOR_TYPES[rhs_dtype or dtype], 2, rhs_quant),
        make_tensor(b"StablehloCompare", schema_fb.TensorType.BOOL, 3),
    ]
    subgraph.inputs = [0] if rhs_constant is not None else [0, 1]
    subgraph.outputs = [2]
    subgraph.operators = [op]
    subgraph.name = b"main"
    model.subgraphs = [subgraph]
    return model


def _nan_encodings(dtype):
    """NaNs that raw totalOrder distinguishes: +NaN with different payloads and negative NaNs."""
    if dtype == np.float32:
        bits = np.array([0x7FC00000, 0x7FC00001, 0x7FFFFFFF, 0xFFC00000, 0xFFC00001], dtype=np.uint32)
    else:
        bits = np.array([0x7E00, 0x7E01, 0x7FFF, 0xFE00, 0xFE01], dtype=np.uint16)
    return bits.view(dtype)


def total_order_key(x):
    """Map floats to integers that are ordered like IEEE-754 totalOrder (sign-magnitude to two's complement)."""
    int_type, mask = (np.int32, 0x7FFFFFFF) if x.dtype == np.float32 else (np.int16, 0x7FFF)
    bits = x.view(int_type)
    return np.where(bits < 0, bits ^ int_type(mask), bits)


def stablehlo_compare_reference(lhs, rhs, direction, compare_type):
    compare = _DIRECTIONS[direction][1]
    if compare_type == 'TOTALORDER' and np.issubdtype(lhs.dtype, np.floating):
        return compare(total_order_key(lhs), total_order_key(rhs))
    return compare(lhs, rhs)


def _float_inputs(dtype, rng):
    """All pairs of edge values followed by random values on a coarse grid (exact ties included)."""
    edge = np.array(_FLOAT_EDGE_VALUES[dtype], dtype=dtype)
    random_lhs = (rng.integers(-8, 9, 32) * 0.25).astype(dtype)
    random_rhs = (rng.integers(-8, 9, 32) * 0.25).astype(dtype)
    random_rhs[::4] = random_lhs[::4]
    lhs = np.concatenate([np.repeat(edge, edge.size), random_lhs])
    rhs = np.concatenate([np.tile(edge, edge.size), random_rhs])
    return lhs, rhs


def _int_inputs(dtype, rng):
    """Values around zero and the type limits, plus random values.

    The values are kept exactly representable in f32, because plugins may compare integers in f32 (the CPU plugin
    does); this limits the coverage of the type limits to +-2^24.
    """
    info = np.iinfo(dtype)
    low, high = max(int(info.min), -(1 << 24)), min(int(info.max), 1 << 24)
    edge = np.array(sorted({low, low + 1, -1 if low < 0 else 2, 0, 1, high - 1, high}), dtype=dtype)
    random_lhs = rng.integers(low, high + 1, 32).astype(dtype)
    random_rhs = rng.integers(low, high + 1, 32).astype(dtype)
    random_rhs[::3] = random_lhs[::3]
    lhs = np.concatenate([np.repeat(edge, edge.size), random_lhs])
    rhs = np.concatenate([np.tile(edge, edge.size), random_rhs])
    return lhs, rhs


class TestTFLiteStableHLOCompare:
    def _run(self, dtype, direction, compare_type, lhs, rhs, ie_device, temp_dir, expected, quantization=None,
             const_rhs=False):
        model_obj = build_stablehlo_compare_model(lhs.shape, dtype, direction, compare_type, quantization,
                                                  rhs_constant=rhs if const_rhs else None)
        model_path = os.path.join(temp_dir, 'stablehlo_compare.tflite')
        fb_utils.write_model(model_obj, model_path)

        core = ov.Core()
        ov_model = core.read_model(model_path)
        op_types = [op.get_type_name() for op in ov_model.get_ordered_ops()]
        if compare_type == 'TOTALORDER' and np.issubdtype(dtype, np.floating):
            assert "IsNaN" in op_types, f"Expected IsNaN in the total order lowering, got: {op_types}"

        # Comparisons must be exact, so do not let the plugin lower the inference precision; for the same reason
        # the FP16 compression of the precision fixture is not applied.
        config = {'INFERENCE_PRECISION_HINT': 'f32'} if ie_device in ('CPU', 'GPU') else {}
        compiled_model = core.compile_model(ov_model, ie_device, config)
        ov_output = compiled_model([lhs] if const_rhs else [lhs, rhs])[compiled_model.output(0)]

        assert ov_output.dtype == np.bool_, f"Expected boolean output, got {ov_output.dtype}"
        mismatches = np.flatnonzero(ov_output != expected)
        assert mismatches.size == 0, (
            f"STABLEHLO_COMPARE {direction}/{compare_type} mismatch for (lhs, rhs) pairs: "
            f"{list(zip(lhs[mismatches][:5], rhs[mismatches][:5]))}"
        )

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("compare_type", ['NOTYPE', 'FLOAT', 'TOTALORDER'])
    @pytest.mark.parametrize("direction", list(_DIRECTIONS))
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_compare_float(self, dtype, compare_type, direction, ie_device, precision, temp_dir):
        lhs, rhs = _float_inputs(dtype, np.random.default_rng(42))
        expected = stablehlo_compare_reference(lhs, rhs, direction, compare_type)
        self._run(dtype, direction, compare_type, lhs, rhs, ie_device, temp_dir, expected)

    @pytest.mark.parametrize("dtype,compare_type", [
        (np.int32, 'SIGNED'), (np.int32, 'NOTYPE'), (np.int64, 'SIGNED'), (np.int8, 'SIGNED'),
        (np.uint8, 'UNSIGNED'), (np.uint32, 'UNSIGNED'), (np.uint32, 'NOTYPE'),
    ])
    @pytest.mark.parametrize("direction", list(_DIRECTIONS))
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_compare_int(self, dtype, compare_type, direction, ie_device, precision, temp_dir):
        lhs, rhs = _int_inputs(dtype, np.random.default_rng(42))
        expected = stablehlo_compare_reference(lhs, rhs, direction, compare_type)
        self._run(dtype, direction, compare_type, lhs, rhs, ie_device, temp_dir, expected)

    @pytest.mark.parametrize("direction", list(_DIRECTIONS))
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_compare_bool(self, direction, ie_device, precision, temp_dir):
        lhs = np.array([False, False, True, True])
        rhs = np.array([False, True, False, True])
        expected = stablehlo_compare_reference(lhs.astype(np.uint8), rhs.astype(np.uint8), direction, 'UNSIGNED')
        self._run(np.bool_, direction, 'UNSIGNED', lhs, rhs, ie_device, temp_dir, expected)

    @pytest.mark.parametrize("compare_type", ['FLOAT', 'TOTALORDER'])
    @pytest.mark.parametrize("direction", list(_DIRECTIONS))
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_compare_quantized(self, compare_type, direction, ie_device, precision, temp_dir):
        # Binary-exact scales keep ties between the dequantized operands exact.
        lhs_quant, rhs_quant = (0.25, 3), (0.5, -2)
        rng = np.random.default_rng(42)
        lhs = rng.integers(-128, 128, 64).astype(np.int8)
        rhs = rng.integers(-64, 64, 64).astype(np.int8)
        # rhs = (lhs - 3) / 2 - 2 dequantizes to the lhs value whenever (lhs - 3) is even.
        rhs[::4] = ((lhs[::4].astype(np.int16) - 3) // 2 - 2).astype(np.int8)
        lhs_float = (lhs.astype(np.float32) - lhs_quant[1]) * lhs_quant[0]
        rhs_float = (rhs.astype(np.float32) - rhs_quant[1]) * rhs_quant[0]
        expected = _DIRECTIONS[direction][1](lhs_float, rhs_float)
        self._run(np.int8, direction, compare_type, lhs, rhs, ie_device, temp_dir, expected,
                  quantization=(lhs_quant, rhs_quant))

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("compare_type", ['FLOAT', 'TOTALORDER'])
    @pytest.mark.parametrize("direction", list(_DIRECTIONS))
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_compare_constant_rhs(self, dtype, compare_type, direction, ie_device, precision, temp_dir):
        # A constant operand is folded on the host while the other side runs on the device: ties between
        # arbitrary (non grid) values and signed zeros must still compare correctly.
        rng = np.random.default_rng(7)
        edge = np.array(_FLOAT_EDGE_VALUES[dtype], dtype=dtype)
        ties = rng.normal(0, 100, 256).astype(dtype)
        lhs = np.concatenate([np.repeat(edge, edge.size), ties])
        rhs = np.concatenate([np.tile(edge, edge.size), ties])
        expected = stablehlo_compare_reference(lhs, rhs, direction, compare_type)
        self._run(dtype, direction, compare_type, lhs, rhs, ie_device, temp_dir, expected, const_rhs=True)

    @pytest.mark.parametrize("compare_type", ['FLOAT', 'TOTALORDER'])
    @pytest.mark.parametrize("direction", ['LT', 'EQ', 'GE'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_compare_dynamic_broadcast(self, direction, compare_type, ie_device, precision, temp_dir):
        # lhs has a dynamic leading dimension, rhs is broadcast along it.
        if ie_device == 'NPU':
            pytest.skip("NPU does not support dynamic shapes")
        edge = np.array(_FLOAT_EDGE_VALUES[np.float32], dtype=np.float32)
        rhs = edge
        lhs = np.stack([np.roll(edge, i) for i in range(3)])
        model_obj = build_stablehlo_compare_model(list(lhs.shape), np.float32, direction, compare_type)
        lhs_tensor, rhs_tensor, out_tensor = model_obj.subgraphs[0].tensors
        lhs_tensor.shapeSignature = [-1, edge.size]
        rhs_tensor.shape = [edge.size]
        out_tensor.shapeSignature = [-1, edge.size]
        model_path = os.path.join(temp_dir, 'stablehlo_compare_dynamic.tflite')
        fb_utils.write_model(model_obj, model_path)
        core = ov.Core()
        ov_model = core.read_model(model_path)
        assert ov_model.inputs[0].get_partial_shape()[0].is_dynamic
        config = {'INFERENCE_PRECISION_HINT': 'f32'} if ie_device in ('CPU', 'GPU') else {}
        compiled_model = core.compile_model(ov_model, ie_device, config)
        expected = stablehlo_compare_reference(lhs, np.broadcast_to(rhs, lhs.shape), direction, compare_type)
        ov_output = compiled_model([lhs, rhs])[compiled_model.output(0)]
        assert np.array_equal(ov_output, expected), f"got {ov_output}, expected {expected}"

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("direction", list(_DIRECTIONS))
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_compare_total_order_nan_encodings(self, dtype, direction, ie_device, precision, temp_dir,
                                                         request):
        # Raw totalOrder distinguishes NaNs: -NaN < -inf and NaNs are ordered by payload.
        request.applymarker(pytest.mark.xfail(reason="OpenVINO has no bitcast operation, so the sign and payload of a NaN are not observable: every NaN is ordered as the canonical +NaN", strict=True))
        values = np.concatenate([_nan_encodings(dtype), np.array([-np.inf, -0.0, 0.0, 1.5, np.inf], dtype)])
        lhs, rhs = np.repeat(values, values.size), np.tile(values, values.size)
        expected = stablehlo_compare_reference(lhs, rhs, direction, 'TOTALORDER')
        self._run(dtype, direction, 'TOTALORDER', lhs, rhs, ie_device, temp_dir, expected)

    @pytest.mark.parametrize("direction", list(_DIRECTIONS))
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_compare_quantized_and_float(self, direction, ie_device, precision, temp_dir):
        # Only lhs is quantized: the float rhs may hold NaN and -0.0, so the total order must still apply.
        lhs = np.array([-4, -1, 0, 0, 0, 3, 3, 8, 127], dtype=np.int8)
        rhs = np.array([np.nan, -0.5, -0.0, 0.0, np.nan, 1.5, 2.0, 4.0, -np.inf], dtype=np.float32)
        lhs_float = lhs.astype(np.float32) * 0.5
        expected = stablehlo_compare_reference(lhs_float, rhs, direction, 'TOTALORDER')
        model_path = os.path.join(temp_dir, 'stablehlo_compare_quantized_and_float.tflite')
        fb_utils.write_model(build_stablehlo_compare_model(lhs.shape, np.int8, direction, 'TOTALORDER',
                                                           quantization=((0.5, 0), None), rhs_dtype=np.float32),
                             model_path)
        core = ov.Core()
        config = {'INFERENCE_PRECISION_HINT': 'f32'} if ie_device in ('CPU', 'GPU') else {}
        compiled_model = core.compile_model(core.read_model(model_path), ie_device, config)
        ov_output = compiled_model([lhs, rhs])[compiled_model.output(0)]
        assert np.array_equal(ov_output, expected), f"got {ov_output}, expected {expected}"

    @pytest.mark.parametrize("case,message", [
        ("no_options", "StablehloCompareOptions not found"),
        ("bad_direction", "Unsupported comparison_direction value 7"),
        ("bad_type", "Unsupported compare_type value 9"),
        ("mixed_types", "lhs and rhs element types differ"),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_compare_invalid_model(self, case, message, ie_device, precision, temp_dir):
        kwargs = {
            "no_options": dict(with_options=False),
            "bad_direction": dict(direction=7),
            "bad_type": dict(compare_type=9),
            "mixed_types": dict(rhs_dtype=np.int32),
        }[case]
        args = dict(shape=[4], dtype=np.float32, direction='LT', compare_type='FLOAT')
        args.update(kwargs)
        model_path = os.path.join(temp_dir, 'stablehlo_compare_invalid.tflite')
        fb_utils.write_model(build_stablehlo_compare_model(**args), model_path)
        with pytest.raises(Exception, match=message):
            ov.Core().read_model(model_path)

    @pytest.mark.parametrize("compare_type", ['SIGNED', 'UNSIGNED'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_compare_invalid_float_type(self, compare_type, ie_device, precision, temp_dir):
        model_path = os.path.join(temp_dir, 'stablehlo_compare_invalid.tflite')
        fb_utils.write_model(build_stablehlo_compare_model([4], np.float32, 'LT', compare_type), model_path)
        with pytest.raises(Exception, match=f"compare_type {compare_type} is not supported"):
            ov.Core().read_model(model_path)
