# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import itertools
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
    np.bool_: schema_fb.TensorType.BOOL,
}

_OPS = schema_fb.BuiltinOperator

# Body operators: the LiteRT converter emits the body as TFL builtins or as STABLEHLO_* builtins.
_BODIES = {
    'ADD': np.add,
    'STABLEHLO_ADD': np.add,
    'MUL': np.multiply,
    'STABLEHLO_MULTIPLY': np.multiply,
    'MAXIMUM': np.maximum,
    'STABLEHLO_MAXIMUM': np.maximum,
    'MINIMUM': np.minimum,
    'STABLEHLO_MINIMUM': np.minimum,
    'LOGICAL_AND': np.logical_and,
    'STABLEHLO_AND': np.logical_and,
    'LOGICAL_OR': np.logical_or,
    'STABLEHLO_OR': np.logical_or,
}
# StableHLO add/maximum on booleans are logical or, multiply/minimum are logical and.
_BOOL_BODIES = {'ADD': np.logical_or, 'STABLEHLO_ADD': np.logical_or, 'MAXIMUM': np.logical_or,
                'MUL': np.logical_and, 'MINIMUM': np.logical_and}


def _operator_code(code):
    opcode = schema_fb.OperatorCodeT()
    opcode.builtinCode = code
    opcode.deprecatedBuiltinCode = min(code, _OPS.PLACEHOLDER_FOR_GREATER_OP_CODES)
    opcode.version = 1
    return opcode


def build_stablehlo_reduce_window_model(shape, dtype, body, init, attrs, init_shape=(), body_ops=1,
                                        dynamic_batch=False, init_as_input=False):
    """Build a TFLite model with a single STABLEHLO_REDUCE_WINDOW op: reduce_window(input, init) -> output.
    The body region is subgraph 1 with inputs (accumulator, element). Absent attributes are left empty.
    With init_as_input, init is a second model input instead of a constant."""
    model = schema_fb.ModelT()
    model.version = 3
    model.description = "STABLEHLO_REDUCE_WINDOW test model"
    model.buffers = [schema_fb.BufferT()]
    model.operatorCodes = [_operator_code(_OPS.STABLEHLO_REDUCE_WINDOW), _operator_code(getattr(_OPS, body))]
    tensor_type = _TENSOR_TYPES[dtype]

    def make_tensor(name, tensor_shape, data=None, signature=None):
        buffer = schema_fb.BufferT()
        if data is not None:
            buffer.data = np.ascontiguousarray(data).view(np.uint8).ravel().tolist()
        model.buffers.append(buffer)
        tensor = schema_fb.TensorT()
        tensor.shape = list(tensor_shape)
        if signature is not None:
            tensor.shapeSignature = list(signature)
        tensor.type = tensor_type
        tensor.buffer = len(model.buffers) - 1
        tensor.name = name
        return tensor

    options = schema_fb.StablehloReduceWindowOptionsT()
    options.windowDimensions = list(attrs['window'])
    options.windowStrides = list(attrs.get('strides', []))
    options.baseDilations = list(attrs.get('base_dilations', []))
    options.windowDilations = list(attrs.get('window_dilations', []))
    options.padding = list(np.asarray(attrs.get('padding', []), dtype=np.int64).ravel())
    options.bodySubgraphIndex = 1

    op = schema_fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0, 1]
    op.outputs = [2]
    op.builtinOptions2Type = schema_fb.BuiltinOptions2.StablehloReduceWindowOptions
    op.builtinOptions2 = options

    main = schema_fb.SubGraphT()
    signature = [-1] + list(shape[1:]) if dynamic_batch else None
    main.tensors = [
        make_tensor(b"Input", shape, signature=signature),
        make_tensor(b"Init", init_shape, None if init_as_input else np.full(init_shape, init, dtype=dtype)),
        make_tensor(b"StablehloReduceWindow", [1] * len(shape)),
    ]
    main.inputs = [0, 1] if init_as_input else [0]
    main.outputs = [2]
    main.operators = [op]
    main.name = b"main"

    region = schema_fb.SubGraphT()
    region.name = b"body"
    region.tensors = [make_tensor(b"Accumulator", []), make_tensor(b"Element", [])]
    region.inputs = [0, 1]
    region.operators = []
    current = 0
    for k in range(body_ops):
        region.tensors.append(make_tensor(b"Result%d" % k, []))
        body_op = schema_fb.OperatorT()
        body_op.opcodeIndex = 1
        # Use both operand orders: (accumulator, element) and (element, accumulator).
        body_op.inputs = [1, current] if body.endswith('MAXIMUM') else [current, 1]
        body_op.outputs = [len(region.tensors) - 1]
        if body in ('ADD', 'MUL'):
            body_op.builtinOptionsType = (schema_fb.BuiltinOptions.AddOptions if body == 'ADD'
                                          else schema_fb.BuiltinOptions.MulOptions)
            body_op.builtinOptions = schema_fb.AddOptionsT() if body == 'ADD' else schema_fb.MulOptionsT()
        region.operators.append(body_op)
        current = len(region.tensors) - 1
    region.outputs = [current]

    model.subgraphs = [main, region]
    return model


def stablehlo_reduce_window_reference(x, init, body, attrs):
    """StableHLO reduce_window as computed by the TFLite kernel: base dilation and padding filled with init
    (negative padding crops), then every strided, dilated window is folded into init in row-major order."""
    rank = x.ndim
    window = attrs['window']
    strides = attrs.get('strides') or [1] * rank
    base_dilations = attrs.get('base_dilations') or [1] * rank
    window_dilations = attrs.get('window_dilations') or [1] * rank
    padding = np.asarray(attrs.get('padding') or [[0, 0]] * rank).reshape(rank, 2)
    combine = _BOOL_BODIES.get(body, _BODIES[body]) if x.dtype == np.bool_ else _BODIES[body]
    init = np.array(init, dtype=x.dtype)

    dilated = np.full([(n - 1) * b + 1 for n, b in zip(x.shape, base_dilations)], init, dtype=x.dtype)
    dilated[tuple(slice(None, None, b) for b in base_dilations)] = x
    cropped = dilated[tuple(slice(max(-lo, 0), dilated.shape[i] - max(-hi, 0)) for i, (lo, hi) in enumerate(padding))]
    padded = np.full([n + max(lo, 0) + max(hi, 0) for n, (lo, hi) in zip(cropped.shape, padding)], init, dtype=x.dtype)
    padded[tuple(slice(max(lo, 0), max(lo, 0) + n) for n, (lo, _) in zip(cropped.shape, padding))] = cropped

    dilated_window = [(w - 1) * d + 1 for w, d in zip(window, window_dilations)]
    out_shape = [(n - d) // s + 1 for n, d, s in zip(padded.shape, dilated_window, strides)]
    result = np.full(out_shape, init, dtype=x.dtype)
    with np.errstate(over='ignore'):
        for offset in itertools.product(*[range(w) for w in window]):
            window_slice = tuple(slice(o * d, o * d + (n - 1) * s + 1, s)
                                 for o, d, n, s in zip(offset, window_dilations, out_shape, strides))
            result = combine(result, padded[window_slice]).astype(x.dtype)
    return result


def _values(rng, shape, dtype):
    if dtype == np.bool_:
        return rng.integers(0, 2, shape).astype(np.bool_)
    if np.issubdtype(dtype, np.floating):
        return (rng.integers(-64, 64, shape) * 0.25).astype(dtype)
    info = np.iinfo(dtype)
    return rng.integers(max(info.min, -1000), min(info.max, 1000) + 1, shape).astype(dtype)


_NHWC_POOL = {'window': [1, 3, 3, 1], 'strides': [1, 2, 2, 1]}
_SAME_PAD = {'window': [1, 3, 3, 1], 'strides': [1, 2, 2, 1], 'padding': [[0, 0], [1, 1], [1, 1], [0, 0]]}
_BASE_DILATION = {'window': [1, 2, 3, 1], 'base_dilations': [1, 2, 1, 1], 'padding': [[0, 0], [0, 1], [1, 0], [0, 0]]}


class TestTFLiteStableHLOReduceWindow:
    def _run(self, shape, dtype, body, init, attrs, ie_device, temp_dir, init_shape=(), dynamic_batch=False,
             values=None, expected_ops=(), unexpected_ops=(), init_as_input=False, tolerance=None):
        rng = np.random.default_rng(42)
        x = _values(rng, shape, dtype) if values is None else values
        expected = stablehlo_reduce_window_reference(x, init, body, attrs)

        model_path = os.path.join(temp_dir, 'stablehlo_reduce_window.tflite')
        fb_utils.write_model(build_stablehlo_reduce_window_model(shape, dtype, body, init, attrs, init_shape,
                                                                 dynamic_batch=dynamic_batch,
                                                                 init_as_input=init_as_input), model_path)
        core = ov.Core()
        ov_model = core.read_model(model_path)
        op_types = [op.get_type_name() for op in ov_model.get_ordered_ops()]
        for op_type in expected_ops:
            assert op_type in op_types, f"Expected {op_type} in the converted model, got: {op_types}"
        for op_type in unexpected_ops:
            assert op_type not in op_types, f"Unexpected {op_type} in the converted model: {op_types}"
        # The model input keeps its name (the op must not rename the tensor it reads).
        assert ov_model.inputs[0].get_any_name() == 'Input'

        # Results are compared against an exact reference, so do not let the plugin lower the inference precision;
        # for the same reason the FP16 compression of the precision fixture is not applied.
        config = {'INFERENCE_PRECISION_HINT': 'f32'} if ie_device in ('CPU', 'GPU') else {}
        compiled_model = core.compile_model(ov_model, ie_device, config)
        inputs = [x, np.full(init_shape, init, dtype=dtype)] if init_as_input else [x]
        ov_output = compiled_model(inputs)[compiled_model.output(0)]
        assert ov_output.dtype == expected.dtype
        assert ov_output.shape == expected.shape, f"{ov_output.shape} vs {expected.shape}"
        if np.issubdtype(expected.dtype, np.floating):
            # Sums may be accumulated in a different order (or as average * window size); devices other than
            # CPU/GPU may compute in f16.
            low_precision = dtype == np.float16 or ie_device not in ('CPU', 'GPU')
            rtol, atol = tolerance or ((1e-2, 1e-1) if low_precision else (1e-5, 1e-3))
            np.testing.assert_allclose(ov_output, expected, rtol=rtol, atol=atol)
        else:
            np.testing.assert_array_equal(ov_output, expected)

    @pytest.mark.parametrize("body,init", [
        ('MAXIMUM', -np.inf), ('STABLEHLO_MAXIMUM', 'lowest'), ('MAXIMUM', 0.0),
        ('MINIMUM', np.inf), ('STABLEHLO_MINIMUM', 1.0), ('ADD', 0.0), ('STABLEHLO_ADD', 2.5),
        ('MUL', 1.0), ('STABLEHLO_MULTIPLY', 2.0),
    ])
    @pytest.mark.parametrize("attrs", [_NHWC_POOL, _SAME_PAD])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_2d(self, body, init, attrs, dtype, ie_device, precision, temp_dir):
        if init == 'lowest':
            # The LiteRT converter stores the -inf init of max pooling as the lowest finite value.
            init = float(np.finfo(dtype).min)
        values = None
        if body.endswith(('MUL', 'MULTIPLY')):
            values = np.random.default_rng(42).choice(np.array([0.5, 1.0, 2.0, -1.0]), (2, 9, 9, 3)).astype(dtype)
        self._run((2, 9, 9, 3), dtype, body, init, attrs, ie_device, temp_dir, values=values)

    @pytest.mark.parametrize("shape,attrs", [
        # 1D window (rank 3) and 3D window (rank 5)
        ((2, 16, 4), {'window': [1, 3, 1], 'strides': [1, 2, 1]}),
        ((1, 4, 8, 8, 2), {'window': [1, 2, 2, 2, 1], 'strides': [1, 2, 2, 2, 1]}),
        # window on the trailing dimensions (NCHW) and on a rank-1 input
        ((1, 3, 8, 8), {'window': [1, 1, 2, 2], 'strides': [1, 1, 2, 2]}),
        ((20,), {'window': [3], 'strides': [2]}),
        # window dilation
        ((1, 10, 10, 2), {'window': [1, 3, 3, 1], 'window_dilations': [1, 2, 2, 1]}),
        # base dilation, padding and cropping, also on the same dimension
        ((1, 5, 5, 2), {'window': [1, 2, 2, 1], 'base_dilations': [1, 2, 3, 1]}),
        ((2, 6, 4), {'window': [1, 2, 2], 'strides': [1, 2, 1], 'base_dilations': [1, 3, 2],
                     'window_dilations': [1, 2, 1], 'padding': [[0, 0], [-2, 3], [1, -1]]}),
        ((1, 8, 8, 2), {'window': [1, 2, 2, 1], 'padding': [[0, 0], [-1, -2], [-2, 1], [0, 0]]}),
        # windows covering only padding, padding of the batch and channel dimensions
        ((1, 6, 6, 2), {'window': [1, 2, 2, 1], 'strides': [1, 2, 2, 1], 'padding': [[0, 0], [2, 0], [0, 3], [0, 0]]}),
        ((2, 6, 6, 3), {'window': [2, 1, 1, 2], 'padding': [[1, 0], [0, 0], [0, 0], [0, 2]]}),
        # four windowed dimensions, strides only, no window at all
        ((3, 4, 5, 6), {'window': [2, 2, 2, 2], 'strides': [1, 2, 1, 2]}),
        ((1, 7, 9, 2), {'window': [1, 1, 1, 1], 'strides': [1, 2, 3, 1]}),
        ((2, 3, 4), {'window': [1, 1, 1]}),
        # long windows: partial reductions over 2^k elements
        ((2, 40), {'window': [1, 9], 'strides': [1, 3], 'window_dilations': [1, 2]}),
        ((3, 40), {'window': [1, 40], 'padding': [[0, 0], [39, 0]]}),
    ])
    @pytest.mark.parametrize("body,init", [('MAXIMUM', -np.inf), ('STABLEHLO_MINIMUM', 3.0), ('ADD', 0.0),
                                           ('STABLEHLO_ADD', 1.0)])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_attributes(self, shape, attrs, body, init, ie_device, precision, temp_dir):
        self._run(shape, np.float32, body, init, attrs, ie_device, temp_dir)

    @pytest.mark.parametrize("padding,reverse", [([[0, 0], [49, 0]], False), ([[0, 0], [0, 49]], True)])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_cumsum(self, padding, reverse, ie_device, precision, temp_dir):
        # Forward and reverse cumulative sums are converted to CumSum.
        self._run((3, 50), np.float32, 'ADD', 0.0, {'window': [1, 50], 'padding': padding}, ie_device, temp_dir,
                  expected_ops=('CumSum',))

    @pytest.mark.parametrize("dtype", [np.int32, np.int64, np.int8, np.uint8])
    @pytest.mark.parametrize("body,init", [('ADD', 0), ('STABLEHLO_ADD', 5), ('MUL', 1), ('MAXIMUM', 'min'),
                                           ('STABLEHLO_MINIMUM', 0)])
    @pytest.mark.parametrize("attrs", [_SAME_PAD, _BASE_DILATION])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_integer(self, dtype, body, init, attrs, ie_device, precision, temp_dir):
        # Integer results are exact; 8-bit sums and products wrap around.
        if init == 'min':
            init = np.iinfo(dtype).min
        rng = np.random.default_rng(42)
        if body == 'MUL':
            values = rng.integers(-2 if dtype != np.uint8 else 0, 3, (2, 8, 8, 3)).astype(dtype)
        elif dtype in (np.int8, np.uint8):
            values = rng.integers(np.iinfo(dtype).min, int(np.iinfo(dtype).max) + 1, (2, 8, 8, 3)).astype(dtype)
        else:
            values = rng.integers(-2 ** 24, 2 ** 24, (2, 8, 8, 3)).astype(dtype)
        self._run((2, 8, 8, 3), dtype, body, init, attrs, ie_device, temp_dir, values=values)

    @pytest.mark.parametrize("dtype,body,init,attrs", [
        (np.int32, 'STABLEHLO_MINIMUM', 'max', _SAME_PAD),
        (np.int32, 'ADD', 2 ** 29 + 1, _BASE_DILATION),
        (np.int8, 'MINIMUM', 'max', _SAME_PAD),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_integer_pad_value(self, dtype, body, init, attrs, ie_device, precision, temp_dir,
                                                       request):
        # Padding and base dilation holes hold the init value, which must stay exact for large integers.
        if init == 'max':
            init = np.iinfo(dtype).max
        if ie_device in ('CPU', 'GPU') and int(np.float32(init)) != init:
            request.applymarker(pytest.mark.xfail(
                reason=f"{ie_device} Pad stores integer pad values as float (pending {ie_device} plugin fix)",
                strict=False))
        values = np.random.default_rng(42).integers(-1000, 1000, (2, 8, 8, 3)).astype(dtype)
        self._run((2, 8, 8, 3), dtype, body, init, attrs, ie_device, temp_dir, values=values)

    @pytest.mark.parametrize("shape,dtype,body,init,attrs", [
        ((2, 8, 8, 3), np.float32, 'MAXIMUM', 0.5, _NHWC_POOL),
        ((2, 8, 8, 3), np.float32, 'STABLEHLO_MINIMUM', 1.5, _SAME_PAD),
        ((1, 6, 6, 2), np.float32, 'MAXIMUM', -np.inf, {'window': [1, 2, 2, 1], 'strides': [1, 2, 2, 1],
                                                        'padding': [[0, 0], [2, 0], [0, 3], [0, 0]]}),
        ((1, 5, 5, 2), np.float32, 'ADD', 0.5, {'window': [1, 2, 2, 1], 'base_dilations': [1, 2, 3, 1]}),
        ((2, 8, 8, 3), np.int32, 'ADD', 7, _SAME_PAD),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_runtime_init(self, shape, dtype, body, init, attrs, ie_device, precision,
                                                  temp_dir, request):
        # A non-constant init_value fills padding and base dilation holes and is combined with every window.
        if ie_device == 'CPU' and ('padding' in attrs or 'base_dilations' in attrs):
            request.applymarker(pytest.mark.xfail(
                reason="CPU Pad ignores a non-constant pad value for static shapes (pending CPU plugin fix)",
                strict=False))
        self._run(shape, dtype, body, init, attrs, ie_device, temp_dir, init_as_input=True)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_f16_large_window(self, ie_device, precision, temp_dir):
        # A sum over 65536 elements: the window size is not representable in f16. Sparse small integers keep every
        # partial sum exact.
        rng = np.random.default_rng(42)
        shape = (2, 256, 256, 1)
        values = np.where(rng.random(shape) < 1e-3, rng.integers(-8, 9, shape), 0).astype(np.float16)
        self._run(shape, np.float16, 'ADD', 0.0, {'window': [1, 256, 256, 1]}, ie_device, temp_dir, values=values)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_f16_subnormal_sum(self, ie_device, precision, temp_dir):
        # Sums of 0 to 9 copies of the smallest f16 subnormal are exact in f16 in any order; the average of a
        # 3x3 window holding one copy is below the f16 range, so the pooling path must not round it to f16.
        tiny = np.float16(2.0 ** -24)
        values = np.random.default_rng(42).choice(np.array([0, tiny], dtype=np.float16), (1, 9, 9, 1))
        self._run((1, 9, 9, 1), np.float16, 'ADD', 0.0, {'window': [1, 3, 3, 1], 'strides': [1, 3, 3, 1]},
                  ie_device, temp_dir, values=values, expected_ops=('AvgPool',), tolerance=(0, 0))

    @pytest.mark.parametrize("body,init", [('LOGICAL_OR', False), ('STABLEHLO_AND', True), ('LOGICAL_AND', False),
                                           ('STABLEHLO_OR', True), ('ADD', False), ('MINIMUM', True)])
    @pytest.mark.parametrize("attrs", [_NHWC_POOL, {'window': [2, 2, 2, 2], 'padding': [[0, 0], [1, 0], [0, 0],
                                                                                         [0, 0]]}])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_bool(self, body, init, attrs, ie_device, precision, temp_dir):
        self._run((2, 8, 8, 3), np.bool_, body, init, attrs, ie_device, temp_dir)

    @pytest.mark.parametrize("shape,attrs", [
        # one windowed dimension and three others, which are folded into the channel dimension of the pool
        ((2, 8, 5, 3), {'window': [1, 3, 1, 1], 'strides': [1, 2, 1, 1]}),
        # windows on the trailing dimensions: no transpose needed
        ((1, 3, 8, 8), {'window': [1, 1, 2, 3], 'strides': [1, 1, 2, 1]}),
    ])
    @pytest.mark.parametrize("body,init,pool", [('MAXIMUM', -np.inf, 'MaxPool'), ('ADD', 0.0, 'AvgPool')])
    @pytest.mark.parametrize("dynamic_batch", [False, True])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_pool_layouts(self, shape, attrs, body, init, pool, dynamic_batch, ie_device,
                                                  precision, temp_dir):
        if dynamic_batch and ie_device == 'NPU':
            pytest.skip("NPU does not support dynamic shapes")
        self._run(shape, np.float32, body, init, attrs, ie_device, temp_dir, dynamic_batch=dynamic_batch,
                  expected_ops=(pool,))

    @pytest.mark.parametrize("init_shape", [(), (1,)])
    @pytest.mark.parametrize("dynamic_batch", [False, True])
    @pytest.mark.parametrize("body", ['MAXIMUM', 'STABLEHLO_ADD'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_shapes(self, init_shape, dynamic_batch, body, ie_device, precision, temp_dir):
        if dynamic_batch and ie_device == 'NPU':
            pytest.skip("NPU does not support dynamic shapes")
        self._run((2, 8, 8, 3), np.float32, body, 0.0, {'window': [1, 2, 2, 1], 'strides': [1, 2, 2, 1],
                                                        'base_dilations': [1, 1, 2, 1]},
                  ie_device, temp_dir, init_shape=init_shape, dynamic_batch=dynamic_batch)

    @pytest.mark.parametrize("dtype,body,attrs,message", [
        (np.float32, 'SUB', _NHWC_POOL, r"unsupported body region \(SUB\)"),
        (np.float32, 'ADD_TWICE', _NHWC_POOL, r"unsupported body region \(body with 2 operators\)"),
        (np.int32, 'STABLEHLO_AND', _NHWC_POOL, r"AND bodies are supported for boolean data only"),
        (np.float32, 'MAXIMUM', {'window': [1, 10, 2, 1]}, r"is larger than the padded input"),
        (np.float32, 'MAXIMUM', {'window': [2, 2]}, r"window_dimensions has 2 entries, expected 4"),
        # sizes derived from the attributes that overflow int64 or exceed the int32 range of TFLite dimensions
        (np.float32, 'MAXIMUM', {'window': [1, 3, 1, 1], 'window_dilations': [1, 2 ** 62, 1, 1]},
         r"is larger than the padded input"),
        (np.int32, 'ADD', {'window': [1, 1, 1, 1], 'base_dilations': [1, 2 ** 62, 1, 1]},
         r"base dilation 4611686018427387904 of dimension 1 \(size 8\) gives a size that overflows"),
        (np.float32, 'MAXIMUM', {'window': [1, 2, 1, 1], 'padding': [[0, 0], [0, 2 ** 40], [0, 0], [0, 0]]},
         r"padding \[0, 1099511627776\] of dimension 1 gives a size that overflows or exceeds 2147483647"),
        (np.float32, 'ADD', {'window': [1, 1, 1, 1], 'padding': [[0, 0], [2 ** 63 - 1, 2 ** 63 - 1], [0, 0], [0, 0]]},
         r"gives a size that overflows or exceeds 2147483647"),
        (np.float32, 'ADD', {'window': [1, 1, 1, 1], 'padding': [[0, 0], [-2 ** 63, 0], [0, 0], [0, 0]]},
         r"negative padding removes all elements of dimension 1"),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_reduce_window_unsupported(self, dtype, body, attrs, message, ie_device, precision, temp_dir):
        body_ops = 2 if body == 'ADD_TWICE' else 1
        body = 'ADD' if body == 'ADD_TWICE' else body
        model_path = os.path.join(temp_dir, 'stablehlo_reduce_window_unsupported.tflite')
        fb_utils.write_model(build_stablehlo_reduce_window_model((1, 8, 8, 2), dtype, body, 0, attrs,
                                                                 body_ops=body_ops), model_path)
        with pytest.raises(Exception, match=message):
            ov.Core().read_model(model_path)
