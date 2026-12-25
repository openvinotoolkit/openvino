# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import time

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
_DIRECTIONS = {
    'EQ': schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_EQ,
    'NE': schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_NE,
    'GE': schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_GE,
    'GT': schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_GT,
    'LE': schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_LE,
    'LT': schema_fb.StablehloComparisonDirection.STABLEHLO_COMPARISON_DIRECTION_LT,
}
_COMPARE_TYPES = {
    'FLOAT': schema_fb.StablehloComparisonType.STABLEHLO_COMPARISON_TYPE_FLOAT,
    'TOTALORDER': schema_fb.StablehloComparisonType.STABLEHLO_COMPARISON_TYPE_FLOAT_TOTAL_ORDER,
    'SIGNED': schema_fb.StablehloComparisonType.STABLEHLO_COMPARISON_TYPE_SIGNED,
    'UNSIGNED': schema_fb.StablehloComparisonType.STABLEHLO_COMPARISON_TYPE_UNSIGNED,
}


class _ModelBuilder:
    """Builds a TFLite model with one STABLEHLO_SORT op (subgraph 0) and its comparator (subgraph 1)."""

    def __init__(self):
        self.model = schema_fb.ModelT()
        self.model.version = 3
        self.model.description = "STABLEHLO_SORT test model"
        self.model.buffers = [schema_fb.BufferT()]
        self.model.operatorCodes = []
        self.codes = {}

    def subgraph(self, name):
        subgraph = schema_fb.SubGraphT()
        subgraph.name = name
        subgraph.tensors, subgraph.inputs, subgraph.outputs, subgraph.operators = [], [], [], []
        return subgraph

    def tensor(self, subgraph, shape, dtype, data=None):
        buffer = schema_fb.BufferT()
        if data is not None:
            buffer.data = np.ascontiguousarray(data, dtype=dtype).view(np.uint8).ravel().tolist()
        self.model.buffers.append(buffer)
        tensor = schema_fb.TensorT()
        tensor.shape = list(shape)
        tensor.type = _TENSOR_TYPES[dtype]
        tensor.buffer = len(self.model.buffers) - 1
        tensor.name = f"tensor_{len(subgraph.tensors)}".encode()
        subgraph.tensors.append(tensor)
        return len(subgraph.tensors) - 1

    def operator(self, subgraph, code, inputs, outputs, options2_type=None, options2=None):
        if code not in self.codes:
            opcode = schema_fb.OperatorCodeT()
            opcode.builtinCode = code
            opcode.deprecatedBuiltinCode = min(code, _OPS.PLACEHOLDER_FOR_GREATER_OP_CODES)
            opcode.version = 1
            self.codes[code] = len(self.model.operatorCodes)
            self.model.operatorCodes.append(opcode)
        op = schema_fb.OperatorT()
        op.opcodeIndex = self.codes[code]
        op.inputs = list(inputs)
        op.outputs = list(outputs)
        if options2 is not None:
            op.builtinOptions2Type = options2_type
            op.builtinOptions2 = options2
        subgraph.operators.append(op)


class _Region:
    """Helpers that add scalar ops to the comparator subgraph and return the output tensor index."""

    def __init__(self, builder, subgraph):
        self.builder, self.subgraph = builder, subgraph

    def op(self, code, inputs, dtype=np.bool_, options2_type=None, options2=None):
        output = self.builder.tensor(self.subgraph, [], dtype)
        self.builder.operator(self.subgraph, code, inputs, [output], options2_type, options2)
        return output

    def compare(self, direction, compare_type, lhs, rhs):
        options = schema_fb.StablehloCompareOptionsT()
        options.comparisonDirection = _DIRECTIONS[direction]
        options.compareType = _COMPARE_TYPES[compare_type]
        return self.op(_OPS.STABLEHLO_COMPARE, [lhs, rhs], np.bool_, schema_fb.BuiltinOptions2.StablehloCompareOptions,
                       options)

    def canonicalize(self, x, dtype):
        # JAX sort comparators map -0 to +0 and every NaN to the canonical NaN before the comparison.
        zero = self.builder.tensor(self.subgraph, [], dtype, np.zeros([], dtype))
        is_zero = self.op(_OPS.EQUAL, [x, zero])
        no_negative_zero = self.op(_OPS.SELECT_V2, [is_zero, zero, x], dtype)
        is_nan = self.op(_OPS.NOT_EQUAL, [x, x])
        nan = self.builder.tensor(self.subgraph, [], dtype, np.full([], np.nan, dtype))
        return self.op(_OPS.SELECT_V2, [is_nan, nan, no_negative_zero], dtype)

    def canonicalize_zero(self, x, dtype, zero=0.0):
        is_zero = self.op(_OPS.EQUAL, [x, self.builder.tensor(self.subgraph, [], dtype, np.zeros([], dtype))])
        zero = self.builder.tensor(self.subgraph, [], dtype, np.full([], zero, dtype))
        return self.op(_OPS.SELECT_V2, [is_zero, zero, x], dtype)

    def canonicalize_nan(self, x, dtype, nan=np.nan):
        is_nan = self.op(_OPS.NOT_EQUAL, [x, x])
        nan = self.builder.tensor(self.subgraph, [], dtype, np.full([], nan, dtype))
        return self.op(_OPS.SELECT_V2, [is_nan, nan, x], dtype)


def build_stablehlo_sort_model(operands, dimension, is_stable, comparator):
    """operands: list of (shape, dtype, constant data or None). comparator(region, params, dtypes) returns the
    comparator result tensor; params are the 2N scalar region inputs (lhs_0, rhs_0, lhs_1, rhs_1, ...)."""
    builder = _ModelBuilder()
    main = builder.subgraph(b"main")
    inputs = []
    for shape, dtype, data in operands:
        inputs.append(builder.tensor(main, shape, dtype, data))
        if data is None:
            main.inputs.append(inputs[-1])
    main.outputs = [builder.tensor(main, shape, dtype) for shape, dtype, _ in operands]

    comparator_graph = builder.subgraph(b"comparator")
    dtypes = [dtype for _, dtype, _ in operands]
    params = [builder.tensor(comparator_graph, [], dtype) for dtype in dtypes for _ in range(2)]
    comparator_graph.inputs = list(params)
    comparator_graph.outputs = [comparator(_Region(builder, comparator_graph), params, dtypes)]

    options = schema_fb.StablehloSortOptionsT()
    options.dimension = dimension
    options.isStable = is_stable
    options.comparatorSubgraphIndex = 1
    builder.operator(main, _OPS.STABLEHLO_SORT, inputs, main.outputs, schema_fb.BuiltinOptions2.StablehloSortOptions,
                     options)
    builder.model.subgraphs = [main, comparator_graph]
    return builder.model


def tfl_comparator(code, operand=0, swap=False):
    def build(region, params, dtypes):
        lhs, rhs = params[2 * operand], params[2 * operand + 1]
        return region.op(code, [rhs, lhs] if swap else [lhs, rhs])
    return build


def stablehlo_comparator(direction, compare_type, operand=0):
    def build(region, params, dtypes):
        return region.compare(direction, compare_type, params[2 * operand], params[2 * operand + 1])
    return build


def lexicographic_comparator(keys, jax_style=False):
    """keys: list of (operand, 'LT'|'GT'), most significant first. TFL LESS/GREATER/EQUAL, or (jax_style) the
    comparator emitted for JAX lax.sort: canonicalized float keys compared with TOTALORDER."""
    def build(region, params, dtypes):
        def side(operand):
            lhs, rhs = params[2 * operand], params[2 * operand + 1]
            if jax_style and np.issubdtype(dtypes[operand], np.floating):
                return region.canonicalize(lhs, dtypes[operand]), region.canonicalize(rhs, dtypes[operand]), True
            return lhs, rhs, False

        def less(operand, direction):
            lhs, rhs, total_order = side(operand)
            if total_order:
                return region.compare(direction, 'TOTALORDER', lhs, rhs), (lhs, rhs, True)
            return region.op(_OPS.LESS if direction == 'LT' else _OPS.GREATER, [lhs, rhs]), (lhs, rhs, False)

        result, _ = less(*keys[-1])
        for operand, direction in reversed(keys[:-1]):
            key, (lhs, rhs, total_order) = less(operand, direction)
            equal = region.compare('EQ', 'TOTALORDER', lhs, rhs) if total_order else region.op(_OPS.EQUAL, [lhs, rhs])
            result = region.op(_OPS.LOGICAL_OR, [key, region.op(_OPS.LOGICAL_AND, [equal, result])])
        return result
    return build


def nan_canonicalized_comparator(direction, operand=0):
    """TOTALORDER key whose float arguments map every NaN to the canonical +NaN (zeros keep their sign)."""
    def build(region, params, dtypes):
        lhs, rhs = params[2 * operand], params[2 * operand + 1]
        if np.issubdtype(dtypes[operand], np.floating):
            lhs, rhs = region.canonicalize_nan(lhs, dtypes[operand]), region.canonicalize_nan(rhs, dtypes[operand])
        return region.compare(direction, 'TOTALORDER', lhs, rhs)
    return build


def mixed_mode_comparator(key_type, equal_type):
    """Two-key lexicographic comparator whose tie test on key 0 uses another compare type than the key."""
    def build(region, params, dtypes):
        key = region.compare('LT', key_type, params[0], params[1])
        equal = region.compare('EQ', equal_type, params[0], params[1])
        return region.op(_OPS.LOGICAL_OR, [key, region.op(_OPS.LOGICAL_AND,
                                                          [equal, region.op(_OPS.LESS, [params[2], params[3]])])])
    return build


def negative_nan_comparator(region, params, dtypes):
    negative_nan = np.copysign(np.array(np.nan, dtypes[0]), np.array(-1, dtypes[0]))
    return region.compare('LT', 'TOTALORDER', region.canonicalize_nan(params[0], dtypes[0], negative_nan),
                          region.canonicalize_nan(params[1], dtypes[0], negative_nan))


def asymmetric_zero_comparator(region, params, dtypes):
    # lhs zeros -> +0, rhs zeros -> -0
    lhs = region.canonicalize_nan(region.canonicalize_zero(params[0], dtypes[0], 0.0), dtypes[0])
    rhs = region.canonicalize_nan(region.canonicalize_zero(params[1], dtypes[0], -0.0), dtypes[0])
    return region.compare('LT', 'TOTALORDER', lhs, rhs)


def asymmetric_nan_comparator(region, params, dtypes):
    # lhs NaNs -> the canonical NaN, rhs NaNs -> a NaN with another payload
    payload_nan = np.array(0x7FC00001, np.uint32).view(np.float32).astype(dtypes[0])
    return region.compare('LT', 'TOTALORDER', region.canonicalize_nan(params[0], dtypes[0]),
                          region.canonicalize_nan(params[1], dtypes[0], payload_nan))


def _total_order_key(x):
    """Raw IEEE totalOrder as an integer key, from the bit pattern (NaNs are ordered by sign and payload)."""
    bits = np.ascontiguousarray(x).view(np.int32 if x.dtype == np.float32 else np.int16).astype(np.int64)
    return np.where(bits < 0, bits ^ (0x7FFFFFFF if x.dtype == np.float32 else 0x7FFF), bits)


def stablehlo_sort_reference(inputs, axis, keys):
    """keys: list of (operand, descending, mode) most significant first; mode 'plain' (IEEE <, -0 == +0),
    'nan' (totalOrder after NaN -> +NaN, -0 < +0) or 'jax' (totalOrder after NaN -> +NaN and -0 -> +0). Stable
    lexicographic sort."""
    sort_keys = []
    for operand, descending, mode in keys:
        x = inputs[operand]
        if np.issubdtype(x.dtype, np.floating) and mode != 'plain':
            # the comparator itself maps every NaN to the canonical +NaN (and, JAX style, -0 to +0)
            x = np.where(np.isnan(x), np.array(np.nan, x.dtype), x)
            if mode == 'jax':
                x = np.where(x == 0, np.zeros_like(x), x)
            key = _total_order_key(x)
        else:
            key = x.astype(np.float64 if np.issubdtype(x.dtype, np.floating) else np.int64) + 0
        sort_keys.append(np.moveaxis(-key if descending else key, axis, -1))
    permutation = np.moveaxis(np.lexsort(sort_keys[::-1], axis=-1), -1, axis)
    return [np.take_along_axis(x, permutation, axis) for x in inputs]


def _nan_encodings(dtype):
    """NaNs that raw totalOrder distinguishes: +NaN with different payloads and negative NaNs."""
    if dtype == np.float32:
        bits = np.array([0x7FC00000, 0x7FC00001, 0x7FFFFFFF, 0xFFC00000, 0xFFC00001], dtype=np.uint32)
    else:
        bits = np.array([0x7E00, 0x7E01, 0x7FFF, 0xFE00, 0xFE01], dtype=np.uint16)
    return bits.view(dtype)


def _bits(x):
    return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[x.dtype.itemsize])


def _iota(shape, axis, dtype=np.int32):
    positions = np.arange(shape[axis]).reshape([-1 if d == axis else 1 for d in range(len(shape))])
    return np.broadcast_to(positions, shape).astype(dtype)


def _ties(rng, shape, dtype, levels=4):
    """Values with many duplicates on a 0.5 grid (exact in every tested type)."""
    return (rng.integers(-levels, levels + 1, shape) * (0.5 if np.issubdtype(dtype, np.floating) else 1)).astype(dtype)


def _special_floats(rng, shape, dtype):
    values = np.array([-np.inf, -2.0, -0.5, -0.0, 0.0, 0.5, 2.0, np.inf, np.nan], dtype=dtype)
    return rng.choice(values, shape).astype(dtype)


class TestTFLiteStableHLOSort:
    def _run(self, inputs, axis, is_stable, comparator, keys, ie_device, temp_dir, dimension=None, constants=(),
             expected_ops=(), dynamic_dims=()):
        operands = [(x.shape, x.dtype.type, x if i in constants else None) for i, x in enumerate(inputs)]
        model_path = os.path.join(temp_dir, 'stablehlo_sort.tflite')
        model_obj = build_stablehlo_sort_model(operands, axis if dimension is None else dimension, is_stable,
                                               comparator)
        # Dynamic dimensions of all (same-shaped) operands and outputs of the main graph.
        for tensor in model_obj.subgraphs[0].tensors if dynamic_dims else []:
            tensor.shapeSignature = [-1 if d in dynamic_dims else s for d, s in enumerate(tensor.shape)]
        fb_utils.write_model(model_obj, model_path)
        core = ov.Core()
        ov_model = core.read_model(model_path)
        op_types = [op.get_type_name() for op in ov_model.get_ordered_ops()]
        for op_type in expected_ops + (("TopK",) if inputs[0].shape[axis] > 1 else ()):
            assert op_type in op_types, f"Expected {op_type} in the converted model, got: {op_types}"

        # Sorted outputs are compared exactly, so do not let the plugin lower the inference precision; for the same
        # reason the FP16 compression of the precision fixture is not applied.
        config = {'INFERENCE_PRECISION_HINT': 'f32'} if ie_device in ('CPU', 'GPU') else {}
        compiled_model = core.compile_model(ov_model, ie_device, config)
        results = compiled_model([x for i, x in enumerate(inputs) if i not in constants])
        expected = stablehlo_sort_reference(inputs, axis, keys)
        for i, exp in enumerate(expected):
            out = results[compiled_model.output(i)]
            assert out.dtype == exp.dtype and out.shape == exp.shape
            if is_stable:
                mismatches = np.flatnonzero(_bits(out) != _bits(exp))
                assert mismatches.size == 0, (f"output {i} mismatch at flat positions {mismatches[:8]}: "
                                              f"{out.ravel()[mismatches[:8]]} vs {exp.ravel()[mismatches[:8]]}")
        if not is_stable:
            # the order of equal keys is implementation-defined: check the sorted keys and that every row of
            # the outputs is a permutation of the input row tuples
            for operand, _, _ in keys:
                out = results[compiled_model.output(operand)]
                assert np.array_equal(out, expected[operand]), f"sorted key {operand} mismatch"

            def rows(arrays):
                flat = [np.moveaxis(_bits(a), axis, -1).reshape(-1, a.shape[axis]).astype(np.uint64) for a in arrays]
                return [sorted(zip(*[f[r].tolist() for f in flat])) for r in range(flat[0].shape[0])]

            outputs = [results[compiled_model.output(i)] for i in range(len(inputs))]
            assert rows(outputs) == rows(inputs), "outputs are not a permutation of the input tuples"

    @pytest.mark.parametrize("dynamic_dims", [(1,), (0, 1)])
    @pytest.mark.parametrize("comparator,keys", [
        (tfl_comparator(_OPS.LESS), [(0, False, 'plain')]),
        (nan_canonicalized_comparator('GT'), [(0, True, 'nan')]),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_sort_dynamic(self, dynamic_dims, comparator, keys, ie_device, precision, temp_dir):
        # The sort dimension (and another one) is dynamic: k of TopK and the iota come from the runtime shape.
        if ie_device == 'NPU':
            pytest.skip("NPU does not support dynamic shapes")
        rng = np.random.default_rng(3)
        # NaN only with the total order (IEEE < is not a strict weak order with NaN).
        pool = [-np.inf, -2.0, -0.0, 0.0, 0.5, 3.0, np.inf] + ([np.nan] if keys[0][2] != 'plain' else [])
        values = rng.choice(np.array(pool, dtype=np.float32), (3, 9))
        payload = np.arange(27, dtype=np.int32).reshape(3, 9)
        self._run([values, payload], 1, True, comparator, keys, ie_device, temp_dir, dynamic_dims=dynamic_dims)

    @pytest.mark.parametrize("shape,dimension", [((3, 8), -1), ((8, 3), 0), ((2, 5, 7), 1), ((2, 5, 7), -2),
                                                 ((2, 5, 7), 0), ((4, 1), 1)])
    @pytest.mark.parametrize("comparator,descending", [
        (tfl_comparator(_OPS.LESS), False),
        (tfl_comparator(_OPS.GREATER), True),
        (tfl_comparator(_OPS.LESS, swap=True), True),
        (stablehlo_comparator('LT', 'FLOAT'), False),
        (nan_canonicalized_comparator('GT'), True),
    ])
    @pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_sort_values(self, shape, dimension, comparator, descending, dtype, ie_device, precision,
                                   temp_dir):
        rng = np.random.default_rng(42)
        values = (rng.permutation(np.prod(shape)) - np.prod(shape) // 2).reshape(shape)
        values = (values * 0.25).astype(dtype) if dtype != np.int32 else values.astype(dtype)
        axis = dimension % len(shape)
        self._run([values], axis, False, comparator, [(0, descending, 'plain')], ie_device, temp_dir,
                  dimension=dimension)

    @pytest.mark.parametrize("key_type", [np.float32, np.float16, np.int32, np.int8, np.uint8, np.bool_])
    @pytest.mark.parametrize("code,descending", [(_OPS.LESS, False), (_OPS.GREATER, True)])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_sort_stable_payloads(self, key_type, code, descending, ie_device, precision, temp_dir):
        # key with many ties plus f32 and i32 payloads; equal keys keep the input order
        rng = np.random.default_rng(42)
        keys = (rng.integers(0, 2, (3, 24)).astype(np.bool_) if key_type == np.bool_
                else _ties(rng, (3, 24), key_type))
        inputs = [keys, (rng.integers(-64, 64, (3, 24)) / 8).astype(np.float32),
                  rng.integers(-1000, 1000, (3, 24)).astype(np.int32)]
        self._run(inputs, 1, True, tfl_comparator(code), [(0, descending, 'plain')], ie_device, temp_dir)

    @pytest.mark.parametrize("index_type", [np.int32, np.int64])
    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_sort_argsort(self, index_type, axis, ie_device, precision, temp_dir):
        # argsort: the payload is a constant iota along the sort dimension; the key is the second operand
        rng = np.random.default_rng(42)
        keys = _ties(rng, (6, 9), np.float32)
        inputs = [_iota(keys.shape, axis, index_type), keys]
        self._run(inputs, axis, True, tfl_comparator(_OPS.LESS, operand=1), [(1, False, 'plain')], ie_device,
                  temp_dir, constants=(0,))

    @pytest.mark.parametrize("payload_type", [np.int8, np.uint8, np.int32, np.int64])
    @pytest.mark.parametrize("payload", ['iota', 'reversed', 'other_axis'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_sort_constant_payload(self, payload_type, payload, ie_device, precision, temp_dir):
        # A constant iota along the sort axis is replaced by the permutation; any other constant payload (reversed,
        # or an iota along another axis) must be gathered.
        rng = np.random.default_rng(5)
        keys = _ties(rng, (6, 9), np.float32)
        values = {'iota': _iota(keys.shape, 1, payload_type),
                  'reversed': _iota(keys.shape, 1, payload_type)[:, ::-1].copy(),
                  'other_axis': _iota(keys.shape, 0, payload_type)}[payload]
        self._run([values, keys], 1, True, tfl_comparator(_OPS.LESS, operand=1), [(1, False, 'plain')], ie_device,
                  temp_dir, constants=(0,))

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("direction", ['LT', 'GT'])
    @pytest.mark.parametrize("style", ['jax', 'nan'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_sort_total_order(self, dtype, direction, style, ie_device, precision, temp_dir):
        # NaN after +inf (ascending), -0 before +0 unless the comparator canonicalizes zeros
        rng = np.random.default_rng(42)
        inputs = [_special_floats(rng, (3, 32), dtype), _iota((3, 32), 1)]
        comparator = (lexicographic_comparator([(0, direction)], jax_style=True) if style == 'jax'
                      else nan_canonicalized_comparator(direction))
        self._run(inputs, 1, True, comparator, [(0, direction == 'GT', style)], ie_device, temp_dir,
                  expected_ops=("CumSum", "ScatterElementsUpdate"))

    @pytest.mark.parametrize("dtype", [np.float32, np.float16])
    @pytest.mark.parametrize("direction", ['LT', 'GT'])
    @pytest.mark.parametrize("style", ['jax', 'nan'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_sort_total_order_nan_encodings(self, dtype, direction, style, ie_device, precision, temp_dir):
        # Negative NaNs and NaN payloads: the comparator canonicalizes the NaNs first, so all NaNs tie and keep their
        # input order (raw totalOrder, which orders NaNs by sign and payload, is rejected).
        rng = np.random.default_rng(7)
        row = np.concatenate([_nan_encodings(dtype), np.array([-np.inf, -1.5, -0.0, 0.0, 2.0, np.inf], dtype)])
        values = np.stack([rng.permutation(row) for _ in range(3)])
        inputs = [values, _iota(values.shape, 1)]
        comparator = (lexicographic_comparator([(0, direction)], jax_style=True) if style == 'jax'
                      else nan_canonicalized_comparator(direction))
        self._run(inputs, 1, True, comparator, [(0, direction == 'GT', style)], ie_device, temp_dir)

    @pytest.mark.parametrize("keys,jax_style", [
        ([(0, 'LT'), (1, 'LT')], False),
        ([(0, 'GT'), (1, 'LT'), (2, 'GT')], False),
        ([(1, 'LT'), (0, 'GT')], False),
        ([(0, 'LT'), (1, 'LT')], True),
        ([(1, 'LT'), (0, 'LT')], True),
    ])
    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_sort_lexicographic(self, keys, jax_style, axis, ie_device, precision, temp_dir):
        rng = np.random.default_rng(42)
        shape = (20, 4) if axis == 0 else (4, 20)
        first = (_special_floats(rng, shape, np.float32) if jax_style
                 else rng.integers(0, 3, shape).astype(np.int32))
        inputs = [first, _ties(rng, shape, np.float32, levels=2), rng.integers(0, 2, shape).astype(np.int32),
                  _iota(shape, axis)]
        reference_keys = [(operand, direction == 'GT', 'jax' if jax_style else 'plain') for operand, direction in keys]
        self._run(inputs, axis, True, lexicographic_comparator(keys, jax_style), reference_keys, ie_device, temp_dir)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_sort_lexicographic_not_stable(self, ie_device, precision, temp_dir):
        rng = np.random.default_rng(42)
        unique = rng.permutation(60).reshape(3, 20).astype(np.int32)
        inputs = [(unique // 7).astype(np.int32), (unique % 7).astype(np.int32),
                  (rng.integers(-64, 64, (3, 20)) / 8).astype(np.float32)]
        self._run(inputs, 1, False, lexicographic_comparator([(0, 'LT'), (1, 'LT')]),
                  [(0, False, 'plain'), (1, False, 'plain')], ie_device, temp_dir)

    @pytest.mark.parametrize("comparator,message", [
        (tfl_comparator(_OPS.LESS_EQUAL), r"not a strict weak ordering"),
        (stablehlo_comparator('GE', 'FLOAT'), r"not a strict weak ordering"),
        (tfl_comparator(_OPS.NOT_EQUAL), r"unsupported comparator"),
        (lambda region, params, dtypes: region.op(_OPS.LESS, [region.op(_OPS.ABS, [params[0]], dtypes[0]),
                                                              region.op(_OPS.ABS, [params[1]], dtypes[0])]),
         r"unsupported comparator"),
        (lambda region, params, dtypes: region.op(_OPS.LESS, [params[0], params[3]]),
         r"not a comparison of lhs and rhs of one operand"),
        (lambda region, params, dtypes: region.op(_OPS.LOGICAL_OR, [region.op(_OPS.LESS, [params[0], params[1]]),
                                                                    region.op(_OPS.LESS, [params[2], params[3]])]),
         r"unsupported comparator"),
        (mixed_mode_comparator('TOTALORDER', 'FLOAT'), r"must use the compare type of its key comparison"),
        (mixed_mode_comparator('FLOAT', 'TOTALORDER'), r"must use the compare type of its key comparison"),
        (negative_nan_comparator, r"NaN canonicalization to a negative NaN is not supported"),
        (stablehlo_comparator('LT', 'TOTALORDER'), r"FLOAT_TOTAL_ORDER key on floating-point operand 0 without NaN"),
        (stablehlo_comparator('GT', 'TOTALORDER', operand=1), r"FLOAT_TOTAL_ORDER key on floating-point operand 1"),
        (asymmetric_zero_comparator, r"lhs and rhs of a key comparison are canonicalized differently"),
        (asymmetric_nan_comparator, r"lhs and rhs of a key comparison are canonicalized differently"),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_sort_unsupported_comparator(self, comparator, message, ie_device, precision, temp_dir):
        model_path = os.path.join(temp_dir, 'stablehlo_sort_unsupported.tflite')
        operands = [((2, 4), np.float32, None), ((2, 4), np.float32, None)]
        fb_utils.write_model(build_stablehlo_sort_model(operands, 1, True, comparator), model_path)
        with pytest.raises(Exception, match=message):
            ov.Core().read_model(model_path)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_sort_nested_canonicalization(self, ie_device, precision, temp_dir):
        # nested NaN canonicalizations are not a supported pattern and are rejected in bounded time
        def comparator(region, params, dtypes):
            def nested(x):
                for _ in range(30):
                    x = region.canonicalize_nan(x, dtypes[0])
                return x
            return region.compare('LT', 'TOTALORDER', nested(params[0]), nested(params[1]))

        model_path = os.path.join(temp_dir, 'stablehlo_sort_nested.tflite')
        fb_utils.write_model(build_stablehlo_sort_model([((2, 4), np.float32, None)], 1, True, comparator), model_path)
        core = ov.Core()
        start = time.perf_counter()
        with pytest.raises(Exception, match=r"unsupported comparator"):
            core.read_model(model_path)
        elapsed = time.perf_counter() - start
        assert elapsed < 5, f"rejecting the nested comparator took {elapsed:.1f} s"
