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
    np.bool_: schema_fb.TensorType.BOOL,
}

_OPS = schema_fb.BuiltinOperator

# update_computation region: (region operator or None, NumPy equivalent).
# The LiteRT converter may emit the region operator as a STABLEHLO_* builtin or as the TFL builtin.
_REGIONS = {
    'assign': (None, lambda current, update: update),
    'keep': ('keep', lambda current, update: current),
    'add': (_OPS.ADD, np.add),
    'stablehlo_add': (_OPS.STABLEHLO_ADD, np.add),
    'mul': (_OPS.MUL, np.multiply),
    'stablehlo_multiply': (_OPS.STABLEHLO_MULTIPLY, np.multiply),
    'maximum': (_OPS.MAXIMUM, np.maximum),
    'stablehlo_maximum': (_OPS.STABLEHLO_MAXIMUM, np.maximum),
    'minimum': (_OPS.MINIMUM, np.minimum),
    'stablehlo_minimum': (_OPS.STABLEHLO_MINIMUM, np.minimum),
    'stablehlo_subtract': (_OPS.STABLEHLO_SUBTRACT, None),
    'two_ops': ('two_ops', None),
}


def _operator_code(code):
    opcode = schema_fb.OperatorCodeT()
    opcode.builtinCode = code
    opcode.deprecatedBuiltinCode = min(code, _OPS.PLACEHOLDER_FOR_GREATER_OP_CODES)
    opcode.version = 1
    return opcode


def build_stablehlo_scatter_model(operand_shape, indices, updates_shape, dtype, dims, region, const_indices=False):
    """Build a TFLite model with a single STABLEHLO_SCATTER op: scatter(operand, indices, updates) -> operand.
    dims = (update_window_dims, inserted_window_dims, scatter_dims_to_operand_dims, index_vector_dim).
    The update_computation region is subgraph 1 with inputs (current value, update value)."""
    model = schema_fb.ModelT()
    model.version = 3
    model.description = "STABLEHLO_SCATTER test model"
    model.buffers = [schema_fb.BufferT()]
    model.operatorCodes = [_operator_code(_OPS.STABLEHLO_SCATTER)]

    def make_tensor(name, shape, tensor_type, data=None):
        buffer = schema_fb.BufferT()
        if data is not None:
            buffer.data = np.ascontiguousarray(data).view(np.uint8).ravel().tolist()
        model.buffers.append(buffer)
        tensor = schema_fb.TensorT()
        tensor.shape = list(shape)
        tensor.type = tensor_type
        tensor.buffer = len(model.buffers) - 1
        tensor.name = name
        return tensor

    update_window_dims, inserted_window_dims, scatter_dims_to_operand_dims, index_vector_dim = dims
    options = schema_fb.StablehloScatterOptionsT()
    options.updateWindowDims = list(update_window_dims)
    options.insertedWindowDims = list(inserted_window_dims)
    options.scatterDimsToOperandDims = list(scatter_dims_to_operand_dims)
    options.indexVectorDim = index_vector_dim
    options.updateComputationSubgraphIndex = 1

    op = schema_fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0, 1, 2]
    op.outputs = [3]
    op.builtinOptions2Type = schema_fb.BuiltinOptions2.StablehloScatterOptions
    op.builtinOptions2 = options

    main = schema_fb.SubGraphT()
    main.tensors = [
        make_tensor(b"Operand", operand_shape, _TENSOR_TYPES[dtype]),
        make_tensor(b"Indices", indices.shape, _TENSOR_TYPES[indices.dtype.type],
                    indices if const_indices else None),
        make_tensor(b"Updates", updates_shape, _TENSOR_TYPES[dtype]),
        make_tensor(b"StablehloScatter", operand_shape, _TENSOR_TYPES[dtype]),
    ]
    main.inputs = [0, 2] if const_indices else [0, 1, 2]
    main.outputs = [3]
    main.operators = [op]
    main.name = b"main"

    region_op, _ = _REGIONS[region]
    body = schema_fb.SubGraphT()
    body.name = b"update_computation"
    body.tensors = [make_tensor(b"Current", [], _TENSOR_TYPES[dtype]), make_tensor(b"Update", [], _TENSOR_TYPES[dtype])]
    body.inputs = [0, 1]
    body.operators = []
    if region_op is None:
        body.outputs = [1]
    elif region_op == 'keep':
        body.outputs = [0]
    else:
        body.tensors.append(make_tensor(b"Result", [], _TENSOR_TYPES[dtype]))
        body.outputs = [2]
        code = _OPS.STABLEHLO_ADD if region_op == 'two_ops' else region_op
        model.operatorCodes.append(_operator_code(code))
        body_op = schema_fb.OperatorT()
        body_op.opcodeIndex = 1
        # Use both operand orders: (current, update) and (update, current).
        body_op.inputs = [1, 0] if region.endswith('maximum') else [0, 1]
        body_op.outputs = [2]
        if code in (_OPS.ADD, _OPS.MUL):
            body_op.builtinOptionsType = (schema_fb.BuiltinOptions.AddOptions if code == _OPS.ADD
                                          else schema_fb.BuiltinOptions.MulOptions)
            body_op.builtinOptions = schema_fb.AddOptionsT() if code == _OPS.ADD else schema_fb.MulOptionsT()
        body.operators = [body_op]
        if region_op == 'two_ops':
            body.tensors.append(make_tensor(b"Tmp", [], _TENSOR_TYPES[dtype]))
            body_op.outputs = [3]
            second_op = schema_fb.OperatorT()
            second_op.opcodeIndex = 1
            second_op.inputs = [3, 1]
            second_op.outputs = [2]
            body.operators.append(second_op)

    model.subgraphs = [main, body]
    return model


def stablehlo_scatter_reference(operand, indices, updates, dims, combine):
    """StableHLO scatter applied sequentially in row-major update order; out-of-bounds elements are skipped."""
    update_window_dims, inserted_window_dims, scatter_dims_to_operand_dims, index_vector_dim = dims
    result = operand.copy()
    update_scatter_dims = [d for d in range(updates.ndim) if d not in update_window_dims]
    window_operand_dims = [d for d in range(operand.ndim) if d not in inserted_window_dims]
    for update_index in np.ndindex(*updates.shape):
        scatter_index = [update_index[d] for d in update_scatter_dims]
        if index_vector_dim < indices.ndim:
            scatter_index.insert(index_vector_dim, slice(None))
            start = indices[tuple(scatter_index)]
        else:
            start = [indices[tuple(scatter_index)]]
        target = [0] * operand.ndim
        for k, d in enumerate(scatter_dims_to_operand_dims):
            target[d] = int(start[k])
        for j, d in enumerate(window_operand_dims):
            target[d] += update_index[update_window_dims[j]]
        if all(0 <= target[d] < operand.shape[d] for d in range(operand.ndim)):
            result[tuple(target)] = combine(result[tuple(target)], updates[update_index])
    return result


def _values(rng, shape, dtype):
    """Values that keep add/mul/max/min exact in every tested type, also with duplicate indices."""
    if dtype == np.bool_:
        return rng.integers(0, 2, shape).astype(np.bool_)
    if np.issubdtype(dtype, np.floating):
        return rng.choice(np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0]), shape).astype(dtype)
    return rng.integers(-5, 6, shape).astype(dtype)


# Index rows of [8, 16]: unique rows for assignment, duplicates for reductions, and out-of-bounds rows.
_ROWS = np.array([[5], [1], [6]], dtype=np.int32)
_ROWS_DUPLICATES = np.array([[5], [1], [5], [6], [1], [5]], dtype=np.int32)
_ROWS_OUT_OF_BOUNDS = np.array([[-1], [8], [3], [100000], [-2147483648], [7]], dtype=np.int32)
_JAX_ROW_DIMS = ([1], [0], [0], 1)  # x.at[i].op(v) on axis 0


class TestTFLiteStableHLOScatter:
    def _run(self, operand_shape, indices, updates_shape, dtype, dims, region, ie_device, temp_dir,
             const_indices=False, expected_ops=(), unexpected_ops=(), signatures=None, operand=None, updates=None):
        rng = np.random.default_rng(42)
        operand = _values(rng, operand_shape, dtype) if operand is None else operand
        updates = _values(rng, updates_shape, dtype) if updates is None else updates
        expected = stablehlo_scatter_reference(operand, indices, updates, dims, _REGIONS[region][1])

        model_path = os.path.join(temp_dir, 'stablehlo_scatter.tflite')
        model_obj = build_stablehlo_scatter_model(operand_shape, indices, updates_shape, dtype, dims, region,
                                                  const_indices)
        # signatures: {main graph tensor index: shape signature} for dynamic dimensions
        for tensor_index, signature in (signatures or {}).items():
            model_obj.subgraphs[0].tensors[tensor_index].shapeSignature = list(signature)
        fb_utils.write_model(model_obj, model_path)
        core = ov.Core()
        ov_model = core.read_model(model_path)
        op_types = [op.get_type_name() for op in ov_model.get_ordered_ops()]
        for op_type in expected_ops:
            assert op_type in op_types, f"Expected {op_type} in the converted model, got: {op_types}"
        for op_type in unexpected_ops:
            assert op_type not in op_types, f"Unexpected {op_type} in the converted model: {op_types}"

        # Duplicate-index reductions must be exact, so do not let the plugin lower the inference precision; for the
        # same reason the FP16 compression of the precision fixture is not applied.
        config = {'INFERENCE_PRECISION_HINT': 'f32'} if ie_device in ('CPU', 'GPU') else {}
        compiled_model = core.compile_model(ov_model, ie_device, config)
        inputs = [operand, updates] if const_indices else [operand, indices, updates]
        ov_output = compiled_model(inputs)[compiled_model.output(0)]
        assert ov_output.dtype == expected.dtype
        mismatches = np.flatnonzero(ov_output != expected)
        assert mismatches.size == 0, (
            f"STABLEHLO_SCATTER {region} mismatch at flat positions {mismatches[:8]}: "
            f"{ov_output.ravel()[mismatches[:8]]} vs {expected.ravel()[mismatches[:8]]}"
        )

    @pytest.mark.parametrize("region", ['assign', 'add'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_dynamic_scatter_dims(self, region, ie_device, precision, temp_dir):
        # The number of index rows (and update rows) is dynamic; out-of-bounds rows are included. Duplicate rows
        # only for the reduction (the order of duplicate assignments is implementation-defined).
        if ie_device == 'NPU':
            pytest.skip("NPU does not support dynamic shapes")
        indices = np.array([[3], [-1], [0], [9], [3 if region == 'add' else 5], [7]], dtype=np.int32)
        # main graph tensors: operand, indices, updates, result
        self._run((8, 16), indices, (indices.shape[0], 16), np.float32, _JAX_ROW_DIMS, region, ie_device, temp_dir,
                  signatures={1: [-1, 1], 2: [-1, 16]})

    @pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32])
    @pytest.mark.parametrize("region", ['assign', 'keep', 'add', 'stablehlo_add', 'mul', 'stablehlo_multiply',
                                        'maximum', 'stablehlo_maximum', 'minimum', 'stablehlo_minimum'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_rows(self, region, dtype, ie_device, precision, temp_dir):
        indices = _ROWS if region in ('assign', 'keep') else _ROWS_DUPLICATES
        self._run((8, 16), indices, (indices.shape[0], 16), dtype, _JAX_ROW_DIMS, region, ie_device, temp_dir)

    @pytest.mark.parametrize("region", ['assign', 'add', 'mul', 'maximum', 'minimum'])
    @pytest.mark.parametrize("index_type", [np.int32, np.int64])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_out_of_bounds(self, region, index_type, ie_device, precision, temp_dir):
        # Updates whose target is out of bounds are skipped.
        indices = _ROWS_OUT_OF_BOUNDS.astype(index_type)
        self._run((8, 16), indices, (indices.shape[0], 16), np.float32, _JAX_ROW_DIMS, region, ie_device, temp_dir)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_out_of_bounds_large_i64(self, ie_device, precision, temp_dir):
        # i64 indices outside the i32 range must be skipped, not wrapped into range. The indices are a constant
        # here because plugins may process i64 inputs as i32.
        indices = np.array([[2**32 + 3], [-1], [2**33 + 5], [0], [-(2**32) + 1], [7]], dtype=np.int64)
        self._run((8, 16), indices, (indices.shape[0], 16), np.float32, _JAX_ROW_DIMS, 'assign', ie_device,
                  temp_dir, const_indices=True)

    @pytest.mark.parametrize("indices,dims", [
        (_ROWS[:, 0], ([1], [0], [0], 1)),  # index_vector_dim == rank(indices): implicit index vector of size 1
        (_ROWS_DUPLICATES.T.copy(), ([1], [0], [0], 0)),  # index vector in the leading dimension
        (_ROWS_DUPLICATES.astype(np.int64), _JAX_ROW_DIMS),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_index_layout(self, indices, dims, ie_device, precision, temp_dir):
        num_updates = indices.size
        self._run((8, 16), indices, (num_updates, 16), np.float32, dims, 'add', ie_device, temp_dir)

    @pytest.mark.parametrize("operand_shape,indices,updates_shape,dims", [
        # element granular (index depth == rank), as emitted for element-wise scatters
        ((2, 3, 4), np.array([[0, 1, 2], [1, 2, 3], [0, 0, 0], [1, 2, 3], [1, 0, 1], [2, 0, 0], [1, -1, 0]],
                             dtype=np.int32), (7,), ([], [0, 1, 2], [0, 1, 2], 1)),
        # element granular with scatter_dims_to_operand_dims in a different order
        ((2, 3, 4), np.array([[0, 1, 2], [3, 0, 1], [2, 1, 0], [0, 1, 2]], dtype=np.int32), (4,),
         ([], [0, 1, 2], [2, 0, 1], 1)),
        # x[:, i, :] with the window dims trailing and leading in the updates
        ((4, 10, 6), np.array([[7], [2], [9], [2]], dtype=np.int32), (4, 4, 6), ([1, 2], [1], [1], 1)),
        ((4, 10, 6), np.array([[7], [2], [9], [2]], dtype=np.int32), (4, 4, 6), ([0, 2], [1], [1], 1)),
        # token write into a [1, 8, 32, 16] cache: x.at[:, :, pos].add(v), one position out of bounds
        ((1, 8, 32, 16), np.array([[3], [17], [40]], dtype=np.int32), (3, 1, 8, 16), ([1, 2, 3], [2], [2], 1)),
        # partial windows x.at[i, j:j + 3], including a window that crosses the operand edge
        ((6, 8), np.array([[1, 2], [4, 6], [-1, 0], [5, 0]], dtype=np.int32), (4, 3), ([1], [0], [0, 1], 1)),
        # batching dims expanded into an iota index column: out[b, idx[b, n]] op= upd[b, n]
        ((2, 5, 3), np.array([[[0, 4], [0, 1], [0, 3], [0, 1]], [[1, 0], [1, 2], [1, 0], [1, 4]]], dtype=np.int32),
         (2, 4, 3), ([2], [0, 1], [0, 1], 2)),
    ])
    @pytest.mark.parametrize("region", ['add', 'stablehlo_maximum'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_patterns(self, operand_shape, indices, updates_shape, dims, region,
                                        ie_device, precision, temp_dir):
        self._run(operand_shape, indices, updates_shape, np.float32, dims, region, ie_device, temp_dir)

    @pytest.mark.parametrize("operand_shape,indices,updates_shape,dims", [
        ((2, 3, 4), np.array([[0, 1, 2], [1, 2, 3], [0, 0, 0], [1, 0, 1], [2, 0, 0], [1, -1, 0]], dtype=np.int32),
         (6,), ([], [0, 1, 2], [0, 1, 2], 1)),
        ((4, 10, 6), np.array([[7], [2], [9]], dtype=np.int32), (4, 3, 6), ([0, 2], [1], [1], 1)),
        ((1, 8, 32, 16), np.array([[3], [17], [40]], dtype=np.int32), (3, 1, 8, 16), ([1, 2, 3], [2], [2], 1)),
        ((6, 8), np.array([[1, 2], [4, 6], [-1, 0], [5, 0]], dtype=np.int32), (4, 3), ([1], [0], [0, 1], 1)),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_patterns_assign(self, operand_shape, indices, updates_shape, dims,
                                               ie_device, precision, temp_dir):
        self._run(operand_shape, indices, updates_shape, np.float32, dims, 'assign', ie_device, temp_dir)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_spec_example(self, ie_device, precision, temp_dir):
        # Example from the StableHLO specification (i64 data, partial windows, one out-of-bounds index).
        indices = np.array([[[0, 2], [1, 0], [2, 1]], [[0, 1], [1, 0], [0, 9]]], dtype=np.int64)
        self._run((3, 4, 2), indices, (2, 3, 2, 2), np.int64, ([2, 3], [0], [1, 0], 2), 'stablehlo_add',
                  ie_device, temp_dir)

    @pytest.mark.parametrize("region", ['assign', 'add'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_constant_indices(self, region, ie_device, precision, temp_dir):
        # In-bounds constant indices need no out-of-bounds handling.
        indices = _ROWS if region == 'assign' else _ROWS_DUPLICATES
        self._run((8, 16), indices, (indices.shape[0], 16), np.float32, _JAX_ROW_DIMS, region, ie_device, temp_dir,
                  const_indices=True, unexpected_ops=("Pad", "Select", "Slice"))

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_constant_indices_out_of_bounds(self, ie_device, precision, temp_dir):
        self._run((8, 16), _ROWS_OUT_OF_BOUNDS, (6, 16), np.float32, _JAX_ROW_DIMS, 'assign', ie_device, temp_dir,
                  const_indices=True, expected_ops=("Pad",))

    @pytest.mark.parametrize("region", ['assign', 'stablehlo_add', 'stablehlo_multiply', 'maximum'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_bool(self, region, ie_device, precision, temp_dir):
        indices = _ROWS_OUT_OF_BOUNDS if region == 'assign' else _ROWS_DUPLICATES
        self._run((8, 16), indices, (indices.shape[0], 16), np.bool_, _JAX_ROW_DIMS, region, ie_device, temp_dir)

    @pytest.mark.parametrize("region", ['add', 'stablehlo_add'])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_bool_many_duplicates(self, region, ie_device, precision, temp_dir):
        # Boolean add is logical or: 256 true updates of one false row must give true, not wrap to false as a count
        # of updates held in 8 bits would.
        indices = np.full((256, 1), 5, dtype=np.int32)
        operand = np.zeros((8, 16), dtype=np.bool_)
        updates = np.ones((256, 16), dtype=np.bool_)
        self._run((8, 16), indices, updates.shape, np.bool_, _JAX_ROW_DIMS, region, ie_device, temp_dir,
                  operand=operand, updates=updates)

    @pytest.mark.parametrize("region,message", [
        ('stablehlo_subtract', r"unsupported update_computation region \(STABLEHLO_SUBTRACT\)"),
        ('two_ops', r"unsupported update_computation region \(region with 2 operators\)"),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_unsupported_region(self, region, message, ie_device, precision, temp_dir):
        model_path = os.path.join(temp_dir, 'stablehlo_scatter_unsupported.tflite')
        fb_utils.write_model(build_stablehlo_scatter_model((8, 16), _ROWS, (3, 16), np.float32, _JAX_ROW_DIMS, region),
                             model_path)
        with pytest.raises(Exception, match=message):
            ov.Core().read_model(model_path)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_scatter_dynamic_operand_rejected(self, ie_device, precision, temp_dir):
        # The operand shape must be static (the out-of-bounds guard and the index layout use its dimensions).
        model_obj = build_stablehlo_scatter_model((8, 16), _ROWS, (3, 16), np.float32, _JAX_ROW_DIMS, 'assign')
        model_obj.subgraphs[0].tensors[0].shapeSignature = [-1, 16]
        model_path = os.path.join(temp_dir, 'stablehlo_scatter_dynamic_operand.tflite')
        fb_utils.write_model(model_obj, model_path)
        with pytest.raises(Exception, match=r"the operand must have a static shape"):
            ov.Core().read_model(model_path)
