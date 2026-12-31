# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os

import numpy as np
import pytest
from flatbuffers import flexbuffers
from tensorflow.lite.python import schema_py_generated as schema_fb
from tensorflow.lite.tools import flatbuffer_utils as fb_utils

import openvino as ov

test_params = [
    {'shape': [1, 3, 32], 'epsilon': 1e-6},
    {'shape': [2, 64], 'epsilon': 1e-5},
    {'shape': [1, 4, 8, 16], 'epsilon': 1e-6},
]

quantization_params = {
    'input_scale': 0.25,
    'input_zero_point': 3,
    'gamma_scale': 0.01,
    'gamma_zero_point': -7,
}


def _make_gamma(last_dim, seed=123):
    """Generate deterministic non-trivial gamma weights for testing."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.5, 2.0, [last_dim]).astype(np.float32)


def _make_quantization(scale, zero_point):
    quantization = schema_fb.QuantizationParametersT()
    quantization.scale = [float(scale)]
    quantization.zeroPoint = [int(zero_point)]
    quantization.quantizedDimension = 0
    return quantization


def _quantize(data, scale, zero_point):
    return np.rint(data / scale + zero_point).astype(np.int16)


def _dequantize(data, scale, zero_point):
    return (data.astype(np.float32) - zero_point) * scale


def _make_opcode(builtin):
    oc = schema_fb.OperatorCodeT()
    oc.builtinCode = builtin
    # builtinCode is widened to int32 in newer schemas; deprecated_builtin_code
    # must mirror it (or PLACEHOLDER_FOR_GREATER_OP_CODES for codes > 127).
    if builtin > 127:
        oc.deprecatedBuiltinCode = schema_fb.BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES
    else:
        oc.deprecatedBuiltinCode = builtin
    oc.version = 1
    return oc


def _build_rms_norm_decomposition_subgraph(input_shape, last_dim, model_buffers, opcode_index):
    """Build the rms_norm decomposition subgraph implementing
       out = (x / sqrt(mean(x^2, axis=-1, keepdims=True) + eps)) * gamma

    The subgraph has two Parameters (data, gamma) and one Result, matching the
    call-site signature of the parent STABLEHLO_COMPOSITE op so the fallback
    can splice it cleanly. Constants (axes, eps) live in model-level buffers
    appended to ``model_buffers``; ``opcode_index`` maps op names to indices in
    the model-level operatorCodes table.
    """
    # Constants live in model-level buffers — append and remember the indices.
    axes_buf = schema_fb.BufferT()
    axes_buf.data = list(np.array([len(input_shape) - 1], dtype=np.int32).tobytes())
    model_buffers.append(axes_buf)
    axes_buf_idx = len(model_buffers) - 1

    eps_buf = schema_fb.BufferT()
    eps_buf.data = list(np.array([0.0], dtype=np.float32).tobytes())  # rewritten below
    model_buffers.append(eps_buf)
    eps_buf_idx = len(model_buffers) - 1

    # Tensors (subgraph-local indices)
    def mk_tensor(name, shape, dtype, buf_idx):
        t = schema_fb.TensorT()
        t.shape = list(shape)
        t.type = dtype
        t.buffer = buf_idx
        t.name = name.encode()
        return t

    reduced_shape = list(input_shape)
    reduced_shape[-1] = 1

    t_data = mk_tensor("data", input_shape, schema_fb.TensorType.FLOAT32, 0)        # 0
    t_gamma = mk_tensor("gamma", [last_dim], schema_fb.TensorType.FLOAT32, 0)       # 1
    t_axes = mk_tensor("axes", [1], schema_fb.TensorType.INT32, axes_buf_idx)       # 2
    t_eps = mk_tensor("eps", [1], schema_fb.TensorType.FLOAT32, eps_buf_idx)        # 3
    t_sq = mk_tensor("sq", input_shape, schema_fb.TensorType.FLOAT32, 0)            # 4
    t_mean = mk_tensor("mean", reduced_shape, schema_fb.TensorType.FLOAT32, 0)      # 5
    t_mean_eps = mk_tensor("mean_eps", reduced_shape, schema_fb.TensorType.FLOAT32, 0)  # 6
    t_rms = mk_tensor("rms", reduced_shape, schema_fb.TensorType.FLOAT32, 0)        # 7
    t_norm = mk_tensor("norm", input_shape, schema_fb.TensorType.FLOAT32, 0)        # 8
    t_out = mk_tensor("decomp_out", input_shape, schema_fb.TensorType.FLOAT32, 0)   # 9

    def mk_op(opname, inputs, outputs, builtin_opts_type=0, builtin_opts=None):
        op = schema_fb.OperatorT()
        op.opcodeIndex = opcode_index[opname]
        op.inputs = inputs
        op.outputs = outputs
        op.builtinOptionsType = builtin_opts_type
        op.builtinOptions = builtin_opts
        return op

    # MEAN with keepdims=True
    reducer_opts = schema_fb.ReducerOptionsT()
    reducer_opts.keepDims = True

    add_opts = schema_fb.AddOptionsT()
    add_opts.fusedActivationFunction = schema_fb.ActivationFunctionType.NONE
    mul_opts = schema_fb.MulOptionsT()
    mul_opts.fusedActivationFunction = schema_fb.ActivationFunctionType.NONE
    div_opts = schema_fb.DivOptionsT()
    div_opts.fusedActivationFunction = schema_fb.ActivationFunctionType.NONE

    op_square = mk_op("SQUARE", [0], [4])
    op_mean = mk_op("MEAN", [4, 2], [5], schema_fb.BuiltinOptions.ReducerOptions, reducer_opts)
    op_add = mk_op("ADD", [5, 3], [6], schema_fb.BuiltinOptions.AddOptions, add_opts)
    op_sqrt = mk_op("SQRT", [6], [7])
    op_div = mk_op("DIV", [0, 7], [8], schema_fb.BuiltinOptions.DivOptions, div_opts)
    op_mul = mk_op("MUL", [8, 1], [9], schema_fb.BuiltinOptions.MulOptions, mul_opts)

    sg = schema_fb.SubGraphT()
    sg.name = b"odml.rms_norm_decomposition"
    sg.tensors = [t_data, t_gamma, t_axes, t_eps, t_sq, t_mean, t_mean_eps, t_rms, t_norm, t_out]
    sg.inputs = [0, 1]
    sg.outputs = [9]
    sg.operators = [op_square, op_mean, op_add, op_sqrt, op_div, op_mul]
    return sg, eps_buf_idx


def build_stablehlo_composite_rms_norm_model(input_shape, epsilon, composite_name="odml.rms_norm", quantized=False):
    """Build a TFLite flatbuffer model with a STABLEHLO_COMPOSITE op.

    ``composite_name`` selects the dispatch path in the frontend:
      * "odml.rms_norm" → exercises the hand-written translator that emits
        ov::decomposition::rms_norm.
      * any other value (e.g. "odml.rms_norm_fallback") → exercises the
        decomposition-subgraph fallback, which inlines the subgraph built below.

    Both paths must produce numerically equivalent results.

    The model has one dynamic input (data) and a constant gamma (non-trivial
    values). The decomposition subgraph implements the math equivalent of
    odml.rms_norm so the frontend's fallback path produces correct results
    when no hand-written translator is registered for the composite name.
    """
    last_dim = input_shape[-1]
    gamma_data = _make_gamma(last_dim)
    if quantized:
        gamma_data = _quantize(
            gamma_data,
            quantization_params['gamma_scale'],
            quantization_params['gamma_zero_point'],
        )

    model = schema_fb.ModelT()
    model.version = 3
    model.description = "StableHLO Composite RMS Norm test model"

    # Buffers: [0]=null, [1]=input (empty), [2]=gamma weights, [3]=output (empty)
    buf_null = schema_fb.BufferT()
    buf_input = schema_fb.BufferT()
    buf_gamma = schema_fb.BufferT()
    buf_output = schema_fb.BufferT()

    buf_gamma.data = list(gamma_data.tobytes())
    model.buffers = [buf_null, buf_input, buf_gamma, buf_output]

    # Operator codes: STABLEHLO_COMPOSITE for the parent op + the primitives
    # used by the decomposition subgraph.
    decomp_ops = ["SQUARE", "MEAN", "ADD", "SQRT", "DIV", "MUL"]
    model.operatorCodes = [_make_opcode(schema_fb.BuiltinOperator.STABLEHLO_COMPOSITE)]
    opcode_index = {}
    for name in decomp_ops:
        model.operatorCodes.append(_make_opcode(getattr(schema_fb.BuiltinOperator, name)))
        opcode_index[name] = len(model.operatorCodes) - 1

    # Tensor 0: input
    t_input = schema_fb.TensorT()
    t_input.shape = list(input_shape)
    t_input.type = schema_fb.TensorType.INT16 if quantized else schema_fb.TensorType.FLOAT32
    t_input.buffer = 1
    t_input.name = b"Input"
    if quantized:
        t_input.quantization = _make_quantization(
            quantization_params['input_scale'],
            quantization_params['input_zero_point'],
        )

    # Tensor 1: gamma (constant, non-trivial values to verify correct wiring)
    t_gamma = schema_fb.TensorT()
    t_gamma.shape = [last_dim]
    t_gamma.type = schema_fb.TensorType.INT16 if quantized else schema_fb.TensorType.FLOAT32
    t_gamma.buffer = 2
    t_gamma.name = b"gamma"
    if quantized:
        t_gamma.quantization = _make_quantization(
            quantization_params['gamma_scale'],
            quantization_params['gamma_zero_point'],
        )

    # Tensor 2: output
    t_output = schema_fb.TensorT()
    t_output.shape = list(input_shape)
    t_output.type = schema_fb.TensorType.FLOAT32
    t_output.buffer = 3
    t_output.name = b"RmsNormOutput"

    # STABLEHLO_COMPOSITE operator with odml.rms_norm options
    op = schema_fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0, 1]
    op.outputs = [2]
    op.builtinOptionsType = 0
    op.builtinOptions = None
    op.builtinOptions2Type = schema_fb.BuiltinOptions2.StableHLOCompositeOptions

    composite_opts = schema_fb.StableHLOCompositeOptionsT()
    composite_opts.name = composite_name
    composite_opts.decompositionSubgraphIndex = 1
    composite_opts.version = 1

    # Encode epsilon as FlexBuffer map
    fbb = flexbuffers.Builder()
    fbb.MapFromElements({"epsilon": float(epsilon)})
    composite_opts.compositeAttributes = list(fbb.Finish())
    composite_opts.compositeAttributesFormat = schema_fb.CustomOptionsFormat.FLEXBUFFERS
    op.builtinOptions2 = composite_opts

    # Main subgraph
    main_subgraph = schema_fb.SubGraphT()
    main_subgraph.tensors = [t_input, t_gamma, t_output]
    main_subgraph.inputs = [0]
    main_subgraph.outputs = [2]
    main_subgraph.operators = [op]
    main_subgraph.name = b"main"

    # Decomposition subgraph implementing the same math as odml.rms_norm.
    # Used by the frontend's fallback path when no hand-written translator
    # is registered for this composite_name.
    decomp_subgraph, eps_buf_idx = _build_rms_norm_decomposition_subgraph(
        input_shape, last_dim, model.buffers, opcode_index
    )
    # Write the actual epsilon value into the buffer reserved for it.
    model.buffers[eps_buf_idx].data = list(np.array([epsilon], dtype=np.float32).tobytes())

    model.subgraphs = [main_subgraph, decomp_subgraph]
    return model


def rms_norm_reference(input_data, gamma, epsilon):
    """Compute RMS normalization reference: x / sqrt(mean(x^2) + eps) * gamma."""
    mean_sq = np.mean(np.square(input_data), axis=-1, keepdims=True)
    rms = np.sqrt(mean_sq + epsilon)
    return (input_data / rms) * gamma


class TestTFLiteStableHLOCompositeRmsNorm:
    """Layer test for STABLEHLO_COMPOSITE rms_norm translation.

    Covers both the hand-written 'odml.rms_norm' translator (which emits
    ov::decomposition::rms_norm and is later fused by ov::pass::RMSFusion at
    plugin compile time) and the generic decomposition-subgraph fallback
    (triggered for any other composite_name; the frontend inlines the
    decomposition subgraph carried in the TFLite model).
    """

    def _run(self, composite_name, params, ie_device, precision, temp_dir, model_filename, quantized=False):
        shape = params['shape']
        epsilon = params['epsilon']

        # Build and write the TFLite model
        model_obj = build_stablehlo_composite_rms_norm_model(shape, epsilon, composite_name, quantized)
        model_path = os.path.join(temp_dir, model_filename)
        fb_utils.write_model(model_obj, model_path)

        # Load directly via OV frontend
        core = ov.Core()
        ov_model = core.read_model(model_path)

        # Both dispatch paths must lower to the canonical RMS-norm shape:
        # ReduceMean(x^2) followed by Add(eps) and a Multiply by gamma.
        # The square-root step is not asserted because the fallback path's
        # TFLite SQRT translator emits Power(x, 0.5) instead of a Sqrt op.
        # Numerical equivalence with the NumPy reference (below) is the
        # real correctness signal.
        op_types = [op.get_type_name() for op in ov_model.get_ordered_ops()]
        for required in ("ReduceMean", "Add", "Multiply"):
            assert required in op_types, (
                f"Expected {required} op in translated model, got: {op_types}"
            )

        # For non-FP32 precisions, exercise the FP16-compression IR round-trip
        # the standard CommonLayerTest._test pipeline applies: save with
        # compress_to_fp16=True and reload from disk before compile_model.
        # Without this step the precision parameter only loosens the tolerance
        # below and never validates the FP16 conversion path.
        if precision != 'FP32':
            ir_path = os.path.join(temp_dir, model_filename + '.xml')
            ov.save_model(ov_model, ir_path, compress_to_fp16=True)
            ov_model = core.read_model(ir_path)

        # Compile and infer
        config = {}
        if ie_device == 'GPU' and precision == 'FP32':
            config = {'INFERENCE_PRECISION_HINT': 'f32'}
        compiled_model = core.compile_model(ov_model, ie_device, config)

        # Generate random input
        rng = np.random.default_rng(42)
        gamma = _make_gamma(shape[-1])
        if quantized:
            input_data = rng.integers(-32, 33, shape, dtype=np.int16)
            reference_input = _dequantize(
                input_data,
                quantization_params['input_scale'],
                quantization_params['input_zero_point'],
            )
            gamma = _dequantize(
                _quantize(
                    gamma,
                    quantization_params['gamma_scale'],
                    quantization_params['gamma_zero_point'],
                ),
                quantization_params['gamma_scale'],
                quantization_params['gamma_zero_point'],
            )
        else:
            input_data = rng.uniform(-1.0, 1.0, shape).astype(np.float32)
            reference_input = input_data

        # Run OV inference
        result = compiled_model([input_data])
        ov_output = result[compiled_model.output(0)]

        # Compute reference
        expected = rms_norm_reference(reference_input, gamma, epsilon)

        # Compare
        custom_eps = 1e-4 if precision == 'FP32' else 5e-2
        assert np.allclose(ov_output, expected, atol=custom_eps), (
            f"RMS norm output mismatch. Max diff: {np.max(np.abs(ov_output - expected)):.2e}, "
            f"tolerance: {custom_eps:.2e}"
        )

    @pytest.mark.parametrize("params", test_params)
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_composite_rms_norm(self, params, ie_device, precision, temp_dir):
        """Exercise the hand-written 'odml.rms_norm' translator path."""
        self._run(
            composite_name="odml.rms_norm",
            params=params,
            ie_device=ie_device,
            precision=precision,
            temp_dir=temp_dir,
            model_filename='stablehlo_composite_rms_norm.tflite',
        )

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_composite_rms_norm_quantized(self, ie_device, precision, temp_dir):
        """Exercise dequantization of dynamic int16 data and constant int16 gamma."""
        self._run(
            composite_name="odml.rms_norm",
            params={'shape': [2, 16], 'epsilon': 1e-6},
            ie_device=ie_device,
            precision=precision,
            temp_dir=temp_dir,
            model_filename='stablehlo_composite_rms_norm_quantized.tflite',
            quantized=True,
        )

    @pytest.mark.parametrize("params", test_params)
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_composite_rms_norm_fallback(self, params, ie_device, precision, temp_dir):
        """Exercise the decomposition-subgraph fallback by using a composite_name
        the frontend has no hand-written translator for. The frontend must
        inline the decomposition subgraph and the result must still match the
        NumPy reference.
        """
        self._run(
            composite_name="odml.rms_norm_fallback",
            params=params,
            ie_device=ie_device,
            precision=precision,
            temp_dir=temp_dir,
            model_filename='stablehlo_composite_rms_norm_fallback.tflite',
        )


# odml.gated_delta_block: litert-torch `apply_gated_delta_block`.
# dims: B (batch), T (sequence), Hk (key heads), Hv (value heads), Dk (key head dim), Dv (value head dim).
gated_delta_block_params = [
    pytest.param({'dims': (1, 1, 4, 4, 16, 16), 'valid_lens': None, 'output_gate_type': None}, id='decode'),
    pytest.param({'dims': (1, 8, 2, 4, 16, 32), 'valid_lens': [5], 'output_gate_type': 'sigmoid'},
                 id='prefill_masked_gqa_sigmoid'),
    pytest.param({'dims': (2, 6, 2, 2, 32, 16), 'valid_lens': [6, 3], 'output_gate_type': None},
                 id='batch2_masked'),
    pytest.param({'dims': (2, 5, 2, 4, 16, 16), 'valid_lens': None, 'output_gate_type': 'silu'},
                 id='batch2_gqa_silu'),
    # Large activations with real head dims: a sum-based L2 norm and a naive softplus overflow in f16 here,
    # the decomposition (mean-based norm, relu(x) + log1p(exp(-|x|))) does not. Padded tokens are exactly zero.
    pytest.param({'dims': (1, 8, 2, 4, 128, 32), 'valid_lens': [3], 'output_gate_type': None,
                  'conv_scale': 60.0, 'a_shift': 30.0, 'zero_padding': True},
                 id='large_activations_zero_padding'),
]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def gated_delta_block_reference(inputs, constants, eps, norm_eps, output_gate_type):
    """NumPy (float64) reference of litert-torch `gated_delta_block`; padded steps (valid_mask == 0) are skipped.

    ``inputs`` holds conv_out, zba, recurrent_state and the optional valid_mask; ``constants`` holds a_log,
    dt_bias and norm_weight.
    """
    conv_out, zba, state = (inputs[name].astype(np.float64) for name in ('conv_out', 'zba', 'recurrent_state'))
    valid_mask = inputs.get('valid_mask')
    a_log, dt_bias, norm_weight = (constants[name] for name in ('a_log', 'dt_bias', 'norm_weight'))
    batch, seq_len, _ = conv_out.shape
    _, num_v_heads, head_k_dim, head_v_dim = state.shape
    value_dim = num_v_heads * head_v_dim
    key_dim = (conv_out.shape[-1] - value_dim) // 2
    num_k_heads = key_dim // head_k_dim

    query = conv_out[..., :key_dim].reshape(batch, seq_len, num_k_heads, head_k_dim)
    key = conv_out[..., key_dim:2 * key_dim].reshape(batch, seq_len, num_k_heads, head_k_dim)
    value = conv_out[..., 2 * key_dim:].reshape(batch, seq_len, num_v_heads, head_v_dim)
    z = zba[..., :value_dim].reshape(batch, seq_len, num_v_heads, head_v_dim)
    beta = _sigmoid(zba[..., value_dim:value_dim + num_v_heads])
    gate = -np.exp(a_log) * np.logaddexp(0.0, zba[..., value_dim + num_v_heads:] + dt_bias)

    def l2_normalize(x):
        return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)

    # GQA: value head h uses key head h // (Hv / Hk), like torch.repeat_interleave.
    group = num_v_heads // num_k_heads
    query = np.repeat(l2_normalize(query) / np.sqrt(head_k_dim), group, axis=2)
    key = np.repeat(l2_normalize(key), group, axis=2)

    new_state = state.copy()
    core = np.zeros((batch, seq_len, num_v_heads, head_v_dim))
    for b in range(batch):
        for t in range(seq_len):
            if valid_mask is not None and valid_mask[b, t] == 0:
                continue
            s = new_state[b] * np.exp(gate[b, t])[:, None, None]  # [Hv, Dk, Dv]
            delta = (value[b, t] - np.einsum('hkv,hk->hv', s, key[b, t])) * beta[b, t][:, None]
            s = s + np.einsum('hk,hv->hkv', key[b, t], delta)
            core[b, t] = np.einsum('hkv,hk->hv', s, query[b, t])
            new_state[b] = s

    normed = core / np.sqrt(np.mean(core * core, axis=-1, keepdims=True) + norm_eps) * norm_weight
    act = _sigmoid(z) if output_gate_type == 'sigmoid' else z * _sigmoid(z)
    out = normed * act
    if valid_mask is not None:
        out = out * (valid_mask != 0)[:, :, None, None]
    return out.reshape(batch, seq_len, value_dim).astype(np.float32), new_state.astype(np.float32)


def build_stablehlo_composite_gated_delta_block_model(dims, with_valid_mask, eps, norm_eps, output_gate_type,
                                                      constants):
    """Build a TFLite model with a single odml.gated_delta_block STABLEHLO_COMPOSITE op.

    conv_out, zba, recurrent_state and the optional valid_mask are model inputs; a_log, dt_bias and
    norm_weight are constants, as in exported models. The real decomposition subgraph is built around the
    `gated_delta_update` TFLite custom op, which the frontend cannot translate, so none is attached: the
    hand-written translator never reads it.
    """
    batch, seq_len, num_k_heads, num_v_heads, head_k_dim, head_v_dim = dims
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim

    model = schema_fb.ModelT()
    model.version = 3
    model.description = "StableHLO Composite gated delta block test model"
    model.buffers = [schema_fb.BufferT()]  # [0] is the empty sentinel buffer
    model.operatorCodes = [_make_opcode(schema_fb.BuiltinOperator.STABLEHLO_COMPOSITE)]

    tensors = []

    def add_tensor(name, shape, data=None):
        buffer_idx = 0
        if data is not None:
            buf = schema_fb.BufferT()
            buf.data = list(np.ascontiguousarray(data, dtype=np.float32).tobytes())
            model.buffers.append(buf)
            buffer_idx = len(model.buffers) - 1
        t = schema_fb.TensorT()
        t.shape = list(shape)
        t.type = schema_fb.TensorType.FLOAT32
        t.buffer = buffer_idx
        t.name = name.encode()
        tensors.append(t)
        return len(tensors) - 1

    conv_out = add_tensor("conv_out", [batch, seq_len, 2 * key_dim + value_dim])
    zba = add_tensor("zba", [batch, seq_len, value_dim + 2 * num_v_heads])
    a_log = add_tensor("a_log", [num_v_heads], constants['a_log'])
    dt_bias = add_tensor("dt_bias", [num_v_heads], constants['dt_bias'])
    norm_weight = add_tensor("norm_weight", [head_v_dim], constants['norm_weight'])
    state = add_tensor("recurrent_state", [batch, num_v_heads, head_k_dim, head_v_dim])
    op_inputs = [conv_out, zba, a_log, dt_bias, norm_weight, state]
    model_inputs = [conv_out, zba, state]
    if with_valid_mask:
        valid_mask = add_tensor("valid_mask", [batch, seq_len])
        op_inputs.append(valid_mask)
        model_inputs.append(valid_mask)
    out = add_tensor("GatedDeltaBlockOutput", [batch, seq_len, value_dim])
    new_state = add_tensor("NewRecurrentState", [batch, num_v_heads, head_k_dim, head_v_dim])

    op = schema_fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = op_inputs
    op.outputs = [out, new_state]
    op.builtinOptions2Type = schema_fb.BuiltinOptions2.StableHLOCompositeOptions
    composite_opts = schema_fb.StableHLOCompositeOptionsT()
    composite_opts.name = "odml.gated_delta_block"
    composite_opts.decompositionSubgraphIndex = -1
    composite_opts.version = 1
    attributes = {"mode": 0, "eps": float(eps), "norm_eps": float(norm_eps)}
    if output_gate_type is not None:  # litert-torch omits the attribute for the default silu gate
        attributes["output_gate_type"] = output_gate_type
    fbb = flexbuffers.Builder()
    fbb.MapFromElements(attributes)
    composite_opts.compositeAttributes = list(fbb.Finish())
    composite_opts.compositeAttributesFormat = schema_fb.CustomOptionsFormat.FLEXBUFFERS
    op.builtinOptions2 = composite_opts

    main_subgraph = schema_fb.SubGraphT()
    main_subgraph.tensors = tensors
    main_subgraph.inputs = model_inputs
    main_subgraph.outputs = [out, new_state]
    main_subgraph.operators = [op]
    main_subgraph.name = b"main"
    model.subgraphs = [main_subgraph]
    return model


class TestTFLiteStableHLOCompositeGatedDeltaBlock:
    """Layer test for the hand-written odml.gated_delta_block translator (GatedDeltaNet).

    Covers decode, masked prefill with padded tail tokens, GQA (Hv > Hk), both output gates and
    batch > 1, comparing the output and the new recurrent state with a NumPy reference.
    """

    @pytest.mark.parametrize("params", gated_delta_block_params)
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_stablehlo_composite_gated_delta_block(self, params, ie_device, precision, temp_dir):
        dims = params['dims']
        valid_lens = params['valid_lens']
        output_gate_type = params['output_gate_type']
        conv_scale = params.get('conv_scale', 1.0)
        a_shift = params.get('a_shift', 0.0)
        batch, seq_len, num_k_heads, num_v_heads, head_k_dim, head_v_dim = dims
        key_dim = num_k_heads * head_k_dim
        value_dim = num_v_heads * head_v_dim
        eps, norm_eps = 1e-6, 1e-5

        rng = np.random.default_rng(42)
        constants = {
            'a_log': rng.uniform(-1.0, 1.0, [num_v_heads]).astype(np.float32),
            'dt_bias': rng.uniform(-1.0, 1.0, [num_v_heads]).astype(np.float32),
            'norm_weight': rng.uniform(0.5, 1.5, [head_v_dim]).astype(np.float32),
        }
        inputs = {
            'conv_out': rng.uniform(-1.0, 1.0, [batch, seq_len, 2 * key_dim + value_dim]).astype(np.float32),
            'zba': rng.uniform(-2.0, 2.0, [batch, seq_len, value_dim + 2 * num_v_heads]).astype(np.float32),
            'recurrent_state': rng.uniform(-0.5, 0.5,
                                           [batch, num_v_heads, head_k_dim, head_v_dim]).astype(np.float32),
        }
        # `a` is the last third of zba.
        inputs['zba'][..., value_dim + num_v_heads:] += a_shift
        inputs['conv_out'] *= conv_scale
        valid_mask = None
        if valid_lens is not None:
            # Right padding; padded tokens keep random (non-zero) data and must not affect the result.
            valid_mask = (np.arange(seq_len)[None, :] < np.array(valid_lens)[:, None]).astype(np.float32)
            inputs['valid_mask'] = valid_mask
            if params.get('zero_padding'):
                # Padded positions are all zero, as the exported model produces for padded tokens.
                inputs['conv_out'] *= valid_mask[..., None]

        model_obj = build_stablehlo_composite_gated_delta_block_model(
            dims, valid_mask is not None, eps, norm_eps, output_gate_type, constants)
        model_path = os.path.join(temp_dir, 'stablehlo_composite_gated_delta_block.tflite')
        fb_utils.write_model(model_obj, model_path)

        core = ov.Core()
        ov_model = core.read_model(model_path)
        op_types = [op.get_type_name() for op in ov_model.get_ordered_ops()]
        assert op_types.count("GatedDeltaNet") == 1, f"Expected a single GatedDeltaNet op, got: {op_types}"

        if precision != 'FP32':
            ir_path = model_path + '.xml'
            ov.save_model(ov_model, ir_path, compress_to_fp16=True)
            ov_model = core.read_model(ir_path)
        # Keep FP32 inference exact on devices that default to a lower inference precision.
        config = {'INFERENCE_PRECISION_HINT': 'f32'} if precision == 'FP32' else {}
        compiled_model = core.compile_model(ov_model, ie_device, config)
        result = compiled_model(inputs)
        ov_out = result[compiled_model.output(0)]
        ov_state = result[compiled_model.output(1)]

        expected_out, expected_state = gated_delta_block_reference(inputs, constants, eps, norm_eps, output_gate_type)

        tolerance = 1e-4 if precision == 'FP32' else 5e-2
        for name, actual, expected in (("output", ov_out, expected_out), ("state", ov_state, expected_state)):
            assert np.allclose(actual, expected, atol=tolerance, rtol=tolerance), (
                f"gated delta block {name} mismatch. Max diff: {np.max(np.abs(actual - expected)):.2e}, "
                f"tolerance: {tolerance:.2e}"
            )
