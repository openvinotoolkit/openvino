# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

import openvino as ov
import openvino.opset17 as ops
from openvino import PartialShape, Type
from openvino.opset15 import parameter


def make_inputs(dtype=Type.f32, state_dtype=Type.f32):
    return {
        "query": parameter([2, 5, 4, 16], name="query", dtype=dtype),
        "key": parameter([2, 5, 2, 16], name="key", dtype=dtype),
        "value": parameter([2, 5, 2, 32], name="value", dtype=dtype),
        "past_state": parameter([2, 2, 16, 32], name="past_state", dtype=state_dtype),
        "decay": parameter([2, 5, 2], name="decay", dtype=dtype),
        "beta": parameter([2, 5, 1], name="beta", dtype=dtype),
    }


def test_linear_attention_gated_delta():
    node = ops.linear_attention(**make_inputs(Type.f16, Type.f32), scale=0.25)

    assert node.get_type_name() == "LinearAttention"
    assert node.get_output_size() == 3
    assert node.get_output_element_type(0) == Type.f16
    assert node.get_output_element_type(1) == Type.f32
    assert node.get_output_partial_shape(0) == PartialShape([2, 5, 4, 32])
    assert node.get_output_partial_shape(1) == PartialShape([2, 2, 16, 32])
    assert node.get_output_partial_shape(2) == PartialShape([2, 5, 2, 16, 32])
    assert node.get_attributes() == {"update_rule": "gated_delta", "scale": 0.25}


def test_linear_attention_absent_inputs():
    inputs = make_inputs()
    # delta: no past_state and no decay; both become Shape{0} placeholders before beta.
    node = ops.linear_attention(inputs["query"], inputs["key"], inputs["value"], beta=inputs["beta"],
                                update_rule="delta")
    assert len(node.inputs()) == 6
    for position in (3, 4):
        placeholder = node.input_value(position).get_node()
        assert placeholder.get_type_name() == "Constant"
        assert list(placeholder.get_output_shape(0)) == [0]
    assert node.get_output_partial_shape(1) == PartialShape([2, 2, 16, 32])


def test_linear_attention_linear_rule_trailing_inputs_omitted():
    inputs = make_inputs()
    node = ops.linear_attention(inputs["query"], inputs["key"], inputs["value"], update_rule="linear")
    assert len(node.inputs()) == 3
    assert node.get_output_element_type(1) == Type.f32


def test_linear_attention_rejects_missing_decay():
    inputs = make_inputs()
    with pytest.raises(RuntimeError, match="decay"):
        ops.linear_attention(inputs["query"], inputs["key"], inputs["value"], beta=inputs["beta"])


def test_linear_attention_ir_round_trip(tmp_path):
    inputs = make_inputs()
    node = ops.linear_attention(**inputs)
    model = ov.Model(node.outputs(), list(inputs.values()), "la")
    xml = tmp_path / "la.xml"
    ov.save_model(model, xml, compress_to_fp16=False)

    restored = ov.Core().read_model(xml)
    la = [op for op in restored.get_ops() if op.get_type_name() == "LinearAttention"]
    assert len(la) == 1
    assert la[0].get_attributes() == {"update_rule": "gated_delta", "scale": 0.0}
    for i in range(3):
        assert restored.output(i).get_partial_shape() == model.output(i).get_partial_shape()


@pytest.mark.parametrize("device", ["CPU"])
def test_linear_attention_infer_linear_rule(device):
    # One token, one head, dk = dv = 1, zero state: output = scale * q * k * v.
    shape = [1, 1, 1, 1]
    query, key, value = (parameter(shape, name=n, dtype=Type.f32) for n in ("q", "k", "v"))
    node = ops.linear_attention(query, key, value, update_rule="linear", scale=2.0)
    model = ov.Model(node.outputs()[:2], [query, key, value], "la")
    compiled = ov.Core().compile_model(model, device)
    result = compiled([np.full(shape, 3.0, np.float32), np.full(shape, 0.5, np.float32),
                       np.full(shape, 4.0, np.float32)])
    assert np.allclose(result[0], 2.0 * 3.0 * 0.5 * 4.0)
    assert np.allclose(result[1], 0.5 * 4.0)
