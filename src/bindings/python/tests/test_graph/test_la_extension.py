# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from openvino import Core, save_model
from openvino.op import _LinearAttentionExtension

onnx = pytest.importorskip("onnx")
# A stray `onnx` directory on sys.path imports as a namespace package without the real API.
if not hasattr(onnx, "TensorProto"):
    pytest.skip("onnx package is not installed", allow_module_level=True)


def make_la_onnx(path):
    from onnx import TensorProto, helper

    node = helper.make_node(
        "LinearAttention",
        ["query", "key", "value", "past_state", "decay", "beta"],
        ["output", "present_state"],
        domain="com.microsoft",
        q_num_heads=4,
        kv_num_heads=2,
        update_rule="gated_delta",
        scale=0.3,
    )
    graph = helper.make_graph(
        [node],
        "la",
        [
            helper.make_tensor_value_info("query", TensorProto.FLOAT, [1, 3, 16]),
            helper.make_tensor_value_info("key", TensorProto.FLOAT, [1, 3, 8]),
            helper.make_tensor_value_info("value", TensorProto.FLOAT, [1, 3, 12]),
            helper.make_tensor_value_info("past_state", TensorProto.FLOAT, [1, 2, 4, 6]),
            helper.make_tensor_value_info("decay", TensorProto.FLOAT, [1, 3, 8]),
            helper.make_tensor_value_info("beta", TensorProto.FLOAT, [1, 3, 2]),
        ],
        [
            helper.make_tensor_value_info("output", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("present_state", TensorProto.FLOAT, None),
        ],
    )
    opsets = [helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
    model = helper.make_model(graph, opset_imports=opsets)
    onnx.save(model, path)


def test_la_ir_round_trip(tmp_path):
    onnx_path = str(tmp_path / "la.onnx")
    xml_path = str(tmp_path / "la.xml")
    make_la_onnx(onnx_path)

    core = Core()
    model = core.read_model(onnx_path)
    save_model(model, xml_path, compress_to_fp16=False)

    # Internal ops are not part of the public opsets, so the plain reader rejects them.
    with pytest.raises(RuntimeError, match="LinearAttention"):
        Core().read_model(xml_path)

    core.add_extension(_LinearAttentionExtension())
    restored = core.read_model(xml_path)
    la = next(op for op in restored.get_ordered_ops() if op.get_type_name() == "LinearAttention")
    attrs = la.get_attributes()
    assert (attrs["q_num_heads"], attrs["kv_num_heads"], attrs["update_rule"]) == (4, 2, "gated_delta")
    assert attrs["scale"] == pytest.approx(0.3)

    rng = np.random.default_rng(0)
    inputs = [
        rng.standard_normal((1, 3, 16), dtype=np.float32),
        rng.standard_normal((1, 3, 8), dtype=np.float32),
        rng.standard_normal((1, 3, 12), dtype=np.float32),
        rng.standard_normal((1, 2, 4, 6), dtype=np.float32),
        -rng.uniform(0, 1, (1, 3, 8)).astype(np.float32),
        rng.uniform(0, 1, (1, 3, 2)).astype(np.float32),
    ]
    expected = core.compile_model(model, "CPU")(inputs)
    actual = core.compile_model(restored, "CPU")(inputs)
    for ref, res in zip(expected.values(), actual.values()):
        np.testing.assert_allclose(res, ref, rtol=1e-6, atol=1e-6)
