# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from openvino import Core, save_model
from openvino.op import _MultiHeadLatentAttentionExtension

onnx = pytest.importorskip("onnx")
# A stray `onnx` directory on sys.path imports as a namespace package without the real API.
if not hasattr(onnx, "TensorProto"):
    pytest.skip("onnx package is not installed", allow_module_level=True)


def make_mla_onnx(path):
    from onnx import TensorProto, helper

    node = helper.make_node(
        "MultiHeadLatentAttention",
        ["query", "key", "", "seqlens_k", "total_sequence_length"],
        ["output", "present_kv"],
        domain="com.microsoft",
        num_heads=2,
        scale=0.3,
        v_head_size=4,
        v_offset=2,
    )
    graph = helper.make_graph(
        [node],
        "mla",
        [
            helper.make_tensor_value_info("query", TensorProto.FLOAT, [1, 3, 16]),
            helper.make_tensor_value_info("key", TensorProto.FLOAT, [1, 3, 8]),
            helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("total_sequence_length", TensorProto.INT32, [1]),
        ],
        [
            helper.make_tensor_value_info("output", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("present_kv", TensorProto.FLOAT, None),
        ],
    )
    opsets = [helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
    model = helper.make_model(graph, opset_imports=opsets)
    onnx.save(model, path)


def test_mla_ir_round_trip(tmp_path):
    onnx_path = str(tmp_path / "mla.onnx")
    xml_path = str(tmp_path / "mla.xml")
    make_mla_onnx(onnx_path)

    core = Core()
    model = core.read_model(onnx_path)
    save_model(model, xml_path, compress_to_fp16=False)

    # Internal ops are not part of the public opsets, so the plain reader rejects them.
    with pytest.raises(RuntimeError, match="MultiHeadLatentAttention"):
        Core().read_model(xml_path)

    core.add_extension(_MultiHeadLatentAttentionExtension())
    restored = core.read_model(xml_path)
    mla = next(op for op in restored.get_ordered_ops() if op.get_type_name() == "MultiHeadLatentAttention")
    attrs = mla.get_attributes()
    assert (attrs["num_heads"], attrs["v_head_size"], attrs["v_offset"]) == (2, 4, 2)
    assert attrs["scale"] == pytest.approx(0.3)

    rng = np.random.default_rng(0)
    inputs = [
        rng.standard_normal((1, 3, 16), dtype=np.float32),
        rng.standard_normal((1, 3, 8), dtype=np.float32),
        np.array([2], dtype=np.int32),
        np.array([3], dtype=np.int32),
    ]
    expected = core.compile_model(model, "CPU")(inputs)
    actual = core.compile_model(restored, "CPU")(inputs)
    for ref, res in zip(expected.values(), actual.values()):
        np.testing.assert_allclose(res, ref, rtol=1e-6, atol=1e-6)
