# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

r"""Regression tests for the torch.compile "openvino" backend."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip(
    "openvino.frontend.pytorch.torchdynamo.backend",
    reason="PyTorch frontend not available",
)


@pytest.fixture
def _disable_suppress_errors():
    saved = torch._dynamo.config.suppress_errors
    torch._dynamo.config.suppress_errors = False
    torch._dynamo.reset()
    yield
    torch._dynamo.config.suppress_errors = saved
    torch._dynamo.reset()


@pytest.mark.usefixtures("_disable_suppress_errors")
@pytest.mark.parametrize(
    ("model_fn", "expected_op"),
    [
        pytest.param(lambda t: t[0, ::2], torch.ops.aten.slice.Tensor, id="step_slice"),
        pytest.param(lambda t: t[1:, :3], torch.ops.aten.slice.Tensor, id="range_slice"),
        pytest.param(lambda t: torch.diagonal(t, offset=2), torch.ops.aten.diagonal.default, id="diag_offset"),
        pytest.param(lambda t: torch.diagonal(t, offset=-2), torch.ops.aten.diagonal.default, id="diag_neg_offset"),
        pytest.param(
            lambda t: torch.diagonal(t, dim1=-1, dim2=-2),
            torch.ops.aten.diagonal.default,
            id="diag_neg_dims",
        ),
    ],
)
def test_compile_openvino_backend_does_not_break_dynamo(model_fn, expected_op):
    from openvino.frontend.pytorch.torchdynamo import execute

    captured_partitions = []
    orig_partition_graph = execute.partition_graph

    def record_partition_graph(*args, **kwargs):
        graph_module = orig_partition_graph(*args, **kwargs)
        for submodule in graph_module.modules():
            if isinstance(submodule, execute.OpenVINOGraphModule):
                captured_partitions.append(submodule.gm)
        return graph_module

    execute.partition_graph = record_partition_graph
    try:
        input_data = torch.randn(4, 5, 6)
        expected = model_fn(input_data)
        options = {"testing": True, "no_fallback": True, "config": {"INFERENCE_PRECISION_HINT": "f32"}}
        actual = torch.compile(model_fn, backend="openvino", options=options)(input_data)
    finally:
        execute.partition_graph = orig_partition_graph

    torch.testing.assert_close(actual, expected)
    assert captured_partitions, "Expected at least one OpenVINO partition"
    assert any(
        node.op == "call_function" and node.target == expected_op
        for graph_module in captured_partitions
        for node in graph_module.graph.nodes
    ), f"Expected OpenVINO partition to contain {expected_op}"
