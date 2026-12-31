# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch


def test_export_empty_constant_expand_preserves_expanded_output():
    import openvino as ov

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = torch.nn.Parameter(torch.zeros(1, 0, 4))

        def forward(self, x):
            expanded = self.tokens.expand(x.shape[0], -1, -1)
            return expanded, torch.cat([expanded, x], dim=1)

    model = Model().eval()
    example = torch.randn(2, 3, 4)
    exported = torch.export.export(model, (example,))
    assert any(node.target is torch.ops.aten.expand.default for node in exported.graph.nodes)

    converted = ov.convert_model(exported)
    compiled = ov.Core().compile_model(converted, "CPU")
    actual = list(compiled(example.numpy()).values())
    expected = model(example)

    assert len(actual) == len(expected) == 2
    for result, reference in zip(actual, expected):
        assert result.shape == tuple(reference.shape)
        assert result.dtype == reference.numpy().dtype
        np.testing.assert_array_equal(result, reference.detach().numpy())
