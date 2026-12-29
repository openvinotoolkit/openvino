# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class aten_logsumexp(torch.nn.Module):
    def __init__(self, dim, keepdim) -> None:
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, input_tensor):
        return torch.logsumexp(input_tensor, dim=self.dim, keepdim=self.keepdim)


class TestLogsumexp(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(2, 5, 9, 7),)

    @pytest.mark.parametrize("dim", [
        0, 1, 2, 3, -1, -2, -3, -4
    ])
    @pytest.mark.parametrize("keepdim", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_logsumexp(self, dim, keepdim, ie_device, precision, ir_version):
        self._test(aten_logsumexp(dim, keepdim), "aten::logsumexp",
                   ie_device, precision, ir_version, fx_kind="aten.logsumexp.default")


class TestLogsumexpNonFinite(PytorchLayerTest):
    def _prepare_input(self):
        inf, nan = np.inf, np.nan
        return (np.array([[inf, 1.0, 2.0],
                          [inf, inf, 0.0],
                          [inf, -inf, 0.0],
                          [-inf, -inf, -inf],
                          [-inf, 1.0, 2.0],
                          [nan, nan, nan],
                          [1000.0, 1000.0, -1000.0],
                          [1.0, 2.0, 3.0]], dtype=np.float32),)

    @pytest.mark.parametrize("dim", [1, -1])
    @pytest.mark.parametrize("keepdim", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_logsumexp_non_finite(self, dim, keepdim, ie_device, precision, ir_version):
        self._test(aten_logsumexp(dim, keepdim), "aten::logsumexp",
                   ie_device, precision, ir_version, fx_kind="aten.logsumexp.default")


class TestLogsumexpInteger(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randint(-5, 5, (2, 3, 4), dtype=np.int32),)

    @pytest.mark.parametrize("keepdim", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_logsumexp_integer(self, keepdim, ie_device, precision, ir_version):
        self._test(aten_logsumexp(1, keepdim), "aten::logsumexp",
                   ie_device, precision, ir_version, fx_kind="aten.logsumexp.default")
