# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class aten_mode(torch.nn.Module):
    def __init__(self, dim, keepdim):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x):
        if self.dim is None:
            return torch.mode(x)
        if self.keepdim is None:
            return torch.mode(x, self.dim)
        return torch.mode(x, self.dim, self.keepdim)


class TestMode(PytorchLayerTest):
    def _prepare_input(self, shape, dtype):
        # small value range, so there are many repeated values and ties
        return (self.random.randint(-3, 4, shape).astype(dtype),)

    @pytest.mark.parametrize("shape, dim", [
        ([2, 6], 1),
        ([5, 4], 0),
        ([3, 4, 5], -1),
        ([3, 4, 5], 1),
        ([9], 0),
        ([2, 3, 7], None),
    ])
    @pytest.mark.parametrize("keepdim", [None, False, True])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_mode(self, shape, dim, keepdim, dtype, ie_device, precision, ir_version):
        if dim is None and keepdim is not None:
            pytest.skip("keepdim is only used together with dim")
        self._test(aten_mode(dim, keepdim), "aten::mode",
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "dtype": dtype},
                   trace_model=True)
