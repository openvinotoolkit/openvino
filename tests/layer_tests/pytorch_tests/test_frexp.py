# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class aten_frexp(torch.nn.Module):
    def forward(self, x):
        return torch.frexp(x)


class TestFrexp(PytorchLayerTest):
    def _prepare_input(self, shape, dtype):
        data = self.random.randn(*shape) * 10.0 ** self.random.randint(-10, 11, shape)
        flat = data.reshape(-1)
        # zeros and exact powers of two are edge cases for the exponent
        flat[::5] = 0.0
        flat[1::7] = 2.0 ** self.random.randint(-8, 9, flat[1::7].shape)
        flat[2::7] *= -1
        return (data.astype(dtype),)

    @pytest.mark.parametrize("shape", [[2, 3], [4, 5, 6], [17]])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_frexp(self, shape, dtype, ie_device, precision, ir_version):
        self._test(aten_frexp(), "aten::frexp",
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "dtype": dtype},
                   trace_model=True)
