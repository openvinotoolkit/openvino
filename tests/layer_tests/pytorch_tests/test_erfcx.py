# Copyright (C) 2018-2027 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestErfcx(PytorchLayerTest):
    def _prepare_input(self):
        values = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 5.0, 10.0, 50.0, 1000.0, 10000.0])
        return (values.reshape(self.shape).to(self.dtype).numpy(),)

    def create_model(self, use_out):
        class Erfcx(torch.nn.Module):
            def forward(self, x):
                return torch.special.erfcx(x)

        class ErfcxOut(torch.nn.Module):
            def forward(self, x):
                # erfc gives a tensor with the floating type that erfcx returns
                y = torch.zeros_like(torch.erfc(x))
                torch.special.erfcx(x, out=y)
                return y

        model = ErfcxOut() if use_out else Erfcx()
        return model, "aten::special_erfcx"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int32])
    @pytest.mark.parametrize("shape", [(12,), (3, 4), (2, 2, 3)])
    @pytest.mark.parametrize("use_out", [False, True])
    def test_erfcx(self, use_out, dtype, shape, ie_device, precision, ir_version):
        self.dtype = dtype
        self.shape = shape
        # Large inputs give outputs below the default tolerance of 1e-4
        self._test(*self.create_model(use_out), ie_device, precision, ir_version, custom_eps=1e-6)
