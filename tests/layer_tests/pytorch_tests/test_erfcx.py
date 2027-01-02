# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestErfcx(PytorchLayerTest):
    def _prepare_input(self):
        values = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 5.0, 10.0, 50.0, 1000.0, 10000.0])
        return (values.reshape(self.shape).to(self.dtype).numpy(),)

    def create_model(self):
        class Erfcx(torch.nn.Module):
            def forward(self, x):
                return torch.special.erfcx(x)

        return Erfcx(), "aten::special_erfcx"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int32])
    @pytest.mark.parametrize("shape", [(12,), (3, 4), (2, 2, 3)])
    def test_erfcx(self, dtype, shape, ie_device, precision, ir_version):
        self.dtype = dtype
        self.shape = shape
        self._test(*self.create_model(), ie_device, precision, ir_version)
