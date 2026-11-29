# Copyright (C) 2018-2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from pytorch_layer_test_class import PytorchLayerTest


class TestSymMin(PytorchLayerTest):

    def _prepare_input(self, length):
        import numpy as np
        return (np.random.randn(length, 4).astype(np.float32),)

    def create_model(self, limit):
        class SymMinModel(torch.nn.Module):
            def __init__(self, limit):
                super().__init__()
                self.limit = limit
            def forward(self, x):
                return x[:torch.sym_min(x.shape[0], self.limit)]

        return SymMinModel(limit), None, "torch.sym_min"

    @pytest.mark.parametrize("length,limit", [(3, 4), (6, 4), (2, 2)])
    @pytest.mark.nightly
    @pytest.mark.precommit_torch_export
    def test_sym_min(self, length, limit, ie_device, precision, ir_version):
        self._test(
            *self.create_model(limit),
            ie_device, precision, ir_version,
            kwargs_to_prepare_input={"length": length}
        )


class TestSymMax(PytorchLayerTest):

    def _prepare_input(self, length):
        import numpy as np
        return (np.random.randn(length, 4).astype(np.float32),)

    def create_model(self, floor):
        class SymMaxModel(torch.nn.Module):
            def __init__(self, floor):
                super().__init__()
                self.floor = floor
            def forward(self, x):
                return x[:torch.sym_max(x.shape[0], self.floor)]

        return SymMaxModel(floor), None, "torch.sym_max"

    @pytest.mark.parametrize("length,floor", [(1, 2), (5, 2), (2, 2)])
    @pytest.mark.nightly
    @pytest.mark.precommit_torch_export
    def test_sym_max(self, length, floor, ie_device, precision, ir_version):
        self._test(
            *self.create_model(floor),
            ie_device, precision, ir_version,
            kwargs_to_prepare_input={"length": length}
        )