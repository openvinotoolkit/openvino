# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestCountNonzero(PytorchLayerTest):
    def _prepare_input(self, dtype):
        # About half of the values are zero, so the counts vary per slice.
        data = self.random.randint(-2, 3, (2, 3, 4, 5)).astype(dtype)
        return (data,)

    def create_model(self, dim):
        class aten_count_nonzero(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim

            def forward(self, x):
                if self.dim is None:
                    return torch.count_nonzero(x)
                return torch.count_nonzero(x, dim=self.dim)

        return aten_count_nonzero(dim), "aten::count_nonzero"

    @pytest.mark.parametrize("dim", [None, 0, 1, -1, [0, 2], [-1, 1], [0, 1, 2, 3]])
    @pytest.mark.parametrize("dtype", ["float32", "int32", "int64", "uint8", "bool"])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_count_nonzero(self, dim, dtype, ie_device, precision, ir_version):
        self._test(*self.create_model(dim), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"dtype": dtype})


class TestCountNonzeroEdgeCases(PytorchLayerTest):
    def _prepare_input(self, values, dtype):
        return (np.array(values, dtype=dtype),)

    def create_model(self, dim):
        class aten_count_nonzero(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim

            def forward(self, x):
                if self.dim is None:
                    return torch.count_nonzero(x)
                return torch.count_nonzero(x, dim=self.dim)

        return aten_count_nonzero(dim), "aten::count_nonzero"

    @pytest.mark.parametrize("values,dtype,dim", [
        ([[0.0, -0.0, 0.5], [float("nan"), 0.0, float("-inf")]], "float32", None),  # NaN and inf count, -0.0 doesn't
        ([[0.0, -0.0, 0.5], [float("nan"), 0.0, float("-inf")]], "float32", 1),
        (np.zeros((0, 3)), "float32", 0),  # empty reduction -> zeros
        (np.zeros((0, 3)), "float32", None),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_count_nonzero_edge_cases(self, values, dtype, dim, ie_device, precision, ir_version):
        self._test(*self.create_model(dim), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"values": values, "dtype": dtype})
