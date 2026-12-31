# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from typing import List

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


class TestCountNonzeroEmptyDim(PytorchLayerTest):
    def _prepare_input(self):
        return (np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.float32),)

    @pytest.mark.parametrize("trace_model", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_count_nonzero_empty_dim(self, trace_model, ie_device, precision, ir_version):
        class aten_count_nonzero_empty_dim(torch.nn.Module):
            def forward(self, x):
                dim: List[int] = []
                return torch.count_nonzero(x, dim=dim)

        # An empty list of dimensions means all of them.
        self._test(aten_count_nonzero_empty_dim(), "aten::count_nonzero", ie_device, precision, ir_version,
                   trace_model=trace_model)


class TestCountNonzeroDimFromSize(PytorchLayerTest):
    def _prepare_input(self, y_shape):
        return (np.array([[0.0, 1.0, 3.0], [2.0, 0.0, 0.0]], dtype=np.float32), np.zeros(y_shape, dtype=np.float32))

    @pytest.mark.parametrize("y_shape", [[], [0], [1], [0, 1]])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_count_nonzero_dim_from_size(self, y_shape, ie_device, precision, ir_version):
        class aten_count_nonzero_dim_from_size(torch.nn.Module):
            def forward(self, x, y):
                return torch.count_nonzero(x, dim=y.size())

        # The rank of y is not known when the operation is translated. For a 0-d y the list of dimensions is empty,
        # which means all dimensions.
        self._test(aten_count_nonzero_dim_from_size(), "aten::count_nonzero", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"y_shape": y_shape}, dynamic_shapes=False)
