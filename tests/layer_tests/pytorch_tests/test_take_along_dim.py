# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest

from pytorch_layer_test_class import PytorchLayerTest

class TestTakeAlongDim(PytorchLayerTest):
    def _prepare_input(self, m, n, max_val, out=False, flattenize=False):
        import numpy as np
        shape = (m, n) if not flattenize else (m * n,)
        index = self.random.randint(0, max_val, shape, dtype=np.int64)
        inp = self.random.randn(m, n)
        if out:
            axis = int(max_val == n)
            out = np.zeros_like(index, dtype=inp.dtype)
            return (inp, index, out)
        return (inp, index)

    def create_model(self, axis, out):
        import torch

        class aten_take_along_dim(torch.nn.Module):
            def __init__(self, axis, out=False):
                super().__init__()
                self.axis = axis
                if self.axis is None:
                    self.forward = self.forward_no_dim
                if out:
                    self.forward = self.forward_out if self.axis is not None else self.forward_no_dim_out

            def forward(self, x, index):
                return torch.take_along_dim(x, index, dim=self.axis)

            def forward_out(self, x, index, out):
                return torch.take_along_dim(x, index, dim=self.axis, out=out), out
    
            def forward_no_dim(self, x, index):
                return torch.take_along_dim(x, index)

            def forward_no_dim_out(self, x, index, out):
                return torch.take_along_dim(x, index, out=out)

        return aten_take_along_dim(axis, out), "aten::take_along_dim"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("m", [2, 10, 100])
    @pytest.mark.parametrize("n", [2, 10, 100])
    @pytest.mark.parametrize("axis", [0, 1, -1, -2, None])
    @pytest.mark.parametrize("out", [True, False])
    def test_gather(self, m, n, axis, out, ie_device, precision, ir_version):
        self._test(*self.create_model(axis, out), ie_device, precision, ir_version, kwargs_to_prepare_input={
            "m": m, "n": n, "max_val": m if axis in (0, -2) else n, "out": out, "flattenize": axis is None
        })


class TestTakeAlongDimBroadcast(PytorchLayerTest):
    def _prepare_input(self, input_shape, index_shape, axis):
        import numpy as np
        inp = self.random.randn(*input_shape)
        index = self.random.randint(0, input_shape[axis], index_shape, dtype=np.int64)
        return (inp, index)

    def create_model(self, axis):
        import torch

        class aten_take_along_dim(torch.nn.Module):
            def __init__(self, axis):
                super().__init__()
                self.axis = axis

            def forward(self, x, index):
                return torch.take_along_dim(x, index, dim=self.axis)

        return aten_take_along_dim(axis), "aten::take_along_dim"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("input_shape,index_shape,axis", [
        ((2, 3, 4), (1, 3, 5), -1),
        ((2, 3, 4), (2, 6, 1), -2),
        ((2, 3, 4), (5, 1, 4), -3),
        ((2, 3, 4), (1, 1, 2), 2),
    ])
    def test_take_along_dim_broadcast(self, input_shape, index_shape, axis, ie_device, precision, ir_version):
        # The index is broadcast to the input shape on every dim except the gathered one.
        self._test(*self.create_model(axis), ie_device, precision, ir_version, kwargs_to_prepare_input={
            "input_shape": input_shape, "index_shape": index_shape, "axis": axis
        })
