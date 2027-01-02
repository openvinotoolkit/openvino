# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest

from pytorch_layer_test_class import PytorchLayerTest


class TestTakeAlongDim(PytorchLayerTest):
    def _prepare_input(self, m=None, n=None, max_val=None, out=False, flattenize=False,
                       input_shape=None, index_shape=None, output_shape=None):
        import numpy as np
        if input_shape is None:
            input_shape = (m, n)
        if index_shape is None:
            index_shape = input_shape if not flattenize else (m * n,)
        index = self.random.randint(0, max_val, index_shape, dtype=np.int64)
        inp = self.random.randn(*input_shape)
        if out:
            out = np.zeros(index_shape if output_shape is None else output_shape, dtype=inp.dtype)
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

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize(("input_shape", "axis", "index_shape", "output_shape"), [
        ((3, 4), -2, (2, 1), (2, 4)),
        ((3, 4), -1, (1, 2), (3, 2)),
        ((2, 3, 4), -3, (5, 1, 4), (5, 3, 4)),
        ((2, 3, 4), -2, (2, 6, 1), (2, 6, 4)),
        ((2, 3, 4), -1, (1, 3, 5), (2, 3, 5)),
    ])
    @pytest.mark.parametrize("out", [True, False])
    def test_negative_axis_broadcast(self, input_shape, axis, index_shape, output_shape, out,
                                     ie_device, precision, ir_version):
        self._test(*self.create_model(axis, out), ie_device, precision, ir_version, kwargs_to_prepare_input={
            "input_shape": input_shape, "max_val": input_shape[axis], "out": out,
            "index_shape": index_shape, "output_shape": output_shape,
        })
