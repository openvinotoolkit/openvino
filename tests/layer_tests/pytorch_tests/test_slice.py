# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
from pytorch_layer_test_class import PytorchLayerTest


class TestSlice1D(PytorchLayerTest):
    def _prepare_input(self):
        return (np.array(range(16), np.float32), np.array(self.params, dtype=np.int32))

    def create_model(self):
        class aten_slice(torch.nn.Module):
            def forward(self, x, params):
                return x[params[0] : params[1] : params[2]]


        return aten_slice(), "aten::slice"

    @pytest.mark.parametrize(
        "params",
        [[0, -1, 1], [0, -1, 3], [0, 5, 3], [2, 7, 3], [-7, -15, 2], [-1, -7, 2], [5, 2, 1]],
    )
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_slice1d(self, ie_device, precision, ir_version, params):
        self.params = params
        self._test(
            *self.create_model(),
            ie_device,
            precision,
            ir_version,
        )


class TestSlice2D(PytorchLayerTest):
    def _prepare_input(self):
        return (
            np.array([range(16), range(16, 32)], np.float32),
            np.array(self.params_0a, dtype=np.int32),
            np.array(self.params_1a, dtype=np.int32),
        )

    def create_model(self):
        class aten_slice(torch.nn.Module):
            def forward(self, x, params_0a, params_1a):
                return x[params_0a[0] : params_0a[1] : params_0a[2], params_1a[0] : params_1a[1] : params_1a[2]]


        return aten_slice(), "aten::slice"

    @pytest.mark.parametrize(
        "params_0a",
        [[0, -1, 1], [0, -1, 3], [0, 5, 3], [2, 7, 3], [-7, -15, 2], [-1, -7, 2], [5, 2, 1]],
    )
    @pytest.mark.parametrize(
        "params_1a",
        [[0, -1, 1], [0, -1, 3], [0, 5, 3], [2, 7, 3], [-7, -15, 2], [-1, -7, 2], [5, 2, 1]],
    )
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_slice2d(self, ie_device, precision, ir_version, params_0a, params_1a):
        self.params_0a = params_0a
        self.params_1a = params_1a
        self._test(
            *self.create_model(),
            ie_device,
            precision,
            ir_version,
        )


class TestSliceComplex(PytorchLayerTest):
    def _prepare_input(self, params):
        return (np.array(range(32), np.float32).reshape(16, 2),
                np.array(params, dtype=np.int32))

    def create_model(self):
        class aten_slice(torch.nn.Module):
            def forward(self, x, params):
                x = torch.view_as_complex(x)
                x = x[params[0]: params[1]: params[2]]
                return torch.view_as_real(x)

        return aten_slice(), "aten::slice"

    @pytest.mark.parametrize("params", [[0, -1, 1],
                                        [0, -1, 3],
                                        [0, 5, 3],
                                        [2, 7, 3],
                                        [-7, -15, 2],
                                        [-1, -7, 2],
                                        [5, 2, 1]])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_slice_complex(self, ie_device, precision, ir_version, params):
        self._test(*self.create_model(), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"params": params})


class TestSliceSplitComplex(PytorchLayerTest):
    # torch.complex is converted to a ComplexTypeMark with separate real and imaginary inputs
    def _prepare_input(self):
        return (self.random.randn(16, 3), self.random.randn(16, 3))

    def create_model(self, start, end, step, dim):
        class aten_slice_dim0(torch.nn.Module):
            def __init__(self, start, end, step):
                super().__init__()
                self.start = start
                self.end = end
                self.step = step

            def forward(self, x, y):
                x = torch.complex(x, y)
                x = x[self.start: self.end: self.step]
                return torch.view_as_real(x)

        class aten_slice_dim1(torch.nn.Module):
            def __init__(self, start, end, step):
                super().__init__()
                self.start = start
                self.end = end
                self.step = step

            def forward(self, x, y):
                x = torch.complex(x, y)
                x = x[:, self.start: self.end: self.step]
                return torch.view_as_real(x)

        model_class = aten_slice_dim0 if dim == 0 else aten_slice_dim1
        return model_class(start, end, step), ["aten::complex", "aten::slice"]

    @pytest.mark.parametrize(("start", "end", "step", "dim"), [(0, -1, 1, 0),
                                                               (2, 7, 3, 0),
                                                               (-7, 15, 2, 0),
                                                               (1, 3, 1, 1),
                                                               (0, -1, 2, 1)])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_slice_split_complex(self, start, end, step, dim, ie_device, precision, ir_version):
        self._test(*self.create_model(start, end, step, dim), ie_device, precision, ir_version)


class TestSliceAndSqueeze(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(1, 1, 32),)

    def create_model(self):
        class aten_slice(torch.nn.Module):
            def forward(self, x):
                a = torch.squeeze(x, 1)
                return a[:, None, :]

        return aten_slice(), "aten::slice"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_slice_and_squeeze(self, ie_device, precision, ir_version):
        self._test(*self.create_model(), ie_device, precision, ir_version,
                   dynamic_shapes=False, fx_kind="aten.unsqueeze.default")
