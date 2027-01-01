# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import platform

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestCdist(PytorchLayerTest):
    def _prepare_input(self, x_dtype="float32", y_dtype="float32"):
        return (self.random.randint(-10, 10, (2, 2), dtype=x_dtype), self.random.randint(-10, 10, (3, 2), dtype=y_dtype))

    def create_model(self, p):
        import torch

        class aten_cdist(torch.nn.Module):
            def __init__(self, p):
                super().__init__()
                self.p = p

            def forward(self, x, y):
                return torch.cdist(x, y, self.p)


        return aten_cdist(p), "aten::cdist"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("p", [2., 4., 6., 8.,])
    @pytest.mark.xfail(condition=platform.system() == 'Darwin' and platform.machine() == 'arm64',
                       reason='Ticket - 122715')
    def test_cdist(self, p, ie_device, precision, ir_version):
        self._test(*self.create_model(p), ie_device, precision, ir_version, use_convert_model=True)


class TestPairwiseDistance(PytorchLayerTest):
    def _prepare_input(self, x_dtype="float32", y_dtype="float32"):
        return (self.random.randint(-10, 10, (20, 100), dtype=x_dtype), self.random.randint(-10, 10, (20, 100), dtype=y_dtype))

    def create_model(self, p, eps, keepdim):
        import torch
        import torch.nn.functional as F

        class aten_cdist(torch.nn.Module):
            def __init__(self, p, eps, keepdim):
                super().__init__()
                self.p = p
                self.eps = eps
                self.keepdim = keepdim

            def forward(self, x, y):
                return F.pairwise_distance(x, y, self.p, self.eps, self.keepdim)


        return aten_cdist(p, eps, keepdim), "aten::pairwise_distance"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("p", [2., 4., 6., 8.,])
    @pytest.mark.parametrize("eps", [1e-06, 0.00001, 1e-07])
    @pytest.mark.parametrize("keepdim", [True, False])
    @pytest.mark.xfail(condition=platform.system() == 'Darwin' and platform.machine() == 'arm64',
                       reason='Ticket - 122715')
    def test_cdist(self, p, eps, keepdim, ie_device, precision, ir_version):
        self._test(*self.create_model(p, eps, keepdim), ie_device, precision, ir_version, use_convert_model=True)


class TestDist(PytorchLayerTest):
    def _prepare_input(self, out=False):
        inputs = [np.array(self.random.randn(*shape) * 3).astype(dtype)
                  for shape, dtype in zip(self.shapes, self.dtypes)]
        if self.equal_first:
            inputs[1].flat[0] = inputs[0].flat[0]
        if self.nan:
            inputs[0].flat[0] = np.nan
        if out:
            inputs.append(np.zeros((), dtype=np.float32))
        return inputs

    def _set_inputs(self, x_shape=(2, 3, 4), y_shape=(2, 3, 4), dtypes=("float32", "float32"), equal_first=False,
                    nan=False):
        self.shapes = (x_shape, y_shape)
        self.dtypes = dtypes
        self.equal_first = equal_first
        self.nan = nan

    def create_model(self, p=None, out=False):
        class aten_dist(torch.nn.Module):
            def __init__(self, p):
                super().__init__()
                self.p = p

            def forward(self, x, y):
                return torch.dist(x, y, self.p)

        class aten_dist_default(torch.nn.Module):
            def forward(self, x, y):
                return torch.dist(x, y)

        class aten_dist_out(torch.nn.Module):
            def __init__(self, p):
                super().__init__()
                self.p = p

            def forward(self, x, y, out):
                return torch.dist(x, y, self.p, out=out), out

        class aten_dist_out_export(aten_dist_out):
            def forward(self, x, y, out):
                return torch.ops.aten.dist.out(x, y, self.p, out=out), out

        if out:
            return (aten_dist_out_export if self.use_torch_export() else aten_dist_out)(p), "aten::dist"
        return aten_dist_default() if p is None else aten_dist(p), "aten::dist"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("p", [None, 0, 1, 2, 3, 0.5, 2.5, -1, -2.5, float("inf"), -float("inf")])
    @pytest.mark.parametrize("equal_first", [False, True])
    def test_dist(self, p, equal_first, ie_device, precision, ir_version):
        # equal elements give a zero difference, which matters for p=0 and negative p
        self._set_inputs(equal_first=equal_first)
        self._test(*self.create_model(p), ie_device, precision, ir_version)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("p", [0, 1, 2, 2.5, float("inf"), -float("inf")])
    @pytest.mark.parametrize("x_shape,y_shape", [((2, 1, 4), (3, 1)), ((3,), ()), ((), ())])
    def test_dist_broadcast(self, p, x_shape, y_shape, ie_device, precision, ir_version):
        self._set_inputs(x_shape, y_shape)
        self._test(*self.create_model(p), ie_device, precision, ir_version)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("p", [0, 2, 2.5])
    @pytest.mark.parametrize("dtypes", [("float32", "float64"), ("int32", "float32"), ("float32", "int64"),
                                        ("int8", "float32")])
    @pytest.mark.parametrize("y_shape", [(2, 3, 4), ()])
    def test_dist_types(self, p, dtypes, y_shape, ie_device, precision, ir_version):
        self._set_inputs(y_shape=y_shape, dtypes=dtypes)
        self._test(*self.create_model(p), ie_device, precision, ir_version)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("p", [0, 1, 2, 2.5, -1])
    def test_dist_nan(self, p, ie_device, precision, ir_version):
        self._set_inputs(nan=True)
        self._test(*self.create_model(p), ie_device, precision, ir_version)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("dtypes", [("float32", "float64"), ("int32", "float32")])
    @pytest.mark.parametrize("y_shape", [(2, 3, 4), ()])
    def test_dist_types_script(self, dtypes, y_shape, ie_device, precision, ir_version):
        # the input types of a scripted model aren't known at conversion time
        self._set_inputs(y_shape=y_shape, dtypes=dtypes)
        self._test(*self.create_model(2.5), ie_device, precision, ir_version, trace_model=False)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("p", [0, 2, 2.5, float("inf")])
    def test_dist_out(self, p, ie_device, precision, ir_version):
        # the Python function torch.dist has no out=, only TorchScript and torch.ops do
        self._set_inputs()
        self._test(*self.create_model(p, out=True), ie_device, precision, ir_version, trace_model=False,
                   kwargs_to_prepare_input={"out": True})
