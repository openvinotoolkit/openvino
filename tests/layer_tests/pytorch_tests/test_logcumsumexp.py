# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class aten_logcumsumexp(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.logcumsumexp(x, self.dim)


class aten_logcumsumexp_scaled(aten_logcumsumexp):
    def __init__(self, dim, scale):
        super().__init__(dim)
        self.scale = scale

    def forward(self, x):
        return torch.logcumsumexp(x, self.dim) * self.scale


class aten_logcumsumexp_runtime_dim(torch.nn.Module):
    def forward(self, x, dim: int):
        return torch.logcumsumexp(x, dim)


class aten_logcumsumexp_out(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        return y, torch.logcumsumexp(x, self.dim, out=y)


class TestLogCumSumExp(PytorchLayerTest):
    def _prepare_input(self, shape, dtype, out=False):
        x = (self.random.randn(*shape) * 3).astype(dtype)
        if out:
            return (x, np.zeros(shape, dtype=dtype))
        return (x,)

    # Lengths along dim cover 1, exact powers of two and values just above them (number of scan steps).
    @pytest.mark.parametrize("shape,dim", [
        ([1], 0),
        ([3, 1], 1),
        ([3, 1], -1),
        ([8], 0),
        ([9], -1),
        ([3, 17], 1),
        ([3, 17], 0),
        ([2, 33, 4], 1),
        ([2, 3, 64], -1),
        ([2, 4, 5, 6], -3),
    ])
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_logcumsumexp(self, shape, dim, dtype, ie_device, precision, ir_version):
        self._test(aten_logcumsumexp(dim), "aten::logcumsumexp", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "dtype": dtype}, use_convert_model=True)

    @pytest.mark.parametrize("dim", [0, -1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_logcumsumexp_out(self, dim, ie_device, precision, ir_version):
        self._test(aten_logcumsumexp_out(dim), "aten::logcumsumexp", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": [4, 7], "dtype": "float32", "out": True})

    @pytest.mark.parametrize("dim", [0, 1, -1, -2])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_logcumsumexp_unknown_rank(self, dim, ie_device, precision, ir_version):
        # Without convert_model the TorchScript input has no rank when the operation is translated.
        self._test(aten_logcumsumexp(dim), "aten::logcumsumexp", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": [3, 10], "dtype": "float32"})


class TestLogCumSumExpSpecialValues(PytorchLayerTest):
    def _prepare_input(self):
        inf = np.inf
        return (np.array([[-inf, -inf, 0.0, 1.0, -inf],
                          [-104.0, 0.0, -200.0, 1.0, 2.0],
                          [1.0, inf, 2.0, -inf, 3.0],
                          [1.0, np.nan, 2.0, 3.0, 4.0],
                          [-inf, -inf, -inf, -inf, -inf]], dtype=np.float32),)

    @pytest.mark.parametrize("dim", [0, 1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_logcumsumexp_special_values(self, dim, ie_device, precision, ir_version):
        # -inf prefixes stay -inf, +inf and NaN propagate, and values far below later ones stay exact
        # ([-104, 0] -> [-104, 0]) instead of underflowing to -inf.
        self._test(aten_logcumsumexp(dim), "aten::logcumsumexp", ie_device, precision, ir_version,
                   use_convert_model=True)


class TestLogCumSumExpNearZero(PytorchLayerTest):
    def _prepare_input(self):
        return (np.array([0.0, -20.0, -40.0, -19.0], dtype=np.float32),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_logcumsumexp_near_zero(self, ie_device, precision, ir_version):
        # log(exp(0) + exp(-20)) is about 2e-9, although 1 + exp(-20) rounds to 1 in f32. The model scales the result,
        # so that losing this correction is far outside the absolute tolerance of the comparison.
        if precision == "FP16":
            pytest.skip("The correction is below the precision of f16")
        self._test(aten_logcumsumexp_scaled(0, 1e9), "aten::logcumsumexp", ie_device, precision, ir_version,
                   use_convert_model=True)


class TestLogCumSumExpLongAxis(PytorchLayerTest):
    def _prepare_input(self):
        # The first element dominates, so the last result is wrong if the scan doesn't reach back to it.
        x = np.full(2 ** 21 + 1, -60.0, dtype=np.float32)
        x[0] = 50.0
        return (x,)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_logcumsumexp_long_axis(self, ie_device, precision, ir_version):
        # Just above a power of two, where a float log2 would round the number of scan steps down.
        self._test(aten_logcumsumexp(0), "aten::logcumsumexp", ie_device, precision, ir_version,
                   use_convert_model=True)


class TestLogCumSumExpScalar(PytorchLayerTest):
    def _prepare_input(self):
        return (np.array(1.5, dtype=np.float32),)

    @pytest.mark.parametrize("dim", [0, -1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_logcumsumexp_scalar(self, dim, ie_device, precision, ir_version):
        self._test(aten_logcumsumexp(dim), "aten::logcumsumexp", ie_device, precision, ir_version,
                   use_convert_model=True)

    @pytest.mark.parametrize("dim", [0, -1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_logcumsumexp_scalar_unknown_rank(self, dim, ie_device, precision, ir_version):
        # Without convert_model the rank is not known when the operation is translated.
        self._test(aten_logcumsumexp(dim), "aten::logcumsumexp", ie_device, precision, ir_version)


class TestLogCumSumExpRuntimeDim(PytorchLayerTest):
    def _prepare_input(self, shape, dim):
        return (np.array(self.random.randn(*shape) * 3, dtype=np.float32), np.array(dim, dtype=np.int64))

    @pytest.mark.parametrize("shape,dim", [
        ([3, 1, 10], 0),
        ([3, 1, 10], 1),
        ([3, 1, 10], 2),
        ([3, 1, 10], -1),
        ([3, 1, 10], -3),
        ([], 0),
        ([], -1),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_logcumsumexp_runtime_dim(self, shape, dim, ie_device, precision, ir_version):
        self._test(aten_logcumsumexp_runtime_dim(), "aten::logcumsumexp", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "dim": dim}, trace_model=False)


class TestLogCumSumExpEmpty(PytorchLayerTest):
    def _prepare_input(self, shape):
        return (np.zeros(shape, dtype=np.float32),)

    @pytest.mark.parametrize("shape,dim", [
        ([0], 0),
        ([3, 0], 1),
        ([0, 2 ** 30], 1),  # must not allocate anything for the long axis
        ([2 ** 30, 0], 0),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_logcumsumexp_empty(self, shape, dim, ie_device, precision, ir_version):
        # Without convert_model the shape is only known at runtime.
        self._test(aten_logcumsumexp(dim), "aten::logcumsumexp", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape})


class TestLogCumSumExpHalf(PytorchLayerTest):
    def _prepare_input(self):
        # exp(x) is close to 1 / 256, so the last result is close to 0 and shows the rounding errors of all steps.
        return (np.full(256, -5.546875, dtype=np.float16),)

    @pytest.mark.parametrize("use_convert_model", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_logcumsumexp_half(self, use_convert_model, ie_device, precision, ir_version):
        # PyTorch accumulates in f32 and rounds once at the end. The model scales the result, so that accumulating in
        # f16 is outside the tolerance of the comparison, while the tolerance still allows for the last bit of f16.
        self._test(aten_logcumsumexp_scaled(0, 1e3), "aten::logcumsumexp", ie_device, precision, ir_version,
                   use_convert_model=use_convert_model, custom_eps=2e-2)
