# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestFmaxFmin(PytorchLayerTest):
    def _prepare_input(self):
        return self.input_data

    def create_model(self, op_fn, op_name):
        class aten_fminmax(torch.nn.Module):
            def forward(self, x, y):
                return op_fn(x, y)

        return aten_fminmax(), op_name

    @pytest.mark.parametrize("op_fn,op_name", [
        (torch.fmax, "aten::fmax"),
        (torch.fmin, "aten::fmin"),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_fmax_fmin(self, op_fn, op_name, ie_device, precision, ir_version):
        self.input_data = (
            np.array([1.0, np.nan, -0.0, 3.0, -5.0], dtype=np.float32),
            np.array([np.nan, 2.0, 1.0, 1.0, -2.0], dtype=np.float32),
        )
        self._test(*self.create_model(op_fn, op_name), ie_device, precision, ir_version, use_convert_model=True)


class TestSignbit(PytorchLayerTest):
    def _prepare_input(self):
        return (self.input_data,)

    def create_model(self):
        class aten_signbit(torch.nn.Module):
            def forward(self, x):
                return torch.signbit(x)

        return aten_signbit(), "aten::signbit"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_signbit(self, ie_device, precision, ir_version):
        self.input_data = np.array([-0.0, 0.0, 1.0, -1.0, np.nan, np.inf, -np.inf], dtype=np.float32)
        self._test(*self.create_model(), ie_device, precision, ir_version, use_convert_model=True)


class TestLcm(PytorchLayerTest):
    def _prepare_input(self):
        return self.input_data

    def create_model(self):
        class aten_lcm(torch.nn.Module):
            def forward(self, x, y):
                return torch.lcm(x, y)

        return aten_lcm(), "aten::lcm"

    @pytest.mark.parametrize("shape", [(5,), (2, 2, 2)])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_lcm(self, shape, ie_device, precision, ir_version):
        rng = np.random.default_rng(42)
        if shape == (5,):
            self.input_data = (
                np.array([4, -6, 0, 7, -12], dtype=np.int64),
                np.array([6, 4, 5, 0, -18], dtype=np.int64),
            )
        else:
            self.input_data = (
                rng.integers(-20, 21, size=shape, dtype=np.int64),
                rng.integers(-20, 21, size=shape, dtype=np.int64),
            )
        self._test(*self.create_model(), ie_device, precision, ir_version, use_convert_model=True)


class TestNextafter(PytorchLayerTest):
    def _prepare_input(self):
        return self.input_data

    def create_model(self):
        class aten_nextafter(torch.nn.Module):
            def forward(self, x, y):
                result = torch.nextafter(x, y)
                return result, torch.signbit(result)

        return aten_nextafter(), "aten::nextafter"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_nextafter(self, ie_device, precision, ir_version):
        min_sub = np.ldexp(np.float32(1.0), -149)
        self.input_data = (
            np.array([0.0, -0.0, 1.0, -1.0, 2.0, np.inf, -np.inf, -min_sub, np.nan, 1.0], dtype=np.float32),
            np.array([1.0, -1.0, 2.0, -2.0, 1.0, 0.0, 0.0, 0.0, 1.0, np.nan], dtype=np.float32),
        )
        self._test(*self.create_model(), ie_device, precision, ir_version, use_convert_model=True, custom_eps=0)


class TestLdexp(PytorchLayerTest):
    def _prepare_input(self):
        return self.input_data

    def create_model(self):
        class aten_ldexp(torch.nn.Module):
            def forward(self, x, i):
                return torch.ldexp(x, i)

        return aten_ldexp(), "aten::ldexp"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_ldexp(self, ie_device, precision, ir_version):
        self.input_data = (
            np.array(
                [1.0, -2.5, 0.0, 3.5, np.ldexp(1.0, -126), np.ldexp(5.0, -149), np.inf, -np.inf],
                dtype=np.float32,
            ),
            np.array([3, -2, 128, 0, 128, -3, -600, -600], dtype=np.int32),
        )
        self._test(*self.create_model(), ie_device, precision, ir_version, use_convert_model=True)


class TestTriluIndices(PytorchLayerTest):
    def _prepare_input(self):
        return (np.zeros((self.rows, self.cols), dtype=np.float32),)

    def create_model(self, upper, op_name, rows, cols, offset, dtype):
        class aten_trilu_indices(torch.nn.Module):
            def __init__(self, upper_val, rows_val, cols_val, offset_val, dtype_val):
                super().__init__()
                self.upper = upper_val
                self.rows = rows_val
                self.cols = cols_val
                self.offset = offset_val
                self.dtype = dtype_val

            def forward(self, x):
                if self.upper:
                    idx = torch.triu_indices(self.rows, self.cols, offset=self.offset, dtype=self.dtype)
                else:
                    idx = torch.tril_indices(self.rows, self.cols, offset=self.offset, dtype=self.dtype)
                return x.sum().to(self.dtype) * 0 + idx

        return aten_trilu_indices(upper, rows, cols, offset, dtype), op_name

    @pytest.mark.parametrize("upper,op_name", [
        (False, "aten::tril_indices"),
        (True, "aten::triu_indices"),
    ])
    @pytest.mark.parametrize("offset", [0, 1, -1])
    @pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_trilu_indices(self, upper, op_name, offset, dtype, ie_device, precision, ir_version):
        self.rows = 4
        self.cols = 5
        self._test(
            *self.create_model(upper, op_name, self.rows, self.cols, offset, dtype),
            ie_device,
            precision,
            ir_version,
            use_convert_model=True,
            freeze_model=False,
        )
