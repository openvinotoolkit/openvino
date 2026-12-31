# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import platform

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestDiv(PytorchLayerTest):
    def _prepare_input(self):
        return (self.input_array.astype(self.input_type), self.other_array.astype(self.other_type))

    def create_model(self, rounding_mode):
        class aten_div(torch.nn.Module):
            def __init__(self, rounding_mode):
                super().__init__()
                self.rounding_mode = rounding_mode

            def forward(self, input_tensor, other_tensor):
                return torch.div(input_tensor, other_tensor, rounding_mode=self.rounding_mode)

        return aten_div(rounding_mode), "aten::div"

    @pytest.mark.parametrize(("input_array", "other_array"), [
        [np.array([0.7620, 2.5548, -0.5944, -0.7438, 0.9274]), np.array(0.5)],
        [np.array([[-0.3711, -1.9353, -0.4605, -0.2917],
                   [0.1815, -1.0111, 0.9805, -1.5923],
                   [0.1062, 1.4581, 0.7759, -1.2344],
                   [-0.1830, -0.0313, 1.1908, -1.4757]]),
         np.array([0.8032, 0.2930, -0.8113, -0.2308])]
    ])
    @pytest.mark.parametrize('rounding_mode', ([
        None,
        "floor",
        "trunc"
    ]))
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_div_pt_spec(self, input_array, other_array, rounding_mode, ie_device, precision, ir_version):
        self.input_array = input_array
        self.input_type = np.float32
        self.other_array = other_array
        self.other_type = np.float32
        self._test(*self.create_model(rounding_mode),
                   ie_device, precision, ir_version, use_convert_model=True)


class TestDivTrunc(PytorchLayerTest):
    def _prepare_input(self):
        return (self.input_array, self.other_array)

    def create_model(self):
        class aten_div(torch.nn.Module):
            def forward(self, input_tensor, other_tensor):
                return torch.div(input_tensor, other_tensor, rounding_mode="trunc")

        return aten_div(), "aten::div"

    @pytest.mark.parametrize(("input_array", "other_array"), [
        # quotients outside the i32 range, infinities and NaN
        [np.array([1e10, -1e10, 3e9, np.inf, -np.inf, np.nan, -7.5, 0.5], dtype=np.float32),
         np.array([3, 3, 1, 2, 2, 1, 2, -2], dtype=np.float32)],
        [np.array([-7, 7, -9, 9, -1], dtype=np.int64),
         np.array([2, -2, 4, 4, 3], dtype=np.int64)],
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_div_trunc(self, input_array, other_array, ie_device, precision, ir_version):
        if precision == "FP16" and input_array.dtype == np.float32:
            pytest.skip("Values exceed the f16 range")
        self.input_array = input_array
        self.other_array = other_array
        self._test(*self.create_model(), ie_device, precision, ir_version)


class TestDivTruncConstant(PytorchLayerTest):
    def _prepare_input(self):
        return (np.zeros(3, dtype=np.int64),)

    def create_model(self):
        class aten_div(torch.nn.Module):
            def forward(self, x):
                a = torch.tensor([-7, 7, -9])
                b = torch.tensor([2, -2, 4])
                return torch.div(a, b, rounding_mode="trunc") + x

        return aten_div(), "aten::div"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_div_trunc_constant(self, ie_device, precision, ir_version):
        # Constant folding follows the Divide spec, so the division must not use python division here
        self._test(*self.create_model(), ie_device, precision, ir_version, freeze_model=False)


class TestDivTypes(PytorchLayerTest):

    def _prepare_input(self):
        if len(self.lhs_shape) == 0:
            return (self.random.randint(2, 5, size=self.rhs_shape, dtype=self.rhs_dtype),)
        elif len(self.rhs_shape) == 0:
            return (10 * self.random.randn(*self.lhs_shape, dtype=self.lhs_dtype),)
        return (10 * self.random.randn(*self.lhs_shape, dtype=self.lhs_dtype),
                self.random.randint(2, 5, size=self.rhs_shape, dtype=self.rhs_dtype))

    def create_model(self, lhs_type, lhs_shape, rhs_type, rhs_shape, rounding_mode):
        class aten_div(torch.nn.Module):
            def __init__(self, lhs_type, lhs_shape, rhs_type, rhs_shape, rounding_mode):
                super().__init__()
                self.lhs_type = lhs_type
                self.rhs_type = rhs_type
                self.rm = rounding_mode
                if len(lhs_shape) == 0:
                    self.forward = self.forward1
                elif len(rhs_shape) == 0:
                    self.forward = self.forward2
                else:
                    self.forward = self.forward3

            def forward1(self, rhs):
                return torch.div(torch.tensor(3).to(self.lhs_type), rhs.to(self.rhs_type), rounding_mode=self.rm)

            def forward2(self, lhs):
                return torch.div(lhs.to(self.lhs_type), torch.tensor(3).to(self.rhs_type), rounding_mode=self.rm)

            def forward3(self, lhs, rhs):
                return torch.div(lhs.to(self.lhs_type), rhs.to(self.rhs_type), rounding_mode=self.rm)

        return aten_div(lhs_type, lhs_shape, rhs_type, rhs_shape, rounding_mode), "aten::div"

    @pytest.mark.parametrize(("lhs_type", "rhs_type"),
                             [[torch.int32, torch.int64],
                              [torch.int32, torch.float32],
                              [torch.int32, torch.float64],
                              [torch.int64, torch.int32],
                              [torch.int64, torch.float32],
                              [torch.int64, torch.float64],
                              [torch.float32, torch.int32],
                              [torch.float32, torch.int64],
                              [torch.float32, torch.float64],
                              [torch.float16, torch.uint8],
                              [torch.uint8, torch.float16],
                              [torch.float16, torch.int32],
                              [torch.int32, torch.float16],
                              [torch.float16, torch.int64],
                              [torch.int64, torch.float16]
                              ])
    @pytest.mark.parametrize(("lhs_shape", "rhs_shape"), [([2, 3], [2, 3]),
                                                          ([2, 3], []),
                                                          ([], [2, 3]),
                                                          ])
    @pytest.mark.parametrize('rounding_mode', ([
        None,
        "floor",
        "trunc"
    ]))
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.xfail(condition=platform.system() in ('Darwin', 'Linux') and platform.machine() in ('arm', 'armv7l',
                                                                                                     'aarch64',
                                                                                                     'arm64', 'ARM64'),
                       reason='Ticket - 122715')
    def test_div_types(self, ie_device, precision, ir_version, lhs_type, lhs_shape, rhs_type, rhs_shape, rounding_mode):
        self.lhs_type = lhs_type
        self.lhs_shape = lhs_shape
        self.rhs_type = rhs_type
        self.rhs_shape = rhs_shape
        # Map torch dtypes to numpy for _prepare_input
        dtype_map = {
            torch.int32: np.int32, torch.int64: np.int64,
            torch.float32: np.float32, torch.float64: np.float64,
            torch.float16: np.float16, torch.uint8: np.uint8
        }
        self.lhs_dtype = dtype_map.get(lhs_type, np.float32)
        self.rhs_dtype = dtype_map.get(rhs_type, np.float32)
        if rounding_mode == "floor" and not lhs_type.is_floating_point and not rhs_type.is_floating_point:
            pytest.skip("Floor rounding mode and int inputs produce wrong results")
        self._test(*self.create_model(lhs_type, lhs_shape, rhs_type, rhs_shape, rounding_mode),
                   ie_device, precision, ir_version)


class TestDivInplace(PytorchLayerTest):
    def _prepare_input(self):
        x = np.array([7, -7, 9, -9, 6, -6], dtype=self.dtype)
        if self.scalar_divisor:
            return (x,)
        return (x, np.array([2, 2, -4, -4, 3, 3], dtype=self.dtype))

    def create_model(self, rounding_mode, scalar_divisor):
        class aten_div_(torch.nn.Module):
            def __init__(self, rounding_mode, scalar_divisor):
                super().__init__()
                self.rounding_mode = rounding_mode
                self.forward = self.forward_scalar if scalar_divisor else self.forward_tensor

            def forward_scalar(self, x):
                x = x.clone()
                return x.div_(2, rounding_mode=self.rounding_mode), x

            def forward_tensor(self, x, y):
                x = x.clone()
                return x.div_(y, rounding_mode=self.rounding_mode), x

        return aten_div_(rounding_mode, scalar_divisor), "aten::div_"

    @pytest.mark.parametrize("dtype", [np.float32, np.int64])
    @pytest.mark.parametrize("scalar_divisor", [False, True])
    @pytest.mark.parametrize("rounding_mode", [None, "floor", "trunc"])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_div_inplace(self, rounding_mode, scalar_divisor, dtype, ie_device, precision, ir_version):
        if rounding_mode is None and dtype == np.int64:
            pytest.skip("PyTorch cannot store a true division result in an integer tensor")
        self.dtype = dtype
        self.scalar_divisor = scalar_divisor
        self._test(*self.create_model(rounding_mode, scalar_divisor), ie_device, precision, ir_version)
