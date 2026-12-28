# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import platform

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestFmodTypes(PytorchLayerTest):

    def _prepare_input(self):
        if len(self.lhs_shape) == 0:
            return (self.random.randint(2, 5, size=self.rhs_shape, dtype=self.rhs_type),)
        elif len(self.rhs_shape) == 0:
            return (10 * self.random.randn(*self.lhs_shape, dtype=self.lhs_type),)
        return (10 * self.random.randn(*self.lhs_shape, dtype=self.lhs_type),
                self.random.randint(2, 5, size=self.rhs_shape, dtype=self.rhs_type))

    def create_model(self, lhs_type, lhs_shape, rhs_type, rhs_shape):

        class aten_div(torch.nn.Module):
            def __init__(self, lhs_type, lhs_shape, rhs_type, rhs_shape):
                super().__init__()
                self.lhs_type = lhs_type
                self.rhs_type = rhs_type
                if len(lhs_shape) == 0:
                    self.forward = self.forward1
                elif len(rhs_shape) == 0:
                    self.forward = self.forward2
                else:
                    self.forward = self.forward3

            def forward1(self, rhs):
                return torch.fmod(torch.tensor(3).to(self.lhs_type), rhs.to(self.rhs_type))

            def forward2(self, lhs):
                return torch.fmod(lhs.to(self.lhs_type), torch.tensor(3).to(self.rhs_type))

            def forward3(self, lhs, rhs):
                return torch.fmod(lhs.to(self.lhs_type), rhs.to(self.rhs_type))

        return aten_div(lhs_type, lhs_shape, rhs_type, rhs_shape), "aten::fmod"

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
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_fmod_types(self, ie_device, precision, ir_version, lhs_type, lhs_shape, rhs_type, rhs_shape):
        self.lhs_type = lhs_type
        self.lhs_shape = lhs_shape
        self.rhs_type = rhs_type
        self.rhs_shape = rhs_shape
        self._test(*self.create_model(lhs_type, lhs_shape, rhs_type, rhs_shape), ie_device, precision, ir_version)


class TestFmodExactMultiples(PytorchLayerTest):
    def _test_on_cpu_arm_xfail(self, model, kind, ie_device, precision, ir_version):
        # The aarch64 emitters still compute x - q * y with a separate multiply (#38929), so only the
        # comparison of the results is expected to fail there; conversion and compilation must still pass.
        try:
            self._test(model, kind, ie_device, precision, ir_version)
        except AssertionError as e:
            if ("Accuracy validation failed" in str(e) and ie_device == "CPU"
                    and platform.machine() in ('arm', 'armv7l', 'aarch64', 'arm64', 'ARM64')):
                pytest.xfail("aarch64 CPU fmod is not exact yet (#38929)")
            raise

    def _prepare_input(self):
        return (self.input_tensor,)

    def create_model(self, divisor):
        class aten_fmod(torch.nn.Module):
            def __init__(self, divisor):
                super().__init__()
                self.divisor = divisor

            def forward(self, x):
                return torch.fmod(x, self.divisor)

        return aten_fmod(divisor), "aten::fmod"

    # x / divisor rounds up to a whole number for some of these multiples (4.2 / 1.4 is 3.0 in float32),
    # where the exact result is nearly the divisor.
    @pytest.mark.parametrize("divisor", [0.1, 1.4, 6.2831855])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_fmod_exact_multiples(self, divisor, ie_device, precision, ir_version):
        self.input_tensor = (np.arange(-30, 31) * divisor).astype(np.float32)
        self._test_on_cpu_arm_xfail(*self.create_model(divisor), ie_device, precision, ir_version)

    # x / divisor is beyond float precision, so one quotient step is not enough.
    @pytest.mark.parametrize("divisor", [3.0, -7.0, 0.1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_fmod_large_quotients(self, divisor, ie_device, precision, ir_version):
        self.input_tensor = np.array([1073741824.0, 1e10, -1e10, 123456789e20, -3.4e38, 3.4e38], np.float32)
        self._test_on_cpu_arm_xfail(*self.create_model(divisor), ie_device, precision, ir_version)

    # The same values repeated three times, so that the packed loop runs as well as the scalar tail on every x64
    # instruction set, with lanes that need different numbers of steps. Compared with np.fmod, which is exact:
    # torch's vectorized kernel gives NaN for -3.4e38 and 0.1, where x / divisor overflows.
    @pytest.mark.parametrize("divisor", [3.0, -7.0, 0.1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_mod_large_quotients_packed(self, divisor, ie_device, precision, ir_version):
        if ie_device != "CPU":
            pytest.skip("checks the CPU plugin")
        import openvino as ov
        import openvino.opset13 as ops

        x = np.tile(np.array([1073741824.0, 1e10, -1e10, 123456789e20, -3.4e38, 3.4e38], np.float32), 3)
        y = np.float32(divisor)
        param = ops.parameter(x.shape, np.float32)
        model = ov.Model([ops.mod(param, ops.constant(y))], [param])
        result = ov.Core().compile_model(model, ie_device, {"INFERENCE_PRECISION_HINT": "f32"})([x])[0]
        expected = np.fmod(x, y)
        on_arm = platform.machine() in ('arm', 'armv7l', 'aarch64', 'arm64', 'ARM64')
        if on_arm and not np.array_equal(result, expected):
            pytest.xfail("aarch64 CPU Mod is not exact yet (#38929)")
        assert np.array_equal(result, expected), result
