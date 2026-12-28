# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import platform

import numpy as np
import pytest
import torch
from pytorch_layer_test_class import PytorchLayerTest


@pytest.mark.parametrize(
    "input_shape_rhs",
    [
        [2, 5, 3, 4],
        [1, 5, 3, 4],
        [1]
    ]
)
class TestRemainder(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(2, 5, 3, 4), self.input_rhs)

    def create_model(self):
        class aten_remainder(torch.nn.Module):
            def forward(self, lhs, rhs):
                return torch.remainder(lhs, rhs)


        return aten_remainder(), "aten::remainder"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_fx_backend
    def test_remainder(self, ie_device, precision, ir_version, input_shape_rhs):
        self.input_rhs = self.random.randn(*input_shape_rhs)
        self._test(*self.create_model(), ie_device, precision, ir_version, use_convert_model=True)


class TestRemainderTypes(PytorchLayerTest):
    def _prepare_input(self):
        if len(self.lhs_shape) == 0:
            return (self.random.randint(2, 5, size=self.rhs_shape, dtype=self.rhs_type),)
        elif len(self.rhs_shape) == 0:
            return (10 * self.random.randn(*self.lhs_shape, dtype=self.lhs_type),)
        return (
            10 * self.random.randn(*self.lhs_shape, dtype=self.lhs_type),
            self.random.randint(2, 5, size=self.rhs_shape, dtype=self.rhs_type),
        )

    def create_model(self, lhs_type, lhs_shape, rhs_type, rhs_shape):
        class aten_remainder(torch.nn.Module):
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
                return torch.remainder(torch.tensor(3).to(self.lhs_type), rhs.to(self.rhs_type))

            def forward2(self, lhs):
                return torch.remainder(lhs.to(self.lhs_type), torch.tensor(3).to(self.rhs_type))

            def forward3(self, lhs, rhs):
                return torch.remainder(lhs.to(self.lhs_type), rhs.to(self.rhs_type))


        return aten_remainder(lhs_type, lhs_shape, rhs_type, rhs_shape), "aten::remainder"

    @pytest.mark.parametrize(
        ("lhs_type", "rhs_type"),
        [
            [torch.int32, torch.int64],
            [torch.int32, torch.float32],
            [torch.int32, torch.float64],
            [torch.int64, torch.int32],
            [torch.int64, torch.float32],
            [torch.int64, torch.float64],
            [torch.float32, torch.int32],
            [torch.float32, torch.int64],
            [torch.float32, torch.float64],
        ],
    )
    @pytest.mark.parametrize(
        ("lhs_shape", "rhs_shape"),
        [
            ([2, 3], [2, 3]),
            ([2, 3], []),
            ([], [2, 3]),
        ],
    )
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_fx_backend
    @pytest.mark.precommit_torch_export
    def test_remainder_types(self, ie_device, precision, ir_version, lhs_type, lhs_shape, rhs_type, rhs_shape):
        self.lhs_type = lhs_type
        self.lhs_shape = lhs_shape
        self.rhs_type = rhs_type
        self.rhs_shape = rhs_shape
        self._test(
            *self.create_model(lhs_type, lhs_shape, rhs_type, rhs_shape),
            ie_device,
            precision,
            ir_version,
        )


class TestRemainderExactMultiples(PytorchLayerTest):
    def _test_on_cpu_arm_xfail(self, model, kind, ie_device, precision, ir_version):
        # The aarch64 emitters still compute x - q * y with a separate multiply (#38929), so only the
        # comparison of the results is expected to fail there; conversion and compilation must still pass.
        try:
            self._test(model, kind, ie_device, precision, ir_version)
        except AssertionError as e:
            if ("Accuracy validation failed" in str(e) and ie_device == "CPU"
                    and platform.machine() in ('arm', 'armv7l', 'aarch64', 'arm64', 'ARM64')):
                pytest.xfail("aarch64 CPU remainder is not exact yet (#38929)")
            raise

    def _prepare_input(self):
        return (self.input_tensor,)

    def create_model(self, divisor):
        class aten_remainder(torch.nn.Module):
            def __init__(self, divisor):
                super().__init__()
                self.divisor = divisor

            def forward(self, x):
                return torch.remainder(x, self.divisor)

        return aten_remainder(divisor), "aten::remainder"

    # x / divisor rounds up to a whole number for some of these multiples (4.2 / 1.4 is 3.0 in float32),
    # where the exact result is nearly the divisor.
    @pytest.mark.parametrize("divisor", [0.1, 1.4, 6.2831855])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_remainder_exact_multiples(self, divisor, ie_device, precision, ir_version):
        self.input_tensor = (np.arange(-30, 31) * divisor).astype(np.float32)
        self._test_on_cpu_arm_xfail(*self.create_model(divisor), ie_device, precision, ir_version)

    # x / divisor is beyond float precision, so one quotient step is not enough.
    @pytest.mark.parametrize("divisor", [3.0, -7.0, 0.1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_remainder_large_quotients(self, divisor, ie_device, precision, ir_version):
        self.input_tensor = np.array([1073741824.0, 1e10, -1e10, 123456789e20, -3.4e38, 3.4e38], np.float32)
        self._test_on_cpu_arm_xfail(*self.create_model(divisor), ie_device, precision, ir_version)

    # The same values repeated three times, so that the packed loop runs as well as the scalar tail on every x64
    # instruction set, with lanes that need different numbers of steps. Compared with np.fmod, which is exact:
    # torch's vectorized kernel gives NaN for -3.4e38 and 0.1, where x / divisor overflows.
    @pytest.mark.parametrize("divisor", [3.0, -7.0, 0.1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_floor_mod_large_quotients_packed(self, divisor, ie_device, precision, ir_version):
        if ie_device != "CPU":
            pytest.skip("checks the CPU plugin")
        import openvino as ov
        import openvino.opset13 as ops

        x = np.tile(np.array([1073741824.0, 1e10, -1e10, 123456789e20, -3.4e38, 3.4e38], np.float32), 3)
        y = np.float32(divisor)
        param = ops.parameter(x.shape, np.float32)
        model = ov.Model([ops.floor_mod(param, ops.constant(y))], [param])
        result = ov.Core().compile_model(model, ie_device, {"INFERENCE_PRECISION_HINT": "f32"})([x])[0]
        r = np.fmod(x, y)
        expected = np.where(np.signbit(r) != np.signbit(y), r + y, r).astype(np.float32)
        expected[r == 0] = np.copysign(np.float32(0), y)
        on_arm = platform.machine() in ('arm', 'armv7l', 'aarch64', 'arm64', 'ARM64')
        if on_arm and not np.array_equal(result, expected):
            pytest.xfail("aarch64 CPU FloorMod is not exact yet (#38929)")
        assert np.array_equal(result, expected), result

    # A zero result has the sign of the divisor, whether FloorMod is constant-folded or computed by the plugin,
    # so that a following division gives an infinity of the same sign either way.
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_floor_mod_zero_sign(self, ie_device, precision, ir_version):
        if ie_device != "CPU":
            pytest.skip("checks the CPU plugin")
        import openvino as ov
        import openvino.opset13 as ops

        x = np.tile(np.array([-6.0, 6.0, -6.0, 6.0, 0.0, -0.0], np.float32), 3)
        y = np.tile(np.array([-3.0, -3.0, 3.0, 3.0, -3.0, 3.0], np.float32), 3)
        core = ov.Core()
        param_x = ops.parameter(x.shape, np.float32)
        param_y = ops.parameter(y.shape, np.float32)
        computed_model = ov.Model([ops.floor_mod(param_x, param_y)], [param_x, param_y])
        computed = core.compile_model(computed_model, ie_device, {"INFERENCE_PRECISION_HINT": "f32"})([x, y])[0]
        folded_model = ov.Model([ops.floor_mod(ops.constant(x), ops.constant(y))], [])
        folded = core.compile_model(folded_model, ie_device)({})[0]

        assert np.array_equal(computed, np.zeros_like(x)) and np.array_equal(folded, np.zeros_like(x))
        assert np.array_equal(np.signbit(computed), np.signbit(y)), computed
        assert np.array_equal(np.signbit(folded), np.signbit(y)), folded
