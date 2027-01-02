# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from pytorch_layer_test_class import PytorchLayerTest


class aten_hardshrink(torch.nn.Module):
    def __init__(self, lambd, dtype):
        super().__init__()
        self.lambd = lambd
        self.dtype = dtype
        if lambd is None:
            self.forward = self.forward_no_lambd

    def forward(self, x):
        x_copy = x.to(self.dtype)
        return F.hardshrink(x_copy, lambd=self.lambd)

    def forward_no_lambd(self, x):
        x_copy = x.to(self.dtype)
        return F.hardshrink(x_copy)


class aten_softshrink(torch.nn.Module):
    def __init__(self, lambd, dtype):
        super().__init__()
        self.lambd = lambd
        self.dtype = dtype
        if lambd is None:
            self.forward = self.forward_no_lambd

    def forward(self, x):
        x_copy = x.to(self.dtype)
        return F.softshrink(x_copy, lambd=self.lambd)

    def forward_no_lambd(self, x):
        x_copy = x.to(self.dtype)
        return F.softshrink(x_copy)


class aten_shrink_out(torch.nn.Module):
    def __init__(self, eager_op, aten_out_op, lambd):
        super().__init__()
        self.lambd = lambd
        self.out_op = PytorchLayerTest.out_variant(eager_op, aten_out_op)

    def forward(self, x, out):
        return self.out_op(x, self.lambd, out=out), out


def _make_adversarial_input(rng, case):
    if case == "scalar":
        return np.array(0.75, dtype=np.float32)
    if case == "1d":
        return np.linspace(-2.0, 2.0, 21, dtype=np.float32)
    if case == "5d":
        return rng.randn(2, 3, 4, 5, 6)
    if case == "empty":
        return np.empty((0, 4), dtype=np.float32)
    raise ValueError(f"Unknown case: {case}")


def _make_special_floats_input():
    return np.array(
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            0.0,
            -0.0,
            0.5,
            -0.5,
            0.5001,
            -0.5001,
            0.75,
            -0.75,
        ],
        dtype=np.float32,
    )


def _make_boundary_input():
    # Explicit values crossing boundaries: -2.0, -0.5, -0.2, 0.0, 0.2, 0.5, 2.0
    return np.array(
        [[-2.0, -0.5, -0.2], [0.0, 0.2, 0.5], [1.0, 2.0, -1.0]],
        dtype=np.float32,
    )


class TestHardshrink(PytorchLayerTest):
    def _prepare_input(self, dtype=torch.float32):
        return (self.random.randn(2, 4, 16, 16, dtype=dtype),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("lambd", [None, 0.5, 1.2, 0.0])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16])
    def test_hardshrink(self, lambd, dtype, ie_device, precision, ir_version):
        kwargs = {}
        if dtype == torch.float16:
            kwargs["custom_eps"] = 1e-2
        self._test(
            aten_hardshrink(lambd, dtype),
            "aten::hardshrink",
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={"dtype": dtype},
            **kwargs,
        )


class TestHardshrinkOut(PytorchLayerTest):
    def _prepare_input(self, dtype=np.float32):
        x = self.random.randn(2, 4, 8, 8, dtype=dtype)
        out = np.full_like(x, 42.0)
        return (x, out)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("lambd", [0.5, 0.0])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_hardshrink_out(self, lambd, dtype, ie_device, precision, ir_version):
        self._test(
            aten_shrink_out(torch.hardshrink, torch.ops.aten.hardshrink.out, lambd),
            "aten::hardshrink",
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={"dtype": dtype},
        )


class TestHardshrinkBoundary(PytorchLayerTest):
    def _prepare_input(self):
        return (_make_boundary_input(),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("lambd", [0.5, 1.0])
    def test_hardshrink_boundary(self, lambd, ie_device, precision, ir_version):
        self._test(
            aten_hardshrink(lambd, torch.float32),
            "aten::hardshrink",
            ie_device,
            precision,
            ir_version,
        )


class TestHardshrinkAdversarial(PytorchLayerTest):
    def _prepare_input(self, case):
        return (_make_adversarial_input(self.random, case),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("case", ["scalar", "1d", "5d", "empty"])
    @pytest.mark.parametrize("lambd", [0.5, 1.25])
    def test_hardshrink_adversarial(
        self, case, lambd, ie_device, precision, ir_version
    ):
        self._test(
            aten_hardshrink(lambd, torch.float32),
            "aten::hardshrink",
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={"case": case},
        )


class TestHardshrinkSpecialFloats(PytorchLayerTest):
    def _prepare_input(self):
        return (_make_special_floats_input(),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("lambd", [0.5, 0.0, float("nan")])
    def test_hardshrink_special_floats(self, lambd, ie_device, precision, ir_version):
        self._test(
            aten_hardshrink(lambd, torch.float32),
            "aten::hardshrink",
            ie_device,
            precision,
            ir_version,
        )


class TestSoftshrink(PytorchLayerTest):
    def _prepare_input(self, dtype=torch.float32):
        return (self.random.randn(2, 4, 16, 16, dtype=dtype),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("lambd", [None, 0.5, 1.2, 0.0])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16])
    def test_softshrink(self, lambd, dtype, ie_device, precision, ir_version):
        kwargs = {}
        if dtype == torch.float16:
            kwargs["custom_eps"] = 1e-2
        self._test(
            aten_softshrink(lambd, dtype),
            "aten::softshrink",
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={"dtype": dtype},
            **kwargs,
        )


class TestSoftshrinkOut(PytorchLayerTest):
    def _prepare_input(self, dtype=np.float32):
        x = self.random.randn(2, 4, 8, 8, dtype=dtype)
        out = np.full_like(x, 42.0)
        return (x, out)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("lambd", [0.5, 0.0])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_softshrink_out(self, lambd, dtype, ie_device, precision, ir_version):
        self._test(
            aten_shrink_out(torch._C._nn.softshrink, torch.ops.aten.softshrink.out, lambd),
            "aten::softshrink",
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={"dtype": dtype},
        )


class TestSoftshrinkBoundary(PytorchLayerTest):
    def _prepare_input(self):
        return (_make_boundary_input(),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("lambd", [0.5, 1.0])
    def test_softshrink_boundary(self, lambd, ie_device, precision, ir_version):
        self._test(
            aten_softshrink(lambd, torch.float32),
            "aten::softshrink",
            ie_device,
            precision,
            ir_version,
        )


class TestSoftshrinkAdversarial(PytorchLayerTest):
    def _prepare_input(self, case):
        return (_make_adversarial_input(self.random, case),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("case", ["scalar", "1d", "5d", "empty"])
    @pytest.mark.parametrize("lambd", [0.5, 1.25])
    def test_softshrink_adversarial(
        self, case, lambd, ie_device, precision, ir_version
    ):
        self._test(
            aten_softshrink(lambd, torch.float32),
            "aten::softshrink",
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={"case": case},
        )


class TestSoftshrinkSpecialFloats(PytorchLayerTest):
    def _prepare_input(self):
        return (_make_special_floats_input(),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("lambd", [0.5, 0.0])
    def test_softshrink_special_floats(self, lambd, ie_device, precision, ir_version):
        self._test(
            aten_softshrink(lambd, torch.float32),
            "aten::softshrink",
            ie_device,
            precision,
            ir_version,
        )


class TestHardshrinkFloat16Rounding(PytorchLayerTest):
    def _prepare_input(self):
        return (np.array([1.2001953125, -1.2001953125], dtype=np.float16),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_hardshrink_fp16_rounding(self, ie_device, precision, ir_version):
        self._test(
            aten_hardshrink(1.2, torch.float16),
            "aten::hardshrink",
            ie_device,
            precision,
            ir_version,
        )


class TestSoftshrinkFloat16Rounding(PytorchLayerTest):
    def _prepare_input(self):
        return (np.array([1000.5, -1000.5], dtype=np.float16),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_softshrink_fp16_rounding(self, ie_device, precision, ir_version):
        self._test(
            aten_softshrink(1000.25, torch.float16),
            "aten::softshrink",
            ie_device,
            precision,
            ir_version,
        )
