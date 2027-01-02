# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
from packaging import version

from pytorch_layer_test_class import PytorchLayerTest, skip_if_export


class TestLerp(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(2, 5, 3, 4), self.input_rhs)

    def create_model(self, weight, op_type):
        class aten_lerp(torch.nn.Module):
            def __init__(self, weight, op) -> None:
                super().__init__()
                self.weight = weight
                self.forward = self.forward1 if op == "lerp" else self.forward2

            def forward1(self, lhs, rhs):
                return torch.lerp(lhs, rhs, weight=self.weight)

            def forward2(self, lhs, rhs):
                return lhs.lerp_(rhs, weight=self.weight)

        return aten_lerp(weight, op_type), f"aten::{op_type}"

    @pytest.mark.parametrize("weight", (-0.5,
                                        0,
                                        0.5,
                                        1,
                                        2,
                                        skip_if_export([1, 5, 3, 4]))
                             )
    @pytest.mark.parametrize("input_shape_rhs", [[2, 5, 3, 4],
                                                 [1, 5, 3, 4],
                                                 [1]])
    @pytest.mark.parametrize("op_type", ["lerp", "lerp_"])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_lerp(self, ie_device, precision, ir_version,
                  weight, input_shape_rhs, op_type):
        if (op_type == "lerp_" and PytorchLayerTest.use_torch_export() and
                version.parse(torch.__version__) < version.parse("2.5")):
            pytest.skip("Not supported in PyTorch versions earlier than 2.5.")
        self.input_rhs = self.random.randn(*input_shape_rhs)
        if isinstance(weight, list):
            weight = self.random.torch_rand(*weight)
        fx_op = "aten.lerp_" if op_type == "lerp_" else "aten.lerp"
        self._test(
            *self.create_model(weight, op_type),
            ie_device,
            precision,
            ir_version,
            use_convert_model=True,
            fx_kind=fx_op,
        )


class TestLerpEndpoints(PytorchLayerTest):
    def _prepare_input(self):
        start = np.array([10, 100_000_000, 100_000_000], dtype=np.float32)
        end = np.ones_like(start)
        weight = np.array([1, 1, 0], dtype=np.float32)
        return start, end, weight

    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_lerp_endpoints(self, ie_device, precision, ir_version):
        class Blend(torch.nn.Module):
            def forward(self, start, end, weight):
                return torch.lerp(start, end, weight)

        self._test(
            Blend(),
            "aten::lerp",
            ie_device,
            precision,
            ir_version,
            use_convert_model=True,
            fx_kind="aten.lerp",
        )


class TestLerpNegativeWeights(PytorchLayerTest):
    def _prepare_input(self):
        start = np.array(
            [2554.5447, 10.0, 100_000_000.0, 5.0, -10.0],
            dtype=np.float32,
        )

        end = np.array(
            [5389.978, 1.0, 1.0, 10.0, 20.0],
            dtype=np.float32,
        )

        weight = np.array(
            [-0.8968745, -0.5, -0.8968745, -1.0, -2.0],
            dtype=np.float32,
        )

        return start, end, weight

    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_lerp_negative_weights(self, ie_device, precision, ir_version):
        class Blend(torch.nn.Module):
            def forward(self, start, end, weight):
                return torch.lerp(start, end, weight)

        self._test(
            Blend(),
            "aten::lerp",
            ie_device,
            precision,
            ir_version,
            use_convert_model=True,
            fx_kind="aten.lerp",
        )