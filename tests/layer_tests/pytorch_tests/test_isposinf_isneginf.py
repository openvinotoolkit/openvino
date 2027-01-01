# Copyright (C) 2018-2027 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class aten_isposinf(torch.nn.Module):

    def forward(self, input_tensor):
        return torch.isposinf(input_tensor)


class aten_isneginf(torch.nn.Module):

    def forward(self, input_tensor):
        return torch.isneginf(input_tensor)


class aten_isposinf_out(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.out_op = PytorchLayerTest.out_variant(torch.isposinf, torch.ops.aten.isposinf.out)

    def forward(self, input_tensor, out):
        return self.out_op(input_tensor, out=out), out


class aten_isneginf_out(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.out_op = PytorchLayerTest.out_variant(torch.isneginf, torch.ops.aten.isneginf.out)

    def forward(self, input_tensor, out):
        return self.out_op(input_tensor, out=out), out


@pytest.mark.parametrize('input_tensor',
                         (np.array([float("inf"), float("nan"), -float("inf"), 0.0, 1.0, -1.0],
                                   dtype=np.float32),
                          np.array([[float("inf"), -float("inf"), 2.5],
                                    [float("nan"), float("inf"), -0.0]],
                                   dtype=np.float32)))
class TestIsPosInfIsNegInf(PytorchLayerTest):

    def _prepare_input(self):
        input_tensor = self.input_tensor
        return (input_tensor,)

    @pytest.mark.parametrize(('model_class', 'kind'),
                             ((aten_isposinf, "aten::isposinf"),
                              (aten_isneginf, "aten::isneginf")))
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_isposinf_isneginf(self, model_class, kind, ie_device, precision, ir_version, input_tensor):
        self.input_tensor = input_tensor
        self._test(model_class(), kind, ie_device, precision, ir_version)


# Integer and bool tensors can never hold an infinity, so PyTorch returns all False for them.
# float64 is checked with finite values only: with TEST_PRECISION=FP32 the CPU plugin evaluates
# f64 as f32 and saturates inf to FLT_MAX, so an f64 infinity would not be detected.
@pytest.mark.parametrize('input_tensor',
                         (np.array([-2.5, 0.0, 1.5, 100.0], dtype=np.float64),
                          np.array([-3, 0, 7, 100], dtype=np.int32),
                          np.array([[-3, 0], [7, 100]], dtype=np.int64),
                          np.array([True, False, True], dtype=np.bool_)))
class TestIsPosInfIsNegInfTypes(PytorchLayerTest):

    def _prepare_input(self):
        input_tensor = self.input_tensor
        return (input_tensor,)

    @pytest.mark.parametrize(('model_class', 'kind'),
                             ((aten_isposinf, "aten::isposinf"),
                              (aten_isneginf, "aten::isneginf")))
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_isposinf_isneginf_types(self, model_class, kind, ie_device, precision, ir_version, input_tensor):
        self.input_tensor = input_tensor
        self._test(model_class(), kind, ie_device, precision, ir_version)


class TestIsPosInfIsNegInfOut(PytorchLayerTest):

    def _prepare_input(self):
        input_tensor = np.array([float("inf"), float("nan"), -float("inf"), 0.0, 1.0, -1.0], dtype=np.float32)
        return (input_tensor, np.zeros_like(input_tensor, dtype=np.bool_))

    @pytest.mark.parametrize(('model_class', 'kind'),
                             ((aten_isposinf_out, "aten::isposinf"),
                              (aten_isneginf_out, "aten::isneginf")))
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_isposinf_isneginf_out(self, model_class, kind, ie_device, precision, ir_version):
        self._test(model_class(), kind, ie_device, precision, ir_version)
