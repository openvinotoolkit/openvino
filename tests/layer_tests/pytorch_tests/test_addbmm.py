# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestAddBMM(PytorchLayerTest):
    def _prepare_input(self, input_shape=(2, 4), batch1_shape=(3, 2, 5), batch2_shape=(3, 5, 4), dtype="float32",
                       nan_inputs=(), scalars=(), out=False):
        shapes = (input_shape, batch1_shape, batch2_shape)
        if dtype == "float32":
            inputs = [self.random.randn(*shape) for shape in shapes]
        else:
            inputs = [self.random.randint(-10, 10, shape, dtype=dtype) for shape in shapes]
        for i in nan_inputs:
            inputs[i].flat[:3] = [np.nan, np.inf, -np.inf]
        inputs += [np.array(value, dtype=np.float32) for value in scalars]
        if out:
            inputs.append(np.zeros((batch1_shape[1], batch2_shape[2]), dtype=dtype))
        return tuple(inputs)

    def create_model(self, alpha, beta):
        class aten_addbmm(torch.nn.Module):
            def __init__(self, alpha, beta):
                super().__init__()
                self.alpha = alpha
                self.beta = beta

            def forward(self, x, batch1, batch2):
                return torch.addbmm(x, batch1, batch2, alpha=self.alpha, beta=self.beta)

        return aten_addbmm(alpha, beta), "aten::addbmm"

    @pytest.mark.parametrize("kwargs_to_prepare_input", [
        {"input_shape": (3, 3), "batch1_shape": (2, 3, 3), "batch2_shape": (2, 3, 3)},
        {"input_shape": (2, 4), "batch1_shape": (3, 2, 5), "batch2_shape": (3, 5, 4)},
        {"input_shape": (10, 1), "batch1_shape": (1, 10, 5), "batch2_shape": (1, 5, 1)},
        # input is broadcast to the shape of the result
        {"input_shape": (4,), "batch1_shape": (3, 2, 5), "batch2_shape": (3, 5, 4)},
        {"input_shape": (2, 1), "batch1_shape": (3, 2, 5), "batch2_shape": (3, 5, 4)},
        {"input_shape": (1, 1), "batch1_shape": (3, 2, 5), "batch2_shape": (3, 5, 4)},
    ])
    @pytest.mark.parametrize("alpha,beta", [
        (1., 1.), (0., 1.), (1., 0.), (-5., -6.), (0.5, 0.75), (1, 1), (3, 2), (2, 0),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_addbmm(self, kwargs_to_prepare_input, alpha, beta, ie_device, precision, ir_version):
        self._test(*self.create_model(alpha, beta), ie_device, precision, ir_version,
                   kwargs_to_prepare_input=kwargs_to_prepare_input)

    # PyTorch drops the fractional part of alpha and beta for integer tensors
    @pytest.mark.parametrize("dtype", ["int32", "int64"])
    @pytest.mark.parametrize("alpha,beta", [(1, 1), (3, 2), (2, 0), (1.5, 2.5), (-1.5, 0.5)])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_addbmm_int(self, dtype, alpha, beta, ie_device, precision, ir_version):
        self._test(*self.create_model(alpha, beta), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"dtype": dtype})

    # A zero scalar makes PyTorch ignore the content of the tensors it multiplies
    @pytest.mark.parametrize("alpha,beta,nan_inputs", [
        (1., 0., (0,)), (2, 0, (0,)), (0., 1., (1, 2)), (0, 0, (0, 1, 2)),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_addbmm_zero_scalars(self, alpha, beta, nan_inputs, ie_device, precision, ir_version):
        self._test(*self.create_model(alpha, beta), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"nan_inputs": nan_inputs})

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_addbmm_default_scalars(self, ie_device, precision, ir_version):
        class aten_addbmm_default(torch.nn.Module):
            def forward(self, x, batch1, batch2):
                return torch.addbmm(x, batch1, batch2)

        self._test(aten_addbmm_default(), "aten::addbmm", ie_device, precision, ir_version)

    @pytest.mark.parametrize("alpha,beta,dtype,nan_inputs", [
        (2., 3., "float32", ()), (2., 0., "float32", ()), (2., 0., "float32", (0,)), (0., 3., "float32", (1, 2)),
        (0., 0., "float32", (0, 1, 2)), (1.5, 0.5, "int32", ()),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_addbmm_runtime_scalars(self, alpha, beta, dtype, nan_inputs, ie_device, precision, ir_version):
        class aten_addbmm_runtime(torch.nn.Module):
            def forward(self, x, batch1, batch2, alpha, beta):
                return torch.addbmm(x, batch1, batch2, alpha=alpha.item(), beta=beta.item())

        self._test(aten_addbmm_runtime(), "aten::addbmm", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"scalars": (alpha, beta), "dtype": dtype, "nan_inputs": nan_inputs})

    @pytest.mark.parametrize("dtype", ["float32", "int32"])
    @pytest.mark.parametrize("alpha,beta", [(1, 1), (2, 3), (2, 0)])
    @pytest.mark.parametrize("trace_model", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_addbmm_out(self, dtype, alpha, beta, trace_model, ie_device, precision, ir_version):
        class aten_addbmm_out(torch.nn.Module):
            def __init__(self, alpha, beta):
                super().__init__()
                self.alpha = alpha
                self.beta = beta

            def forward(self, x, batch1, batch2, out):
                res = torch.addbmm(x, batch1, batch2, alpha=self.alpha, beta=self.beta, out=out)
                return res, out

        self._test(aten_addbmm_out(alpha, beta), "aten::addbmm", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"dtype": dtype, "out": True}, trace_model=trace_model)
