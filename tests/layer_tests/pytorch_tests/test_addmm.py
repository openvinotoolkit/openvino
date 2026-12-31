# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestAddMM(PytorchLayerTest):
    def _prepare_input(self, input_shape=(2, 2), matrix1_shape=(2, 2), matrix2_shape=(2, 2)):
        return (
            self.random.randn(*input_shape),
            self.random.randn(*matrix1_shape),
            self.random.randn(*matrix2_shape)
        )

    def create_model(self, alpha, beta):
        import torch

        class aten_addmm(torch.nn.Module):
            def __init__(self, alpha, beta):
                super().__init__()
                self.alpha = alpha
                self.beta = beta

            def forward(self, m0, m1, m2):
                return torch.addmm(m0, m1, m2, alpha=self.alpha, beta=self.beta)


        return aten_addmm(alpha, beta), 'aten::addmm'

    @pytest.mark.parametrize("kwargs_to_prepare_input", [
        {"input_shape": (3, 3), 'matrix1_shape': (3, 3), 'matrix2_shape': (3, 3)},
        {"input_shape": (2, 2), 'matrix1_shape': (2, 3), 'matrix2_shape': (3, 2)},
        {"input_shape": (10, 1), 'matrix1_shape': (10, 5), 'matrix2_shape': (5, 1)},
        {"input_shape": (1, 2), 'matrix1_shape': (1, 10), 'matrix2_shape': (10, 2)},
        {"input_shape": (1, 1), 'matrix1_shape': (1, 10), 'matrix2_shape': (10, 1)},

    ])
    @pytest.mark.parametrize("alpha,beta",
                             [(1., 1.), (0., 1.), (1., 0.), (1., 2.), (2., 1.), (-5., -6.), (3., 4.), (0.5, 0.75),
                              (1, 1)])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_addmm(self, kwargs_to_prepare_input, alpha, beta, ie_device, precision, ir_version):
        self._test(*self.create_model(alpha, beta), ie_device, precision, ir_version,
                   kwargs_to_prepare_input=kwargs_to_prepare_input)


class TestBAddBMM(PytorchLayerTest):
    def _prepare_input(self, input_shape=(2, 2), matrix1_shape=(2, 2), matrix2_shape=(2, 2)):
        return (
            self.random.randn(*input_shape),
            self.random.randn(*matrix1_shape),
            self.random.randn(*matrix2_shape)
        )

    def create_model(self, alpha, beta):
        import torch

        class aten_addmm(torch.nn.Module):
            def __init__(self, alpha, beta):
                super().__init__()
                self.alpha = alpha
                self.beta = beta

            def forward(self, m0, m1, m2):
                return torch.baddbmm(m0, m1, m2, alpha=self.alpha, beta=self.beta)


        return aten_addmm(alpha, beta), 'aten::baddbmm'

    @pytest.mark.parametrize("kwargs_to_prepare_input", [
        {"input_shape": (2, 3, 3), 'matrix1_shape': (2, 3, 3), 'matrix2_shape': (2, 3, 3)},
        {"input_shape": (2, 2, 2), 'matrix1_shape': (2, 2, 3), 'matrix2_shape': (2, 3, 2)},
        {"input_shape": (1, 10, 1), 'matrix1_shape': (1, 10, 5), 'matrix2_shape': (1, 5, 1)},
        {"input_shape": (5, 1, 2), 'matrix1_shape': (5, 1, 10), 'matrix2_shape': (5, 10, 2)},
        {"input_shape": (1, 1, 1), 'matrix1_shape': (1, 1, 10), 'matrix2_shape': (1, 10, 1)},

    ])
    @pytest.mark.parametrize("alpha,beta",
                             [  # beta==0 in some cases produce nan in pytorch
                                 (1., 1.),
                                 (0., 1.),
                                 (-5., -6.),
                                 (3., 4.),
                                 (0.5, 0.75),
                                 (1, 1)
                             ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_baddbmm(self, kwargs_to_prepare_input, alpha, beta, ie_device, precision, ir_version):
        self._test(*self.create_model(alpha, beta), ie_device, precision, ir_version,
                   kwargs_to_prepare_input=kwargs_to_prepare_input)


class TestAddMMZeroCoefficients(PytorchLayerTest):
    def _prepare_input(self, op, nan_in):
        if op == "addmm":
            shapes = ((2, 2), (2, 3), (3, 2))
        else:
            shapes = ((2, 2, 2), (2, 2, 3), (2, 3, 2))

        inp = self.random.randn(*shapes[0]).astype(np.float32)
        m1 = self.random.randn(*shapes[1]).astype(np.float32)
        m2 = self.random.randn(*shapes[2]).astype(np.float32)

        if nan_in == "input":
            inp.flat[0] = np.nan
            if inp.size > 1:
                inp.flat[1] = np.inf
            if inp.size > 2:
                inp.flat[2] = -np.inf
        elif nan_in == "m1":
            m1.flat[0] = np.nan

        return (inp, m1, m2)

    def create_model(self, op, alpha, beta):
        class AtenAddMM(torch.nn.Module):
            def __init__(self, op_name, alpha_val, beta_val):
                super().__init__()
                self.op_name = op_name
                self.alpha = alpha_val
                self.beta = beta_val

            def forward(self, inp, m1, m2):
                if self.op_name == "addmm":
                    return torch.addmm(inp, m1, m2, beta=self.beta, alpha=self.alpha)
                return torch.baddbmm(inp, m1, m2, beta=self.beta, alpha=self.alpha)

        return AtenAddMM(op, alpha, beta), "aten::" + op

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize(
        "op,alpha,beta,nan_in",
        [
            ("addmm", 1.0, 0.0, "input"),
            ("addmm", 2.0, 0.0, "input"),
            ("addmm", 0.0, 1.0, "m1"),
            ("addmm", 0.0, 0.0, "input"),
            ("baddbmm", 1.0, 0.0, "input"),
            ("baddbmm", 0.5, 0.0, "input"),
        ],
    )
    def test_addmm_zero_coefficients(self, op, alpha, beta, nan_in, ie_device, precision, ir_version):
        self._test(
            *self.create_model(op, alpha, beta),
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={"op": op, "nan_in": nan_in},
        )
