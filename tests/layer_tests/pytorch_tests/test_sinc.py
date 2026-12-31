# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
from pytorch_layer_test_class import PytorchLayerTest


class TestSinc(PytorchLayerTest):
    def _prepare_input(self, input_shape=(3, 3), dtype=np.float32, out=False, out_dtype=None):
        inp = self.random.uniform(-5.0, 5.0, size=input_shape).astype(dtype)
        # Ensure at least one element is exactly 0 to test the x == 0 branch
        if inp.size > 0:
            inp.flat[0] = 0
        if not out:
            return (inp,)
        return (inp, np.zeros(input_shape, dtype=out_dtype or dtype))

    def create_model(self, mode="default"):
        if mode == "inplace":
            class aten_sinc_(torch.nn.Module):
                def forward(self, x):
                    x_copy = x.clone()
                    y = x_copy.sinc_()
                    return y, x_copy

            return aten_sinc_(), "aten::sinc_"

        if mode == "out":
            class aten_sinc_out(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.out_op = PytorchLayerTest.out_variant(torch.sinc, torch.ops.aten.sinc.out)

                def forward(self, x, out):
                    res = self.out_op(x, out=out)
                    return res, out

            return aten_sinc_out(), "aten::sinc"

        class aten_sinc(torch.nn.Module):
            def forward(self, x):
                return torch.sinc(x)

        return aten_sinc(), "aten::sinc"

    @pytest.mark.parametrize("input_shape", [(2, 3), (3, 3, 2)])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16, np.int32])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_sinc(self, input_shape, dtype, ie_device, precision, ir_version):
        custom_eps = 1e-2 if dtype == np.float16 else None
        self._test(*self.create_model(), ie_device, precision, ir_version,
                   custom_eps=custom_eps,
                   kwargs_to_prepare_input={"input_shape": input_shape, "dtype": dtype})

    @pytest.mark.parametrize("input_shape", [(2, 3), (3, 3, 2)])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_sinc_(self, input_shape, dtype, ie_device, precision, ir_version):
        custom_eps = 1e-2 if dtype == np.float16 else None
        self._test(*self.create_model("inplace"), ie_device, precision, ir_version,
                   custom_eps=custom_eps,
                   kwargs_to_prepare_input={"input_shape": input_shape, "dtype": dtype})

    @pytest.mark.parametrize("input_shape", [(2, 3), (3, 3, 2)])
    @pytest.mark.parametrize("dtype,out_dtype", [
        (np.float32, np.float32),
        (np.float16, np.float32),
        (np.int32, np.float32),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_sinc_out(self, input_shape, dtype, out_dtype, ie_device, precision, ir_version):
        self._test(*self.create_model("out"), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_shape": input_shape, "dtype": dtype, "out": True,
                                            "out_dtype": out_dtype})
