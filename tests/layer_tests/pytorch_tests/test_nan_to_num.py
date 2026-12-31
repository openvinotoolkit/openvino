# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import openvino as ov
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestNanToNum(PytorchLayerTest):
    def _prepare_input(self, dtype):
        if np.issubdtype(dtype, np.floating):
            return (np.array([[1.0, np.nan, 3.0], [np.inf, -np.inf, -0.0]], dtype=dtype),)
        return (np.array([[1, 0, 3], [2, -2, 0]], dtype=dtype),)

    def create_model(self, nan, posinf, neginf):
        class aten_nan_to_num(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.nan = nan
                self.posinf = posinf
                self.neginf = neginf

            def forward(self, x):
                return torch.nan_to_num(x, nan=self.nan, posinf=self.posinf, neginf=self.neginf)

        return aten_nan_to_num(), "aten::nan_to_num"

    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize(("dtype", "nan", "posinf", "neginf"), [
        (np.float32, 0.0, None, None),
        (np.float16, None, None, None),
        (np.float32, 1.25, 4.0, -8.0),
        (np.float32, np.inf, None, 7.0),
        (np.int32, None, None, None),
    ])
    def test_nan_to_num(self, ie_device, precision, ir_version, dtype, nan, posinf, neginf):
        if precision == "FP16" and dtype == np.float32 and (posinf is None or neginf is None):
            pytest.skip("The FP32 finite limits exceed the FP16 inference range")
        self._test(*self.create_model(nan, posinf, neginf), ie_device, precision, ir_version,
                   trace_model=True, kwargs_to_prepare_input={"dtype": dtype})

    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_fp64_replacements(self, ie_device, precision, ir_version):
        if ie_device != "CPU" or precision != "FP32":
            pytest.skip("This test inspects the converted graph without compiling it")
        model, _ = self.create_model(1e100, None, -1e100)
        example = (torch.tensor(self._prepare_input(np.float64)[0]),)
        use_export = self.use_torch_export()
        captured = torch.export.export(model, example) if use_export else torch.jit.trace(model, example)
        converted = ov.convert_model(captured, example_input=example, dynamo=use_export)
        assert converted.output().element_type == ov.Type.f64
        replacements = [node.get_data().item() for node in converted.get_ops() if node.get_type_name() == "Constant"]
        assert sorted(replacements) == [-1e100, 1e100, np.finfo(np.float64).max]
