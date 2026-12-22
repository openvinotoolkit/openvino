# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestDiagonal(PytorchLayerTest):
    def _prepare_input(self, shape, dtype):
        if dtype == "complex64":
            return (self.random.randn(*shape, 2, dtype="float32"),)
        return (self.random.randn(*shape, dtype=dtype),)

    def create_model(self, offset, dim1, dim2, complex_type=False):
        class aten_diagonal(torch.nn.Module):
            def __init__(self, offset, dim1, dim2, complex_type):
                super().__init__()
                self.offset = offset
                self.dim1 = dim1
                self.dim2 = dim2
                self.complex_type = complex_type

            def forward(self, x):
                if self.complex_type:
                    x = torch.view_as_complex(x)
                res = torch.diagonal(x, offset=self.offset, dim1=self.dim1, dim2=self.dim2)
                if self.complex_type:
                    res = torch.view_as_real(res)
                return res

        return aten_diagonal(offset, dim1, dim2, complex_type), "aten::diagonal"

    @pytest.mark.parametrize("shape,dim1,dim2", [
        ((5, 5), 0, 1),
        ((3, 4, 6), 1, 2),
        ((3, 4, 6), -1, -2),
        ((2, 3, 4, 5), 0, 2),
        ((2, 3, 4, 5), 3, 1),
        ((2, 4, 6, 4, 6), 1, 3),
        ((2, 6, 6, 4, 9), 1, 2),
        # empty input
        ((2, 0, 4), 1, 2),
    ])
    @pytest.mark.parametrize("offset", [0, 1, -1, 3, -3])
    @pytest.mark.parametrize("dtype", ["float32", "int64", "bool", "complex64"])
    @pytest.mark.parametrize("dynamic_shapes", [True, False])
    @pytest.mark.parametrize("trace_model", [False, True])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_fx_backend
    @pytest.mark.precommit_torch_export
    def test_diagonal(self, shape, dim1, dim2, offset, dtype, dynamic_shapes, trace_model,
                      ie_device, precision, ir_version):
        complex_type = dtype == "complex64"
        if complex_type and 0 in shape:
            pytest.skip("view_as_complex rejects the zero strides of an empty numpy input")
        input_rank = len(shape) + complex_type
        self._test(*self.create_model(offset, dim1, dim2, complex_type), ie_device, precision, ir_version,
                   dynamic_shapes=dynamic_shapes, trace_model=trace_model,
                   dynamic_shapes_for_export={"x": (torch.export.Dim.AUTO,) * input_rank}
                   if dynamic_shapes else {},
                   kwargs_to_prepare_input={"shape": shape, "dtype": dtype})

    # Shape (4, 5): offsets -3 and 4 give one element, offsets <= -4 or >= 5 give an empty diagonal.
    @pytest.mark.parametrize("offset", [
        -3, 4, -4, 5, -5, 6, 2**63 - 1,
        pytest.param(-2**63, marks=pytest.mark.skipif(
            PytorchLayerTest.use_torch_export() or PytorchLayerTest.use_torch_compile_backend(),
            reason="PyTorch fake tensor overflows on INT64_MIN offset")),
    ])
    @pytest.mark.parametrize("dynamic_shapes", [True, False])
    @pytest.mark.parametrize("trace_model", [False, True])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_fx_backend
    @pytest.mark.precommit_torch_export
    def test_diagonal_offset_bounds(self, offset, dynamic_shapes, trace_model, ie_device, precision, ir_version):
        self._test(*self.create_model(offset, 0, 1), ie_device, precision, ir_version,
                   dynamic_shapes=dynamic_shapes, trace_model=trace_model,
                   dynamic_shapes_for_export={"x": (torch.export.Dim.AUTO, torch.export.Dim.AUTO)}
                   if dynamic_shapes else {},
                   kwargs_to_prepare_input={"shape": (4, 5), "dtype": "float32"})
