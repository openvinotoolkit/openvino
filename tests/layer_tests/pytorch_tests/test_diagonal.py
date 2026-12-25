# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest

COMPLEX_PART_COUNT = 2
REAL_PART_INDEX = 0
IMAG_PART_INDEX = 1
DEFAULT_DIM1 = 0
DEFAULT_DIM2 = 1
OFFSET_BOUNDS_SHAPE = (4, 5)
INT64_MAX = 2**63 - 1
INT64_MIN = -(2**63)


class TestDiagonal(PytorchLayerTest):
    def _prepare_input(self, shape, dtype, complex_source=""):
        if complex_source:
            # Trailing axis holds the two parts the complex input is built from.
            shape = (*shape, COMPLEX_PART_COUNT)
        return (self.random.randn(*shape, dtype=dtype),)

    def _export_shapes(self, shape, complex_source=""):
        trailing_part_axes = 1 if complex_source else 0
        rank = len(shape) + trailing_part_axes
        return {"x": (torch.export.Dim.AUTO,) * rank}

    def create_model(self, offset, dim1, dim2, complex_source=""):
        class aten_diagonal(torch.nn.Module):
            def __init__(self, offset, dim1, dim2, complex_source):
                super().__init__()
                self.offset = offset
                self.dim1 = dim1
                self.dim2 = dim2
                self.complex_source = complex_source
                self.real_part_index = REAL_PART_INDEX
                self.imag_part_index = IMAG_PART_INDEX

            def forward(self, x):
                if self.complex_source == "view_as_complex":
                    x = torch.view_as_complex(x)
                elif self.complex_source == "complex":
                    x = torch.complex(x[..., self.real_part_index], x[..., self.imag_part_index])
                elif self.complex_source == "polar":
                    x = torch.polar(x[..., self.real_part_index], x[..., self.imag_part_index])
                res = torch.diagonal(x, offset=self.offset, dim1=self.dim1, dim2=self.dim2)
                if self.complex_source:
                    res = torch.view_as_real(res)
                return res

        return aten_diagonal(offset, dim1, dim2, complex_source), "aten::diagonal"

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
    @pytest.mark.parametrize("dtype", ["float32", "int64", "bool"])
    @pytest.mark.parametrize("dynamic_shapes", [True, False])
    @pytest.mark.parametrize("trace_model", [False, True])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_fx_backend
    @pytest.mark.precommit_torch_export
    def test_diagonal(self, shape, dim1, dim2, offset, dtype, dynamic_shapes, trace_model,
                      ie_device, precision, ir_version):
        self._test(*self.create_model(offset, dim1, dim2), ie_device, precision, ir_version,
                   dynamic_shapes=dynamic_shapes, trace_model=trace_model,
                   dynamic_shapes_for_export=self._export_shapes(shape)
                   if dynamic_shapes else {},
                   kwargs_to_prepare_input={"shape": shape, "dtype": dtype})

    # view_as_complex keeps one data input; torch.complex and torch.polar build it from separate parts.
    @pytest.mark.parametrize("shape,dim1,dim2", [
        ((5, 5), 0, 1),
        ((3, 4, 6), -1, -2),
        ((2, 3, 4, 5), 3, 1),
        # empty input
        ((2, 0, 4), 1, 2),
    ])
    @pytest.mark.parametrize("offset", [0, 1, -3])
    @pytest.mark.parametrize("complex_source", ["view_as_complex", "complex", "polar"])
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("dynamic_shapes", [True, False])
    @pytest.mark.parametrize("trace_model", [False, True])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_fx_backend
    @pytest.mark.precommit_torch_export
    def test_diagonal_complex(self, shape, dim1, dim2, offset, complex_source, dtype, dynamic_shapes, trace_model,
                              ie_device, precision, ir_version):
        if complex_source == "view_as_complex" and 0 in shape:
            pytest.skip("view_as_complex rejects the zero strides of an empty numpy input")
        self._test(*self.create_model(offset, dim1, dim2, complex_source), ie_device, precision, ir_version,
                   dynamic_shapes=dynamic_shapes, trace_model=trace_model,
                   dynamic_shapes_for_export=self._export_shapes(shape, complex_source)
                   if dynamic_shapes else {},
                   kwargs_to_prepare_input={"shape": shape, "dtype": dtype, "complex_source": complex_source})

    # Shape (4, 5): offsets -3 and 4 give one element, offsets <= -4 or >= 5 give an empty diagonal.
    @pytest.mark.parametrize("offset", [
        -3, 4, -4, 5, -5, 6, INT64_MAX,
        pytest.param(INT64_MIN, marks=pytest.mark.skipif(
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
        self._test(*self.create_model(offset, DEFAULT_DIM1, DEFAULT_DIM2), ie_device, precision, ir_version,
                   dynamic_shapes=dynamic_shapes, trace_model=trace_model,
                   dynamic_shapes_for_export=self._export_shapes(OFFSET_BOUNDS_SHAPE)
                   if dynamic_shapes else {},
                   kwargs_to_prepare_input={"shape": OFFSET_BOUNDS_SHAPE, "dtype": "float32"})


class TestDiagonalRuntimeOffset(PytorchLayerTest):
    def _prepare_input(self, shape, offset):
        return (self.random.randn(*shape, dtype="float32"), np.array(offset, dtype=np.int64))

    def create_model(self):
        class aten_diagonal_runtime_offset(torch.nn.Module):
            def forward(self, x, offset: int):
                return torch.diagonal(x, offset=offset)

        return aten_diagonal_runtime_offset(), "aten::diagonal"

    @pytest.mark.parametrize("offset", [
        -3, 4, -4, 5, 2**31, -(2**31) - 1, 2**32, INT64_MAX,
        pytest.param(INT64_MIN, marks=pytest.mark.skipif(
            PytorchLayerTest.use_torch_export() or PytorchLayerTest.use_torch_compile_backend(),
            reason="PyTorch fake tensor overflows on INT64_MIN offset")),
    ])
    @pytest.mark.parametrize("dynamic_shapes", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_fx_backend
    def test_diagonal_runtime_offset_bounds(self, offset, dynamic_shapes, ie_device, precision, ir_version):
        self._test(*self.create_model(), ie_device, precision, ir_version,
                   dynamic_shapes=dynamic_shapes, trace_model=False,
                   kwargs_to_prepare_input={"shape": OFFSET_BOUNDS_SHAPE, "offset": offset})
