# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import openvino as ov
import pytest
import torch
from packaging.version import parse as parse_version

from pytorch_layer_test_class import PytorchLayerTest


class TestMaskedScatter(PytorchLayerTest):
    def _prepare_input(self, shape, x_dtype="float32", mask_dtype="bool", out=False):
        x = self.random.randn(*shape, dtype=x_dtype)
        mask = (x > 0.5).astype(mask_dtype)
        source = np.arange(np.size(x)).reshape(shape).astype(x_dtype)
        if not out:
            return (x, mask, source)
        y = np.zeros_like(x).astype(x_dtype)
        return (x, mask, source, y)

    def create_model(self, out=False, inplace=False):
        class aten_masked_scatter(torch.nn.Module):
            def __init__(self, out, inplace):
                super().__init__()
                if inplace:
                    self.forward = self.forward_inplace
                if out:
                    self.forward = self.forward_out
                    self.out_op = PytorchLayerTest.out_variant(torch.masked_scatter, torch.ops.aten.masked_scatter.out)

            def forward(self, x, mask, source):
                return torch.masked_scatter(x, mask, source)

            def forward_out(self, x, mask, source, out):
                return self.out_op(x, mask, source, out=out), out

            def forward_inplace(self, x, mask, source):
                return x.masked_scatter_(mask, source), x


        return aten_masked_scatter(out, inplace), "aten::masked_scatter" if not inplace else "aten::masked_scatter_"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("shape", [[2, 5], [10, 10], [2, 3, 4], [10, 5, 10, 3], [2, 6, 4, 1]])
    @pytest.mark.parametrize("input_dtype", ["float32", "int32", "float", "int", "uint8"])
    @pytest.mark.parametrize("mask_dtype", ["bool"])
    @pytest.mark.parametrize("out", [True, False])
    def test_masked_scatter(self, shape, input_dtype, mask_dtype, out, ie_device, precision, ir_version):
        self._test(*self.create_model(out), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "x_dtype": input_dtype, "mask_dtype": mask_dtype, "out": out})

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("shape", [[2, 5], [10, 10], [2, 3, 4], [10, 5, 10, 3], [2, 6, 4, 1]])
    @pytest.mark.parametrize("input_dtype", ["float32", "int32", "float", "int", "uint8"])
    @pytest.mark.parametrize("mask_dtype", ["bool"])
    @pytest.mark.precommit_torch_export
    def test_masked_scatter_inplace(self, shape, input_dtype, mask_dtype, ie_device, precision, ir_version):
        self._test(*self.create_model(inplace=True), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "x_dtype": input_dtype, "mask_dtype": mask_dtype})

    @pytest.mark.skipif(parse_version(torch.__version__) >= parse_version("2.1.0"), reason="pytorch 2.1 and above does not support nonboolean mask")
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("shape", [[2, 5], [10, 10], [2, 3, 4], [10, 5, 10, 3], [2, 6, 4, 1]])
    @pytest.mark.parametrize("input_dtype", ["float32", "int32", "float", "int", "uint8"])
    @pytest.mark.parametrize("mask_dtype", ["uint8"])
    @pytest.mark.parametrize("out", [True, False])
    def test_masked_scatter_u8(self, shape, input_dtype, mask_dtype, out, ie_device, precision, ir_version):
        self._test(*self.create_model(out), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "x_dtype": input_dtype, "mask_dtype": mask_dtype, "out": out})

    @pytest.mark.skipif(parse_version(torch.__version__) >= parse_version("2.1.0"), reason="pytorch 2.1 and above does not support nonboolean mask")
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("shape", [[2, 5], [10, 10], [2, 3, 4], [10, 5, 10, 3], [2, 6, 4, 1]])
    @pytest.mark.parametrize("input_dtype", ["float32", "int32", "float", "int", "uint8"])
    @pytest.mark.parametrize("mask_dtype", ["uint8"])
    def test_masked_scatter_inplace_u8(self, shape, input_dtype, mask_dtype, ie_device, precision, ir_version):
        self._test(*self.create_model(inplace=True), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "x_dtype": input_dtype, "mask_dtype": mask_dtype})


ROW_MASK_FORMS = ["expand", "expand_to_device", "unsqueeze", "lower_rank", "two_row_dims", "no_rows"]


def row_mask_spec(mask_form):
    """Row rank and mask token of a mask form; ids are in [0, 3), so token 3 selects no rows."""
    if mask_form == "two_row_dims":
        row_rank = 2
    else:
        row_rank = 1
    if mask_form == "no_rows":
        token = 3
    else:
        token = 1
    return row_rank, token


class TestMaskedScatterRows(PytorchLayerTest):
    # The mask is constant over the trailing row dims of the data, so whole rows are copied.
    def _prepare_input(self, shape, mask_form, partial_row, out=False):
        row_rank, token = row_mask_spec(mask_form)
        if mask_form == "lower_rank":
            ids_shape = shape[1:-row_rank]
        else:
            ids_shape = shape[:-row_rank]
        data = self.random.randn(*shape, dtype="float32")
        ids = self.random.randint(0, 3, size=ids_shape).astype("int64")
        mask = (ids == token).reshape(ids_shape + [1] * row_rank)
        num_selected = int(np.broadcast_to(mask, shape).sum())
        row_size = int(np.prod(shape[-row_rank:]))
        # One extra source row: partial and dropped, or whole and unused.
        if partial_row:
            num_extra = row_size - 1
        else:
            num_extra = row_size
        source = self.random.randn(num_selected + num_extra, dtype="float32")
        if not partial_row:
            source = source.reshape(-1, shape[-1])
        if not out:
            return (data, ids, source)
        return (data, ids, source, np.zeros_like(data))

    def create_model(self, mask_form, out=False):
        row_rank, token = row_mask_spec(mask_form)

        class AtenMaskedScatterRows(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if out:
                    self.forward = self.forward_out

            def row_mask(self, data, ids):
                mask = ids == token
                for _ in range(row_rank):
                    mask = mask.unsqueeze(-1)
                if mask_form in ("expand", "expand_to_device"):
                    mask = mask.expand_as(data)
                if mask_form == "expand_to_device":
                    return mask.to(data.device)
                return mask

            def forward(self, data, ids, source):
                return data.masked_scatter(self.row_mask(data, ids), source)

            def forward_out(self, data, ids, source, out):
                return torch.ops.aten.masked_scatter.out(data, self.row_mask(data, ids), source, out=out), out

        return AtenMaskedScatterRows(), "aten::masked_scatter"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("shape", [[1, 10, 8], [2, 7, 16], [2, 5, 4, 3]])
    @pytest.mark.parametrize("mask_form", ROW_MASK_FORMS)
    @pytest.mark.parametrize("partial_row", [True, False])
    @pytest.mark.parametrize("out", [True, False])
    def test_masked_scatter_rows(self, shape, mask_form, partial_row, out, ie_device, precision, ir_version):
        self._test(*self.create_model(mask_form, out), ie_device, precision, ir_version, trace_model=True,
                   kwargs_to_prepare_input={"shape": shape, "mask_form": mask_form, "partial_row": partial_row,
                                            "out": out})

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("mask_form", ROW_MASK_FORMS)
    @pytest.mark.parametrize("capture", ["trace", "export"])
    def test_masked_scatter_rows_without_nonzero(self, mask_form, capture, ie_device, precision, ir_version):
        if ie_device != "CPU" or precision != "FP32":
            pytest.skip("graph structure does not depend on device or precision")
        model, _ = self.create_model(mask_form)
        self._reset_random_state()
        inputs_list = []
        for array in self._prepare_input([2, 7, 16], mask_form, partial_row=False):
            inputs_list.append(torch.from_numpy(array))
        inputs = tuple(inputs_list)
        if capture == "trace":
            captured = torch.jit.trace(model, inputs)
        else:
            captured = torch.export.export(model, inputs)
        ov_model = ov.convert_model(captured)
        op_types = set()
        for op in ov_model.get_ordered_ops():
            op_types.add(op.get_type_name())
        assert "NonZero" not in op_types, f"expected the row lowering; ops: {op_types}"
        assert "CumSum" in op_types, f"expected the row lowering; ops: {op_types}"
