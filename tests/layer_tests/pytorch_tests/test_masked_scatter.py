# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import openvino as ov
from openvino.frontend import OpConversionFailure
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


ROW_MASK_FORMS = [
    "expand",
    "expand_to_device",
    "expand_to_bool",
    "unsqueeze",
    "lower_rank",
    "two_row_dims",
    "full_tensor",
    "no_rows",
]


def row_mask_spec(mask_form, rank):
    """Row rank and mask token of a mask form; ids are in [0, 3), so token 3 selects no rows."""
    if mask_form == "full_tensor":
        row_rank = rank
    elif mask_form == "two_row_dims":
        row_rank = 2
    else:
        row_rank = 1
    token = 3 if mask_form == "no_rows" else 1
    return row_rank, token


class DirectMaskScatter(torch.nn.Module):
    def forward(self, data, mask, source):
        return torch.masked_scatter(data, mask, source)


class ExpandMaskScatter(torch.nn.Module):
    def __init__(self, target_dim0: int, target_dim1: int, target_dim2: int):
        super().__init__()
        self.target_dim0 = target_dim0
        self.target_dim1 = target_dim1
        self.target_dim2 = target_dim2

    def forward(self, data, base_mask, source):
        return torch.masked_scatter(
            data, base_mask.expand(self.target_dim0, self.target_dim1, self.target_dim2), source
        )


class InplaceMaskScatter(torch.nn.Module):
    def forward(self, data, mask, source):
        return data.masked_scatter_(mask, source)


class TestMaskedScatterRows(PytorchLayerTest):
    # The mask is constant over the trailing row dims of the data, so whole rows are copied.
    def create_model(self, mask_form, rank=3, out=False, inplace=False):
        row_rank, token = row_mask_spec(mask_form, rank)

        class AtenMaskedScatterRows(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if inplace:
                    self.forward = self.forward_inplace
                if out:
                    self.forward = self.forward_out

            def row_mask(self, data, ids):
                mask = ids == token
                if mask_form == "expand_to_bool":
                    mask = mask.to(torch.int64)
                for _ in range(row_rank):
                    mask = mask.unsqueeze(-1)
                if mask_form in ("expand", "expand_to_device", "expand_to_bool"):
                    mask = mask.expand_as(data)
                if mask_form == "expand_to_device":
                    return mask.to(data.device)
                if mask_form == "expand_to_bool":
                    return mask.to(torch.bool)
                return mask

            def forward(self, data, ids, source):
                return data.masked_scatter(self.row_mask(data, ids), source)

            def forward_inplace(self, data, ids, source):
                return data.masked_scatter_(self.row_mask(data, ids), source), data

            def forward_out(self, data, ids, source, out_tensor):
                res = torch.ops.aten.masked_scatter.out(data, self.row_mask(data, ids), source, out=out_tensor)
                return res, out_tensor

        op_name = "aten::masked_scatter_" if inplace else "aten::masked_scatter"
        return AtenMaskedScatterRows(), op_name

    def _prepare_input(self, shape, mask_form, partial_row, out=False, x_dtype="float32"):
        row_rank, token = row_mask_spec(mask_form, len(shape))
        if mask_form == "lower_rank":
            ids_shape = shape[1:-row_rank]
        else:
            ids_shape = shape[:-row_rank]
        if np.issubdtype(np.dtype(x_dtype), np.integer):
            data = self.random.randint(-20, 20, size=shape, dtype=x_dtype)
        else:
            data = self.random.randn(*shape, dtype=x_dtype)
        ids = np.array(self.random.randint(0, 3, size=ids_shape), dtype="int64")
        mask = np.asarray(ids == token).reshape(list(ids_shape) + [1] * row_rank)
        num_selected = int(np.broadcast_to(mask, shape).sum())
        row_size = int(np.prod(shape[-row_rank:]))
        # One extra source row: partial and dropped, or whole and unused.
        num_extra = row_size - 1 if partial_row else row_size
        if np.issubdtype(np.dtype(x_dtype), np.integer):
            source = self.random.randint(-20, 20, size=(num_selected + num_extra,), dtype=x_dtype)
        else:
            source = self.random.randn(num_selected + num_extra, dtype=x_dtype)
        if not partial_row:
            source = source.reshape(-1, shape[-1])
        if not out:
            return (data, ids, source)
        return (data, ids, source, np.zeros_like(data))

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("shape", [[1, 10, 8], [2, 7, 16], [2, 5, 4, 3], [2, 300, 4]])
    @pytest.mark.parametrize("mask_form", ROW_MASK_FORMS)
    @pytest.mark.parametrize("partial_row", [True, False])
    @pytest.mark.parametrize("out", [True, False])
    def test_masked_scatter_rows(self, shape, mask_form, partial_row, out, ie_device, precision, ir_version):
        self._test(*self.create_model(mask_form, rank=len(shape), out=out), ie_device, precision, ir_version,
                   trace_model=True,
                   kwargs_to_prepare_input={"shape": shape, "mask_form": mask_form, "partial_row": partial_row,
                                            "out": out})

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("input_dtype", ["float16", "int64", "int32"])
    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.parametrize("dyn_shapes", [True, False])
    def test_masked_scatter_rows_dtypes_and_inplace(self, input_dtype, inplace, dyn_shapes, ie_device, precision,
                                                    ir_version):
        if dyn_shapes and self.use_torch_export():
            pytest.skip("dynamic_shapes_for_export is covered in test_masked_scatter_rows_without_nonzero")
        shape = [2, 7, 16]
        self._test(*self.create_model("expand", rank=len(shape), inplace=inplace), ie_device, precision, ir_version,
                   trace_model=True, dynamic_shapes=dyn_shapes,
                   kwargs_to_prepare_input={"shape": shape, "mask_form": "expand", "partial_row": False,
                                            "x_dtype": input_dtype})

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("mask_form", ROW_MASK_FORMS)
    @pytest.mark.parametrize("capture", ["trace", "export", "export_dynamic"])
    def test_masked_scatter_rows_without_nonzero(self, mask_form, capture, ie_device, precision, ir_version):
        if ie_device != "CPU" or precision != "FP32":
            pytest.skip("graph structure does not depend on device or precision")
        shape = [2, 7, 16]
        model, _ = self.create_model(mask_form, rank=len(shape))
        self._reset_random_state()
        inputs_list = []
        for array in self._prepare_input(shape, mask_form, partial_row=False):
            inputs_list.append(torch.from_numpy(array))
        data, ids, source = inputs_list
        # Many more source rows than data rows: the Concat must not grow with the source.
        source_rep = source.repeat(100, 1)
        inputs = (data, ids, source_rep)
        if capture == "trace":
            captured = torch.jit.trace(model, inputs)
        elif capture == "export":
            captured = torch.export.export(model, inputs)
        else:
            batch_dim = torch.export.Dim("batch", min=1, max=8)
            seq_dim = torch.export.Dim("seq", min=2, max=64)
            src_dim = torch.export.Dim("src_rows", min=1, max=4096)
            if mask_form == "full_tensor":
                ids_dyn = {}
            elif mask_form == "two_row_dims":
                ids_dyn = {0: batch_dim}
            elif mask_form == "lower_rank":
                ids_dyn = {0: seq_dim}
            else:
                ids_dyn = {0: batch_dim, 1: seq_dim}
            dyn_spec = {"data": {0: batch_dim, 1: seq_dim}, "ids": ids_dyn, "source": {0: src_dim}}
            captured = torch.export.export(model, inputs, dynamic_shapes=dyn_spec)
        ov_model = ov.convert_model(captured)
        if capture != "export":
            ov_model.reshape({port: list(tensor.shape) for port, tensor in zip(ov_model.inputs, inputs)})
        op_types = set()
        for op_node in ov_model.get_ordered_ops():
            op_types.add(op_node.get_type_name())
            if op_node.get_type_name() == "Concat":
                assert np.prod(list(op_node.get_output_shape(0))) <= 2 * data.numel(), f"source-sized Concat: {op_node}"
        assert "NonZero" not in op_types, f"expected the row lowering; ops: {op_types}"
        assert "CumSum" in op_types, f"expected the row lowering; ops: {op_types}"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("capture", ["export", "trace"])
    @pytest.mark.parametrize("expand", [False, True])
    def test_masked_scatter_mask_broadcasts_self(self, capture, expand, ie_device, precision, ir_version):
        # torch.masked_scatter broadcasts self by the mask: [1, 5, 4] with a [3, 5, 1] mask gives [3, 5, 4].
        if precision != "FP32":
            pytest.skip("broadcast semantics do not depend on precision")
        self._reset_random_state()
        data = torch.from_numpy(self.random.randn(1, 5, 4, dtype="float32"))
        if expand:
            model = ExpandMaskScatter(3, 5, 4)
            mask = torch.from_numpy(self.random.randint(0, 2, size=(1, 5, 1)).astype("bool"))
        else:
            model = DirectMaskScatter()
            mask = torch.from_numpy(self.random.randint(0, 2, size=(3, 5, 1)).astype("bool"))
        source = torch.from_numpy(self.random.randn(60, dtype="float32"))
        inputs = (data, mask, source)
        captured = torch.export.export(model, inputs) if capture == "export" else torch.jit.trace(model, inputs)
        compiled = ov.compile_model(ov.convert_model(captured), ie_device, {"INFERENCE_PRECISION_HINT": "f32"})
        result = compiled([tensor.numpy() for tensor in inputs])[0]
        np.testing.assert_allclose(result, model(*inputs).numpy(), rtol=1e-5, atol=1e-5)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize(
        ("data_shape", "mask_shape"),
        [
            ((0, 4, 3), (0, 4, 1)),
            ((2, 4, 0), (2, 4, 1)),
            ((1, 0, 4), (3, 0, 1)),
            ((0, 4), (2, 0, 4)),
            ((1, 4), (0, 4)),
        ],
    )
    def test_masked_scatter_static_empty(self, data_shape, mask_shape, ie_device, precision, ir_version):
        if precision != "FP32":
            pytest.skip("empty-shape semantics do not depend on precision")
        inputs = (torch.zeros(*data_shape), torch.ones(*mask_shape, dtype=torch.bool), torch.zeros(0))
        expected_shape = tuple(DirectMaskScatter()(*inputs).shape)
        ov_model = ov.convert_model(torch.export.export(DirectMaskScatter(), inputs))
        op_types = {op_node.get_type_name() for op_node in ov_model.get_ordered_ops()}
        if data_shape != expected_shape:
            assert "Broadcast" in op_types
        compiled = ov.compile_model(ov_model, ie_device)
        result = compiled([tensor.numpy() for tensor in inputs])[0]
        assert result.shape == expected_shape

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_masked_scatter_rows_dynamic_empty(self, ie_device, precision, ir_version):
        # The row lowering must also handle a runtime empty row axis and an empty source.
        if precision != "FP32":
            pytest.skip("empty-shape semantics do not depend on precision")
        model, _ = self.create_model("expand")
        example = (torch.zeros(1, 7, 4), torch.ones(1, 7, dtype=torch.int64), torch.zeros(28))
        seq_dim = torch.export.Dim("seq", min=0, max=64)
        src_dim = torch.export.Dim("src", min=0, max=4096)
        dynamic_shapes = {"data": {1: seq_dim}, "ids": {1: seq_dim}, "source": {0: src_dim}}
        exported = torch.export.export(model, example, dynamic_shapes=dynamic_shapes)
        compiled = ov.compile_model(ov.convert_model(exported), ie_device)
        empty = (np.zeros((1, 0, 4), np.float32), np.zeros((1, 0), np.int64), np.zeros(0, np.float32))
        result = compiled(empty)[0]
        assert result.shape == (1, 0, 4)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize(
        ("model", "shapes"),
        [
            (ExpandMaskScatter(3, 5, 4), [[2, 5, 4], [1, 5, 1], [60]]),
            (ExpandMaskScatter(2, 5, 8), [[2, 5, 4], [2, 5, 1], [60]]),
            (InplaceMaskScatter(), [[1, 5, 4], [3, 5, 1], [60]]),
        ],
    )
    def test_masked_scatter_incompatible_mask(self, model, shapes, ie_device, precision, ir_version):
        if ie_device != "CPU" or precision != "FP32":
            pytest.skip("checks conversion only")
        typed_inputs = [(shapes[0], ov.Type.f32), (shapes[1], ov.Type.boolean), (shapes[2], ov.Type.f32)]
        with pytest.raises((RuntimeError, OpConversionFailure), match="Incompatible shapes of self and mask"):
            ov.convert_model(torch.jit.script(model), input=typed_inputs)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_masked_scatter_rows_short_source(self, ie_device, precision, ir_version):
        # torch raises when the mask selects more elements than source has. The row lowering cannot raise
        # without dynamic shapes, so rows past the source are filled with zeros.
        if ie_device != "CPU" or precision != "FP32":
            pytest.skip("checks a documented result, not device numerics")
        model, _ = self.create_model("expand")
        self._reset_random_state()
        data = self.random.randn(2, 5, 4, dtype="float32")
        ids = np.array([[1, 0, 1, 1, 0], [0, 1, 0, 0, 0]])
        short_source = np.arange(1, 7, dtype="float32")
        with pytest.raises(RuntimeError):
            model(torch.from_numpy(data), torch.from_numpy(ids), torch.from_numpy(short_source))
        example = (torch.from_numpy(data), torch.from_numpy(ids), torch.zeros(16))
        compiled = ov.compile_model(ov.convert_model(model, example_input=example), "CPU",
                                    {"INFERENCE_PRECISION_HINT": "f32"})
        result = compiled((data, ids, short_source))[0]
        expected = data.copy()
        selected_rows = np.zeros((4, 4), dtype="float32")
        selected_rows[0] = short_source[:4]
        expected[ids == 1] = selected_rows
        np.testing.assert_array_equal(result, expected)
