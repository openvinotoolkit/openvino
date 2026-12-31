# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import numpy as np
import torch
import openvino as ov

from pytorch_layer_test_class import PytorchLayerTest


class TestIndex(PytorchLayerTest):
    def _prepare_input(self, input_shape, idx=None):
        x = self.random.randn(*input_shape)
        return (x,) if idx is None else (x, idx)

    def create_model(self, model="list"):
        class aten_index_list(torch.nn.Module):
            def forward(self, x, idx):
                return x[idx]

        class aten_index_getitem(torch.nn.Module):
            def forward(self, x, idx):
                return x.__getitem__(idx)

        class aten_index_list_bool(torch.nn.Module):
            def forward(self, x, idx):
                return x[idx.to(torch.bool)]

        class aten_index_getitem_bool(torch.nn.Module):
            def forward(self, x, idx):
                return x.__getitem__(idx.to(torch.bool))

        class aten_index_bool_with_axis(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.idx = torch.tensor([1, 0, 1, 0, 1], dtype=torch.bool)

            def forward(self, x):
                return x[:,:,self.idx]

        cases = {
            "list": aten_index_list,
            "getitem": aten_index_getitem,
            "list_with_bool": aten_index_list_bool,
            "getitem_with_bool": aten_index_getitem_bool,
            "bool_with_axis": aten_index_bool_with_axis,
        }

        aten_index = cases[model]

        return aten_index(), "aten::index"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("case", ["list", "getitem"])
    @pytest.mark.parametrize(("input_shape", "idx"), [
        ((1,), np.array(0).astype(int)),
        ([2, 3], np.array(-1).astype(int)),
        ([4, 5, 6], np.array((1, 2)).astype(int)),
        ([7, 8, 9], np.array((-1,  2, -3)).astype(int)),
        ([2, 2, 3, 4], np.array((1,)).astype(int))])
    def test_index(self, input_shape, idx, case, ie_device, precision, ir_version):
        self._test(*self.create_model(case), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_shape": input_shape, "idx": idx})

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("case", ["getitem_with_bool", "list_with_bool"])
    @pytest.mark.parametrize(("input_shape", "idx"), [
        ((1, 2), np.array([[1, 0]]).astype(bool)),
        ((2, 2, 5), np.zeros([2, 2, 5]).astype(bool)),
        ((2, 2, 5), np.ones([2, 2, 5]).astype(bool)),
        ((2, 2, 5), np.array([[[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]],
                              [[1, 1, 0, 0, 1], [0, 0, 1, 1, 0]]], dtype=bool))
    ])
    def test_index_bool(self, input_shape, idx, case, ie_device, precision, ir_version):
        self._test(*self.create_model(case), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_shape": input_shape, "idx": idx})

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_index_bool_with_axis(self, ie_device, precision, ir_version):
        self._test(*self.create_model("bool_with_axis"), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_shape": (2, 2, 5)}, trace_model=True)


class TestIndexRange(PytorchLayerTest):
    def _prepare_input(self, input_shape, idx):
        x = self.random.randn(*input_shape)
        return (x, np.array(idx).astype(np.int32))

    def create_model(self):
        class aten_index_arange(torch.nn.Module):

            def forward(self, x, y):
                x = x.reshape(x.shape[0], -1)
                return x[torch.arange(x.shape[0]), y]

        return aten_index_arange(), "aten::index"

    def create_model2(self):
        class aten_index_arange(torch.nn.Module):

            def forward(self, x, y):
                x = x.reshape(x.shape[0], x.shape[1], -1, 1)
                return x[torch.arange(x.shape[0]), y]

        return aten_index_arange(), "aten::index"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize(("input_shape", "idx"), (
        ((1, 1), [0]),
        ([2, 3], [1, 2]),
        ([7, 8, 9], [1]),
        ([2, 2, 3, 4], [0])))
    def test_index_range(self, input_shape, idx, ie_device, precision, ir_version):
        self._test(*self.create_model(), ie_device, precision, ir_version, kwargs_to_prepare_input={
                   "input_shape": input_shape, "idx": idx}, trace_model=True, dynamic_shapes=False)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize(("input_shape", "idx"), (
        ((1, 1), [0]),
        ([2, 3], [1, 2]),
        ([7, 8, 9], [1]),
        ([2, 2, 3, 4], [0])))
    def test_index_range_free_dims(self, input_shape, idx, ie_device, precision, ir_version):
        self._test(*self.create_model2(), ie_device, precision, ir_version, kwargs_to_prepare_input={
                   "input_shape": input_shape, "idx": idx}, trace_model=True, dynamic_shapes=False)


class TestIndexMask(PytorchLayerTest):
    def _prepare_input(self, input_shape):
        return (self.random.randn(*input_shape),)

    def create_model(self):
        import torch

        class aten_index_mask(torch.nn.Module):
            def forward(self, x):
                return x[x > 0]

        return aten_index_mask(), "aten::index"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize(("input_shape"), ((1, 1),
                                               [2, 3],
                                               [7, 8, 9],
                                               [2, 2, 3, 4]))
    def test_index_mask(self, input_shape, ie_device, precision, ir_version):
        self._test(*self.create_model(), ie_device, precision, ir_version, kwargs_to_prepare_input={
                   "input_shape": input_shape}, trace_model=True, use_convert_model=True)


class TestIndexNone(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(2, 3, 4, 5),)

    class aten_index_list(torch.nn.Module):
        def __init__(self, idxs):
            super().__init__()
            self.idxs = idxs

        def forward(self, x):
            return x[self.idxs]

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("case", ["two_nones", "none_second"])
    def test_index(self, case, ie_device, precision, ir_version):
        idx_a = self.random.torch_randint(0, 2, [14], dtype=torch.int32)
        idx_b = self.random.torch_randint(0, 3, [14], dtype=torch.int32)
        idx_c = self.random.torch_randint(0, 2, [14, 1], dtype=torch.int32)

        if case == "two_nones":
            idxs = (None, None, idx_c, idx_b)
        else:
            idxs = (idx_a, None, idx_c, idx_b)

        self._test(self.aten_index_list(idxs), "aten::index", ie_device, precision,
                   ir_version, use_convert_model=True, trace_model=True)


class TestIndexTrailingDimensions(PytorchLayerTest):
    def _prepare_input(self, prefix, indices):
        return (self.random.randn(*prefix, 4, 5),
                np.asarray(indices[0], dtype=np.int64),
                np.asarray(indices[1], dtype=np.int64))

    @pytest.mark.parametrize("prefix", [(), (3,), (2, 3)])
    @pytest.mark.parametrize("indices", [
        ([0, 3, 1], [4, 0, 2]),
        ([-1, 0, -2], [-1, -3, 2]),
        ([-4, 3], [-5, 4]),
        ([[0], [3]], [[0, 2, 4]]),
        (2, [0, -1]),
        (2, -1),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_index_trailing(self, prefix, indices, ie_device, precision, ir_version):
        class Model(torch.nn.Module):
            def forward(self, x, rows, columns):
                return torch.ops.aten.index.Tensor(x, [None] * len(prefix) + [rows, columns])

        self._test(Model(), "aten::index", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"prefix": prefix, "indices": indices}, trace_model=True)

    @pytest.mark.parametrize("prefix", [(), (3,), (2, 3)])
    @pytest.mark.parametrize("invalid_index", [(-5, 0), (4, -5), (0, 5), (3, -6)])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_index_trailing_out_of_bounds(self, prefix, invalid_index, ie_device, precision, ir_version):
        class Model(torch.nn.Module):
            def forward(self, x, rows, columns):
                return torch.ops.aten.index.Tensor(x, [None] * len(prefix) + [rows, columns])

        model = Model().eval()
        data = torch.arange(1, np.prod((*prefix, 4, 5)) + 1, dtype=torch.float32).reshape(*prefix, 4, 5)
        example = (data, torch.tensor([0, -1, 0]), torch.tensor([-1, 0, -1]))
        use_torch_export = self.use_torch_export()
        captured = torch.export.export(model, example) if use_torch_export else torch.jit.trace(model, example)
        converted = ov.convert_model(captured, dynamo=use_torch_export)
        converted.reshape({converted.input(0): [-1] * data.ndim})
        compiled = ov.Core().compile_model(converted, ie_device)
        rows = torch.tensor([0, invalid_index[0], -1])
        columns = torch.tensor([-1, invalid_index[1], 0])
        with pytest.raises(IndexError):
            model(data, rows, columns)
        # Invalid coordinates produce zero and must never spill into another axis.
        expected = model(data, rows[[0, 2]], columns[[0, 2]]).numpy()
        expected = np.insert(expected, 1, 0, axis=-1)
        actual = compiled((data.numpy(), rows.numpy(), columns.numpy()))[0]
        np.testing.assert_array_equal(actual, expected)


class TestIndexNegativeNonTrailing(PytorchLayerTest):
    def _prepare_input(self, input_shape, indices):
        return (self.random.randn(*input_shape),
                np.asarray(indices[0], dtype=np.int64),
                np.asarray(indices[1], dtype=np.int64))

    # The axes indexed by "i" and "j" have sizes 4 and 5.
    @pytest.mark.parametrize(("input_shape", "axes"), [
        ((4, 5, 3), ("i", "j")),
        ((2, 4, 5, 3), (None, "i", "j")),
        ((4, 3, 5), ("i", None, "j")),
        ((2, 4, 3, 5), (None, "i", None, "j")),
        ((4, 5, 4, 3), ("i", "j", "i")),
    ])
    @pytest.mark.parametrize("indices", [
        ([3, 1, 0], [4, 0, 2]),
        ([-1, 0, -2], [4, 0, 2]),
        ([3, 1, 0], [-1, -3, 2]),
        ([-1, 0, -4], [-1, -3, -5]),
        ([[0], [-1]], [[0, -2, 4]]),
        (2, [0, -1]),
        (-2, -1),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_index_negative_non_trailing(self, input_shape, axes, indices, ie_device, precision, ir_version):
        class Model(torch.nn.Module):
            def forward(self, x, i, j):
                index = {"i": i, "j": j}
                return torch.ops.aten.index.Tensor(x, [index.get(axis) for axis in axes])

        self._test(Model(), "aten::index", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_shape": input_shape, "indices": indices}, trace_model=True)


class TestIndexConstantNonTrailing(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(4, 5, 3),)

    @pytest.mark.parametrize("indices", [
        ([3, 1, 0], [4, 0, 2]),
        ([-1, 0, -4], [-1, 3, -5]),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_index_constant_non_trailing(self, indices, ie_device, precision, ir_version):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("i", torch.tensor(indices[0]))
                self.register_buffer("j", torch.tensor(indices[1]))

            def forward(self, x):
                return x[self.i, self.j]

        self._test(Model(), "aten::index", ie_device, precision, ir_version, trace_model=True)


class TestIndexMaskWithNegative(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(4, 5, 3),
                np.array([True, False, True, True]),
                np.array([-1, 2, -3], dtype=np.int64))

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_index_mask_with_negative(self, ie_device, precision, ir_version):
        class Model(torch.nn.Module):
            def forward(self, x, mask, j):
                return x[mask, j]

        self._test(Model(), "aten::index", ie_device, precision, ir_version, trace_model=True)


class TestIndexNonZeroNonTrailing(PytorchLayerTest):
    class Model(torch.nn.Module):
        def forward(self, x, mask):
            rows, columns = torch.where(mask)
            return x[rows, columns]

    def _prepare_input(self):
        return (self.random.randn(4, 5, 3), self.random.random_bool(4, 5))

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_index_non_zero_non_trailing(self, ie_device, precision, ir_version):
        self._test(self.Model(), "aten::index", ie_device, precision, ir_version, trace_model=True)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_index_non_zero_is_not_wrapped(self, ie_device, precision, ir_version):
        # Positions found by NonZero are never negative. FuseMOE does not match if they are wrapped.
        example = (torch.ones(4, 5, 3), torch.ones(4, 5, dtype=torch.bool))
        converted = ov.convert_model(torch.jit.trace(self.Model(), example), example_input=example)
        op_types = {op.get_type_name() for op in converted.get_ops()}
        assert "NonZero" in op_types
        assert not op_types & {"Less", "Select"}


class TestIndexNarrowedNonZeroNonTrailing(PytorchLayerTest):
    def _prepare_input(self):
        mask = np.zeros((2, 129), dtype=bool)
        mask[1, 128] = True
        return (self.random.randn(2, 129, 3), mask)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_index_narrowed_non_zero_non_trailing(self, ie_device, precision, ir_version):
        class Model(torch.nn.Module):
            def forward(self, x, mask):
                rows, columns = torch.where(mask)
                # Position 128 becomes -128 in int8, so it has to be wrapped like any other negative index.
                return x[rows, columns.to(torch.int8).long()]

        self._test(Model(), "aten::index", ie_device, precision, ir_version, trace_model=True)
