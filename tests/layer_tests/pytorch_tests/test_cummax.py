# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
from openvino import Core, PartialShape, convert_model

from pytorch_layer_test_class import PytorchLayerTest


class aten_cum_extreme(torch.nn.Module):
    def __init__(self, op, dim):
        super().__init__()
        self.op = torch.cummax if op == "cummax" else torch.cummin
        self.dim = dim

    def forward(self, x):
        values, indices = self.op(x, self.dim)
        return values, indices


class aten_cum_extreme_offset(aten_cum_extreme):
    def __init__(self, op, dim, base):
        super().__init__(op, dim)
        self.base = base

    def forward(self, x):
        values, indices = self.op(x, self.dim)
        return values - self.base, indices


class aten_cummax_runtime_dim(torch.nn.Module):
    def forward(self, x, dim: int):
        values, indices = torch.cummax(x, dim)
        return values, indices


class aten_cummin_runtime_dim(torch.nn.Module):
    def forward(self, x, dim: int):
        values, indices = torch.cummin(x, dim)
        return values, indices


class aten_cummax_scalar_in_loop(torch.nn.Module):
    def forward(self, x):
        y = x
        for _ in range(3):
            x = torch.sum(x + 1)
            y = torch.cummax(x, 0)[0]
        return x, y


class TestCumMaxCumMin(PytorchLayerTest):
    def _prepare_input(self, shape, dtype):
        if dtype == "bool":
            return (self.random.random_bool(*shape),)
        # A small value range gives many ties, which checks that the latest index is returned.
        low = 0 if dtype == "uint8" else -5
        return (self.random.randint(low, low + 10, size=shape).astype(dtype),)

    @pytest.mark.parametrize("op", ["cummax", "cummin"])
    @pytest.mark.parametrize("shape,dim", [
        ([7], 0),
        ([7], -1),
        ([3, 6], 0),
        ([3, 6], 1),
        ([3, 1], 1),
        ([2, 3, 5], 1),
        ([2, 3, 5], -1),
        ([2, 4, 3, 5], -3),
    ])
    @pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64", "int8", "uint8", "bool"])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_cum_extreme(self, op, shape, dim, dtype, ie_device, precision, ir_version):
        self._test(aten_cum_extreme(op, dim), f"aten::{op}", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "dtype": dtype}, use_convert_model=True)


class TestCumMaxCumMinNaN(PytorchLayerTest):
    def _prepare_input(self):
        return (np.array([[1.0, np.nan, 5.0, np.nan, 0.0, 7.0],
                          [3.0, 2.0, 3.0, -1.0, np.nan, 4.0]], dtype=np.float32),)

    @pytest.mark.parametrize("op", ["cummax", "cummin"])
    @pytest.mark.parametrize("dim", [0, 1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_cum_extreme_nan(self, op, dim, ie_device, precision, ir_version):
        # Once a NaN is seen the value stays NaN and the index points to the latest NaN, as in PyTorch.
        self._test(aten_cum_extreme(op, dim), f"aten::{op}", ie_device, precision, ir_version,
                   use_convert_model=True)


class TestCumMaxCumMinExactValues(PytorchLayerTest):
    def _prepare_input(self, data, dtype):
        return (np.array(data, dtype=dtype),)

    @pytest.mark.parametrize("op", ["cummax", "cummin"])
    @pytest.mark.parametrize("data,dtype", [
        ([-np.inf, -np.inf, 1.0, np.inf, np.inf, 2.0], "float32"),
        ([np.inf, np.inf, 1.0, -np.inf, -np.inf, 2.0], "float32"),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_cum_extreme_exact(self, op, data, dtype, ie_device, precision, ir_version):
        self._test(aten_cum_extreme(op, 0), f"aten::{op}", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"data": data, "dtype": dtype}, use_convert_model=True)

    @pytest.mark.parametrize("op", ["cummax", "cummin"])
    @pytest.mark.parametrize("offsets", [[0, 1, 0, 1], [1, 0, 1, 0]])
    @pytest.mark.parametrize("dtype", ["int32", "int64"])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_cum_extreme_large_integers(self, op, offsets, dtype, ie_device, precision, ir_version):
        # float32 cannot tell 2**24 and 2**24 + 1 apart, and neither can the relative tolerance of the comparison. The
        # model subtracts 2**24 from the values, so that a rounded value differs from the expected one by 1.
        base = 2 ** 24
        self._test(aten_cum_extreme_offset(op, 0, base), f"aten::{op}", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"data": [base + i for i in offsets], "dtype": dtype},
                   use_convert_model=True)


class TestCumMaxCumMinLongAxis(PytorchLayerTest):
    def _prepare_input(self, length, first):
        # The first element is the extreme of the whole axis, so the scan has to reach back to it.
        x = np.zeros(length, dtype=np.float32)
        x[0] = first
        return (x,)

    @pytest.mark.parametrize("op,first", [("cummax", 1.0), ("cummin", -1.0)])
    @pytest.mark.parametrize("length", [1, 2, 1024, 1025, 2 ** 21 + 1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_cum_extreme_long_axis(self, op, first, length, ie_device, precision, ir_version):
        self._test(aten_cum_extreme(op, 0), f"aten::{op}", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"length": length, "first": first}, use_convert_model=True)


class TestCumMaxCumMinScalar(PytorchLayerTest):
    def _prepare_input(self):
        return (np.array(3.5, dtype=np.float32),)

    @pytest.mark.parametrize("op", ["cummax", "cummin"])
    @pytest.mark.parametrize("dim", [0, -1])
    # Without convert_model the rank is not known when the operation is translated.
    @pytest.mark.parametrize("use_convert_model", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cum_extreme_scalar(self, op, dim, use_convert_model, ie_device, precision, ir_version):
        self._test(aten_cum_extreme(op, dim), f"aten::{op}", ie_device, precision, ir_version,
                   use_convert_model=use_convert_model)


class TestCumMaxCumMinUnknownRank(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randint(-5, 5, size=[2, 3, 4]).astype(np.float32),)

    @pytest.mark.parametrize("op", ["cummax", "cummin"])
    @pytest.mark.parametrize("dim", [0, 1, 2, -1, -3])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cum_extreme_unknown_rank(self, op, dim, ie_device, precision, ir_version):
        # Without convert_model the TorchScript input has no rank when the operation is translated.
        self._test(aten_cum_extreme(op, dim), f"aten::{op}", ie_device, precision, ir_version)


class TestCumMaxCumMinRuntimeDim(PytorchLayerTest):
    def _prepare_input(self, shape, dim):
        return (np.array(self.random.randint(-5, 5, size=shape)).astype(np.float32), np.array(dim, dtype=np.int64))

    @pytest.mark.parametrize("model", [aten_cummax_runtime_dim, aten_cummin_runtime_dim])
    @pytest.mark.parametrize("shape,dim", [
        ([3, 1, 10], 0),
        ([3, 1, 10], 1),
        ([3, 1, 10], 2),
        ([3, 1, 10], -1),
        ([3, 1, 10], -3),
        ([], 0),
        ([], -1),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cum_extreme_runtime_dim(self, model, shape, dim, ie_device, precision, ir_version):
        kind = "aten::cummax" if model is aten_cummax_runtime_dim else "aten::cummin"
        self._test(model(), kind, ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "dim": dim}, trace_model=False)


class TestCumMaxCumMinEmpty(PytorchLayerTest):
    def _prepare_input(self, shape):
        return (np.zeros(shape, dtype=np.float32),)

    @pytest.mark.parametrize("op", ["cummax", "cummin"])
    @pytest.mark.parametrize("shape,dim", [
        ([0], 0),
        ([3, 0], 1),
        ([0, 2 ** 30], 1),  # must not allocate anything for the long axis
        ([2 ** 30, 0], 0),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cum_extreme_empty(self, op, shape, dim, ie_device, precision, ir_version):
        # Without convert_model the shape is only known at runtime.
        self._test(aten_cum_extreme(op, dim), f"aten::{op}", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape})


class TestCumMaxCumMinGraph:
    @pytest.mark.parametrize("model", [aten_cummax_runtime_dim, aten_cummin_runtime_dim])
    @pytest.mark.parametrize("shape,dim", [([2, 3], -4), ([2, 3], 2), ([0, 3], 2), ([], 1), ([], -2)])
    @pytest.mark.parametrize("static_rank", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cum_extreme_runtime_dim_out_of_range(self, model, shape, dim, static_rank, ie_device, precision):
        input_shape = PartialShape([-1] * len(shape)) if static_rank else PartialShape.dynamic()
        ov_model = convert_model(torch.jit.script(model()), input=[(input_shape, np.float32), ([], np.int64)])
        ov_model.reshape({0: PartialShape([-1] * len(shape))})
        compiled = Core().compile_model(ov_model, ie_device)
        with pytest.raises(RuntimeError):
            compiled([np.zeros(shape, dtype=np.float32), np.array(dim, dtype=np.int64)])

    @pytest.mark.parametrize("op", ["cummax", "cummin"])
    @pytest.mark.parametrize("length", [1, 2, 7])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cum_extreme_reshape(self, length, op, ie_device, precision):
        # The axis can have another length after the model is reshaped, also if it had the length 1 at conversion.
        model = aten_cum_extreme(op, 1)
        ov_model = convert_model(model, example_input=torch.zeros(3, length), input=[3, length])
        ov_model.reshape([3, 5])
        x = np.array([[1, 3, 2, 3, 0], [5, 4, 3, 2, 1], [0, 1, 2, 3, 4]], dtype=np.float32)
        values, indices = Core().compile_model(ov_model, ie_device)(x).to_tuple()
        expected_values, expected_indices = model(torch.from_numpy(x))
        np.testing.assert_array_equal(values, expected_values.numpy())
        np.testing.assert_array_equal(indices, expected_indices.numpy())

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cummax_scalar_in_loop(self, ie_device, precision):
        # The loop body returns both the input and the result of the operation, which must be different tensors.
        model = torch.jit.script(aten_cummax_scalar_in_loop())
        compiled = Core().compile_model(convert_model(model, input=[([], np.float32)]), ie_device)
        x, y = compiled([np.array(1.5, dtype=np.float32)]).to_tuple()
        assert x == 4.5
        assert y == 4.5
