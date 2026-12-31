# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import numpy as np
import openvino as ov

from pytorch_layer_test_class import PytorchLayerTest


class aten_cat(torch.nn.Module):
    def forward(self, x):
        return torch.cat(self.prepare_input(x), 1)

    def prepare_input(self, x):
        return [x, x]

class aten_single_cat(aten_cat):
    def prepare_input(self, x):
        return [x]


class aten_cat_out(aten_cat):
    def forward(self, x, out):
        return torch.cat(self.prepare_input(x), 1, out=out), out


class aten_append_cat(aten_cat):
    def prepare_input(self, x):
        cat_list = []
        cat_list.append(x)
        cat_list.append(x)
        return cat_list


class aten_append_cat_out(aten_cat_out):
    def prepare_input(self, x):
        cat_list = []
        cat_list.append(x)
        cat_list.append(x)
        return cat_list


class aten_loop_append_cat(aten_cat):
    def prepare_input(self, x):
        cat_list = []
        for i in range(3):
            cat_list.append(x)
        return cat_list


class aten_loop_append_cat_out(aten_cat_out):
    def prepare_input(self, x):
        cat_list = []
        for i in range(3):
            cat_list.append(x)
        return cat_list


class aten_add_cat(aten_cat):
    def forward(self, x):
        list1 = self.prepare_input(x)
        list2 = self.prepare_input(x)
        return torch.cat(list1 + list2, dim=1)


class aten_add_cat_out(aten_cat_out):
    def forward(self, x, out):
        list1 = self.prepare_input(x)
        list2 = self.prepare_input(x)
        return torch.cat(list1 + list2, dim=1, out=out)


class aten_cat_complex(torch.nn.Module):
    def forward(self, x):
        return torch.view_as_real(torch.cat(self.prepare_input(x), 1))

    def prepare_input(self, x):
        return [torch.view_as_complex(x), torch.view_as_complex(x)]


class aten_cat_single_complex(aten_cat_complex):
    def prepare_input(self, x):
        return [torch.view_as_complex(x)]


class TestCat(PytorchLayerTest):
    def _prepare_input(self, out=False, num_repeats=2):
        data = self.random.randn(3, 1, 2)
        if not out:
            return (data, )
        concat = [data for _ in range(num_repeats)]
        out = np.zeros_like(np.concatenate(concat, axis=1))
        return (data, out)


    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("out", [False, True])
    def test_cat(self, out, ie_device, precision, ir_version):
        model = aten_cat() if not out else aten_cat_out()
        self._test(model, ["aten::cat", "prim::ListConstruct"],
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"out": out, "num_repeats": 2})

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_single_cat(self, ie_device, precision, ir_version):
        model = aten_single_cat()
        self._test(model, ["aten::cat", "prim::ListConstruct"],
                   ie_device, precision, ir_version)


    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("out", [False, True])
    def test_append_cat(self, out, ie_device, precision, ir_version):
        model = aten_append_cat() if not out else aten_append_cat_out()
        self._test(model, ["aten::cat", "aten::append", "prim::ListConstruct"],
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"out": out, "num_repeats": 2})

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("out", [False, True])
    def test_loop_append_cat(self, out, ie_device, precision, ir_version):
        model = aten_loop_append_cat() if not out else aten_loop_append_cat_out()
        self._test(model, ["aten::cat", "aten::append", "prim::ListConstruct", "prim::Loop"],
                   ie_device, precision, ir_version, freeze_model=False,
                   kwargs_to_prepare_input={"out": out, "num_repeats": 3})

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("out", [False, True])
    def test_add_cat(self, out, ie_device, precision, ir_version):
        model = aten_add_cat() if not out else aten_add_cat_out()
        self._test(model, ["aten::cat", "aten::add", "prim::ListConstruct"],
                   ie_device, precision, ir_version, freeze_model=False,
                   kwargs_to_prepare_input={"out": out, "num_repeats": 4})

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cat_complex(self, ie_device, precision, ir_version):
        model = aten_cat_complex()
        self._test(model, ["aten::cat", "prim::ListConstruct"],
                   ie_device, precision, ir_version, freeze_model=False)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cat_single_complex(self, ie_device, precision, ir_version):
        model = aten_cat_single_complex()
        self._test(model, ["aten::cat", "prim::ListConstruct"],
                   ie_device, precision, ir_version, freeze_model=False)


class TestCatEmpty(PytorchLayerTest):
    def _prepare_input(self, shape, dtype):
        return (self.random.randn(*shape).astype(dtype),)

    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.nightly
    @pytest.mark.parametrize("dynamo", [False, True])
    @pytest.mark.parametrize("empty_dtype", [torch.float32, torch.float64])
    def test_empty_cache_conversion(self, dynamo, empty_dtype, ie_device, precision, ir_version):
        class EmptyCache(torch.nn.Module):
            def forward(self, keys):
                empty = torch.tensor([], dtype=empty_dtype, device=keys.device)
                return torch.cat([empty, keys], dim=-2)

        model = EmptyCache().eval()
        keys = self.random.torch_randn(1, 1, 4, 8)
        converted = ov.convert_model(model, example_input=(keys,), dynamo=dynamo)
        compiled = ov.Core().compile_model(converted, ie_device, {"INFERENCE_PRECISION_HINT": "f32"})
        for _ in range(3):
            keys = self.random.torch_randn(1, 1, 4, 8)
            expected = model(keys).numpy()
            actual = compiled((keys.numpy(),))[compiled.output(0)]
            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)

    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.nightly
    @pytest.mark.parametrize("axis", [0, 1, -2])
    @pytest.mark.parametrize("position", ["first", "middle", "last", "multiple", "all"])
    @pytest.mark.parametrize("empty_dtype", [torch.float32, torch.float64, torch.int32])
    def test_cat_empty(self, axis, position, empty_dtype, ie_device, precision, ir_version):
        class CatEmpty(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.empty = torch.empty(0, dtype=empty_dtype)

            def forward(self, x):
                if position == "first":
                    return torch.cat([self.empty, x], axis)
                if position == "middle":
                    return torch.cat([x, self.empty, x], axis)
                if position == "last":
                    return torch.cat([x, self.empty], axis)
                if position == "multiple":
                    return torch.cat([self.empty, x, self.empty], axis)
                return torch.cat([self.empty, torch.empty(0, dtype=x.dtype)], axis), x

        self._test(CatEmpty(), "aten::cat", ie_device, precision, ir_version,
                   trace_model=True, dynamic_shapes=False,
                   kwargs_to_prepare_input={"shape": (1, 1, 4, 8), "dtype": np.float32})

    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.nightly
    @pytest.mark.parametrize("axis", [1, -2])
    def test_cat_empty_complex(self, axis, ie_device, precision, ir_version):
        class CatEmptyComplex(torch.nn.Module):
            def forward(self, x):
                empty = torch.view_as_complex(torch.empty(0, 2))
                return torch.view_as_real(torch.cat([empty, torch.view_as_complex(x), empty], axis))

        self._test(CatEmptyComplex(), "aten::cat", ie_device, precision, ir_version,
                   trace_model=True,
                   kwargs_to_prepare_input={"shape": (1, 1, 4, 8, 2), "dtype": np.float32})

    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.nightly
    def test_cat_higher_rank_empty(self, ie_device, precision, ir_version):
        class CatHigherRankEmpty(torch.nn.Module):
            def forward(self, x):
                empty = x[:, :0]
                return torch.cat([empty, x, empty], 1)

        self._test(CatHigherRankEmpty(), "aten::cat", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": (2, 3, 4), "dtype": np.float32})


class TestCatAlignTypes(PytorchLayerTest):
    def _prepare_input(self, in_types):
        in_vals = []
        for dtype in in_types:
            in_vals.append(self.random.randn(2, 1, 3, dtype=dtype))
        return in_vals

    def create_model(self, in_count):
        class aten_align_types_cat_two_args(torch.nn.Module):
            def forward(self, x, y):
                ins = [x, y]
                return torch.cat(ins, 1)

        class aten_align_types_cat_three_args(torch.nn.Module):
            def forward(self, x, y, z):
                ins = [x, y, z]
                return torch.cat(ins, 1)

        if in_count == 2:
            return aten_align_types_cat_two_args()

        if in_count == 3:
            return aten_align_types_cat_three_args()

    @pytest.mark.parametrize(("in_types"), [
        # Two inputs
        (np.float32, np.int32),
        (np.int32, np.float32),
        (np.float16, np.float32),
        (np.int16, np.float16),
        (np.int32, np.int64),
        # # Three inputs
        (np.float32, np.int32, np.int32),
        (np.float32, np.int32, np.float32),
        (np.int32, np.float32, np.int32),
        (np.float32, np.int32, np.int16),
        (np.int32, np.float32, np.int16),
        (np.int16, np.int32, np.int16),
        (np.float16, np.float32, np.float16),
        (np.float32, np.float16, np.float32),
        (np.float16, np.int32, np.int16),
        (np.int16, np.float16, np.int16),
    ])
    @pytest.mark.parametrize(("trace_model"), [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_align_types_cat(self, ie_device, precision, ir_version, in_types, trace_model):
        self._test(self.create_model(len(in_types)), ["aten::cat", "prim::ListConstruct"],
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"in_types": in_types}, trace_model=trace_model)


class TestCatAlignTypesPT(PytorchLayerTest):
    def _prepare_input(self, in_types):
        in_vals = [self.random.randn(2, 2, 3, dtype=in_types[0])]
        return in_vals

    def create_model_param_first(self, in_types):
        class aten_align_types_cat_two_args(torch.nn.Module):
            def __init__(self, rng):
                super().__init__()
                self.y = rng.torch_randn(2, 1, 3).to(in_types[1])

            def forward(self, x):
                x_ = torch.split(x, 1, 1)[1]
                ins = [x_, self.y]
                return torch.cat(ins, 1)

        class aten_align_types_cat_three_args(torch.nn.Module):
            def __init__(self, rng):
                super().__init__()
                self.y = rng.torch_randn(2, 1, 3).to(in_types[1])
                self.z = rng.torch_randn(2, 1, 3).to(in_types[2])

            def forward(self, x):
                x_ = torch.split(x, 1, 1)[1]
                ins = [x_, self.y, self.z]
                return torch.cat(ins, 1)

        in_count = len(in_types)
        if in_count == 2:
            return aten_align_types_cat_two_args(self.random)

        if in_count == 3:
            return aten_align_types_cat_three_args(self.random)

    def create_model_param_mid(self, in_types):
        class aten_align_types_cat_three_args(torch.nn.Module):
            def __init__(self, rng):
                super().__init__()
                self.x = rng.torch_randn(2, 1, 3).to(in_types[1])
                self.z = rng.torch_randn(2, 1, 3).to(in_types[2])

            def forward(self, y):
                y_ = torch.split(y, 1, 1)[1]
                ins = [self.x, y_, self.z]
                return torch.cat(ins, 1)
        return aten_align_types_cat_three_args(self.random)

    def create_model_param_last(self, in_types):
        class aten_align_types_cat_three_args(torch.nn.Module):
            def __init__(self, rng):
                super().__init__()
                self.x = rng.torch_randn(2, 1, 3).to(in_types[1])
                self.y = rng.torch_randn(2, 1, 3).to(in_types[2])

            def forward(self, z):
                z_ = torch.split(z, 1, 1)[1]
                ins = [self.x, self.y, z_]
                return torch.cat(ins, 1)
        return aten_align_types_cat_three_args(self.random)

    @pytest.mark.parametrize(("in_types"), [
        # Two inputs (param, const)
        (np.float16, torch.bfloat16),
        (np.float32, torch.bfloat16),
        (np.float32, torch.int32),
        (np.int32, torch.float32),
        (np.float16, torch.float32),
        (np.float16, torch.float32),
        (np.int16, torch.float16),
        (np.int32, torch.int64),
        # Three inputs (param, const, const)
        (np.float32, torch.int32, torch.int32),
        (np.float32, torch.int32, torch.float32),
        (np.int32, torch.float32, torch.int32),
        (np.float32, torch.int32, torch.int16),
        (np.int32, torch.float32, torch.int16),
        (np.int16, torch.int32, torch.int16),
        (np.float16, torch.float32, torch.float16),
        (np.float32, torch.float16, torch.float32),
        (np.float16, torch.int32, torch.int16),
        (np.int16, torch.float16, torch.int16),
        (np.float16, torch.bfloat16, torch.float32),
    ])
    @pytest.mark.parametrize(("trace_model"), [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_align_types_cat(self, ie_device, precision, ir_version, in_types, trace_model):
        self._test(self.create_model_param_first(in_types), ["aten::cat", "prim::ListConstruct"],
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"in_types": in_types}, trace_model=trace_model)

    @pytest.mark.parametrize(("in_types"), [
        # Three inputs (param, const, const)
        (np.float16, torch.int32, torch.int16),
        (np.int16, torch.float16, torch.int16),
        (np.float16, torch.bfloat16, torch.float32),
        (np.float16, torch.float32, torch.bfloat16),
        (np.float32, torch.bfloat16, torch.bfloat16),
    ])
    @pytest.mark.parametrize(("trace_model"), [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_align_types_cat_param_mid(self, ie_device, precision, ir_version, in_types, trace_model):
        self._test(self.create_model_param_mid(in_types), ["aten::cat", "prim::ListConstruct"],
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"in_types": in_types}, trace_model=trace_model)

    @pytest.mark.parametrize(("in_types"), [
        # Three inputs (param, const, const)
        (np.float16, torch.int32, torch.int16),
        (np.int16, torch.float16, torch.int16),
        (np.float16, torch.bfloat16, torch.float32),
        (np.float16, torch.float32, torch.bfloat16),
        (np.float32, torch.bfloat16, torch.bfloat16),
    ])
    @pytest.mark.parametrize(("trace_model"), [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_align_types_cat_param_last(self, ie_device, precision, ir_version, in_types, trace_model):
        self._test(self.create_model_param_last(in_types), ["aten::cat", "prim::ListConstruct"],
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"in_types": in_types}, trace_model=trace_model)


class TestCatSplitComplex(PytorchLayerTest):
    # torch.complex is converted to a ComplexTypeMark with separate real and imaginary inputs
    def _prepare_input(self):
        return (self.random.randn(3, 2), self.random.randn(3, 2))

    def create_model(self, dim, mixed):
        class aten_cat_split_complex(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim

            def forward(self, x, y):
                c = torch.complex(x, y)
                return torch.view_as_real(torch.cat([c, c], self.dim))

        class aten_cat_split_and_packed_complex(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim

            def forward(self, x, y):
                c = torch.complex(x, y)
                packed = torch.view_as_complex(torch.stack([y, x], -1))
                return torch.view_as_real(torch.cat([c, packed], self.dim))

        model_class = aten_cat_split_and_packed_complex if mixed else aten_cat_split_complex
        return model_class(dim), ["aten::complex", "aten::cat"]

    @pytest.mark.parametrize("dim", [0, 1, -1])
    @pytest.mark.parametrize("mixed", [False, True])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_cat_split_complex(self, dim, mixed, ie_device, precision, ir_version):
        self._test(*self.create_model(dim, mixed), ie_device, precision, ir_version, freeze_model=False)
