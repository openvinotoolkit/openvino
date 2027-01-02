# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest

from pytorch_layer_test_class import PytorchLayerTest, skip_if_export


class TestClamp(PytorchLayerTest):
    def _prepare_input(self, input_dtype="float32"):
        if input_dtype == "bool":
            return (self.random.random_bool(1, 3, 224, 224),)
        if input_dtype in ("int32", "int64"):
            return (self.random.randint(-10, 10, size=(1, 3, 224, 224), dtype=input_dtype),)
        if input_dtype == "float16":
            return (self.random.randn(1, 3, 224, 224).astype("float16"),)
        return (self.random.randn(1, 3, 224, 224),)

    def create_model(self, minimum, maximum, as_tensors=False, op_type='clamp'):
        import torch

        class aten_clamp(torch.nn.Module):
            def __init__(self, minimum, maximum, as_tensors, op_type="clamp"):
                super().__init__()
                if minimum is not None and as_tensors:
                    minimum = torch.tensor(minimum)
                self.min = minimum
                if maximum is not None and as_tensors:
                    maximum = torch.tensor(maximum)
                self.max = maximum
                self.forward = getattr(self, f"forward_{op_type}")

            def forward_clamp(self, x):
                return torch.clamp(x, self.min, self.max)

            def forward_clip(self, x):
                return torch.clip(x, self.min, self.max)

            def forward_clamp_(self, x):
                return x.clamp_(self.min, self.max), x

            def forward_clip_(self, x):
                return x.clip_(self.min, self.max), x

        op_name = f"aten::{op_type}"
        return aten_clamp(minimum, maximum, as_tensors, op_type), op_name

    @pytest.mark.parametrize("minimum,maximum",
                             [(0., 1.), (-0.5, 1.5), (None, 10.), (None, -10.), (10., None), (-10., None), (100, 200), (1.0, 0.0)])
    @pytest.mark.parametrize("as_tensors", [skip_if_export(True), False])
    @pytest.mark.parametrize("op_type", ["clamp", "clamp_"])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_clamp(self, minimum, maximum, as_tensors, op_type, ie_device, precision, ir_version):
        self._test(*self.create_model(minimum, maximum, as_tensors,
                   op_type), ie_device, precision, ir_version, fx_kind=f"aten.{op_type}")

    @pytest.mark.parametrize("input_dtype", ["int32", "int64"])
    @pytest.mark.parametrize("minimum,maximum",
                             [(-0.5, 1.5), (-0.5, None), (None, 1.5), (-1, 1.5), (-0.5, 1), (-1, 1), (10.5, 5.5),
                              (2**31, 0.5), (0.5, 2**31)])
    @pytest.mark.parametrize("as_tensors", [skip_if_export(True), False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_clamp_int_promotion(self, input_dtype, minimum, maximum, as_tensors, ie_device, precision, ir_version):
        self._test(*self.create_model(minimum, maximum, as_tensors, "clamp"),
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_dtype": input_dtype},
                   fx_kind="aten.clamp")

    @pytest.mark.parametrize("minimum,maximum", [(False, 0.5), (2**31, 0.5), (0.5, 1.5), (False, 1)])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_clamp_bool_promotion(self, minimum, maximum, ie_device, precision, ir_version):
        self._test(*self.create_model(minimum, maximum, False, "clamp"),
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_dtype": "bool"},
                   fx_kind="aten.clamp")

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_clamp_float16_scalar(self, ie_device, precision, ir_version):
        self._test(*self.create_model(0.5, 1.5, False, "clamp"),
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_dtype": "float16"},
                   fx_kind="aten.clamp")

    @pytest.mark.parametrize("input_dtype", ["int32", "int64"])
    @pytest.mark.parametrize("as_tensors", [skip_if_export(True), False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_clamp_int_inplace(self, input_dtype, as_tensors, ie_device, precision, ir_version):
        self._test(*self.create_model(-1, 1, as_tensors, "clamp_"),
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_dtype": input_dtype},
                   fx_kind="aten.clamp_")


class TestClampMin(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(1, 3, 224, 224),)

    def create_model(self, minimum, as_tensor=False, inplace=False):
        import torch

        class aten_clamp_min(torch.nn.Module):
            def __init__(self, minimum, as_tensor, inplace):
                super().__init__()
                self.min = torch.tensor(minimum) if as_tensor else minimum
                if inplace:
                    self.forward = self.forward_inplace

            def forward(self, x):
                return torch.clamp_min(x, self.min)

            def forward_inplace(self, x):
                torch.clamp_min_(x, self.min)
                return x

        op_name = "aten::clamp_min_" if inplace else "aten::clamp_min"
        return aten_clamp_min(minimum, as_tensor, inplace), op_name

    @pytest.mark.parametrize("minimum", [0., 1., -1., 0.5, 2])
    @pytest.mark.parametrize("as_tensor", [True, False])
    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_fx_backend
    def test_clamp_min(self, minimum, as_tensor, inplace, ie_device, precision, ir_version):
        self._test(*self.create_model(minimum, as_tensor, inplace), ie_device,
                   precision, ir_version, use_convert_model=True, trace_model=True)


class TestClampMax(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(1, 3, 224, 224),)

    def create_model(self, maximum, as_tensor=False, inplace=False):
        import torch

        class aten_clamp_max(torch.nn.Module):
            def __init__(self, maximum, as_tensor, inplace):
                super().__init__()
                self.max = torch.tensor(maximum) if as_tensor else maximum
                if inplace:
                    self.forward = self.forward_inplace

            def forward(self, x):
                return torch.clamp_max(x, self.max)

            def forward_inplace(self, x):
                torch.clamp_max_(x, self.max)
                return x

        op_name = "aten::clamp_max_" if inplace else "aten::clamp_max"
        return aten_clamp_max(maximum, as_tensor, inplace), op_name

    @pytest.mark.parametrize("maximum", [0., 1., -1., 0.5, 2])
    @pytest.mark.parametrize("as_tensor", [True, False])
    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_clamp_max(self, maximum, as_tensor, inplace, ie_device, precision, ir_version):
        self._test(*self.create_model(maximum, as_tensor, inplace), ie_device,
                   precision, ir_version, use_convert_model=True, trace_model=True, fx_kind="aten.clamp_max_" if inplace else "aten.clamp_max")


class TestClampTensorBounds(PytorchLayerTest):
    def _prepare_input(self, x_val, min_shape, max_val, const_max=False):
        import numpy as np
        inputs = (
            np.array([x_val], dtype=np.int32),
            np.full(min_shape, -0.5, dtype=np.float16),
        )
        if const_max:
            return inputs
        return inputs + (np.array(max_val, dtype=np.float64),)

    def create_model(self, const_max=False, max_val=70000.0):
        import torch

        class aten_clamp_tensor_bounds(torch.nn.Module):
            def forward(self, x, min_val, max_val):
                return torch.clamp(x.to(torch.int32), min_val.to(torch.float16), max_val.to(torch.float64))

        class aten_clamp_const_max(torch.nn.Module):
            def __init__(self, max_val):
                super().__init__()
                self.register_buffer("max_val", torch.tensor(max_val, dtype=torch.float64))

            def forward(self, x, min_val):
                return torch.clamp(x.to(torch.int32), min_val.to(torch.float16), self.max_val)

        if const_max:
            return aten_clamp_const_max(max_val), "aten::clamp"
        return aten_clamp_tensor_bounds(), "aten::clamp"

    @pytest.mark.parametrize("x_val,min_shape,max_val,const_max", [
        (70001, (), 70000.0, False),
        (100, (1,), 50.0, False),
        (70001, (), 70000.0, True),
        (100, (1,), 50.0, True),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_clamp_tensor_rank_promotion(self, x_val, min_shape, max_val, const_max, ie_device, precision, ir_version):
        self._test(*self.create_model(const_max, max_val), ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"x_val": x_val, "min_shape": min_shape, "max_val": max_val, "const_max": const_max},
                   fx_kind="aten.clamp")
