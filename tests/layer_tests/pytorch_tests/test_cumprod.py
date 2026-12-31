# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
from openvino import PartialShape, Type, convert_model
from openvino.frontend import OpConversionFailure

from pytorch_layer_test_class import PytorchLayerTest

TORCH_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
}


class aten_cumprod(torch.nn.Module):
    def __init__(self, axis, dtype=None, input_dtype=torch.float32):
        super().__init__()
        self.axis = axis
        self.dtype = dtype
        self.input_dtype = input_dtype

    def forward(self, x):
        x = x.to(self.input_dtype)
        if self.dtype is None:
            return torch.cumprod(x, self.axis)
        return torch.cumprod(x, self.axis, dtype=self.dtype)


class aten_cumprod_out(torch.nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x, y):
        return y, torch.cumprod(x, self.axis, out=y)


class TestCumProd(PytorchLayerTest):
    def _prepare_input(self, input_dtype="float32", shape=(2, 5, 7, 13), out=False, bounded=False):
        if bounded:
            x = self.random.choice([-1.0, 1.0], size=shape) * np.where(np.arange(shape[-1]) % 2, 0.5, 2.0)
            x = x.astype(np.float32)
        elif input_dtype == "bool":
            x = self.random.randint(0, 2, size=shape).astype(np.float32)
        elif input_dtype in ("int32", "int64"):
            x = self.random.randint(-3, 4, size=shape).astype(np.float32)
        else:
            x = (self.random.rand(*shape) * 3 - 1.5).astype(input_dtype)
        if out:
            return (x, np.zeros(shape, dtype=x.dtype))
        return (x,)

    @pytest.mark.parametrize("axis", [0, 1, 2, 3, -1, -4])
    @pytest.mark.parametrize("input_dtype", ["float32", "int32", "int64", "bool"])
    @pytest.mark.parametrize("dtype", [None, "float32", "int64"])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_cumprod(self, axis, input_dtype, dtype, ie_device, precision, ir_version):
        self._test(aten_cumprod(axis, TORCH_DTYPES.get(dtype), TORCH_DTYPES[input_dtype]), "aten::cumprod",
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_dtype": input_dtype})

    @pytest.mark.parametrize("shape", [(1,), (2,), (8,), (16,), (3, 1), (3, 32), (4, 33), (513,), (2, 1025),
                                       (0,), (1, 0), (3, 0), (0, 3)])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    def test_cumprod_lengths(self, shape, ie_device, precision, ir_version):
        self._test(aten_cumprod(-1), "aten::cumprod", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "bounded": True})

    @pytest.mark.parametrize("axis", [0, -1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cumprod_out(self, axis, ie_device, precision, ir_version):
        self._test(aten_cumprod_out(axis), "aten::cumprod", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"out": True})


class aten_cumprod_direct(torch.nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        return torch.cumprod(x, self.axis)


class aten_cumprod_inplace(torch.nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        return x, x.cumprod_(self.axis)


class TestCumProdDirectInput(PytorchLayerTest):
    def _prepare_input(self, input_dtype):
        if input_dtype == "bool":
            return (self.random.randint(0, 2, size=(3, 9)).astype(bool),)
        return (self.random.randint(-3, 4, size=(3, 9)).astype(input_dtype),)

    @pytest.mark.parametrize("input_dtype", ["int32", "int64", "uint8", "bool", "float32"])
    @pytest.mark.parametrize("axis", [0, -1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_cumprod_direct_input(self, input_dtype, axis, ie_device, precision, ir_version):
        self._test(aten_cumprod_direct(axis), "aten::cumprod", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_dtype": input_dtype})

    @pytest.mark.parametrize("input_dtype", ["int32", "int64", "float32"])
    @pytest.mark.parametrize("axis", [0, -1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_cumprod_inplace(self, input_dtype, axis, ie_device, precision, ir_version):
        self._test(aten_cumprod_inplace(axis), "aten::cumprod_", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_dtype": input_dtype})


class TestCumProdDirectValues(PytorchLayerTest):
    def _prepare_input(self, value, out=None):
        return (value,) if out is None else (value, out)

    @pytest.mark.parametrize("value", [
        [2.0 ** -100, 2.0 ** 100, 2.0 ** 100, 2.0 ** -100],
        [2.0 ** 100, 2.0 ** -100, 2.0 ** -100, 2.0 ** 100],
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_cumprod_mixed_magnitude(self, value, ie_device, precision, ir_version):
        if ie_device == "GPU" or precision == "FP16":
            pytest.skip("values are outside of the f16 range")
        self._test(aten_cumprod_direct(0), "aten::cumprod", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"value": np.array(value, dtype=np.float32)})

    @pytest.mark.parametrize("value,input_dtype,out_dtype", [
        ([100000, 100000, 100000, 100000], "int64", "float32"),
        ([1.5, 1.5, 1.5, 2.0], "float32", "int64"),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_cumprod_out_dtype(self, value, input_dtype, out_dtype, ie_device, precision, ir_version):
        if out_dtype == "float32" and (ie_device == "GPU" or precision == "FP16"):
            pytest.skip("values are outside of the f16 range")
        self._test(aten_cumprod_out(0), "aten::cumprod", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"value": np.array(value, dtype=input_dtype),
                                            "out": np.zeros(len(value), dtype=out_dtype)})

    @pytest.mark.parametrize("axis", [0, -1])
    @pytest.mark.parametrize("input_dtype", ["float32", "int32"])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cumprod_scalar(self, axis, input_dtype, ie_device, precision, ir_version):
        self._test(aten_cumprod_direct(axis), "aten::cumprod", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"value": np.array(3, dtype=input_dtype)})

    @pytest.mark.parametrize("shape,axis", [((0,), 0), ((0, 3), 0), ((0, 3), 1), ((1, 0), 1)])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cumprod_empty(self, shape, axis, ie_device, precision, ir_version):
        self._test(aten_cumprod_direct(axis), "aten::cumprod", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"value": np.zeros(shape, dtype=np.float32)})

    @pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cumprod_unknown_rank(self, axis, ie_device, precision, ir_version):
        value = (self.random.rand(3, 4, 5) * 3 - 1.5).astype(np.float32)
        self._test(aten_cumprod_direct(axis), "aten::cumprod", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"value": value})


@pytest.mark.parametrize("shape,axis", [((), 1), ((), -2), ((1,), 1), ((1,), -2), ((2,), 1), ((2,), -2),
                                        ((2, 3), 2), ((2, 3), -3)])
class TestCumProdAxisOutOfRange:
    @pytest.mark.parametrize("dynamic", [False, True])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cumprod_unknown_rank(self, shape, axis, dynamic, ie_device, precision, ir_version):
        model = convert_model(torch.jit.script(aten_cumprod_direct(axis)), dynamo=False)
        parameter = model.inputs[0].get_node()
        parameter.set_element_type(Type.f32)
        parameter.set_partial_shape(PartialShape([-1] * len(shape) if dynamic else list(shape)))
        with pytest.raises(RuntimeError):
            model.validate_nodes_and_infer_types()

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_cumprod_static_rank(self, shape, axis, ie_device, precision, ir_version):
        with pytest.raises(OpConversionFailure):
            convert_model(torch.jit.script(aten_cumprod_direct(axis)), input=[(list(shape), Type.f32)], dynamo=False)
