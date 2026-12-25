# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import pytest
from packaging import version
from openvino.frontend.pytorch.torchdynamo.backend_utils import _is_testing


@pytest.mark.precommit
def test_pytorch_fx_decoder_without_sym_min(monkeypatch):
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

    graph = torch.fx.Graph()
    value = graph.placeholder("value")
    result = graph.call_function(torch.ops.aten.relu.default, (value,))
    graph.output(result)
    decoder = TorchFXPythonDecoder(result, nodes=list(graph.nodes))
    monkeypatch.delattr(torch, "sym_min", raising=False)
    assert decoder.get_op_type() == "aten.relu.default"


@pytest.mark.parametrize("name", ["sym_min", "sym_max"])
@pytest.mark.precommit
def test_pytorch_fx_decoder_symbolic_functions(name):
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

    target = getattr(torch, name, None)
    if target is None:
        pytest.skip(f"torch.{name} is unavailable")

    from openvino import Core, convert_model

    class Model(torch.nn.Module):
        def forward(self, x):
            if name == "sym_min":
                end = torch.sym_min(2, x.shape[0])
            else:
                end = torch.sym_max(2, x.shape[0])
            return x.new_zeros((end,))

    model = Model().eval()
    example = torch.arange(4, dtype=torch.float32)
    exported = torch.export.export(
        model,
        (example,),
        dynamic_shapes={"x": {0: torch.export.Dim("n", min=1, max=8)}},
    )
    symbolic_node = next(node for node in exported.graph.nodes if node.target is target)
    decoder = TorchFXPythonDecoder(symbolic_node, nodes=list(exported.graph.nodes))
    assert decoder.get_op_type() == f"torch.{name}"

    compiled = Core().compile_model(convert_model(exported), "CPU")
    for size in (1, 4, 7):
        data = torch.arange(size, dtype=torch.float32)
        actual = compiled([data.numpy()])[0]
        assert actual.tolist() == model(data).tolist()


class AtenDiv(torch.nn.Module):
    # aten::div can have str or NoneType constant
    def __init__(self, rounding_mode):
        super(AtenDiv, self).__init__()
        self.rounding_mode = rounding_mode

    def forward(self, input_tensor, other_tensor):
        return torch.div(input_tensor, other_tensor, rounding_mode=self.rounding_mode)


def get_scripted_model(model):
    with torch.no_grad():
        model = torch.jit.script(model)
        model.eval()
        model = torch.jit.freeze(model)
        print(model.inlined_graph)  # will help debugging
        return model


def get_traced_model(model, inputs=[], frozen=True):
    with torch.no_grad():
        model = torch.jit.trace(model, example_inputs=inputs)
        model.eval()
        if frozen:
            model = torch.jit.freeze(model)
        print(model.inlined_graph)  # will help debugging
        return model


@pytest.mark.precommit
def test_pytorch_decoder_get_output_type_str():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino.frontend.pytorch.py_pytorch_frontend import _Type as DecoderType

    model = get_scripted_model(AtenDiv("trunc"))
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    # div model has exactly 1 constant
    assert len(consts) > 0
    str_const = consts[0]
    assert isinstance(list(str_const.outputs())[0].type(), torch.StringType)
    nc_decoder = TorchScriptPythonDecoder(model, str_const)
    assert isinstance(nc_decoder.get_output_type(0).value, DecoderType.Str)


@pytest.mark.precommit
def test_pytorch_decoder_get_output_type_none():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino.frontend.pytorch.py_pytorch_frontend import _Type as DecoderType

    model = get_scripted_model(AtenDiv(None))
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    # div model has exactly 1 constant
    assert len(consts) > 0
    none_const = consts[0]
    assert isinstance(list(none_const.outputs())[0].type(), torch.NoneType)
    nc_decoder = TorchScriptPythonDecoder(model, none_const)
    assert isinstance(nc_decoder.get_output_type(0).value, DecoderType.PyNone)


@pytest.mark.precommit
def test_pytorch_decoder_get_input_type_str():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino.frontend.pytorch.py_pytorch_frontend import _Type as DecoderType

    model = get_scripted_model(AtenDiv("trunc"))
    divs = [n for n in model.inlined_graph.nodes() if n.kind() == "aten::div"]
    assert len(divs) > 0
    div_node = divs[0]
    assert isinstance(list(div_node.inputs())[2].type(), torch.StringType)
    nc_decoder = TorchScriptPythonDecoder(model, div_node)
    assert isinstance(nc_decoder.get_input_type(2).value, DecoderType.Str)


@pytest.mark.precommit
def test_pytorch_decoder_get_input_type_none():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino.frontend.pytorch.py_pytorch_frontend import _Type as DecoderType

    model = get_scripted_model(AtenDiv(None))
    divs = [n for n in model.inlined_graph.nodes() if n.kind() == "aten::div"]
    assert len(divs) > 0
    div_node = divs[0]
    assert isinstance(list(div_node.inputs())[2].type(), torch.NoneType)
    nc_decoder = TorchScriptPythonDecoder(model, div_node)
    assert isinstance(nc_decoder.get_input_type(2).value, DecoderType.PyNone)


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_f8_e4m3_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 2], dtype=torch.float8_e4m3fn)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.f8e4m3
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_f8_e5m2_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 2], dtype=torch.float8_e5m2)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.f8e5m2
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_fp16_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 2], dtype=torch.float16)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.f16
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_bf16_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 2], dtype=torch.bfloat16)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.bf16
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_fp32_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 2], dtype=torch.float32)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.f32
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_fp64_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 2], dtype=torch.float64)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.f64
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_complex64_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            r = torch.tensor([1, 2], dtype=torch.float32)
            i = torch.tensor([3, 4], dtype=torch.float32)
            return torch.complex(r, i)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.f32
    assert ov_const[0].get_partial_shape() == PartialShape([2, 2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_complex128_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            r = torch.tensor([1, 2], dtype=torch.float64)
            i = torch.tensor([3, 4], dtype=torch.float64)
            return torch.complex(r, i)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.f64
    assert ov_const[0].get_partial_shape() == PartialShape([2, 2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_bool_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 0], dtype=torch.bool)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.boolean
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_u8_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 2], dtype=torch.uint8)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.u8
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_i8_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 2], dtype=torch.int8)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.i8
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_i16_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 2], dtype=torch.int16)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.i16
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_i32_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 2], dtype=torch.int)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.i32
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_i64_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def forward(self):
            return torch.tensor([1, 2], dtype=torch.int64)

    model = get_scripted_model(SomeTensor())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.i64
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_int64_max():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    class I64MaxConst(torch.nn.Module):
        def forward(self):
            return 9223372036854775807

    model = get_scripted_model(I64MaxConst())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    int64_const = consts[0]
    print(int64_const)
    nc_decoder = TorchScriptPythonDecoder(model, int64_const)
    assert nc_decoder.as_constant() is not None


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_int_list():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class ListConst(torch.nn.Module):
        def forward(self):
            return [1, 2]

    model = get_scripted_model(ListConst())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    print(some_const)
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.i64
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_float_list():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class ListConst(torch.nn.Module):
        def forward(self):
            return [float(1), float(2)]

    model = get_scripted_model(ListConst())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    print(some_const)
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.f32
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_bool_list():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class ListConst(torch.nn.Module):
        def forward(self):
            return [True, False]

    model = get_scripted_model(ListConst())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    print(some_const)
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.boolean
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_int_tuple():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class ListConst(torch.nn.Module):
        def forward(self):
            return (1, 2)

    model = get_scripted_model(ListConst())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    print(some_const)
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.i64
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_float_tuple():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class ListConst(torch.nn.Module):
        def forward(self):
            return (float(1), float(2))

    model = get_scripted_model(ListConst())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    print(some_const)
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.f32
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_bool_tuple():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class ListConst(torch.nn.Module):
        def forward(self):
            return (True, False)

    model = get_scripted_model(ListConst())
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[0]
    print(some_const)
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.boolean
    assert ov_const[0].get_partial_shape() == PartialShape([2])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_empty_list():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class aten_roll(torch.nn.Module):
        def __init__(self, shifts):
            super(aten_roll, self).__init__()
            self.shifts = shifts

        def forward(self, x):
            # roll has optional input dim, which is empty int list by default
            return torch.roll(x, self.shifts)

    model = get_scripted_model(aten_roll(1))
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 1
    empty_const = consts[1]
    print(empty_const)
    nc_decoder = TorchScriptPythonDecoder(model, empty_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.i64
    assert ov_const[0].get_partial_shape() == PartialShape([0])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_int_scalar_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.value: int = 1

        def forward(self):
            # Reproduce specific case where prim::Constant for `self.value + 1`
            # would create torch.Node with output being Tensor with IValue  of type int.
            return torch.add(torch.tensor([1], dtype=torch.int32), self.value + 1)

    model = get_traced_model(SomeTensor(), frozen=False)
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[6]
    node_output = list(some_const.outputs())[0]
    assert node_output.isCompleteTensor()
    assert isinstance(node_output.toIValue(), int)
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.i64
    assert ov_const[0].get_partial_shape() == PartialShape([])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_float_scalar_tensor():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type

    class SomeTensor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.value: float = 1.

        def forward(self):
            # Reproduce specific case where prim::Constant for `self.value + 1`
            # would create nore with output being Tensor with IValue  of type float.
            return torch.add(torch.tensor([1.], dtype=torch.float), self.value + 1)

    model = get_traced_model(SomeTensor(), frozen=False)
    consts = [n for n in model.inlined_graph.nodes() if n.kind() ==
              "prim::Constant"]
    assert len(consts) > 0
    some_const = consts[6]
    node_output = list(some_const.outputs())[0]
    assert node_output.isCompleteTensor()
    assert isinstance(node_output.toIValue(), float)
    nc_decoder = TorchScriptPythonDecoder(model, some_const)
    ov_const = nc_decoder.as_constant()
    assert ov_const is not None
    assert len(ov_const) == 1
    assert ov_const[0].get_element_type() == Type.f32
    assert ov_const[0].get_partial_shape() == PartialShape([])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_tensor_list():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import PartialShape, Type
    from typing import Optional

    class SomeTensor(torch.nn.Module):
        def forward(self):
            l = torch.jit.annotate(list[Optional[torch.Tensor]], [
                                   torch.ones((1, 3, 3), dtype=torch.float),])
            return l

    model = get_scripted_model(SomeTensor())
    consts = list(model.graph.findAllNodes("prim::Constant"))
    assert len(consts) == 1, "Input model should contain 1 prim::Constant"
    nc_decoder = TorchScriptPythonDecoder(model)
    graph = nc_decoder.graph_element
    converted_const_nodes = list(graph.findAllNodes("prim::Constant"))
    converted_listconstruct_nodes = list(
        graph.findAllNodes("prim::ListConstruct"))
    # # Assert that replaced const exist and is not used
    assert len(converted_const_nodes) == 2
    assert len(
        [node for node in converted_const_nodes if not node.hasUses()]) == 1
    # Assert that prim::ListConstruct exist and has uses
    assert len(converted_listconstruct_nodes) == 1
    assert converted_listconstruct_nodes[0].kind() == "prim::ListConstruct"
    assert converted_listconstruct_nodes[0].hasUses()
    assert len(list(converted_listconstruct_nodes[0].inputs())) == 1
    created_const = converted_listconstruct_nodes[0].input().node()
    assert created_const in converted_const_nodes
    created_const_decoder = TorchScriptPythonDecoder(
        model, created_const).as_constant()
    assert created_const_decoder[0].get_element_type() == Type.f32
    assert created_const_decoder[0].get_partial_shape() == PartialShape([
        1, 3, 3])


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_tensor_list_empty():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from typing import Optional

    class SomeTensor(torch.nn.Module):
        def forward(self):
            l = torch.jit.annotate(list[Optional[torch.Tensor]], [])
            return l

    model = get_scripted_model(SomeTensor())
    consts = list(model.graph.findAllNodes("prim::Constant"))
    assert len(consts) == 1, "Input model should contain 1 prim::Constant"
    nc_decoder = TorchScriptPythonDecoder(model)
    graph = nc_decoder.graph_element
    converted_const_nodes = list(graph.findAllNodes("prim::Constant"))
    converted_listconstruct_nodes = list(
        graph.findAllNodes("prim::ListConstruct"))
    # Assert that replaced const exist and is not used
    assert len(converted_const_nodes) == 1
    assert not converted_const_nodes[0].hasUses()
    # Assert that prim::ListConstruct exist, has uses and dont have inputs
    assert len(converted_listconstruct_nodes) == 1
    assert converted_listconstruct_nodes[0].kind() == "prim::ListConstruct"
    assert converted_listconstruct_nodes[0].hasUses()
    assert len(list(converted_listconstruct_nodes[0].inputs())) == 0


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_optional_tensor_none():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from typing import Optional

    class SomeTensor(torch.nn.Module):
        def forward(self):
            l = torch.jit.annotate(Optional[torch.Tensor], None)
            return l

    model = get_scripted_model(SomeTensor())
    consts = list(model.graph.findAllNodes("prim::Constant"))
    assert len(consts) == 1, "Input model should contain 1 prim::Constant"
    nc_decoder = TorchScriptPythonDecoder(model)
    graph = nc_decoder.graph_element
    converted_const_nodes = list(graph.findAllNodes("prim::Constant"))
    removed_consts = [
        node for node in converted_const_nodes if not node.hasUses()]
    created_consts = [node for node in converted_const_nodes if node.hasUses()]
    assert len(removed_consts) == len(created_consts) == 1
    # Assert that unused const has torch.OptionalType dtype
    assert isinstance(removed_consts[0].output().type(), torch.OptionalType)
    # Assert that replacer const has correct dtype
    assert isinstance(created_consts[0].output().type(), torch.NoneType)
    # Assert that graph has correct output
    outputs = list(nc_decoder.graph_element.outputs())
    assert len(outputs) == 1
    assert isinstance(outputs[0].type(), torch.NoneType)


def f(x, y):
    return x + y


@pytest.mark.precommit
def test_pytorch_decoder_can_convert_scripted_function():
    from openvino import convert_model, Type
    scripted = torch.jit.script(f)
    model = convert_model(scripted, input=[Type.f32, Type.f32], dynamo=False)
    assert model is not None


@pytest.mark.precommit
def test_graph_has_ops_finds_op_in_first_if_block():
    from openvino.frontend.pytorch.utils import graph_has_ops

    def add_mask(value, mask: Optional[torch.Tensor]):
        if mask is not None:
            value = value + mask
        return value

    graph = torch.jit.script(add_mask).graph
    # prim::unchecked_cast is only in the first block of prim::If, the second block is empty
    assert graph_has_ops(graph, ["prim::unchecked_cast"])
    assert not graph_has_ops(graph, ["aten::mul"])


@pytest.mark.precommit
def test_pytorch_decoder_converts_optional_check_in_scripted_submodule():
    import numpy as np
    from openvino import convert_model, compile_model

    class AddMask(torch.nn.Module):
        def forward(self, value, mask: Optional[torch.Tensor]):
            if mask is not None:
                value = value + mask
            return value

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.add_mask = torch.jit.script(AddMask())

        def forward(self, value, mask):
            return self.add_mask(value, mask) * 2

    model = Model().eval()
    value = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    mask = torch.ones(2, 3)
    # prim::unchecked_cast from the scripted submodule makes the decoder freeze the traced model
    ov_model = convert_model(model, example_input=(value, mask))
    result = compile_model(ov_model, "CPU")((value.numpy(), mask.numpy()))[0]
    np.testing.assert_allclose(result, model(value, mask).numpy())


@pytest.mark.precommit
@pytest.mark.skipif(version.parse(torch.__version__) < version.parse("2.4.0"),
                    reason="Unsupported on torch<2.4.0")
def test_pytorch_fx_decoder_extracts_signature():
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

    class TestModel(torch.nn.Module):
        def forward(self, a, b):
            return a["x"] + a["y"] + b

    example = ({"x": torch.tensor(1), "y": torch.tensor(2)}, torch.tensor(3))
    em = torch.export.export(TestModel(), example)
    nc_decoder = TorchFXPythonDecoder(em.module())
    # The dict is flattened into two inputs, so each input is named after its own placeholder
    assert [nc_decoder.get_input_signature_name(i) for i in range(3)] == ["a_x", "a_y", "b"]
    assert nc_decoder._input_signature == ["a", "b"]


@pytest.mark.skipif(version.parse(torch.__version__) < version.parse("2.4.0"),
                    reason="Unsupported on torch<2.4.0")
def test_pytorch_fx_decoder_names_flattened_list_inputs():
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

    class TestModel(torch.nn.Module):
        def forward(self, pair, scale):
            return (pair[0] + pair[1]).sum() * scale

    example = ([torch.ones(2, 4), torch.ones(2, 4)], torch.tensor([10.0]))
    em = torch.export.export(TestModel(), example)
    decoder = TorchFXPythonDecoder(em.module())
    assert [decoder.get_input_signature_name(i) for i in range(3)] == ["pair_0", "pair_1", "scale"]
    assert decoder._input_signature == ["pair", "scale"]


@pytest.mark.skipif(version.parse(torch.__version__) < version.parse("2.4.0"),
                    reason="Unsupported on torch<2.4.0")
def test_pytorch_fx_decoder_names_mixed_and_empty_container_inputs():
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

    class TestModel(torch.nn.Module):
        # "input" is renamed to "input_1" by torch.export, but the input keeps the parameter name
        def forward(self, input, empty, pair, scale):
            return (input + pair[0] + pair[1]) * scale

    example = (torch.ones(2), (), [torch.ones(2), torch.ones(2)], torch.ones(2))
    em = torch.export.export(TestModel(), example)
    decoder = TorchFXPythonDecoder(em.module())
    assert [decoder.get_input_signature_name(i) for i in range(4)] == ["input", "pair_0", "pair_1", "scale"]


@pytest.mark.precommit
@pytest.mark.skipif(version.parse(torch.__version__) < version.parse("2.6.0"),
                    reason="torch.export conversion requires torch>=2.6.0")
def test_pytorch_dynamo_convert_builtin_named_input_with_list_input():
    import numpy as np
    from openvino import Core, convert_model

    class TestModel(torch.nn.Module):
        def forward(self, input, pair):
            return (input + pair[0] + pair[1] * 2) * 3

    example = (torch.ones(2, 4), [torch.ones(2, 4) * 2, torch.ones(2, 4) * 3])
    model = TestModel()
    expected = model(*example).numpy()

    ov_model = convert_model(model, example_input=example, dynamo=True)

    assert [sorted(port.get_names()) for port in ov_model.inputs] == [["input"], ["pair_0"], ["pair_1"]]
    compiled = Core().compile_model(ov_model, "CPU")
    result = compiled([example[0].numpy(), example[1][0].numpy(), example[1][1].numpy()])[0]
    np.testing.assert_allclose(result, expected)


@pytest.mark.skipif(version.parse(torch.__version__) < version.parse("2.4.0"),
                    reason="Unsupported on torch<2.4.0")
def test_pytorch_fx_decoder_flat_input_names_unchanged():
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

    class TestModel(torch.nn.Module):
        def forward(self, x, y):
            return x + y

    em = torch.export.export(TestModel(), (torch.ones(2), torch.ones(2)))
    decoder = TorchFXPythonDecoder(em.module())
    assert [decoder.get_input_signature_name(i) for i in range(2)] == ["x", "y"]


@pytest.mark.precommit
@pytest.mark.skipif(version.parse(torch.__version__) < version.parse("2.6.0"),
                    reason="torch.export conversion requires torch>=2.6.0")
def test_pytorch_dynamo_convert_with_list_input_keeps_input_names():
    import numpy as np
    from openvino import Core, convert_model

    class TestModel(torch.nn.Module):
        def forward(self, pair, scale):
            return (pair[0] + pair[1] * 2).sum() * scale

    pair = [torch.ones(2, 4), torch.ones(2, 4) * 2]
    scale = torch.tensor([10.0])
    model = TestModel()
    expected = model(pair, scale).numpy()

    ov_model = convert_model(model, example_input=(pair, scale), dynamo=True)

    assert [sorted(port.get_names()) for port in ov_model.inputs] == [["pair_0"], ["pair_1"], ["scale"]]
    assert list(ov_model.input("scale").get_partial_shape()) == [1]
    compiled = Core().compile_model(ov_model, "CPU")
    result = compiled({"pair_0": pair[0].numpy(), "pair_1": pair[1].numpy(), "scale": scale.numpy()})[0]
    np.testing.assert_allclose(result, expected)


def test_pytorch_fx_decoder_container_name_does_not_take_argument_name():
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

    class TestModel(torch.nn.Module):
        def forward(self, pair, pair_0):
            return pair[0] * 2 + pair_0 * 3

    em = torch.export.export(TestModel(), ([torch.ones(2, 4)], torch.ones(2, 4)))
    decoder = TorchFXPythonDecoder(em.module())
    # The plain argument keeps its own name, so the list element has to give way
    assert [decoder.get_input_signature_name(i) for i in range(2)] == ["pair_0_1", "pair_0"]

    class ChainModel(torch.nn.Module):
        def forward(self, pair, pair_0, pair_0_1):
            return pair[0] + pair_0 + pair_0_1

    em = torch.export.export(ChainModel(), ([torch.ones(2)], torch.ones(2), torch.ones(2)))
    decoder = TorchFXPythonDecoder(em.module())
    # The suffix skips names that other arguments already use
    assert [decoder.get_input_signature_name(i) for i in range(3)] == ["pair_0_2", "pair_0", "pair_0_1"]


@pytest.mark.precommit
@pytest.mark.parametrize("dynamic_name", [None, "pair_0", "pair_0_1"])
def test_pytorch_dynamo_convert_named_input_reaches_argument_not_container(dynamic_name):
    import numpy as np
    from openvino import Core, PartialShape, convert_model

    class TestModel(torch.nn.Module):
        def forward(self, pair, pair_0):
            return pair[0].sum(0) * 2 + pair_0 * 3

    pair = [torch.ones(2, 4) * 5]
    pair_0 = torch.ones(2, 4) * 7
    model = TestModel()
    expected = model(pair, pair_0).numpy()

    shapes = {"pair_0": PartialShape([2, 4])}
    if dynamic_name is not None:
        shapes[dynamic_name] = PartialShape([-1, 4])
    ov_model = convert_model(model, example_input=(pair, pair_0), dynamo=True, input=shapes)

    assert sorted(sorted(port.get_names()) for port in ov_model.inputs) == [["pair_0"], ["pair_0_1"]]
    for name in ("pair_0", "pair_0_1"):
        expected_shape = PartialShape([-1, 4]) if name == dynamic_name else PartialShape([2, 4])
        assert ov_model.input(name).get_partial_shape() == expected_shape
    compiled = Core().compile_model(ov_model, "CPU")
    result = compiled({"pair_0_1": pair[0].numpy(), "pair_0": pair_0.numpy()})[0]
    np.testing.assert_allclose(result, expected)


class _SelfKeyDictModel(torch.nn.Module):
    def forward(self, a):
        return a["self"] * 2 + a["x"] * 3


class _SelfAttnMaskModel(torch.nn.Module):
    def forward(self, self_attn_mask, x):
        return self_attn_mask * 2 + x * 3


@pytest.mark.precommit
@pytest.mark.parametrize(
    "model, example, names",
    [
        (_SelfKeyDictModel(), ({"self": torch.ones(2) * 5, "x": torch.ones(2) * 7},), ["a_self", "a_x"]),
        (_SelfAttnMaskModel(), (torch.ones(2) * 5, torch.ones(2) * 7), ["self_attn_mask", "x"]),
    ],
)
def test_pytorch_fx_frontend_keeps_first_input_named_self(model, example, names):
    # Only a TorchScript graph has a "self" receiver input, so no FX input may be hidden for its name
    import numpy as np
    import openvino as ov
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

    decoder = TorchFXPythonDecoder(torch.export.export(model, example).module())
    frontend = ov.frontend.FrontEndManager().load_by_framework("pytorch")
    input_model = frontend.load(decoder)
    inputs = input_model.get_inputs()
    assert [sorted(place.get_names())[0] for place in inputs] == names

    input_model.override_all_inputs(inputs[::-1])
    ov_model = frontend.convert(input_model)
    assert [sorted(port.get_names())[0] for port in ov_model.inputs] == names[::-1]
    flat = [example[0]["self"], example[0]["x"]] if isinstance(example[0], dict) else list(example)
    compiled = ov.Core().compile_model(ov_model, "CPU")
    result = compiled({names[0]: flat[0].numpy(), names[1]: flat[1].numpy()})[0]
    np.testing.assert_allclose(result, (flat[0] * 2 + flat[1] * 3).numpy())


@pytest.mark.precommit
@pytest.mark.parametrize("module_stack,expected_prefix", [
    (None, "relu"),
    ({}, "relu"),
    ({"root": ("", "Model")}, "relu"),
    ({
        "root": ("", "Model"),
        "exporter_generated_key": ("encoder", "Block"),
        "another_generated_key": ("encoder.activation", "ReLU"),
    }, "encoder.activation/relu"),
])
def test_pytorch_fx_decoder_friendly_name(module_stack, expected_prefix):
    import openvino.opset13 as ops
    from openvino import Type
    from openvino.frontend.pytorch.fx_decoder import IndexedNodes, TorchFXPythonDecoder

    graph = torch.fx.Graph()
    data = graph.placeholder("data")
    relu = graph.call_function(torch.ops.aten.relu.default, (data,), name="relu")
    graph.output(relu)
    if module_stack is not None:
        relu.meta["nn_module_stack"] = module_stack
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    names_seen = []

    def mark_node_callback(decoder, node):
        names_seen.append(node.get_friendly_name())
        node.set_friendly_name("callback/" + node.get_friendly_name())

    decoder = TorchFXPythonDecoder(
        relu, graph_module, IndexedNodes(graph.nodes), mark_node_callback=mark_node_callback)
    node = ops.relu(ops.parameter([2, 4], Type.f32))

    assert decoder.mark_node(node) is node
    expected_name = expected_prefix + "/aten.relu.default/Relu"
    assert names_seen == [expected_name]
    assert node.get_friendly_name() == "callback/" + expected_name


@pytest.mark.precommit
@pytest.mark.parametrize("return_indices", [False, True])
def test_pytorch_fx_pool_without_output_metadata(return_indices):
    import numpy as np
    from torch.fx.experimental.proxy_tensor import make_fx
    from openvino import Core, convert_model
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

    def model(data):
        return torch.nn.functional.max_pool2d(data, 2, return_indices=return_indices)

    data = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    graph = make_fx(model)(data)
    for node in graph.graph.nodes:
        if node.target == torch.ops.aten.max_pool2d_with_indices.default:
            node.meta.clear()
    converted = convert_model(TorchFXPythonDecoder(graph))
    compiled = Core().compile_model(converted, "CPU")
    actual = compiled([data.numpy()])
    expected = model(data)
    if not return_indices:
        expected = (expected,)
    assert len(actual) == len(expected)
    for index, value in enumerate(expected):
        np.testing.assert_array_equal(actual[index], value.numpy())


@pytest.mark.parametrize(
    ("testing_value", "expected"),
    [
        ("false", False),
        ("0", False),
        (False, False),
        ("true", True),
        ("1", True),
        (True, True),
    ],
)
def test_is_testing_flag(testing_value, expected):
    """Test that the _is_testing flag evaluates correctly."""
    assert _is_testing({"testing": testing_value}) == expected


@pytest.mark.precommit
@pytest.mark.parametrize("ir,expected", [
    ("graph(%values : Tensor[]):\n  %a : Tensor, %b : Tensor = prim::ListUnpack(%values)\n  return (%a, %b)\n", [0, 1]),
    ("graph(%values : (Tensor, Tensor)):\n  %a : Tensor, %b : Tensor = prim::TupleUnpack(%values)\n  return (%a, %b)\n", [0, 1]),
    ("graph(%value : Tensor):\n  %a : Tensor = aten::alias(%value)\n  return (%a)\n", []),
])
def test_pytorch_decoder_input_sequence(ir, expected):
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    graph = torch._C.parse_ir(ir)
    node = list(graph.nodes())[-1]
    decoder = TorchScriptPythonDecoder(None, node, alias_db=graph.alias_db())
    assert decoder.get_input_sequences() == ({0: expected} if expected else {})


@pytest.mark.precommit
@pytest.mark.parametrize("metadata", [False, True])
@pytest.mark.parametrize("wrapped,legacy", [(False, True), (True, False), (True, True)])
def test_pytorch_decoder_conversion_without_sequence_override(metadata, wrapped, legacy):
    import numpy as np
    import openvino as ov
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino.frontend.pytorch.py_pytorch_frontend import _FrontEndPytorchDecoder

    class LegacyDecoder(_FrontEndPytorchDecoder):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped
            self.children = []

        def __getattr__(self, name):
            if name == "get_input_sequences":
                raise AttributeError(name)
            return getattr(self.wrapped, name)

        def visit_subgraph(self, visitor):
            def wrap_child(child):
                decoder = LegacyDecoder(child)
                self.children.append(decoder)
                visitor(decoder)
            self.wrapped.visit_subgraph(wrap_child)

    ir = """graph(%left : Tensor, %right : Tensor):
      %pair : (Tensor, Tensor) = prim::TupleConstruct(%left, %right)
      %first : Tensor, %second : Tensor = prim::TupleUnpack(%pair)
      %one : int = prim::Constant[value=1]()
      %updated : Tensor = aten::add_(%second, %one, %one)
      return (%left, %right, %first, %second)
    """
    if metadata:
        ir = ir.replace("aten::add_(%second, %one, %one)", "aten::unsqueeze_(%second, %one)")
    if wrapped:
        ir = ir.replace("%first : Tensor, %second : Tensor = prim::TupleUnpack(%pair)", """
      %wrapped : ((Tensor, Tensor)) = prim::TupleConstruct(%pair)
      %alias : (Tensor, Tensor) = prim::TupleUnpack(%wrapped)
      %first : Tensor, %second : Tensor = prim::TupleUnpack(%alias)""").replace(
            "return (%left, %right, %first, %second)",
            "return (%left, %right, %first, %second, %pair, %alias)")
    graph = torch._C.parse_ir(ir)
    decoder = TorchScriptPythonDecoder(None, graph, alias_db=graph.alias_db())
    if legacy:
        decoder = LegacyDecoder(decoder)
    frontend = ov.frontend.FrontEndManager().load_by_framework("pytorch")
    input_model = frontend.load(decoder)
    for place in input_model.get_inputs():
        input_model.set_element_type(place, ov.Type.f32)
        input_model.set_partial_shape(place, ov.PartialShape([2, 3]))
    converted = frontend.convert(input_model)
    compiled = ov.Core().compile_model(converted, "CPU")
    data = torch.arange(6, dtype=torch.float32).reshape(2, 3).numpy()
    right = data + 10
    actual = list(compiled([data, right]).values())
    updated = right[:, None, :] if metadata else right + 1
    expected = (data, updated, data, updated) + ((data, updated, data, updated) if wrapped else ())
    assert len(actual) == len(expected)
    for result, expected in zip(actual, expected):
        np.testing.assert_array_equal(result, expected)


@pytest.mark.precommit
def test_pytorch_fx_decoder_python_function_names(monkeypatch):
    import operator
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

    def nested_function(x):
        return x

    graph = torch.fx.Graph()
    value = graph.placeholder("value")
    targets = [
        (nested_function, f"{__name__}.{nested_function.__qualname__}"),
        (operator.neg, str(operator.neg)),
        (torch.ops.aten.relu.default, "aten.relu.default"),
    ]
    for name in ("sym_min", "sym_max", "sym_float"):
        target = getattr(torch, name, None)
        if target is not None:
            targets.append((target, f"torch.{name}"))
    nodes = [(graph.call_function(target, (value,)), expected) for target, expected in targets]
    for node, expected in nodes:
        assert TorchFXPythonDecoder(node, nodes=list(graph.nodes)).get_op_type() == expected
    monkeypatch.delattr(torch, "sym_min", raising=False)
    node = graph.call_function(torch.ops.aten.relu.default, (value,))
    assert TorchFXPythonDecoder(node, nodes=list(graph.nodes)).get_op_type() == "aten.relu.default"


@pytest.mark.parametrize("legacy_name", [False, True])
@pytest.mark.precommit
def test_pytorch_fx_python_function_conversion_extension(legacy_name):
    import numpy as np
    import openvino as ov
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder
    import openvino.opset10 as ops

    def custom_function(x):
        return -x

    graph = torch.fx.Graph()
    value = graph.placeholder("value")
    graph.output(graph.call_function(custom_function, (value,)))
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
    decoder = TorchFXPythonDecoder(graph_module)
    frontend = ov.frontend.FrontEndManager().load_by_framework("pytorch")
    frontend.add_extension(ov.frontend.ConversionExtension(
        str(custom_function) if legacy_name else f"{__name__}.{custom_function.__qualname__}",
        lambda context: ops.negative(context.get_input(0)).outputs()))
    input_model = frontend.load(decoder)
    input_model.set_element_type(input_model.get_inputs()[0], ov.Type.f32)
    input_model.set_partial_shape(input_model.get_inputs()[0], ov.PartialShape([2]))
    converted = frontend.convert(input_model)
    compiled = ov.Core().compile_model(converted, "CPU")
    data = np.array([1.0, -2.0], dtype=np.float32)
    np.testing.assert_array_equal(compiled([data])[0], -data)
