# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import glob
import itertools
import math
import os
import re
import sys
import logging
import platform
from pathlib import Path
from typing import Union

import torch
import numpy as np
import pytest

from openvino.frontend import FrontEndManager, ConversionExtension, NodeContext
from openvino import PartialShape, Type
import openvino.opset10 as ops


def _save_exported_program(program, tmp_path):
    path = tmp_path / "model.pt2"
    torch.export.save(program, path)
    return path
import openvino.properties.hint as hints

logging.basicConfig(level=logging.DEBUG)

orig_compile = torch.compile
torch.compile = lambda func: func
default_cfg = {hints.inference_precision: Type.f32}


@pytest.mark.parametrize("operation", [torch.sym_min, torch.sym_max])
@pytest.mark.parametrize("constant_bound", [False, True])
def test_export_symbolic_min_max_topk(operation, constant_bound):
    import openvino as ov

    class Model(torch.nn.Module):
        def forward(self, x, y):
            k = operation(x.shape[1], 8 if constant_bound else y.shape[1])
            if operation is torch.sym_min and not constant_bound:
                result = x.topk(k, dim=1).values
            else:
                result = y.new_zeros((y.shape[0], k))
            return result, y

    model = Model().eval()
    example = (torch.rand(2, 20), torch.rand(2, 8))
    exported = torch.export.export(
        model, example,
        dynamic_shapes=({1: torch.export.Dim("n", min=2)},
                        {1: torch.export.Dim("m", min=2)}))
    assert any(node.target is operation for node in exported.graph.nodes)
    converted = ov.convert_model(exported)
    compiled = ov.Core().compile_model(converted, "CPU", default_cfg)
    for n, m in [(20, 8), (4, 12), (8, 8)]:
        inputs = (torch.arange(n, dtype=torch.float32).repeat(2, 1),
                  torch.arange(m, dtype=torch.float32).repeat(2, 1))
        expected = model(*inputs)
        actual = list(compiled([x.numpy() for x in inputs]).values())
        assert len(actual) == len(expected)
        for result, reference in zip(actual, expected):
            assert result.shape == tuple(reference.shape)
            np.testing.assert_array_equal(result, reference.numpy())


def test_export_upsample_recompute_scale_factor():
    import openvino as ov

    model = torch.nn.Upsample(scale_factor=2.0, mode="nearest", recompute_scale_factor=True).eval()
    exported = torch.export.export(
        model, (torch.rand(1, 3, 8, 10),),
        dynamic_shapes=({2: torch.export.Dim.AUTO, 3: torch.export.Dim.AUTO},))
    targets = {node.target for node in exported.graph.nodes}
    assert math.trunc in targets and torch.sym_float in targets
    converted = ov.convert_model(exported)
    compiled = ov.Core().compile_model(converted, "CPU", default_cfg)
    for h, w in [(8, 10), (5, 7), (16, 3)]:
        x = torch.rand(1, 3, h, w)
        actual = compiled(x.numpy())[0]
        np.testing.assert_array_equal(actual, model(x).numpy())


class aten_relu(torch.nn.Module):
    def forward(self, x):
        return x, torch.nn.functional.relu(x)


class aten_multi_input_output(torch.nn.Module):
    def forward(self, x, y, z):
        x = x.to(torch.float32)
        y = y.to(torch.float32)
        z = z.to(torch.float32)
        return torch.nn.functional.relu(x), x * y, z / x


def get_scripted_model(model):
    with torch.no_grad():
        model = torch.jit.script(model)
        model.eval()
        model = torch.jit.freeze(model)
        print(model.inlined_graph)  # will help debugging
        return model


def test_pytorch_fe_set_input_shape():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model = get_scripted_model(aten_relu())
    decoder = TorchScriptPythonDecoder(model)
    fe_manager = FrontEndManager()
    fe = fe_manager.load_by_framework("pytorch")
    im = fe.load(decoder)
    place = im.get_place_by_tensor_name("x.1")
    im.set_partial_shape(place, PartialShape([1, 2, 3, 4]))
    om = fe.convert(im)
    assert om.get_parameters()[0].get_partial_shape(
    ) == PartialShape([1, 2, 3, 4])


def test_pytorch_fe_set_input_type():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model = get_scripted_model(aten_relu())
    decoder = TorchScriptPythonDecoder(model)
    fe_manager = FrontEndManager()
    fe = fe_manager.load_by_framework("pytorch")
    im = fe.load(decoder)
    place = im.get_place_by_tensor_name("x.1")
    im.set_element_type(place, Type.f32)
    om = fe.convert(im)
    assert om.get_parameters()[0].get_element_type() == Type.f32


def test_pytorch_fe_set_input_value():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model = get_scripted_model(aten_relu())
    decoder = TorchScriptPythonDecoder(model)
    fe_manager = FrontEndManager()
    fe = fe_manager.load_by_framework("pytorch")
    im = fe.load(decoder)
    place = im.get_place_by_tensor_name("x.1")
    im.set_partial_shape(place, PartialShape([1, 2, 3, 4]))
    im.set_element_type(place, Type.f32)
    im.set_tensor_value(place, np.random.randn(1, 2, 3, 4).astype(np.float32))
    om = fe.convert(im)
    assert len(om.get_parameters()) == 0


def test_pytorch_fe_override_all_inputs():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    decoder = TorchScriptPythonDecoder(aten_multi_input_output())
    fe_manager = FrontEndManager()
    fe = fe_manager.load_by_framework("pytorch")
    im = fe.load(decoder)
    inputs = im.get_inputs()
    assert len(inputs) == 3, "Model should have 3 inputs."
    im.override_all_inputs([inputs[1], inputs[2], inputs[0]])
    om = fe.convert(im)
    assert om.get_parameters()[0].friendly_name == "y"
    assert om.get_parameters()[1].friendly_name == "z"
    assert om.get_parameters()[2].friendly_name == "x"


def test_pytorch_fe_removes_input_set_value():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    decoder = TorchScriptPythonDecoder(aten_multi_input_output())
    fe_manager = FrontEndManager()
    fe = fe_manager.load_by_framework("pytorch")
    im = fe.load(decoder)
    assert len(im.get_inputs()) == 3, "Model should have 3 inputs."
    place = im.get_place_by_tensor_name("y")
    im.set_partial_shape(place, PartialShape([1]))
    im.set_element_type(place, Type.f32)
    im.set_tensor_value(place, np.random.randn(1).astype(np.float32))
    assert len(im.get_inputs()) == 2, "Model should have 2 inputs."
    om = fe.convert(im)
    assert om.get_parameters()[0].friendly_name == "x"
    assert om.get_parameters()[1].friendly_name == "z"


def test_conversion_extension():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    class Model(torch.nn.Module):
        def __init__(self):
            super(Model, self).__init__()

        def forward(self, inp):
            elu = torch.nn.functional.elu(inp, alpha=0.123)
            gelu = torch.nn.functional.gelu(elu, approximate="none")
            gelu2 = torch.nn.functional.gelu(gelu, approximate="tanh")
            softmax = torch.nn.functional.softmax(gelu2, dim=-1)
            vn = torch.linalg.vector_norm(softmax, ord=math.inf, dim=None)
            return vn

    model = Model()
    decoder = TorchScriptPythonDecoder(get_scripted_model(model))

    def convert_elu(node: NodeContext):
        inp = node.get_input(0)
        alpha = node.get_input(1)
        zero = ops.constant(np.array([0], dtype=np.float32))
        greater = ops.greater(inp, zero)
        exp = ops.exp(inp)
        one = ops.constant(np.array([0], dtype=np.float32))
        sub = ops.subtract(exp, one)
        mul = ops.multiply(sub, alpha)
        select = ops.select(greater, inp, mul)
        return select.outputs()

    def convert_gelu(node: NodeContext):
        inp = node.get_input(0)
        approximate = node.get_values_from_const_input(1)
        if approximate == "none":
            f = ops.erf(ops.divide(inp, ops.constant(
                np.array([math.sqrt(2.0)], dtype=np.float32))))
        elif approximate == "tanh":
            f = ops.tanh(ops.multiply(ops.constant(np.array([math.sqrt(2.0 / math.pi)], dtype=np.float32)),
                                      ops.add(inp, ops.multiply(ops.constant(np.array([0.044715], dtype=np.float32)),
                                                                ops.power(inp, ops.constant(np.array([3], dtype=np.float32)))))))
        mul = ops.multiply(ops.multiply(ops.constant(np.array([0.5], dtype=np.float32)), inp),
                           ops.add(ops.constant(np.array([1], dtype=np.float32)), f))
        return mul.outputs()

    def convert_softmax(node: NodeContext):
        inp = node.get_input(0)
        dim = node.get_values_from_const_input(1, dtype=np.int32)
        dim_const = ops.constant(np.array([dim], dtype=np.int32))
        reduce_max = ops.reduce_max(inp, dim_const, True)
        sub = ops.subtract(inp, reduce_max)
        exp = ops.exp(sub)
        reduce_sum = ops.reduce_sum(exp, dim_const, True)
        div = ops.divide(exp, reduce_sum)
        return div.outputs()

    def convert_vector_norm(node: NodeContext):
        inp = node.get_input(0)
        ord = node.get_values_from_const_input(1)
        assert ord == math.inf
        dim = node.get_values_from_const_input(2)
        if dim is None:
            inp = ops.reshape(inp, ops.constant(np.array([-1])), False)
            reduce_axes = np.array([0])
        else:
            reduce_axes = np.array(dim)
        rm = ops.reduce_max(ops.abs(inp), reduce_axes, False)
        return rm.outputs()

    fem = FrontEndManager()
    fe = fem.load_by_framework(framework="pytorch")
    assert fe
    fe.add_extension(ConversionExtension("aten::elu", convert_elu))
    fe.add_extension(ConversionExtension("aten::gelu", convert_gelu))
    fe.add_extension(ConversionExtension("aten::softmax", convert_softmax))
    fe.add_extension(ConversionExtension(
        "aten::linalg_vector_norm", convert_vector_norm))
    input_model = fe.load(decoder)
    assert input_model
    converted_model = fe.convert(input_model)
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == ["Parameter", "Constant", "Constant",
                                                                              "Constant", "Greater", "Exp",
                                                                              "Constant", "Subtract", "Constant",
                                                                              "Multiply", "Select", "Multiply",
                                                                              "Constant", "Constant", "Divide",
                                                                              "Erf", "Add", "Multiply",
                                                                              "Multiply", "Constant", "Constant",
                                                                              "Constant", "Constant", "Power",
                                                                              "Multiply", "Add", "Multiply",
                                                                              "Tanh", "Add", "Multiply",
                                                                              "Constant", "ReduceMax", "Subtract",
                                                                              "Exp", "ReduceSum", "Divide",
                                                                              "Constant", "Reshape", "Abs",
                                                                              "Constant", "ReduceMax", "Result"]


def get_builtin_extensions_path():
    base_paths = [Path(__file__).parent.parent.parent.parent]
    repo_dir = os.environ.get("REPO_DIR")
    if repo_dir:
        base_paths.append(repo_dir)

    for base_path in base_paths:
        paths = glob.glob(os.path.join(
            base_path, "**", "*test_builtin_extensions*"), recursive=True)
        for path in paths:
            if re.search(r"(lib)?test_builtin_extensions.?\.(dll|so)", path):
                return path
    raise RuntimeError("Unable to find test_builtin_extensions")


def test_so_extension():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    class Elu(torch.nn.Module):
        def __init__(self, alpha):
            super(Elu, self).__init__()
            self.alpha = alpha

        def forward(self, inp):
            return torch.nn.functional.elu(inp, self.alpha)

    model = Elu(alpha=0.123)
    decoder = TorchScriptPythonDecoder(get_scripted_model(model))

    fem = FrontEndManager()
    fe = fem.load_by_framework(framework="pytorch")
    assert fe

    input_model = fe.load(decoder)
    assert input_model
    converted_model = fe.convert(input_model)
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Elu", "Constant", "ConvertLike", "Multiply", "Result"]

    fe.add_extension(get_builtin_extensions_path())
    converted_model = fe.convert(input_model)
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "CustomElu", "Result"]


def test_framework_map_macros():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    class Relu(torch.nn.Module):
        def __init__(self):
            super(Relu, self).__init__()

        def forward(self, x):
            return torch.nn.functional.relu(x)

    model = Relu()
    decoder = TorchScriptPythonDecoder(get_scripted_model(model))

    fem = FrontEndManager()
    fe = fem.load_by_framework(framework="pytorch")
    assert fe

    input_model = fe.load(decoder)
    assert input_model
    converted_model = fe.convert(input_model)
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Relu", "Result"]

    fe.add_extension(get_builtin_extensions_path())
    converted_model = fe.convert(input_model)
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "ReluCustom", "Result"]


class CosModel(torch.nn.Module):
    def __init__(self):
        super(CosModel, self).__init__()

    def forward(self, x):
        return torch.cos(x.to(torch.float32))


class ModelWithCosModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cos_module = CosModel()

    def forward(self, x):
        return self.cos_module(x)


def test_op_extension():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino.frontend.pytorch import OpExtension

    model = CosModel()
    decoder = TorchScriptPythonDecoder(get_scripted_model(model))

    fem = FrontEndManager()
    fe = fem.load_by_framework(framework="pytorch")
    assert fe

    input_model = fe.load(decoder)
    assert input_model
    converted_model = fe.convert(input_model)
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Convert", "Cos", "Result"]

    fe.add_extension(OpExtension("Sin", "aten::cos"))
    converted_model = fe.convert(input_model)
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Convert", "Sin", "Result"]


def test_op_extension_generic():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino.frontend import OpExtension

    model = CosModel()
    decoder = TorchScriptPythonDecoder(get_scripted_model(model))

    fem = FrontEndManager()
    fe = fem.load_by_framework(framework="pytorch")
    assert fe

    input_model = fe.load(decoder)
    assert input_model
    converted_model = fe.convert(input_model)
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Convert", "Cos", "Result"]

    fe.add_extension(OpExtension("Sin", "aten::cos"))
    converted_model = fe.convert(input_model)
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Convert", "Sin", "Result"]


def test_module_extension():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension
    from openvino import convert_model

    class ModelWithModule(torch.nn.Module):
        def __init__(self):
            super(ModelWithModule, self).__init__()
            self.cos_module = CosModel()

        def forward(self, x):
            return self.cos_module(x)

    model = ModelWithModule()
    decoder = TorchScriptPythonDecoder(model)

    fem = FrontEndManager()
    fe = fem.load_by_framework(framework="pytorch")
    assert fe

    input_model = fe.load(decoder)
    assert input_model
    converted_model = fe.convert(input_model)
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Convert", "Cos", "Result"]

    converted_model = convert_model(model, example_input=(
        torch.randn(100),), extension=[ModuleExtension(CosModel, "aten::sin")])
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Sin", "Result"]

    converted_model = convert_model(model, example_input=(torch.randn(
        100),), extension=[ModuleExtension(model.cos_module, "aten::sin")])
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Sin", "Result"]

    converted_model = convert_model(model, example_input=(torch.randn(
        100),), extension=[ModuleExtension("cos_module", "aten::sin")])
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Sin", "Result"]

    def sin_op(context):
        return ops.sin(context.get_input(0)).outputs()

    converted_model = convert_model(model, example_input=(torch.randn(100),), extension=[
                                    ModuleExtension("cos_module", "MyOp"), ConversionExtension("MyOp", sin_op)])
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Sin", "Result"]

    model = ModelWithModule()
    model.cos_module.flag = False
    me = ModuleExtension(CosModel,
                         "aten::sin",
                         condition=lambda m: getattr(m, "flag", False))
    converted_model = convert_model(model, example_input=(torch.randn(100),),
                                    extension=[me])
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Cos", "Result"]

    model = ModelWithModule()
    model.cos_module.flag = True
    converted_model = convert_model(model, example_input=(torch.randn(100),),
                                    extension=[me])
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Sin", "Result"]


def test_module_extension_multiple_outputs():
    import openvino as ov
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension

    class SplitModule(torch.nn.Module):
        def forward(self, x):
            return torch.chunk(x, 2, dim=0)

    class ModelWithMultipleOutputs(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.split_module = SplitModule()
            self.relu_module = torch.nn.ReLU()

        def forward(self, x):
            part1, part2 = self.split_module(x)
            return self.relu_module(part1), self.relu_module(part2)

    def convert_split(context):
        return ops.split(context.get_input(0), ops.constant(0, dtype=np.int64), 2).outputs()

    model = ModelWithMultipleOutputs().eval()
    example = torch.arange(-6, 6, dtype=torch.float32).reshape(2, 6).transpose(0, 1)
    expected = model(example)
    converted = ov.convert_model(
        model, example_input=(example,), dynamo=False,
        extension=[ModuleExtension(SplitModule, "SplitOp"), ConversionExtension("SplitOp", convert_split)])

    assert len(converted.outputs) == 2
    actual_ops = [node.get_type_name() for node in converted.get_ordered_ops()]
    assert actual_ops.count("Split") == 1
    assert not {"Concat", "Reshape", "Slice"}.intersection(actual_ops)

    compiled = ov.compile_model(converted, "CPU", default_cfg)
    result = compiled((example.numpy(),))
    for index, reference in enumerate(expected):
        np.testing.assert_array_equal(result[index], reference.numpy())


@pytest.mark.parametrize("rank", [1, 2])
def test_module_extension_existing_sequence(rank):
    import openvino as ov
    from openvino.frontend.pytorch import ModuleExtension

    class WhereModule(torch.nn.Module):
        def forward(self, x):
            return torch.where(x)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.where_module = WhereModule()

        def forward(self, x):
            return tuple(indices + 1 for indices in self.where_module(x))

    model = Model().eval()
    example = torch.tensor([0.0, 1.0, 0.0, 2.0, 3.0, 0.0])
    if rank == 2:
        example = example.reshape(2, 3)
    expected = model(example)
    converted = ov.convert_model(
        model, example_input=(example,), dynamo=False,
        extension=[ModuleExtension(WhereModule, "aten::where")])

    assert len(converted.outputs) == rank
    compiled = ov.compile_model(converted, "CPU", default_cfg)
    result = compiled((example.numpy(),))
    for index, reference in enumerate(expected):
        np.testing.assert_array_equal(result[index], reference.numpy())


def test_module_extension_singleton_tuple():
    import openvino as ov
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension

    class TupleModule(torch.nn.Module):
        def forward(self, x):
            return (-x,)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tuple_module = TupleModule()

        def forward(self, x):
            value, = self.tuple_module(x)
            return torch.relu(value)

    def convert_tuple(context):
        return ops.negative(context.get_input(0)).outputs()

    model = Model().eval()
    example = torch.tensor([-2.0, 1.0, -3.0])
    expected = model(example)
    converted = ov.convert_model(
        model, example_input=(example,), dynamo=False,
        extension=[ModuleExtension(TupleModule, "TupleOp"), ConversionExtension("TupleOp", convert_tuple)])

    assert len(converted.outputs) == 1
    compiled = ov.compile_model(converted, "CPU", default_cfg)
    result = compiled((example.numpy(),))
    np.testing.assert_array_equal(result[0], expected.numpy())


@pytest.mark.parametrize("num_outputs", [1, 3])
def test_module_extension_tuple_output_count_mismatch(num_outputs):
    import openvino as ov
    from openvino.frontend import OpConversionFailure
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension

    class SplitModule(torch.nn.Module):
        def forward(self, x):
            return torch.chunk(x, 2, dim=0)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.split_module = SplitModule()

        def forward(self, x):
            part1, part2 = self.split_module(x)
            return part1 + part2

    def convert_split(context):
        return ops.split(context.get_input(0), ops.constant(0, dtype=np.int64), num_outputs).outputs()

    message = f"ModuleExtension tuple result expects 2 tensor outputs, but converter returned {num_outputs}\\."
    with pytest.raises(OpConversionFailure, match=message):
        ov.convert_model(
            Model().eval(), example_input=(torch.arange(6, dtype=torch.float32),), dynamo=False,
            extension=[ModuleExtension(SplitModule, "SplitOp"), ConversionExtension("SplitOp", convert_split)])


def test_multiple_module_extension():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino.frontend.pytorch import ModuleExtension
    from openvino import convert_model

    class ModelWithModule(torch.nn.Module):
        def __init__(self):
            super(ModelWithModule, self).__init__()
            self.cos_module = CosModel()
            self.relu_module = torch.nn.ReLU()

        def forward(self, x):
            x = x.to(torch.float32)
            return self.cos_module(x) + self.relu_module(x)

    model = ModelWithModule()
    decoder = TorchScriptPythonDecoder(model)

    fem = FrontEndManager()
    fe = fem.load_by_framework(framework="pytorch")
    assert fe

    input_model = fe.load(decoder)
    assert input_model
    converted_model = fe.convert(input_model)
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Convert", "Convert", "Cos", "Constant", "Convert", "Relu", "Multiply", "Add", "Result"]

    converted_model = convert_model(model, example_input=(
        torch.randn(100),), extension=[ModuleExtension(CosModel, "aten::sin"), ModuleExtension(model.relu_module, "aten::tan")])
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Sin", "Tan", "Add", "Result"]


@pytest.mark.parametrize("match_key_fn", [
    pytest.param(lambda m: type(m.cos_module), id="by_class"),
    pytest.param(lambda m: m.cos_module, id="by_instance"),
    pytest.param(lambda m: "cos_module", id="by_name"),
])
def test_module_extension_dynamo_match(match_key_fn):
    """ModuleExtension matches by class, instance, or name with dynamo=True."""
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension
    from openvino import convert_model

    def sin_op(context):
        return ops.sin(context.get_input(0)).outputs()

    model = ModelWithCosModule()
    converted_model = convert_model(
        model, example_input=[torch.randn(100)], dynamo=True,
        extension=[
            ModuleExtension(match_key_fn(model), "MySinOp"),
            ConversionExtension("MySinOp", sin_op)])
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Sin", "Result"]
    assert converted_model.get_results()[0].get_output_partial_shape(0) == \
        PartialShape([100])


def test_module_extension_dynamo_condition():
    """ModuleExtension condition callback controls whether extension is applied."""
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension
    from openvino import convert_model

    def sin_op(context):
        return ops.sin(context.get_input(0)).outputs()

    me = ModuleExtension(CosModel, "MySinOp",
                         condition=lambda m: getattr(m, "flag", False))

    # condition False → extension skipped, original Cos runs
    model = ModelWithCosModule()
    model.cos_module.flag = False
    converted_model = convert_model(
        model, example_input=[torch.randn(100)], dynamo=True,
        extension=[me, ConversionExtension("MySinOp", sin_op)])
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Cos", "Result"]
    assert converted_model.get_results()[0].get_output_partial_shape(0) == \
        PartialShape([100])

    # condition True → extension applies, Sin replaces Cos
    model = ModelWithCosModule()
    model.cos_module.flag = True
    converted_model = convert_model(
        model, example_input=[torch.randn(100)], dynamo=True,
        extension=[me, ConversionExtension("MySinOp", sin_op)])
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Sin", "Result"]
    assert converted_model.get_results()[0].get_output_partial_shape(0) == \
        PartialShape([100])


def test_module_extension_dynamo_unpatch():
    """Model is unpatched after conversion (no leftover attributes)."""
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension
    from openvino import convert_model

    def sin_op(context):
        return ops.sin(context.get_input(0)).outputs()

    model = ModelWithCosModule()
    convert_model(
        model, example_input=[torch.randn(100)], dynamo=True,
        extension=[
            ModuleExtension(CosModel, "MySinOp"),
            ConversionExtension("MySinOp", sin_op)])

    for _, m in model.named_modules():
        assert not hasattr(m, "_openvino_module_extension_patch_orig_forward")

    # Verify model still produces correct output after unpatching
    x = torch.randn(100)
    result = model(x)
    expected = torch.cos(x.to(torch.float32))
    assert torch.allclose(result, expected)


def test_module_extension_dynamo_fx_op_reuse():
    """FX-style op name as target_op reuses built-in FX translator."""
    from openvino.frontend.pytorch import ModuleExtension
    from openvino import convert_model

    model = ModelWithCosModule()
    converted_model = convert_model(
        model, example_input=[torch.randn(100)], dynamo=True,
        extension=[ModuleExtension(CosModel, "aten.sin.default")])
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Sin", "Result"]
    assert converted_model.get_results()[0].get_output_partial_shape(0) == \
        PartialShape([100])


def test_module_extension_dynamo_multi_input():
    """Multi-input module: schema generated with correct arity."""
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension
    from openvino import convert_model

    class AddModule(torch.nn.Module):
        def forward(self, x, y):
            return x + y

    class ModelWithAdd(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.add_mod = AddModule()

        def forward(self, a, b):
            return self.add_mod(a, b)

    def mul_op(context):
        return ops.multiply(context.get_input(0),
                            context.get_input(1)).outputs()

    model = ModelWithAdd()
    converted_model = convert_model(
        model, example_input=[torch.randn(100), torch.randn(100)],
        dynamo=True,
        extension=[
            ModuleExtension(AddModule, "MyMulOp"),
            ConversionExtension("MyMulOp", mul_op)])
    assert converted_model
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Parameter", "Multiply", "Result"]
    assert converted_model.get_results()[0].get_output_partial_shape(0) == \
        PartialShape([100])


def test_module_extension_dynamo_weight_carrying():
    """convert() passes extra module params (weight, bias) to target_op.

    The auto-registered schema must match what convert() actually calls
    (3 args: input, weight, bias), not the forward signature (1 arg: x).
    """
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension
    from openvino import convert_model

    class WeightedModule(torch.nn.Module):
        def __init__(self, out_features):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(out_features, 10))
            self.bias = torch.nn.Parameter(torch.randn(out_features))

        def forward(self, x):
            return x @ self.weight.t() + self.bias

    class ModelWithWeighted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = WeightedModule(5)

        def forward(self, x):
            return self.linear(x)

    def custom_convert(module, target_op, *args, **kwargs):
        return target_op(args[0], module.weight, module.bias)

    def linear_op(context):
        mm = ops.matmul(context.get_input(0),
                        context.get_input(1), False, True)
        return ops.add(mm, context.get_input(2)).outputs()

    model = ModelWithWeighted()
    ref_weight = model.linear.weight.detach().numpy().copy()
    ref_bias = model.linear.bias.detach().numpy().copy()

    converted_model = convert_model(
        model, example_input=[torch.randn(2, 10)], dynamo=True,
        extension=[
            ModuleExtension(WeightedModule, "WeightedLinear",
                            convert=custom_convert),
            ConversionExtension("WeightedLinear", linear_op)])
    assert converted_model
    op_types = [n.get_type_name() for n in converted_model.get_ordered_ops()]
    assert "MatMul" in op_types
    assert "Add" in op_types
    # Weight is [5, 10], input is [2, 10], MatMul(input, weight^T) → [2, 5]
    assert converted_model.get_results()[0].get_output_partial_shape(0) == \
        PartialShape([2, 5])

    # Verify weight and bias constant values match the original parameters
    found_weight = False
    found_bias = False
    for n in converted_model.get_ordered_ops():
        if n.get_type_name() != "Constant":
            continue
        data = n.get_data()
        if data.shape == ref_weight.shape and np.allclose(data, ref_weight):
            found_weight = True
        if data.size == ref_bias.size and np.allclose(data.flatten(), ref_bias.flatten()):
            found_bias = True
    assert found_weight, "Weight constant not found or values don't match"
    assert found_bias, "Bias constant not found or values don't match"


def test_module_extension_dynamo_scalar_args():
    """convert() passes scalar args (int, bool) alongside tensors."""
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension
    from openvino import convert_model

    class ScalarArgModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = 2
            self.negate = True

        def forward(self, x):
            return x * self.scale * (-1 if self.negate else 1)

    class ModelWithScalar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mod = ScalarArgModule()

        def forward(self, x):
            return self.mod(x)

    def scalar_convert(module, target_op, *args, **kwargs):
        return target_op(args[0], module.scale, module.negate)

    def scalar_op(context):
        inp = context.get_input(0)
        scale = context.get_values_from_const_input(1)
        negate = context.get_values_from_const_input(2)
        assert scale == 2, f"Expected scale=2, got {scale}"
        assert negate == True, f"Expected negate=True, got {negate}"
        # Apply: x * scale * (-1 if negate else 1)
        scale_const = ops.constant(np.array([scale], dtype=np.float32))
        result = ops.multiply(inp, scale_const)
        if negate:
            neg_one = ops.constant(np.array([-1], dtype=np.float32))
            result = ops.multiply(result, neg_one)
        return result.outputs()

    model = ModelWithScalar()
    converted_model = convert_model(
        model, example_input=[torch.randn(100)], dynamo=True,
        extension=[
            ModuleExtension(ScalarArgModule, "ScalarOp",
                            convert=scalar_convert),
            ConversionExtension("ScalarOp", scalar_op)])
    assert converted_model
    op_types = [n.get_type_name() for n in converted_model.get_ordered_ops()]
    assert "Multiply" in op_types, f"Expected Multiply in ops, got {op_types}"
    assert converted_model.get_results()[0].get_output_partial_shape(0) == \
        PartialShape([100])


def test_module_extension_dynamo_shape_changing():
    """Shape-changing module: input [2,10] → output [2,5].

    The Meta impl must use evaluate to infer correct output shape;
    otherwise downstream ops see the wrong shape and export fails.
    """
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension
    from openvino import convert_model

    class ShapeChangingModule(torch.nn.Module):
        def __init__(self, in_features, out_features):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(out_features, in_features))
            self.out_features = out_features

        def forward(self, x):
            return x @ self.weight.t()

    class ModelWithShapeChange(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = ShapeChangingModule(10, 5)

        def forward(self, x):
            y = self.proj(x)
            # Downstream op depends on correct output shape (2, 5).
            return y + torch.ones(5)

    def proj_convert(module, target_op, *args, **kwargs):
        return target_op(args[0], module.weight)

    def proj_op(context):
        return ops.matmul(
            context.get_input(0), context.get_input(1),
            False, True).outputs()

    model = ModelWithShapeChange()
    converted_model = convert_model(
        model, example_input=[torch.randn(2, 10)], dynamo=True,
        extension=[
            ModuleExtension(ShapeChangingModule, "ProjOp",
                            convert=proj_convert),
            ConversionExtension("ProjOp", proj_op)])
    assert converted_model
    op_types = [n.get_type_name() for n in converted_model.get_ordered_ops()]
    assert "MatMul" in op_types
    assert "Add" in op_types
    # Final output shape must be [2, 5] (proj [2,10]→[2,5], then + ones(5))
    assert converted_model.get_results()[0].get_output_partial_shape(0) == \
        PartialShape([2, 5])


def test_module_extension_dynamo_custom_callbacks():
    """Custom evaluate, convert, and condition callbacks."""
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension
    from openvino import convert_model

    # Custom convert: negate input before calling target_op.
    def custom_convert(module, target_op, *args, **kwargs):
        return target_op(-args[0])

    def custom_evaluate(module, *args, **kwargs):
        return torch.zeros_like(args[0])

    def custom_condition(module):
        return getattr(module, "apply_ext", False)

    def sin_op(context):
        return ops.sin(context.get_input(0)).outputs()

    me = ModuleExtension(CosModel, "CustomNegOp",
                         evaluate=custom_evaluate,
                         convert=custom_convert,
                         condition=custom_condition)
    ce = ConversionExtension("CustomNegOp", sin_op)

    # condition True → custom_convert negates input, then Sin
    model = ModelWithCosModule()
    model.cos_module.apply_ext = True
    converted_model = convert_model(
        model, example_input=[torch.randn(100)], dynamo=True,
        extension=[me, ce])
    assert converted_model
    op_types = [n.get_type_name() for n in converted_model.get_ordered_ops()]
    assert "Sin" in op_types
    assert "Multiply" in op_types  # negation: x * -1
    assert "Cos" not in op_types
    assert converted_model.get_results()[0].get_output_partial_shape(0) == \
        PartialShape([100])

    # condition False → extension skipped, original Cos runs
    model = ModelWithCosModule()
    model.cos_module.apply_ext = False
    converted_model = convert_model(
        model, example_input=[torch.randn(100)], dynamo=True,
        extension=[me, ce])
    assert [n.get_type_name() for n in converted_model.get_ordered_ops()] == [
        "Parameter", "Cos", "Result"]
    assert converted_model.get_results()[0].get_output_partial_shape(0) == \
        PartialShape([100])


@pytest.mark.precommit
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("kind", ["linear", "conv1d"])
def test_patched_projection_output_view_mutation(dtype, kind):
    from openvino import convert_model, compile_model
    from openvino.frontend.pytorch import patch_model

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "linear":
                self.proj = torch.nn.Linear(8, 8, dtype=dtype)
            else:
                conv1d = pytest.importorskip("transformers.pytorch_utils").Conv1D
                self.proj = conv1d(8, 8).to(dtype=dtype)

        def forward(self, x):
            query = self.proj(x)
            sibling = self.proj(x)
            query = query.view(1, 4, 2, 4).transpose(1, 2)
            query[:, :1] = -query[:, :1]
            return query, sibling, x

    torch.manual_seed(0)
    model = Model().eval()
    example = torch.randn(1, 4, 8, dtype=dtype)
    with torch.no_grad():
        expected = tuple(value.numpy() for value in model(example))
        try:
            patch_model.__make_16bit_traceable(model)
            converted = convert_model(model, example_input=example)
            actual = compile_model(converted, "CPU", default_cfg)(example.numpy())
            for index, value in enumerate(expected):
                np.testing.assert_allclose(actual[index], value, atol=2e-3, rtol=2e-3)
        finally:
            patch_model.unpatch_model(model, "_openvino_module_extension_patch_orig_forward")


@pytest.mark.precommit
def test_patched_bmm_output_view_mutation():
    from openvino import convert_model, compile_model
    from openvino.frontend.pytorch import patch_model

    class Model(torch.nn.Module):
        def forward(self, x, y):
            query = torch.bmm(x, y)
            sibling = torch.bmm(x, y)
            query[:, :1] = -query[:, :1]
            return query, sibling, x, y

    model = Model().eval()
    generator = torch.Generator().manual_seed(0)
    example = (torch.randn(1, 4, 8, generator=generator), torch.randn(1, 8, 8, generator=generator))
    with torch.no_grad():
        expected = tuple(value.numpy().copy() for value in model(*example))
        try:
            patch_model.__make_16bit_traceable(model)
            converted = convert_model(model, example_input=example)
            actual = compile_model(converted, "CPU", default_cfg)([value.numpy() for value in example])
            for index, value in enumerate(expected):
                np.testing.assert_allclose(actual[index], value, atol=1e-5, rtol=1e-5)
        finally:
            patch_model.unpatch_model(model, "_openvino_module_extension_patch_orig_forward")


@pytest.mark.precommit
@pytest.mark.parametrize("target_op", ["aten::sin", "CustomSin"])
@pytest.mark.parametrize("mutation", ["view", "direct"])
def test_custom_module_extension_output_mutation(target_op, mutation):
    from openvino import convert_model, compile_model
    from openvino.frontend.pytorch import ModuleExtension, ConversionExtension

    class Projection(torch.nn.Module):
        def forward(self, x):
            return torch.sin(x)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = Projection()

        def forward(self, x):
            query = self.proj(x)
            sibling = self.proj(x)
            if mutation == "view":
                query = query.view(1, 4, 2, 4).transpose(1, 2)
                query[:, :1] = -query[:, :1]
            else:
                query.add_(1)
            return query, sibling, x

    model = Model().eval()
    example = torch.linspace(-1, 1, 32).reshape(1, 4, 8)
    extensions = [ModuleExtension(Projection, target_op)]
    if target_op == "CustomSin":
        extensions.append(ConversionExtension(target_op, lambda context: ops.sin(context.get_input(0)).outputs()))

    with torch.no_grad():
        expected = tuple(value.numpy().copy() for value in model(example))
        converted = convert_model(model, example_input=example, extension=extensions)
        actual = compile_model(converted, "CPU", default_cfg)(example.numpy())
    for index, value in enumerate(expected):
        np.testing.assert_allclose(actual[index], value, atol=1e-5, rtol=1e-5)


@pytest.mark.precommit
def test_non_module_extension_pythonop_uses_alias_db():
    from unittest.mock import Mock
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    class SinFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return torch.sin(x)

    class Model(torch.nn.Module):
        def forward(self, x):
            return SinFunction.apply(x)

    model = Model().eval()
    example = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    decoder = TorchScriptPythonDecoder(model, example_input=example)
    nodes = []
    decoder.visit_subgraph(nodes.append)
    node = next(node for node in nodes if node.get_op_type() == "prim::PythonOp")
    node.alias_db = Mock()
    node.alias_db.may_contain_alias.return_value = True
    assert node.may_produce_alias(0, 0)
    node.alias_db.may_contain_alias.assert_called_once()


@pytest.mark.precommit
def test_module_extension_pythonop_skips_alias_db():
    from unittest.mock import Mock
    from openvino.frontend.pytorch import ModuleExtension, patch_model
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    class Projection(torch.nn.Module):
        def forward(self, x):
            return torch.sin(x)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = Projection()

        def forward(self, x):
            return self.proj(x)

    model = Model().eval()
    example = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    extensions = {Projection: ModuleExtension(Projection, "aten::sin")}
    try:
        decoder = TorchScriptPythonDecoder(
            model, example_input=(example,), module_extensions=extensions)
        nodes = []
        decoder.visit_subgraph(nodes.append)
        node = next(node for node in nodes if node.get_op_extension())
        assert isinstance(node.get_op_extension()[1], ModuleExtension)
        node.alias_db = Mock()
        assert not node.may_produce_alias(0, 0)
        node.alias_db.may_contain_alias.assert_not_called()
    finally:
        patch_model.unpatch_model(model, "_openvino_module_extension_patch_orig_forward")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_make_16bit_traceable_preserves_extension_dtypes(dtype):
    """__make_16bit_traceable exposes FP32 placeholders for ModuleExtension
    (Linear/Embedding) weights while keeping the real 16-bit tensor stashed,
    and up-casts params/buffers of non-extension modules to fp32.
    """
    from openvino.frontend.pytorch import patch_model

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale_shift_table = torch.nn.Parameter(torch.randn(2, 4))
            self.linear = torch.nn.Linear(4, 4)
            self.embedding = torch.nn.Embedding(8, 4)
            self.norm = torch.nn.LayerNorm(4)

    model = Block().to(dtype)

    assert all(p.dtype == dtype for p in model.parameters())

    orig_forward_name = "_openvino_module_extension_patch_orig_forward"
    try:
        patch_model.__make_16bit_traceable(model)

        # Linear/Embedding weights are consumed by ModuleExtension. Their
        # public .weight is replaced with an FP32 placeholder so that model
        # code reading weight.dtype during tracing sees FP32, while the real
        # 16-bit tensor is stashed for the convert callback to emit as the
        # graph constant. The placeholder must not allocate a full-size buffer.
        assert model.linear.weight.dtype == torch.float32
        assert model.embedding.weight.dtype == torch.float32
        assert model.linear.weight.shape == (4, 4)
        assert model.linear.weight.untyped_storage().nbytes() <= 4
        assert model.linear._openvino_orig_weight.dtype == dtype
        assert model.embedding._openvino_orig_weight.dtype == dtype

        # Param and non-extension module weights are up-cast to fp32.
        assert model.scale_shift_table.dtype == torch.float32
        assert model.norm.weight.dtype == torch.float32
    finally:
        patch_model.unpatch_model(model, orig_forward_name)

    # After unpatching, the real 16-bit weights are restored and the stash
    # attributes are removed, so the original model is usable again.
    assert model.linear.weight.dtype == dtype
    assert model.embedding.weight.dtype == dtype
    assert not hasattr(model.linear, "_openvino_orig_weight")
    assert not hasattr(model.embedding, "_openvino_orig_weight")


class _PackedExperts(torch.nn.Module):
    """Dense batched-MoE experts: packed weights are only transposed, sized and passed to torch.bmm."""

    def __init__(self, num_experts=4, hidden=8, intermediate=6):
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = torch.nn.Parameter(torch.empty(num_experts, 2 * intermediate, hidden))
        self.down_proj = torch.nn.Parameter(torch.empty(num_experts, hidden, intermediate))
        self.register_buffer("offset", torch.empty(hidden), persistent=False)

    def forward(self, x):
        x = x.repeat(self.gate_up_proj.size(0), 1).view(self.num_experts, -1, x.shape[-1])
        gate, up = torch.bmm(x, self.gate_up_proj.transpose(1, 2)).chunk(2, dim=-1)
        return torch.bmm(torch.nn.functional.silu(gate) * up, self.down_proj.transpose(1, 2)).sum(0) + self.offset


def _packed_experts(dtype, tmp_path=None):
    model = _PackedExperts()
    with torch.no_grad():
        model.gate_up_proj.copy_(torch.linspace(-0.5, 0.5, model.gate_up_proj.numel()).reshape(model.gate_up_proj.shape))
        model.down_proj.copy_(torch.linspace(-0.5, 0.5, model.down_proj.numel()).reshape(model.down_proj.shape))
    model.gate_up_proj.data = model.gate_up_proj.data.to(dtype)
    model.down_proj.data = model.down_proj.data.to(dtype)
    model.offset = torch.arange(8).to(dtype)
    return model.eval().requires_grad_(False)


def _packed_experts_reference(model, example):
    reference = _PackedExperts()
    reference.gate_up_proj.data = model.gate_up_proj.data.float()
    reference.down_proj.data = model.down_proj.data.float()
    reference.offset = model.offset.float()
    return reference(example).detach()


@pytest.mark.precommit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2])
def test_make_16bit_traceable_packed_experts_share_storage(tmp_path, dtype):
    from openvino import convert_model, compile_model
    from openvino.frontend.pytorch import patch_model

    torch.save({name: value.detach() for name, value in _packed_experts(dtype).state_dict().items()},
               tmp_path / "weights.pt")
    with torch.device("meta"):
        model = _PackedExperts()
    model.load_state_dict(torch.load(tmp_path / "weights.pt", mmap=True, weights_only=True), assign=True, strict=False)
    model.offset = torch.arange(8).to(dtype)
    model.eval().requires_grad_(False)
    originals = {"gate_up_proj": model.gate_up_proj, "down_proj": model.down_proj}
    example = torch.linspace(-0.5, 0.5, 16).reshape(2, 8)
    expected = _packed_experts_reference(model, example)

    try:
        patch_model.__make_16bit_traceable(model)
        for name, original in originals.items():
            placeholder = getattr(model, name)
            assert placeholder.dtype == torch.float32
            assert placeholder.untyped_storage().nbytes() <= 4
            assert placeholder._openvino_orig_tensor is original
        assert model.offset.dtype == torch.float32
        with torch.no_grad():
            converted = convert_model(model, example_input=(example,))
        for name, original in originals.items():
            constant = next(op for op in converted.get_ops() if op.get_type_name() == "Constant"
                            and list(op.get_shape()) == list(original.shape))
            assert constant.get_byte_size() == original.numel() * original.element_size()
            assert constant.get_data().__array_interface__["data"][0] == original.data_ptr()
        result = compile_model(converted, "CPU", default_cfg)(example.numpy())[0]
        np.testing.assert_allclose(result, expected.numpy(), atol=1e-5, rtol=1e-5)
    finally:
        patch_model.unpatch_model(model, "_openvino_module_extension_patch_orig_forward")
    for name, original in originals.items():
        assert getattr(model, name) is original
        assert not hasattr(model, "_openvino_orig_" + name)
    assert "offset" in model._buffers and "offset" not in model.state_dict()


@pytest.mark.precommit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_make_16bit_traceable_packed_experts_freeze(dtype):
    from openvino import convert_model, compile_model
    from openvino.frontend.pytorch import patch_model
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    class Loop(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.flag = True

        def forward(self, value):
            for _ in range(2):
                if self.flag:
                    return value * 1.0
            return value + 1

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _packed_experts(dtype)
            self.loop = torch.jit.script(Loop())

        def forward(self, value):
            return self.experts(self.loop(value))

    model = Model().eval()
    original = model.experts.gate_up_proj
    example = torch.linspace(-0.5, 0.5, 16).reshape(2, 8)
    expected = _packed_experts_reference(model.experts, example)
    try:
        patch_model.__make_16bit_traceable(model)
        traced = torch.jit.trace(model, example)
        assert "prim::Uninitialized" in str(traced.inlined_graph)
        decoder = TorchScriptPythonDecoder(model, example_input=(example,))
        converted = convert_model(decoder)
        result = compile_model(converted, "CPU", default_cfg)(example.numpy())[0]
        np.testing.assert_allclose(result, expected.numpy(), atol=1e-2, rtol=1e-2)
        assert model.experts.gate_up_proj.untyped_storage().nbytes() <= 4
    finally:
        patch_model.unpatch_model(model, "_openvino_module_extension_patch_orig_forward")
    assert model.experts.gate_up_proj is original


@pytest.mark.precommit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_make_16bit_traceable_scripted_experts_fall_back_to_fp32(dtype):
    from openvino.frontend.pytorch import patch_model

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 4
            self.gate_up_proj = torch.nn.Parameter(torch.ones(4, 4, 2, dtype=dtype), requires_grad=False)

        def forward(self, value):
            return value + self.gate_up_proj.sum()

    model = torch.nn.Sequential(torch.jit.script(Experts().eval()))
    try:
        patch_model.__make_16bit_traceable(model)
        parameter = model[0].gate_up_proj
        assert parameter.dtype == torch.float32
        assert parameter.untyped_storage().nbytes() == parameter.numel() * 4
    finally:
        patch_model.unpatch_model(model, "_openvino_module_extension_patch_orig_forward")


@pytest.mark.precommit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_make_16bit_traceable_casts_other_raw_weights(dtype):
    """Only packed expert weights get placeholders; other raw parameters are cast to FP32."""
    from openvino.frontend.pytorch import patch_model

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 4
            self.gate_up_proj = torch.nn.Parameter(torch.ones(4, 4, dtype=dtype), requires_grad=False)  # 2D
            self.other_proj = torch.nn.Parameter(torch.ones(4, 2, 2, dtype=dtype), requires_grad=False)  # not packed
            self.down_proj = torch.nn.Parameter(torch.ones(3, 2, 2, dtype=dtype), requires_grad=False)  # wrong experts

    model = Model()
    try:
        patch_model.__make_16bit_traceable(model)
        for name in ["gate_up_proj", "other_proj", "down_proj"]:
            parameter = getattr(model, name)
            assert parameter.dtype == torch.float32
            assert parameter.untyped_storage().nbytes() == parameter.numel() * 4
            assert not hasattr(model, "_openvino_orig_" + name)
    finally:
        patch_model.unpatch_model(model, "_openvino_module_extension_patch_orig_forward")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_make_16bit_traceable_no_16bit_activation_cast(dtype):
    """A submodule that casts activations to its Linear weight's dtype must not
    bake a 16-bit ``aten::to`` into the traced graph after __make_16bit_traceable.

    Before the FP32-placeholder fix, tracing read the 16-bit ``weight.dtype``
    and produced a Convert to fp16/bf16, forcing 16-bit activations at
    inference. With the fix, ``weight.dtype`` is FP32 during tracing, so no
    16-bit Convert appears and the weight constant keeps its 16-bit precision.
    """
    from openvino.frontend.pytorch import patch_model
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from openvino import convert_model, Type

    class DtypeSniffer(torch.nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.lin = lin

        def forward(self, x):
            # Common pattern (e.g. RMSNorm): cast activation to weight dtype.
            x = x.to(self.lin.weight.dtype)
            return self.lin(x)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 3, bias=True)
            self.sniff = DtypeSniffer(self.lin)

        def forward(self, x):
            return self.sniff(x)

    model = Model().to(dtype).eval()
    example = torch.randn(2, 4, dtype=torch.float32)

    ov_dtype = Type.f16 if dtype == torch.float16 else Type.bf16
    patch_model.__make_16bit_traceable(model)
    try:
        with torch.no_grad():
            decoder = TorchScriptPythonDecoder(
                model, example_input=(example,),
                module_extensions=patch_model._get_16bit_extensions()[0])
            converted_model = convert_model(decoder, example_input=(example,))
    finally:
        patch_model._unpatch_torch_functions()

    convert_dtypes = [op.get_element_type() for op in converted_model.get_ordered_ops()
                      if op.get_type_name() == "Convert"]
    # No activation should be downcast to the 16-bit type.
    assert ov_dtype not in convert_dtypes, \
        f"Unexpected Convert to {ov_dtype}: {convert_dtypes}"
    # The weight constant must still be stored in the original 16-bit precision.
    const_dtypes = [op.get_element_type() for op in converted_model.get_ordered_ops()
                    if op.get_type_name() == "Constant"]
    assert ov_dtype in const_dtypes, \
        f"Expected a {ov_dtype} weight constant, got {const_dtypes}"


@pytest.mark.precommit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("freeze", [False, True])
def test_make_16bit_traceable_direct_weight_access(dtype, freeze):
    """Weights of patched Linear/Embedding modules read directly by model code
    (e.g. the DeepSeek-OCR-2 MoE router ``F.linear(x, self.gate.weight)``) must be
    converted to the real values, not to the zero FP32 tracing placeholders."""
    from openvino import convert_model, compile_model
    from openvino.frontend.pytorch import patch_model

    class Loop(torch.nn.Module):
        def forward(self, value):
            for _ in range(2):
                return value * 1.0
            return value + 1

    class Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(8, 4, bias=False)
            self.queries = torch.nn.Embedding(3, 8)
            # Scripted loop leaves prim::Uninitialized in the trace, which forces freezing.
            self.loop = torch.jit.script(Loop()) if freeze else torch.nn.Identity()

        def forward(self, x):
            x = self.loop(x) + self.queries.weight.mean(0)
            logits = torch.nn.functional.linear(x.type(torch.float32), self.gate.weight.type(torch.float32))
            return logits.softmax(-1)

    model = Router().eval().requires_grad_(False)
    with torch.no_grad():
        model.gate.weight.copy_(torch.linspace(-2, 2, 32).reshape(4, 8))
        model.queries.weight.copy_(torch.linspace(-1, 1, 24).reshape(3, 8))
    example = torch.linspace(-1, 1, 16).reshape(2, 8)
    model = model.to(dtype)
    reference = Router().eval()
    reference.load_state_dict({name: value.float() for name, value in model.state_dict().items()})
    expected = reference(example).detach().numpy()

    original_weights = (model.gate.weight, model.queries.weight)
    try:
        patch_model.__make_16bit_traceable(model)
        if freeze:
            assert "prim::Uninitialized" in str(torch.jit.trace(model, example).inlined_graph)
        with torch.no_grad():
            converted = convert_model(model, example_input=(example,))
        result = compile_model(converted, "CPU", default_cfg)(example.numpy())[0]
    finally:
        patch_model.unpatch_model(model, "_openvino_module_extension_patch_orig_forward")
    np.testing.assert_allclose(result, expected, atol=1e-3, rtol=1e-3)
    assert model.gate.weight is original_weights[0]
    assert model.queries.weight is original_weights[1]


def test_dataclasses_to_dicts():
    import dataclasses
    from openvino.frontend.pytorch.patch_model import _dataclasses_to_dicts

    @dataclasses.dataclass
    class Inner:
        a: torch.Tensor
        b: torch.Tensor = None

    @dataclasses.dataclass
    class Outer:
        inner: Inner
        c: torch.Tensor = None

    t1, t2, t3 = torch.tensor(1), torch.tensor(2), torch.tensor(3)

    # Plain values and non-dataclass containers pass through unchanged
    assert _dataclasses_to_dicts(t1) is t1
    assert _dataclasses_to_dicts(None) is None
    assert _dataclasses_to_dicts(42) == 42

    # None fields are dropped, non-None fields become dict entries keyed by field name
    assert _dataclasses_to_dicts(Inner(a=t1, b=None)) == {"a": t1}
    assert _dataclasses_to_dicts(Inner(a=t1, b=t2)) == {"a": t1, "b": t2}

    # Nested dataclasses are converted recursively
    assert _dataclasses_to_dicts(Outer(inner=Inner(a=t1, b=t2), c=None)) == {"inner": {"a": t1, "b": t2}}

    # Dataclasses inside lists/tuples/dicts are converted, container type kept
    assert _dataclasses_to_dicts([Inner(a=t1, b=None)]) == [{"a": t1}]
    assert _dataclasses_to_dicts((Inner(a=t1, b=None),)) == ({"a": t1},)
    assert _dataclasses_to_dicts({"x": Inner(a=t1, b=t3)}) == {"x": {"a": t1, "b": t3}}


def test_dataclasses_to_dicts_leaves_supported_containers_alone():
    """Only bare dataclasses are rewritten.

    Container subclasses cannot always be rebuilt from a generator (namedtuple) or
    would be downcast (OrderedDict/defaultdict), and dataclasses that are also dict
    subclasses (transformers' ModelOutput) are already capturable as-is.
    """
    import collections
    import dataclasses
    from openvino.frontend.pytorch.patch_model import _dataclasses_to_dicts

    t1, t2 = torch.tensor(1), torch.tensor(2)

    point = collections.namedtuple("Point", ["x", "y"])(t1, t2)
    assert _dataclasses_to_dicts(point) is point

    ordered = collections.OrderedDict(a=t1)
    assert _dataclasses_to_dicts(ordered) is ordered

    default = collections.defaultdict(list, a=t1)
    assert _dataclasses_to_dicts(default) is default

    # A dataclass that is also a dict subclass, like transformers' ModelOutput.
    @dataclasses.dataclass
    class DictOutput(collections.OrderedDict):
        first: torch.Tensor = None

    dict_output = DictOutput(first=t1)
    assert _dataclasses_to_dicts(dict_output) is dict_output


def test_patched_dataclass_outputs():
    """patched_dataclass_outputs temporarily converts a bare @dataclass model
    output into a dict, and restores the original forward on exit."""
    import dataclasses
    from openvino.frontend.pytorch.patch_model import patched_dataclass_outputs

    @dataclasses.dataclass
    class Output:
        first: torch.Tensor
        second: torch.Tensor = None

    class Model(torch.nn.Module):
        def forward(self, x):
            return Output(first=x + 1, second=None)

    model = Model()
    orig_forward = model.forward
    x = torch.tensor([1.0, 2.0])

    with patched_dataclass_outputs(model):
        assert model.forward != orig_forward
        result = model(x)
        assert isinstance(result, dict) and list(result) == ["first"]
        assert torch.equal(result["first"], x + 1)

    # Original forward (and its dataclass output) is restored after exit.
    assert model.forward == orig_forward
    restored = model(x)
    assert dataclasses.is_dataclass(restored)
    assert torch.equal(restored.first, x + 1)
    assert restored.second is None


class TensorSubclass(torch.Tensor):
    pass


class ModelWithTensorDefault(torch.nn.Module):
    def forward(self, x, y=None, z: torch.Tensor = torch.zeros(2)):
        out = x * 10 + z
        if y is not None:
            out = out + y * 1000
        return out


class ModelWithCustomAnnotation(torch.nn.Module):
    def forward(self, x, y=None, z: TensorSubclass = None):
        out = x * 10 + z
        if y is not None:
            out = out + y * 1000
        return out


class ModelWithCustomUnionAnnotation(torch.nn.Module):
    def forward(self, x, y=None, z: Union[TensorSubclass, torch.Tensor] = None):
        out = x * 10 + z
        if y is not None:
            out = out + y * 1000
        return out


@pytest.mark.parametrize(
    "model_cls", [ModelWithTensorDefault, ModelWithCustomAnnotation, ModelWithCustomUnionAnnotation]
)
@pytest.mark.parametrize("as_dict", [True, False])
def test_example_input_binds_to_right_params_when_inputs_are_skipped(model_cls, as_dict):
    from openvino import convert_model, compile_model

    x = torch.ones(2)
    z = torch.full((2,), 5.0)
    example = {"x": x, "z": z} if as_dict else (x, None, z)
    ov_model = convert_model(model_cls(), example_input=example)

    res = compile_model(ov_model, "CPU")([x.numpy(), z.numpy()])[0]
    assert np.array_equal(res, model_cls()(x=x, z=z).numpy())


def test_dict_example_with_none_in_tuple_and_custom_annotation():
    from openvino import convert_model, compile_model

    class Model(torch.nn.Module):
        def forward(self, x, pair: TensorSubclass = None):
            first, second = pair
            return x * 10 + first + (0 if second is None else second * 1000)

    x = torch.ones(2)
    y = torch.full((2,), 5.0)
    ov_model = convert_model(Model(), example_input={"x": x, "pair": (y, None)})

    res = compile_model(ov_model, "CPU")([x.numpy(), y.numpy()])[0]
    assert np.array_equal(res, Model()(x, (y, None)).numpy())


def test_convert_model_with_dataclass_output():
    """End-to-end conversion of a model whose forward() returns a bare @dataclass.
    """
    import dataclasses
    import openvino as ov

    @dataclasses.dataclass
    class GuardOutput:
        first: torch.Tensor
        second: torch.Tensor
        unset: torch.Tensor = None

    class DataclassOutputModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((1, 4), 2.0))

        def forward(self, x):
            return GuardOutput(first=x + self.weight, second=x * 2)

    model = DataclassOutputModel().eval()
    example_input = torch.rand(1, 4)

    converted_model = ov.convert_model(model, example_input=example_input, dynamo=True)
    assert len(converted_model.outputs) == 2

    compiled_model = ov.compile_model(converted_model, "CPU", default_cfg)
    res = compiled_model((example_input.numpy(),))
    ref = model(example_input)
    np.testing.assert_allclose(res[0], ref.first.detach().numpy(), 1e-7, 0)
    np.testing.assert_allclose(res[1], ref.second.detach().numpy(), 1e-7, 0)

    # The patch is only active during capture; the model still returns its dataclass.
    assert dataclasses.is_dataclass(model(example_input))


@pytest.mark.parametrize("dynamo", [False, True])
def test_convert_model_with_namedtuple_output(dynamo):
    """A namedtuple output must survive conversion untouched by the dataclass patch."""
    import collections
    import openvino as ov

    point = collections.namedtuple("Point", ["x", "y"])

    class NamedTupleOutputModel(torch.nn.Module):
        def forward(self, x):
            return point(x + 1, x * 2)

    model = NamedTupleOutputModel().eval()
    example_input = torch.rand(1, 4)

    converted_model = ov.convert_model(model, example_input=example_input, dynamo=dynamo)
    assert len(converted_model.outputs) == 2

    compiled_model = ov.compile_model(converted_model, "CPU", default_cfg)
    res = compiled_model((example_input.numpy(),))
    ref = model(example_input)
    np.testing.assert_allclose(res[0], ref.x.numpy(), 1e-7, 0)
    np.testing.assert_allclose(res[1], ref.y.numpy(), 1e-7, 0)


def test_convert_model_with_pytree_output_without_key_paths():
    """An output type registered as a pytree node without flatten_with_keys_fn, like
    transformers' ModelOutput before transformers 5, is converted and named by its keys."""
    import collections
    import dataclasses
    import openvino as ov
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder
    from torch.utils import _pytree

    @dataclasses.dataclass
    class KeylessOutput(collections.OrderedDict):
        first: torch.Tensor = None
        second: torch.Tensor = None

        def __post_init__(self):
            for field in dataclasses.fields(self):
                if getattr(self, field.name) is not None:
                    self[field.name] = getattr(self, field.name)

    _pytree.register_pytree_node(
        KeylessOutput,
        lambda output: (list(output.values()), list(output.keys())),
        lambda values, keys: KeylessOutput(**dict(zip(keys, values))),
        serialized_type_name=f"{__name__}.KeylessOutput",
    )

    class KeylessOutputModel(torch.nn.Module):
        def forward(self, x):
            return KeylessOutput(first=x + 1, second=x * 2)

    model = KeylessOutputModel().eval()
    example_input = torch.rand(1, 4)
    nested_output = {
        "keyless": KeylessOutput(first=1, second=(2, 3)),
        "pair": [4, 5],
        "default": collections.defaultdict(list, {"a": 6, "b": 7}),
        "last": 8,
    }
    try:
        converted_model = ov.convert_model(model, example_input=example_input, dynamo=True)
        leaves, nested_spec = _pytree.tree_flatten(nested_output)
        nested_names = TorchFXPythonDecoder._output_names_from_spec(nested_spec)
    finally:
        _pytree._deregister_pytree_node(KeylessOutput)

    assert dict(zip(leaves, nested_names)) == {1: "first", 2: "", 3: "", 4: "", 5: "", 6: "a", 7: "b", 8: "last"}
    assert [output.get_any_name() for output in converted_model.outputs] == ["first", "second"]
    compiled_model = ov.compile_model(converted_model, "CPU", default_cfg)
    res = compiled_model((example_input.numpy(),))
    ref = model(example_input)
    np.testing.assert_allclose(res["first"], ref["first"].numpy(), 1e-7, 0)
    np.testing.assert_allclose(res["second"], ref["second"].numpy(), 1e-7, 0)


def verify_model(model, example_input, expected_ops):
    import numpy as np
    import openvino as ov
    # Convert and compile the model
    converted_model = ov.convert_model(model, example_input=(example_input,))
    assert converted_model, "Model conversion failed."
    compiled_model = ov.compile_model(converted_model, "CPU", default_cfg)
    assert compiled_model, "Model compilation failed."

    # Verify model operations
    actual_ops = [n.get_type_name() for n in converted_model.get_ordered_ops()]
    assert actual_ops == expected_ops, f"Expected {expected_ops}, but got {actual_ops}."

    # Test model execution
    test_input = example_input.numpy(force=True)
    res = compiled_model((test_input,))
    ref = model(torch.from_numpy(test_input))
    rtol, atol = 1e-7, 0
    if platform.machine() in ('arm', 'armv7l', 'aarch64', 'arm64', 'ARM64'):
        rtol, atol = 0.1, 0.001
    if isinstance(ref, tuple):
        for i, ref_part in enumerate(ref):
            np.testing.assert_allclose(res[i], ref_part.numpy(), rtol, atol)
    else:
        np.testing.assert_allclose(res[0], ref.numpy(), rtol, atol)


def test_inlined_extension():
    from openvino.frontend.pytorch import inlined_extension
    rng = np.random.default_rng(42)

    @inlined_extension
    def numpy_cos(x):
        return torch.from_numpy(np.cos(x.numpy(force=True)))

    class ModelWithModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.relu_module = torch.nn.ReLU()

        def forward(self, x):
            x = x.to(torch.float32)
            return numpy_cos(x) + self.relu_module(x)

    model = ModelWithModule()
    example = torch.from_numpy(rng.random([100], dtype=np.float32))
    expected_ops = ["Parameter", "InlinedCustomOp", "Relu", "Add", "Result"]
    verify_model(model, example, expected_ops)


def test_multiple_inlined_extension():
    from openvino.frontend.pytorch import inlined_extension
    rng = np.random.default_rng(42)

    @inlined_extension
    def numpy_roll(x):
        return torch.from_numpy(np.roll(x.numpy(force=True), 10, 0))

    @inlined_extension
    def numpy_cos(x):
        return torch.from_numpy(np.cos(x.numpy(force=True)))

    class ModelWithModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.relu_module = torch.nn.ReLU()

        def forward(self, x):
            x = x.to(torch.float32)
            x = numpy_roll(x) + self.relu_module(x)
            x = numpy_cos(x) + self.relu_module(x)
            return numpy_roll(x) + self.relu_module(x)

    model = ModelWithModule()
    example = torch.from_numpy(rng.random([100], dtype=np.float32))
    expected_ops = ["Parameter", "InlinedCustomOp", "Relu", "Add", "InlinedCustomOp", "Relu", "Add", "InlinedCustomOp", "Relu", "Add", "Result"]
    verify_model(model, example, expected_ops)


def test_inlined_extension_multiple_outputs():
    from openvino.frontend.pytorch import inlined_extension
    rng = np.random.default_rng(42)

    @inlined_extension
    def numpy_split(x):
        np_array = x.numpy(force=True)
        midpoint = np_array.shape[0] // 2
        part1 = np_array[:midpoint]
        part2 = np_array[midpoint:]
        return torch.from_numpy(part1), torch.from_numpy(part2)

    class ModelWithMultipleOutputs(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.relu_module = torch.nn.ReLU()

        def forward(self, x):
            x = x.to(torch.float32)
            part1, part2 = numpy_split(x)
            return self.relu_module(part1), self.relu_module(part2)

    model = ModelWithMultipleOutputs()
    example = torch.from_numpy(rng.random([100], dtype=np.float32))
    expected_ops = ["Parameter", "InlinedCustomOp", "Relu", "Result", "Relu", "Result"]
    verify_model(model, example, expected_ops)


def test_inlined_extension_with_torch_model():
    from openvino.frontend.pytorch import inlined_extension
    rng = np.random.default_rng(42)

    # Define a simple PyTorch model
    class SimpleTorchModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(100, 100)

        def forward(self, x):
            return self.linear(x)

    # Instantiate the model
    simple_model = SimpleTorchModel()

    @inlined_extension
    def model_based_extension(x):
        return simple_model(x)

    class ModelWithInlinedTorchModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.relu_module = torch.nn.ReLU()

        def forward(self, x):
            x = x.to(torch.float32)
            return model_based_extension(x) + self.relu_module(x)

    model = ModelWithInlinedTorchModel()
    example = torch.from_numpy(rng.random([100], dtype=np.float32))
    expected_ops = ["Parameter", "InlinedCustomOp", "Relu", "Add", "Result"]
    verify_model(model, example, expected_ops)


def test_pytorch_telemetry():
    from openvino.frontend import TelemetryExtension
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    class MockTelemetry:
        def __init__(self, stat):
            self.stat = stat

        def send_event(self, *arg, **kwargs):
            self.stat["send_event"] += 1

        def send_error(self, *arg, **kwargs):
            self.stat["send_error"] += 1

        def send_stack_trace(self, *arg, **kwargs):
            self.stat["send_stack_trace"] += 1

    def add_ext(front_end, stat):
        tel = MockTelemetry(stat)
        front_end.add_extension(TelemetryExtension("mock",
                                                   tel.send_event,
                                                   tel.send_error,
                                                   tel.send_stack_trace))

    tel_stat = {"send_event": 0, "send_error": 0, "send_stack_trace": 0}
    # Ensure that MockTelemetry object is alive and can receive events (due to callbacks hold the object)
    model = get_scripted_model(aten_relu())
    decoder = TorchScriptPythonDecoder(model)
    fe_manager = FrontEndManager()
    fe = fe_manager.load_by_framework("pytorch")
    add_ext(fe, tel_stat)
    im = fe.load(decoder)
    fe.convert(im)
    assert tel_stat["send_event"] == 2
    assert tel_stat["send_error"] == 0
    assert tel_stat["send_stack_trace"] == 0


class ShareWeghtsConvAndShareLinearModel(torch.nn.Module):
    INPUT_SIZE = [1, 1, 4, 4]

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 1, 1)
        self.linear = torch.nn.Linear(4, 4)
        self.linear.weight.data = torch.randn((4, 4), dtype=torch.float32)
        self.linear.bias.data = torch.randn((1, 4), dtype=torch.float32)

    def forward(self, x):
        for _ in range(2):
            x = self.conv(x)
            x = self.linear(x)
        return x


def test_shared_consts_reused():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model = ShareWeghtsConvAndShareLinearModel()
    decoder = TorchScriptPythonDecoder(
        model, example_input=(torch.rand(model.INPUT_SIZE),))
    fe_manager = FrontEndManager()
    fe = fe_manager.load_by_framework("pytorch")
    im = fe.load(decoder)
    om = fe.convert(im)
    const_names = ["self.conv.weight",
                   "self.linear.weight", "self.linear.bias"]
    # self.conv.bias is not reused because of ConstantFolding
    for n in om.get_ops():
        if "Constant" in n.get_type_name():
            for name in n.output(0).names:
                if name in const_names:
                    const_names.remove(name)
                    assert len(n.output(0).get_target_inputs()
                               ) == 2, f"Constant {n} is not reused"
    assert len(
        const_names) == 0, f"Not all constants were found: {const_names}"


@pytest.mark.precommit
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2])
def test_constant_of_a_non_contiguous_tensor_keeps_its_data(dtype):
    from openvino.frontend.pytorch.utils import torch_tensor_to_ov_const

    tensor = torch.arange(1, 65, dtype=torch.float32).reshape(8, 8).to(dtype).t()
    expected = tensor.contiguous().view(torch.uint8).numpy().tobytes()
    constant = torch_tensor_to_ov_const(tensor)
    # Reuse the memory that the contiguous copy of `tensor` held during the conversion.
    overwrites = [torch.zeros(8, 8, dtype=dtype) for _ in range(16)]

    assert constant.get_data().tobytes() == expected
    del overwrites


@pytest.mark.parametrize(
    ("l_type", "r_type"),
    itertools.product(
        [
            float,
            int,
            torch.bool,
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.bfloat16,
            torch.float16,
            torch.float32,
            torch.float64,
        ],
        repeat=2,
    ),
)
@pytest.mark.parametrize("l_scalar", [True, False])
@pytest.mark.parametrize("r_scalar", [True, False])
def test_pytorch_types_promotion(l_type, r_type, l_scalar, r_scalar):
    from openvino.frontend.pytorch.ts_decoder import (TorchScriptPythonDecoder,
                                                      pt_to_ov_type_map)

    class aten_add_t_t(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor):
            return x + y

    class aten_add_int_int(torch.nn.Module):
        def forward(self, x: int, y: int):
            return x + y

    class aten_add_float_float(torch.nn.Module):
        def forward(self, x: float, y: float):
            return x + y

    class aten_add_int_float(torch.nn.Module):
        def forward(self, x: int, y: float):
            return x + y

    class aten_add_float_int(torch.nn.Module):
        def forward(self, x: float, y: int):
            return x + y

    class aten_add_t_int(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: int):
            return x + y

    class aten_add_int_t(torch.nn.Module):
        def forward(self, x: int, y: torch.Tensor):
            return x + y

    class aten_add_t_float(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: float):
            return x + y

    class aten_add_float_t(torch.nn.Module):
        def forward(self, x: float, y: torch.Tensor):
            return x + y

    l_t = "t"
    r_t = "t"

    if isinstance(l_type, type):
        ov_lhs = ops.parameter(PartialShape(
            []), pt_to_ov_type_map.get(l_type.__name__))
        pt_lhs = l_type(5)
        l_t = l_type.__name__
    elif l_scalar:
        ov_lhs = ops.parameter(PartialShape(
            []), pt_to_ov_type_map.get(str(l_type)))
        pt_lhs = torch.tensor(1, dtype=l_type)
    else:
        ov_lhs = ops.parameter(PartialShape(
            [2, 2]), pt_to_ov_type_map.get(str(l_type)))
        pt_lhs = torch.rand([2, 2]).to(dtype=l_type)

    if isinstance(r_type, type):
        ov_rhs = ops.parameter(PartialShape(
            []), pt_to_ov_type_map.get(r_type.__name__))
        pt_rhs = r_type(5)
        r_t = r_type.__name__
    elif r_scalar:
        ov_rhs = ops.parameter(PartialShape(
            []), pt_to_ov_type_map.get(str(r_type)))
        pt_rhs = torch.tensor(1, dtype=r_type)
    else:
        ov_rhs = ops.parameter(PartialShape(
            [2, 2]), pt_to_ov_type_map.get(str(r_type)))
        pt_rhs = torch.rand([2, 2]).to(dtype=r_type)
    model = get_scripted_model(locals().get(f"aten_add_{l_t}_{r_t}")())
    decoder = TorchScriptPythonDecoder(model)
    fe_manager = FrontEndManager()
    fe = fe_manager.load_by_framework("pytorch")
    im = fe.load(decoder)
    lhs_place = im.get_place_by_tensor_name("x.1")
    rhs_place = im.get_place_by_tensor_name("y.1")
    im.set_element_type(lhs_place, ov_lhs.get_output_element_type(0))
    im.set_element_type(rhs_place, ov_rhs.get_output_element_type(0))
    im.set_partial_shape(lhs_place, ov_lhs.get_output_partial_shape(0))
    im.set_partial_shape(rhs_place, ov_rhs.get_output_partial_shape(0))
    om = fe.convert(im)
    pt_out = model(pt_lhs, pt_rhs)
    if isinstance(pt_out, (float, int, bool)):
        pt_out_type = type(pt_out).__name__
        pt_out_shape = []
    else:
        pt_out_type = pt_out.dtype
        pt_out_shape = pt_out.size()
    pt_out_type = pt_to_ov_type_map.get(str(pt_out_type))
    ov_out_type = om.get_output_element_type(0)
    assert pt_out_type == ov_out_type
    print(f"{pt_out_type} == {ov_out_type}")
    assert PartialShape(pt_out_shape) == om.get_output_partial_shape(0)


class ModelTest1(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pool = torch.nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return {"x1": self.pool(x), "x2": x * 5}


def test_output_dict_names():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model = ModelTest1()
    decoder = TorchScriptPythonDecoder(
        model, example_input=(torch.randn(1, 3, 224, 224),))
    fe_manager = FrontEndManager()
    fe = fe_manager.load_by_framework("pytorch")
    im = fe.load(decoder)
    om = fe.convert(im)
    assert om.outputs[0].any_name == "x1" and om.outputs[1].any_name == "x2", "Output dict names are not expected"


class ModelTest2(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pool = torch.nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.pool(x), x * 5


def test_output_tuple_names():
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model = ModelTest2()
    decoder = TorchScriptPythonDecoder(
        model, example_input=(torch.randn(1, 3, 224, 224),))
    fe_manager = FrontEndManager()
    fe = fe_manager.load_by_framework("pytorch")
    im = fe.load(decoder)
    om = fe.convert(im)
    assert len(om.outputs[0].names) == 0 and len(
        om.outputs[1].names) == 0, "Output tuple names must be empty"


def test_patched_16bit_model_converts():
    from openvino.frontend.pytorch import patch_model
    from openvino import convert_model, compile_model
    import copy
    import inspect
    from transformers.pytorch_utils import Conv1D

    class ModelWithLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()

            self.branch1 = torch.nn.Sequential(
                torch.nn.Embedding(10, 64),
                torch.nn.Linear(64, 32),
                torch.nn.ReLU()
            )
            self.branch2 = torch.nn.Sequential(
                Conv1D(256, 128),
                torch.nn.Linear(256, 64), torch.nn.ReLU()
            )
            self.buffer = torch.ones(32)

        def forward(self, x1, x2):
            out1 = self.branch1(x1)
            out2 = self.branch2(x2)
            return (out1 + self.buffer, out2)

    example = (torch.randint(0, 10, [32, 64]), torch.randn(32, 128))
    model_ref = ModelWithLinear()
    with torch.no_grad():
        res_ref = model_ref(*example)
    model_fp16 = copy.deepcopy(model_ref).half()

    patch_model.__make_16bit_traceable(model_fp16)
    try:
        # verify torch.nn.Linear signature after patching
        signature = inspect.signature(model_ref.branch1[0].forward).parameters
        assert ["input"] == list(signature)
        # the approach with patching only works for node with no grad
        with torch.no_grad():
            converted_model = convert_model(model_fp16, example_input=example)
        assert converted_model
        cm_fp16 = compile_model(converted_model, "CPU", default_cfg)
        res_fp16 = cm_fp16([x.numpy() for x in example])
        np.testing.assert_allclose(res_fp16[0], res_ref[0].numpy(), atol=1e-2)
        np.testing.assert_allclose(res_fp16[1], res_ref[1].numpy(), atol=1e-2)
    finally:
        patch_model._unpatch_torch_functions()

    model_bf16 = copy.deepcopy(model_ref).bfloat16()
    patch_model.__make_16bit_traceable(model_bf16)
    try:
        # the approach with patching only works for node with no grad
        with torch.no_grad():
            converted_model = convert_model(model_bf16, example_input=example)
        assert converted_model
        cm_bf16 = compile_model(converted_model, "CPU", default_cfg)
        res_bf16 = cm_bf16([x.numpy() for x in example])
        np.testing.assert_allclose(res_bf16[0], res_ref[0].numpy(), atol=1e-2)
        np.testing.assert_allclose(res_bf16[1], res_ref[1].numpy(), atol=1e-2)
    finally:
        patch_model._unpatch_torch_functions()


def test_patched_16bit_model_with_convert():
    from openvino.frontend.pytorch import patch_model
    from openvino import convert_model, Type

    class ModelWithLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = torch.nn.Linear(32, 64, dtype=torch.float16)
            self.l2 = torch.nn.Linear(64, 32, dtype=torch.float16)

        def forward(self, x):
            x = self.l1(x)
            x = x.to(self.l1.weight.dtype)
            x = self.l2(x)
            return x

    example = (torch.randint(0, 10, [16, 32]),)
    model = ModelWithLinear()
    patch_model.__make_16bit_traceable(model)
    try:
        with torch.no_grad():
            converted_model = convert_model(model, example_input=example)
        assert converted_model
        mm_num = 0
        for node in converted_model.get_ordered_ops():
            if node.get_type_name() == "MatMul":
                mm_num += 1
                # verify all matmuls are executed in fp32
                assert node.get_input_element_type(0) == Type.f32
                assert node.get_input_element_type(1) == Type.f32
                assert node.get_output_element_type(0) == Type.f32
        assert mm_num == 2
    finally:
        patch_model._unpatch_torch_functions()


def test_patched_8bit_model_converts_e4m3fn():
    from openvino.frontend.pytorch import patch_model
    from openvino import convert_model, compile_model
    from transformers.pytorch_utils import Conv1D

    class ModelWithLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()

            self.branch1 = torch.nn.Sequential(
                torch.nn.Embedding(10, 64),
                torch.nn.Linear(64, 32),
                torch.nn.ReLU()
            )
            self.branch2 = torch.nn.Sequential(
                Conv1D(256, 128),
                torch.nn.Linear(256, 64), torch.nn.ReLU()
            )
            self.buffer = torch.ones(32)

        def forward(self, x1, x2):
            out1 = self.branch1(x1)
            out2 = self.branch2(x2)
            return (out1 + self.buffer, out2)

    example = (torch.randint(0, 10, [32, 64]), torch.randn(32, 128))

    model_ref = ModelWithLinear().to(torch.float8_e4m3fn).float()
    with torch.no_grad():
        res_ref = model_ref(*example)
    model_f8_e4m3 = model_ref.to(torch.float8_e4m3fn)
    patch_model.__make_16bit_traceable(model_f8_e4m3)
    try:
        # the approach with patching only works for node with no grad
        with torch.no_grad():
            converted_model = convert_model(model_f8_e4m3, example_input=example)
        assert converted_model
        cm_f8_e4m3 = compile_model(converted_model, "CPU", default_cfg)
        res_f8_e4m3 = cm_f8_e4m3([x.numpy() for x in example])
        np.testing.assert_allclose(res_f8_e4m3[0], res_ref[0].numpy(), atol=1e-2)
        np.testing.assert_allclose(res_f8_e4m3[1], res_ref[1].numpy(), atol=1e-2)
    finally:
        patch_model._unpatch_torch_functions()


@pytest.mark.skipif(
    platform.system() == "Darwin" and platform.machine() in ['arm', 'armv7l', 'aarch64', 'arm64', 'ARM64'],
    reason="PyTorch float8_e5m2 cleanup deadlock on macOS ARM64. Ticket: 172658"
)
def test_patched_8bit_model_converts_e5m2():
    from openvino.frontend.pytorch import patch_model
    from openvino import convert_model, compile_model
    from transformers.pytorch_utils import Conv1D

    class ModelWithLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()

            self.branch1 = torch.nn.Sequential(
                torch.nn.Embedding(10, 64),
                torch.nn.Linear(64, 32),
                torch.nn.ReLU()
            )
            self.branch2 = torch.nn.Sequential(
                Conv1D(256, 128),
                torch.nn.Linear(256, 64), torch.nn.ReLU()
            )
            self.buffer = torch.ones(32)

        def forward(self, x1, x2):
            out1 = self.branch1(x1)
            out2 = self.branch2(x2)
            return (out1 + self.buffer, out2)

    example = (torch.randint(0, 10, [32, 64]), torch.randn(32, 128))

    model_ref = ModelWithLinear().to(torch.float8_e5m2).float()
    with torch.no_grad():
        res_ref = model_ref(*example)
    model_f8_e5m2 = model_ref.to(torch.float8_e5m2)
    patch_model.__make_16bit_traceable(model_f8_e5m2)
    try:
        # the approach with patching only works for node with no grad
        with torch.no_grad():
            converted_model = convert_model(model_f8_e5m2, example_input=example)
        assert converted_model
        cm_f8_e5m2 = compile_model(converted_model, "CPU", default_cfg)
        res_f8_e5m2 = cm_f8_e5m2([x.numpy() for x in example])
        np.testing.assert_allclose(res_f8_e5m2[0], res_ref[0].numpy(), atol=1e-2)
        np.testing.assert_allclose(res_f8_e5m2[1], res_ref[1].numpy(), atol=1e-2)
    finally:
        patch_model._unpatch_torch_functions()


def test_patched_16bit_model_with_bmm():
    from openvino.frontend.pytorch import patch_model
    from openvino import convert_model, compile_model
    import copy

    rng = torch.Generator().manual_seed(42)

    class MoEStyleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.expert_weights = torch.nn.Parameter(
                torch.randint(-4, 5, (4, 32, 64), generator=rng).float() * 0.25)
            self.linear = torch.nn.Linear(64, 32, bias=False)
            self.linear.weight.data = torch.randint(-4, 5, (32, 64), generator=rng).float() * 0.25

        def forward(self, x):
            batch, seq, _ = x.shape
            x_expanded = x.reshape(1, batch * seq, -1).expand(4, -1, -1)
            expert_out = torch.bmm(x_expanded, self.expert_weights)
            out = expert_out.mean(dim=0).reshape(batch, seq, -1)
            return self.linear(out)

    example = (torch.randint(-4, 5, (2, 8, 32), generator=rng).float() * 0.25,)
    model_ref = MoEStyleModel()
    with torch.no_grad():
        res_ref = model_ref(*example)

    try:
        model_bf16 = copy.deepcopy(model_ref).bfloat16()
        patch_model.__make_16bit_traceable(model_bf16)
        with torch.no_grad():
            converted_model = convert_model(model_bf16, example_input=example)
        assert converted_model
        cm_bf16 = compile_model(converted_model, "CPU")
        res_bf16 = cm_bf16([x.numpy() for x in example])
        np.testing.assert_allclose(res_bf16[0], res_ref.numpy(), atol=1e-2)

        model_fp16 = copy.deepcopy(model_ref).half()
        patch_model.__make_16bit_traceable(model_fp16)
        with torch.no_grad():
            converted_model = convert_model(model_fp16, example_input=example)
        assert converted_model
        cm_fp16 = compile_model(converted_model, "CPU")
        res_fp16 = cm_fp16([x.numpy() for x in example])
        np.testing.assert_allclose(res_fp16[0], res_ref.numpy(), atol=1e-2)
    finally:
        patch_model._unpatch_torch_functions()


@pytest.mark.skipif(sys.platform.lower().startswith("win"), reason="CVS-174725")
def test_patched_bitnet_model_converts():
    from openvino import convert_model, compile_model
    from transformers.integrations.bitnet import AutoBitLinear, pack_weights
    from transformers import PretrainedConfig, BitNetQuantConfig

    rng = torch.Generator().manual_seed(42)

    class TestModel(torch.nn.Module):
        def __init__(self, size):
            super().__init__()
            self.config = PretrainedConfig(quantization_config=BitNetQuantConfig(linear_class="autobitlinear"))
            self.linear = AutoBitLinear(size[0], size[1], bias=True, use_rms_norm=True)
            w = torch.randint(-1, 2, (size[1], size[0]), dtype=torch.float32, generator=rng)
            self.linear.weight = torch.nn.Parameter(w)
            self.linear.original_weight = pack_weights(self.linear.weight.data.clone())

        def forward(self, x):
            return self.linear(x)

    size = (32, 64)
    x = torch.randn(1, size[0], generator=rng)
    model = TestModel(size)
    with torch.no_grad():
        res_ref = model(x)

    with torch.no_grad():
        converted_model = convert_model(model, example_input=(torch.randn(1, size[0], generator=rng),))
    assert converted_model
    cm = compile_model(converted_model, "CPU", default_cfg)
    res = cm([x.numpy()])
    rtol, atol = 1e-4, 1e-4
    if platform.machine() in ('arm', 'armv7l', 'aarch64', 'arm64', 'ARM64'):
        rtol, atol = 0.5, 0.1
    np.testing.assert_allclose(res[0], res_ref.numpy(), rtol=rtol, atol=atol)


class InlinedInputsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self):
        return torch.arange(2048)


def test_inlined_inputs():
    model = InlinedInputsModel()
    model.eval()
    model = orig_compile(model, backend="openvino", options={"testing": 1})
    model()


# --- dynamo (torch.export) tests ---

def _torch_version_at_least(version_str):
    from packaging.version import parse
    return parse(torch.__version__).release >= parse(version_str).release


@pytest.mark.skipif(not _torch_version_at_least("2.6"),
                    reason="Dim.AUTO requires PyTorch >= 2.6")
class TestBuildDynamicShapes:
    """Unit tests for _build_dynamic_shapes covering many input combinations."""

    @staticmethod
    def _make_spec(shape):
        """Create an _InputCutInfo with the given PartialShape."""
        from openvino.tools.ovc.cli_parser import _InputCutInfo
        return _InputCutInfo(name=None, shape=PartialShape(shape))

    # ── input_specs=None → always None ──────────────────────────────

    def test_no_specs_returns_none_single_input(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        example_input = (torch.randn(2, 3),)
        result = _build_dynamic_shapes(example_input)
        assert result is None

    def test_no_specs_returns_none_multi_input(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        example_input = (torch.randn(4,), torch.randn(4,))
        result = _build_dynamic_shapes(example_input)
        assert result is None

    def test_no_specs_returns_none_dict_input(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        example_input = {"x": torch.randn(2, 3), "y": torch.randn(2, 3)}
        result = _build_dynamic_shapes(example_input)
        assert result is None

    def test_no_specs_returns_none_single_tensor(self):
        """Bare tensor (not wrapped in tuple) with no specs."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        example_input = torch.randn(2, 3, 4)
        result = _build_dynamic_shapes(example_input)
        assert result is None

    # ── All dims dynamic (-1) ───────────────────────────────────────

    def test_all_dims_dynamic_1d(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(5),)
        inp = [self._make_spec([-1])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert isinstance(result, tuple)
        assert result[0] == {0: Dim.AUTO}

    def test_all_dims_dynamic_2d(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(2, 3),)
        inp = [self._make_spec([-1, -1])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO, 1: Dim.AUTO}

    def test_all_dims_dynamic_4d(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(1, 3, 224, 224),)
        inp = [self._make_spec([-1, -1, -1, -1])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO, 1: Dim.AUTO, 2: Dim.AUTO, 3: Dim.AUTO}

    # ── Only batch dynamic ──────────────────────────────────────────

    def test_batch_only_dynamic_4d(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(2, 3, 32, 32),)
        inp = [self._make_spec([-1, 3, 32, 32])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO}

    def test_batch_only_dynamic_3d(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(4, 10, 512),)
        inp = [self._make_spec([-1, 10, 512])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO}

    # ── Mixed dynamic / static dims ─────────────────────────────────

    def test_batch_and_seqlen_dynamic(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(1, 128, 768),)
        inp = [self._make_spec([-1, -1, 768])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO, 1: Dim.AUTO}

    def test_only_spatial_dynamic(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(1, 3, 64, 64),)
        inp = [self._make_spec([1, 3, -1, -1])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {2: Dim.AUTO, 3: Dim.AUTO}

    def test_only_middle_dim_dynamic(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(4, 10, 16),)
        inp = [self._make_spec([4, -1, 16])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {1: Dim.AUTO}

    # ── All static dims → None per input ────────────────────────────

    def test_all_static_returns_none_for_input(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        example_input = (torch.randn(2, 3, 4),)
        inp = [self._make_spec([2, 3, 4])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result is not None  # tuple is returned (not None), but element is None
        assert result[0] is None

    # ── Multiple inputs ─────────────────────────────────────────────

    def test_two_inputs_both_dynamic(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(2, 8), torch.randn(2, 8))
        inp = [self._make_spec([-1, 8]), self._make_spec([-1, 8])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO}
        assert result[1] == {0: Dim.AUTO}

    def test_two_inputs_one_dynamic_one_static(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(2, 3, 32, 32), torch.randn(2, 10))
        inp = [self._make_spec([-1, 3, 32, 32]), self._make_spec([2, 10])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO}
        assert result[1] is None

    def test_three_inputs_mixed(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(1, 128, 64), torch.randn(1, 128, 64), torch.randn(1, 128, 64))
        inp = [self._make_spec([-1, -1, 64])] * 3
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        for i in range(3):
            assert result[i] == {0: Dim.AUTO, 1: Dim.AUTO}

    # ── Dict inputs ─────────────────────────────────────────────────

    def test_dict_input_single_dynamic(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = {"x": torch.randn(4, 16), "y": torch.randn(4, 16)}
        inp = [self._make_spec([-1, 16]), self._make_spec([-1, 16])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result["x"] == {0: Dim.AUTO}
        assert result["y"] == {0: Dim.AUTO}

    def test_dict_input_mixed_shapes(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = {"image": torch.randn(1, 3, 64, 64), "mask": torch.randn(1, 1, 64, 64)}
        inp = [self._make_spec([-1, 3, -1, -1]), self._make_spec([-1, 1, -1, -1])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result["image"] == {0: Dim.AUTO, 2: Dim.AUTO, 3: Dim.AUTO}
        assert result["mask"] == {0: Dim.AUTO, 2: Dim.AUTO, 3: Dim.AUTO}

    def test_dict_input_all_static(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        example_input = {"a": torch.randn(2, 3), "b": torch.randn(2, 3)}
        inp = [self._make_spec([2, 3]), self._make_spec([2, 3])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result["a"] is None
        assert result["b"] is None

    # ── List inputs (auto-converted to tuple) ───────────────────────

    def test_list_input(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = [torch.randn(3, 5)]
        inp = [self._make_spec([-1, 5])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO}

    # ── Bare single tensor input ────────────────────────────────────

    def test_bare_tensor_input(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = torch.randn(2, 10)
        inp = [self._make_spec([-1, 10])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO}

    # ── Scalar tensor → None ────────────────────────────────────────

    def test_scalar_tensor_returns_none(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        example_input = (torch.tensor(3.14),)
        inp = [self._make_spec([])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] is None

    # ── Spec with None shape ────────────────────────────────────────

    def test_spec_with_none_shape(self):
        """Spec that has shape=None should not produce dynamic dims."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from openvino.tools.ovc.cli_parser import _InputCutInfo
        example_input = (torch.randn(2, 3),)
        inp = [_InputCutInfo(name=None, shape=None)]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] is None

    # ── More specs than inputs (extra specs ignored) ────────────────

    def test_extra_specs_ignored(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(2, 4),)
        inp = [self._make_spec([-1, 4]), self._make_spec([-1, 8])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO}

    # ── Fewer specs than inputs (missing specs → None) ──────────────

    def test_fewer_specs_than_inputs(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(2, 4), torch.randn(2, 4))
        inp = [self._make_spec([-1, 4])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO}
        assert result[1] is None  # no spec → static

    # ── High-dimensional tensors ────────────────────────────────────

    def test_5d_tensor(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(2, 3, 16, 224, 224),)
        inp = [self._make_spec([-1, 3, -1, 224, 224])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO, 2: Dim.AUTO}

    def test_6d_tensor_all_dynamic(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(1, 2, 3, 4, 5, 6),)
        inp = [self._make_spec([-1, -1, -1, -1, -1, -1])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO, 1: Dim.AUTO, 2: Dim.AUTO,
                              3: Dim.AUTO, 4: Dim.AUTO, 5: Dim.AUTO}

    # ── Multiple inputs with different ranks ────────────────────────

    def test_inputs_different_ranks(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(8), torch.randn(4, 8), torch.randn(2, 4, 8))
        inp = [self._make_spec([-1]), self._make_spec([-1, -1]), self._make_spec([-1, -1, -1])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO}
        assert result[1] == {0: Dim.AUTO, 1: Dim.AUTO}
        assert result[2] == {0: Dim.AUTO, 1: Dim.AUTO, 2: Dim.AUTO}

    # ── Spec shape shorter than tensor rank (extra dims stay static)

    def test_spec_shorter_than_tensor(self):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from openvino.tools.ovc.error import Error
        example_input = (torch.randn(2, 3, 32, 32),)
        inp = [self._make_spec([-1, 3])]
        with pytest.raises(Error, match="incompatible with example_input shape"):
            _build_dynamic_shapes(example_input, input_specs=inp)

    # ── Dimension constraints (min/max bounds) ──────────────────────

    def test_constrained_batch_dim(self):
        """Dimension(1, 10) → Dim with min=1, max=10."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from openvino import Dimension
        from torch.export import Dim
        example_input = (torch.randn(2, 3, 32, 32),)
        inp = [self._make_spec([Dimension(1, 10), 3, 32, 32])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        d = result[0][0]
        assert d is not Dim.AUTO
        assert d.min == 1
        assert d.max == 10

    def test_constrained_lower_bound_only(self):
        """Dimension(1, -1) → Dim with min=1, unbounded max."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from openvino import Dimension
        from torch.export import Dim
        example_input = (torch.randn(4, 16),)
        inp = [self._make_spec([Dimension(1, -1), 16])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        d = result[0][0]
        assert d is not Dim.AUTO
        assert d.min == 1

    def test_constrained_upper_bound_only(self):
        """Dimension(0, 100) → Dim with max=100."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from openvino import Dimension
        from torch.export import Dim
        example_input = (torch.randn(4, 16),)
        inp = [self._make_spec([Dimension(0, 100), 16])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        d = result[0][0]
        assert d is not Dim.AUTO
        assert d.max == 100

    def test_constrained_mixed_with_fully_dynamic(self):
        """Mix constrained dims, fully dynamic dims, and static dims."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from openvino import Dimension
        from torch.export import Dim
        example_input = (torch.randn(1, 3, 64, 64),)
        inp = [self._make_spec([Dimension(1, 8), 3, -1, -1])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        # dim 0: constrained
        assert result[0][0] is not Dim.AUTO
        assert result[0][0].min == 1
        assert result[0][0].max == 8
        # dims 2,3: fully dynamic
        assert result[0][2] is Dim.AUTO
        assert result[0][3] is Dim.AUTO
        # dim 1 (static 3) not present
        assert 1 not in result[0]

    def test_constrained_all_dims(self):
        """All dims have constraints."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from openvino import Dimension
        example_input = (torch.randn(2, 8),)
        inp = [self._make_spec([Dimension(1, 4), Dimension(4, 16)])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0][0].min == 1
        assert result[0][0].max == 4
        assert result[0][1].min == 4
        assert result[0][1].max == 16

    def test_constrained_multiple_inputs(self):
        """Two inputs, each with different constraints."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from openvino import Dimension
        from torch.export import Dim
        example_input = (torch.randn(2, 8), torch.randn(2, 16))
        inp = [self._make_spec([Dimension(1, 4), 8]),
               self._make_spec([-1, Dimension(8, 32)])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        # Input 0: dim 0 constrained
        assert result[0][0].min == 1
        assert result[0][0].max == 4
        # Input 1: dim 0 fully dynamic, dim 1 constrained
        assert result[1][0] is Dim.AUTO
        assert result[1][1].min == 8
        assert result[1][1].max == 32

    def test_constrained_dict_input(self):
        """Dict input with constrained dimensions."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from openvino import Dimension
        from torch.export import Dim
        example_input = {"x": torch.randn(2, 3), "y": torch.randn(2, 3)}
        inp = [self._make_spec([Dimension(1, 8), 3]),
               self._make_spec([-1, 3])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        # "x": dim 0 constrained
        assert result["x"][0].min == 1
        assert result["x"][0].max == 8
        # "y": dim 0 fully dynamic
        assert result["y"][0] is Dim.AUTO

    def test_constrained_all_static_still_none(self):
        """Static Dimension values should be treated same as plain ints."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from openvino import Dimension
        example_input = (torch.randn(2, 3),)
        inp = [self._make_spec([Dimension(2), Dimension(3)])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] is None

    # ── Parametrized: many rank / dynamic-dim combos ────────────────

    @pytest.mark.parametrize("ndim,dyn_dims", [
        (1, [0]),
        (2, [0]),
        (2, [1]),
        (2, [0, 1]),
        (3, [0]),
        (3, [2]),
        (3, [0, 2]),
        (4, [0]),
        (4, [0, 2, 3]),
        (4, [0, 1, 2, 3]),
        (5, [0, 2]),
    ])
    def test_parametrized_dynamic_dims(self, ndim, dyn_dims):
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        tensor_shape = [(d + 2) for d in range(ndim)]
        example_input = (torch.randn(*tensor_shape),)
        inp = [self._make_spec([(-1 if d in dyn_dims else (d + 2)) for d in range(ndim)])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        if dyn_dims:
            assert result[0] == {d: Dim.AUTO for d in dyn_dims}
        else:
            assert result[0] is None

    # ── Nested tuple inputs (e.g. past_key_values) ─────────────────

    def test_nested_tuple_single_layer(self):
        """past_key_values with one layer: ((key, value),)."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        x = torch.randn(2, 4)
        past_kv = ((torch.randn(2, 4, 3, 8), torch.randn(2, 4, 3, 8)),)
        example_input = (x, past_kv)
        # 3 flat specs: x, key, value
        inp = [self._make_spec([-1, 4]),
               self._make_spec([-1, 4, 3, 8]),
               self._make_spec([-1, 4, 3, 8])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        # Result must mirror nested structure: (dims_x, ((dims_k, dims_v),))
        assert result[0] == {0: Dim.AUTO}
        assert result[1][0][0] == {0: Dim.AUTO}
        assert result[1][0][1] == {0: Dim.AUTO}

    def test_nested_tuple_two_layers(self):
        """past_key_values with two layers: ((k0, v0), (k1, v1))."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        x = torch.randn(1, 16)
        past_kv = (
            (torch.randn(1, 8, 5, 64), torch.randn(1, 8, 5, 64)),
            (torch.randn(1, 8, 5, 64), torch.randn(1, 8, 5, 64)),
        )
        example_input = (x, past_kv)
        # 5 flat specs
        inp = [self._make_spec([-1, 16]),
               self._make_spec([-1, 8, -1, 64]),
               self._make_spec([-1, 8, -1, 64]),
               self._make_spec([-1, 8, -1, 64]),
               self._make_spec([-1, 8, -1, 64])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO}
        for layer in range(2):
            for kv in range(2):
                d = result[1][layer][kv]
                assert 0 in d and 2 in d
                assert d[0] is Dim.AUTO
                assert d[2] is Dim.AUTO

    def test_nested_tuple_static_specs(self):
        """Nested inputs with all-static specs → None per leaf."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        x = torch.randn(2, 4)
        past_kv = ((torch.randn(2, 4, 3, 8),),)
        example_input = (x, past_kv)
        inp = [self._make_spec([2, 4]),
               self._make_spec([2, 4, 3, 8])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] is None
        assert result[1][0][0] is None

    def test_nested_list_input(self):
        """List containing tensors (auto-converted by pytree)."""
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import _build_dynamic_shapes
        from torch.export import Dim
        example_input = (torch.randn(2, 4), [torch.randn(2, 8), torch.randn(2, 8)])
        inp = [self._make_spec([-1, 4]),
               self._make_spec([-1, 8]),
               self._make_spec([-1, 8])]
        result = _build_dynamic_shapes(example_input, input_specs=inp)
        assert result[0] == {0: Dim.AUTO}
        assert result[1][0] == {0: Dim.AUTO}
        assert result[1][1] == {0: Dim.AUTO}


class TestConvertModelDynamo:
    """Tests for convert_model with dynamo=True (torch.export path)."""

    def test_numeric_input_alias_applies_dynamic_shape(self):
        from openvino import compile_model, convert_model

        class Model(torch.nn.Module):
            def forward(self, x):
                return x * 2

        example = torch.ones(3, 2)
        converted = convert_model(Model(), example_input=example, input={"0": [-1, 2]}, dynamo=True)
        assert converted.input(0).get_partial_shape() == PartialShape([-1, 2])
        sample = torch.ones(5, 2)
        result = compile_model(converted, "CPU", default_cfg)([sample.numpy()])[0]
        np.testing.assert_array_equal(result, Model()(sample).numpy())

    @pytest.mark.parametrize("with_state", [False, True])
    def test_numeric_input_alias_skips_specialized_inputs(self, with_state):
        from openvino import compile_model, convert_model
        from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder
        from openvino.tools.ovc.error import Error

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if with_state:
                    self.register_buffer("offset", torch.ones(1))

            def forward(self, a, scale, b):
                result = a.sum() + scale * b
                return result + self.offset if with_state else result

        model = Model()
        a, b = torch.ones(4, 3), torch.ones(9, 3)
        example = (a, 2, b)
        decoder = TorchFXPythonDecoder.from_exported_program(torch.export.export(model, example))
        first_id, second_id = decoder.inputs()
        assert second_id > first_id + 1

        converted = convert_model(model, example_input=example, input={str(second_id): [-1, 3]}, dynamo=True)
        assert converted.input("b").get_partial_shape() == PartialShape([-1, 3])
        sample = torch.ones(12, 3)
        actual = compile_model(converted, "CPU", default_cfg)([a.numpy(), sample.numpy()])[0]
        np.testing.assert_array_equal(actual, model(a, 2, sample).numpy())

        converted = convert_model(
            model, example_input=example, input={str(first_id): [-1, 3], "b": [9, 3]}, dynamo=True)
        assert converted.input("a").partial_shape == PartialShape([-1, 3])
        assert converted.input("b").partial_shape == PartialShape([9, 3])
        sample = torch.ones(6, 3)
        actual = compile_model(converted, "CPU", default_cfg)([sample.numpy(), b.numpy()])[0]
        np.testing.assert_array_equal(actual, model(sample, 2, b).numpy())

        with pytest.raises(Error, match="Cannot match input"):
            convert_model(model, example_input=example, input={str(first_id + 1): [-1, 3]}, dynamo=True)

    def test_numeric_input_alias_with_nested_keyword_inputs(self):
        from openvino import compile_model, convert_model
        from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder
        from openvino.tools.ovc.error import Error

        class Model(torch.nn.Module):
            def forward(self, values, scale, b):
                return values["a"].sum() + values["other"].sum() + scale * b

        model = Model()
        a, other, b = torch.ones(4, 3), torch.ones(5, 3), torch.ones(9, 3)
        ordered = {"values": {"a": a, "other": other}, "scale": 2, "b": b}
        decoder = TorchFXPythonDecoder.from_exported_program(torch.export.export(model, (), kwargs=ordered))
        alias = str(decoder.inputs()[-1])
        example = {"b": b, "scale": 2, "values": ordered["values"]}
        converted = convert_model(
            model, example_input=example, input={"values_a": [-1, 3], alias: [-1, 3]}, dynamo=True)
        assert converted.input("values_a").partial_shape == PartialShape([-1, 3])
        assert converted.input("b").partial_shape == PartialShape([-1, 3])
        sample_a, sample_b = torch.ones(6, 3), torch.ones(12, 3)
        actual = compile_model(converted, "CPU", default_cfg)(
            {"values_a": sample_a.numpy(), "values_other": other.numpy(), "b": sample_b.numpy()})[0]
        np.testing.assert_array_equal(actual, model({"a": sample_a, "other": other}, 2, sample_b).numpy())

        with pytest.raises(Error, match="specified more than once"):
            convert_model(model, example_input=example, input={"b": [-1, 3], alias: [-1, 3]}, dynamo=True)

    @pytest.mark.parametrize("input_shape,export_count", [
        ({"0": [4, 3]}, 1),
        ({"0": [-1, 3]}, 2),
        ({"x": [-1, 3]}, 1),
    ])
    def test_numeric_input_alias_export_count(self, input_shape, export_count, monkeypatch):
        from openvino import convert_model

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.sin()

        original_export = torch.export.export
        exports = []

        def count_exports(*args, **kwargs):
            exports.append(1)
            return original_export(*args, **kwargs)

        monkeypatch.setattr(torch.export, "export", count_exports)
        convert_model(Model(), example_input=torch.ones(4, 3), input=input_shape, dynamo=True)
        assert len(exports) == export_count

    def test_numeric_input_alias_rejects_changed_export_ids(self, monkeypatch):
        from openvino import convert_model
        from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder
        from openvino.tools.ovc.error import Error

        class Model(torch.nn.Module):
            def forward(self, x):
                return x.sin()

        original_export = TorchFXPythonDecoder.from_model.__func__

        def change_dynamic_input_id(cls, *args, **kwargs):
            decoder = original_export(cls, *args, **kwargs)
            if kwargs.get("dynamic_shapes") is not None:
                decoder._inputs[0] += 1
            return decoder

        monkeypatch.setattr(TorchFXPythonDecoder, "from_model", classmethod(change_dynamic_input_id))
        with pytest.raises(Error, match="Numeric input aliases changed"):
            convert_model(Model(), example_input=torch.ones(4, 3), input={"0": [-1, 3]}, dynamo=True)

    def test_numeric_input_alias_with_module_extension(self):
        from openvino import compile_model, convert_model
        from openvino.frontend.pytorch import ConversionExtension, ModuleExtension

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cos_module = CosModel()

            def forward(self, x, y):
                return self.cos_module(x) + y.sum()

        def sin_op(context):
            return ops.sin(context.get_input(0)).outputs()

        model = Model()
        x, y = torch.ones(4), torch.ones(5)
        converted = convert_model(
            model, example_input=(x, y), input={"1": [-1]}, dynamo=True,
            extension=[ModuleExtension(CosModel, "AliasSinOp"), ConversionExtension("AliasSinOp", sin_op)])
        sample = torch.arange(6, dtype=torch.float32)
        result = compile_model(converted, "CPU", default_cfg)([x.numpy(), sample.numpy()])[0]
        np.testing.assert_allclose(result, (x.sin() + sample.sum()).numpy(), atol=1e-6)

    @pytest.mark.parametrize("as_file", [False, True])
    def test_exported_program_partial_example_alias_is_validated_after_normalization(self, as_file, tmp_path):
        from openvino import Dimension, convert_model, compile_model
        from openvino.tools.ovc.error import Error
        from torch.export import Dim

        class DictModel(torch.nn.Module):
            def forward(self, values):
                return values["first"].reshape(values["first"].shape[0], 3, 1) + values["second"].sum()

        model = DictModel()
        first, second = torch.ones(3, 3), torch.ones(4, 3)
        example = ({"first": first, "second": second},)
        program = torch.export.export(
            model, example,
            dynamic_shapes=({"first": {0: Dim("first_batch", min=3, max=7)}, "second": None},))
        if as_file:
            program = _save_exported_program(program, tmp_path)

        requested_shape = PartialShape([Dimension(3, 7), 3])
        converted = convert_model(program, example_input=example, input={"first": requested_shape})
        assert converted.input("values_first").get_partial_shape() == requested_shape

        new_first = torch.ones(5, 3)
        result = compile_model(converted, "CPU", default_cfg)(
            {"values_first": new_first.numpy(), "values_second": second.numpy()})[0]
        np.testing.assert_allclose(result, model({"first": new_first, "second": second}).numpy())
        with pytest.raises(Error, match="not contained in the exported shape"):
            convert_model(program, example_input=example,
                          input={"first": PartialShape([Dimension(2, 6), 3])})

    @pytest.mark.parametrize("as_file", [False, True])
    @pytest.mark.parametrize("export_as_kwargs", [False, True])
    @pytest.mark.parametrize("example_as_kwargs", [False, True])
    def test_exported_program_reordered_nested_examples(self, as_file, export_as_kwargs, example_as_kwargs, tmp_path):
        from openvino import Dimension, Type, compile_model, convert_model
        from openvino.tools.ovc.error import Error
        from torch.export import Dim

        class Model(torch.nn.Module):
            def forward(self, values):
                return values["a"] + values["b"].sum() + values["scale"]

        a = torch.ones(3, 2, dtype=torch.float32)
        b = torch.arange(4, dtype=torch.int64)
        values = {"a": a, "scale": 2, "b": b}
        shapes = {"a": {0: Dim("batch", min=3, max=7)}, "scale": None, "b": None}
        program = torch.export.export(
            Model(), () if export_as_kwargs else (values,),
            kwargs={"values": values} if export_as_kwargs else None,
            dynamic_shapes={"values": shapes} if export_as_kwargs else (shapes,))
        if as_file:
            program = _save_exported_program(program, tmp_path)

        reordered = {"b": b, "a": a, "scale": 2}
        example = {"values": reordered} if example_as_kwargs else (reordered,)
        inferred = convert_model(program, example_input=example)
        assert inferred.input("values_a").get_element_type() == Type.f32
        assert inferred.input("values_b").get_element_type() == Type.i64
        converted = convert_model(program, example_input=example,
                                  input={"a": PartialShape([Dimension(3, 7), 2])})
        assert converted.input("values_a").get_element_type() == Type.f32
        assert converted.input("values_b").get_element_type() == Type.i64
        assert converted.input("values_a").get_partial_shape() == PartialShape([Dimension(3, 7), 2])
        sample = torch.ones(5, 2)
        actual = compile_model(converted, "CPU", default_cfg)(
            {"values_a": sample.numpy(), "values_b": b.numpy()})[0]
        np.testing.assert_array_equal(actual, Model()({"a": sample, "scale": 2, "b": b}).numpy())
        with pytest.raises(Error, match="not contained in the exported shape"):
            convert_model(program, example_input=example, input={"a": [2, 2]})
        with pytest.raises(Error, match="does not match.*input structure"):
            convert_model(program, example_input={"values": {"a": a, "b": b, "wrong": 2}})

    @pytest.mark.parametrize("source", ["program", "file", "decoder"])
    @pytest.mark.parametrize("as_keyword", [False, True])
    def test_exported_program_nested_list_example(self, source, as_keyword, tmp_path):
        from openvino import compile_model, convert_model
        from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

        class Model(torch.nn.Module):
            def forward(self, values):
                return values[0] - values[1]

        a, b = torch.ones(3), torch.arange(3, dtype=torch.float32)
        program = torch.export.export(Model(), ([a, b],))
        if source == "file":
            program = _save_exported_program(program, tmp_path)
        elif source == "decoder":
            program = TorchFXPythonDecoder.from_exported_program(program)
        example = {"values": [a, b]} if as_keyword else ([a, b],)
        converted = convert_model(program, example_input=example)
        if as_keyword:
            assert isinstance(example["values"], list)
        result = compile_model(converted, "CPU", default_cfg)([a.numpy(), b.numpy()])[0]
        np.testing.assert_array_equal(result, (a - b).numpy())

    def test_exported_program_numeric_ids_take_precedence_over_example_keys(self):
        from openvino import convert_model
        from openvino.tools.ovc.error import Error

        class Model(torch.nn.Module):
            def forward(self, values):
                return values["0"].sum() * 2 + values["1"].sum()

        example = ({"1": torch.ones(5, 2), "0": torch.ones(3, 2)},)
        program = torch.export.export(Model(), example)
        for inputs in ({"0": [5, 2]}, {"0": [5, 2], "1": [3, 2]}):
            converted = convert_model(program, example_input=example, input=inputs)
            assert [inp.get_partial_shape() for inp in converted.inputs] == [PartialShape([5, 2]), PartialShape([3, 2])]
        with pytest.raises(Error, match="not contained in the exported shape"):
            convert_model(program, example_input=example, input={"0": [3, 2], "1": [5, 2]})

    def test_exported_program_namedtuple_example(self):
        from collections import namedtuple
        from openvino import compile_model, convert_model

        Pair = namedtuple("Pair", "a b")

        class Model(torch.nn.Module):
            def forward(self, pair):
                return pair.a - pair.b

        a, b = torch.ones(3), torch.arange(3, dtype=torch.float32)
        program = torch.export.export(Model(), (Pair(a, b),))
        converted = convert_model(program, example_input=(Pair(a, b),))
        result = compile_model(converted, "CPU", default_cfg)([a.numpy(), b.numpy()])[0]
        np.testing.assert_array_equal(result, (a - b).numpy())

    @pytest.mark.parametrize("raw_cli_input", [False, True])
    def test_exported_program_cli_input_checks_bounds(self, raw_cli_input, tmp_path):
        from argparse import Namespace
        from openvino.tools.ovc.cli_parser import _InputCutInfo
        from openvino.tools.ovc.error import Error
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import get_pytorch_decoder_for_model_on_disk

        class Model(torch.nn.Module):
            def forward(self, x):
                return x * 2 if x.shape[0] > 2 else x * 3

        path = tmp_path / "model.pt2"
        torch.export.save(torch.export.export(Model(), (torch.ones(3, 2),)), path)
        input_specs = "x[?,2]" if raw_cli_input else [_InputCutInfo("x", PartialShape([-1, 2]), None, None)]
        argv = Namespace(input_model=str(path),
                         input=input_specs,
                         framework=None,
                         share_weights=True,
                         is_python_api_used=not raw_cli_input)

        with pytest.raises(Error, match="not contained in the exported shape"):
            get_pytorch_decoder_for_model_on_disk(argv, {})

    @pytest.mark.parametrize("source", ["program", "file", "decoder"])
    def test_exported_program_preserves_specialized_input_shape(self, source, tmp_path):
        from openvino import convert_model, compile_model
        from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder
        from openvino.tools.ovc.error import Error

        class Model(torch.nn.Module):
            def forward(self, x):
                return x * 2 if x.shape[0] > 2 else x * 3

        example = torch.ones(3, 2)
        program = torch.export.export(Model(), (example,))
        if source == "file":
            program = _save_exported_program(program, tmp_path)
        for options in ({}, {"example_input": example}, {"example_input": example, "input": [("x", Type.f32)]}):
            ov_model = convert_model(program, **options)
            assert ov_model.input(0).get_partial_shape() == PartialShape([3, 2])
            actual = compile_model(ov_model, "CPU")([example.numpy()])[0]
            np.testing.assert_array_equal(actual, Model()(example).numpy())
        def source_model():
            return TorchFXPythonDecoder.from_exported_program(program) if source == "decoder" else program

        with pytest.raises(Error, match="not contained in the exported shape"):
            convert_model(source_model(), input=PartialShape([-1, 2]), dynamo=True)
        assert convert_model(source_model(), input={"0": PartialShape([3, 2])},
                             dynamo=True).input(0).get_partial_shape() == PartialShape([3, 2])
        with pytest.raises(Error, match="not contained in the exported shape"):
            convert_model(source_model(), input={"0": PartialShape([-1, 2])}, dynamo=True)

    def test_exported_program_warns_when_captured_shapes_are_static(self):
        from openvino import convert_model

        class Model(torch.nn.Module):
            def forward(self, x):
                return x * 2

        program = torch.export.export(Model(), (torch.ones(3, 2),))
        with pytest.warns(UserWarning, match="preserves its captured shape constraints"):
            converted = convert_model(program)
        assert converted.input(0).get_partial_shape() == PartialShape([3, 2])

    def test_exported_program_retains_symbolic_dimensions(self):
        from openvino import convert_model, compile_model

        class Model(torch.nn.Module):
            def forward(self, x):
                return x * 2

        example = torch.ones(3, 2)
        program = torch.export.export(Model(), (example,), dynamic_shapes=({0: torch.export.Dim("batch")},))
        ov_model = convert_model(program, dynamo=True)
        assert ov_model.input(0).get_partial_shape() == PartialShape([-1, 2])
        sample = torch.ones(5, 2)
        np.testing.assert_array_equal(compile_model(ov_model, "CPU")([sample.numpy()])[0], Model()(sample).numpy())
        assert convert_model(program, input=PartialShape([5, 2]), dynamo=True).input(0).get_partial_shape() == PartialShape([5, 2])

    def test_exported_program_retains_dimension_bounds(self):
        from openvino import convert_model, Dimension
        from openvino.tools.ovc.error import Error

        class Model(torch.nn.Module):
            def forward(self, x):
                return x * 2

        example = torch.ones(4, 2)
        program = torch.export.export(Model(), (example,),
                                      dynamic_shapes=({0: torch.export.Dim("batch", min=3, max=7)},))
        for options in ({}, {"example_input": example}, {"example_input": example, "input": [("x", Type.f32)]}):
            ov_model = convert_model(program, **options)
            assert ov_model.input(0).get_partial_shape() == PartialShape([Dimension(3, 7), 2])
        with pytest.raises(Error, match="not contained in the exported shape"):
            convert_model(program, input=PartialShape([-1, 2]), dynamo=True)

    @pytest.mark.parametrize("as_keyword", [False, True])
    def test_list_argument_preserves_container_type(self, as_keyword):
        from openvino import convert_model, compile_model

        class ListModel(torch.nn.Module):
            def forward(self, values):
                return values[0] + (1 if isinstance(values, list) else 5)

        model = ListModel()
        values = [torch.ones(2, 3)]
        example = {"values": values} if as_keyword else (values,)
        ov_model = convert_model(model, example_input=example, dynamo=True)
        actual = compile_model(ov_model, "CPU", default_cfg)([values[0].numpy()])[0]
        np.testing.assert_array_equal(actual, model(values).numpy())

    def test_repeated_example_tensor_is_rejected(self):
        from openvino import convert_model
        from openvino.tools.ovc.error import Error

        class Subtract(torch.nn.Module):
            def forward(self, a, b):
                return a - b

        example = torch.ones(2, 3)
        with pytest.raises(Error, match="same tensor in multiple positions"):
            convert_model(Subtract(), example_input=(example, example), dynamo=True)

    @pytest.mark.precommit
    @pytest.mark.parametrize("model_format", ["dynamo", "exported_program", "decomposed"])
    def test_module_friendly_names(self, model_format, tmp_path):
        from openvino import Core, convert_model, serialize
        from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.activation = torch.nn.ReLU()

            def forward(self, x):
                x = self.activation(x)
                return torch.sigmoid(x) + torch.sigmoid(x + 0.5)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Sequential(Block(), Block())

            def forward(self, x):
                return {"prediction": self.encoder(x)}

        model = Model().eval()
        example = (torch.linspace(-2, 2, 8).reshape(2, 4),)
        exported = torch.export.export(model, example)
        if model_format == "decomposed":
            exported = exported.run_decompositions()
        if model_format == "dynamo":
            converted = convert_model(model, example_input=example, dynamo=True)
        else:
            converted = convert_model(exported)

        expected_names = {
            "encoder.0.activation/relu/aten.relu.default/Relu",
            "encoder.1.activation/relu_1/aten.relu.default/Relu",
            "encoder.0/sigmoid/aten.sigmoid.default/Sigmoid",
            "encoder.0/sigmoid_1/aten.sigmoid.default/Sigmoid",
            "encoder.1/sigmoid_2/aten.sigmoid.default/Sigmoid",
            "encoder.1/sigmoid_3/aten.sigmoid.default/Sigmoid",
        }
        names = [node.get_friendly_name() for node in converted.get_ordered_ops()
                 if node.get_type_name() in ("Relu", "Sigmoid")]
        assert set(names) == expected_names
        assert len(names) == len(expected_names)

        graph_module = exported.module()
        for node in graph_module.graph.nodes:
            node.meta.pop("nn_module_stack", None)
        unscoped = convert_model(TorchFXPythonDecoder(
            graph_module, output_names=["prediction"]))
        assert [port.get_names() for port in converted.inputs] == [
            port.get_names() for port in unscoped.inputs]
        assert [port.get_names() for port in converted.outputs] == [
            port.get_names() for port in unscoped.outputs]

        core = Core()
        compiled = core.compile_model(converted, "CPU", default_cfg)
        np.testing.assert_allclose(
            compiled([example[0].numpy()])[0],
            model(*example)["prediction"].numpy(), atol=1e-6, rtol=1e-6)

        path = tmp_path / "scoped.xml"
        serialize(converted, path)
        reloaded = core.read_model(path)
        assert [node.get_friendly_name() for node in reloaded.get_ordered_ops()
                if node.get_type_name() in ("Relu", "Sigmoid")] == names

        if model_format == "dynamo":
            traced = convert_model(model, example_input=example)
            assert {node.get_friendly_name() for node in traced.get_ordered_ops()
                    if node.get_type_name() == "Relu"} == {
                "__module.encoder.0.activation/aten::relu/Relu",
                "__module.encoder.1.activation/aten::relu/Relu",
            }

    @pytest.mark.precommit
    @pytest.mark.parametrize("groups", [1, 2])
    @pytest.mark.parametrize("bias", [True, False])
    def test_conv_transpose_friendly_names(self, groups, bias):
        from openvino import convert_model

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.upsample = torch.nn.ConvTranspose2d(4, 4, 2, 2, groups=groups, bias=bias)

            def forward(self, x):
                return self.upsample(x)

        converted = convert_model(Model().eval(), example_input=(torch.rand(1, 4, 8, 8),), dynamo=True)
        conv_type = "ConvolutionBackpropData" if groups == 1 else "GroupConvolutionBackpropData"
        names = [node.get_friendly_name() for node in converted.get_ordered_ops()
                 if node.get_type_name() == conv_type]
        assert names == [f"upsample/conv_transpose2d/aten.conv_transpose2d.input/{conv_type}"]

    def test_basic(self):
        from openvino import convert_model, compile_model

        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(16, 32)

            def forward(self, x):
                return torch.nn.functional.relu(self.linear(x))

        model = SimpleModel()
        example = (torch.randn(2, 16),)

        with torch.no_grad():
            ref = model(*example)

        ov_model = convert_model(model, example_input=example, dynamo=True)
        assert ov_model is not None

        cm = compile_model(ov_model, "CPU", default_cfg)
        res = cm([e.numpy() for e in example])
        np.testing.assert_allclose(res[0], ref.numpy(), atol=1e-4, rtol=1e-4)

    def test_multi_input(self):
        from openvino import convert_model, compile_model

        class MultiInputModel(torch.nn.Module):
            def forward(self, x, y):
                return x + y, x * y

        model = MultiInputModel()
        example = (torch.randn(2, 8), torch.randn(2, 8))

        with torch.no_grad():
            ref = model(*example)

        ov_model = convert_model(model, example_input=example, dynamo=True)
        assert ov_model is not None

        cm = compile_model(ov_model, "CPU", default_cfg)
        res = cm([e.numpy() for e in example])
        np.testing.assert_allclose(res[0], ref[0].numpy(), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(res[1], ref[1].numpy(), atol=1e-5, rtol=1e-5)

    def test_dynamic_shapes(self):
        from openvino import convert_model, compile_model

        class DynModel(torch.nn.Module):
            def forward(self, x):
                return x * 2.0

        model = DynModel()
        example = (torch.randn(2, 4),)

        # No 'input' provided → fully static export
        ov_model = convert_model(model, example_input=example, dynamo=True)
        assert ov_model is not None

        input_shape = ov_model.input(0).get_partial_shape()
        assert input_shape.is_static, (
            f"Expected static shape without 'input', got {input_shape}")

        # With 'input' specifying dynamic dims → dynamic export
        ov_model_dyn = convert_model(
            model, example_input=example, dynamo=True,
            input=(PartialShape([-1, -1]),))
        assert ov_model_dyn is not None

        input_shape_dyn = ov_model_dyn.input(0).get_partial_shape()
        assert input_shape_dyn.is_dynamic, (
            f"Expected dynamic shape with 'input', got {input_shape_dyn}")

        # Inference with different shapes should work
        cm = compile_model(ov_model_dyn, "CPU", default_cfg)
        for shape in [(1, 4), (3, 4), (5, 8)]:
            inp = np.random.randn(*shape).astype(np.float32)
            res = cm([inp])
            np.testing.assert_allclose(res[0], inp * 2.0, atol=1e-5, rtol=1e-5)


    def test_no_example_input_is_an_error(self):
        from openvino import convert_model
        from openvino.tools.ovc.error import Error

        class Dummy(torch.nn.Module):
            def forward(self, x):
                return x * 2

        with pytest.raises(Error, match="example_input is required when dynamo=True"):
            convert_model(Dummy(), input=(PartialShape([-1, -1]), Type.f32), dynamo=True)

    def test_no_example_input_uses_scripting_when_selected(self):
        from openvino import convert_model, compile_model

        class Dummy(torch.nn.Module):
            def forward(self, x):
                return x * 2

        converted = convert_model(Dummy(), input=(PartialShape([-1, -1]), Type.f32), dynamo=False)
        result = compile_model(converted, "CPU", default_cfg)([np.ones((3, 4), dtype=np.float32)])
        np.testing.assert_array_equal(result[0], np.full((3, 4), 2, dtype=np.float32))

    @pytest.mark.parametrize("capture", ["script", "trace"])
    def test_scriptmodule_does_not_fall_back_to_torchscript(self, capture):
        from openvino import convert_model, compile_model

        example = torch.ones(2, 4)
        model = torch.nn.ReLU().eval()
        scripted = torch.jit.script(model) if capture == "script" else torch.jit.trace(model, example)
        with pytest.raises(ValueError, match="Exporting a ScriptModule is not supported"):
            convert_model(scripted, example_input=example, dynamo=True)

        converted = convert_model(scripted, example_input=example, dynamo=False)
        result = compile_model(converted, "CPU", default_cfg)([example.numpy()])
        np.testing.assert_array_equal(result[0], example.numpy())

    def test_scriptfunction_requires_explicit_torchscript(self):
        from openvino import convert_model, compile_model
        from openvino.tools.ovc.error import Error

        def relu(x: torch.Tensor):
            return torch.relu(x)

        example = torch.ones(2, 4)
        scripted = torch.jit.script(relu)
        with pytest.raises(Error, match="torch.export does not support torch.jit.ScriptFunction"):
            convert_model(scripted, example_input=example, dynamo=True)

        converted = convert_model(scripted, example_input=example, dynamo=False)
        result = compile_model(converted, "CPU", default_cfg)([example.numpy()])
        np.testing.assert_array_equal(result[0], example.numpy())

    @pytest.mark.parametrize("version,expected", [
        ("2.15.1+cpu", False), ("2.16.0.dev20261201+cpu", True), ("2.16.0a0+git1234", True), ("2.16.0", True),
        ("3.0.0", True)])
    def test_default_dynamo_depends_on_torch_version(self, monkeypatch, version, expected):
        from openvino import convert_model
        from openvino.tools.ovc.error import Error
        from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import default_dynamo

        model = aten_relu()
        monkeypatch.setattr(torch, "__version__", version)
        assert default_dynamo(model) is expected
        assert default_dynamo(torch.jit.script(model)) is False
        if expected:
            with pytest.raises(Error, match="example_input is required when dynamo=True"):
                convert_model(model)
        else:
            convert_model(model, example_input=torch.ones(2, 4))

    def test_export_failure_is_not_retried_with_torchscript(self, monkeypatch):
        from openvino import convert_model
        from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

        def fail_export(*args, **kwargs):
            raise RuntimeError("export failed")

        monkeypatch.setattr(TorchFXPythonDecoder, "_export", fail_export)
        with pytest.raises(RuntimeError, match="export failed"):
            convert_model(torch.nn.ReLU(), example_input=torch.ones(2, 4), dynamo=True)

    @pytest.mark.parametrize("batch", [1, 6])
    def test_dynamic_shape_cannot_bypass_export_guards(self, batch):
        from openvino import convert_model
        from openvino.tools.ovc.error import Error

        class ShapeBranch(torch.nn.Module):
            def forward(self, x):
                return x + 1 if x.shape[0] > 5 else x * 3

        with pytest.raises(Error, match="not contained in the exported shape"):
            convert_model(ShapeBranch(), example_input=torch.ones(batch, 3), input=PartialShape([-1, 3]), dynamo=True)

    def test_example_must_match_requested_static_shape(self):
        from openvino import convert_model
        from openvino.tools.ovc.error import Error

        with pytest.raises(Error, match="incompatible with example_input shape"):
            convert_model(torch.nn.ReLU(), example_input=torch.ones(2, 3), input=PartialShape([4, 3]), dynamo=True)

    def test_torchscript_failure_suggests_dynamo(self, monkeypatch):
        from openvino import convert_model

        model, example = torch.nn.ReLU(), torch.ones(2, 3)
        monkeypatch.delattr(torch.jit, "trace", raising=False)
        with pytest.raises(RuntimeError, match=r"Try convert_model\(.*dynamo=True"):
            convert_model(model, example_input=example, dynamo=False)
        converted = convert_model(model, example_input=example, dynamo=True)
        assert converted.input(0).get_partial_shape() == PartialShape([2, 3])

    def test_model_without_inputs(self):
        from openvino import convert_model, compile_model

        class NoInputs(torch.nn.Module):
            def forward(self):
                return torch.tensor([3.0])

        converted = convert_model(NoInputs(), example_input=(), dynamo=True)
        assert len(converted.inputs) == 0
        np.testing.assert_array_equal(compile_model(converted, "CPU", default_cfg)()[0], [3.0])

    def test_old_torch_requires_export_support(self, monkeypatch):
        from openvino import convert_model
        from openvino.tools.ovc.error import Error

        monkeypatch.setattr(torch.export, "Dim", object())
        with pytest.raises(Error, match="requires PyTorch >= 2.6"):
            convert_model(torch.nn.ReLU(), example_input=torch.ones(2, 4), dynamo=True)
        converted = convert_model(torch.nn.ReLU(), example_input=torch.ones(2, 4), dynamo=False)
        assert converted.input(0).get_partial_shape() == PartialShape([-1, -1])

    @pytest.mark.parametrize("source", ["module", "program", "file"])
    @pytest.mark.parametrize("share_weights", [False, True])
    def test_share_weights(self, source, share_weights, tmp_path, monkeypatch):
        from openvino import convert_model, compile_model

        model = torch.nn.Linear(2, 1, bias=False).eval()
        with torch.no_grad():
            model.weight.fill_(1)
        example = torch.ones(1, 2)
        original = model if source == "module" else torch.export.export(model, (example,))
        options = {"example_input": example}
        if source == "file":
            program, original, options = original, tmp_path / "model.pt2", {}
            torch.export.save(program, original)
            monkeypatch.setattr(torch.export, "load", lambda _: program)
        converted = convert_model(original, share_weights=share_weights, dynamo=True, **options)
        with torch.no_grad():
            model.weight.fill_(7)

        result = compile_model(converted, "CPU", default_cfg)([example.numpy()])
        np.testing.assert_array_equal(result[0], [[14 if share_weights else 2]])

    @pytest.mark.parametrize("kwargs", [False, True])
    def test_named_dynamic_shapes_match_examples_by_name(self, kwargs):
        from openvino import convert_model, compile_model

        class NamedModel(torch.nn.Module):
            def forward(self, a, b):
                return a.reshape(a.shape[0], 3, 1) + b.sum()

        a = torch.ones(2, 3)
        b = torch.ones(4, 3)
        example = {"b": b, "a": a} if kwargs else (a, b)
        shapes = {"a": PartialShape([-1, 3]), "b": PartialShape([4, 3])}
        if not kwargs:
            shapes = {"b": shapes["b"], "a": shapes["a"]}
        model = NamedModel()

        converted = convert_model(model, example_input=example, input=shapes, dynamo=True)
        assert converted.input("a").get_partial_shape() == PartialShape([-1, 3])
        compiled = compile_model(converted, "CPU", default_cfg)
        new_a = torch.ones(3, 3)
        result = compiled({"a": new_a.numpy(), "b": b.numpy()})
        np.testing.assert_allclose(result[0], model(new_a, b).numpy())

    @pytest.mark.parametrize("exported_program", [False, True])
    def test_constant_example_inputs_are_specialized(self, exported_program):
        from openvino import convert_model, compile_model
        from torch.export import Dim

        class ModelWithConstants(torch.nn.Module):
            def forward(self, pair, other, scale):
                return pair[0] + other.sum() * scale if pair[1] is None else pair[1]

        model = ModelWithConstants()
        a = torch.ones(2, 3)
        b = torch.full((2, 3), 2.0)
        example = ((a, None), b, 3)
        if exported_program:
            program = torch.export.export(
                model, example, dynamic_shapes=(({0: Dim.AUTO}, None), {0: Dim.AUTO}, None))
            converted = convert_model(program, dynamo=True)
        else:
            converted = convert_model(model, example_input=example, input=[[-1, 3], [-1, 3]], dynamo=True)

        assert len(converted.inputs) == 2
        assert all(port.partial_shape[0].is_dynamic for port in converted.inputs)
        a = torch.ones(4, 3)
        b = torch.full((4, 3), 2.0)
        result = compile_model(converted, "CPU", default_cfg)([a.numpy(), b.numpy()])
        np.testing.assert_allclose(result[0], model((a, None), b, 3).numpy())

    @pytest.mark.parametrize("as_file", [False, True])
    def test_exported_bounds_skip_specialized_inputs(self, as_file, tmp_path):
        from openvino import Dimension, convert_model, compile_model
        from openvino.tools.ovc.error import Error
        from torch.export import Dim

        class Model(torch.nn.Module):
            def forward(self, a, scale, b):
                return a.sum() + scale * b.sum()

        model = Model()
        example = (torch.ones(4, 3), 2, torch.ones(9, 3))
        program = torch.export.export(
            model, example,
            dynamic_shapes=({0: Dim("a_batch", min=3, max=7)}, None, {0: Dim("b_batch", min=8, max=12)}))
        if as_file:
            program = _save_exported_program(program, tmp_path)

        converted = convert_model(program, dynamo=True)
        assert converted.input("a").get_partial_shape() == PartialShape([Dimension(3, 7), 3])
        assert converted.input("b").get_partial_shape() == PartialShape([Dimension(8, 12), 3])
        a, b = torch.ones(5, 3), torch.ones(10, 3)
        result = compile_model(converted, "CPU", default_cfg)([a.numpy(), b.numpy()])
        np.testing.assert_array_equal(result[0], model(a, 2, b).numpy())
        with pytest.raises(Error, match="not contained in the exported shape"):
            convert_model(program, input={"b": PartialShape([-1, 3])}, dynamo=True)

    @pytest.mark.parametrize("exported_program", [False, True])
    def test_specialized_inputs_with_renamed_placeholders(self, exported_program):
        from openvino import convert_model, compile_model

        class ModelWithConstants(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("offset", torch.tensor(1.0))

            def forward(self, input, x, max):
                return (x + self.offset if input is None else x + input) * max

        model = ModelWithConstants()
        x = torch.ones(2, 3)
        example = (None, x, 3)
        original = torch.export.export(model, example) if exported_program else model
        converted = convert_model(original, example_input=example, dynamo=True)

        assert len(converted.inputs) == 1
        assert converted.input(0).get_any_name() == "x"
        result = compile_model(converted, "CPU", default_cfg)([x.numpy()])
        np.testing.assert_allclose(result[0], model(*example).numpy())

    @pytest.mark.parametrize("named_shapes", [None, "keys", "ports", "mixed", "partial_key"])
    def test_nested_dict_example_inputs(self, named_shapes):
        from openvino import convert_model, compile_model

        class DictModel(torch.nn.Module):
            def forward(self, values):
                return values["first"].reshape(values["first"].shape[0], 3, 1) + values["second"].sum()

        model = DictModel()
        first = torch.ones(2, 3)
        second = torch.ones(4, 3)
        if named_shapes == "keys":
            shapes = {"second": [4, 3], "first": [-1, 3]}
        elif named_shapes == "ports":
            shapes = {"values_second": [4, 3], "values_first": [-1, 3]}
        elif named_shapes == "mixed":
            shapes = {"second": [4, 3], "values_first": [-1, 3]}
        elif named_shapes == "partial_key":
            shapes = {"first": [-1, 3]}
        else:
            shapes = None
        converted = convert_model(model, example_input=({"first": first, "second": second},), input=shapes, dynamo=True)
        if named_shapes is not None:
            assert converted.input("values_first").partial_shape == PartialShape([-1, 3])
            first = torch.ones(3, 3)
        result = compile_model(converted, "CPU", default_cfg)(
            {"values_first": first.numpy(), "values_second": second.numpy()})
        np.testing.assert_allclose(result[0], model({"first": first, "second": second}).numpy())

    @pytest.mark.parametrize("as_keyword", [False, True])
    @pytest.mark.parametrize("name", ["values_a_b", "values_a_b_1", "values_a_b_1_1"])
    def test_colliding_nested_input_names(self, as_keyword, name):
        from openvino import compile_model, convert_model
        from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

        if as_keyword:
            class Model(torch.nn.Module):
                def forward(self, *, values):
                    return values["a-b"].sum() + values["a_b"].sum() + values["a_b_1"].sum()
        else:
            class Model(torch.nn.Module):
                def forward(self, values):
                    return values["a-b"].sum() + values["a_b"].sum() + values["a_b_1"].sum()

        model = Model()
        values = {key: torch.ones(size, 3) for key, size in zip(("a-b", "a_b", "a_b_1"), (3, 4, 5))}
        example = {"values": values} if as_keyword else (values,)
        preview = TorchFXPythonDecoder.from_model(model, example)
        names = [preview.get_input_signature_name(i) for i in range(len(preview.inputs()))]
        assert names == ["values_a_b", "values_a_b_1", "values_a_b_1_1"]
        converted = convert_model(model, example_input=example, input={name: [-1, 3]}, dynamo=True)
        assert [port.partial_shape for port in converted.inputs] == [
            PartialShape([-1 if port_name == name else size, 3])
            for port_name, size in zip(names, (3, 4, 5))
        ]
        values = dict(values)
        key = ("a-b", "a_b", "a_b_1")[names.index(name)]
        values[key] = torch.ones(7, 3)
        actual = compile_model(converted, "CPU", default_cfg)(
            {port_name: values[key].numpy() for port_name, key in zip(names, values)})[0]
        expected = model(values=values) if as_keyword else model(values)
        np.testing.assert_array_equal(actual, expected.numpy())

    def test_nested_input_alias_rejects_changed_export_names(self, monkeypatch):
        from openvino import convert_model
        from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder
        from openvino.tools.ovc.error import Error

        class Model(torch.nn.Module):
            def forward(self, values):
                return values["x"].sin()

        original_export = TorchFXPythonDecoder.from_model.__func__

        def change_dynamic_input_name(cls, *args, **kwargs):
            decoder = original_export(cls, *args, **kwargs)
            if kwargs.get("dynamic_shapes") is not None:
                decoder._input_names[0] = "changed"
            return decoder

        monkeypatch.setattr(TorchFXPythonDecoder, "from_model", classmethod(change_dynamic_input_name))
        with pytest.raises(Error, match="Input names changed during torch.export"):
            convert_model(Model(), example_input=({"x": torch.ones(3, 3)},),
                          input={"values_x": [-1, 3]}, dynamo=True)

    def test_reordered_nested_list_input_names(self):
        from openvino import convert_model, compile_model

        class ListModel(torch.nn.Module):
            def forward(self, pair):
                return pair[0] + pair[1].sum()

        first = torch.ones(2, 3)
        second = torch.ones(4, 3)
        converted = convert_model(ListModel(), example_input=([first, second],),
                                  input={"pair_1": [4, 3], "pair_0": [-1, 3]}, dynamo=True)
        assert converted.input("pair_0").partial_shape == PartialShape([-1, 3])
        first = torch.ones(3, 3)
        result = compile_model(converted, "CPU", default_cfg)(
            {"pair_0": first.numpy(), "pair_1": second.numpy()})
        np.testing.assert_allclose(result[0], ListModel()([first, second]).numpy())

    @pytest.mark.parametrize("leading_input", [False, True])
    @pytest.mark.parametrize("spec_kind", ["named", "positional", "static", "dtype"])
    def test_variadic_input_shapes(self, leading_input, spec_kind):
        from openvino import convert_model, compile_model

        class VariadicModel(torch.nn.Module):
            def forward(self, *args):
                return args[0] + args[1].sum()

        class LeadingInputModel(torch.nn.Module):
            def forward(self, x, *args):
                return x + args[0].sum()

        model = LeadingInputModel() if leading_input else VariadicModel()
        names = ("x", "args_0") if leading_input else ("args_0", "args_1")
        first = torch.ones(2, 3)
        second = torch.ones(4, 3)
        if spec_kind == "named":
            shapes = {names[1]: [4, 3], names[0]: [-1, 3]}
        elif spec_kind == "positional":
            shapes = [[-1, 3], [4, 3]]
        elif spec_kind == "static":
            shapes = [[2, 3], [4, 3]]
        else:
            shapes = [Type.f32, Type.f32]
        converted = convert_model(model, example_input=(first, second), input=shapes, dynamo=True)
        if spec_kind in ("named", "positional"):
            assert converted.input(names[0]).partial_shape == PartialShape([-1, 3])
            first = torch.ones(3, 3)
        result = compile_model(converted, "CPU", default_cfg)(
            {names[0]: first.numpy(), names[1]: second.numpy()})
        np.testing.assert_allclose(result[0], model(first, second).numpy())

    def test_dict_example_inputs_follow_forward_order(self):
        from openvino import convert_model, compile_model

        class TwoInputs(torch.nn.Module):
            def forward(self, a, b):
                return a - b

        a = torch.full((2, 3), 2.0)
        b = torch.full((2, 3), 7.0)
        example = {"b": b, "a": a}
        converted = convert_model(TwoInputs(), example_input=example, dynamo=True)

        assert list(example) == ["b", "a"]
        assert [port.get_any_name() for port in converted.inputs] == ["a", "b"]
        result = compile_model(converted, "CPU", default_cfg)([a.numpy(), b.numpy()])
        np.testing.assert_allclose(result[0], TwoInputs()(a, b).numpy())

    def test_dict_example_input(self):
        from openvino import convert_model, compile_model

        class DictModel(torch.nn.Module):
            def forward(self, a, b):
                return a - b

        model = DictModel()
        example = {"a": torch.randn(3, 5), "b": torch.randn(3, 5)}

        with torch.no_grad():
            ref = model(**example)

        ov_model = convert_model(model, example_input=example, dynamo=True)
        assert ov_model is not None

        cm = compile_model(ov_model, "CPU", default_cfg)
        res = cm([v.numpy() for v in example.values()])
        np.testing.assert_allclose(res[0], ref.numpy(), atol=1e-5, rtol=1e-5)

    def test_input_shapes_constrain_dynamism(self):
        """When 'input' specifies shapes, only -1 dims become dynamic."""
        from openvino import convert_model, compile_model

        class ConvModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)

            def forward(self, x):
                return self.conv(x)

        model = ConvModel()
        example = (torch.randn(2, 3, 32, 32),)

        # Only batch dim is dynamic (-1), spatial dims are fixed
        ov_model = convert_model(
            model, example_input=example, dynamo=True,
            input=(PartialShape([-1, 3, 32, 32]),))
        assert ov_model is not None

        ps = ov_model.input(0).get_partial_shape()
        # Batch dim should be dynamic
        assert ps[0].is_dynamic, f"Expected dynamic batch dim, got {ps}"
        # Channel and spatial dims should be static
        assert ps[1].get_length() == 3
        assert ps[2].get_length() == 32
        assert ps[3].get_length() == 32

        # Inference with different batch sizes should work
        cm = compile_model(ov_model, "CPU", default_cfg)
        for batch in [1, 2, 4]:
            inp = np.random.randn(batch, 3, 32, 32).astype(np.float32)
            res = cm([inp])
            assert res[0].shape[0] == batch


# ──────────────────────────────────────────────────────────────────────
#  Tests for torch.export path with ov_ext custom ops (quantized models)
# ──────────────────────────────────────────────────────────────────────


def test_ov_ext_ops_meta_dispatch():
    """Verify quantized ov_ext ops produce correct shapes and dtypes on meta device."""
    import openvino.frontend.pytorch.ov_custom_ops  # noqa: F401

    # awq_gemm
    r = torch.ops.ov_ext.awq_gemm(
        torch.empty(2, 64, dtype=torch.float16, device="meta"),
        torch.empty(64, 16, device="meta"),
        torch.empty(2, 16, device="meta"),
        torch.empty(2, 128, device="meta"),
        32, 4, None)
    assert r.shape == (2, 128) and r.dtype == torch.float16

    # bit_linear
    r = torch.ops.ov_ext.bit_linear(
        torch.empty(2, 3, 32, dtype=torch.bfloat16, device="meta"),
        torch.empty(64, 32, device="meta"),
        torch.empty(64, device="meta"), None)
    assert r.shape == (2, 3, 64) and r.dtype == torch.bfloat16

    # gptq_gemm  — qweight is [in_features/8, out_features]
    r = torch.ops.ov_ext.gptq_gemm(
        torch.empty(2, 64, dtype=torch.float16, device="meta"),
        torch.empty(8, 16, device="meta"),
        torch.empty(2, 2, device="meta"),
        torch.empty(2, 16, device="meta"),
        32, 4, False, None)
    assert r.shape == (2, 16) and r.dtype == torch.float16


def test_ov_ext_awq_gemm_output_shape():
    """ov_ext.awq_gemm produces correct output shape."""
    import openvino.frontend.pytorch.ov_custom_ops  # noqa: F401
    batch, in_f, w_bit, group_size = 2, 64, 4, 32
    pack_num = 32 // w_bit
    packed_out = 16  # out_features = packed_out * pack_num = 128
    data = torch.randn(batch, in_f)
    qweight = torch.randint(0, 255, (in_f, packed_out), dtype=torch.int32)
    qzeros = torch.randint(0, 255, (in_f // group_size, packed_out), dtype=torch.int32)
    scales = torch.randn(in_f // group_size, packed_out * pack_num)
    result = torch.ops.ov_ext.awq_gemm(data, qweight, qzeros, scales, group_size, w_bit, None)
    assert result.shape == (batch, packed_out * pack_num)


def test_ov_ext_bit_linear_output_shape():
    """ov_ext.bit_linear produces correct output shape."""
    import openvino.frontend.pytorch.ov_custom_ops  # noqa: F401
    out_features = 64
    data = torch.randn(2, 3, 32)
    weight = torch.randn(out_features, 32)
    weight_scale = torch.randn(out_features)
    result = torch.ops.ov_ext.bit_linear(data, weight, weight_scale, None)
    assert result.shape == (2, 3, out_features)


def test_ov_ext_gptq_gemm_output_shape():
    """ov_ext.gptq_gemm produces correct output shape."""
    import openvino.frontend.pytorch.ov_custom_ops  # noqa: F401
    batch, in_f, w_bit, group_size = 2, 64, 4, 32
    pack_num = 32 // w_bit
    out_features = 64
    data = torch.randn(batch, in_f)
    # GPTQ packs along input dim: qweight = [in_features/pack_num, out_features]
    qweight = torch.randint(0, 255, (in_f // pack_num, out_features), dtype=torch.int32)
    # qzeros packs along output dim: qzeros = [n_groups, out_features/pack_num]
    qzeros = torch.randint(0, 255, (in_f // group_size, out_features // pack_num), dtype=torch.int32)
    scales = torch.randn(in_f // group_size, out_features)
    # Asymmetric
    result = torch.ops.ov_ext.gptq_gemm(data, qweight, qzeros, scales,
                                         group_size, w_bit, False, None)
    assert result.shape == (batch, out_features)
    # Symmetric
    result_sym = torch.ops.ov_ext.gptq_gemm(data, qweight, qzeros, scales,
                                             group_size, w_bit, True, None)
    assert result_sym.shape == (batch, out_features)


@pytest.mark.skipif(sys.platform.lower().startswith("win"), reason="CVS-174725")
def test_gptq_export_pipeline():
    """Patch a GPTQ model with patch_quantized_for_export, export, convert, verify."""
    try:
        from auto_gptq.nn_modules.qlinear.qlinear_cuda_old import (
            QuantLinear as GPTQQuantLinear)
    except ImportError:
        pytest.skip("auto_gptq not installed")

    from openvino import convert_model, compile_model
    from openvino.frontend.pytorch.quantized import (
        patch_quantized_for_export, unpatch_quantized_for_export)

    rng = torch.Generator().manual_seed(42)
    in_features, out_features, group_size, bits = 32, 64, 32, 4
    pack_num = 32 // bits

    class FakeQuantConfig:
        quant_method = "gptq"
        sym = False

    class FakeConfig:
        quantization_config = FakeQuantConfig()

    class GPTQModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = FakeConfig()
            self.linear = GPTQQuantLinear(
                bits, group_size, in_features, out_features, True)
            # Fill with random quantized data
            self.linear.qweight = torch.nn.Parameter(
                torch.randint(0, 2**31, (in_features // pack_num, out_features),
                              dtype=torch.int32, generator=rng),
                requires_grad=False)
            self.linear.qzeros = torch.nn.Parameter(
                torch.randint(0, 2**31, (in_features // group_size,
                              out_features // pack_num),
                              dtype=torch.int32, generator=rng),
                requires_grad=False)
            self.linear.scales = torch.nn.Parameter(
                torch.randn(in_features // group_size, out_features,
                            dtype=torch.float16, generator=rng),
                requires_grad=False)
            self.linear.bias = torch.nn.Parameter(
                torch.randn(out_features, dtype=torch.float16, generator=rng),
                requires_grad=False)

        def forward(self, x):
            return self.linear(x)

    model = GPTQModel()
    x = torch.randn(1, in_features, generator=rng)

    patch_quantized_for_export(model)
    try:
        with torch.no_grad():
            ep = torch.export.export(model, (x,))
        # Verify custom op in graph
        ops = [str(n.target) for n in ep.module().graph.nodes if n.op == "call_function"]
        assert "ov_ext.gptq_gemm.default" in ops

        ov_model = convert_model(ep)
        assert ov_model
        cm = compile_model(ov_model, "CPU", default_cfg)
        res = cm([x.numpy()])
        assert res[0].shape == (1, out_features)
    finally:
        unpatch_quantized_for_export(model)

    # Verify model was unpatched
    for _, m in model.named_modules():
        assert not hasattr(m, "_openvino_quantized_patch_orig_forward")


def _make_torch_fused_gptq_model(in_features=32, out_features=64, group_size=32):
    """Build a minimal GPTQ model whose linear layer mimics gptqmodel's
    ``TorchFusedQuantLinear`` backend (``QUANT_TYPE == "torch_fused"``), using the
    standard 4-bit/int32 weight packing the OpenVINO GPTQ patcher expects. The
    layer's own ``forward`` is a placeholder — OpenVINO replaces it with its
    decompression forward before tracing/export, so only the packed buffers and
    attributes need to be realistic.
    """
    bits = 4
    pack_num = 32 // bits  # 8 nibbles per int32

    class FakeQuantConfig:
        quant_method = "gptq"
        sym = True

    class FakeConfig:
        quantization_config = FakeQuantConfig()

    class TorchFusedLinear(torch.nn.Module):
        QUANT_TYPE = "torch_fused"

        def __init__(self):
            super().__init__()
            self.bits = bits
            self.group_size = group_size
            # Real GPTQ backends register the packed tensors as buffers (not
            # parameters); the OpenVINO patcher re-assigns plain tensors to them.
            self.register_buffer("qweight", torch.randint(
                0, 2 ** 31, (in_features // pack_num, out_features),
                dtype=torch.int32))
            self.register_buffer("qzeros", torch.randint(
                0, 2 ** 31, (in_features // group_size, out_features // pack_num),
                dtype=torch.int32))
            self.register_buffer("scales", torch.randn(
                in_features // group_size, out_features, dtype=torch.float16))
            self.bias = None

        def forward(self, x):
            return torch.zeros(*x.shape[:-1], out_features, dtype=x.dtype, device=x.device)

    class GPTQModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = FakeConfig()
            self.linear = TorchFusedLinear()

        def forward(self, x):
            return self.linear(x)

    return GPTQModel(), torch.randn(2, in_features)


def test_gptq_torch_fused_convert_keeps_u4():
    """A GPTQ model whose layers report ``QUANT_TYPE == "torch_fused"`` must convert
    via the TorchScript path and keep its 4-bit weight packing: the resulting
    ov::Model must contain a 4-bit (i4/u4) Constant and no live ``BitwiseRightShift``
    weight-unpacking op."""
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model, x = _make_torch_fused_gptq_model()
    model.eval()

    # Convert through the frontend directly: TorchScriptPythonDecoder traces the
    # model and auto-applies the GPTQ patch, and FrontEnd.convert keeps the u4
    # weight constant produced by the u4_compression_stack fold. The full
    # openvino.convert_model MOC pipeline would constant-fold the all-constant
    # dequant subgraph of this tiny fixture, hiding the packing under test.
    decoder = TorchScriptPythonDecoder(model, example_input=(x,))
    fe = FrontEndManager().load_by_framework("pytorch")
    ov_model = fe.convert(fe.load(decoder))
    assert ov_model

    ops = ov_model.get_ops()
    type_names = [o.get_type_name() for o in ops]
    # The GPTQ unpacking must have been folded away (no runtime bit-shift unpacking).
    assert "BitwiseRightShift" not in type_names
    # ...and the weights must be stored as a packed 4-bit constant.
    four_bit_consts = [o for o in ops
                       if o.get_type_name() == "Constant"
                       and o.get_output_element_type(0) in (Type.i4, Type.u4)]
    assert four_bit_consts, "expected a packed 4-bit (i4/u4) weight constant"


def test_gptq_torch_fused_export_supported():
    """``patch_quantized_for_export`` must accept ``QUANT_TYPE == "torch_fused"``
    rather than raising ``ValueError`` for the unsupported quant type."""
    from openvino.frontend.pytorch.quantized import (
        patch_quantized_for_export, unpatch_quantized_for_export)

    model, _ = _make_torch_fused_gptq_model()

    patch_quantized_for_export(model)  # must not raise
    try:
        assert hasattr(model.linear, "_openvino_quantized_patch_orig_forward")
    finally:
        unpatch_quantized_for_export(model)


# ──────────────────────────────────────────────────────────────────────
#  Tests for dynamo=True auto-patching of quantized models
# ──────────────────────────────────────────────────────────────────────

def test_dynamo_auto_patches_quantized_awq():
    """Verify convert_model(dynamo=True) auto-patches AWQ quantized models."""
    try:
        from awq.modules.linear import WQLinear_GEMM
    except ImportError:
        pytest.skip("awq not installed")

    from openvino import convert_model

    class FakeQuantConfig:
        quant_method = "awq"

    class FakeConfig:
        quantization_config = FakeQuantConfig()

    # Build a model with a WQLinear_GEMM submodule
    class FakeAWQModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = FakeConfig()
            in_f, out_f, w_bit, group_size = 64, 128, 4, 32
            pack_num = 32 // w_bit
            self.linear = WQLinear_GEMM(w_bit, group_size, in_f, out_f, bias=False, dev="cpu")
            # Provide properly shaped fake weights
            self.linear.qweight = torch.nn.Parameter(
                torch.randint(0, 255, (in_f, out_f // pack_num), dtype=torch.int32),
                requires_grad=False)
            self.linear.qzeros = torch.nn.Parameter(
                torch.randint(0, 255, (in_f // group_size, out_f // pack_num), dtype=torch.int32),
                requires_grad=False)
            self.linear.scales = torch.nn.Parameter(
                torch.randn(in_f // group_size, out_f), requires_grad=False)

        def forward(self, x):
            return self.linear(x)

    model = FakeAWQModel()
    example_input = torch.randn(2, 64)
    ov_model = convert_model(model, example_input=[example_input], dynamo=True)
    assert ov_model is not None

    # Verify the model was unpatched (no leftover attributes)
    for _, m in model.named_modules():
        assert not hasattr(m, "_openvino_quantized_patch_orig_forward")

    # Verify model has expected output shape
    assert ov_model.output(0).get_partial_shape()[-1].get_length() == 128


def test_dynamo_auto_patches_gptq_graceful_fallback():
    """Verify convert_model(dynamo=True) handles GPTQ model with plain Linear (no QUANT_TYPE)."""
    from openvino import convert_model

    class FakeQuantConfig:
        quant_method = "gptq"

    class FakeConfig:
        quantization_config = FakeQuantConfig()

    class FakeGPTQModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = FakeConfig()
            self.linear = torch.nn.Linear(4, 2)

        def forward(self, x):
            return self.linear(x)

    model = FakeGPTQModel()
    example_input = torch.randn(2, 4)
    # Model uses plain Linear (no QUANT_TYPE), so GPTQ patching finds
    # nothing to patch and the model exports as-is
    ov_model = convert_model(model, example_input=[example_input], dynamo=True)
    assert ov_model is not None


# ──────────────────────────────────────────────────────────────────────
#  BitNet export pipeline tests
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.skipif(sys.platform.lower().startswith("win"), reason="CVS-174725")
def test_bitnet_export_pipeline():
    """Patch a BitNet model with patch_quantized_for_export, export, convert, verify."""
    from openvino import convert_model, compile_model
    from openvino.frontend.pytorch.quantized import (
        patch_quantized_for_export, unpatch_quantized_for_export)
    from transformers.integrations.bitnet import AutoBitLinear, pack_weights
    from transformers import PretrainedConfig, BitNetQuantConfig

    rng = torch.Generator().manual_seed(42)
    size = (32, 64)

    class BitNetModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = PretrainedConfig(
                quantization_config=BitNetQuantConfig(linear_class="autobitlinear"))
            self.linear = AutoBitLinear(size[0], size[1], bias=True, use_rms_norm=True)
            w = torch.randint(-1, 2, (size[1], size[0]), dtype=torch.float32, generator=rng)
            self.linear.weight = torch.nn.Parameter(w)
            self.linear.original_weight = pack_weights(self.linear.weight.data.clone())

        def forward(self, x):
            return self.linear(x)

    model = BitNetModel()
    x = torch.randn(1, size[0], generator=rng)
    with torch.no_grad():
        res_ref = model(x)

    patch_quantized_for_export(model)
    try:
        with torch.no_grad():
            ep = torch.export.export(model, (x,))
        # Verify custom ops in graph
        ops = [str(n.target) for n in ep.module().graph.nodes if n.op == "call_function"]
        assert "ov_ext.bit_linear.default" in ops

        ov_model = convert_model(ep)
        assert ov_model
        cm = compile_model(ov_model, "CPU", default_cfg)
        res = cm([x.numpy()])
        rtol, atol = 1e-4, 1e-4
        if platform.machine() in ('arm', 'armv7l', 'aarch64', 'arm64', 'ARM64'):
            rtol, atol = 0.5, 0.1
        np.testing.assert_allclose(res[0], res_ref.numpy(), rtol=rtol, atol=atol)
    finally:
        unpatch_quantized_for_export(model)

    # Verify model was unpatched
    for _, m in model.named_modules():
        assert not hasattr(m, "_openvino_quantized_patch_orig_forward")


@pytest.mark.skipif(sys.platform.lower().startswith("win"), reason="CVS-174725")
def test_dynamo_auto_patches_bitnet():
    """Verify convert_model(dynamo=True) auto-patches BitNet quantized models."""
    from openvino import convert_model
    from transformers.integrations.bitnet import AutoBitLinear, pack_weights
    from transformers import PretrainedConfig, BitNetQuantConfig

    rng = torch.Generator().manual_seed(42)
    size = (32, 64)

    class BitNetModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = PretrainedConfig(
                quantization_config=BitNetQuantConfig(linear_class="autobitlinear"))
            self.linear = AutoBitLinear(size[0], size[1], bias=True, use_rms_norm=True)
            w = torch.randint(-1, 2, (size[1], size[0]), dtype=torch.float32, generator=rng)
            self.linear.weight = torch.nn.Parameter(w)
            self.linear.original_weight = pack_weights(self.linear.weight.data.clone())

        def forward(self, x):
            return self.linear(x)

    model = BitNetModel()
    x = torch.randn(1, size[0], generator=rng)
    ov_model = convert_model(model, example_input=[x], dynamo=True)
    assert ov_model is not None

    # Verify the model was unpatched
    for _, m in model.named_modules():
        assert not hasattr(m, "_openvino_quantized_patch_orig_forward")

    # Verify output shape
    assert ov_model.output(0).get_partial_shape()[-1].get_length() == size[1]


def test_dynamo_auto_patches_gptq_converts_without_quantized_ops():
    """Verify convert_model(dynamo=True) with GPTQ produces valid model (no quant ops)."""
    from openvino import convert_model, compile_model

    class FakeQuantConfig:
        quant_method = "gptq"

    class FakeConfig:
        quantization_config = FakeQuantConfig()

    class FakeGPTQModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = FakeConfig()
            self.linear = torch.nn.Linear(16, 8)

        def forward(self, x):
            return self.linear(x)

    model = FakeGPTQModel()
    x = torch.randn(2, 16)
    with torch.no_grad():
        res_ref = model(x)

    # GPTQ patching fails gracefully; model is still exported as plain linear
    ov_model = convert_model(model, example_input=[x], dynamo=True)
    assert ov_model is not None

    # Verify the model was not patched (no leftover attributes)
    for _, m in model.named_modules():
        assert not hasattr(m, "_openvino_quantized_patch_orig_forward")

    # Verify output is numerically correct (plain linear, no quantization)
    cm = compile_model(ov_model, "CPU", default_cfg)
    res = cm([x.numpy()])
    np.testing.assert_allclose(res[0], res_ref.numpy(), atol=1e-5)


@pytest.mark.skipif(sys.platform.lower().startswith("win"), reason="CVS-174725")
def test_dynamo_auto_patches_gptq():
    """Verify convert_model(dynamo=True) auto-patches GPTQ quantized models."""
    try:
        from auto_gptq.nn_modules.qlinear.qlinear_cuda_old import (
            QuantLinear as GPTQQuantLinear)
    except ImportError:
        pytest.skip("auto_gptq not installed")

    from openvino import convert_model

    rng = torch.Generator().manual_seed(42)
    in_features, out_features, group_size, bits = 32, 64, 32, 4
    pack_num = 32 // bits

    class FakeQuantConfig:
        quant_method = "gptq"
        sym = False

    class FakeConfig:
        quantization_config = FakeQuantConfig()

    class GPTQModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = FakeConfig()
            self.linear = GPTQQuantLinear(
                bits, group_size, in_features, out_features, True)
            self.linear.qweight = torch.nn.Parameter(
                torch.randint(0, 2**31, (in_features // pack_num, out_features),
                              dtype=torch.int32, generator=rng),
                requires_grad=False)
            self.linear.qzeros = torch.nn.Parameter(
                torch.randint(0, 2**31, (in_features // group_size,
                              out_features // pack_num),
                              dtype=torch.int32, generator=rng),
                requires_grad=False)
            self.linear.scales = torch.nn.Parameter(
                torch.randn(in_features // group_size, out_features,
                            dtype=torch.float16, generator=rng),
                requires_grad=False)
            self.linear.bias = torch.nn.Parameter(
                torch.randn(out_features, dtype=torch.float16, generator=rng),
                requires_grad=False)

        def forward(self, x):
            return self.linear(x)

    model = GPTQModel()
    x = torch.randn(1, in_features, generator=rng)
    ov_model = convert_model(model, example_input=[x], dynamo=True)
    assert ov_model is not None

    # Verify the model was unpatched
    for _, m in model.named_modules():
        assert not hasattr(m, "_openvino_quantized_patch_orig_forward")

    # Verify output shape
    assert ov_model.output(0).get_partial_shape()[-1].get_length() == out_features


# ──────────────────────────────────────────────────────────────────────
#  compressed-tensors (NeuralMagic) export pipeline tests
# ──────────────────────────────────────────────────────────────────────

def _make_fake_ct_model(in_features=32, out_features=64, group_size=32, symmetric=True):
    """Return ``(model, x, FakeCompressedLinear)`` for compressed-tensors tests.

    The fake module exposes all attributes consumed by
    ``compressed_tensors.build_extensions``:

    * ``weight_packed``       – int32, shape ``[out, in//8]``
    * ``weight_scale``        – float32, shape ``[out, n_groups]``
    * ``weight_zero_point``   – int32, shape ``[out//8, n_groups]`` (asymmetric only)
    * ``quantization_scheme`` – object with ``.weights.num_bits``,
                                ``.weights.symmetric``, ``.weights.strategy``,
                                ``.weights.group_size``
    * ``out_features``        – plain int
    * ``bias``                – None

    The outer ``CTModel`` has ``config.quantization_config.quant_method``
    set to ``"compressed-tensors"`` so that ``detect_quantized_model``
    returns the right type.
    """
    rng = torch.Generator().manual_seed(0)
    n_groups = in_features // group_size
    _group_size = group_size  # captured before class definition to avoid class-scope NameError
    _symmetric = symmetric

    class FakeWeightArgs:
        num_bits = 4
        type = "int"
        symmetric = _symmetric
        strategy = "group"
        group_size = _group_size

    class FakeScheme:
        weights = FakeWeightArgs()
        format = "pack-quantized"

    class FakeQuantConfig:
        quant_method = "compressed-tensors"

    class FakeConfig:
        quantization_config = FakeQuantConfig()

    class FakeCompressedLinear(torch.nn.Module):
        """Minimal stand-in for ``compressed_tensors.linear.CompressedLinear``."""

        def __init__(self):
            super().__init__()
            self.out_features = out_features
            self.in_features = in_features
            self.register_buffer(
                "weight_packed",
                torch.randint(
                    -(2 ** 31), 2 ** 31,
                    (out_features, in_features // 8),
                    dtype=torch.int32,
                    generator=rng,
                ),
            )
            self.register_buffer(
                "weight_scale",
                torch.randn(out_features, n_groups, dtype=torch.float32, generator=rng),
            )
            if not _symmetric:
                self.register_buffer(
                    "weight_zero_point",
                    torch.randint(
                        -(2 ** 31), 2 ** 31,
                        (out_features // 8, n_groups),
                        dtype=torch.int32,
                        generator=rng,
                    ),
                )
            self.quantization_scheme = FakeScheme()
            self.bias = None

        def forward(self, x):
            return torch.zeros(*x.shape[:-1], self.out_features, dtype=x.dtype)

    class CTModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = FakeConfig()
            self.linear = FakeCompressedLinear()

        def forward(self, x):
            return self.linear(x)

    model = CTModel()
    x = torch.randn(2, in_features, generator=rng)
    return model, x, FakeCompressedLinear


def _make_fake_ct_embedding_model(num_embeddings=64, embedding_dim=32, group_size=32,
                                  symmetric=True, ct_format="pack-quantized"):
    """Return ``(model, idx)`` with a pack-quantized ``nn.Embedding``.

    Mirrors the modern (>= 0.17) layout: a plain ``nn.Embedding`` carrying
    ``weight_packed`` / ``weight_scale`` (+ ``weight_zero_point`` when asymmetric)
    and a ``quantization_scheme`` with ``format`` set. ``ct_format`` can be
    overridden to exercise the unsupported-config error path.
    """
    rng = torch.Generator().manual_seed(0)
    n_groups = embedding_dim // group_size
    _group_size, _symmetric, _fmt = group_size, symmetric, ct_format

    class FakeWeightArgs:
        num_bits = 4
        type = "int"
        symmetric = _symmetric
        strategy = "group"
        group_size = _group_size

    class FakeScheme:
        weights = FakeWeightArgs()
        format = _fmt

    class FakeQuantConfig:
        quant_method = "compressed-tensors"

    class FakeConfig:
        quantization_config = FakeQuantConfig()

    def _make_embedding():
        # Modern CT layer is a *plain* nn.Embedding (matched by exact class), with
        # the dense weight replaced by packed buffers + a quantization_scheme.
        emb = torch.nn.Embedding(num_embeddings, embedding_dim)
        del emb.weight
        emb.register_buffer("weight_packed", torch.randint(
            -(2 ** 31), 2 ** 31, (num_embeddings, embedding_dim // 8),
            dtype=torch.int32, generator=rng))
        emb.register_buffer("weight_scale", torch.randn(
            num_embeddings, n_groups, dtype=torch.float32, generator=rng))
        if not _symmetric:
            emb.register_buffer("weight_zero_point", torch.randint(
                -(2 ** 31), 2 ** 31, (num_embeddings // 8, n_groups),
                dtype=torch.int32, generator=rng))
        emb.quantization_scheme = FakeScheme()
        # Placeholder forward so tracing produces a valid result before patching.
        emb.forward = lambda idx: torch.zeros(*idx.shape, embedding_dim, dtype=torch.float32)
        return emb

    class CTModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = FakeConfig()
            self.emb = _make_embedding()

        def forward(self, idx):
            return self.emb(idx)

    return CTModel(), torch.randint(0, num_embeddings, (2, 4))


def _inject_fake_ct_module(fake_linear_class):
    """Inject a stub ``compressed_tensors`` package into ``sys.modules`` so that
    ``compressed_tensors.build_extensions`` resolves ``CompressedLinear`` to
    ``fake_linear_class``.

    Returns a dict of the previous ``sys.modules`` state for the touched keys so
    the caller can restore it (pass to ``_restore_ct_modules``).
    """
    import types
    _CT_KEYS = [
        "compressed_tensors",
        "compressed_tensors.linear",
        "compressed_tensors.linear.compressed_linear",
    ]
    prior = {k: sys.modules.get(k) for k in _CT_KEYS}

    fake_ct_pkg = prior["compressed_tensors"] or types.ModuleType("compressed_tensors")
    fake_linear_mod = types.ModuleType("compressed_tensors.linear.compressed_linear")
    fake_linear_mod.CompressedLinear = fake_linear_class
    sys.modules.setdefault("compressed_tensors", fake_ct_pkg)
    sys.modules["compressed_tensors.linear"] = types.ModuleType("compressed_tensors.linear")
    sys.modules["compressed_tensors.linear.compressed_linear"] = fake_linear_mod
    return prior


def _restore_ct_modules(prior):
    """Restore ``sys.modules`` entries saved by ``_inject_fake_ct_module``."""
    for key, value in prior.items():
        if value is None:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = value


def test_compressed_tensors_build_extensions_returns_non_empty():
    """``build_extensions()`` returns a non-empty dict keyed by ``CompressedLinear``."""
    from openvino.frontend.pytorch.compressed_tensors import build_extensions
    from openvino.frontend.pytorch import ModuleExtension

    _, _, FakeCompressedLinear = _make_fake_ct_model()
    prior = _inject_fake_ct_module(FakeCompressedLinear)
    try:
        extensions = build_extensions(for_export=False)
        assert extensions, "build_extensions() returned an empty dict"
        assert FakeCompressedLinear in extensions, \
            "CompressedLinear class not in extensions dict"
        assert isinstance(extensions[FakeCompressedLinear], ModuleExtension)
    finally:
        _restore_ct_modules(prior)


def test_compressed_tensors_convert_keeps_u4():
    """TorchScript conversion of a compressed-tensors model must keep 4-bit
    (i4/u4) weight constants — weights must NOT be decompressed to float.

    The ``TorchScriptPythonDecoder`` auto-detects the quant type via
    ``detect_quantized_model`` and patches the model internally, so no manual
    ``patch_model`` call is needed here.
    """
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model, x, FakeCompressedLinear = _make_fake_ct_model()
    prior = _inject_fake_ct_module(FakeCompressedLinear)
    try:
        decoder = TorchScriptPythonDecoder(model, example_input=(x,))
        fe = FrontEndManager().load_by_framework("pytorch")
        ov_model = fe.convert(fe.load(decoder))
        assert ov_model is not None

        four_bit_consts = [
            op for op in ov_model.get_ops()
            if op.get_type_name() == "Constant"
            and op.get_output_element_type(0) in (Type.i4, Type.u4)
        ]
        assert four_bit_consts, \
            "Expected a packed 4-bit (i4/u4) weight constant in the OV model"
    finally:
        _restore_ct_modules(prior)


@pytest.mark.skipif(sys.platform.lower().startswith("win"), reason="CVS-174725")
def test_compressed_tensors_export_pipeline():
    """``patch_quantized_for_export`` + ``torch.export`` + ``convert_model``
    must produce a valid OV model and preserve ``ov_ext.ct_gemm`` in the
    exported graph."""
    from openvino import convert_model, compile_model
    from openvino.frontend.pytorch.quantized import (
        patch_quantized_for_export, unpatch_quantized_for_export)
    import openvino.frontend.pytorch.ov_custom_ops  # noqa: F401

    model, x, FakeCompressedLinear = _make_fake_ct_model()
    prior = _inject_fake_ct_module(FakeCompressedLinear)
    try:
        patch_quantized_for_export(model)
        try:
            with torch.no_grad():
                ep = torch.export.export(model, (x,))

            ops = [str(n.target) for n in ep.module().graph.nodes if n.op == "call_function"]
            assert "ov_ext.ct_gemm.default" in ops, \
                f"ov_ext.ct_gemm not found in exported graph. Ops: {ops}"

            ov_model = convert_model(ep)
            assert ov_model is not None
            cm = compile_model(ov_model, "CPU", default_cfg)
            res = cm([x.numpy()])
            assert res[0].shape == (2, 64)
        finally:
            unpatch_quantized_for_export(model)

        for _, m in model.named_modules():
            assert not hasattr(m, "_openvino_quantized_patch_orig_forward")
    finally:
        _restore_ct_modules(prior)


def test_dynamo_auto_patches_compressed_tensors():
    """``convert_model(dynamo=True)`` must auto-patch a compressed-tensors model
    and produce a valid OV model with the expected output shape."""
    from openvino import convert_model

    model, x, FakeCompressedLinear = _make_fake_ct_model()
    prior = _inject_fake_ct_module(FakeCompressedLinear)
    try:
        ov_model = convert_model(model, example_input=[x], dynamo=True)
        assert ov_model is not None

        for _, m in model.named_modules():
            assert not hasattr(m, "_openvino_quantized_patch_orig_forward")

        assert ov_model.output(0).get_partial_shape()[-1].get_length() == 64
    finally:
        _restore_ct_modules(prior)


def test_compressed_tensors_convert_asym_keeps_u4():
    """TorchScript conversion of an asymmetric compressed-tensors model must
    keep u4 weight constants — the zero-point and packed weights must NOT be
    decompressed to float.
    """
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model, x, FakeCompressedLinear = _make_fake_ct_model(symmetric=False)
    prior = _inject_fake_ct_module(FakeCompressedLinear)
    try:
        decoder = TorchScriptPythonDecoder(model, example_input=(x,))
        fe = FrontEndManager().load_by_framework("pytorch")
        ov_model = fe.convert(fe.load(decoder))
        assert ov_model is not None

        u4_consts = [
            op for op in ov_model.get_ops()
            if op.get_type_name() == "Constant"
            and op.get_output_element_type(0) == Type.u4
        ]
        assert u4_consts, \
            "Expected u4 weight constants in the OV model for asymmetric CT gemm"
    finally:
        _restore_ct_modules(prior)


def test_compressed_tensors_embedding_keeps_i4():
    """A pack-quantized ``nn.Embedding`` must convert to a Gather over an i4
    weight constant — the embedding table must NOT be decompressed to float."""
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model, idx = _make_fake_ct_embedding_model()
    prior = _inject_fake_ct_module(torch.nn.Linear)  # embedding path needs only the CT pkg present
    try:
        decoder = TorchScriptPythonDecoder(model, example_input=(idx,))
        fe = FrontEndManager().load_by_framework("pytorch")
        ov_model = fe.convert(fe.load(decoder))
        assert ov_model is not None

        op_types = [op.get_type_name() for op in ov_model.get_ops()]
        assert "Gather" in op_types, "Expected a Gather for the embedding lookup"
        four_bit_consts = [
            op for op in ov_model.get_ops()
            if op.get_type_name() == "Constant"
            and op.get_output_element_type(0) in (Type.i4, Type.u4)
        ]
        assert four_bit_consts, "Expected a packed 4-bit weight constant for CT embedding"
    finally:
        _restore_ct_modules(prior)


def test_compressed_tensors_unsupported_format_raises():
    """An unsupported compressed-tensors format must raise (never silently export
    the module as dense float)."""
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model, idx = _make_fake_ct_embedding_model(ct_format="nvfp4-pack-quantized")
    prior = _inject_fake_ct_module(torch.nn.Linear)
    try:
        with pytest.raises(Exception, match="nvfp4-pack-quantized"):
            decoder = TorchScriptPythonDecoder(model, example_input=(idx,))
            fe = FrontEndManager().load_by_framework("pytorch")
            fe.convert(fe.load(decoder))
    finally:
        _restore_ct_modules(prior)


def test_compressed_tensors_missing_format_still_converts():
    """A valid pack-quantized module whose ``quantization_scheme.format`` is None
    (the plain model-load path, older CT, and the legacy CompressedLinear path all
    leave it unset) must still convert — the format check is lenient when unset."""
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    model, idx = _make_fake_ct_embedding_model(ct_format=None)
    prior = _inject_fake_ct_module(torch.nn.Linear)
    try:
        decoder = TorchScriptPythonDecoder(model, example_input=(idx,))
        fe = FrontEndManager().load_by_framework("pytorch")
        ov_model = fe.convert(fe.load(decoder))
        assert ov_model is not None

        four_bit_consts = [
            op for op in ov_model.get_ops()
            if op.get_type_name() == "Constant"
            and op.get_output_element_type(0) in (Type.i4, Type.u4)
        ]
        assert four_bit_consts, "Expected a packed 4-bit weight constant when format is None"
    finally:
        _restore_ct_modules(prior)


class _Fn(torch.nn.Module):
    """A stateless module around `fn`."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


class _Bf16Linear(torch.nn.Module):
    """A bf16 Linear (large weight, small bias), optionally followed by `then(y, x)`."""

    def __init__(self, out_features=64, then=None):
        super().__init__()
        self.linear = torch.nn.Linear(64, out_features, dtype=torch.bfloat16)
        self.then = then

    def forward(self, x):
        y = self.linear(x)
        return self.then(y, x) if self.then else y


def _convert_fx(module, example, default_float_type):
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder

    with torch.no_grad():
        ep = torch.export.export(module.eval(), (example,))
    # Keep the decoder referenced until convert() is done: the frontend calls back into it.
    decoder = TorchFXPythonDecoder(ep.module(), default_float_type=default_float_type)
    fe = FrontEndManager().load_by_framework("pytorch")
    return fe.convert(fe.load(decoder))


_BF16_X = torch.randn(2, 64, dtype=torch.bfloat16)
_F32_X = torch.randn(2, 8)


def _ops_of_type(ov_model, op_type):
    return [op for op in ov_model.get_ordered_ops() if op.get_type_name() == op_type]


def _narrow_ops(ov_model, skip):
    return [op.get_type_name() for op in ov_model.get_ordered_ops()
            if op.get_type_name() not in skip and op.get_output_element_type(0) in (Type.bf16, Type.f16)]


def _output_names(ov_model):
    return [sorted(o.get_names()) for o in ov_model.outputs]


@pytest.mark.parametrize("default_float_type", [None, torch.float32], ids=["not_given", "f32"])
def test_canonicalize_float_precision_is_opt_in(default_float_type):
    ov_model = _convert_fx(_Bf16Linear(), _BF16_X, default_float_type)
    assert [op.get_output_element_type(0) for op in _ops_of_type(ov_model, "MatMul")] == [Type.bf16]
    assert not ov_model.has_rt_info("default_float_type")


def test_decoder_default_float_type():
    """Shared by the TorchScript and FX decoders: f32 unless given."""
    from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder
    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder

    with torch.no_grad():
        gm = torch.export.export(_Bf16Linear().eval(), (_BF16_X,)).module()

    def ts_decoder(**kwargs):
        return TorchScriptPythonDecoder(_Bf16Linear().eval(), example_input=(_BF16_X,), **kwargs)

    for make in (lambda **kw: TorchFXPythonDecoder(gm, **kw), ts_decoder):
        assert make().get_default_float_type() == Type.f32
        assert make(default_float_type=torch.bfloat16).get_default_float_type() == Type.bf16
        assert make(default_float_type=Type.f16).get_default_float_type() == Type.f16
        with pytest.raises(ValueError):
            make(default_float_type=torch.int32)


def test_canonicalize_float_precision():
    """f32 activations, the large weight kept bf16 behind a Convert, the small bias folded to f32, bf16 I/O."""
    ov_model = _convert_fx(_Bf16Linear(), _BF16_X, torch.bfloat16)
    assert ov_model.get_rt_info("default_float_type").astype(str) == "bf16"
    assert [op.get_output_element_type(0) for op in _ops_of_type(ov_model, "MatMul")] == [Type.f32]
    assert ov_model.inputs[0].get_element_type() == Type.bf16
    assert ov_model.outputs[0].get_element_type() == Type.bf16
    weight_converts = [op for op in _ops_of_type(ov_model, "Convert")
                       if op.input_value(0).get_node().get_type_name() == "Constant"]
    assert len(weight_converts) == 1
    assert weight_converts[0].input_value(0).get_element_type() == Type.bf16
    assert weight_converts[0].input_value(0).get_shape() == [64, 64]
    assert any(op.get_element_type() == Type.f32 and op.get_shape() == [64]
               for op in _ops_of_type(ov_model, "Constant"))


class _Bf16Passthrough(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.randn(128, 64, dtype=torch.bfloat16))

    def forward(self, x):
        return x, self.w, x @ self.w.t()


class _F32CastToBf16SmallWeight(torch.nn.Module):
    """A bf16 weight small enough (<= 1024 elements) not to be read through."""

    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.randn(8, 8, dtype=torch.bfloat16))

    def forward(self, x):
        return x.to(torch.bfloat16) @ self.w


@pytest.mark.parametrize("module, example, n_outputs", [
    (_Bf16Passthrough(), _BF16_X, 3),
    (_Fn(lambda x: (torch.relu(x.to(torch.bfloat16)),) * 2 + (x.to(torch.bfloat16) * 2,)), _F32_X, 3),
], ids=["passthrough", "shared"])
def test_canonicalize_float_precision_keeps_output_names_and_types(module, example, n_outputs):
    """Results fed by a Parameter, a Constant or one shared tensor keep their bf16 type and tensor names."""
    canonical = _convert_fx(module, example, torch.bfloat16)
    assert [o.get_element_type() for o in canonical.outputs] == [Type.bf16] * n_outputs
    assert all(_output_names(canonical)), f"outputs lost their names: {_output_names(canonical)}"
    assert _output_names(canonical) == _output_names(_convert_fx(module, example, None))


@pytest.mark.parametrize("module", [_Fn(lambda x: torch.relu(x.to(torch.bfloat16))), _F32CastToBf16SmallWeight()],
                         ids=["relu", "small_weight"])
def test_canonicalize_float_precision_restores_outputs_without_narrow_inputs(module):
    ov_model = _convert_fx(module, _F32_X, torch.bfloat16)
    assert ov_model.inputs[0].get_element_type() == Type.f32
    assert ov_model.outputs[0].get_element_type() == Type.bf16


def test_canonicalize_float_precision_leaves_f32_model_unchanged():
    module = _Fn(lambda x: torch.relu(x) + 1.0)
    expected, canonical = _convert_fx(module, _F32_X, None), _convert_fx(module, _F32_X, torch.bfloat16)

    def summary(m):
        return [(op.get_type_name(), op.get_output_element_type(0)) for op in m.get_ordered_ops()]
    assert summary(canonical) == summary(expected)
    assert _output_names(canonical) == _output_names(expected)


def _bf16_round_then_int(x):
    return x.to(torch.bfloat16).to(torch.int32)


def _bf16_round_compare(x):
    y = x.to(torch.bfloat16)
    return y >= 2.0, (y * 2).to(torch.float32)


def _bf16_round_transpose_widen_floor(x):
    y = x.to(torch.bfloat16).t().float()
    return y.floor(), y * 2


_ROUNDING_X = torch.tensor([[1.999, 2.996, -0.001, 255.5]])
# case -> (fn, input); the expected values are the bf16 roundings, e.g. 1.999 -> 2 and 257 -> 256.
_ROUNDING_CASES = {
    "f32_source": (_bf16_round_then_int, torch.tensor([[1.999, 2.996, 255.5, -1.999, 0.4, 7.97, 100.9, -3.999]])),
    "int_source": (_bf16_round_then_int, torch.tensor([[257, 513, 1025, 7, -257, 2049, 255, 0]], dtype=torch.int32)),
    "f16_source": (_bf16_round_then_int,
                   torch.tensor([[1.9990234375, 3.998046875, 1.5, -1.9990234375]], dtype=torch.float16)),
    "floor": (lambda x: x.to(torch.bfloat16).floor().to(torch.int32), _ROUNDING_X),
    # Float math reading the rounding cast is retyped to f32 and reads the unrounded value as before.
    "compare": (_bf16_round_compare, torch.tensor([[1.999, 2.0, 1.9, 2.004]])),
    # 1.999 and 2.0 tie in bf16, so the first one wins.
    "argmax": (lambda x: x.to(torch.bfloat16).argmax(-1), torch.tensor([[1.999, 2.0, 0.5], [0.1, 0.2, 0.3]])),
    "arange": (lambda x: torch.arange(256, 266, dtype=torch.bfloat16).to(torch.int64) + x,
               torch.zeros(10, dtype=torch.int64)),
    "widen_int": (lambda x: x.to(torch.bfloat16).float().to(torch.int32), _ROUNDING_X),
    "reshape_int": (lambda x: x.to(torch.bfloat16).reshape(-1)[1:].to(torch.int32), _ROUNDING_X),
    "transpose_widen_floor": (_bf16_round_transpose_widen_floor, _ROUNDING_X),
}


@pytest.mark.parametrize("case", list(_ROUNDING_CASES))
def test_canonicalize_float_precision_keeps_rounding_before_sensitive_consumer(case):
    """A bf16 rounding point feeding an integer, boolean or step result keeps its rounding; float math stays f32."""
    from openvino import Core

    fn, x = _ROUNDING_CASES[case]
    module = _Fn(fn)
    ov_model = _convert_fx(module, x, torch.bfloat16)
    got = Core().compile_model(ov_model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})(x.numpy())
    expected = module(x)
    expected = expected if isinstance(expected, tuple) else (expected,)
    for i, exp in enumerate(expected):
        if exp.is_floating_point():
            assert np.allclose(got[i], exp.numpy(), rtol=1e-2), f"output {i}: {got[i]} vs {exp.numpy()}"
        else:
            assert np.array_equal(got[i], exp.numpy()), f"output {i}: {got[i]} vs {exp.numpy()}"
    assert _narrow_ops(ov_model, ("Parameter", "Convert")) == []


@pytest.mark.parametrize("then", [
    lambda y, x: y * torch.arange(64, dtype=torch.bfloat16),
    lambda y, x: y @ torch.eye(64, dtype=torch.bfloat16),
    lambda y, x: y * torch.bernoulli(torch.full_like(x, 0.5)),
], ids=["range", "eye", "random_uniform"])
def test_canonicalize_float_precision_attribute_typed_ops(then):
    """Range, Eye and RandomUniform (from aten.bernoulli) carry their output type as an attribute; retype them too."""
    ov_model = _convert_fx(_Bf16Linear(then=then), _BF16_X, torch.bfloat16)
    assert {"Range", "Eye", "RandomUniform"} & {op.get_type_name() for op in ov_model.get_ordered_ops()}
    assert ov_model.outputs[0].get_element_type() == Type.bf16
    assert _narrow_ops(ov_model, ("Constant", "Parameter", "Result", "Convert")) == []


def test_canonicalize_float_precision_bias_then_add(tmp_path):
    """FC -> Add(bias) -> Add(const): an IR round trip keeps the Convert marks, and CPU keeps the bias."""
    import copy
    from openvino import Core, Tensor, Shape, serialize

    torch.manual_seed(0)
    module = _Bf16Linear(2048, then=lambda y, x: y + torch.arange(2048, dtype=torch.bfloat16) / 2048)
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    ov_model = _convert_fx(module, x, torch.bfloat16)

    xml_path = str(tmp_path / "model.xml")
    serialize(ov_model, xml_path, str(tmp_path / "model.bin"))

    def convert_marks(model):
        return sorted(sorted(op.get_rt_info().keys()) for op in _ops_of_type(model, "Convert")
                      if op.input_value(0).get_node().get_type_name() == "Constant")
    assert convert_marks(ov_model) == convert_marks(Core().read_model(xml_path))
    assert ["decompression_0"] in convert_marks(ov_model)

    linear = copy.deepcopy(module.linear).double()
    with torch.no_grad():
        expected = (linear(x.double()) + torch.arange(2048, dtype=torch.float64) / 2048).numpy()
    tensor = Tensor(Type.bf16, Shape([2, 64]))
    tensor.data[...] = x.view(torch.int16).numpy().view(np.float16)
    result = Core().compile_model(ov_model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})([tensor])[0]
    result = (result.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    # A dropped bias is off by its magnitude (~0.125); bf16 rounding alone stays below 0.02.
    assert np.abs(result - expected).max() < 0.05
