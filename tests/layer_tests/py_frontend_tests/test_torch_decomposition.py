# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Conversion of exported operators which have no translator but have a PyTorch decomposition."""

import io
import operator
from unittest.mock import patch

import numpy as np
import openvino as ov
import pytest
import torch
import torch.nn.functional as F
from openvino.frontend import FrontEndManager, OpConversionFailure
from openvino.frontend.pytorch import ConversionExtension, fx_decoder, op_decomposition
from openvino.frontend.pytorch.fx_decoder import TorchFXPythonDecoder


pytestmark = pytest.mark.precommit


class Op(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *args):
        return self.function(*args)


def _export(function, inputs, dynamic_shapes=None):
    dynamic_shapes = (dynamic_shapes,) if dynamic_shapes is not None else None
    return torch.export.export(Op(function).eval(), inputs, dynamic_shapes=dynamic_shapes)


def _targets(exported):
    return {str(node.target) for node in exported.graph.nodes if node.op == "call_function"}


def _compare(model, function, inputs):
    # In-place operations must not change the data shared by the two runs.
    expected = function(*(value.clone() for value in inputs))
    expected = expected if isinstance(expected, (tuple, list)) else (expected,)
    # Snippets give unstable results for the subgraph of the native aten::log1p translator, which some decompositions
    # use. These tests validate the conversion, so they do not depend on this CPU optimization or on
    # the default inference precision, which is lower than f32 on some CPUs.
    compiled = ov.compile_model(model, "CPU", {"SNIPPETS_MODE": "DISABLE", "INFERENCE_PRECISION_HINT": "f32"})
    actual = compiled([value.clone().numpy() for value in inputs])
    assert len(actual) == len(expected)
    for index, value in enumerate(expected):
        assert actual[index].shape == tuple(value.shape)
        np.testing.assert_allclose(actual[index], value.numpy(), rtol=1e-4, atol=1e-5)


def _randn(*shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(len(shape)))


def _rand(*shape):
    return torch.rand(shape, generator=torch.Generator().manual_seed(len(shape))) * 0.9 + 0.05


_WITH_NAN = torch.tensor([[1.0, float("nan"), 3.0], [float("nan"), 5.0, -6.0]])
_LABELS = torch.tensor([0, 4, 2, 1])


@pytest.mark.parametrize(("op", "function", "inputs"), [
    ("aten.cross_entropy_loss", F.cross_entropy, (_randn(4, 5), _LABELS)),
    ("aten.nll_loss", lambda x, y: F.nll_loss(F.log_softmax(x, -1), y), (_randn(4, 5), _LABELS)),
    ("aten.mse_loss", F.mse_loss, (_randn(4, 5), _rand(4, 5))),
    ("aten.huber_loss", F.huber_loss, (_randn(4, 5), _rand(4, 5))),
    ("aten.kl_div", lambda x, y: F.kl_div(x, y, reduction="batchmean"), (_randn(4, 5), _rand(4, 5))),
    ("aten.binary_cross_entropy", F.binary_cross_entropy, (_rand(4, 3), _rand(4, 3))),
    ("aten.quantile", lambda x: torch.quantile(x, 0.3, dim=1), (_randn(3, 7),)),
    ("aten.nansum", lambda x: torch.nansum(x, dim=1), (_WITH_NAN,)),
    ("aten.nanmean", lambda x: torch.nanmean(x, dim=1), (_WITH_NAN,)),
    ("aten.threshold", lambda x: F.threshold(x, 0.3, -5.0), (_randn(3, 6),)),
    ("aten.logit", lambda x: torch.logit(x, eps=1e-3), (_rand(3, 4),)),
    ("aten.float_power", lambda x: torch.float_power(x, 2.5), (_rand(3),)),
    ("aten.cartesian_prod", torch.cartesian_prod, (_randn(3), _rand(2))),
    ("aten.renorm", lambda x: torch.renorm(x, 2, 0, 1.0), (_randn(3, 4),)),
], ids=lambda value: value if isinstance(value, str) else "")
def test_operator_without_translator(op, function, inputs):
    exported = _export(function, inputs)
    assert any(target.startswith(op) for target in _targets(exported))
    nodes_before = [str(node) for node in exported.graph.nodes]
    _compare(ov.convert_model(exported), function, inputs)
    assert [str(node) for node in exported.graph.nodes] == nodes_before


def test_dynamic_dimension_is_not_specialized():
    batch = torch.export.Dim("batch", min=2, max=64)
    inputs = (_randn(4, 5), _LABELS)
    exported = _export(F.cross_entropy, inputs, ({0: batch}, {0: batch}))
    model = ov.convert_model(exported)
    assert model.input(0).partial_shape[0].is_dynamic
    for size in (2, 7):
        _compare(model, F.cross_entropy, (_randn(size, 5), torch.arange(size) % 5))


def test_dynamic_number_of_elements():
    def function(x, y):
        return torch.column_stack([x, y])

    size = torch.export.Dim("size", min=2, max=64)
    model = ov.convert_model(_export(function, (_randn(3), _rand(3)), ({0: size}, {0: size})))
    for elements in (2, 9):
        _compare(model, function, (_randn(elements), _rand(elements)))


def test_new_shape_guard_is_rejected():
    def shape_dependent(x):
        return x * 2 if x.shape[0] > 3 else x

    batch = torch.export.Dim("batch", min=2)
    exported = _export(lambda x: F.threshold(x, 0.3, -5.0), (_randn(4, 4),), ({0: batch},))
    with patch.object(op_decomposition, "_get_decomposition", return_value=lambda x, *args: shape_dependent(x)):
        with pytest.raises(OpConversionFailure, match="run_decompositions"):
            ov.convert_model(exported)


def test_supported_operators_are_not_decomposed():
    # scaled_dot_product_attention, gelu and layer_norm have both a translator and a decomposition.
    def function(x):
        return F.gelu(F.layer_norm(F.scaled_dot_product_attention(x, x, x), (8,)))

    exported = _export(function, (_randn(2, 4, 8),))
    with patch.object(fx_decoder, "trace_decomposition", side_effect=AssertionError("decomposed")) as trace:
        ov.convert_model(exported)
    trace.assert_not_called()


def test_conversion_extension_is_preferred():
    def convert(context):
        return ov.opset10.relu(context.get_input(0)).outputs()

    exported = _export(lambda x: F.threshold(x, 0.3, -5.0), (_randn(3, 6),))
    for name in ("aten.threshold.default", "aten::threshold"):
        with patch.object(fx_decoder, "trace_decomposition", side_effect=AssertionError("decomposed")):
            model = ov.convert_model(exported, extension=[ConversionExtension(name, convert)])
        assert "Relu" in {node.get_type_name() for node in model.get_ops()}


def test_inplace_operator_updates_base_of_view():
    def function(x):
        y = x + 1
        F.threshold_(y[:, 1:3], 0.9, -5.0)
        return y

    exported = _export(function, (_randn(3, 6),))
    assert "aten.threshold_.default" in _targets(exported)
    _compare(ov.convert_model(exported), function, (_randn(3, 6),))


def _mutate_view(y):
    torch.atleast_3d(y).mul_(2)
    return y


def _mutate_base(y):
    view = torch.atleast_3d(y)
    y.mul_(2)
    return view


def _mutate_returned_operand(y):
    torch.atleast_2d([y])[0].mul_(2)
    return y


def _mutate_view_in_list(y):
    torch.atleast_3d([y, y + 1])[0].mul_(2)
    return y


def _mutate_split_element(y):
    y.hsplit(2)[0].fill_(0.0)
    return y


def _mutate_base_of_split(y):
    parts = torch.vsplit(y, 2)
    y.mul_(3)
    return parts[1]


def _mutate_slice_after_inplace_operator(y):
    part = y[:, 1:3]
    F.threshold_(part, 0.9, -5.0)
    part.mul_(3)
    return y


def _mutate_base_after_inplace_operator(y):
    part = y[1:]
    F.threshold_(part, 0.9, -5.0)
    y.mul_(2)
    return y, part


def _mutate_view_created_without_grad(y):
    with torch.no_grad():
        view = torch.atleast_3d(y)
    view.mul_(2)
    return y


@pytest.mark.parametrize("mutate", [
    _mutate_view, _mutate_base, _mutate_returned_operand, _mutate_view_in_list, _mutate_split_element,
    _mutate_base_of_split, _mutate_slice_after_inplace_operator, _mutate_base_after_inplace_operator,
    _mutate_view_created_without_grad,
], ids=lambda mutate: mutate.__name__)
def test_aliases_of_decomposed_operator(mutate):
    def function(x):
        return mutate(x + 1)

    with patch.object(fx_decoder, "trace_decomposition", wraps=fx_decoder.trace_decomposition) as trace:
        model = ov.convert_model(_export(function, (_randn(4, 6),)))
    trace.assert_called()
    _compare(model, function, (_randn(4, 6),))


@pytest.mark.parametrize("mutate", [_mutate_view, _mutate_base, _mutate_split_element],
                         ids=lambda mutate: mutate.__name__)
def test_aliases_of_deserialized_operator(mutate):
    def function(x):
        return mutate(x + 1)

    # Values in metadata of a loaded program do not share storages.
    buffer = io.BytesIO()
    torch.export.save(_export(function, (_randn(4, 6),)), buffer)
    buffer.seek(0)
    _compare(ov.convert_model(torch.export.load(buffer)), function, (_randn(4, 6),))


def test_result_does_not_alias_operand():
    def function(x):
        y = x + 1
        z = F.threshold(y, 0.3, -5.0)
        z.mul_(2)
        return y, z

    _compare(ov.convert_model(_export(function, (_randn(3, 6),))), function, (_randn(3, 6),))


def test_multiple_outputs():
    def function(x):
        first, second = torch.gradient(x)
        return first + 1, second

    exported = _export(function, (_randn(4, 5),))
    assert any(target.startswith("aten.gradient") for target in _targets(exported))
    _compare(ov.convert_model(exported), function, (_randn(4, 5),))


@pytest.mark.parametrize("index", [0, 1])
def test_index_of_tensor_result(index):
    # Graph transformations may use operator.getitem to index a tensor, while torch.export uses aten.select.
    module = _export(lambda x: F.threshold(x, 0.3, -5.0), (_randn(3, 6),)).module()
    threshold = next(node for node in module.graph.nodes if str(node.target).startswith("aten.threshold"))
    output = module.graph.output_node()
    with module.graph.inserting_before(output):
        item = module.graph.call_function(operator.getitem, (threshold, index))
    item.meta["val"] = threshold.meta["val"][index]
    output.replace_input_with(threshold, item)
    module.recompile()

    frontend = FrontEndManager().load_by_framework("pytorch")
    decoder = TorchFXPythonDecoder(module)
    model = frontend.convert(frontend.load(decoder))
    _compare(model, lambda x: F.threshold(x, 0.3, -5.0)[index], (_randn(3, 6),))


def test_repeated_conversion_of_input_model():
    def function(x):
        y = x + 1
        F.threshold_(y, 0.9, -5.0)
        y.mul_(2)
        return y

    frontend = FrontEndManager().load_by_framework("pytorch")
    decoder = TorchFXPythonDecoder.from_exported_program(_export(function, (_randn(3, 6),)))
    input_model = frontend.load(decoder)
    operations = []
    node_counts = []
    with patch.object(fx_decoder, "trace_decomposition", wraps=fx_decoder.trace_decomposition) as trace:
        for _ in range(3):
            model = frontend.convert(input_model)
            operations.append([node.get_type_name() for node in model.get_ordered_ops()])
            node_counts.append(len(decoder._nodes))
            _compare(model, function, (_randn(3, 6),))
    assert operations[1:] == operations[:1] * 2
    assert node_counts[1:] == node_counts[:1] * 2
    trace.assert_called_once()


def _return_input(x):
    return {"result": torch.atleast_2d(x)}


def _return_intermediate(x):
    return {"result": torch.atleast_2d(x + 1)}


def _return_list_element(x):
    return {"result": torch.atleast_2d([x, x + 1])[0]}


def _return_input_twice(x):
    return {"first": torch.atleast_2d(x), "second": torch.atleast_3d(x[None])[0], "third": x * 2}


def _return_intermediate_twice(x):
    y = x + 1
    return {"first": y.detach(), "second": torch.atleast_2d(y)}


def _return_inplace_result(x):
    return {"result": F.threshold_(x + 1, 0.9, -5.0)}


def _return_mutated_alias(x):
    y = x + 1
    result = torch.atleast_2d(y)
    result.mul_(2)
    return {"result": result, "base": y * 3}


def _return_alias_of_mutated_base(x):
    y = x + 1
    result = torch.atleast_2d(y)
    y.mul_(2)
    return {"result": result, "base": y * 3}


def _return_reshaped_view_of_mutated_base(x):
    y = x + 1
    result = torch.atleast_3d(y)
    y.mul_(2)
    return {"result": result, "base": y}


def _return_native_view_of_mutated_base(x):
    y = x + 1
    result = y.unsqueeze(0)
    y.mul_(2)
    return {"result": result}


def _return_non_ascii_name(x):
    return {"\u00e9tiquette": torch.atleast_2d(x), "\u7d50\u679c": torch.atleast_2d(x + 1)}


def _return_numeric_names(x):
    # These names look like tensor ids, which the frontend uses during conversion.
    return {"0": torch.atleast_2d(x), "1": torch.atleast_2d(x + 1), "2_3": x * 2, "!": x * 3}


@pytest.mark.parametrize("function", [
    _return_input, _return_intermediate, _return_list_element, _return_input_twice, _return_intermediate_twice,
    _return_inplace_result, _return_mutated_alias, _return_alias_of_mutated_base,
    _return_reshaped_view_of_mutated_base, _return_native_view_of_mutated_base, _return_non_ascii_name,
    _return_numeric_names,
], ids=lambda function: function.__name__)
def test_output_name_of_returned_operand(function):
    inputs = (_randn(3, 6),)
    exported = _export(function, inputs)
    model = ov.convert_model(exported)
    expected_names = list(function(*inputs))
    assert len(model.outputs) == len(expected_names)
    for index, name in enumerate(expected_names):
        assert model.output(name).node is model.outputs[index].node
    # Operations which do nothing are removed, in this case the input also gets the name of their result.
    assert model.input(0).names >= set(exported.graph_signature.user_inputs)
    _compare(model, lambda *args: tuple(function(*args).values()), inputs)


def test_directly_returned_input_keeps_its_name():
    exported = _export(lambda x: {"input": x, "result": x * 2}, (_randn(3, 6),))
    model = ov.convert_model(exported)
    assert model.output(0).names == set(exported.graph_signature.user_inputs)
    assert "Identity" not in {node.get_type_name() for node in model.get_ops()}
    assert model.output("result").node is model.outputs[1].node


def test_output_names_are_requested_once():
    def function(x):
        return {f"output_{i}": (x * i).detach() for i in range(20)}

    decoder = TorchFXPythonDecoder.from_exported_program(_export(function, (_randn(3, 6),)))
    frontend = FrontEndManager().load_by_framework("pytorch")
    input_model = frontend.load(decoder)
    with patch.object(decoder, "_named_outputs", wraps=decoder._named_outputs) as named_outputs:
        model = frontend.convert(input_model)
    named_outputs.assert_called_once()
    assert [output.any_name for output in model.outputs] == [f"output_{i}" for i in range(20)]


def test_out_argument():
    def function(x, y):
        out = torch.zeros_like(x)
        torch.ops.aten.logit.out(x, 1e-3, out=out)
        return out + y

    _compare(ov.convert_model(_export(function, (_rand(3, 4), _rand(3, 4)))), function, (_rand(3, 4), _rand(3, 4)))


def test_module_weights_and_repeated_operators():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.loss = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]))

        def forward(self, x, y):
            return {"first": self.loss(x, y), "second": self.loss(x * 2, y)}

    module, inputs = Model().eval(), (_randn(4, 5), _LABELS)
    model = ov.convert_model(torch.export.export(module, inputs))
    assert [output.any_name for output in model.outputs] == ["first", "second"]
    _compare(model, lambda *args: tuple(module(*args).values()), inputs)
    names = [node.get_friendly_name() for node in model.get_ops()]
    assert any(name.startswith("loss/cross_entropy_loss/") for name in names)
    assert any(name.startswith("loss/cross_entropy_loss_1/") for name in names)


def test_operator_inside_conditional():
    def positive(x):
        return F.threshold(x, 0.3, -5.0)

    def function(x):
        return torch.cond(x.sum() > 0, positive, torch.nan_to_num, (x,))

    # A direct call and non-strict export of torch.cond use torch.compile, which is replaced in test_torch_frontend.py.
    exported = torch.export.export(Op(function).eval(), (_randn(3, 6),), strict=True)
    assert "cond" in _targets(exported)
    model = ov.convert_model(exported)
    _compare(model, positive, (_rand(3, 6),))
    _compare(model, torch.nan_to_num, (-_rand(3, 6),))


def test_operator_without_decomposition_is_reported():
    exported = _export(lambda x: torch.special.bessel_j0(x), (_randn(3),))
    with pytest.raises(OpConversionFailure, match="aten.special_bessel_j0.default"):
        ov.convert_model(exported)
