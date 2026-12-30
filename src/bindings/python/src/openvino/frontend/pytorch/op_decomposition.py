# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# mypy: ignore-errors

"""Tracing of the PyTorch decomposition of a single operator.

The frontend requests it only for exported operators which have no translator, so
supported operators are never decomposed and the exported program is not traced again.
"""

from contextlib import ExitStack
from functools import lru_cache

import torch

from openvino.frontend.pytorch.utils import fetch_attr


@lru_cache(None)
def _decomposition_table():
    if hasattr(torch.export, "default_decompositions"):
        return torch.export.default_decompositions()
    from torch._decomp import core_aten_decompositions
    return core_aten_decompositions()


@lru_cache(None)
def _get_decomposition(target):
    if not isinstance(target, torch._ops.OpOverload):
        return None
    table = _decomposition_table()
    if target in table:
        return table[target]
    # The table omits some operators, e.g. aten.cartesian_prod, which PyTorch itself implements with other operators.
    if torch._C._dispatch_has_kernel_for_dispatch_key(target.name(), "CompositeImplicitAutograd"):
        return target.decompose
    return None


def has_decomposition(target):
    return _get_decomposition(target) is not None


def _example(node, module):
    if "val" in node.meta:
        return node.meta["val"]
    if node.op == "get_attr":
        return fetch_attr(module, node.target)
    raise RuntimeError(f"Decomposition requires FX metadata for the operand '{node.name}'.")


def _aliases_any(value, others):
    return isinstance(value, torch.Tensor) and any(
        isinstance(other, torch.Tensor) and torch._C._is_alias_of(value, other) for other in others)


def trace_decomposition(node, target, kwargs, module):
    """Trace the decomposition of target called with the arguments of node.

    :param node: The FX node to decompose. It is not modified.
    :param target: The operator to decompose, the functional overload for ``out=`` calls.
    :param kwargs: Keyword arguments of the call.
    :param module: The module that resolves ``get_attr`` operands of node.
    :return: Operand nodes, and a GraphModule with one placeholder per operand and a flat tuple of outputs.
    """
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.utils._pytree import tree_leaves

    operands = []
    torch.fx.map_arg((node.args, kwargs), operands.append)
    operands = list(dict.fromkeys(operands))
    examples = [_example(operand, module) for operand in operands]
    results = tree_leaves(node.meta.get("val"))
    decomposition = _get_decomposition(target)
    # Implementation of a composite operator returns the same views as the operator. Metadata can't be used to check it,
    # because values of a deserialized program do not share storages.
    is_implementation = target not in _decomposition_table()

    def run(*values):
        call_args, call_kwargs = torch.fx.map_arg((node.args, kwargs), dict(zip(operands, values)).__getitem__)
        outputs = tree_leaves(decomposition(*call_args, **call_kwargs))
        # A decomposition may return a view where the operator returns a new tensor.
        return tuple(
            output.clone() if not is_implementation and _aliases_any(output, values)
            and not _aliases_any(result, examples) else output
            for output, result in zip(outputs, results, strict=True))

    shape_envs = {getattr(example.fake_mode if hasattr(example, "fake_mode") else getattr(example, "node", None),
                          "shape_env", None) for example in examples} - {None}
    with ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        for shape_env in shape_envs:
            # Fail instead of specializing dynamic dimensions to the example shape.
            stack.enter_context(shape_env.error_on_new_guards())
        try:
            body = make_fx(run, tracing_mode="fake", _allow_non_fake_inputs=True)(*examples)
        except Exception as error:
            raise RuntimeError(
                f"Failed to trace the decomposition of {target}: {error}\nIf it depends on a dynamic dimension, "
                "call run_decompositions() of the exported program before conversion.") from error

    for body_node in body.graph.nodes:
        if body_node.target is target:
            raise RuntimeError(f"Decomposition of {target} is recursive.")
        # Keep operation names unique and attributed to the original module.
        body_node.name = f"{node.name}/{body_node.name}"
        if "nn_module_stack" in node.meta:
            body_node.meta["nn_module_stack"] = node.meta["nn_module_stack"]
    return operands, body
