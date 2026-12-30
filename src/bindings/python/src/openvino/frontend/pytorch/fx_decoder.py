# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# mypy: ignore-errors

import logging
import inspect
import math
import operator
from functools import lru_cache
import torch

# Import HigherOrderOperator for detecting higher-order operations (while_loop, cond, etc.)
# This is the official PyTorch API used in torch.export, torch.compile backends, etc.
try:
    from torch._ops import HigherOrderOperator
    _HAS_HIGHER_ORDER_OPERATOR = True
except ImportError:
    _HAS_HIGHER_ORDER_OPERATOR = False
    HigherOrderOperator = None

from openvino.frontend.pytorch.py_pytorch_frontend import _Type as DecoderType
from openvino.frontend.pytorch.decoder_base import TorchDecoderBase
from openvino import Dimension, PartialShape, Type as OVType, OVAny, Shape
from openvino.frontend.pytorch.op_decomposition import has_decomposition, trace_decomposition
from openvino.frontend.pytorch.utils import (
    make_constant, fetch_attr, pt_to_ov_type_map, pt_to_scalar_type_map,
    to_ov_float_type, torch_tensor_to_ov_const)
from openvino.frontend.pytorch.vmap_lowering import lower_vmap_regions

logger = logging.getLogger(__name__)


def spec_children(spec):
    # children() replaces the deprecated children_specs in newer torch versions
    return list(spec.children()) if hasattr(spec, "children") else list(spec.children_specs)


def _real_dtype_from_meta(node):
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        value = node.meta.get("tensor_meta")
    dtype = getattr(value, "dtype", None)
    if isinstance(dtype, torch.dtype) and not dtype.is_complex:
        return pt_to_ov_type_map.get(str(dtype))
    return None


class IndexedNodes:
    """The nodes of an FX graph, with a constant-time reverse lookup.

    Decoders need both positional access (``nodes[i]``, to resolve an input id back to a
    node) and the reverse lookup (``index(node)``, to turn an argument into an input id).
    ``list.index`` makes the reverse lookup linear in the graph size, and it is performed
    once per node plus once per node-valued argument, so a plain list makes decoding the
    whole graph quadratic. ``torch.fx.Node`` hashes and compares by identity, so a dict
    keyed on the node gives the same answer as ``list.index``.
    """

    __slots__ = ("_decompositions", "_nodes", "_positions")

    def __init__(self, nodes) -> None:
        self._nodes = list(nodes)
        self._positions = {}
        self._decompositions = {}
        for position, node in enumerate(self._nodes):
            # Keep the first occurrence, matching list.index.
            self._positions.setdefault(node, position)

    def __len__(self):
        return len(self._nodes)

    def __iter__(self):
        return iter(self._nodes)

    def __getitem__(self, index):
        return self._nodes[index]

    def index(self, node):
        position = self._positions.get(node)
        if position is None:
            raise ValueError(f"{node} is not in the graph")
        return position

    def append(self, node):
        self._positions[node] = len(self._nodes)
        self._nodes.append(node)

    def add_decomposition(self, node, operands, body):
        """Append nodes of the traced decomposition of node. Its placeholders resolve to positions of the operands."""
        operands = iter(operands)
        for body_node in body.graph.nodes:
            if body_node.op == "placeholder":
                self._positions[body_node] = self.index(next(operands))
            elif body_node.op != "output":
                self.append(body_node)
        self._decompositions[node] = body

    def get_decomposition(self, node):
        """Return the decomposition of node added before or None."""
        return self._decompositions.get(node)


class BaseFXDecoder(TorchDecoderBase):
    """Extends Decoder to handle FX graph decoding in PyTorch.

    Provides a common interface for all FX decoders.
    """

    def __init__(self, mark_node_callback=None) -> None:
        super().__init__()
        self.mark_node_callback = mark_node_callback
        self._inputs = []
        self._outputs = []
        self._output_ids = None

    @staticmethod
    def unpack_containers(arg):
        if isinstance(arg, (tuple, list)):
            res = []
            for element in arg:
                res.extend(BaseFXDecoder.unpack_containers(element))
            return res
        elif isinstance(arg, dict):
            res = []
            for key, element in arg.items():
                unpacked = BaseFXDecoder.unpack_containers(element)
                if len(unpacked) == 1:
                    unpacked[0] = (key, unpacked[0][1])
                res.extend(unpacked)
            return res
        else:
            return [("", arg)]

    @staticmethod
    def arg_to_constant(arg):
        if isinstance(arg, torch.dtype):
            return make_constant(OVType.i64, Shape([]), [pt_to_scalar_type_map[arg]])
        elif isinstance(arg, list):
            if len(arg) > 0:
                return make_constant(pt_to_ov_type_map[type(
                    arg[0]).__name__], Shape([len(arg)]), arg)
            else:
                # TODO: which type should we use if list is empty? Need a signaling value here
                return make_constant(OVType.i32, Shape([0]), [])
        elif isinstance(arg, bool):
            return make_constant(OVType.boolean, Shape([]), [arg])
        elif isinstance(arg, int):
            return make_constant(OVType.i64, Shape([]), [arg])
        elif isinstance(arg, float):
            return make_constant(OVType.f32, Shape([]), [arg])
        elif isinstance(arg, complex):
            return make_constant(OVType.f32, Shape([2]), [arg.real, arg.imag])
        elif isinstance(arg, str):
            buf = bytearray(arg, "utf-8")
            u8_tensor = torch.frombuffer(buf, dtype=torch.uint8)
            return torch_tensor_to_ov_const(u8_tensor, shared_memory=False)
        return None

    @staticmethod
    def get_type_for_value(value):
        if issubclass(type(value), torch.fx.Node):
            tensor = value.meta.get("val")
            if isinstance(tensor, torch.Tensor) and tensor.is_complex():
                # pt_to_ov_type_map already maps complex dtypes to DecoderType.Complex.
                return OVAny(pt_to_ov_type_map[str(tensor.dtype)])
            if ("tensor_meta" in value.meta.keys()):
                if value.meta["tensor_meta"] and isinstance(value.meta["tensor_meta"], torch.Tensor):
                    pt_type = value.meta["tensor_meta"].dtype
                    if str(pt_type) in pt_to_ov_type_map:
                        ov_type = pt_to_ov_type_map[str(pt_type)]
                        return OVAny(ov_type)
            return OVAny(OVType.dynamic)
        elif isinstance(value, bool):
            return OVAny(DecoderType.PyScalar(OVAny(OVType.boolean)))
        elif isinstance(value, int):
            return OVAny(DecoderType.PyScalar(OVAny(OVType.i64)))
        elif isinstance(value, float):
            return OVAny(DecoderType.PyScalar(OVAny(OVType.f32)))
        elif isinstance(value, complex):
            return OVAny(DecoderType.Complex(OVAny(OVType.f32)))
        elif isinstance(value, str):
            return OVAny(DecoderType.Str())
        elif isinstance(value, list):
            if len(value) > 0:
                return OVAny(DecoderType.List(BaseFXDecoder.get_type_for_value(value[0])))
            else:
                return OVAny(DecoderType.List(OVAny(OVType.i32)))
        return OVAny(OVType.dynamic)

    def inputs(self):
        # Consider 0 a special case which may mean the input is inlined, but not guaranteed
        return [x if not isinstance(x, InlinedInput) else 0 for x in self._inputs]

    def get_input_debug_name(self, index):
        return "input" + str(index)

    def is_input_inlined(self, index):
        return isinstance(self._inputs[index], InlinedInput)

    def get_inlined_input_decoder(self, index):
        target = self._inputs[index]
        assert isinstance(target, InlinedInput), "Requested non-inlined input"
        in_decoder = InlinedInputDecoder(
            target, self._nodes, self.mark_node_callback)
        self.m_decoders.append(in_decoder)
        return in_decoder

    def get_input_shape(self, index):
        return PartialShape.dynamic()

    def get_input_type(self, index):
        return OVAny(OVType.dynamic)

    def get_output_type(self, index):
        return OVAny(OVType.dynamic)

    def input_is_none(self, index):
        if index < len(self._inputs) and isinstance(self._inputs[index], InlinedInput):
            return self._inputs[index].data is None
        return False

    def decoder_type_name(self) -> str:
        return "fx"

    def get_schema(self):
        return "NONE"

    def mark_node(self, node):
        super().mark_node(node)
        # Hook for attaching framework data to the converted node.
        if self.mark_node_callback is not None:
            self.mark_node_callback(self, node)
        return node


class TorchFXPythonDecoder (BaseFXDecoder):
    """Decoder for PyTorch FX GraphModule and Node objects to OpenVINO IR."""

    @staticmethod
    @lru_cache(None)
    def _functional_out_target(target):
        schema = getattr(target, "_schema", None)
        if schema is None or len(schema.returns) != 1:
            return target
        out = next((arg for arg in schema.arguments if arg.name == "out"), None)
        if out is None or out.alias_info is None or not out.alias_info.is_write:
            return target
        args = [(arg.name, str(arg.type), arg.kwarg_only) for arg in schema.arguments if arg.name != "out"]
        for overload in target.overloadpacket.overloads():
            candidate = getattr(target.overloadpacket, overload)
            candidate_args = [(arg.name, str(arg.type), arg.kwarg_only) for arg in candidate._schema.arguments]
            if candidate_args == args and len(candidate._schema.returns) == 1:
                return candidate
        return target

    def __init__(self, pt_module, fx_gm=None, nodes=None,
                 mark_node_callback=None, input_shapes=None,
                 input_types=None, dynamic_shapes=False,
                 op_type_mapping=None, output_names=None, shared_memory=True,
                 constant_inputs=None, default_float_type=None):
        super().__init__(mark_node_callback)
        self._set_default_float_type(to_ov_float_type(default_float_type))
        if isinstance(pt_module, torch.fx.GraphModule):
            lowered = lower_vmap_regions(pt_module)
            fx_gm = lowered if fx_gm is pt_module else fx_gm
            pt_module = lowered
        self.pt_module = pt_module
        self.fx_gm = fx_gm if fx_gm is not None else pt_module
        self._module_extension_target_ops = op_type_mapping or {}
        self._shared_memory = shared_memory
        self._is_exported_program = constant_inputs is not None
        self._decomposition = None
        self._flat_input_is_constant = []
        self.input_types = input_types or []
        self.input_types = [OVAny(pt_to_ov_type_map[str(t)])
                            for t in self.input_types]
        self.input_shapes = input_shapes or []

        self._input_signature = []
        self._input_names = None
        self._example_input = None

        if isinstance(pt_module, torch.fx.graph_module.GraphModule):
            self._input_is_list = None
            self._nodes = IndexedNodes(pt_module.graph.nodes)
            if constant_inputs is not None and len(constant_inputs) != sum(
                    node.op == "placeholder" for node in self._nodes):
                raise RuntimeError("Exported program input metadata does not match the FX graph placeholders")
            found_types = []
            found_shapes = []
            for i, value in enumerate(self._nodes):
                if value.op == "placeholder":
                    self._input_signature.append(value.name)
                    is_constant = (constant_inputs[len(self._flat_input_is_constant)]
                                   if constant_inputs is not None else False)
                    self._flat_input_is_constant.append(is_constant)
                    if is_constant:
                        if any(not self._is_export_guard(user) for user in value.users):
                            raise RuntimeError(f"Exported constant input '{value.name}' is used by the graph")
                        continue
                    self._inputs.append(i)

                    found_shapes.append(self.get_found_shape(value))
                    found_types.append(self.get_found_dtype(value))
                    if found_shapes[-1] is not None:
                        new_shape = []
                        for dim in found_shapes[-1]:
                            if (dynamic_shapes or type(dim).__name__ == "SymInt"):
                                new_shape.append(-1)
                            else:
                                new_shape.append(dim)
                        found_shapes[-1] = torch.Size(new_shape)

                elif value.op == "output":
                    # Instead of putting output index, refer to its target
                    uargs = self.unpack_containers(value.args)
                    if output_names is not None and len(output_names) == len(uargs):
                        uargs = [(name or arg[0], arg[1]) for name, arg in zip(output_names, uargs)]
                    self._outputs = [(arg[0], self._nodes.index(arg[1]))
                                     for arg in uargs if arg[1] is not None]

            if not input_shapes or len(input_shapes) == 0:
                self.input_shapes = found_shapes
            if not input_types or len(input_types) == 0:
                self.input_types = found_types

            placeholder_names = list(self._input_signature)
            if hasattr(self.pt_module, "forward"):
                input_params = inspect.signature(self.pt_module.forward).parameters
                self._input_signature = list(input_params)
                input_names = self._get_input_names_from_spec(placeholder_names)
                if input_names is None and any(self._flat_input_is_constant):
                    input_names = placeholder_names
                if input_names is not None:
                    self._input_names = [name for name, is_constant in zip(input_names, self._flat_input_is_constant)
                                         if not is_constant]

        elif isinstance(pt_module, torch.fx.Node):
            self._nodes = nodes  # passed from outer context

            # FIXME: Quadratic complexity nodes*nodes considering the outer loop over all nodes
            self._outputs = [("", self._nodes.index(pt_module))]

            self.input_types = []
            self._subgraph_inputs = []  # Separate storage for subgraph arguments

            # Check if this is a higher-order operation that needs special tuple handling
            is_higher_order_op = self._is_higher_order_op(pt_module)

            args = list(pt_module.args)
            schema = getattr(pt_module.target, "_schema", None)
            if schema is not None:
                # Export omits arguments equal to their defaults. Present positional
                # defaults to the shared ATen converters just as TorchScript does.
                for argument in schema.arguments[len(args):]:
                    if argument.kwarg_only:
                        break
                    args.append(pt_module.kwargs.get(argument.name, argument.default_value))

            for arg_idx, arg in enumerate(args):
                is_subgraph, graph_module = self._is_subgraph_arg(arg)

                if is_subgraph:
                    # Subgraph argument (e.g., cond_fn, body_fn in while_loop)
                    # Store separately - subgraphs are accessed via get_subgraphs(), not inputs()
                    self._subgraph_inputs.append(SubgraphInput(arg, graph_module, arg_idx))
                elif is_higher_order_op and isinstance(arg, (tuple, list)):
                    # Special handling for higher-order operations (while_loop, cond, etc.)
                    if len(arg) == 0:
                        # Empty tuple/list (e.g., additional_inputs=() in while_loop) - skip entirely
                        pass
                    elif all(isinstance(item, torch.fx.Node) for item in arg):
                        # Tuple of nodes (e.g., carried_inputs in while_loop) - unpack into separate inputs
                        for item in arg:
                            self._inputs.append(self._nodes.index(item))
                            self.input_types.append(BaseFXDecoder.get_type_for_value(item))
                    else:
                        # Mixed tuple - keep as single InlinedInput
                        self._inputs.append(InlinedInput(arg))
                        self.input_types.append(BaseFXDecoder.get_type_for_value(arg))
                elif isinstance(arg, torch.fx.Node):
                    self._inputs.append(self._nodes.index(arg))
                    self.input_types.append(BaseFXDecoder.get_type_for_value(arg))
                else:
                    # Not a node, consider it inlined (constant)
                    self._inputs.append(InlinedInput(arg))
                    self.input_types.append(BaseFXDecoder.get_type_for_value(arg))

    @classmethod
    def from_exported_program(
        cls, exported_program: torch.export.ExportedProgram, dynamic_shapes=False,
        op_type_mapping=None, shared_memory=True,
    ) -> "TorchFXPythonDecoder":
        """Create a TorchFXPythonDecoder instance from an exported PyTorch program.

        :param op_type_mapping: Optional mapping from registered
            ``namespace::op_name`` strings (e.g. ``"ov_ext::MySinOp"``) to the
            user-provided ``target_op`` labels from ``ModuleExtension``
            (e.g. ``"MySinOp"``).  Built by ``patch_model_for_export()`` and
            used by ``get_op_type()`` to translate the FX graph node name back
            to the ``target_op`` that the C++ frontend expects for
            ``ConversionExtension`` lookup.
        """
        from torch.export.graph_signature import ConstantArgument, InputKind

        gm = exported_program.module()
        logger.debug(gm.code)
        constant_inputs = [isinstance(spec.arg, ConstantArgument)
                           for spec in exported_program.graph_signature.input_specs
                           if spec.kind == InputKind.USER_INPUT]
        decoder = cls(gm, dynamic_shapes=dynamic_shapes,
                      op_type_mapping=op_type_mapping,
                      output_names=cls._output_names_from_spec(exported_program.call_spec.out_spec),
                      shared_memory=shared_memory, constant_inputs=constant_inputs)
        if not dynamic_shapes:
            constraints = exported_program.range_constraints
            for input_index, node_index in enumerate(decoder._inputs):
                shape = cls.get_found_shape(decoder._nodes[node_index])
                if shape is not None:
                    decoder.input_shapes[input_index] = PartialShape(
                        [cls._exported_dim(dim, constraints) for dim in shape])
        return decoder

    @staticmethod
    def _exported_dim(dim, range_constraints):
        if not isinstance(dim, torch.SymInt):
            return int(dim)
        bounds = range_constraints.get(dim.node.expr)
        if bounds is None:
            return -1
        lower = int(bounds.lower) if bounds.lower > 2 else 0
        upper = int(bounds.upper) if math.isfinite(bounds.upper) else -1
        return Dimension(lower, upper)

    @staticmethod
    def _output_names_from_spec(out_spec):
        """Name flattened outputs by their dict keys, the graph output node has no containers."""
        if out_spec is None:
            return None
        try:
            from torch.utils._pytree import MappingKey, tree_flatten_with_path, tree_unflatten
        except ImportError:
            return None
        paths, _ = tree_flatten_with_path(tree_unflatten(list(range(out_spec.num_leaves)), out_spec))
        return [str(path[-1].key) if path and isinstance(path[-1], MappingKey) else ""
                for path, _ in paths]

    def _named_outputs(self):
        """Map output node index to its name, skipping ambiguous names and names of other nodes."""
        names_by_idx = {}
        idxs_by_name = {}
        for name, idx in self._outputs:
            if name:
                names_by_idx.setdefault(idx, set()).add(name)
                idxs_by_name.setdefault(name, set()).add(idx)
        node_idx_by_name = {node.name: i for i, node in enumerate(self._nodes)}
        named = {}
        for idx, names in names_by_idx.items():
            name = next(iter(names))
            if len(names) == 1 and len(idxs_by_name[name]) == 1 and node_idx_by_name.get(name, idx) == idx:
                named[idx] = name
        return named

    @classmethod
    def from_model(
        cls, model: torch.nn.Module, example_inputs,
        dynamic_shapes=None,
        module_extensions=None,
        shared_memory=True,
    ) -> "TorchFXPythonDecoder":
        """Export a model and create a decoder, applying module extensions and auto-patching.

        This is the ``torch.export`` counterpart of TorchScriptPythonDecoder's
        module extension support.  User-provided ``ModuleExtension`` objects and
        automatic quantized-model patches are applied before
        ``torch.export.export`` so that custom ops are captured in the FX graph,
        then unpatched afterwards.

        :param model: The ``torch.nn.Module`` to export and decode.
        :param example_inputs: Example inputs for ``torch.export.export``.
        :param dynamic_shapes: Dynamic shapes specification built by
            ``_build_dynamic_shapes`` for ``torch.export.export``, or ``None``
            for a fully static graph.
        :param module_extensions: A dict mapping module class/instance/name to
            ``ModuleExtension`` objects, as returned by
            ``extract_module_extensions``.  ``None`` means no user extensions.
        """
        from openvino.frontend.pytorch import quantized
        from openvino.frontend.pytorch.patch_model import (
            patch_model_for_export, unpatch_model, patched_dataclass_outputs, _clear_export_cache)

        orig_forward_name = "_openvino_module_extension_patch_orig_forward"

        op_type_mapping = {}
        ext_patched = False
        if module_extensions:
            try:
                op_type_mapping = patch_model_for_export(
                    model, module_extensions, orig_forward_name)
                ext_patched = True
            except Exception:
                # Clean up any partial patches before re-raising.
                try:
                    unpatch_model(model, orig_forward_name)
                except Exception:
                    pass
                raise

        quant_patched = False
        if quantized.detect_quantized_model(model) is not None:
            try:
                quantized.patch_quantized_for_export(model)
                quant_patched = True
            except Exception as error:
                logger.warning(
                    "Failed patching quantized model for torch.export. "
                    "Conversion of the model will likely be unsuccessful or incorrect",
                    exc_info=error)
                try:
                    quantized.unpatch_quantized_for_export(model)
                except Exception:
                    pass
                quant_patched = False

        try:
            with patched_dataclass_outputs(model):
                exported_program = cls._export(model, example_inputs, dynamic_shapes)
        finally:
            if quant_patched:
                quantized.unpatch_quantized_for_export(model)
            if ext_patched:
                unpatch_model(model, orig_forward_name)

        try:
            return cls.from_exported_program(
                exported_program, op_type_mapping=op_type_mapping, shared_memory=shared_memory)
        finally:
            _clear_export_cache()

    @staticmethod
    def _export(model, inputs, dynamic_shapes=None):
        """Export a torch.nn.Module using torch.export.export."""
        model.eval()

        if isinstance(inputs, dict):
            export_args = ()
            export_kwargs = inputs
        else:
            if isinstance(inputs, torch.Tensor):
                export_args = (inputs,)
            elif isinstance(inputs, (list, tuple)):
                export_args = tuple(inputs)
            else:
                export_args = (inputs,)
            export_kwargs = None

        if export_kwargs is not None:
            export_args_dict = {"args": export_args, "kwargs": export_kwargs}
        else:
            export_args_dict = {"args": export_args}

        if dynamic_shapes is not None:
            export_args_dict["dynamic_shapes"] = dynamic_shapes

        return torch.export.export(model, **export_args_dict)

    def _get_input_names_from_spec(self, placeholder_names: list) -> "list | None":
        """Name each flattened input after its forward parameter, or after its placeholder inside a container.

        Container arguments (list, tuple, dict) are flattened into several inputs, so the forward parameter names
        do not line up with the input indices. Returns None if the input spec of the module is not available.
        """
        in_spec = getattr(self.pt_module, "_in_spec", None)
        if in_spec is None or in_spec.num_leaves != len(placeholder_names) or len(spec_children(in_spec)) != 2:
            return None
        args_spec, kwargs_spec = spec_children(in_spec)
        argument_specs = list(zip(self._input_signature, spec_children(args_spec)))
        if kwargs_spec.num_leaves:
            argument_specs += list(zip(kwargs_spec.context, spec_children(kwargs_spec)))
        names = []
        is_container_leaf = []
        for name, spec in argument_specs:
            start = len(names)
            leaves = [name] if spec.is_leaf() else placeholder_names[start:start + spec.num_leaves]
            names += leaves
            is_container_leaf += [not spec.is_leaf()] * len(leaves)
        if len(names) != len(placeholder_names):
            return None
        return TorchFXPythonDecoder._disambiguate_leaf_names(names, is_container_leaf)

    @staticmethod
    def _disambiguate_leaf_names(names, is_container_leaf):
        # A plain argument keeps its own name. A container leaf whose placeholder name is already taken,
        # e.g. pair[0] -> "pair_0" next to an argument called "pair_0", gets a suffix instead.
        names = list(names)
        taken = {name for name, leaf in zip(names, is_container_leaf) if not leaf}
        reserved = taken | {name for name, leaf in zip(names, is_container_leaf) if leaf}
        for i, name in enumerate(names):
            if name is not None and is_container_leaf[i] and name in taken:
                suffix = 1
                while f"{name}_{suffix}" in reserved:
                    suffix += 1
                name = names[i] = f"{name}_{suffix}"
                reserved.add(name)
            taken.add(name)
        return names

    @staticmethod
    def _is_export_guard(node):
        return node.op == "call_module" and node.target == "_guards_fn" and not node.users

    def get_input_signature_name(self, index: int) -> str:
        if self._input_names is not None and index < len(self._input_names):
            return self._input_names[index]
        return super().get_input_signature_name(index)

    @staticmethod
    def get_found_shape(value) -> str:
        # If input is a tensor, read the shape from meta data
        if hasattr(value, "meta"):
            if ("tensor_meta" in value.meta.keys()) and value.meta["tensor_meta"]:
                return value.meta["tensor_meta"].shape
            if ("val" in value.meta.keys()) and isinstance(value.meta["val"], torch.Tensor):
                return value.meta["val"].shape
        return None

    @staticmethod
    def get_found_dtype(value) -> str:
        # Deserialized exports retain FakeTensor values but may omit tensor_meta.
        if hasattr(value, "meta"):
            for key in ("tensor_meta", "val"):
                metadata = value.meta.get(key)
                if hasattr(metadata, "dtype"):
                    return OVAny(pt_to_ov_type_map[str(metadata.dtype)])
        return None

    def _is_higher_order_op(self, node):
        """Check if the node is a higher-order operation.

        Uses the official PyTorch API (isinstance check with HigherOrderOperator).
        This is the same approach used in torch.export, torch.compile backends,
        and other PyTorch components (torch/_export/serde/serialize.py,
        torch/_export/pass_base.py, torch/utils/flop_counter.py).

        Higher-order operations (while_loop, cond, map, scan, etc.) pass tuple
        of tensors as carried inputs that need to be unpacked into separate inputs.
        Regular operations should keep tuples as-is (InlinedInput).
        """
        if node.op != "call_function":
            return False

        if not _HAS_HIGHER_ORDER_OPERATOR:
            return False

        return isinstance(node.target, HigherOrderOperator)

    def _is_subgraph_arg(self, arg):
        """Check if argument is a subgraph reference (get_attr node pointing to GraphModule).

        This provides universal detection of subgraph arguments for any higher-order
        operation (while_loop, cond, map, scan, etc.).

        Returns:
            tuple: (is_subgraph: bool, graph_module: GraphModule or None)
        """
        if not isinstance(arg, torch.fx.Node):
            return False, None
        if arg.op != "get_attr":
            return False, None

        subgraph = fetch_attr(self.fx_gm, arg.target)
        if subgraph is not None and isinstance(subgraph, torch.fx.GraphModule):
            return True, subgraph
        # Also handle callables with graph attribute (lambda-wrapped GraphModules)
        if callable(subgraph) and hasattr(subgraph, "graph"):
            return True, subgraph
        return False, None

    def get_input_shape(self, index):
        if index < len(self.input_shapes) and self.input_shapes[index] is not None:
            return PartialShape(self.input_shapes[index])
        _input = self._raw_input(index)
        return self.get_shape_for_value(_input)

    def get_input_strides(self, index: int) -> list:
        raw_input = self._raw_input(index)
        if isinstance(raw_input, torch.fx.node.Node) and hasattr(raw_input, "meta"):
            meta = raw_input.meta
            if "tensor_meta" in meta and hasattr(meta["tensor_meta"], "stride"):
                strides = list(meta["tensor_meta"].stride)
                if strides:
                    return strides
            # Fallback for Edge dialect nodes where tensor_meta is absent but val is present
            if "val" in meta and hasattr(meta["val"], "stride"):
                strides = list(meta["val"].stride())
                if strides:
                    return strides
        return []

    def get_input_type(self, index):
        if index < len(self.input_types) and self.input_types[index] is not None:
            return self.input_types[index]
        _input = self._raw_input(index)
        return self.get_type_for_value(_input)

    def get_output_debug_name(self, index):
        if self._outputs is not None and index < len(self._outputs) and self._outputs[index][0]:
            return self._outputs[index][0]
        name = getattr(self.pt_module, "name", "output")
        return name + ":" + str(index)

    def get_output_shape(self, index):
        output = self._raw_output(index)
        return self.get_shape_for_value(output)

    def get_output_type(self, index):
        output = self._raw_output(index)
        if isinstance(self.pt_module, torch.fx.GraphModule) and isinstance(output, torch.fx.Node):
            # Graph outputs report the dtype recorded by export, e.g. for bodies of autocast regions.
            ov_type = _real_dtype_from_meta(output)
            if ov_type is not None:
                return OVAny(ov_type)
        return self.get_type_for_value(output)

    def get_shape_for_value(self, value):
        if value and hasattr(value, "meta") and ("tensor_meta" in value.meta.keys()):
            if value.meta["tensor_meta"]:
                return PartialShape(len(value.meta["tensor_meta"].shape) * [-1])
        return PartialShape.dynamic()

    def get_attribute(self, name):
        if name == "__openvino_fx_output_dtype" and isinstance(self.pt_module, torch.fx.Node):
            return OVAny(_real_dtype_from_meta(self.pt_module))
        if name == "__openvino_has_decomposition":
            return OVAny(self._has_decomposition())
        if name == "__openvino_model_output_names":
            named = self._named_outputs()
            # An input which is returned directly keeps its own name.
            return OVAny([named.get(idx, "") if self._nodes[idx].op != "placeholder" else ""
                          for _, idx in self._outputs])
        if name == "__openvino_legacy_op_type":
            return OVAny(self.get_legacy_op_type())
        if name in self.pt_module.kwargs:
            attr = self.pt_module.kwargs[name]
            if isinstance(attr, torch.dtype):
                return OVAny(pt_to_ov_type_map[str(attr)])
            if isinstance(attr, torch.device):
                return OVAny(attr.type)
            if isinstance(attr, str):
                return OVAny(attr)
            # Numeric attrs convert to Constant
            constant = self.arg_to_constant(attr)
            if constant is not None:
                return OVAny(constant.output(0))
            # so that has_attribute return True if attribute exist
            return OVAny(DecoderType.PyNone())
        return OVAny(None)

    def get_named_input(self, name):
        """Returns id of kwargs input.

        Such input can be Node or a constant value,
        this function is only used for to return node index. If the input is
        constant, get_attribute should be used.
        """
        if name in self.pt_module.kwargs:
            arg = self.pt_module.kwargs[name]
            if isinstance(arg, torch.fx.Node):
                return self._nodes.index(arg)
        raise RuntimeError("This input is not a Node")

    def visit_subgraph(self, node_visitor):
        # Decomposed operators append their nodes to self._nodes. They are visited with their operator and must not be
        # visited again when the same model is converted repeatedly.
        self._visit_nodes(self.pt_module.graph.nodes, node_visitor)

    def _visit_nodes(self, nodes, node_visitor):
        # make sure topological order is satisfied
        for node in nodes:
            if node.op in {"placeholder", "output"}:
                continue  # skipping non-operational nodes
            if self._is_exported_program and self._is_export_guard(node):
                continue
            if node.op == "call_function" and str(node.target) in ["aten._assert_async.msg"]:
                continue
            # Skip get_attr nodes that reference subgraph GraphModules
            # These are handled by higher-order op translators (while_loop, cond, etc.)
            if node.op == "get_attr":
                is_subgraph, _ = self._is_subgraph_arg(node)
                if is_subgraph:
                    continue
            decoder = TorchFXPythonDecoder(
                node, self.fx_gm, self._nodes,
                mark_node_callback=self.mark_node_callback,
                op_type_mapping=self._module_extension_target_ops,
                shared_memory=self._shared_memory)
            self.m_decoders.append(decoder)
            node_visitor(decoder)

    def get_subgraphs(self):
        """Return list of subgraphs for higher-order operations.

        Works universally for any operation with subgraph arguments
        (while_loop, cond, map, scan, etc.). Subgraphs are returned
        in their original argument order.
        """
        if not hasattr(self, "_subgraph_inputs") or not self._subgraph_inputs:
            return []
        return [sg.graph_module for sg in self._subgraph_inputs]

    def _has_decomposition(self):
        node = self.pt_module
        return (isinstance(node, torch.fx.Node) and node.op == "call_function" and "val" in node.meta
                and str(node.target) not in self._module_extension_target_ops
                and has_decomposition(self._functional_out_target(node.target)))

    def get_decomposition_decoder(self):
        """Return decoder for the PyTorch decomposition of this operator.

        Its nodes extend the node list of the graph which contains the operator, so they
        are converted in place and refer to the operands by their original ids.
        Repeated conversion of the same model reuses these nodes.
        """
        node = self.pt_module
        target = self._functional_out_target(node.target)
        kwargs = {name: value for name, value in node.kwargs.items() if target is node.target or name != "out"}
        body = self._nodes.get_decomposition(node)
        if body is None:
            operands, body = trace_decomposition(node, target, kwargs, self.fx_gm)
            self._nodes.add_decomposition(node, operands, body)
        self._decomposition = DecompositionDecoder(body, self)
        self.m_decoders.append(self._decomposition)
        return self._decomposition

    def get_subgraph_decoder(self, index):
        """Return decoder for subgraph at given index."""
        if index == 0 and not self.get_subgraphs() and self._has_decomposition():
            return self.get_decomposition_decoder()
        subgraphs = self.get_subgraphs()
        if index >= len(subgraphs):
            raise IndexError(f"Subgraph index {index} out of range (have {len(subgraphs)} subgraphs)")

        subgraph = subgraphs[index]
        decoder = TorchFXPythonDecoder(
            subgraph,
            subgraph,  # Use subgraph as fx_gm for proper constant resolution
            mark_node_callback=self.mark_node_callback,
            op_type_mapping=self._module_extension_target_ops,
            shared_memory=self._shared_memory
        )
        self.m_decoders.append(decoder)
        return decoder

    def get_op_type(self):
        if isinstance(self.pt_module, torch.fx.GraphModule):
            return "GraphModule"
        if self.pt_module.op == "call_function":
            target = self.pt_module.target
            if type(target).__name__ == "EdgeOpOverload":
                name = target.__name__
            elif inspect.isfunction(target):
                name = f"{target.__module__}.{target.__qualname__}"
            else:
                name = str(self._functional_out_target(target))
            if self._module_extension_target_ops:
                if name in self._module_extension_target_ops:
                    return self._module_extension_target_ops[name]
            return name
        elif self.pt_module.op == "get_attr":
            return "get_attr"  # FIXME should be aligned with get_attr from TS implementation
        else:
            return "UNKNOWN_TYPE_" + str(self.pt_module.op)

    def get_legacy_op_type(self):
        if (isinstance(self.pt_module, torch.fx.Node) and self.pt_module.op == "call_function"
                and inspect.isfunction(self.pt_module.target)):
            return str(self.pt_module.target)
        return ""

    def get_schema(self):
        schema = getattr(getattr(self.pt_module, "target", None), "_schema", None)
        return str(schema) if schema is not None else "NONE"

    def may_produce_alias(self, in_index: int, out_index: int) -> bool:
        if not isinstance(self.pt_module, torch.fx.Node) or self._decomposition is not None:
            # Aliases of a decomposed operator come from the nodes of its decomposition.
            return False
        # An operand of a decomposition shares its id with a node of the outer graph, but only the argument itself has
        # metadata from the same trace as the output, which is required to compare their storages.
        args = self.pt_module.args
        input_node = args[in_index] if in_index < len(args) else self._raw_input(in_index)
        input_value = input_node.meta.get("val") if isinstance(input_node, torch.fx.Node) else None
        output_value = self.pt_module.meta.get("val")
        if self.pt_module.target is operator.getitem:
            producer_schema = getattr(getattr(input_node, "target", None), "_schema", None)
            if producer_schema is None or not producer_schema.returns[0].alias_info:
                return False
            return isinstance(input_value, (tuple, list)) and isinstance(output_value, torch.Tensor) and any(
                isinstance(value, torch.Tensor) and torch._C._is_alias_of(value, output_value)
                for value in input_value)
        schema = getattr(self.pt_module.target, "_schema", None)
        if schema is None:
            return False
        # Each schema.arguments/returns access materializes a fresh list of Argument objects.
        arguments, returns = schema.arguments, schema.returns
        if in_index >= len(arguments) or out_index >= len(returns):
            return False
        input_alias = arguments[in_index].alias_info
        output_alias = returns[out_index].alias_info
        if input_alias is None or output_alias is None:
            return False
        # Reshape and contiguous may copy. FakeTensor metadata distinguishes the
        # actual storage relationship without running shape propagation again.
        if isinstance(input_value, torch.Tensor):
            values = output_value if isinstance(output_value, (list, tuple)) else [output_value]
            return any(isinstance(value, torch.Tensor) and torch._C._is_alias_of(input_value, value)
                       for value in values)
        return bool(input_alias.after_set.intersection(output_alias.after_set))

    def outputs(self):
        if self._output_ids is None:
            self._output_ids = [o[1] for o in self._outputs]
        return self._output_ids

    def _raw_output(self, index):
        return self._nodes[self._outputs[index][1]]

    def _raw_input(self, index):
        item = self._inputs[index]
        if not isinstance(item, InlinedInput) and item < len(self._nodes):
            return self._nodes[item]
        return item.data

    def output_list_size(self):
        value = self.pt_module.meta.get("val")
        if value is not None:
            # An index applied to a tensor selects its slice, not an element of a list.
            return len(value) if isinstance(value, (tuple, list)) else 0
        max_out_id = -1
        for user in self.pt_module.users:
            if user.target is operator.getitem and max_out_id < user.args[1]:
                max_out_id = user.args[1]
        return max_out_id + 1

    def _node_name_prefix(self):
        for module_path, _ in reversed(self.pt_module.meta.get("nn_module_stack", {}).values()):
            if module_path:
                return f"{module_path}/{self.pt_module.name}"
        return self.pt_module.name

    def as_constant(self):
        assert self.pt_module.op == "get_attr", "Only get_attr is supported"
        # Extract Constant from FX module field
        ret = fetch_attr(self.fx_gm, self.pt_module.target)
        ov_const = torch_tensor_to_ov_const(ret, shared_memory=self._shared_memory)
        return ov_const.outputs()

    def input_is_none(self, index):
        if index >= len(self._inputs) or (
            isinstance(self._inputs[index], InlinedInput) and self._inputs[index].data is None
        ):
            return True
        else:
            r_input = self._raw_input(index)
            return str(type(r_input)) in ["torch.NoneType", "NoneType"]

    def debug(self):
        self.pt_module.print()


class DecompositionDecoder (TorchFXPythonDecoder):
    """Decoder for the traced decomposition of an operator, sharing node ids with the graph of this operator."""

    def __init__(self, body, parent) -> None:
        super().__init__(None, body, parent._nodes,
                         mark_node_callback=parent.mark_node_callback,
                         op_type_mapping=parent._module_extension_target_ops,
                         shared_memory=parent._shared_memory)
        self._nodes = parent._nodes
        self._body = body
        for node in body.graph.nodes:
            if node.op == "output":
                if not all(isinstance(value, torch.fx.Node) for value in node.args[0]):
                    raise RuntimeError(f"Decomposition of {parent.get_op_type()} returns a non-tensor value.")
                self._outputs = [("", self._nodes.index(value)) for value in node.args[0]]

    def visit_subgraph(self, node_visitor):
        self._visit_nodes(self._body.graph.nodes, node_visitor)


class InlinedInput:
    """Represents an inlined input.

    This is a special case where the input is not a node, but a constant value.
    """

    def __init__(self, data) -> None:
        self.data = data


class SubgraphInput:
    """Represents a subgraph input (GraphModule reference via get_attr).

    This is used for higher-order operations like while_loop, cond, map, etc.
    where arguments can be callable subgraphs instead of tensor data.
    """

    def __init__(self, node, graph_module, original_arg_index) -> None:
        self.node = node  # The get_attr node referencing the subgraph
        self.graph_module = graph_module  # The actual GraphModule
        self.original_arg_index = original_arg_index  # Position in original args


class InlinedInputDecoder (BaseFXDecoder):
    """Decoder for inlined inputs in PyTorch FX graphs."""

    def __init__(self, inlined_input: InlinedInput, nodes=None, mark_node_callback=None) -> None:
        super().__init__(mark_node_callback)
        self.inlined_input = inlined_input
        self._nodes = nodes
        self.is_const = not (isinstance(inlined_input.data, (list, tuple)) and any(
            isinstance(a, torch.fx.Node) for a in inlined_input.data))
        if not self.is_const:
            self._inputs = [nodes.index(x) if isinstance(
                x, torch.fx.Node) else InlinedInput(x) for x in inlined_input.data]

    def get_op_type(self):
        # return specific type for inlined inputs
        if not self.is_const:
            return "inlined.list.default"
        return "inlined.constant.default"

    def outputs(self):
        return [0]

    def get_input_shape(self, index):
        return PartialShape.dynamic()

    def get_input_type(self, index):
        return OVAny(OVType.dynamic)

    def get_output_type(self, index):
        return self.get_type_for_value(self.inlined_input.data)

    def as_string(self):
        return self.inlined_input.data if isinstance(self.inlined_input.data, str) else None

    def input_is_none(self, index):
        if index < len(self._inputs) and isinstance(self._inputs[index], InlinedInput):
            return self._inputs[index].data is None
        return False

    def as_constant(self):
        arg = self.inlined_input.data
        constant = BaseFXDecoder.arg_to_constant(arg)
        if constant is not None:
            return constant.outputs()
        return []
