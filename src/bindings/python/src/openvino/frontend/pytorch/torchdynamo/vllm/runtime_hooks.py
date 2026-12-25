# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


"""vLLM PagedAttention binding for torchdynamo.execute's infer path."""

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from openvino import CompiledModel, ConstOutput, InferRequest

from .side_channel import _bind_gdn_side_channel, _bind_paged_attention_side_channel, bind_paged_attention_dynamic


# Per-InferRequest caches for the OV_FAST_INFER fast path.
_fastinfer_port_cache: dict[int, list[ConstOutput]] = {}
_fastinfer_bound_ids: dict[int, list[list[Any]]] = {}   # id(req) -> [[val_id, ov_tensor_ref], ...] per port
# id(compiled) -> (input ports, each port's "__pa__" names); get_names() on every port per step costs ~0.2 ms.
_port_layout_cache: dict[int, tuple[list[ConstOutput], list[tuple[str, ...]]]] = {}
# id(compiled) -> ({"__pa__" name: port}, positional ports), once a full bind gave every "__pa__" port a value.
_partial_layout_cache: dict[int, tuple[dict[str, ConstOutput], list[ConstOutput]]] = {}
# id(compiled) -> {port: index}, for the fast path's per-port slots; and its output ports.
_port_index_cache: dict[int, dict[ConstOutput, int]] = {}
_output_port_cache: dict[int, list[ConstOutput]] = {}


def clear_caches() -> None:
    """Drop the fast-infer caches: their id() keys are reused once the objects are freed."""
    for cache in (_fastinfer_port_cache, _fastinfer_bound_ids, _port_layout_cache, _partial_layout_cache,
                  _port_index_cache, _output_port_cache):
        cache.clear()


def _port_layout(compiled: CompiledModel) -> tuple[list[ConstOutput], list[tuple[str, ...]]]:
    layout = _port_layout_cache.get(id(compiled))
    if layout is None:
        ports = list(compiled.inputs)
        names = [tuple(n for n in p.get_names() if n.startswith("__pa__")) for p in ports]
        layout = (ports, names)
        _port_layout_cache[id(compiled)] = layout
    return layout


# Returned by run_pa_infer: skip this infer and run eager.
class _PaSkip:
    __slots__ = ()


PA_SKIP = _PaSkip()


def run_pa_infer(
    compiled: CompiledModel, req: InferRequest, ov_inputs: Sequence[Any],
) -> Mapping[ConstOutput, Any] | _PaSkip | None:
    """Infer with the PA side channel bound.

    Returns PA_SKIP during warmup (run eager), {output port: numpy view}, or None without ``__pa__`` inputs.
    """
    if not has_pa_inputs(compiled):
        return None
    if should_skip_pa_infer():
        return PA_SKIP
    # Only the per-step inputs once this request holds a full bind (fast path, see infer_with_pa).
    partial = os.environ.get("OV_FAST_INFER", "0") != "0" and id(req) in _fastinfer_bound_ids
    call_kwargs, scatter_back = build_call_kwargs(compiled, ov_inputs, partial=partial)
    if not call_kwargs:
        return None
    result = infer_with_pa(req, compiled, call_kwargs)
    if scatter_back is not None:
        scatter_back()
    return result


def has_pa_inputs(compiled: CompiledModel) -> bool:
    """Return True if any input of `compiled` is a ``__pa__`` Parameter."""
    # Read-only: cached ports keep `compiled` alive, so a warmup call must not pin an evicted profile compile.
    layout = _port_layout_cache.get(id(compiled))
    if layout is not None:
        return any(layout[1])
    return any(n.startswith("__pa__") for p in compiled.inputs for n in p.get_names())


def should_skip_pa_infer() -> bool:
    """Detect vLLM warmup / profile_run (empty attn_metadata), whose output nobody reads, so eager is safe.

    A missing forward context returns False on purpose: eager can't write the KV cache, so skipping a real step would
    decode garbage silently, while PA without a context fails loudly in the binder.
    """
    try:
        from vllm.forward_context import get_forward_context
    except Exception:
        return False
    try:
        ctx = get_forward_context()
    except (AssertionError, RuntimeError):
        return False
    if ctx is None:
        return False
    am = getattr(ctx, "attn_metadata", None)
    # None at bootstrap, an empty dict during profile_run.
    if am is None:
        return True
    if isinstance(am, dict) and not am:
        return True
    return False


def build_call_kwargs(
    compiled: CompiledModel, ov_inputs: Sequence[Any], partial: bool = False,
) -> tuple[dict[ConstOutput, Any] | None, Callable[[], None] | None]:
    """Map ``__pa__`` inputs to side-channel tensors and the rest to `ov_inputs` in order.

    Returns (call_kwargs, scatter_back): call_kwargs is None without PA inputs; scatter_back must run after infer.
    With `partial`, the inputs that don't change between steps (KV tensors, sliding windows, ...) may be left out:
    the caller's request still holds them from an earlier full bind.
    """
    layout = _partial_layout_cache.get(id(compiled)) if partial else None
    if layout is not None:
        dynamic = bind_paged_attention_dynamic(compiled)
        if dynamic is not None:
            gdn_inputs, scatter_back = _bind_gdn_side_channel(compiled)
            port_of, positional_ports = layout
            if len(positional_ports) != len(ov_inputs):
                raise RuntimeError(f"PA graph has {len(positional_ports)} positional inputs but got {len(ov_inputs)} "
                                   "values")
            step_kwargs = {port_of[name]: value for name, value in dynamic.items()}
            for name, value in gdn_inputs.items():
                step_kwargs[port_of[name]] = value
            step_kwargs.update(zip(positional_ports, ov_inputs))
            return step_kwargs, scatter_back
    pa_inputs_by_pos = _bind_paged_attention_side_channel(compiled)
    gdn_inputs, scatter_back = _bind_gdn_side_channel(compiled)
    pa_inputs_by_pos.update(gdn_inputs)
    if not pa_inputs_by_pos:
        return None, None
    call_kwargs: dict[ConstOutput, Any] = {}
    positional = []
    name_to_port: dict[str, ConstOutput] = {}
    all_pa_bound = True
    for inp, pa_names in zip(*_port_layout(compiled)):
        pa_tensor = None
        for pa_name in pa_names:
            name_to_port[pa_name] = inp
            if pa_tensor is None:
                pa_tensor = pa_inputs_by_pos.get(pa_name)
        if pa_tensor is not None:
            call_kwargs[inp] = pa_tensor
        else:
            all_pa_bound = all_pa_bound and not pa_names
            positional.append(inp)
    # Values bind by position; a count mismatch means a dropped or extra input would shift every later port.
    if len(positional) != len(ov_inputs):
        raise RuntimeError(f"PA graph has {len(positional)} positional inputs but got {len(ov_inputs)} values")
    call_kwargs.update(zip(positional, ov_inputs))
    if all_pa_bound:
        _partial_layout_cache[id(compiled)] = (name_to_port, positional)
    return call_kwargs, scatter_back


def _bind_device_tensors(req: InferRequest, call_kwargs: dict[ConstOutput, Any]) -> dict[ConstOutput, Any]:
    """set_tensor the device-resident inputs (the GPU KV cache) by name and return the host rest.

    req.infer(dict) accepts host tensors only.
    """
    import openvino as _ov
    host = {}
    for port, value in call_kwargs.items():
        if isinstance(value, _ov.RemoteTensor):
            req.set_tensor(port.get_any_name(), value)
        else:
            host[port] = value
    return host


def infer_with_pa(
    req: InferRequest, compiled: CompiledModel, call_kwargs: dict[ConstOutput, Any],
) -> Mapping[ConstOutput, Any]:
    """Run req.infer with `call_kwargs`; OV_FAST_INFER=1 skips rebinding unchanged inputs.

    Falls back to plain req.infer only if binding fails. Inference errors propagate: inference already advanced the KV
    cache and GDN state, so a rerun would advance them twice.
    """
    import openvino as _ov
    if os.environ.get("OV_FAST_INFER", "0") == "0":
        return req.infer(_bind_device_tensors(req, call_kwargs), share_inputs=True, share_outputs=True)

    import numpy as np
    try:
        _pc_key = id(compiled)
        _ports = _fastinfer_port_cache.get(_pc_key)
        if _ports is None:
            _ports = list(compiled.inputs)
            _fastinfer_port_cache[_pc_key] = _ports
        _req_key = id(req)
        _known = _fastinfer_bound_ids.get(_req_key)
        fresh = _known is None or len(_known) != len(_ports)
        _bound: list[list[Any]] = [[0, None] for _ in range(len(_ports))] if fresh or _known is None else _known
        if fresh:
            _fastinfer_bound_ids[_req_key] = _bound
        _wrapped: dict[tuple[int, bool], Any] = {}  # one ov.Tensor per value: PA layers share their metadata arrays
        _index = _port_index_cache.get(_pc_key)
        if _index is None:
            _index = _port_index_cache[_pc_key] = {port: i for i, port in enumerate(_ports)}
        if fresh and len(call_kwargs) != len(_ports):
            raise RuntimeError("call_kwargs missing port")
        for _port, _val in call_kwargs.items():
            _pi_idx = _index[_port]
            _val_id = id(_val)
            _slot = _bound[_pi_idx]
            if _val_id == _slot[0] and _slot[1] is not None:
                continue  # already bound; ov.Tensor wrapper kept alive
            if isinstance(_val, _ov.RemoteTensor):
                # The GPU KV cache; set_tensor(port, ...) takes host tensors only.
                req.set_tensor(_port.get_any_name(), _val)
                _slot[0] = _val_id
                _slot[1] = _val
                continue
            if isinstance(_val, _ov.Tensor):
                _t = _val
            else:
                # bf16 arrives as float16 bits; wrap them with the port's type, or set_tensor rejects f16.
                _as_bf16 = (_port.get_element_type() == _ov.Type.bf16
                            and getattr(_val, "dtype", None) == np.float16)
                _t = _wrapped.get((_val_id, _as_bf16))
                if _t is None:
                    _t = (_ov.Tensor(_val, _val.shape, _ov.Type.bf16) if _as_bf16
                          else _ov.Tensor(_val, shared_memory=True))
                    _wrapped[(_val_id, _as_bf16)] = _t
            req.set_tensor(_port, _t)
            _slot[0] = _val_id
            _slot[1] = _t  # keep alive
    except Exception:
        _fastinfer_bound_ids.pop(id(req), None)
        return req.infer(_bind_device_tensors(req, call_kwargs), share_inputs=True, share_outputs=True)
    try:
        req.infer(share_outputs=True)
        outputs = _output_port_cache.get(_pc_key)
        if outputs is None:
            outputs = _output_port_cache[_pc_key] = list(compiled.outputs)
        # Fetched every call: an output fed by a Parameter shares the input's tensor, which the next call may rebind.
        return {out: req.get_tensor(out).data for out in outputs}
    except Exception:
        _fastinfer_bound_ids.pop(id(req), None)
        raise
