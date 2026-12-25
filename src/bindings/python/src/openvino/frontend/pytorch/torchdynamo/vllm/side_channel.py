# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


"""Bind the translator's "__pa__<layer>__<field>" Parameters from vllm.forward_context at infer time."""

import logging
import os
import re
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from openvino.frontend.pytorch.utils import pt_to_ov_type_map

if TYPE_CHECKING:
    from openvino import CompiledModel, Tensor, Type

logger = logging.getLogger(__name__)

# Per-layer KV-cache ov.Tensor wrappers, persisted across torch.compile invocations.
_pa_kv_ovt_cache: "dict[tuple[int, str | None], tuple[Tensor, Tensor, np.ndarray, np.ndarray]]" = {}


def _ov_tensor_over_torch(tensor: torch.Tensor, param_dt: "Type", _ov: ModuleType) -> "Tensor | None":
    """Zero-copy ov.Tensor over a contiguous, type-matching torch tensor, else None.

    numpy has no bfloat16, so bf16 goes through a same-width float16 view.
    """
    if not tensor.is_contiguous() or pt_to_ov_type_map.get(str(tensor.dtype)) != param_dt:
        return None
    npv = (tensor.view(torch.float16).numpy()
           if tensor.dtype == torch.bfloat16 else tensor.numpy())
    return _ov.Tensor(npv, _ov.Shape(list(tensor.shape)), param_dt)


_on_gpu_cache: dict[int, bool] = {}  # id(compiled) -> bool


def _on_gpu(compiled: "CompiledModel") -> bool:
    """Whether `compiled` executes on a GPU device, where OV owns the KV cache in device memory."""
    key = id(compiled)
    if key not in _on_gpu_cache:
        _on_gpu_cache[key] = any(str(d).startswith("GPU") for d in compiled.get_property("EXECUTION_DEVICES"))
    return _on_gpu_cache[key]


def _vllm_num_blocks(kv_cache: torch.Tensor) -> int:
    """Block count of a vLLM KV-cache view: rank 4 is (blocks, heads, block, K|V), rank 5 is (2, blocks, ...)."""
    return int(kv_cache.shape[0] if kv_cache.ndim == 4 else kv_cache.shape[1])


def _device_kv_tensors(num_blocks: int, compiled: "CompiledModel", port_names: tuple[str, ...],
                       _ov: ModuleType) -> list[Any]:
    """Allocate a layer's key/value cache in device memory, in the layout and precision the GPU plugin chose.

    vLLM's own buffers are shape-only placeholders on GPU and supply just the block count. The per-block shape and
    element type are read off the compiled port (the plugin's ConvertPagedAttnInputs sets them); the context is the
    shared Core's, the one the model was compiled through. No zero fill: PagedAttention writes a block before reading.
    """
    from openvino.frontend.pytorch.torchdynamo.compile import get_core
    device = next(str(d) for d in compiled.get_property("EXECUTION_DEVICES"))
    context = get_core().get_default_context(device)
    tensors = []
    for name in port_names:
        port = next(p for p in compiled.inputs if name in p.get_names())
        block_dims = [d.get_length() for d in list(port.get_partial_shape())[1:]]
        tensors.append(context.create_tensor(port.get_element_type(), _ov.Shape([num_blocks] + block_dims), {}))
    return tensors


# OV CPU PagedAttention requires block_size 32; larger multiples are re-blocked to it.
_PA_BLOCK_SIZE = 32
# The GPU PagedAttention kernel's block size (cldnn::paged_attention::block_size); vLLM's CPU platform only takes
# multiples of 32, so each vLLM block spans several GPU blocks.
_GPU_PA_BLOCK_SIZE = 16


def _kernel_block_size(compiled: "CompiledModel") -> int:
    return _GPU_PA_BLOCK_SIZE if _on_gpu(compiled) else _PA_BLOCK_SIZE


_pa_sliding_window_cache: dict[tuple[int, str], np.ndarray] = {}  # (id(compiled), layer_name) -> np.int32 array
# (id(compiled), layer_name) -> {meta_layer_name, layer_obj, kv_cache_id}; kv_cache_id invalidates on realloc.
_pa_layer_static_cache: dict[tuple[int, str], dict[str, Any]] = {}


# Zero placeholders for steps without attn_meta (warmup dummy_run).
def _zeros_1_i32() -> np.ndarray:
    return np.zeros(1, dtype=np.int32)


def _zeros_2_i32() -> np.ndarray:
    return np.zeros(2, dtype=np.int32)


def _zero_scalar_i32() -> np.ndarray:
    return np.array(0, dtype=np.int32)


# Bound on _pa_block_indices_by_content (equal tables reuse the arrays, so OV_FAST_INFER skips rebinding).
_PA_BLOCK_INDICES_STABLE_MAX = 256

# id(compiled) -> {layer_name: {field: parameter_name}}, built on first bind.
_pa_layout_cache: dict[int, dict[str, dict[str, str]]] = {}

_UNKNOWN_LAYER_RE = re.compile(r"unknown_layer(?:_(\d+))?$")
_LAYER_INDEX_RE = re.compile(r"layers\.(\d+)")
_PA_SUFFIX_RE = re.compile(r"_(\d+)$")


def _unknown_layer_index(placeholder: str) -> int | None:
    """'unknown_layer' -> 0, 'unknown_layer_3' -> 3; None for any other name."""
    match = _UNKNOWN_LAYER_RE.match(placeholder)
    if match is None:
        return None
    return int(match.group(1)) if match.group(1) else 0


def _sorted_layer_names(ctx: Any) -> list[str]:
    """Real vLLM layer names in model layer order, the order the translator emitted its placeholders."""
    try:
        names = list(ctx.attn_metadata.keys()) if isinstance(ctx.attn_metadata, dict) else []
    except Exception:
        return []

    # attn_metadata groups by KV-cache spec, not layer index.
    def _layer_idx(name: str) -> int:
        match = _LAYER_INDEX_RE.search(name)
        return int(match.group(1)) if match else -1
    if all(_layer_idx(n) >= 0 for n in names):
        names.sort(key=_layer_idx)
    return names


def _key_cache_type(compiled: "CompiledModel", fields: dict[str, str], layer_name: str, default: "Type") -> "Type":
    """Element type of the layer's key_cache Parameter, which KV_CACHE_PRECISION may have retyped."""
    target = fields.get("key_cache", f"__pa__{layer_name}__key_cache")
    for port in compiled.inputs:
        if target in port.get_names():
            return port.get_element_type()
    return default


def _pa_auto_detect_kv_geom(
    ctx: Any, meta_layer_name: str | None, placeholder_layer_name: str | None = None,
) -> tuple[int, int]:
    """Return (num_kv_heads, head_size) for one layer; head size can vary per layer (Gemma 4).

    Lookup order: real layer name, placeholder index (during warmup), model config, then (1, 1).
    """
    def _extract(layer_obj: Any) -> tuple[int, int] | None:
        try:
            hk = int(getattr(layer_obj, "num_kv_heads", 0)) or 0
            hs = int(getattr(layer_obj, "head_size", 0)) or 0
        except Exception:
            return None
        return (hk, hs) if hk and hs else None

    try:
        nc = ctx.no_compile_layers if ctx is not None else None
        if isinstance(nc, dict) and meta_layer_name is not None:
            got = _extract(nc.get(meta_layer_name))
            if got:
                return got
    except Exception:
        pass

    try:
        nc = ctx.no_compile_layers if ctx is not None else None
        if isinstance(nc, dict) and nc and placeholder_layer_name is not None:
            idx = _unknown_layer_index(placeholder_layer_name)
            if idx is not None:
                keys = list(nc.keys())
                if idx < len(keys):
                    got = _extract(nc.get(keys[idx]))
                    if got:
                        return got
    except Exception:
        pass

    try:
        from vllm.config import get_current_vllm_config
        cfg = get_current_vllm_config()
        mc = cfg.model_config
        pc = cfg.parallel_config
        hk = int(mc.get_num_kv_heads(pc))
        hs = int(mc.get_head_size())
        if hk and hs:
            return hk, hs
    except Exception:
        pass
    return 1, 1


_PA_FIELDS = (
    "key_cache", "value_cache", "past_lens", "subsequence_begins",
    "block_indices", "block_indices_begins", "max_context_len",
    # Raw vLLM inputs the translator derives past_lens etc. from in-graph.
    "seq_lens", "query_start_loc",
    "sliding_window",
)


def _as_i32_np(tensor: torch.Tensor) -> np.ndarray:
    """int32 numpy view of a CPU tensor (zero-copy when it already is contiguous int32)."""
    if tensor.dtype != torch.int32 or not tensor.is_contiguous():
        tensor = tensor.to(torch.int32).contiguous()
    return tensor.numpy()


# (block_size, blocks per sequence, the used part of the block table) -> stable (block_indices, begins)
_pa_block_indices_by_content: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}


def _block_indices(block_table: torch.Tensor, seq_lens: torch.Tensor,
                   block_size: int, gpu: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(block_indices, block_indices_begins) of vLLM's block table in the PA kernel's blocks (CPU 32, GPU 16 tokens).

    Keyed by content: a decode step usually maps to the previous step's arrays (the table changes once per block),
    which also lets OV_FAST_INFER skip rebinding them.
    """
    kernel_block = _GPU_PA_BLOCK_SIZE if gpu else _PA_BLOCK_SIZE
    bt_np = _as_i32_np(block_table)
    rows = bt_np.shape[0] if bt_np.ndim > 1 else 1
    flat_bt = bt_np.reshape(rows, -1)
    seq_np = _as_i32_np(seq_lens)
    bps_np = (seq_np + (block_size - 1)) // block_size
    used = int(bps_np.max()) if bps_np.size else 0
    _exact = block_size % kernel_block == 0  # noqa: S001 (int modulo, not %-formatting)
    ov_ratio = block_size // kernel_block if block_size > kernel_block and _exact else 1
    # GPU: exactly ceil(seq_len / kernel block) blocks per sequence, since the kernel derives where the next token
    # goes from the block list. That count changes within a vLLM block, so it is part of the key.
    kbps_np = (seq_np + (kernel_block - 1)) // kernel_block if gpu and ov_ratio > 1 else None
    key = (b"%d|%d|" % (block_size, kernel_block) + bps_np.tobytes()
           + (kbps_np.tobytes() if kbps_np is not None else b"") + flat_bt[:, :used].tobytes())
    cached = _pa_block_indices_by_content.get(key)
    if cached is not None:
        return cached
    block_indices_np = _zeros_1_i32()
    if rows > 0 and bps_np.sum() > 0:
        mask = np.arange(flat_bt.shape[1], dtype=np.int32)[None, :] < bps_np[:, None]
        bi = flat_bt[mask].astype(np.int32, copy=True)
        if kbps_np is not None:
            expanded = flat_bt[:, :, None] * ov_ratio + np.arange(ov_ratio, dtype=np.int32)
            expanded = expanded.reshape(rows, -1)
            in_use = np.arange(expanded.shape[1])[None, :] < kbps_np[:, None]
            bi = expanded[in_use].astype(np.int32, copy=True)
            bps_np = kbps_np
        elif ov_ratio > 1:
            offsets = np.arange(ov_ratio, dtype=np.int32)[None, :]
            scaled = bi[:, None] * ov_ratio
            bi = (scaled + offsets).reshape(-1)
        block_indices_np = bi
    begins = np.empty(rows + 1, dtype=np.int32)
    begins[0] = 0
    np.cumsum(bps_np * (1 if gpu else ov_ratio), out=begins[1:])
    if len(_pa_block_indices_by_content) >= _PA_BLOCK_INDICES_STABLE_MAX:
        _pa_block_indices_by_content.clear()
    result = _pa_block_indices_by_content[key] = (block_indices_np, begins)
    return result


def _shared_metadata(attn_meta: Any) -> dict[str, np.ndarray] | None:
    """Per-sequence arrays every PA layer shares (past_lens, seq_lens, ...), or None without them."""
    seq_lens = getattr(attn_meta, "seq_lens", None)
    qsl = getattr(attn_meta, "query_start_loc", None)
    if seq_lens is None or qsl is None:
        return None
    # Copies: vLLM refills its persistent buffers each step, and the arrays must stay as bound.
    seq_np = _as_i32_np(seq_lens).copy()
    qsl_np = _as_i32_np(qsl).copy()
    return {
        "seq_lens": seq_np,
        "query_start_loc": qsl_np,
        "past_lens": seq_np - (qsl_np[1:] - qsl_np[:-1]),
        "subsequence_begins": qsl_np,
        "max_context_len": np.array(int(seq_np.max()) if seq_np.size else 0, dtype=np.int32),
    }


# id(compiled) -> steady-state binding plan, see _pa_plan_bind.
_pa_plan_cache: dict[int, dict[str, Any]] = {}
_PA_SHARED_FIELDS = ("past_lens", "subsequence_begins", "max_context_len", "seq_lens", "query_start_loc")


def bind_paged_attention_dynamic(compiled: "CompiledModel") -> dict[str, Any] | None:
    """Only the per-step "__pa__" inputs from the recorded plan, or None when the full bind must run.

    Per-step: the shared per-sequence arrays and the block tables. The caller keeps the other inputs bound from an
    earlier full bind.
    """
    plan = _pa_plan_cache.get(id(compiled))
    if plan is None or os.environ.get("OV_PA_BIND_PLAN", "1") == "0":
        return None
    try:
        from vllm.forward_context import get_forward_context
        ctx = get_forward_context()
    except Exception:
        return None
    return _pa_plan_bind(plan, ctx, with_static=False)


def _pa_plan_bind(plan: dict[str, Any], ctx: Any, with_static: bool = True) -> dict[str, Any] | None:
    """Bind from the plan a full bind recorded: only the per-step arrays are rebuilt. None: take the full bind.

    Everything else the full bind resolves per layer (KV tensors, sliding windows, dummy inputs) is fixed until vLLM
    reallocates a KV cache or the step's layers change, which the checks below catch.
    """
    am = getattr(ctx, "attn_metadata", None)
    if not isinstance(am, dict) or not am:
        return None
    virtual_engine = getattr(ctx, "virtual_engine", 0)
    for layer_obj, kv_id in plan["kv_checks"]:
        kv = layer_obj.kv_cache
        if isinstance(kv, list):
            kv = kv[virtual_engine]
        if id(kv) != kv_id:
            return None
    shared_meta = am.get(plan["shared_from"])
    shared = _shared_metadata(shared_meta) if shared_meta is not None else None
    if shared is None:
        return None
    result = dict(plan["static"]) if with_static else {}
    for field, names in plan["shared_names"].items():
        value = shared[field]
        for name in names:
            result[name] = value
    per_table: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}  # layers of a KV group share a table
    for meta_name, block_size, bi_names, begins_names in plan["groups"]:
        meta = am.get(meta_name)
        block_table = getattr(meta, "block_table", None)
        seq_lens = getattr(meta, "seq_lens", None)
        if block_table is None or seq_lens is None:
            return None
        key = (id(block_table), block_size)
        arrays = per_table.get(key)
        if arrays is None:
            arrays = per_table[key] = _block_indices(block_table, seq_lens, block_size, plan["gpu"])
        bi, begins = arrays
        for name in bi_names:
            result[name] = bi
        for name in begins_names:
            result[name] = begins
    return result


def _bind_paged_attention_side_channel(compiled: "CompiledModel") -> dict[str, Any]:
    """Return {parameter_name: array or ov.Tensor} for every "__pa__" input, from vLLM's CPUAttentionMetadata."""
    try:
        from vllm.forward_context import get_forward_context
    except Exception:
        return {}

    try:
        ctx = get_forward_context()
    except AssertionError:
        ctx = None
    plan = _pa_plan_cache.get(id(compiled))
    if plan is not None and ctx is not None and os.environ.get("OV_PA_BIND_PLAN", "1") != "0":
        bound = _pa_plan_bind(plan, ctx)
        if bound is not None:
            return bound
    return _bind_paged_attention_full(compiled)


def _bind_paged_attention_full(compiled: "CompiledModel") -> dict[str, Any]:
    """Resolve every "__pa__" input from the forward context; records a plan for _pa_plan_bind on real steps."""
    try:
        from vllm.forward_context import get_forward_context
    except Exception:
        return {}

    try:
        ctx = get_forward_context()
    except AssertionError:
        # No ForwardContext on CPU warmup paths: bind dummies so PA doesn't segfault.
        ctx = None

    result: dict[str, Any] = {}
    layer_to_fields = _pa_layout_cache.get(id(compiled))
    if layer_to_fields is None:
        layer_to_fields = {}
        for inp in compiled.inputs:
            for nm in inp.get_names():
                if not nm.startswith("__pa__"):
                    continue
                rest = nm[len("__pa__"):]
                _suffix_match = _PA_SUFFIX_RE.search(rest)
                rest_stripped = rest[:_suffix_match.start()] if _suffix_match else rest
                layer_suffix = _suffix_match.group(0) if _suffix_match else ""
                for field in _PA_FIELDS:
                    suffix = "__" + field
                    if rest_stripped.endswith(suffix):
                        layer_name = rest_stripped[: -len(suffix)] + layer_suffix
                        layer_to_fields.setdefault(layer_name, {})[field] = nm
                        break
                break
        _pa_layout_cache[id(compiled)] = layer_to_fields

    # Per-seq metadata is identical across layers, so "shared" keys can use any real layer's.
    _first_real_layer = next(
        (ln for ln in layer_to_fields if ln != "shared"), None)

    _real_names: list[str] | None = None

    def _real_layer_names() -> list[str]:
        nonlocal _real_names
        if _real_names is None:
            _real_names = _sorted_layer_names(ctx) if ctx is not None else []
        return _real_names

    def _placeholder_to_real(placeholder: str) -> str | None:
        """Map 'unknown_layer_<i>' to real[i], modulo the layer count: the translator's counter spans compiles."""
        real = _real_layer_names()
        idx = _unknown_layer_index(placeholder) if real else None
        if idx is None:
            return None
        return real[idx % len(real)]  # noqa: S001 (int modulo, not %-formatting)

    _shared_meta = {
        "past_lens_np": _zeros_1_i32(),
        "subseq_begins_np": _zeros_2_i32(),
        "max_ctx_len_np": _zero_scalar_i32(),
        "seq_lens_np": _zeros_1_i32(),
        "qsl_np": _zeros_2_i32(),
    }
    _shared_built = False
    _bi_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}  # per-call block_indices dedup
    # What _pa_plan_bind needs to redo this bind with only the per-step arrays rebuilt.
    rec_static: dict[str, Any] = {}
    rec_shared: dict[str, list[str]] = {}
    rec_groups: dict[tuple[str, int], tuple[list[str], list[str]]] = {}
    rec_checks: list[tuple[Any, int]] = []
    rec_shared_from: str | None = None
    for layer_name, fields in layer_to_fields.items():
        attn_meta = None
        kv_cache = None
        _rec_block_size: int | None = None
        _static_key = (id(compiled), layer_name)
        _static = _pa_layer_static_cache.get(_static_key)
        if _static is not None:
            _cached_layer_obj = _static["layer_obj"]
            if _cached_layer_obj is not None:
                try:
                    _cur_kv = _cached_layer_obj.kv_cache
                    if isinstance(_cur_kv, list):
                        _cur_kv = _cur_kv[ctx.virtual_engine] if ctx is not None else _cur_kv[0]
                    if id(_cur_kv) != _static["kv_cache_id"]:
                        _static = None
                except Exception:
                    _static = None

        if _static is None:
            if layer_name == "shared":
                meta_layer_name = (
                    (_placeholder_to_real(_first_real_layer) if _first_real_layer else None)
                    or next(iter(_real_layer_names()), None)
                )
            else:
                meta_layer_name = _placeholder_to_real(layer_name) or layer_name
            layer_obj = None
            _resolved_kv_id = None
            if ctx is not None and layer_name != "shared":
                try:
                    nc_layers = ctx.no_compile_layers
                    layer_obj = nc_layers.get(meta_layer_name) if isinstance(nc_layers, dict) else None
                    # KV sharing (Gemma-4 hybrid): redirect to the target layer.
                    kv_sharing_tgt = (getattr(layer_obj, "kv_sharing_target_layer_name", None)
                                      if layer_obj is not None else None)
                    if kv_sharing_tgt is not None:
                        tgt_obj = nc_layers.get(kv_sharing_tgt) if isinstance(nc_layers, dict) else None
                        if tgt_obj is not None:
                            layer_obj = tgt_obj
                            meta_layer_name = kv_sharing_tgt
                    if layer_obj is not None and hasattr(layer_obj, "kv_cache"):
                        _kvc = layer_obj.kv_cache
                        if isinstance(_kvc, list):
                            _kvc = _kvc[ctx.virtual_engine]
                        _resolved_kv_id = id(_kvc)
                except Exception:
                    pass
            _static = {
                "meta_layer_name": meta_layer_name,
                "layer_obj": layer_obj,
                "kv_cache_id": _resolved_kv_id,
            }
            _pa_layer_static_cache[_static_key] = _static

        meta_layer_name = _static["meta_layer_name"]
        layer_obj = _static["layer_obj"]

        if ctx is not None:
            try:
                if meta_layer_name is not None:
                    am_map = ctx.attn_metadata
                    if isinstance(am_map, dict):
                        attn_meta = am_map.get(meta_layer_name)
                if layer_name != "shared" and layer_obj is not None and hasattr(layer_obj, "kv_cache"):
                    kv_cache = layer_obj.kv_cache
                    if isinstance(kv_cache, list):
                        kv_cache = kv_cache[ctx.virtual_engine]
            except Exception:
                pass

        key_cache_np = value_cache_np = None
        key_cache_ovt = value_cache_ovt = None
        if kv_cache is not None:
            try:
                # Keyed by the buffer, not id(compiled): prefill and decode graphs must share one OV tensor.
                cache_key = (id(kv_cache), meta_layer_name)
                cached = _pa_kv_ovt_cache.get(cache_key)
                if cached is not None:
                    key_cache_ovt, value_cache_ovt, key_cache_np, value_cache_np = cached
                elif _on_gpu(compiled):
                    import openvino as _ov
                    _gpu_ratio = max(int(kv_cache.shape[-2]) // _GPU_PA_BLOCK_SIZE, 1) if kv_cache.ndim >= 4 else 1
                    key_cache_ovt, value_cache_ovt = _device_kv_tensors(
                        _vllm_num_blocks(kv_cache) * _gpu_ratio, compiled,
                        (fields.get("key_cache", f"__pa__{layer_name}__key_cache"),
                         fields.get("value_cache", f"__pa__{layer_name}__value_cache")), _ov)
                    # Device tensors have no host view; the *_np slots only mark the cache as bound.
                    key_cache_np, value_cache_np = key_cache_ovt, value_cache_ovt
                    _pa_kv_ovt_cache[cache_key] = (key_cache_ovt, value_cache_ovt, key_cache_np, value_cache_np)
                else:
                    # The rank-4 CPU KV cache holds K then V as two contiguous halves; unbind(0) is the wrong axis.
                    if kv_cache.ndim == 4:
                        _nb, _hk, _bs, _last = kv_cache.shape
                        _flat = kv_cache.view(-1)
                        _half = _flat.numel() // 2
                        kc = _flat[:_half].view(_nb, _hk, _bs, _last // 2)
                        vc = _flat[_half:].view(_nb, _hk, _bs, _last // 2)
                    else:
                        kc, vc = kv_cache.unbind(0)
                    import openvino as _ov
                    _kv_shape = tuple(kc.shape)
                    # Re-block a larger multiple of 32 to (N * ratio, Hk, 32, S).
                    if (len(_kv_shape) >= 4 and _kv_shape[-2] > _PA_BLOCK_SIZE
                            and _kv_shape[-2] % _PA_BLOCK_SIZE == 0):
                        _ratio = _kv_shape[-2] // _PA_BLOCK_SIZE
                        _param_shape = ((_kv_shape[0] * _ratio,) + _kv_shape[1:-2]
                                        + (_PA_BLOCK_SIZE, _kv_shape[-1]))
                    else:
                        _param_shape = _kv_shape
                    _param_dt = _key_cache_type(compiled, fields, layer_name, _ov.Type.f32)
                    # Alias vLLM's buffer when possible: OV is the only writer, so a copy only doubles the cache.
                    key_cache_ovt = value_cache_ovt = None
                    if (tuple(_param_shape) == tuple(_kv_shape)
                            and os.environ.get("OV_KV_ALIAS", "1") != "0"):
                        try:
                            key_cache_ovt = _ov_tensor_over_torch(kc, _param_dt, _ov)
                            value_cache_ovt = _ov_tensor_over_torch(vc, _param_dt, _ov)
                            if key_cache_ovt is None or value_cache_ovt is None:
                                key_cache_ovt = value_cache_ovt = None
                        except Exception as _e:
                            key_cache_ovt = value_cache_ovt = None
                            logger.debug("[OV plugin] KV alias failed, copying: %s", _e)
                    if key_cache_ovt is None:
                        key_cache_ovt = _ov.Tensor(_param_dt, _param_shape)
                        value_cache_ovt = _ov.Tensor(_param_dt, _param_shape)
                        key_cache_ovt.data.fill(0)
                        value_cache_ovt.data.fill(0)
                    else:
                        assert value_cache_ovt is not None
                        # vLLM zeroed the pool and PA writes each block before reading it.
                        logger.debug("[OV plugin] KV cache aliased for %s (%s)",
                                     cache_key, _param_dt)
                    key_cache_np = key_cache_ovt.data
                    value_cache_np = value_cache_ovt.data
                    _pa_kv_ovt_cache[cache_key] = (
                        key_cache_ovt, value_cache_ovt, key_cache_np, value_cache_np)
            except Exception:
                # A real step can't run on the dummy cache below.
                if attn_meta is not None:
                    logger.error("[OV plugin] KV cache bind failed for layer %r", layer_name)
                    raise
        if key_cache_np is None and attn_meta is not None and "key_cache" in fields:
            raise RuntimeError(
                f"OpenVINO vLLM backend: no KV cache to bind for attention layer {layer_name!r} "
                f"(resolved as {meta_layer_name!r}) during a real forward step")
        if key_cache_np is None and ("key_cache" in fields or "value_cache" in fields) and _on_gpu(compiled):
            import openvino as _ov
            key_cache_ovt, value_cache_ovt = _device_kv_tensors(
                1, compiled, (fields.get("key_cache", f"__pa__{layer_name}__key_cache"),
                              fields.get("value_cache", f"__pa__{layer_name}__value_cache")), _ov)
            key_cache_np, value_cache_np = key_cache_ovt, value_cache_ovt
        if key_cache_np is None and ("key_cache" in fields or "value_cache" in fields):
            # Dummy cache; Hk/S must match the real ones, or CPU PA caches 1/1 and later asserts.
            import openvino as _ov_fb
            _fb_kv_heads, _fb_head_size = _pa_auto_detect_kv_geom(
                ctx, meta_layer_name, placeholder_layer_name=layer_name)
            _fb_block = _PA_BLOCK_SIZE
            _fb_dt_ov = _key_cache_type(compiled, fields, layer_name, _ov_fb.Type.f32)
            _fb_shape = (1, _fb_kv_heads, _fb_block, _fb_head_size)
            key_cache_ovt = _ov_fb.Tensor(_fb_dt_ov, _fb_shape)
            value_cache_ovt = _ov_fb.Tensor(_fb_dt_ov, _fb_shape)
            key_cache_np = key_cache_ovt.data if _fb_dt_ov != _ov_fb.Type.bf16 else None
            value_cache_np = value_cache_ovt.data if _fb_dt_ov != _ov_fb.Type.bf16 else None

        if not _shared_built and attn_meta is not None:
            try:
                shared = _shared_metadata(attn_meta)
                if shared is not None:
                    _shared_meta = {"seq_lens_np": shared["seq_lens"], "qsl_np": shared["query_start_loc"],
                                    "past_lens_np": shared["past_lens"],
                                    "subseq_begins_np": shared["subsequence_begins"],
                                    "max_ctx_len_np": shared["max_context_len"]}
                    rec_shared_from = meta_layer_name
                _shared_built = True
            except Exception:
                logger.error("[OV plugin] attention metadata bind failed for layer %r", layer_name)
                raise

        # Each KV-cache group (Gemma 4 hybrid) has its own block_table.
        block_indices_np = _zeros_1_i32()
        block_indices_begins_np = _zeros_2_i32()
        if attn_meta is not None and kv_cache is not None:
            try:
                seq_lens = getattr(attn_meta, "seq_lens", None)
                block_table = getattr(attn_meta, "block_table", None)
                if block_table is not None and seq_lens is not None:
                    # The second-to-last dim in both the rank-5 and the rank-4 layout.
                    block_size = (int(kv_cache.shape[-2]) if kv_cache.ndim >= 4
                                  else _kernel_block_size(compiled))
                    _bi_key = (id(block_table), block_size)
                    _bi_cached = _bi_cache.get(_bi_key)
                    if _bi_cached is None:
                        _bi_cached = _bi_cache[_bi_key] = _block_indices(block_table, seq_lens, block_size,
                                                                         _on_gpu(compiled))
                    block_indices_np, block_indices_begins_np = _bi_cached
                    _rec_block_size = block_size
            except Exception:
                logger.error("[OV plugin] block table bind failed for layer %r", layer_name)
                raise

        _sw_key = (id(compiled), layer_name)
        sliding_window_np = _pa_sliding_window_cache.get(_sw_key)
        if sliding_window_np is None:
            sliding_window_val = 0
            if ctx is not None and layer_name != "shared":
                try:
                    nc_layers = ctx.no_compile_layers
                    lo = nc_layers.get(meta_layer_name) if isinstance(nc_layers, dict) else None
                    sw = None
                    if lo is not None:
                        impl = getattr(lo, "impl", None)
                        sw = getattr(impl, "sliding_window", None) if impl is not None else None
                        if sw is None:
                            sw = getattr(lo, "sliding_window", None)
                    if sw is not None:
                        # vLLM: tuple, -1 for full attention. OV PA: scalar, 0 for disabled.
                        if isinstance(sw, (tuple, list)):
                            sw = sw[0] if sw else -1
                        sw_int = int(sw)
                        sliding_window_val = 0 if sw_int < 0 else sw_int
                except Exception:
                    pass
            sliding_window_np = np.array(sliding_window_val, dtype=np.int32)
            _pa_sliding_window_cache[_sw_key] = sliding_window_np

        _sm = _shared_meta
        values = {
            "key_cache": key_cache_ovt if key_cache_ovt is not None else key_cache_np,
            "value_cache": value_cache_ovt if value_cache_ovt is not None else value_cache_np,
            "past_lens": _sm["past_lens_np"],
            "subsequence_begins": _sm["subseq_begins_np"],
            "block_indices": block_indices_np,
            "block_indices_begins": block_indices_begins_np,
            "max_context_len": _sm["max_ctx_len_np"],
            "seq_lens": _sm["seq_lens_np"],
            "query_start_loc": _sm["qsl_np"],
            "sliding_window": sliding_window_np,
        }
        for field, name in fields.items():
            result[name] = values[field]
            if field in _PA_SHARED_FIELDS and _shared_built and rec_shared_from is not None:
                rec_shared.setdefault(field, []).append(name)
            elif field in ("block_indices", "block_indices_begins") and _rec_block_size is not None:
                group = rec_groups.setdefault((meta_layer_name, _rec_block_size), ([], []))
                group[0 if field == "block_indices" else 1].append(name)
            else:
                rec_static[name] = values[field]
        if layer_obj is not None and kv_cache is not None:
            rec_checks.append((layer_obj, id(kv_cache)))

    if ctx is not None and rec_shared_from is not None:
        _pa_plan_cache[id(compiled)] = {
            "static": rec_static, "shared_names": rec_shared, "shared_from": rec_shared_from,
            "groups": [(meta, bs, names[0], names[1]) for (meta, bs), names in rec_groups.items()],
            "kv_checks": rec_checks, "gpu": _on_gpu(compiled),
        }
    return result


# --- Gated DeltaNet (linear attention) ---------------------------------------
# vLLM's state pages aren't dense OV tables: gather active slots before infer, scatter back after.

# id(compiled) -> {"layers": {layer: {field: param}}, "shared": {field: param}, "types": {param: type}}
_gdn_layout_cache: dict[int, dict[str, dict[str, Any]]] = {}


def _gdn_layout(compiled: "CompiledModel") -> dict[str, dict[str, Any]]:
    layout = _gdn_layout_cache.get(id(compiled))
    if layout is None:
        layers: dict[str, dict[str, str]] = {}
        shared: dict[str, str] = {}
        types: dict[str, Type] = {}
        for inp in compiled.inputs:
            for name in inp.get_names():
                if not name.startswith("__pa__gdn__"):
                    continue
                types[name] = inp.get_element_type()
                layer, _, field = name[len("__pa__gdn__"):].rpartition("__")
                if layer == "shared":
                    shared[field] = name
                else:
                    layers.setdefault(layer, {})[field] = name
                break
        layout = {"layers": layers, "shared": shared, "types": types}
        _gdn_layout_cache[id(compiled)] = layout
    return layout


class _GdnOwnedState:
    """GDN conv/recurrent state kept in OV-layout tables between steps (OV_GDN_OWN_STATE=1, the default).

    vLLM's state cache packs each slot into a padded page in its own layout and dtype, so binding it directly isn't
    possible, and copying it in and out costs ~1 MB per layer per step. Only OV runs the GDN layers, so the state
    can live in dense tables, one row per vLLM state slot in use, which the kernel updates in place. vLLM's buffer
    then goes unused; anything that reads it (mamba_cache_mode other than "none") keeps the copy path.

    Rows are never freed by request: a slot vLLM hands to a new request arrives with no computed tokens (fresh), so
    its row is zeroed before use. That keeps state correct under continuous batching and preemption without
    tracking request lifetimes, with at most one row per state slot.
    """

    def __init__(self) -> None:
        self.runner: Any = None
        self.rows: dict[int, int] = {}  # vLLM state slot -> table row
        self.tables: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # layer -> (conv, recurrent)
        self.ov_tensors: dict[int, Any] = {}
        self.cache_key: tuple[int, ...] = ()
        # Last full bind's per-layer tensors and the tables' row capacity; reset with the tables.
        self.steady: "dict[str, Any] | None" = None
        self.shared_by_rows: dict[tuple[int, ...], dict[str, np.ndarray]] = {}

    def usable(self, ctx: Any, layers: "dict[str, dict[str, str]]") -> bool:
        runner = self.runner
        if os.environ.get("OV_GDN_OWN_STATE", "1") == "0" or runner is None:
            return False
        if getattr(getattr(runner, "cache_config", None), "mamba_cache_mode", "none") != "none":
            return False
        key = tuple(id(ctx.no_compile_layers[name].kv_cache[1]) for name in layers)
        if key != self.cache_key:  # vLLM (re)allocated its caches: start over
            self.reset()
            self.cache_key = key
        return True

    def reset(self) -> None:
        for store in (self.rows, self.tables, self.ov_tensors, self.shared_by_rows):
            store.clear()
        self.steady = None

    def assign(self, slots: "list[int]", fresh: "list[bool]") -> tuple["list[int]", "list[int]"]:
        """Rows for this step's slots, and the rows to zero (new sequences, or slots reused by one)."""
        rows, zero = [], []
        for slot, is_fresh in zip(slots, fresh):
            row = self.rows.get(slot)
            if row is None:
                row = self.rows[slot] = len(self.rows)
                zero.append(row)
            elif is_fresh:
                zero.append(row)
            rows.append(row)
        return rows, zero

    def table(self, layer: str, conv_shape: "tuple[int, int]", conv_dt: torch.dtype,
              rec_shape: "tuple[int, int, int]", rec_dt: torch.dtype, need: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self.tables.get(layer)
        if entry is None or entry[0].shape[0] < need:
            cap = max(need, 2 * (entry[0].shape[0] if entry is not None else 1), 4)
            conv = torch.zeros((cap, *conv_shape), dtype=conv_dt)
            rec = torch.zeros((cap, *rec_shape), dtype=rec_dt)
            if entry is not None:
                conv[: entry[0].shape[0]] = entry[0]
                rec[: entry[1].shape[0]] = entry[1]
                for old in entry:  # their OV wrappers would keep the old tables alive
                    self.ov_tensors.pop(id(old), None)
            entry = self.tables[layer] = (conv, rec)
        return entry

    def ov_tensor(self, tensor: torch.Tensor, ov_type: Any, ov: Any) -> Any:
        ovt = self.ov_tensors.get(id(tensor))
        if ovt is None or ovt[0] is not tensor:
            ovt = self.ov_tensors[id(tensor)] = (tensor, _ov_tensor_over_torch(tensor, ov_type, ov))
        return ovt[1]


_gdn_state = _GdnOwnedState()


def set_gdn_runner(runner: Any) -> None:
    """The model runner, for its cache config; set at load."""
    _gdn_state.runner = runner


def _bind_gdn_owned(ctx: Any, layout: "dict[str, Any]", ov: Any, ov_to_torch: "dict[Any, torch.dtype]",
                    num_seqs: int, qsl: torch.Tensor, idx: torch.Tensor,
                    fresh: "torch.Tensor | None") -> dict[str, Any]:
    """Bind the OV-owned state tables: no per-step copies, the kernel reads and writes each request's row."""
    slots = idx.tolist()
    rows, zero = _gdn_state.assign(slots, fresh.tolist() if fresh is not None else [False] * num_seqs)
    need = max(rows) + 1 if rows else 1
    # Steady state (no new rows, tables big enough): the layers' tensors are the ones bound last step.
    steady = _gdn_state.steady
    if steady is not None and not zero and need <= steady["capacity"] and steady["layout"] is layout:
        bound = dict(steady["tensors"])
        bound.update(_gdn_shared_values(layout, qsl, rows, num_seqs))
        return bound
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    types = layout["types"]
    dim_first = is_conv_state_dim_first()
    result: dict[str, Any] = {}
    zero_t = torch.tensor(zero, dtype=torch.long) if zero else None
    for layer_name, fields in layout["layers"].items():
        conv_name, rec_name = fields["gdn_conv_state"], fields["gdn_recurrent_state"]
        conv_src, rec_src = ctx.no_compile_layers[layer_name].kv_cache[0], ctx.no_compile_layers[layer_name].kv_cache[1]
        heads, v_dim, k_dim = rec_src.shape[1:]
        # vLLM keeps K-1 conv inputs, OV a K-wide window; vLLM's [K-1, C] layout transposes when not dim-first.
        channels, width = ((conv_src.shape[1], conv_src.shape[2] + 1) if dim_first
                           else (conv_src.shape[2], conv_src.shape[1] + 1))
        conv_t, rec_t = _gdn_state.table(layer_name, (channels, width), ov_to_torch[types[conv_name]],
                                         (heads, v_dim, k_dim), ov_to_torch[types[rec_name]], need)
        if zero_t is not None:
            conv_t.index_fill_(0, zero_t, 0)
            rec_t.index_fill_(0, zero_t, 0)
        result[conv_name] = _gdn_state.ov_tensor(conv_t, types[conv_name], ov)
        result[rec_name] = _gdn_state.ov_tensor(rec_t, types[rec_name], ov)
    _gdn_state.steady = {"layout": layout, "tensors": dict(result),
                         "capacity": min(t[0].shape[0] for t in _gdn_state.tables.values())}
    result.update(_gdn_shared_values(layout, qsl, rows, num_seqs))
    return result


def _gdn_shared_values(layout: "dict[str, Any]", qsl: torch.Tensor, rows: "list[int]", num_seqs: int) -> dict[str, Any]:
    """The owned path's per-step metadata; the row-dependent arrays are reused while the rows don't change."""
    key = tuple(rows)
    cached = _gdn_state.shared_by_rows.get(key)
    if cached is None:
        if len(_gdn_state.shared_by_rows) >= 64:
            _gdn_state.shared_by_rows.clear()
        row_arr = np.asarray(rows, dtype=np.int32)
        cached = _gdn_state.shared_by_rows[key] = {
            # Kernel reads block 0 and writes block 1: the request's row, updated in place.
            "gdn_block_indices": np.repeat(row_arr, 2),
            "gdn_block_indices_begins": np.arange(0, 2 * num_seqs + 1, 2, dtype=np.int32),
            "gdn_processed_tokens": np.zeros(num_seqs, dtype=np.int32),
            "gdn_cache_interval": np.zeros(num_seqs, dtype=np.int32),
        }
    shared_vals = dict(cached)
    shared_vals["gdn_subsequence_begins"] = _as_i32_np(qsl).copy()
    return {name: shared_vals[field] for field, name in layout["shared"].items()}


def _bind_gdn_side_channel(compiled: "CompiledModel") -> tuple[dict[str, Any], Callable[[], None] | None]:
    """Bind GDN state tables and metadata; returns (inputs, scatter_back or None)."""
    layout = _gdn_layout(compiled)
    if not layout["layers"]:
        return {}, None
    import openvino as _ov
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    ov_to_torch = {_ov.Type.f32: torch.float32, _ov.Type.bf16: torch.bfloat16, _ov.Type.f16: torch.float16}
    ctx = get_forward_context()
    types = layout["types"]
    dim_first = is_conv_state_dim_first()
    result: dict[str, Any] = {}
    writebacks = []
    num_seqs: int
    qsl: torch.Tensor
    idx: torch.Tensor
    step_meta = fresh = None
    owned = _gdn_state.usable(ctx, layout["layers"])
    for layer_name, fields in layout["layers"].items():
        layer = ctx.no_compile_layers[layer_name]
        meta = ctx.attn_metadata[layer_name]
        if meta is not step_meta:
            assert meta.spec_sequence_masks is None, "speculative decoding is not supported for GDN layers"
            seqs = meta.num_decodes + meta.num_prefills
            layer_qsl = meta.non_spec_query_start_loc[: seqs + 1]
            if step_meta is None:
                num_seqs, qsl = seqs, layer_qsl
            else:
                assert seqs == num_seqs, "GDN layers disagree on batch size"
                assert torch.equal(layer_qsl, qsl), "GDN layers disagree on batch layout"
            idx = meta.non_spec_state_indices_tensor[:seqs].long()
            fresh = None
            if meta.has_initial_state is not None:
                fresh = ~meta.has_initial_state[:seqs].bool()
                if not bool(fresh.any()):
                    fresh = None
            step_meta = meta
            if owned:
                continue  # all layers share the step's metadata; the owned path binds every layer at once
        if owned:
            continue
        conv_src, rec_src = layer.kv_cache[0], layer.kv_cache[1]
        # vLLM's kernels read the [slots, H, V, K]-shaped buffer as [slots, H, K, V].
        slots, heads, v_dim, k_dim = rec_src.shape
        rec_src = rec_src.view(slots, heads, k_dim, v_dim)

        # vLLM keeps K-1 inputs; OV's K-wide window shifts column 0 out first.
        conv_name = fields["gdn_conv_state"]
        conv_dt = ov_to_torch[types[conv_name]]
        prev = conv_src[idx]
        if not dim_first:
            prev = prev.transpose(1, 2)  # [n, K-1, C] -> [n, C, K-1]
        conv = torch.empty((num_seqs, prev.shape[1], prev.shape[2] + 1), dtype=conv_dt)
        conv[:, :, 0] = 0
        conv[:, :, 1:] = prev
        rec_name = fields["gdn_recurrent_state"]
        # OV's table is [n, H, V, K]; index_select on the transposed view gathers it in one copy.
        rec = rec_src.transpose(-1, -2).index_select(0, idx).to(ov_to_torch[types[rec_name]]).contiguous()
        if fresh is not None:
            conv[fresh] = 0
            rec[fresh] = 0
        result[conv_name] = _ov_tensor_over_torch(conv, types[conv_name], _ov)
        result[rec_name] = _ov_tensor_over_torch(rec, types[rec_name], _ov)
        writebacks.append((conv_src, rec_src, idx, conv, rec))

    if owned:
        return _bind_gdn_owned(ctx, layout, _ov, ov_to_torch, num_seqs, qsl, idx, fresh), None
    rows = np.arange(num_seqs, dtype=np.int32)
    shared_vals = {
        "gdn_subsequence_begins": qsl.to(torch.int32).contiguous().numpy(),
        # Kernel reads block 0 and writes block 1: both are compact row i.
        "gdn_block_indices": np.repeat(rows, 2),
        "gdn_block_indices_begins": np.arange(0, 2 * num_seqs + 1, 2, dtype=np.int32),
        "gdn_processed_tokens": np.zeros(num_seqs, dtype=np.int32),
        "gdn_cache_interval": np.zeros(num_seqs, dtype=np.int32),
    }
    for field, name in layout["shared"].items():
        result[name] = shared_vals[field]

    def scatter_back() -> None:
        for conv_dst, rec_dst, idx, conv, rec in writebacks:
            new_conv = conv[:, :, 1:]
            if not dim_first:
                new_conv = new_conv.transpose(1, 2)
            conv_dst[idx] = new_conv.to(conv_dst.dtype)
            rec_dst[idx] = rec.transpose(-1, -2).to(rec_dst.dtype)

    return result, scatter_back


def clear_caches() -> None:
    """Drop every per-model binding cache: their id() keys are reused once the models are freed."""
    for cache in (_pa_kv_ovt_cache, _pa_sliding_window_cache, _pa_layer_static_cache, _pa_layout_cache,
                  _gdn_layout_cache, _pa_plan_cache, _pa_block_indices_by_content, _on_gpu_cache):
        cache.clear()
    # Only the binding state: the rows hold in-flight requests' state, which a weight update must not drop.
    _gdn_state.steady = None
    _gdn_state.shared_by_rows.clear()
