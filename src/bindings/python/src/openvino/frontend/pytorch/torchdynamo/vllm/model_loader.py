# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


"""vLLM model loader for NNCF hook-storage checkpoints (`load_format="nncf_hooks"`), safetensors or `.pt2`.

Translates NNCF's layout to quantization.py's "nncf" parameters at load time; config.json still needs a
`quantization_config`, since vLLM fixes each layer's parameters before reading any weight.
"""

import dataclasses
import logging
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from .quantization import _is_grouped, _unpack_uint4

if TYPE_CHECKING:
    import torch
    from vllm.config import ModelConfig

logger = logging.getLogger(__name__)

LOAD_FORMAT = "nncf_hooks"
_HOOK = "__nncf_hooks.post_hooks.{0}__0.0.{1}"
_registered: type[Any] | None = None
# Per-row int8 weights kept in stored form: lm_head's own, and the embedding
# (looked up as int8, and the source of a tied lm_head).
_LM_HEAD_SOURCES = ("lm_head.weight", "embed_tokens.weight")
# Input embeddings kept packed when stored grouped int4 (_keep_int4_embeddings).
_INT4_EMBEDDING_SOURCES = ("embed_tokens.weight", "embed_tokens_per_layer.weight")


def _hook_key(weight_name: str, field: str) -> str:
    """`model.layers.0.mlp.up_proj.weight` -> its hook-storage key."""
    return _HOOK.format(weight_name.replace(".", ":"), field)


def _dequantize(stored: "torch.Tensor", scale: "torch.Tensor", zero_point: "torch.Tensor | None",
                out_dtype: "torch.dtype") -> "torch.Tensor":
    """Dense [..., out, in] weight from any NNCF mode, in the scale's dtype; leading dims are fused MoE experts."""
    if scale.dim() >= 3:
        rows = scale.shape[:-2]
        weight = _unpack_uint4(stored).reshape(*scale.shape[:-1], -1)
        weight = weight.type(scale.dtype)
        if zero_point is None:
            # Symmetric nibbles carry a +8 bias to stay unsigned.
            weight = weight - 8
        else:
            zp = _unpack_uint4(zero_point).reshape(scale.shape)
            weight = weight - zp.type(scale.dtype)
    else:
        rows = scale.shape[:1]
        weight = stored.type(scale.dtype)
        if zero_point is not None:
            weight = weight - zero_point.type(scale.dtype)
    weight = weight * scale
    return weight.reshape(*rows, -1).type(out_dtype)


def _keep_int4_embeddings() -> bool:
    """Keep int4 embeddings packed: only on OV runs, where the plugin can look them up."""
    import os

    if os.environ.get("OV_INT4_EMBEDDING", "1") == "0":
        return False
    try:
        from vllm.config import get_current_vllm_config_or_none
        from openvino.frontend.pytorch.torchdynamo.vllm.plugin import _ov_requested
    except Exception:
        return False
    return _ov_requested(get_current_vllm_config_or_none())


def _attach_int4_embeddings(model: "torch.nn.Module", pending: "dict[str, tuple[Any, Any, Any]]") -> set[str]:
    """Hand each packed int4 table to the embedding of its shape; return the dense weights left unloaded.

    Matched by shape, not name, since vLLM renames checkpoint weights (Gemma-4 drops `language_model.`).
    vLLM pads the vocab to a multiple of 64; the table is padded to match with zero rows, never looked up.
    """
    from torch.nn import functional
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead, VocabParallelEmbedding)

    unloaded: set[str] = set()
    for module_name, module in model.named_modules():
        if not isinstance(module, VocabParallelEmbedding) or isinstance(module, ParallelLMHead):
            continue
        vocab, hidden = module.weight.shape
        rows = getattr(module, "org_vocab_size", vocab)
        for name, (stored, scale, zero_point) in list(pending.items()):
            if scale.shape[0] != rows or rows > vocab or stored.numel() * 2 != rows * hidden:
                continue
            if getattr(module, "tp_size", 1) > 1:
                raise ValueError(f"[OV plugin] {LOAD_FORMAT}: int4 embedding {name} "
                                 "needs tensor parallel size 1; set OV_INT4_EMBEDDING=0")
            groups = scale.shape[1]
            pad = vocab - rows
            # A zero scale dequantizes to exactly 0, sym or asym, as vLLM's dense padding rows are.
            module._ov_nncf_int4 = (
                functional.pad(stored.reshape(rows, hidden // 2), (0, 0, 0, pad)),
                functional.pad(scale, (0, 0, 0, 0, 0, pad)),
                None if zero_point is None else functional.pad(zero_point.reshape(rows, groups // 2), (0, 0, 0, pad)))
            unloaded.add(f"{module_name}.weight")
            del pending[name]
            # One table per embedding: a second of the same shape is for another embedding.
            break
    if pending:
        raise ValueError(f"[OV plugin] {LOAD_FORMAT}: no embedding of the shape of "
                         f"int4 {sorted(pending)}; set OV_INT4_EMBEDDING=0")
    return unloaded


def _pt2_state_dict(path: str) -> "dict[str, torch.Tensor]":
    """Weights of a `torch.export.save` archive, read without its graph (pytree can't rebuild HF ModelOutputs)."""
    import io

    import torch
    from torch.export.pt2_archive._package import PT2ArchiveReader, _load_state_dict

    state: "dict[str, torch.Tensor]" = {}
    try:
        with PT2ArchiveReader(path) as archive:
            for entry in archive.get_file_names():
                if entry.startswith("models/") and entry.endswith(".json"):
                    weights = _load_state_dict(archive, entry.removeprefix("models/").removesuffix(".json"))
                    if isinstance(weights, bytes):
                        # Legacy archives pickle the whole state_dict; weights_only refuses non-tensor objects.
                        weights = torch.load(io.BytesIO(weights), weights_only=True)
                    state.update(weights)
    except Exception as exc:
        raise ValueError(f"[OV plugin] {LOAD_FORMAT}: cannot read weights from {path}: {exc}") from exc
    return state


def _define_loader() -> type[Any]:
    import contextlib
    import glob
    import os

    from safetensors import safe_open
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.model_executor.model_loader.weight_utils import maybe_remap_moe_expert_param_name

    @register_model_loader(LOAD_FORMAT)
    class NNCFHooksModelLoader(DefaultModelLoader):
        """DefaultModelLoader with NNCF's hook layout translated in transit."""

        @staticmethod
        def _to_vllm(model: "torch.nn.Module", module: str) -> str | None:
            """HF module name -> vLLM's unstacked one (q_proj stays q_proj), or None if the model drops it."""
            mapper = getattr(model, "hf_to_vllm_mapper", None)
            if mapper is None:
                return module
            # What get_unstacked_mapper() did; vLLM 0.34 dropped it, and its get_rename_mapper()
            # also drops the None (skip) maps this needs.
            mapped = dataclasses.replace(mapper, orig_to_new_stacked={}).apply_list([module])
            return mapped[0] if mapped else None

        def _target_is_quantized(self, model: "torch.nn.Module", params: "dict[str, torch.nn.Parameter]",
                                 module: str) -> bool:
            """Does the vLLM layer this HF module loads into hold a qweight?"""
            vllm_module = self._to_vllm(model, module)
            if vllm_module is None:
                return False
            if f"{vllm_module}.qweight" in params:
                # Built unfused, e.g. the standalone q_proj of a KV-shared layer (vLLM >= 0.34).
                return True
            parent, _, leaf = vllm_module.rpartition(".")
            mapping = getattr(model, "packed_modules_mapping", {})
            for fused, sources in mapping.items():
                if leaf in sources:
                    leaf = fused
                    break
            return f"{parent}.{leaf}.qweight" in params

        def _experts_are_quantized(self, model: "torch.nn.Module", params: "dict[str, torch.nn.Parameter]",
                                   experts: str) -> bool:
            """Was the FusedMoE that HF module `experts` (`...mlp.experts`) loads into built int4?"""
            vllm_experts = self._to_vllm(model, experts)
            return vllm_experts is not None and any(
                f"{vllm_experts}{routed}.w13_qweight" in params for routed in ("", ".routed_experts"))

        def _expert_is_quantized(self, model: "torch.nn.Module", params: "dict[str, torch.nn.Parameter]",
                                 module: str) -> bool:
            """Is `module` one expert's projection (`...experts.{e}.gate_proj`) of a FusedMoE built int4?"""
            experts, expert, _ = (["", ""] + module.rsplit(".", 2))[-3:]
            return expert.isdigit() and self._experts_are_quantized(model, params, experts)

        @staticmethod
        def _expert_shards(module: str, stored: "torch.Tensor", scale: "torch.Tensor",
                           zero_point: "torch.Tensor | None") -> "Iterator[tuple[str, torch.Tensor]]":
            """Per-expert 2D `experts.{e}.{gate,up,down}_proj.*` from NNCF's fused 3D experts layout."""
            # 2D: FusedMoE's fused 3D path would misread the packed in/2 dim as a transposed hidden dim.
            experts, out_features, groups = scale.shape[:3]
            fields = {
                "qweight": stored.reshape(experts, out_features, -1),
                "scale": scale.reshape(experts, out_features, groups),
            }
            if zero_point is not None:
                fields["zero_point"] = _unpack_uint4(zero_point).reshape(experts, out_features, groups)
            parent, _, leaf = module.rpartition(".")
            projections: tuple[tuple[str, slice], ...]
            if leaf == "gate_up_proj":
                # HF's fused gate_up is [gate; up] along out, as vLLM's w13 is [w1; w3].
                half = out_features // 2
                projections = (("gate_proj", slice(0, half)), ("up_proj", slice(half, None)))
            else:
                projections = ((leaf, slice(None)),)
            for expert in range(experts):
                for projection, rows in projections:
                    for field, tensor in fields.items():
                        yield f"{parent}.{expert}.{projection}.{field}", tensor[expert, rows]

        @staticmethod
        @contextlib.contextmanager
        def _checkpoint(model_dir: str) -> "Iterator[tuple[set[str], Callable[[str], torch.Tensor]]]":
            """`(keys, get_tensor)` over all safetensors (else pt2) files; a scale may sit in another shard."""
            paths = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
            if paths:
                with contextlib.ExitStack() as stack:
                    owner: dict[str, Any] = {}
                    for path in paths:
                        shard = stack.enter_context(safe_open(path, framework="pt"))
                        owner.update(dict.fromkeys(shard.keys(), shard))
                    yield set(owner), lambda key: owner[key].get_tensor(key)
                return
            state: "dict[str, torch.Tensor]" = {}
            for path in sorted(glob.glob(os.path.join(model_dir, "*.pt2"))):
                state.update(_pt2_state_dict(path))
            yield set(state), state.__getitem__

        def _weights(self, model: "torch.nn.Module",
                     model_config: "ModelConfig") -> "Iterator[tuple[str, torch.Tensor]]":
            params = dict(model.named_parameters())
            out_dtype = model_config.dtype
            quant_config = getattr(model_config.hf_config, "quantization_config", None) or {}
            bits = quant_config.get("bits", 4)
            model._ov_nncf_int8_weights = {}
            model._ov_nncf_int4_pending = {}
            keep_int4 = _keep_int4_embeddings()
            # Grouped expert weights whose MoE layer was built dense; reported once, after loading.
            dense_experts: list[str] = []
            with self._checkpoint(model_config.model) as (keys, get_tensor):
                for name in sorted(keys):
                    if name.startswith("__nncf_hooks."):
                        # Consumed alongside the weight it belongs to.
                        continue
                    scale_key = _hook_key(name, "_scale")
                    if scale_key not in keys:
                        # Norms and anything else NNCF left alone.
                        yield name, get_tensor(name)
                        continue

                    stored = get_tensor(name)
                    scale = get_tensor(scale_key)
                    zp_key = _hook_key(name, "_zero_point")
                    zp = get_tensor(zp_key) if zp_key in keys else None
                    module = name.removesuffix(".weight")

                    if scale.dim() == 4 and self._experts_are_quantized(model, params, module.rpartition(".")[0]):
                        yield from self._expert_shards(module, stored, scale, zp)
                    elif (self._target_is_quantized(model, params, module)
                          or self._expert_is_quantized(model, params, module)):
                        # Already row-major over (out, in) or (out, in/2), so the reshapes are free.
                        # A per-expert projection lands in FusedMoE's w13_*/w2_* through its expert mapping.
                        out_features = scale.shape[0]
                        yield f"{module}.qweight", stored.reshape(out_features, -1)
                        yield f"{module}.scale", scale.reshape(out_features, -1)
                        if zp is not None:
                            # int4 zero points are packed; unpacked, they concatenate like `scale`.
                            zp = _unpack_uint4(zp) if bits == 4 else zp
                            yield f"{module}.zero_point", zp.reshape(out_features, -1)
                    elif (scale.dim() == 3 and keep_int4 and name.endswith(_INT4_EMBEDDING_SOURCES)
                          and (zp is None or scale.shape[1] % 2 == 0)):
                        # Left packed, and the dense weight unloaded; see _attach_int4_embeddings.
                        model._ov_nncf_int4_pending[name] = (stored, scale, zp)
                    else:
                        if ".experts." in name and _is_grouped(module, scale.dim()):
                            dense_experts.append(module)
                        if scale.dim() == 2 and name.endswith(_LM_HEAD_SOURCES):
                            # Per-row int8 kept so lm_head and the embedding stay compressed; read by
                            # embedding.install_compressed_embeddings, dropped by _install_ov_lm_head.
                            model._ov_nncf_int8_weights[name] = (stored, scale, zp)
                        yield name, _dequantize(stored, scale, zp, out_dtype)
            if dense_experts:
                logger.warning(
                    "[OV plugin] %s: %d grouped expert weights decompressed to %s, their MoE layers having been "
                    "built dense; check quantization_config.quantized_modules (first: %s)",
                    LOAD_FORMAT, len(dense_experts), out_dtype, dense_experts[0])

        def load_weights(self, model: "torch.nn.Module", model_config: "ModelConfig") -> None:
            loaded = model.load_weights(self._weights(model, model_config))
            unloaded = _attach_int4_embeddings(model, model.__dict__.pop("_ov_nncf_int4_pending", {}))
            # DefaultModelLoader skips this check for quantized models; here it catches unknown layouts.
            params = dict(model.named_parameters())
            # MoERunner reports `experts.w13_weight`; the parameter is `experts.routed_experts.w13_weight`.
            # vLLM's remap knows a fixed suffix list, which lacks NNCF's `w13_zero_point`.
            loaded = {maybe_remap_moe_expert_param_name(n, params) for n in loaded or ()}
            routed = {n.replace(".experts.", ".experts.routed_experts.", 1) for n in loaded - params.keys()}
            missing = set(params) - loaded - routed - unloaded
            if missing:
                raise ValueError(
                    f"[OV plugin] {LOAD_FORMAT}: not initialized from "
                    f"checkpoint: {sorted(missing)}")

    return NNCFHooksModelLoader


def register() -> type[Any] | None:
    """Add `load_format="nncf_hooks"` to vLLM, once (vLLM warns on a second registration)."""
    global _registered
    if _registered is None:
        try:
            _registered = _define_loader()
        except Exception as _e:
            logger.debug("[OV plugin] model loader not registered: %s", _e)
            return None
        logger.debug("[OV plugin] registered load format '%s'", LOAD_FORMAT)
    return _registered
