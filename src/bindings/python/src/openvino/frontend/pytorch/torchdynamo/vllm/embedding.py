# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


"""Look input embeddings up from the checkpoint's compressed NNCF table instead of a dense copy.

int4 (OV_INT4_EMBEDDING, on by default) never loads the dense weight; int8 (OV_INT8_EMBEDDING) needs it to match.
"""

import logging
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)


def match_int8(stash: "dict[str, tuple[Any, Any, Any]]", weight: "torch.Tensor") -> "tuple[Any, Any, Any] | None":
    """The stashed (stored, scale, zero_point) that decompresses to `weight`, or None."""
    import torch
    from openvino.frontend.pytorch.torchdynamo.vllm.model_loader import _dequantize

    rows = torch.linspace(0, weight.shape[0] - 1, 16).long()
    for stored, scale, zero_point in stash.values():
        if tuple(stored.shape) != tuple(weight.shape):
            continue
        dense = _dequantize(stored[rows], scale[rows],
                            None if zero_point is None else zero_point[rows], weight.dtype)
        if torch.equal(dense, weight[rows]):
            return stored, scale, zero_point
    return None


class _CompressedEmbeddingMethod:
    """Embedding lookup from the checkpoint's int8 (per-row) or int4 (grouped) table.

    Dequantizes only the gathered rows, bit-identical to a dense lookup; OV keeps the table as u8.
    """

    def __init__(self, base: Any) -> None:
        self.base = base

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def embedding(self, layer: "torch.nn.Module", input_: "torch.Tensor") -> "torch.Tensor":
        """Rows `input_` of the compressed table, dequantized to the dense weight's dtype."""
        import torch
        from torch.nn import functional
        scale = functional.embedding(input_, layer._ov_q_scale)
        rows = functional.embedding(input_, layer._ov_q_weight)
        zero_point = layer._ov_q_zero_point
        if layer._ov_q_bits == 4:
            # Packed nibbles, low first, grouped: scale [V, groups], as in _dequantize.
            groups = scale.shape[-1]
            rows = torch.stack((rows & 15, rows >> 4), dim=-1).reshape(*input_.shape, groups, -1)
            rows = rows.type(scale.dtype)
            if zero_point is None:
                # Symmetric nibbles carry a +8 bias to stay unsigned.
                rows = rows - 8
            else:
                zp = functional.embedding(input_, zero_point)
                zp = torch.stack((zp & 15, zp >> 4), dim=-1).reshape(*input_.shape, groups, 1)
                rows = rows - zp.type(scale.dtype)
            rows = (rows * scale.unsqueeze(-1)).reshape(*input_.shape, -1)
        else:
            rows = rows.type(scale.dtype)
            if zero_point is not None:
                rows = rows - functional.embedding(input_, zero_point).type(scale.dtype)
            rows = rows * scale
        # Not layer.weight.dtype: reading the dense weight would pull it into the graph.
        return rows.type(layer._ov_q_out_dtype)


def _set_embedding_table(module: "torch.nn.Module", base: Any, bits: "int | None", stored: Any = None,
                         scale: Any = None, zero_point: Any = None) -> None:
    """Point `module` at a compressed table, or back at its dense weight if `bits` is None."""
    module.register_buffer("_ov_q_weight", stored, persistent=False)
    module.register_buffer("_ov_q_scale", scale, persistent=False)
    module.register_buffer("_ov_q_zero_point", zero_point, persistent=False)
    module._ov_q_bits = bits
    module._ov_q_out_dtype = module.weight.dtype
    module.quant_method = base if bits is None else _CompressedEmbeddingMethod(base)


def install_compressed_embeddings(model: Any, device: str) -> None:
    """Point each input embedding at its compressed checkpoint table; runs before the lm_head install.

    int4 (dense weight never loaded) always; int8 while it matches the live weight, by default on GPU only.
    """
    try:
        import torch
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead, VocabParallelEmbedding)
    except Exception as _e:
        logger.debug("[OV plugin] compressed embedding skipped: %s", _e)
        return
    if not isinstance(model, torch.nn.Module):
        return
    int8_enabled = os.environ.get("OV_INT8_EMBEDDING", "0" if device.startswith("CPU") else "1") != "0"
    stash = getattr(model, "_ov_nncf_int8_weights", None) or {}
    for module in model.modules():
        if (not isinstance(module, VocabParallelEmbedding) or isinstance(module, ParallelLMHead)
                or getattr(module, "tp_size", 1) > 1):
            continue
        base = getattr(module.quant_method, "base", module.quant_method)
        int4 = getattr(module, "_ov_nncf_int4", None)
        if int4 is not None:
            stored, scale, zero_point = int4
            _set_embedding_table(module, base, 4, stored, scale.reshape(scale.shape[0], -1), zero_point)
            logger.info("[OV plugin] embedding %s looks up its int4 checkpoint table",
                        tuple(module.weight.shape))
            continue
        int8 = match_int8(stash, module.weight) if int8_enabled and not module.weight.is_meta else None
        if int8 is None:
            _set_embedding_table(module, base, None)
            continue
        _set_embedding_table(module, base, 8, *int8)
        logger.info("[OV plugin] embedding %s looks up its int8 checkpoint table",
                    tuple(module.weight.shape))


def int4_embedding_of(model: Any, weight: "torch.Tensor") -> "tuple[Any, Any, Any] | None":
    """The packed int4 table of the embedding whose (tied) weight is `weight`, or None."""
    if not hasattr(model, "modules"):
        return None
    for module in model.modules():
        if getattr(module, "weight", None) is weight and getattr(module, "_ov_nncf_int4", None) is not None:
            return module._ov_nncf_int4
    return None
