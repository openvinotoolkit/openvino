# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Verify the input embedding looks up the checkpoint's packed int4 table, bit-identical to the dense lookup."""

import os

import pytest

os.environ.setdefault("VLLM_USE_LAYERNAME", "0")

import torch

from openvino.frontend.pytorch.torchdynamo.vllm import embedding
from openvino.frontend.pytorch.torchdynamo.vllm.model_loader import _attach_int4_embeddings, _dequantize
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod, VocabParallelEmbedding)

_VOCAB, _HIDDEN, _GROUPS = 256, 128, 2


class _Embedding(VocabParallelEmbedding):
    """VocabParallelEmbedding without the tensor-parallel setup its __init__ needs."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.weight = torch.nn.Parameter(torch.empty(_VOCAB, _HIDDEN, dtype=torch.bfloat16), requires_grad=False)
        self.tp_size = 1
        self.quant_method = UnquantizedEmbeddingMethod()


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = _Embedding()


@pytest.mark.precommit
@pytest.mark.parametrize("asym", [True, False])
def test_int4_lookup_is_bit_identical(asym):
    torch.manual_seed(0)
    stored = torch.randint(0, 256, (_VOCAB * _HIDDEN // 2, 1), dtype=torch.uint8)
    scale = (torch.rand(_VOCAB, _GROUPS, 1) * 0.01 + 1e-3).to(torch.float16)
    zero_point = torch.randint(0, 256, (_VOCAB * _GROUPS // 2, 1), dtype=torch.uint8) if asym else None
    model = _Model()

    _attach_int4_embeddings(model, {"model.embed_tokens.weight": (stored, scale, zero_point)})
    embedding.install_compressed_embeddings(model, "CPU")

    assert isinstance(model.embed_tokens.quant_method, embedding._CompressedEmbeddingMethod)
    ids = torch.randint(0, _VOCAB, (7,))
    dense = _dequantize(stored, scale, zero_point, torch.bfloat16)
    assert torch.equal(model.embed_tokens(ids), torch.nn.functional.embedding(ids, dense))
