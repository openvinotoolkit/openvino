# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Verify the input embedding looks up the checkpoint's int8 table, bit-identical to the dense lookup."""

import os

import pytest

os.environ.setdefault("VLLM_USE_LAYERNAME", "0")

import torch

from openvino.frontend.pytorch.torchdynamo.vllm import embedding
from openvino.frontend.pytorch.torchdynamo.vllm.model_loader import _dequantize
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod, VocabParallelEmbedding)

_VOCAB, _HIDDEN = 256, 64


class _Embedding(VocabParallelEmbedding):
    """VocabParallelEmbedding without the tensor-parallel setup its __init__ needs."""

    def __init__(self, weight):
        torch.nn.Module.__init__(self)
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.tp_size = 1
        self.quant_method = UnquantizedEmbeddingMethod()


class _Model(torch.nn.Module):
    def __init__(self, weight, stash):
        super().__init__()
        self.embed_tokens = _Embedding(weight)
        self._ov_nncf_int8_weights = stash


@pytest.mark.precommit
@pytest.mark.parametrize("asym", [True, False])
def test_int8_lookup_is_bit_identical(monkeypatch, asym):
    monkeypatch.delenv("OV_INT8_EMBEDDING", raising=False)
    torch.manual_seed(0)
    stored = torch.randint(0, 256, (_VOCAB, _HIDDEN), dtype=torch.uint8)
    scale = (torch.rand(_VOCAB, 1) * 0.01 + 1e-3).to(torch.float16)
    zero_point = torch.randint(0, 256, (_VOCAB, 1), dtype=torch.uint8) if asym else None
    dense = _dequantize(stored, scale, zero_point, torch.bfloat16)
    model = _Model(dense.clone(), {"model.embed_tokens.weight": (stored, scale, zero_point)})

    # int8 lookup is on by default on GPU only.
    embedding.install_compressed_embeddings(model, "GPU")

    assert isinstance(model.embed_tokens.quant_method, embedding._CompressedEmbeddingMethod)
    ids = torch.randint(0, _VOCAB, (7,))
    assert torch.equal(model.embed_tokens(ids), torch.nn.functional.embedding(ids, dense))
