# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""When OV CPU computes a half model in f32 (no AMX-BF16), vLLM's KV pool and logits follow OV's precision."""

import pytest
import torch

from openvino.frontend.pytorch.torchdynamo.vllm import plugin, preset


@pytest.fixture
def amx(monkeypatch):
    def set_amx(supported):
        monkeypatch.setattr(preset, "_amx_bf16_supported", lambda: supported)
        monkeypatch.delenv("OV_INFERENCE_PRECISION_HINT", raising=False)
        monkeypatch.delenv("OV_KV_CACHE_PRECISION", raising=False)
    return set_amx


@pytest.mark.precommit
@pytest.mark.parametrize("model_dtype, has_amx, expected", [
    (torch.bfloat16, True, (torch.bfloat16, torch.bfloat16)),
    (torch.bfloat16, False, (torch.float32, torch.float32)),
    (torch.float16, True, (torch.bfloat16, torch.bfloat16)),   # f16 computes as bf16
    (torch.float32, False, (torch.float32, torch.float32)),
    (torch.int8, False, None),
])
def test_ov_cpu_precisions(amx, model_dtype, has_amx, expected):
    amx(has_amx)
    assert plugin._ov_cpu_precisions(model_dtype) == expected


@pytest.mark.precommit
def test_ov_cpu_precisions_env_override(amx, monkeypatch):
    amx(True)
    monkeypatch.setenv("OV_INFERENCE_PRECISION_HINT", "f32")
    monkeypatch.setenv("OV_KV_CACHE_PRECISION", "f32")
    assert plugin._ov_cpu_precisions(torch.bfloat16) == (torch.float32, torch.float32)


def _attention(kv_cache_dtype):
    from vllm.model_executor.layers.attention.attention import Attention
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.kv_cache_dtype = kv_cache_dtype
    layer.kv_cache_torch_dtype = torch.bfloat16 if kv_cache_dtype == "auto" else torch.uint8
    return layer


@pytest.mark.precommit
def test_match_kv_cache_dtype_only_auto_layers():
    model = torch.nn.ModuleList([_attention("auto"), _attention("fp8"), _attention("auto")])
    assert plugin._match_kv_cache_dtype(model, torch.float32) == 2
    assert [m.kv_cache_torch_dtype for m in model] == [torch.float32, torch.uint8, torch.float32]
    assert plugin._match_kv_cache_dtype(model, torch.float32) == 0


@pytest.mark.precommit
def test_float_logits():
    class _Model(torch.nn.Module):
        def compute_logits(self, hidden):
            return None if hidden is None else hidden.to(torch.bfloat16)

    model = _Model()
    plugin._float_logits(model, torch.float32)
    assert model.compute_logits(torch.ones(2, 3)).dtype == torch.float32
    assert model.compute_logits(None) is None
