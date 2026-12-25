# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Verify the OV lm_head compiles from the checkpoint's int8 weight when it matches the live weight."""

import os

import pytest

os.environ.setdefault("VLLM_USE_LAYERNAME", "0")

import torch

from openvino.frontend.pytorch.torchdynamo.vllm import lm_head as lm_head_mod
from openvino.frontend.pytorch.torchdynamo.vllm import plugin
from openvino.frontend.pytorch.torchdynamo.vllm.model_loader import _dequantize


class _FakeLMHead:
    def __init__(self, weight):
        self.weight = weight
        self.cpu_linear = None


class _FakeModel:
    def __init__(self, weight, stash):
        self.lm_head = _FakeLMHead(weight)
        self._ov_nncf_int8_weights = stash

    def modules(self):
        # _install_ov_lm_head looks for an int4 embedding the lm_head is tied to.
        return iter((self, self.lm_head))


@pytest.mark.precommit
def test_matching_int8_is_used_and_dropped(monkeypatch):
    """A stash that decompresses to lm_head.weight is compiled int8, then freed."""
    monkeypatch.setenv("OV_LM_HEAD", "1")
    calls = []
    real = lm_head_mod.build_ov_lm_head

    def spy(weight, nthreads=None, device="CPU", int8=None, int4=None):
        calls.append(int8)
        return real(weight, nthreads=nthreads, device=device, int8=int8, int4=int4)

    monkeypatch.setattr(lm_head_mod, "build_ov_lm_head", spy)
    torch.manual_seed(0)
    stored = torch.randint(0, 256, (64, 32), dtype=torch.uint8)
    zero_point = torch.randint(100, 156, (64, 1), dtype=torch.uint8)
    scale = (torch.rand(64, 1) * 0.01 + 0.001).to(torch.float16)
    weight = torch.nn.Parameter(_dequantize(stored, scale, zero_point, torch.float16), requires_grad=False)
    model = _FakeModel(weight, {"model.embed_tokens.weight": (stored, scale, zero_point)})

    plugin._install_ov_lm_head(model)

    assert len(calls) == 1
    assert calls[0] is not None, "int8 stash was not used"
    assert model._ov_nncf_int8_weights == {}, "int8 stash was not dropped after install"
    inputs = torch.randn(3, 32, dtype=torch.float16)
    out = model.lm_head.cpu_linear(inputs, model.lm_head.weight, None)
    ref = inputs.float() @ weight.float().T
    assert torch.allclose(out.float(), ref, rtol=0.02, atol=0.05), "int8 lm_head output does not match the dense weight"
