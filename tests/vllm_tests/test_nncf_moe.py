# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Verify nncf_hooks splits NNCF's fused int4 MoE experts into per-expert shards that decompress exactly."""

import pytest
import torch

from openvino.frontend.pytorch.torchdynamo.vllm import model_loader
from openvino.frontend.pytorch.torchdynamo.vllm.quantization import _dequantize

EXPERTS, INTER, HIDDEN, GROUP = 2, 4, 64, 32


def _pack(nibbles):
    """Two uint8 nibbles per byte along the last dim, low nibble first."""
    return nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)


@pytest.mark.precommit
def test_fused_experts_split_into_exact_shards():
    """Fused HF gate_up_proj ([gate; up] along out) becomes per-expert gate/up shards equal to the dense weight."""
    loader = model_loader.register()
    assert loader is not None, "nncf_hooks loader did not register"
    torch.manual_seed(0)
    out, groups = 2 * INTER, HIDDEN // GROUP
    levels = torch.randint(0, 16, (EXPERTS, out, HIDDEN), dtype=torch.uint8)
    scale = (torch.rand(EXPERTS, out, groups, 1) * 0.004 + 0.001).to(torch.float16)
    zero_point = torch.randint(0, 16, (EXPERTS, out, groups, 1), dtype=torch.uint8)
    dense = ((levels.float().reshape(EXPERTS, out, groups, GROUP) - zero_point.float()) * scale.float())
    dense = dense.reshape(EXPERTS, out, HIDDEN)
    # Stored flat, as in real NNCF exports.
    stored, packed_zp = _pack(levels).reshape(-1, 1), _pack(zero_point.squeeze(-1)).reshape(-1, 1)

    shards = dict(loader._expert_shards("mlp.experts.gate_up_proj", stored, scale, packed_zp))

    for expert in range(EXPERTS):
        for proj, rows in (("gate_proj", slice(0, INTER)), ("up_proj", slice(INTER, None))):
            prefix = f"mlp.experts.{expert}.{proj}"
            got = _dequantize(shards[f"{prefix}.qweight"], shards[f"{prefix}.scale"], 4, torch.float32,
                              zero_point=shards[f"{prefix}.zero_point"])
            torch.testing.assert_close(got, dense[expert, rows], rtol=0, atol=0)
