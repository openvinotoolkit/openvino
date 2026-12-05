# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""An integer-free graph with a symbolic token dim compiles once, at warmup, with only that dim dynamic.

The warmup (profile) compile is kept and serves later token counts without another OpenVINO compile.
"""

import pytest
import torch

from openvino import PartialShape
from openvino.frontend.pytorch.torchdynamo import execute
from openvino.frontend.pytorch.torchdynamo.vllm import runtime_hooks

HIDDEN = 8


@pytest.fixture(autouse=True)
def _fresh_caches():
    torch._dynamo.reset()
    execute.clear_caches()
    yield
    torch._dynamo.reset()
    execute.clear_caches()


@pytest.mark.precommit
@pytest.mark.parametrize("shape_agnostic_cache, expected_compiles", [("1", 1), ("0", 3)])
def test_warmup_compile_serves_new_token_counts(monkeypatch, shape_agnostic_cache, expected_compiles):
    monkeypatch.setenv("OV_SHAPE_AGNOSTIC_CACHE", shape_agnostic_cache)
    compiles = []
    real_compile = execute.openvino_compile

    def counting_compile(*args, **kwargs):
        compiled = real_compile(*args, **kwargs)
        compiles.append(compiled)
        return compiled

    monkeypatch.setattr(execute, "openvino_compile", counting_compile)
    # The first call stands in for vLLM's profile run, which runs eager (PA_SKIP).
    pa_calls = []

    def run_pa_infer(compiled, req, ov_inputs):
        pa_calls.append(compiled)
        return runtime_hooks.PA_SKIP if len(pa_calls) == 1 else None

    monkeypatch.setattr(runtime_hooks, "run_pa_infer", run_pa_infer)

    linear = torch.nn.Linear(HIDDEN, HIDDEN)
    options = {"aot_autograd": True, "vllm": True, "model_id": 0}
    forward = torch.compile(lambda x: linear(x), backend="openvino", dynamic=None, options=options)
    with torch.no_grad():
        for num_tokens in (4, 7, 5):
            x = torch.randn(num_tokens, HIDDEN)
            torch._dynamo.maybe_mark_dynamic(x, 0)
            torch.testing.assert_close(forward(x), linear(x), atol=2e-2, rtol=2e-2)  # preset runs bf16

    assert len(compiles) == expected_compiles
    for compiled in compiles:
        shapes = [port.get_partial_shape() for port in compiled.inputs]
        assert shapes == [PartialShape([-1, HIDDEN])], f"only the token dim should be dynamic: {shapes}"
