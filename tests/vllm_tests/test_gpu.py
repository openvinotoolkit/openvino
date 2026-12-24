# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""OV GPU device: OV owns the KV cache and the weights on the device; greedy generation is coherent and reproducible.

Not compared with eager token by token: the GPU computes in f16.
"""

import pytest

from conftest import MODEL_ID, select_cpu_platform

PROMPTS = ["The capital of France is ", "List the first ten prime numbers:"]
MAX_NEW_TOKENS = 24
KV_CACHE_BYTES = 256 << 20


def _gpu_available():
    try:
        import openvino as ov
        return any(d.startswith("GPU") for d in ov.Core().available_devices)
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _gpu_available(), reason="no OpenVINO GPU device")


def _worker_kv_state(worker):
    """Run in the engine worker: (vLLM pool devices, types of the KV tensors bound to OV, released weight count)."""
    from openvino.frontend.pytorch.torchdynamo.vllm import plugin, side_channel

    model = worker.model_runner.get_model()
    pool_devices = sorted({str(m.kv_cache.device) for m in model.modules()
                           if hasattr(m, "kv_cache") and hasattr(m.kv_cache, "device")})
    bound = sorted({type(t).__name__ for k, v, *_ in side_channel._pa_kv_ovt_cache.values() for t in (k, v)})
    return pool_devices, bound, len(plugin._released_storages)


@pytest.mark.nightly
def test_gpu_generation():
    select_cpu_platform()
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        enforce_eager=False,
        max_model_len=2048,
        distributed_executor_backend="uni",
        block_size=32,
        kv_cache_memory_bytes=KV_CACHE_BYTES,
        compilation_config={
            "mode": "STOCK_TORCH_COMPILE",
            "backend": "openvino",
            "custom_ops": ["none"],
            "inductor_compile_config": {"device": "GPU"},
        },
    )
    try:
        params = SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=0.0)
        first = [o.outputs[0].text for o in llm.generate(PROMPTS, params)]
        again = [o.outputs[0].text for o in llm.generate(PROMPTS, params)]
        pool_devices, bound, released = llm.collective_rpc(_worker_kv_state)[0]
    finally:
        del llm

    assert "Paris" in first[0], first
    assert first == again, "greedy GPU generation is not reproducible"
    assert pool_devices == ["meta"], f"vLLM's KV pool should be a placeholder on GPU: {pool_devices}"
    assert bound == ["RemoteTensor"], f"KV cache not bound as device tensors: {bound}"
    # Released after warmup and still correct: the second generate ran on the OV GPU model alone.
    assert released > 0, "no torch weights released after the GPU compile (OV_RELEASE_TORCH_WEIGHTS)"
