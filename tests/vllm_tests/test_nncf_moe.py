# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""An int4 NNCF MoE checkpoint (asym, fused experts) loads through nncf_hooks and runs compressed on OV.

Numerical parity alone can't show that OV kept the experts compressed, so the test also asserts u4 weights
reach GatherMatmul.
"""

import json
import platform
import re

import pytest
import torch
from safetensors.torch import save_file

from conftest import select_cpu_platform
from test_tiny_models import KV_CACHE_BYTES, _assert_same_decode, _prompt

from openvino.frontend.pytorch.torchdynamo.vllm import model_loader
from openvino.frontend.pytorch.torchdynamo.vllm.quantization import _dequantize

EXPERTS, HIDDEN, INTER, GROUP, LAYERS = 4, 128, 64, 32, 2
DECODE_STEPS = 12
# Multiples of 32 on both dims, so the AMX shape filter in GatherMatmul::isSupportedCompressedOperation passes too.
CONFIG = {
    "architectures": ["Qwen3MoeForCausalLM"], "hidden_size": HIDDEN, "intermediate_size": 2 * INTER,
    "moe_intermediate_size": INTER, "num_experts": EXPERTS, "num_experts_per_tok": 2, "decoder_sparse_step": 1,
    "norm_topk_prob": True, "num_hidden_layers": LAYERS, "num_attention_heads": 2, "num_key_value_heads": 1,
    "head_dim": 64, "hidden_act": "silu", "rms_norm_eps": 1e-6, "vocab_size": 1024, "tie_word_embeddings": False,
    "max_position_embeddings": 1024, "rope_theta": 1000000.0,
}


def _pack(nibbles):
    """Two uint8 nibbles per byte along the last dim, low nibble first."""
    return nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)


def _nncf_experts(name, out, inp, generator):
    """Asym int4 `name` ([EXPERTS, out, inp]) in NNCF's fused hook layout, and the dense weight it decompresses to.

    Weights and zero points are stored flat, as in real NNCF exports.
    """
    groups = inp // GROUP
    levels = torch.randint(0, 16, (EXPERTS, out, inp), dtype=torch.uint8, generator=generator)
    scale = (torch.rand(EXPERTS, out, groups, 1, generator=generator) * 0.004 + 0.001).to(torch.float16)
    zp = torch.randint(0, 16, (EXPERTS, out, groups, 1), dtype=torch.uint8, generator=generator)
    dense = (levels.float().reshape(EXPERTS, out, groups, GROUP) - zp.float()) * scale.float()
    tensors = {name: _pack(levels).reshape(-1, 1), model_loader._hook_key(name, "_scale"): scale,
               model_loader._hook_key(name, "_zero_point"): _pack(zp.squeeze(-1)).reshape(-1, 1)}
    return tensors, dense.reshape(EXPERTS, out, inp)


def _write_checkpoint(path):
    """Tiny random Qwen3-MoE with int4 experts; returns the same model with dense experts, and those weights."""
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model("qwen3_moe", **CONFIG), dtype=torch.float32)
    model.save_pretrained(path)
    state = {k: v for k, v in model.state_dict().items() if ".mlp.experts." not in k}
    generator = torch.Generator().manual_seed(1)
    dense = {}
    for i in range(LAYERS):
        prefix = f"model.layers.{i}.mlp.experts"
        # HF's fused gate_up_proj is [gate; up] along out.
        gate_up, gate_up_dense = _nncf_experts(f"{prefix}.gate_up_proj", 2 * INTER, HIDDEN, generator)
        down, down_dense = _nncf_experts(f"{prefix}.down_proj", HIDDEN, INTER, generator)
        state.update({**gate_up, **down})
        dense[i] = (*gate_up_dense.chunk(2, dim=1), down_dense)
        experts = model.model.layers[i].mlp.experts
        experts.gate_up_proj.data.copy_(gate_up_dense)
        experts.down_proj.data.copy_(down_dense)
    for stale in path.glob("*.safetensors*"):
        stale.unlink()
    save_file({k: v.contiguous() for k, v in state.items()}, str(path / "model.safetensors"))
    config = json.loads((path / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "nncf", "bits": 4, "sym": False, "group_size": GROUP, "scale_dtype": "float16",
        "quantized_modules": [f"model.layers.{i}.mlp.experts" for i in range(LAYERS)]}
    (path / "config.json").write_text(json.dumps(config, indent=2))
    return model.eval(), dense


def _reference_decode(model, prompt):
    """Greedy decode of the dense model, with the top-3 logprobs per step like vLLM's."""
    ids, tokens, logprobs = torch.tensor([prompt]), [], []
    with torch.no_grad():
        for _ in range(DECODE_STEPS):
            top = model(ids).logits[0, -1].log_softmax(-1).topk(3)
            tokens.append(int(top.indices[0]))
            logprobs.append({int(t): float(lp) for t, lp in zip(top.indices, top.values)})
            ids = torch.cat([ids, top.indices[:1].view(1, 1)], dim=1)
    return tokens, logprobs


def _loaded_experts(worker):
    """Run in the engine worker: each layer's experts as loaded and processed, decompressed to f32.

    As nested lists: collective_rpc's serialization turns tensors into lists anyway (f32 round-trips exactly).
    """
    loaded = {}
    for name, module in worker.model_runner.get_model().named_modules():
        if hasattr(module, "w1_qweight"):
            loaded[int(re.search(r"layers\.(\d+)\.", name).group(1))] = [
                _dequantize(getattr(module, f"{w}_qweight"), getattr(module, f"{w}_scale"), 4, torch.float32,
                            zero_point=getattr(module, f"{w}_zero_point")).tolist()
                for w in ("w1", "w3", "w2")]
    return loaded


def _gather_matmul_weight_types(worker):
    """Run in the engine worker: the weight element type of every GatherMatmul in the compiled OV models."""
    from collections import Counter

    from openvino.frontend.pytorch.torchdynamo import execute

    types = Counter()
    for compiled in list(execute.compiled_cache.values()):
        for op in compiled.get_runtime_model().get_ordered_ops():
            if op.get_rt_info()["layerType"].astype(str) == "GatherMatmul":
                types[op.input(1).get_element_type().get_type_name()] += 1
    return dict(types)


@pytest.mark.precommit
def test_nncf_moe_int4_matches_dense_and_stays_compressed(tmp_path, monkeypatch):
    """Loaded experts equal the dense weights, OV decodes like the dense model, and GatherMatmul reads u4."""
    from vllm import LLM, SamplingParams

    select_cpu_platform()
    # f32: exact against the dense HF reference, and compressed GatherMatmul on any AVX2 CPU.
    monkeypatch.setenv("OV_INFERENCE_PRECISION_HINT", "f32")
    monkeypatch.setenv("OV_KV_CACHE_PRECISION", "f32")
    reference, dense = _write_checkpoint(tmp_path)
    prompt = _prompt(7, 21)
    ref_tokens, ref_lps = _reference_decode(reference, prompt)

    llm = LLM(model=str(tmp_path), dtype="float32", load_format="nncf_hooks", max_model_len=512,
              distributed_executor_backend="uni", skip_tokenizer_init=True, kv_cache_memory_bytes=KV_CACHE_BYTES,
              max_num_seqs=1, enable_prefix_caching=False, enforce_eager=False, block_size=32,
              compilation_config={"mode": "STOCK_TORCH_COMPILE", "backend": "openvino", "custom_ops": ["none"]})
    try:
        params = SamplingParams(max_tokens=DECODE_STEPS, temperature=0.0, ignore_eos=True, logprobs=3,
                                detokenize=False)
        llm.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)  # warmup: compiles the model
        out = llm.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)[0].outputs[0]
        experts = {int(i): w for i, w in llm.collective_rpc(_loaded_experts)[0].items()}
        weight_types = llm.collective_rpc(_gather_matmul_weight_types)[0]
    finally:
        del llm

    # Gate/up split, zero-point unpacking and shard mapping: what vLLM holds is the dense weight, exactly.
    assert sorted(experts) == list(range(LAYERS)), f"int4 expert layers {sorted(experts)}"
    for i in range(LAYERS):
        for proj, got, want in zip(("w1 gate", "w3 up", "w2 down"), experts[i], dense[i]):
            torch.testing.assert_close(torch.tensor(got), want, rtol=0, atol=0,
                                       msg=lambda m, i=i, p=proj: f"layer {i} {p}\n{m}")
    logprobs = [{token: lp.logprob for token, lp in step.items()} for step in out.logprobs]
    _assert_same_decode(ref_tokens, ref_lps, list(out.token_ids), logprobs, tol=2e-3)
    # GatherMatmul keeps int4 compressed on x86 with AVX2 (GatherMatmul::isSupportedCompressedOperation).
    if platform.machine().lower() in ("x86_64", "amd64") and torch.backends.cpu.get_cpu_capability() in (
            "AVX2", "AVX512"):
        assert weight_types and set(weight_types) == {"u4"}, (
            f"routed experts not lowered to GatherMatmulCompressed: GatherMatmul weight types {weight_types}")
