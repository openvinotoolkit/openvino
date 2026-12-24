# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The per-step overhead cuts: fused lm_head + sampling, host-core reservation, OV-owned GDN state, int8 lm_head.

The fused head's math is checked against torch and vLLM's own top-k/top-p; generation against the unfused path.
"""

import gc
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from openvino.frontend.pytorch.torchdynamo.vllm import fused_head, host_cores, plugin, side_channel

from conftest import new_openvino_llm

PROMPTS = ["The capital of France is", "Once upon a time,", "def fibonacci(n):"]


class _LinearHead:
    def __init__(self, weight):
        self.weight = weight

    def compute_logits(self, hidden):
        return hidden @ self.weight.t()


def _sampler(vocab, temperature, top_k=None, top_p=None, seeds=None):
    """The parts of an MRV2 Sampler the fused sampling reads: per-request settings, indexed by idx_mapping."""
    rows = len(temperature)

    def column(values, default, dtype):
        return SimpleNamespace(np=np.asarray(values if values is not None else [default] * rows, dtype=dtype))
    states = SimpleNamespace(
        vocab_size=vocab,
        temperature=column(temperature, 1.0, np.float32),
        top_k=column(top_k, vocab, np.int32),
        top_p=column(top_p, 1.0, np.float32),
        seeds=column([s or 0 for s in seeds] if seeds else None, 0, np.int64),
        seeds_set=np.asarray([s is not None for s in seeds] if seeds else [False] * rows),
    )
    return SimpleNamespace(sampling_states=states)


def _batch(rows, position=7):
    return SimpleNamespace(idx_mapping_np=np.arange(rows), logits_indices=torch.arange(rows),
                           positions=torch.full((rows,), position))


def _head_outputs(logits, temperature, candidates):
    """The graph's (top values, ids, log-sum-exp) for `logits`, through head() itself."""
    rows, vocab = logits.shape
    head = _LinearHead(torch.eye(vocab))
    _, top_vals, idx, lse = fused_head.head(head, logits, torch.arange(rows), 1.0 / temperature, candidates, 16)
    return top_vals, idx, lse


@pytest.mark.precommit
@pytest.mark.parametrize("vocab", [1000, 1024], ids=["padded", "even"])
def test_head_matches_torch(vocab):
    torch.manual_seed(0)
    hidden, weight = torch.randn(5, 64), torch.randn(vocab, 64)
    temperature = torch.tensor([0.5, 0.7, 1.0, 1.3, 2.0])
    head = _LinearHead(weight)
    logits, top_vals, idx, lse = fused_head.head(head, hidden, torch.tensor([4, 0, 2]), 1.0 / temperature[:3], 256, 16)
    ref = head.compute_logits(hidden[[4, 0, 2]])
    torch.testing.assert_close(logits, ref)
    ref_vals, ref_idx = torch.topk(ref, 256, dim=-1)
    torch.testing.assert_close(top_vals, ref_vals)
    assert torch.equal(idx, ref_idx)
    torch.testing.assert_close(lse, torch.logsumexp(ref / temperature[:3, None], dim=-1))


@pytest.mark.precommit
@pytest.mark.parametrize("candidates", [512, 64], ids=["whole_vocab", "window"])
@pytest.mark.parametrize(("temperature", "top_k", "top_p"),
                         [(0.7, 50, 0.9), (1.0, None, 0.8), (1.3, 20, None), (1.0, 512, 0.95)])
def test_candidate_probs_match_vllm(candidates, temperature, top_k, top_p):
    torch.manual_seed(1)
    vocab = 512
    # Peaked enough that the top-p sets fit in a 64-wide window.
    logits = torch.randn(2, vocab) * 6
    temp = torch.full((2,), temperature)
    k_rows = None if top_k is None else torch.full((2,), top_k, dtype=torch.int64)
    p_rows = None if top_p is None else torch.full((2,), top_p)
    top_vals, idx, lse = _head_outputs(logits, temp, candidates)
    probs = fused_head._candidate_probs(top_vals, lse, temp, k_rows, p_rows, vocab)
    assert probs is not None
    p_ref = None if p_rows is None else p_rows.clone()  # vLLM's top-p may update it in place
    ref = torch.softmax(apply_top_k_top_p_pytorch(logits / temperature, k_rows, p_ref), dim=-1)
    # Unnormalized after top-p: the exponential race is scale-invariant per row.
    probs = probs / probs.sum(-1, keepdim=True)
    torch.testing.assert_close(torch.zeros_like(ref).scatter(1, idx, probs), ref, atol=1e-5, rtol=1e-4)


@pytest.mark.precommit
def test_candidate_probs_fall_back_past_the_window():
    torch.manual_seed(2)
    vocab, candidates = 512, 64
    flat = torch.randn(1, vocab) * 0.1  # top-p 0.9 needs most of the vocab
    temp = torch.ones(1)
    top_vals, idx, lse = _head_outputs(flat, temp, candidates)
    assert fused_head._candidate_probs(top_vals, lse, temp, None, torch.tensor([0.9]), vocab) is None
    wide_k = torch.tensor([candidates + 1])
    assert fused_head._candidate_probs(top_vals, lse, temp, wide_k, None, vocab) is None


@pytest.mark.precommit
def test_greedy_takes_lowest_tied_index():
    top_vals = torch.tensor([[5.0, 5.0, 4.0], [3.0, 2.0, 1.0]])
    idx = torch.tensor([[7, 3, 9], [4, 1, 0]])
    tokens = fused_head._mrv2_sample(_sampler(10, [0.0, 0.0]), (None, top_vals, idx, torch.zeros(2)), _batch(2))
    assert tokens.tolist() == [3, 4]


@pytest.mark.precommit
def test_sampled_tokens_follow_candidate_probs():
    torch.manual_seed(3)
    vocab, rows = 512, 20000
    logits = (torch.randn(1, vocab) * 3).expand(rows, -1)
    temp = torch.full((rows,), 0.8)
    top_vals, idx, lse = _head_outputs(logits, temp, 256)
    sampler = _sampler(vocab, [0.8] * rows, top_p=[0.9] * rows)
    tokens = fused_head._mrv2_sample(sampler, (None, top_vals, idx, lse), _batch(rows))
    ref = torch.softmax(apply_top_k_top_p_pytorch(logits[:1] / 0.8, None, torch.tensor([0.9])), dim=-1)[0]
    freq = torch.bincount(tokens, minlength=vocab).float() / rows
    assert float(freq[ref == 0].sum()) == 0.0, "sampled a token outside the top-p set"
    torch.testing.assert_close(freq, ref, atol=0.015, rtol=0)


@pytest.mark.precommit
def test_seeded_rows_are_deterministic():
    torch.manual_seed(4)
    vocab = 512
    logits = torch.randn(1, vocab)
    top_vals, idx, lse = _head_outputs(logits, torch.ones(1), vocab)  # no top-p: the whole vocab is the window

    def draw(seed, position=7):
        sampler = _sampler(vocab, [1.0], seeds=[seed])
        return int(fused_head._mrv2_sample(sampler, (None, top_vals, idx, lse), _batch(1, position)))

    assert draw(7) == draw(7)
    assert len({draw(seed) for seed in range(20)}) > 1
    assert len({draw(7, position) for position in range(20)}) > 1, "the draw must move with the position"


def _fake_topology(monkeypatch, cores, smt=1, e_cores=()):
    """`cores` physical cores, CPU n's siblings at n + k * cores; `e_cores` lists E-core CPUs (hybrid)."""
    def core_of(cpu):
        first = cpu % cores  # noqa: S001 (int modulo, not %-formatting)
        return frozenset(first + k * cores for k in range(smt))

    files = {"/sys/devices/cpu_atom/cpus": set(e_cores),
             "/sys/devices/cpu_core/cpus": set(range(cores * smt)) - set(e_cores) if e_cores else set()}
    monkeypatch.setattr(host_cores, "_core_of", core_of)
    monkeypatch.setattr(host_cores, "_read_list", lambda path: files.get(path, set()))


@pytest.mark.precommit
@pytest.mark.parametrize(("cores", "smt"), [(60, 1), (16, 2), (8, 1)])
def test_host_cores_reserve_whole_cores(monkeypatch, cores, smt):
    _fake_topology(monkeypatch, cores, smt)
    bind = list(range(cores * smt))
    ov_threads, ov_cpus, main_cpus, engine_cpus = host_cores.plan(bind, 2)
    assert ov_threads == cores - 2
    assert set(main_cpus) == {0, *((cores,) if smt == 2 else ())}, "the main thread keeps its whole core"
    assert not set(ov_cpus) & (set(main_cpus) | set(engine_cpus))
    assert set(ov_cpus) | set(main_cpus) | set(engine_cpus) == set(bind)
    assert len({cpu % cores for cpu in engine_cpus}) == 1, "the EngineCore gets one whole core"  # noqa: S001


@pytest.mark.precommit
def test_host_cores_prefers_e_cores_on_hybrid(monkeypatch):
    _fake_topology(monkeypatch, 16, 1, e_cores=range(8, 16))
    ov_threads, ov_cpus, _, engine_cpus = host_cores.plan(list(range(16)), 2)
    assert set(engine_cpus) <= set(range(8, 16))
    assert ov_threads == 7, "OV keeps the P-cores but the main thread's"


@pytest.mark.precommit
@pytest.mark.parametrize(("cores", "reserve"), [(3, 2), (2, 1), (60, 0)])
def test_host_cores_skip_when_it_would_not_pay(monkeypatch, cores, reserve):
    _fake_topology(monkeypatch, cores)
    assert host_cores.plan(list(range(cores)), reserve) is None


@pytest.mark.precommit
def test_engine_core_plan_takes_a_free_core_nearest_the_bind_list(monkeypatch):
    _fake_topology(monkeypatch, 96, 2)  # CPU n's sibling is n + 96
    bind = list(range(32, 64))
    allowed = set(range(96)) | set(range(96, 192))
    new_bind, engine = host_cores.engine_core_plan(bind, allowed)
    assert new_bind == bind, "a free core outside the bind list costs the worker nothing"
    assert set(engine) in ({31, 127}, {64, 160}), "a whole core next to the bind list"


@pytest.mark.precommit
@pytest.mark.parametrize("smt", [1, 2])
def test_engine_core_plan_reserves_the_last_core(monkeypatch, smt):
    _fake_topology(monkeypatch, 32, smt)
    bind = list(range(32))
    allowed = set(range(32 * smt))  # the bind list's cores and their siblings only
    new_bind, engine = host_cores.engine_core_plan(bind, allowed)
    assert new_bind == list(range(31))
    assert set(engine) == ({31, 63} if smt == 2 else {31}), "the EngineCore gets the whole last core"


@pytest.mark.precommit
def test_engine_core_plan_uses_vllm_reserved_cpus(monkeypatch):
    _fake_topology(monkeypatch, 32)
    new_bind, engine = host_cores.engine_core_plan(list(range(31)), set(range(32)), reserved=[31])
    assert new_bind == list(range(31))
    assert engine == [31]


@pytest.mark.precommit
def test_engine_core_plan_skips_small_bind_lists(monkeypatch):
    _fake_topology(monkeypatch, 8)
    assert host_cores.engine_core_plan(list(range(8)), set(range(8))) is None


@pytest.mark.precommit
def test_host_cores_off_by_default(monkeypatch):
    monkeypatch.delenv("OV_RESERVED_HOST_CORES", raising=False)
    monkeypatch.delenv("OV_INFERENCE_NUM_THREADS", raising=False)
    host_cores.install()
    assert "OV_INFERENCE_NUM_THREADS" not in os.environ, "OV keeps all of the worker's cores unless asked"


@pytest.mark.precommit
def test_gdn_owned_rows_zero_new_and_reused_slots():
    state = side_channel._GdnOwnedState()
    rows, zero = state.assign([5, 9], [True, True])
    assert rows == [0, 1]
    assert zero == [0, 1]
    rows, zero = state.assign([9, 5], [False, False])
    assert rows == [1, 0]
    assert zero == [], "a running request keeps its row and its state"
    rows, zero = state.assign([9, 3], [True, False])
    assert rows == [1, 2]
    assert zero == [1, 2], "a slot handed to a new request starts from zero"


@pytest.mark.precommit
def test_gdn_owned_table_growth_keeps_rows():
    state = side_channel._GdnOwnedState()
    conv, rec = state.table("layer", (4, 3), torch.bfloat16, (2, 5, 5), torch.float32, 2)
    conv[1].fill_(1)
    rec[1].fill_(2)
    grown_conv, grown_rec = state.table("layer", (4, 3), torch.bfloat16, (2, 5, 5), torch.float32, conv.shape[0] + 1)
    assert grown_conv.shape[0] > conv.shape[0]
    assert bool((grown_conv[1] == 1).all())
    assert bool((grown_rec[1] == 2).all())
    new_rows = grown_conv[conv.shape[0]:]
    assert bool((new_rows == 0).all())


@pytest.mark.precommit
def test_gdn_owned_rows_survive_binding_cache_clear(monkeypatch):
    monkeypatch.setattr(side_channel, "_gdn_state", side_channel._GdnOwnedState())
    side_channel._gdn_state.assign([5, 9], [True, True])
    side_channel.clear_caches()  # what a weight update's recompile does
    rows, zero = side_channel._gdn_state.assign([5, 9], [False, False])
    assert rows == [0, 1]
    assert zero == [], "requests still running keep their state"


@pytest.mark.precommit
def test_gdn_owned_table_growth_drops_old_wrappers():
    state = side_channel._GdnOwnedState()
    conv, rec = state.table("layer", (4, 3), torch.float32, (2, 5, 5), torch.float32, 2)
    state.ov_tensors[id(conv)] = (conv, "wrapper")
    state.ov_tensors[id(rec)] = (rec, "wrapper")
    state.table("layer", (4, 3), torch.float32, (2, 5, 5), torch.float32, conv.shape[0] + 1)
    assert not state.ov_tensors, "wrappers of the replaced tables must not keep them alive"


@pytest.mark.precommit
def test_int8_lm_head_decompresses_in_the_model_dtype():
    torch.manual_seed(5)
    rows, hidden = 100, 32
    stored = torch.randint(0, 256, (rows, hidden), dtype=torch.uint8)
    scale = (torch.rand(rows, 1) * 0.01).to(torch.float16)
    zero_point = torch.randint(0, 256, (rows, 1), dtype=torch.uint8)
    lm_head = torch.nn.Module()
    lm_head.quant_method = SimpleNamespace(apply=None, embedding="dense lookup")
    fused_head.use_int8_lm_head(lm_head, stored, scale, zero_point)
    inputs = torch.randn(2, hidden, dtype=torch.bfloat16)
    dense = (stored.bfloat16() - zero_point.bfloat16()) * scale.bfloat16()
    assert torch.equal(lm_head.quant_method.apply(lm_head, inputs), torch.nn.functional.linear(inputs, dense))
    assert lm_head.quant_method.embedding == "dense lookup", "everything but the matmul stays the base method's"


@pytest.mark.precommit
def test_gdn_rows_dropped_after_worker_warmup(monkeypatch):
    from vllm.v1.worker.cpu_worker import CPUWorker
    monkeypatch.setattr(side_channel, "_gdn_state", side_channel._GdnOwnedState())
    monkeypatch.setattr(CPUWorker, "compile_or_warm_up_model", lambda self: "warmed up")
    monkeypatch.setattr(CPUWorker, "_ov_gdn_reset_patched", False, raising=False)
    plugin._patch_gdn_warmup_reset()
    side_channel._gdn_state.assign(list(range(160)), [True] * 160)  # the warmup's dummy requests
    assert CPUWorker.compile_or_warm_up_model(None) == "warmed up"
    assert not side_channel._gdn_state.rows, "served requests must not inherit the warmup's rows"


@pytest.mark.precommit
def test_fused_head_skips_a_model_without_compute_logits(monkeypatch):
    monkeypatch.setenv("OV_FUSED_HEAD", "1")
    torch._dynamo.reset()
    model = torch.nn.Linear(8, 8)
    model._ov_eager_forward = model.forward
    plugin._compile_ov_forward(model, {"device": "CPU"})
    assert getattr(model, "_ov_fused_step", None) is None
    assert model.forward(torch.randn(4, 8)).shape == (4, 8)


def _generate(monkeypatch, fused, params):
    monkeypatch.setenv("OV_FUSED_HEAD", "1" if fused else "0")
    llm = new_openvino_llm()
    try:
        return [out.outputs[0].token_ids for out in llm.generate(PROMPTS, params, use_tqdm=False)]
    finally:
        del llm
        gc.collect()


@pytest.mark.nightly
def test_fused_head_generation_matches_unfused(monkeypatch):
    from vllm import SamplingParams
    greedy = SamplingParams(temperature=0.0, max_tokens=24)
    seeded = [SamplingParams(temperature=0.8, top_p=0.9, seed=seed, max_tokens=24) for seed in (1, 2, 3)]
    logprobs = SamplingParams(temperature=0.0, max_tokens=8, logprobs=5)  # falls back to vLLM's sampler
    fused = _generate(monkeypatch, True, greedy)
    fused_seeded = _generate(monkeypatch, True, seeded)
    assert _generate(monkeypatch, True, seeded) == fused_seeded, "seeded sampling is not reproducible"
    fused_logprobs = _generate(monkeypatch, True, logprobs)
    # Unfused last: a model without the fused head must ignore the patched sampler's leftover state.
    assert _generate(monkeypatch, False, greedy) == fused
    assert _generate(monkeypatch, False, logprobs) == fused_logprobs
