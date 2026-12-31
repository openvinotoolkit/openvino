# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


"""lm_head and sampling inside the main OV graph (OV_FUSED_HEAD=1): one infer per step, no torch work between.

The graph does only the full-vocab work: the logits, the top-K and the temperature-scaled log-sum-exp. The host
turns those into the greedy token and the exact top-k/top-p probabilities of the K candidates, and draws among them
with an exponential race ([n, K] ops; seeded requests draw from their seed and position). Requests the K candidates
can't express exactly, or that use logprobs or a logits processor, take vLLM's sampler on the graph's logits.
"""

import logging
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_SAMPLING_EPS = 1e-5  # vLLM's greedy threshold on temperature


def enabled() -> bool:
    return os.environ.get("OV_FUSED_HEAD", "0") != "0"


def _candidates() -> int:
    return int(os.environ.get("OV_FUSED_CANDIDATES", "256"))


def _chunks() -> int:
    return int(os.environ.get("OV_FUSED_TOPK_CHUNKS", "16"))


class _Step:
    """Per-runner state: the sampling inputs of the next forward, then that forward's head outputs."""

    def __init__(self) -> None:
        self.inputs: "tuple[torch.Tensor, ...] | None" = None
        self.outputs: "tuple[torch.Tensor, ...] | None" = None
        # Host side of this step's sampling: temperature (1 on greedy rows), top_k, top_p.
        self.params: "tuple[torch.Tensor, ...] | None" = None
        # Whether `outputs` came from a scheduled step's inputs rather than a warmup's dummy ones.
        self.live = False


def head(model: Any, hidden: "torch.Tensor", logits_indices: "torch.Tensor", inv_temperature: "torch.Tensor",
         candidates: int, chunks: int) -> "tuple[torch.Tensor, ...]":
    """Traced into the OV graph: the logits, their top-K values and ids, and the log-sum-exp of logits / T.

    The vocab is cut into `chunks` rows first: a decode batch has a row or two, and OV spreads the TopK and the
    reductions over rows, so whole-vocab rows would leave most threads idle.
    """
    import torch
    logits = type(model).compute_logits(model, hidden[logits_indices])
    lf = logits.float()
    vocab = lf.shape[-1]
    n_cand = min(candidates, vocab)
    width = -(-vocab // chunks)
    pad = chunks * width - vocab
    rows = lf if pad == 0 else torch.cat([lf, torch.full_like(lf[:, :pad], float("-inf"))], dim=-1)
    rows = rows.view(-1, chunks, width)
    # A positive temperature keeps the order, so the top-K of the raw logits is that of the scaled ones.
    chunk_vals, chunk_idx = torch.topk(rows, min(n_cand, width), dim=-1, sorted=False)
    chunk_idx = chunk_idx + (torch.arange(chunks) * width).view(1, chunks, 1)
    top_vals, pos = torch.topk(chunk_vals.flatten(1), n_cand, dim=-1, sorted=True)
    idx = torch.gather(chunk_idx.flatten(1), -1, pos)
    inv_t = inv_temperature.view(-1, 1, 1)
    top = top_vals[:, :1].unsqueeze(-1) * inv_t  # the row max, from the TopK rather than another full-vocab reduction
    shifted = rows * inv_t - top
    lse = top.view(-1) + torch.log(torch.exp(shifted).sum(-1).sum(-1))
    return logits, top_vals, idx, lse


def _padded(logits_indices: "torch.Tensor", inv_temperature: "torch.Tensor") -> "tuple[torch.Tensor, ...]":
    """Append one neutral row, so the request dim is never 1 like decode's num_tokens.

    Equal sizes get one symbol at trace time (duck shaping), which would give decode a graph signature of its own,
    so a second OV compile and weight copy. Fresh copies, too: views of the batch's buffers carry other dispatch keys.
    """
    import torch
    return (torch.cat([logits_indices.to(torch.int64), torch.zeros(1, dtype=torch.int64)]),
            torch.cat([inv_temperature.to(torch.float32), torch.ones(1)]))


def dummy_inputs(num_tokens: int) -> "tuple[torch.Tensor, ...]":
    import torch
    return _padded(torch.tensor([num_tokens - 1]), torch.ones(1))


def install_forward(model: Any, compiled: Any) -> None:
    """model.forward -> the compiled backbone + head, keeping the backbone's return value for vLLM."""
    import torch
    state = model._ov_fused_step

    def forward(*args: Any, **kwargs: Any) -> Any:
        inputs = state.inputs
        state.inputs = None
        state.live = inputs is not None
        if inputs is None:
            ids = kwargs.get("input_ids", args[0] if args else None)
            if ids is None:
                ids = kwargs["inputs_embeds"]
            inputs = dummy_inputs(ids.shape[0])
        # One dynamic graph for every batch size: dynamo must not specialize the per-request dims.
        for tensor in inputs:
            torch._dynamo.mark_dynamic(tensor, 0)
        hidden, *outputs = compiled(*inputs, *args, **kwargs)
        rows = inputs[0].shape[0] - 1  # drop the padding row
        state.outputs = tuple(o[:rows] for o in outputs)
        return hidden

    model.forward = forward


def fused_forward(model: Any) -> Any:
    """The backbone plus head, bound to `model` so its guards stay rooted at `self.` for the guard filter."""
    import types
    candidates, chunks = _candidates(), _chunks()

    def run(self: Any, logits_indices: "torch.Tensor", inv_temperature: "torch.Tensor", *args: Any,
            **kwargs: Any) -> Any:
        hidden = self._ov_eager_forward(*args, **kwargs)
        return (hidden, *head(self, hidden, logits_indices, inv_temperature, candidates, chunks))
    return types.MethodType(run, model)


def _candidate_probs(top_vals: "torch.Tensor", lse: "torch.Tensor", temp: "torch.Tensor",
                     top_k: "torch.Tensor | None", top_p: "torch.Tensor | None", vocab: int) -> "torch.Tensor | None":
    """The top-k/top-p probabilities vLLM gives the K candidates, or None if the window can't hold the kept set."""
    import torch
    n_cand = top_vals.shape[-1]
    probs = torch.exp(top_vals * (1.0 / temp).unsqueeze(-1) - lse.unsqueeze(-1))  # exact full-vocab softmax
    if top_k is None or bool((top_k >= vocab).all()):
        kept = probs
        if n_cand < vocab and bool((kept.sum(-1) < (1.0 if top_p is None else top_p)).any()):
            return None  # the top-p set (or, without top-p, the whole vocab) runs past the window
    else:
        no_k = top_k >= vocab
        if bool((~no_k & (top_k > n_cand)).any()):
            return None  # a top-k set wider than the window: its mass isn't known
        # vLLM's top-k keeps every logit tied with the k-th largest; ties past the window can't be seen.
        kth = top_vals.gather(-1, (top_k.clamp(1, n_cand) - 1).unsqueeze(-1))
        if n_cand < vocab and bool((~no_k & (top_vals[:, -1:] >= kth).squeeze(-1)).any()):
            return None
        keep_k = (top_vals >= kth) | no_k.unsqueeze(-1)
        mass = torch.where(no_k, torch.ones_like(temp), (probs * keep_k).sum(-1))
        kept = torch.where(keep_k, probs / mass.unsqueeze(-1), torch.zeros_like(probs))
        if n_cand < vocab and bool((no_k & (kept.sum(-1) < (1.0 if top_p is None else top_p))).any()):
            return None
    if top_p is None:
        return kept
    keep_p = (torch.cumsum(kept, dim=-1) - kept) < top_p.unsqueeze(-1)
    keep_p[:, 0] = True
    return torch.where(keep_p, kept, torch.zeros_like(kept))


def _greedy(top_vals: "torch.Tensor", idx: "torch.Tensor", vocab: int) -> "torch.Tensor":
    """The lowest index tied with the row max, as argmax picks: bf16 logits tie often, and TopK's order differs."""
    import torch
    return torch.where(top_vals == top_vals[:, :1], idx, torch.full_like(idx, vocab)).amin(dim=-1)


def _mrv2_eligible(sampler: Any, logits: "torch.Tensor", batch: Any) -> bool:
    """True if MRV2's sampler would apply nothing beyond temperature, top-k and top-p to one logit per request."""
    import numpy as np
    rows = batch.idx_mapping_np
    active = getattr(sampler, "_ov_proc_active", None)
    if active is None or getattr(sampler, "_ov_custom_procs", True) or np.any(active[rows]):
        return False  # a logits processor acts on some request (or none were recorded yet)
    if sampler.compute_nans or sampler.trace_replay_state is not None or sampler.return_sampling_mask:
        return False
    if batch.num_draft_tokens != 0 or not logits.shape[0] == batch.num_reqs == rows.shape[0]:
        return False
    uses_min_p = bool(np.any(sampler.sampling_states.min_p.np[rows] != 0.0))
    return not uses_min_p and sampler.get_logprobs_dims(rows) is None


def _mrv2_sample(sampler: Any, outputs: "tuple[torch.Tensor, ...]", batch: Any) -> "torch.Tensor | None":
    """MRV2's tokens from the head outputs, or None to run its sampler. Seeded rows draw from (seed, position)."""
    import numpy as np
    import torch
    states = sampler.sampling_states
    rows = batch.idx_mapping_np
    vocab = states.vocab_size
    _, top_vals, idx, lse = outputs
    greedy = _greedy(top_vals, idx, vocab)
    temp_np = states.temperature.np[rows]
    greedy_rows = temp_np < _SAMPLING_EPS
    if greedy_rows.all():
        return greedy
    temp = torch.from_numpy(np.where(greedy_rows, 1.0, temp_np).astype(np.float32))
    top_k_np = np.where(greedy_rows, 1, states.top_k.np[rows])  # greedy rows keep their greedy token
    top_p_np = states.top_p.np[rows]
    top_k = torch.from_numpy(top_k_np.astype(np.int64)) if np.any(top_k_np < vocab) else None
    top_p = torch.from_numpy(top_p_np.astype(np.float32)) if np.any(top_p_np < 1.0) else None
    cand = _candidate_probs(top_vals, lse, temp, top_k, top_p, vocab)
    if cand is None:
        return None
    noise = torch.empty_like(cand).exponential_()
    seeded = np.flatnonzero(states.seeds_set[rows])
    if seeded.size:
        pos = batch.positions[batch.logits_indices].tolist()
        for i in seeded.tolist():
            mixed = int(states.seeds.np[rows[i]]) * 1000003 + int(pos[i])
            seed = mixed & 0xFFFFFFFFFFFFFFFF
            noise[i].exponential_(generator=torch.Generator().manual_seed(seed))
    tokens = idx.gather(1, (cand / noise).argmax(dim=-1, keepdim=True)).squeeze(1)
    return torch.where(torch.from_numpy(greedy_rows), greedy, tokens)


def _install_mrv2_hooks() -> None:
    """Hook MRV2's prepare_inputs (stage the graph's inputs), sample (grammar) and Sampler (the tokens)."""
    import numpy as np
    import torch
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    if getattr(Sampler, "_ov_fused_head_patched", False):
        return
    builtin_procs = (LogitBiasState, PenaltiesState, BadWordsState)
    _orig_prepare = GPUModelRunner.prepare_inputs
    _orig_sample = GPUModelRunner.sample
    _orig_add = Sampler.add_request
    _orig_call = Sampler.__call__

    def prepare_inputs(self: Any, *args: Any, **kwargs: Any) -> Any:
        batch = _orig_prepare(self, *args, **kwargs)
        state = getattr(self.model, "_ov_fused_step", None)
        if state is not None:
            state.outputs = state.inputs = state.params = None
            if batch.num_draft_tokens == 0 and self.sampler is not None:
                temp = self.sampler.sampling_states.temperature.np[batch.idx_mapping_np]
                temp = torch.from_numpy(np.where(temp < _SAMPLING_EPS, 1.0, temp).astype(np.float32))
                if temp.shape[0] == batch.logits_indices.shape[0]:
                    state.inputs = _padded(batch.logits_indices, 1.0 / temp)
        # Class-wide, so set every step: a model without the fused head must not see another model's outputs.
        Sampler._ov_fused_state = state
        return batch

    def sample(self: Any, hidden_states: Any, input_batch: Any, grammar_output: Any) -> Any:
        state = getattr(self.model, "_ov_fused_step", None)
        if state is not None and grammar_output is not None and state.outputs is not None:
            # The bitmask rewrites the logits in place; the graph's tokens predate it.
            state.outputs = (state.outputs[0], None, None, None)
        try:
            return _orig_sample(self, hidden_states, input_batch, grammar_output)
        finally:
            if state is not None:
                state.outputs = None

    def _recording(add: Any, active: Any) -> Any:
        def add_request(req_idx: int, sampling_params: Any) -> Any:
            used = add(req_idx, sampling_params)
            if used:
                active[req_idx] = True
            return used
        return add_request

    def add_request(self: Any, req_idx: int, sampling_params: Any) -> None:
        active = getattr(self, "_ov_proc_active", None)
        if active is None:
            # Each logits processor reports whether it acts on a request; those requests take vLLM's sampler.
            active = self._ov_proc_active = np.zeros(self.sampling_states.max_num_reqs, dtype=bool)
            self._ov_custom_procs = any(not isinstance(p, builtin_procs) for p in self.logits_processors)
            for proc in (*self.logits_processors, self.thinking_budget_state):
                proc.add_request = _recording(proc.add_request, active)
        active[req_idx] = False
        _orig_add(self, req_idx, sampling_params)

    def call(self: Any, logits: "torch.Tensor", input_batch: Any) -> Any:
        state = getattr(Sampler, "_ov_fused_state", None)
        outputs = None if state is None else state.outputs
        tokens = None
        if (type(self) is Sampler and state is not None and state.live and outputs is not None
                and outputs[1] is not None and _mrv2_eligible(self, logits, input_batch)):
            tokens = _mrv2_sample(self, outputs, input_batch)
        if tokens is None:
            return _orig_call(self, logits, input_batch)
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs), input_batch.seq_lens, input_batch.cu_num_logits,
            input_batch.idx_mapping, self.req_states.prefill_len.gpu)
        return SamplerOutput(sampled_token_ids=tokens.to(torch.int64).view(-1, 1), logprobs_tensors=None,
                             num_nans=None, num_sampled=num_sampled, num_rejected=num_rejected)

    GPUModelRunner.prepare_inputs = prepare_inputs
    GPUModelRunner.sample = sample
    Sampler.add_request = add_request
    Sampler.__call__ = call
    Sampler._ov_fused_head_patched = True


def install_runner_hooks() -> None:
    """Feed each step's sampling inputs to the forward, its logits to compute_logits and its tokens to the sampler."""
    _install_mrv2_hooks()


class _Int8HeadMethod:
    """lm_head matmul from the checkpoint's per-row int8 table, decompressed in the model dtype.

    Traced into the graph, the u8 -> Convert -> Subtract -> Multiply chain compiles to a compressed matmul, so the
    vocab is read in int8. Ending in the model dtype matters: a trailing cast gets folded into a dense copy.
    """

    def __init__(self, base: Any) -> None:
        self.base = base

    def apply(self, layer: Any, inputs: "torch.Tensor", bias: "torch.Tensor | None" = None) -> "torch.Tensor":
        from torch.nn import functional
        out = inputs.dtype
        weight = layer.ov_int8_qweight.type(out)
        if layer.ov_int8_zero_point is not None:
            weight = weight - layer.ov_int8_zero_point.type(out)
        return functional.linear(inputs, weight * layer.ov_int8_scale.type(out), bias)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)


def use_int8_lm_head(lm_head: Any, stored: "torch.Tensor", scale: "torch.Tensor",
                     zero_point: "torch.Tensor | None") -> None:
    """Trace lm_head from its int8 table (as #130's separate OV lm_head does) instead of the dense weight."""
    lm_head.register_buffer("ov_int8_qweight", stored, persistent=False)
    lm_head.register_buffer("ov_int8_scale", scale.reshape(stored.shape[0], 1), persistent=False)
    lm_head.register_buffer("ov_int8_zero_point", None if zero_point is None
                            else zero_point.reshape(stored.shape[0], 1), persistent=False)
    if not isinstance(lm_head.quant_method, _Int8HeadMethod):
        lm_head.quant_method = _Int8HeadMethod(lm_head.quant_method)
    logger.info("[OV plugin] fused lm_head reads the checkpoint's int8 table")


def install_compute_logits(model: Any) -> None:
    """compute_logits returns the graph's logits for the rows the forward just produced."""
    state = model._ov_fused_step
    orig = model.compute_logits

    def compute_logits(hidden_states: "torch.Tensor", *args: Any, **kwargs: Any) -> Any:
        outputs = state.outputs
        if outputs is not None and outputs[0] is not None and outputs[0].shape[0] == hidden_states.shape[0]:
            logits = outputs[0]
            state.outputs = (None, *outputs[1:])
            return logits
        return orig(hidden_states, *args, **kwargs)

    model.compute_logits = compute_logits
