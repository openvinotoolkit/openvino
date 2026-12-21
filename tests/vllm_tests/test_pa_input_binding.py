# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""build_call_kwargs binds positional values to the non-__pa__ ports in order, and refuses a count mismatch."""

import pytest

from openvino.frontend.pytorch.torchdynamo.vllm import runtime_hooks


class _Port:
    def __init__(self, name):
        self._name = name

    def get_names(self):
        return {self._name}


class _Compiled:
    def __init__(self, names):
        self.inputs = [_Port(name) for name in names]


@pytest.fixture
def side_channels(monkeypatch):
    monkeypatch.setattr(runtime_hooks, "_bind_paged_attention_side_channel",
                        lambda compiled: {"__pa__key_cache": "kv"})
    monkeypatch.setattr(runtime_hooks, "_bind_gdn_side_channel", lambda compiled: ({}, None))


@pytest.mark.precommit
def test_positional_values_bind_in_order(side_channels):
    compiled = _Compiled(["input_ids", "__pa__key_cache", "positions"])
    call_kwargs, _ = runtime_hooks.build_call_kwargs(compiled, ["ids", "pos"])
    assert [call_kwargs[port] for port in compiled.inputs] == ["ids", "kv", "pos"]


@pytest.mark.precommit
@pytest.mark.parametrize("values", [["ids"], ["ids", "pos", "extra"]])
def test_value_count_mismatch_raises(side_channels, values):
    compiled = _Compiled(["input_ids", "__pa__key_cache", "positions"])
    with pytest.raises(RuntimeError, match="positional inputs"):
        runtime_hooks.build_call_kwargs(compiled, values)


@pytest.mark.precommit
def test_partial_bind_after_a_full_bind(monkeypatch):
    """Once a full bind covered every __pa__ port, a partial bind passes only the per-step side-channel inputs."""
    runtime_hooks.clear_caches()
    monkeypatch.setattr(runtime_hooks, "_bind_paged_attention_side_channel",
                        lambda compiled: {"__pa__key_cache": "kv", "__pa__past_lens": "past0"})
    monkeypatch.setattr(runtime_hooks, "_bind_gdn_side_channel", lambda compiled: ({}, None))
    monkeypatch.setattr(runtime_hooks, "bind_paged_attention_dynamic", lambda compiled: {"__pa__past_lens": "past1"})
    compiled = _Compiled(["input_ids", "__pa__key_cache", "__pa__past_lens", "positions"])
    full, _ = runtime_hooks.build_call_kwargs(compiled, ["ids", "pos"], partial=True)  # no layout yet: full
    assert [full[port] for port in compiled.inputs] == ["ids", "kv", "past0", "pos"]
    partial, _ = runtime_hooks.build_call_kwargs(compiled, ["ids2", "pos2"], partial=True)
    ids, kv, past, pos = compiled.inputs
    assert partial == {past: "past1", ids: "ids2", pos: "pos2"}, "the KV tensor stays bound from the full bind"
    assert runtime_hooks.build_call_kwargs(compiled, ["ids", "pos"])[0][kv] == "kv", "partial=False binds all"
    runtime_hooks.clear_caches()


@pytest.mark.precommit
def test_no_partial_bind_while_a_pa_port_takes_a_positional_value(monkeypatch):
    runtime_hooks.clear_caches()
    monkeypatch.setattr(runtime_hooks, "_bind_paged_attention_side_channel",
                        lambda compiled: {"__pa__key_cache": "kv"})
    monkeypatch.setattr(runtime_hooks, "_bind_gdn_side_channel", lambda compiled: ({}, None))
    monkeypatch.setattr(runtime_hooks, "bind_paged_attention_dynamic", lambda compiled: {})
    compiled = _Compiled(["input_ids", "__pa__key_cache", "__pa__past_lens"])
    runtime_hooks.build_call_kwargs(compiled, ["ids", "past_from_graph"], partial=True)
    again, _ = runtime_hooks.build_call_kwargs(compiled, ["ids", "past_from_graph"], partial=True)
    assert len(again) == 3, "a __pa__ port bound positionally keeps every bind full"
    runtime_hooks.clear_caches()


@pytest.mark.precommit
def test_block_indices_are_reused_by_content():
    import torch

    from openvino.frontend.pytorch.torchdynamo.vllm import side_channel
    side_channel.clear_caches()
    table = torch.tensor([[7, 3, 9, 0]], dtype=torch.int32)
    first = side_channel._block_indices(table, torch.tensor([40], dtype=torch.int32), 32)
    assert first[0].tolist() == [7, 3]
    assert first[1].tolist() == [0, 2]
    # Next decode step in the same two blocks: same arrays (so the fast path doesn't rebind them).
    assert side_channel._block_indices(table, torch.tensor([41], dtype=torch.int32), 32) is first
    table[0, 1] = 5  # vLLM refills its persistent buffer in place
    changed = side_channel._block_indices(table, torch.tensor([41], dtype=torch.int32), 32)
    assert changed[0].tolist() == [7, 5]
    # A 64-token vLLM block is two OV blocks.
    assert side_channel._block_indices(table, torch.tensor([40], dtype=torch.int32), 64)[0].tolist() == [14, 15]
    side_channel.clear_caches()
