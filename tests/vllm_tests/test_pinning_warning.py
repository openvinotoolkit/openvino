# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The not-pinned warning fires only when the process spans several NUMA nodes."""

import logging

import pytest

from openvino.frontend.pytorch.torchdynamo.vllm import plugin


@pytest.fixture
def numa(monkeypatch, tmp_path):
    """Fake sysfs NUMA nodes from {node: cpulist} and an affinity mask."""
    def setup(nodes, allowed):
        for node, cpulist in nodes.items():
            (tmp_path / f"node{node}").mkdir()
            (tmp_path / f"node{node}" / "cpulist").write_text(cpulist + "\n")
        monkeypatch.setattr(plugin.glob, "glob", lambda _: sorted(str(p) for p in tmp_path.glob("node*/cpulist")))
        monkeypatch.setattr(plugin.os, "sched_getaffinity", lambda _: set(allowed))
    return setup


@pytest.mark.precommit
def test_parse_cpulist():
    assert plugin._parse_cpulist("0-3,8-9,15\n") == {0, 1, 2, 3, 8, 9, 15}


@pytest.mark.precommit
@pytest.mark.parametrize("nodes, allowed, warns", [
    ({0: "0-15"}, range(16), False),                 # single node, unpinned: nothing to pin to
    ({0: "0-7", 1: "8-15"}, range(16), True),        # two sockets, unpinned
    ({0: "0-7", 1: "8-15"}, range(8), False),        # pinned to node 0
])
def test_warns_only_across_nodes(numa, caplog, nodes, allowed, warns):
    numa(nodes, allowed)
    with caplog.at_level(logging.WARNING, logger=plugin.logger.name):
        plugin._warn_if_unpinned()
    assert ("NUMA nodes" in caplog.text) == warns
