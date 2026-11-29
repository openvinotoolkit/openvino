# OpenVINO agent plugin

Agent skills for converting models to OpenVINO IR, choosing CPU/GPU/NPU runtime
plugins, GenAI/LLM serving, and contributing to this toolkit. Skills live under
[`skills/`](skills/) and reuse the repository's [`.claude/skills`](../../.claude/skills)
(also linked as [`.agents/skills`](../../.agents/skills)).

Primary marketplace entry:
[`.agents/plugins/marketplace.json`](../../.agents/plugins/marketplace.json).
Claude Code and Codex manifests are included for those agents; there is no MCP
server and no Cursor plugin package.

## Install

Agents marketplace (any agent that reads `.agents/plugins/marketplace.json`):

```sh
# add openvinotoolkit/openvino as a marketplace, then install openvino@openvino
```

Codex:

```sh
codex plugin marketplace add openvinotoolkit/openvino
codex plugin add openvino@openvino
```

Claude Code:

```sh
claude plugin marketplace add openvinotoolkit/openvino
claude plugin install openvino@openvino
```

Manual: copy or symlink skill directories from
[`.claude/skills`](../../.claude/skills) (or this plugin's `skills/`) into your
agent's skills directory.

## Logo

[`assets/logo.svg`](assets/logo.svg) is the official OpenVINO docs logo from
[docs.openvino.ai](https://docs.openvino.ai/2025/_static/logo.svg).
