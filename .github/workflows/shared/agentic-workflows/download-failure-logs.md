---
description: |
  Shared pre-agent step for the CI Doctor workflows. Pre-downloads failed CI logs
  and pre-locates error hints into /tmp/gh-aw/agent/ci-doctor/ so the agent can
  start from a compact summary instead of re-downloading logs itself.

  The step auto-detects its mode from the environment (no parameters required):
    - run mode  (RUN_ID set):    analyse a single workflow run (run-ID doctors: Merge Queue, Post-Commit).
    - pr mode   (PR_NUMBER set):  analyse every failed run on a pull request head commit (on-demand /ci-doctor).

  Output layout (identical in both modes):
    - /tmp/gh-aw/agent/ci-doctor/logs/job-<job-id>.log
    - /tmp/gh-aw/agent/ci-doctor/filtered/job-<job-id>-hints.txt
    - /tmp/gh-aw/agent/ci-doctor/summary.txt
  Run mode additionally writes logs/failed-jobs.json; PR mode additionally writes
  logs/failed-runs.json and logs/run-<run-id>-failed-jobs.json.
import-schema:
  repository:
    type: string
    required: true
    description: Repository containing the run, or the current repository for PR mode.
  run_id:
    type: string
    required: true
    description: Run ID resolved by the gate, or the triggering run/input when no gate exists.
  run_attempt:
    type: string
    required: true
    description: Run attempt resolved by the gate, or the triggering attempt when no gate exists.
steps:
  - name: Set up Python
    uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0  # v7.1.0
    with:
      python-version: '3.13'
  - name: Install CI Doctor dependencies
    run: python -m pip install --quiet PyGithub==2.9.1 'jsonschema[format-nongpl]==4.19.1'
  - name: Download CI failure logs
    env:
      GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
      REPO: ${{ github.aw.import-inputs.repository }}
      PR_NUMBER: ${{ github.event.issue.number }}
      RUN_ID: ${{ github.aw.import-inputs.run_id }}
      RUN_ATTEMPT: ${{ github.aw.import-inputs.run_attempt }}
    run: |
      export PYTHONPATH=.github/scripts/agentic-workflows/:${PYTHONPATH}
      python .github/scripts/agentic-workflows/download_failure_logs.py
---

<!--
Shared CI Doctor pre-analysis step. This file has no `on:` trigger, so it is a
shared workflow component: it is imported (never compiled standalone) via

    imports:
      - shared/agentic-workflows/download-failure-logs.md

Imported `steps:` are prepended to the importing workflow's own steps at compile
time. See https://github.github.com/gh-aw/reference/imports/#importing-steps
-->
