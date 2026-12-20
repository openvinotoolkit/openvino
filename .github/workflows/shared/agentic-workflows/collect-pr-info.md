---
description: |
  Shared pre-agent step for the CI Doctor workflows. Resolves the pull request
  under investigation and pre-collects its metadata into
  /tmp/gh-aw/agent/ci-doctor/.

  The step auto-detects its mode from the environment (no parameters required):
    - run mode (RUN_ID set):    resolve the PR behind a merge-queue
      (`merge_group`) run from its `gh-readonly-queue/<base>/pr-<number>-<sha>`
      head branch (CI Doctor — Merge Queue).
    - pr mode  (PR_NUMBER set): the PR number is already known, e.g. a
      `/ci-doctor` pull-request comment (CI Doctor).

  Output layout (identical in both modes):
    - /tmp/gh-aw/agent/ci-doctor/pr-info.json  (structured PR metadata)
    - /tmp/gh-aw/agent/ci-doctor/pr-info.txt   (human-readable summary)
import-schema:
  repository:
    type: string
    required: true
    description: Repository containing the run, or the current repository for PR mode.
  run_id:
    type: string
    required: true
    description: Run ID resolved by the gate, or the triggering run/input when no gate exists.
steps:
  - name: Set up Python
    uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0  # v7.1.0
    with:
      python-version: '3.13'
  - name: Install PyGithub
    run: python -m pip install --quiet PyGithub==2.9.1
  - name: Collect PR info
    env:
      GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
      REPO: ${{ github.aw.import-inputs.repository }}
      RUN_ID: ${{ github.aw.import-inputs.run_id }}
      PR_NUMBER: ${{ github.event.issue.number }}
    run: |
      export PYTHONPATH=.github/scripts/agentic-workflows/:${PYTHONPATH}
      python .github/scripts/agentic-workflows/collect_pr_info.py
---

<!--
Shared CI Doctor pre-analysis step. This file has no `on:` trigger, so it is a
shared workflow component: it is imported (never compiled standalone) via

    imports:
      - shared/agentic-workflows/collect-pr-info.md

Imported `steps:` are prepended to the importing workflow's own steps at compile
time. See https://github.github.com/gh-aw/reference/imports/#importing-steps
-->
