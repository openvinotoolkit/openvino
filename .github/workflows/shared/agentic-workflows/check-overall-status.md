---
description: |
  Gate automatic CI Doctors before activation: investigate only when the target
  run's Overall_Status job (displayed as ci/gha_overall_status*) failed.
  When it did, also emit `failure_summary`: a bounded, sanitised failure
  snapshot rendered into the agent prompt (and so seen by model routing),
  plus `needed_effort`: a heuristic low/medium/high estimate computed only
  from job, log and changed-file counts. Emit the resolved repository, run ID
  and attempt so downstream steps inspect the exact same run attempt.
jobs:
  check_overall_status:
    name: Check required pipeline status
    if: ${{ github.event_name == 'workflow_dispatch' || github.event.workflow_run.conclusion == 'failure' }}
    runs-on: ubuntu-latest
    timeout-minutes: 10
    permissions:
      actions: read
      contents: read
    outputs:
      should_investigate: ${{ steps.overall_status.outputs.should_investigate }}
      repository: ${{ steps.overall_status.outputs.repository }}
      run_id: ${{ steps.overall_status.outputs.run_id }}
      run_attempt: ${{ steps.overall_status.outputs.run_attempt }}
      failure_summary: ${{ steps.overall_status.outputs.failure_summary }}
      needed_effort: ${{ steps.overall_status.outputs.needed_effort }}
    steps:
      - name: Checkout CI Doctor gate
        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
        with:
          persist-credentials: false
          sparse-checkout: .github/scripts/agentic-workflows
      - name: Check Overall_Status
        id: overall_status
        env:
          GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          REPO: ${{ github.repository }}
          RUN_ID: ${{ github.event.workflow_run.id || github.event.inputs.run_id }}
          RUN_ATTEMPT: ${{ github.event.workflow_run.run_attempt }}
          LINK: ${{ github.event.inputs.link }}
        run: python3 .github/scripts/agentic-workflows/check_overall_status.py
---
