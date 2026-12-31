---
description: |
  Shared custom safe-output job for the CI Doctor workflows (Merge Queue and
  Post-Commit). Sends a CI failure investigation summary to Microsoft Teams.
safe-outputs:
  jobs:
    notify-teams:
      description: "Send a CI failure investigation summary to Microsoft Teams. Call this exactly once at the end of the investigation with a concise title and a thorough description of the failure."
      runs-on: ubuntu-latest
      output: "Notification sent to Microsoft Teams."
      permissions:
        contents: read
      inputs:
        source:
          description: "Which CI Doctor produced this notification: 'merge_queue' for the Merge Queue investigator or 'post_commit' for the Post-Commit investigator. Controls the badge shown in the Teams card ([MQ] / [PC]) and the uploaded statistics artifact name."
          required: true
          type: string
        title:
          description: "Short, searchable description of the failure (e.g. 'smoke_Bucketize tests fail on comparison'). No PR/run numbers."
          required: true
          type: string
        failed_workflow:
          description: "Name of the GitHub Actions workflow that failed (as reported by `get_workflow_run`, e.g. 'Linux (Ubuntu 22.04, Python 3.11)'). Do NOT pass the CI Doctor workflow's own name."
          required: true
          type: string
        pipeline_url:
          description: "URL of the failed GitHub Actions workflow run."
          required: true
          type: string
        description:
          description: "Thorough markdown description of the problem: root cause, failed jobs, key error messages, and recommended actions."
          required: true
          type: string
        pr_number:
          description: "Pull request number if the failure is associated with a PR (e.g. a merge-queue PR). Omit otherwise."
          required: false
          type: string
          default: "not_found"
        pr_url:
          description: "Pull request URL if the failure is associated with a PR (e.g. a merge-queue PR). Omit otherwise."
          required: false
          type: string
          default: "not_found"
        author:
          description: "GitHub login of the PR author or commit author, if known. Omit otherwise."
          required: false
          type: string
          default: "not_found"
        db_entries:
          description: "Total number of unique entries currently in this CI Doctor's investigation database (count of distinct investigation files under the doctor's own investigations directory, `/tmp/gh-aw/repo-memory/default/<slug>/investigations/` where `<slug>` is `mq` for Merge Queue or `post-commit` for Post-Commit, including the one created by this run). Report as a non-negative integer encoded as a string."
          required: true
          type: string
        occurrence_count:
          description: "How many times this same issue has been recorded in this CI Doctor's database, including the current investigation. Compute by matching the current failure signature (normalized error message + failure category, job-agnostic) against prior investigation/pattern files under the doctor's own store, `/tmp/gh-aw/repo-memory/default/<slug>/` (`<slug>` = `mq` or `post-commit`). Must be >= 1. Report as a positive integer encoded as a string."
          required: true
          type: string
      steps:
        - name: Checkout agentic-workflow scripts
          uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
          with:
            sparse-checkout: |
              .github/scripts/agentic-workflows
              .github/ci-doctor-mq/schemas
              .github/ci-doctor-post-commit/schemas
            persist-credentials: false
        - name: Set up Python
          uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0  # v7.1.0
          with:
            python-version: '3.13'
        - name: Install schema validator
          run: python -m pip install --quiet 'jsonschema[format-nongpl]==4.19.1'
        - name: Download CI Doctor knowledge base
          uses: actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333  # v8.0.2
          with:
            pattern: ci-doctor-*-investigations
            path: ${{ runner.temp }}/ci-doctor-knowledge-base
        - name: Send Teams notification
          id: notify
          env:
            TEAMS_WEBHOOK_URL: ${{ secrets.TEAMS_WEBHOOK_URL }}
            RUN_URL: ${{ github.event.workflow_run.html_url || github.event.inputs.link || '' }}
            CI_DOCTOR_ARTIFACTS: ${{ runner.temp }}/ci-doctor-knowledge-base
          run: |
            export PYTHONPATH=.github/scripts/agentic-workflows/:${PYTHONPATH}
            python .github/scripts/agentic-workflows/notify_teams.py

        - name: Upload statistics artifact
          if: always()
          uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9  # v7.0.2
          with:
            name: ${{ steps.notify.outputs.artifact_name || 'ci-doctor-mq-statistics' }}
            path: ${{ steps.notify.outputs.stats_dir || format('{0}/ci-doctor-mq-statistics', runner.temp) }}
            if-no-files-found: ignore
            retention-days: 90
---

# CI Doctor — Teams Notification Job

Shared definition of the `notify-teams` custom safe-output job used by the
CI Doctor Merge Queue and CI Doctor Post-Commit workflows. Import it via
`imports:` in the consuming workflow's frontmatter, and pass `source` to select
the correct badge and statistics artifact name.
