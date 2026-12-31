# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pre-download failed CI logs and pre-locate error hints for the CI Doctor.

Used by the shared pre-agent step of the CI Doctor workflows
(.github/workflows/shared/agentic-workflows/download-failure-logs.md). Auto-
detects its mode from the environment:
  - run mode  (RUN_ID set):    analyse a single workflow run.
  - pr mode   (PR_NUMBER set):  analyse every failed run on a PR head commit.
Outputs go under /tmp/gh-aw/agent/ci-doctor/ (logs, hint files, summary).
"""

from __future__ import annotations

import glob
import json
import os
import subprocess  # nosec B404 - gh is called with a fixed argv, no shell
import sys
from typing import TYPE_CHECKING, Any, TextIO

from ci_logs import PROBLEM_JOB_CONCLUSIONS, fetch_job_log, find_hints
from common import github_client, handle_numeric_id

if TYPE_CHECKING:
    from github.Repository import Repository
    from github.WorkflowJob import WorkflowJob
    from github.WorkflowRun import WorkflowRun

LOG_DIR = "/tmp/gh-aw/agent/ci-doctor/logs"
FILTERED_DIR = "/tmp/gh-aw/agent/ci-doctor/filtered"
SUMMARY_FILE = "/tmp/gh-aw/agent/ci-doctor/summary.txt"
MAX_HINTS_PER_JOB = 30
LOG_TIMEOUT_SECONDS = 300


def line_count(text: str) -> int:
    return text.count("\n")


def download_job_log(repository: str, job_id: int) -> None:
    """Download the log for a single problem job and pre-locate error hints."""
    log_file = os.path.join(LOG_DIR, f"job-{job_id}.log")
    print(f"Downloading log for job {job_id}...")
    content = fetch_job_log(repository, job_id, LOG_TIMEOUT_SECONDS) or "(log download failed)\n"
    with open(log_file, "w", encoding="utf-8") as handle:
        handle.write(content)
    print(f"  -> Saved {line_count(content)} lines to {log_file}")

    hints_file = os.path.join(FILTERED_DIR, f"job-{job_id}-hints.txt")
    matches = [f"{number}:{line}" for number, line in find_hints(content.splitlines(), MAX_HINTS_PER_JOB)]
    if matches:
        with open(hints_file, "w", encoding="utf-8") as handle:
            handle.write("\n".join(matches) + "\n")
        print(f"  -> Pre-located {len(matches)} hint line(s) in {hints_file}")


def problem_jobs_for_run(workflow_run: "WorkflowRun") -> list["WorkflowJob"]:
    """Return the failed, timed-out or cancelled jobs of a run."""
    return [job for job in workflow_run.jobs() if job.conclusion in PROBLEM_JOB_CONCLUSIONS]


def job_records(jobs: list["WorkflowJob"] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve attempt-specific job and step provenance alongside failed-step hints."""
    records = []
    for job in jobs:
        if isinstance(job, dict):
            steps = job.get("steps") or []
            records.append({
                "id": job["id"],
                "name": job["name"],
                "conclusion": job.get("conclusion"),
                "steps": [
                    {field: step.get(field) for field in ("name", "number", "conclusion", "started_at", "completed_at")}
                    for step in steps
                ],
                "failed_steps": [step["name"] for step in steps if step.get("conclusion") == "failure"],
            })
        else:
            records.append({
                "id": job.id,
                "name": job.name,
                "conclusion": job.conclusion,
                "steps": [
                    {
                        "name": step.name,
                        "number": step.number,
                        "conclusion": step.conclusion,
                        "started_at": step.started_at.isoformat() if step.started_at else None,
                        "completed_at": step.completed_at.isoformat() if step.completed_at else None,
                    }
                    for step in (job.steps or [])
                ],
                "failed_steps": [step.name for step in (job.steps or []) if step.conclusion == "failure"],
            })
    return records


def problem_jobs_for_attempt(repository: str, run_id: str, attempt: str) -> list[dict[str, Any]]:
    """Fetch problem jobs only from the specified workflow-run attempt."""
    handle_numeric_id(run_id, "run_id")
    handle_numeric_id(attempt, "run_attempt")
    endpoint = (
        f"repos/{repository}/actions/runs/{run_id}/attempts/{attempt}/jobs"
        "?filter=latest&per_page=100"
    )
    result = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", endpoint],
        check=True, stdout=subprocess.PIPE, text=True,
    )
    pages = json.loads(result.stdout)
    return [
        job
        for page in pages
        for job in page["jobs"]
        if job.get("conclusion") in PROBLEM_JOB_CONCLUSIONS
    ]


def write_summary_footer(handle: TextIO) -> None:
    """Append the shared 'downloaded files' + 'hint files' footer to the summary."""
    handle.write("\n")
    handle.write(f"Downloaded job log files ({LOG_DIR}):\n")
    for log_file in sorted(glob.glob(os.path.join(LOG_DIR, "job-*.log"))):
        with open(log_file, encoding="utf-8") as fh:
            count = line_count(fh.read())
        handle.write(f"  {log_file} ({count} lines)\n")
    handle.write("\n")
    handle.write(f"Filtered hint files ({FILTERED_DIR}):\n")
    for hints_file in sorted(glob.glob(os.path.join(FILTERED_DIR, "*-hints.txt"))):
        with open(hints_file, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        if not lines:
            continue
        handle.write(f"  {hints_file} ({len(lines)} matches)\n")
        for line in lines[:3]:
            handle.write(f"    {line}\n")


def run_mode(repo: "Repository", run_id: str, attempt: str) -> None:
    """Pre-download logs for a single workflow run (CI Doctor — Merge Queue)."""
    print(f"=== CI Doctor: Pre-downloading logs for run {run_id}, attempt {attempt} ===")

    jobs = problem_jobs_for_attempt(repo.full_name, run_id, attempt)
    failed_jobs = job_records(jobs)
    with open(os.path.join(LOG_DIR, "failed-jobs.json"), "w", encoding="utf-8") as handle:
        json.dump(failed_jobs, handle, indent=2)

    failed_count = len(failed_jobs)
    print(f"Found {failed_count} failed job(s)")

    with open(SUMMARY_FILE, "w", encoding="utf-8") as handle:
        handle.write("=== CI Doctor Pre-Analysis ===\n")
        handle.write(f"Run ID: {run_id}\n")
        handle.write("\n")
        handle.write(f"Failed jobs (details in {LOG_DIR}/failed-jobs.json):\n")
        for job in failed_jobs:
            handle.write(f"  Job {job['id']}: {job['name']}\n")
            handle.write(f"    Failed steps: {', '.join(job['failed_steps'])}\n")

    if failed_count == 0:
        print("No failed jobs found, skipping log download")
    else:
        print(json.dumps(failed_jobs, indent=2))
        for job in failed_jobs:
            download_job_log(repo.full_name, job["id"])

    with open(SUMMARY_FILE, "a", encoding="utf-8") as handle:
        write_summary_footer(handle)


def pr_mode(repo: "Repository", pr_number: str) -> None:
    """Pre-download logs for every failed run on a pull request head commit."""
    print(f"=== CI Doctor: Pre-downloading logs for PR #{pr_number} ===")

    try:
        head_sha = repo.get_pull(int(pr_number)).head.sha
    except Exception:
        head_sha = ""
    if not head_sha:
        print("Could not resolve a pull request head SHA (is this a PR comment?), skipping log download")
        with open(SUMMARY_FILE, "w", encoding="utf-8") as handle:
            handle.write("No pull request context available.\n")
        sys.exit(0)
    print(f"PR head SHA: {head_sha}")

    # Find all workflow runs for the PR head SHA that failed or were cancelled.
    failed_runs: list[dict[str, Any]] = []
    try:
        for workflow_run in repo.get_workflow_runs(head_sha=head_sha):
            if workflow_run.conclusion in ("failure", "cancelled"):
                failed_runs.append({
                    "id": workflow_run.id,
                    "name": workflow_run.name,
                    "url": workflow_run.html_url,
                    "conclusion": workflow_run.conclusion,
                })
    except Exception:
        failed_runs = []

    # De-duplicate by workflow name, keeping the most recent (highest id) run per workflow.
    latest_by_name: dict[str, dict[str, Any]] = {}
    for entry in failed_runs:
        current = latest_by_name.get(entry["name"])
        if current is None or entry["id"] > current["id"]:
            latest_by_name[entry["name"]] = entry
    failed_runs = list(latest_by_name.values())

    with open(os.path.join(LOG_DIR, "failed-runs.json"), "w", encoding="utf-8") as handle:
        json.dump(failed_runs, handle, indent=2)

    failed_count = len(failed_runs)
    print(f"Found {failed_count} failed pipeline(s) on PR #{pr_number}")

    with open(SUMMARY_FILE, "w", encoding="utf-8") as handle:
        handle.write(f"=== CI Doctor Pre-Analysis (PR #{pr_number}, head {head_sha}) ===\n")
        handle.write("\n")
        handle.write(f"Failed pipelines (details in {LOG_DIR}/failed-runs.json):\n")
        for entry in failed_runs:
            handle.write(f"  Run {entry['id']}: {entry['name']} [{entry['conclusion']}] {entry['url']}\n")

    if failed_count == 0:
        print("No failed pipelines found, skipping log download")
    else:
        print(json.dumps(failed_runs, indent=2))
        for entry in failed_runs:
            workflow_run = repo.get_workflow_run(int(entry["id"]))
            jobs = problem_jobs_for_run(workflow_run)
            run_jobs_path = os.path.join(LOG_DIR, f"run-{entry['id']}-failed-jobs.json")
            with open(run_jobs_path, "w", encoding="utf-8") as handle:
                json.dump(job_records(jobs), handle, indent=2)
            for job in jobs:
                download_job_log(repo.full_name, job.id)

    with open(SUMMARY_FILE, "a", encoding="utf-8") as handle:
        write_summary_footer(handle)


def main() -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(FILTERED_DIR, exist_ok=True)

    repo_name = os.environ.get("REPO", "")
    run_id = (os.environ.get("RUN_ID") or "").strip()
    attempt = (os.environ.get("RUN_ATTEMPT") or "").strip()
    pr_number = (os.environ.get("PR_NUMBER") or "").strip()
    token = os.environ.get("GH_TOKEN", "")

    repo = github_client(token).get_repo(repo_name)

    if run_id:
        run_mode(repo, run_id, attempt)
    elif pr_number:
        pr_mode(repo, pr_number)
    else:
        print("Neither RUN_ID nor PR_NUMBER is set; nothing to pre-download.")
        with open(SUMMARY_FILE, "w", encoding="utf-8") as handle:
            handle.write("No CI Doctor context (no RUN_ID or PR_NUMBER).\n")

    print("")
    print(f"Pre-analysis complete. Agent should start with {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
