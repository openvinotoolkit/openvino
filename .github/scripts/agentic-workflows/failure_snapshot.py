# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Build a short, bounded failure snapshot for the CI Doctor prompt.

Called by the ``check_overall_status`` gate job, which runs before gh-aw renders
the agent prompt in its activation job. Pre-agent steps (log pre-download) run
later, inside the agent job, so their results cannot reach the rendered prompt
or the model router's task classifier; this snapshot can.

Every value is sanitised and capped because log lines and file paths come from
untrusted pull-request code and end up in the prompt.

The gate also emits a heuristic ``needed_effort`` estimate. It is built only
from counts and fixed reason strings, never from log text, so the prompt can
show it outside the untrusted snapshot block for the router's classifier.
"""

from __future__ import annotations

import json
import re
import subprocess  # nosec B404 - gh is called with a fixed argv
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

from ci_logs import ANSI_RE, EXIT_CODE_RE, PROBLEM_JOB_CONCLUSIONS, clean_log_line, fetch_job_log, is_hint
from common import OVERALL_STATUS_RE

MAX_SUMMARY_CHARS = 4000
MAX_LINE_CHARS = 200
MAX_LISTED_JOBS = 8
MAX_SCANNED_JOBS = 3
MAX_FAILED_STEPS = 3
MAX_HINTS_PER_JOB = 5
MAX_LOG_LINES = 400_000
MAX_AREAS = 6
LOG_TIMEOUT_SECONDS = 45

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_INFRA_HINT_RE = re.compile(
    r"RemoteDisconnected|Connection (?:reset|refused|timed out)|Could not resolve host|No space left on device"
    r"|lost communication with the server|HTTP Error 5\d\d|\b50[234] Service|rate limit",
    re.IGNORECASE,
)


@dataclass
class FailureSignals:
    """Counts that drive the ``needed_effort`` heuristic."""

    failed_jobs: int = 0
    timed_out_jobs: int = 0
    distinct_failed_steps: int = 0
    scanned_logs: int = 0
    unclear_logs: int = 0
    infra_logs: int = 0
    changed_files: int | None = None
    changed_areas: int = 0


def estimate_effort(signals: FailureSignals) -> str:
    """Return ``low``/``medium``/``high`` with the reasons that raised or lowered the score."""
    score = 0
    reasons: list[str] = []

    def add(points: int, reason: str) -> None:
        nonlocal score
        score += points
        reasons.append(f"{reason} ({points:+d})")

    broken = signals.failed_jobs + signals.timed_out_jobs
    if broken == 0:
        add(2, "no failed job, only cancelled or Overall_Status")
    elif broken >= 4:
        add(1, f"{broken} failed or timed-out jobs")
    if signals.timed_out_jobs:
        add(2, f"{signals.timed_out_jobs} timed-out job(s) without error output")
    if signals.distinct_failed_steps >= 3:
        add(1, f"{signals.distinct_failed_steps} distinct failed step names")
    if signals.unclear_logs:
        add(min(2, signals.unclear_logs), f"{signals.unclear_logs} scanned log(s) without a failing exit or error lines")
    elif signals.scanned_logs and signals.infra_logs == signals.scanned_logs:
        add(-1, "error lines look like infrastructure failures")
    if signals.changed_files is not None and (signals.changed_files > 100 or signals.changed_areas >= 5):
        add(1, f"large change: {signals.changed_files} files in {signals.changed_areas} areas")

    level = "low" if score <= 1 else "medium" if score <= 3 else "high"
    return f"{level} (score {score}: {'; '.join(reasons) or 'one failure with clear error lines'})"


def sanitize(text: str, limit: int = MAX_LINE_CHARS) -> str:
    """Return single-line, prompt-safe text of at most ``limit`` characters."""
    text = _CONTROL_RE.sub(" ", ANSI_RE.sub("", text or ""))
    text = text.replace("`", "'").replace("${{", "$ {{").replace("{{", "{ {")
    text = re.sub(r"~{3,}", "~~", text)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _gh_api(path: str, *extra: str) -> Any:
    result = subprocess.run(
        ["gh", "api", *extra, path], check=True, stdout=subprocess.PIPE, text=True, timeout=60,
    )
    return json.loads(result.stdout)


def _minutes(start: str | None, end: str | None) -> int | str:
    if not start or not end:
        return "?"
    delta = datetime.fromisoformat(end.replace("Z", "+00:00")) - datetime.fromisoformat(start.replace("Z", "+00:00"))
    return max(0, round(delta.total_seconds() / 60))


def scan_log_lines(lines: Iterable[str]) -> tuple[list[str], str | None]:
    """Return the last error hints before the first non-zero step exit, and that exit code.

    Later lines belong to post-failure cleanup steps and are mostly noise.
    """
    hints: deque[str] = deque(maxlen=MAX_HINTS_PER_JOB)
    last_line = ""
    for number, raw in enumerate(lines):
        if number >= MAX_LOG_LINES:
            break
        line = clean_log_line(raw)
        exit_code = EXIT_CODE_RE.search(line)
        if exit_code and exit_code.group(1) != "0":
            # The last output line usually names the error even when no hint pattern matched it.
            if last_line and last_line not in hints:
                hints.append(last_line)
            return list(hints), exit_code.group(1)
        if is_hint(line):
            hints.append(sanitize(line.replace("##[error]", "")))
        if line.strip() and not line.startswith("##["):
            last_line = sanitize(line.replace("##[error]", ""))
    return list(hints), None


def scan_job_log(repository: str, job_id: int) -> tuple[list[str], str | None]:
    """Download one job log with a hard timeout and scan it."""
    log = fetch_job_log(repository, job_id, LOG_TIMEOUT_SECONDS)
    if log is None:
        return ["(log unavailable)"], None
    return scan_log_lines(log.splitlines())


def changed_areas(repository: str, sha: str) -> tuple[str, int, int]:
    """Summarise the head commit's changed files by component directory; also return file and area counts."""
    files = _gh_api(f"repos/{repository}/commits/{sha}", "--jq", "[.files[].filename]")
    areas = Counter(
        "/".join(path.split("/")[:-1][: 3 if path.startswith("src/") else 2]) or "(root)" for path in files
    )
    listed = ", ".join(f"{sanitize(area, 80)}: {count}" for area, count in areas.most_common(MAX_AREAS))
    more = " (GitHub lists at most 300 files)" if len(files) >= 300 else ""
    line = f"Changed files: {len(files)}{more} ({listed})" if files else "Changed files: 0"
    return line, len(files), len(areas)


def build_failure_summary(repository: str, run_id: str, attempt: str) -> tuple[str, str]:
    """Return a bounded, sanitised plain-text failure snapshot and the ``needed_effort`` estimate."""
    run = _gh_api(f"repos/{repository}/actions/runs/{run_id}")
    endpoint = f"repos/{repository}/actions/runs/{run_id}"
    if attempt:
        endpoint += f"/attempts/{attempt}"
    pages = _gh_api(f"{endpoint}/jobs?filter=latest&per_page=100", "--paginate", "--slurp")
    jobs = [job for page in pages for job in page["jobs"] if not OVERALL_STATUS_RE.fullmatch(job["name"])]
    by_conclusion = Counter(job.get("conclusion") for job in jobs)
    problem_jobs = [job for job in jobs if job.get("conclusion") in PROBLEM_JOB_CONCLUSIONS]
    problem_jobs.sort(key=lambda job: job.get("conclusion") != "failure")
    signals = FailureSignals(
        failed_jobs=by_conclusion["failure"],
        timed_out_jobs=by_conclusion["timed_out"],
        distinct_failed_steps=len({
            step["name"] for job in problem_jobs for step in job.get("steps") or [] if step.get("conclusion") == "failure"
        }),
    )

    lines = [
        f"Workflow: {sanitize(run.get('name') or '')}",
        f"Event: {sanitize(run.get('event') or '')} | Attempt: {attempt or run.get('run_attempt')}"
        f" | Branch: {sanitize(run.get('head_branch') or '')}"
        f" | Run duration: {_minutes(run.get('run_started_at'), run.get('updated_at'))} min",
        f"Jobs (excluding Overall_Status): {len(jobs)} total, {by_conclusion['failure']} failed,"
        f" {by_conclusion['timed_out']} timed out, {by_conclusion['cancelled']} cancelled,"
        f" {by_conclusion['skipped']} skipped",
        "Failed jobs:" if problem_jobs else "Failed jobs: none besides Overall_Status",
    ]
    scanned = 0
    for job in problem_jobs[:MAX_LISTED_JOBS]:
        labels = ",".join(sanitize(label, 40) for label in (job.get("labels") or [])[:3])
        lines.append(
            f"- {sanitize(job['name'])} [{job['conclusion']},"
            f" {_minutes(job.get('started_at'), job.get('completed_at'))} min, runner: {labels or 'unknown'}]"
        )
        failed_steps = [sanitize(step["name"], 80) for step in job.get("steps") or [] if step.get("conclusion") == "failure"]
        if failed_steps:
            lines.append(f"  failed steps: {'; '.join(failed_steps[:MAX_FAILED_STEPS])}")
        if job["conclusion"] == "failure" and scanned < MAX_SCANNED_JOBS:
            scanned += 1
            hints, exit_code = scan_job_log(repository, job["id"])
            signals.scanned_logs += 1
            if not (exit_code and hints):
                signals.unclear_logs += 1
            elif any(_INFRA_HINT_RE.search(hint) for hint in hints):
                signals.infra_logs += 1
            if exit_code:
                lines.append(f"  exit code: {exit_code}")
            lines.extend(f"  > {sanitize(hint)}" for hint in hints)
    if len(problem_jobs) > MAX_LISTED_JOBS:
        lines.append(f"- ... {len(problem_jobs) - MAX_LISTED_JOBS} more")
    if run.get("head_sha"):
        line, signals.changed_files, signals.changed_areas = changed_areas(repository, run["head_sha"])
        lines.append(line)

    summary = "\n".join(lines)
    if len(summary) > MAX_SUMMARY_CHARS:
        summary = summary[: MAX_SUMMARY_CHARS - 15] + "\n...(truncated)"
    return summary, estimate_effort(signals)
