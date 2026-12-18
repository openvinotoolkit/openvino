# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared GitHub Actions job-log helpers for the CI Doctor scripts.

Used by ``download_failure_logs.py`` (pre-agent log download and hint files)
and ``failure_snapshot.py`` (bounded prompt snapshot), so both select the same
jobs and recognise error lines the same way. Standard library only.
"""

from __future__ import annotations

import re
import subprocess  # nosec B404 - gh is called with a fixed argv
from typing import Iterable

# Job conclusions worth investigating; their logs are downloaded and scanned.
PROBLEM_JOB_CONCLUSIONS = ("failure", "timed_out", "cancelled")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T[0-9:.]+Z ")
EXIT_CODE_RE = re.compile(r"Process completed with exit code (\d+)")
_HINT_RE = re.compile(
    r"##\[error\]|\berror\b|error:|(?-i:\bFAIL(?:ED|URE)?\b)|\bfatal\b|panic:|undefined[: ]|exit status [1-9]"
    r"|Traceback|\bexception\b|Segmentation fault|(?-i:\w(?:Error|Exception)\b)|core dumped|\bKilled\b"
    r"|\btimed out\b|No space left|Could not resolve|Connection (?:reset|refused)",
    re.IGNORECASE,
)
# A bare path such as /usr/include/exception.hpp is not an error line.
_BARE_PATH_RE = re.compile(r"[\w./+-]+")


def clean_log_line(raw: str) -> str:
    """Strip the line ending, ANSI colours and the leading Actions timestamp."""
    return _TIMESTAMP_RE.sub("", ANSI_RE.sub("", raw.rstrip("\r\n")))


def is_hint(line: str) -> bool:
    """Return whether a cleaned log line looks like an error worth reading."""
    return bool(_HINT_RE.search(line)) and not _BARE_PATH_RE.fullmatch(line.strip())


def find_hints(lines: Iterable[str], limit: int) -> list[tuple[int, str]]:
    """Return up to ``limit`` (1-based line number, cleaned line) error hints."""
    hints: list[tuple[int, str]] = []
    for number, raw in enumerate(lines, start=1):
        line = clean_log_line(raw)
        if is_hint(line):
            hints.append((number, line))
            if len(hints) >= limit:
                break
    return hints


def fetch_job_log(repository: str, job_id: int, timeout: int) -> str | None:
    """Download one job log through ``gh api``; return None on error or timeout."""
    try:
        result = subprocess.run(
            ["gh", "api", "--allow-escape-sequences", f"repos/{repository}/actions/jobs/{job_id}/logs"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return result.stdout.decode("utf-8", "replace")
