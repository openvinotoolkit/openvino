# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

from failure_snapshot import (
    MAX_SUMMARY_CHARS, FailureSignals, build_failure_summary, estimate_effort, sanitize, scan_log_lines,
)


class SanitizeTest(unittest.TestCase):
    def test_prompt_unsafe_text_is_neutralised(self):
        text = sanitize("\x1b[31mline1\r\nline2\t`code` ${{ secrets.X }} {{#if}} ~~~\x00", limit=200)
        self.assertEqual(text, "line1 line2 'code' $ { { secrets.X }} { {#if}} ~~")
        self.assertEqual(sanitize("x" * 50, limit=10), "xxxxxxx...")


class ScanLogTest(unittest.TestCase):
    def test_hints_stop_at_first_failing_step(self):
        hints, exit_code = scan_log_lines([
            "2026-01-01T00:00:00.1Z ##[group]Run build\n",
            "2026-01-01T00:00:00.1Z /usr/include/exception.hpp\n",
            "2026-01-01T00:00:00.1Z foo.cpp:1:2: error: bad thing\n",
            "2026-01-01T00:00:00.1Z http.client.RemoteDisconnected: closed\n",
            "2026-01-01T00:00:00.1Z ##[error]Process completed with exit code 2.\n",
            "2026-01-01T00:00:00.1Z cleanup error: ignored\n",
        ])
        self.assertEqual(exit_code, "2")
        self.assertEqual(hints, ["foo.cpp:1:2: error: bad thing", "http.client.RemoteDisconnected: closed"])

    def test_no_failing_exit(self):
        self.assertEqual(scan_log_lines(["ok\n", "Process completed with exit code 0.\n"]), ([], None))


class BuildSummaryTest(unittest.TestCase):
    @patch("failure_snapshot.scan_job_log", return_value=(["boom `x`"], "1"))
    @patch("failure_snapshot._gh_api")
    def test_summary_is_bounded_and_excludes_overall_status(self, gh_api, scan):
        step = {"name": "Build", "conclusion": "failure"}
        jobs = [{"id": i, "name": f"Job {i}", "conclusion": "failure", "labels": ["ubuntu"], "steps": [step]}
                for i in range(20)]
        jobs.append({"id": 99, "name": "ci/gha_overall_status", "conclusion": "failure"})

        def api(path, *extra):
            if path.endswith("/jobs?filter=latest&per_page=100"):
                self.assertIn("/attempts/2/", path)
                return [{"jobs": jobs}]
            if "/commits/" in path:
                return ["src/plugins/intel_cpu/src/a.cpp", "README.md"]
            return {"name": "Linux ${{ x }}", "event": "merge_group", "head_sha": "abc"}

        gh_api.side_effect = api
        summary, effort = build_failure_summary("owner/repo", "123", "2")
        self.assertLessEqual(len(summary), MAX_SUMMARY_CHARS)
        self.assertNotIn("${{", summary)
        self.assertNotIn("`", summary)
        self.assertNotIn("ci/gha_overall_status", summary)
        self.assertIn("20 total, 20 failed", summary)
        self.assertIn("... 12 more", summary)
        self.assertIn("Changed files: 2 (src/plugins/intel_cpu: 1, (root): 1)", summary)
        self.assertEqual(scan.call_count, 3)
        self.assertEqual(effort, "low (score 1: 20 failed or timed-out jobs (+1))")


class EstimateEffortTest(unittest.TestCase):
    def test_single_clear_failure_is_low(self):
        effort = estimate_effort(FailureSignals(failed_jobs=1, distinct_failed_steps=1, scanned_logs=1, changed_files=3,
                                                changed_areas=1))
        self.assertEqual(effort, "low (score 0: one failure with clear error lines)")

    def test_infrastructure_errors_lower_the_score(self):
        effort = estimate_effort(FailureSignals(failed_jobs=5, scanned_logs=3, infra_logs=3))
        self.assertTrue(effort.startswith("low (score 0:"), effort)

    def test_timeouts_unclear_logs_and_large_changes_are_high(self):
        effort = estimate_effort(FailureSignals(failed_jobs=2, timed_out_jobs=1, distinct_failed_steps=3,
                                                scanned_logs=2, unclear_logs=2, infra_logs=0, changed_files=150,
                                                changed_areas=2))
        self.assertTrue(effort.startswith("high (score 6:"), effort)
        self.assertIn("1 timed-out job(s) without error output (+2)", effort)
        self.assertEqual(estimate_effort(FailureSignals())[:6], "medium")


if __name__ == "__main__":
    unittest.main()
