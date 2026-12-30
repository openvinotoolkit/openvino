# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess  # nosec B404 - test only: used for mocks and exception types
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from check_overall_status import latest_run_attempt, main, overall_status_failed, resolve_target


class OverallStatusTest(unittest.TestCase):
    @patch("check_overall_status.subprocess.run")
    def test_only_failed_overall_status_allows_investigation(self, run):
        for name, conclusion, expected in (
            ("ci/gha_overall_status", "failure", True),
            ("ci/gha_overall_status_windows", "failure", True),
            ("ci/gha_overall_status", "success", False),
            ("ci/gha_overall_status", "cancelled", False),
            ("ci/gha_overall_status", "skipped", False),
            ("ci/gha_overall_status", "timed_out", False),
            ("ci/gha_overall_status", None, False),
            ("Unrelated job", "failure", False),
            ("ci/gha_overall_status_extra / Test", "failure", False),
        ):
            with self.subTest(name=name, conclusion=conclusion):
                run.return_value.stdout = json.dumps([
                    {"jobs": [{"name": "Optional job", "conclusion": "failure"}]},
                    {"jobs": [{"name": name, "conclusion": conclusion}]},
                ])
                self.assertEqual(overall_status_failed("owner/repo", "123", "2"), expected)
        self.assertIn(
            "repos/owner/repo/actions/runs/123/attempts/2/jobs?filter=latest&per_page=100",
            run.call_args.args[0],
        )

    @patch("check_overall_status.subprocess.run")
    def test_missing_job_skips_and_api_errors_propagate(self, run):
        run.return_value.stdout = '[{"jobs": []}]'
        self.assertFalse(overall_status_failed("owner/repo", "123", ""))
        self.assertIn("repos/owner/repo/actions/runs/123/jobs?filter=latest&per_page=100", run.call_args.args[0])
        run.side_effect = subprocess.CalledProcessError(1, ["gh", "api"])
        with self.assertRaises(subprocess.CalledProcessError):
            overall_status_failed("owner/repo", "123", "")

    def test_manual_target_resolution(self):
        with patch.dict(os.environ, {"GITHUB_SERVER_URL": "https://github.com"}):
            for link, expected in (
                ("https://github.com/other/repo/actions/runs/456", ("other/repo", "456", "")),
                ("https://github.com/other/repo/actions/runs/456/attempts/2", ("other/repo", "456", "2")),
            ):
                with self.subTest(link=link):
                    self.assertEqual(resolve_target("owner/repo", "", link, ""), expected)
            for link in (
                "https://example.com/other/repo/actions/runs/456",
                "https://github.com/other/repo/issues/456",
            ):
                with self.subTest(link=link), self.assertRaises(SystemExit):
                    resolve_target("owner/repo", "", link, "")
        self.assertEqual(resolve_target("owner/repo", "123", "ignored", "2"), ("owner/repo", "123", "2"))
        with self.assertRaises(SystemExit):
            resolve_target("owner/repo", "../jobs", "", "")

    @patch("check_overall_status.subprocess.run")
    def test_latest_run_attempt_for_manual_target(self, run):
        run.return_value.stdout = "3\n"
        self.assertEqual(latest_run_attempt("owner/repo", "123"), "3")
        self.assertEqual(
            run.call_args.args[0],
            ["gh", "api", "repos/owner/repo/actions/runs/123", "--jq", ".run_attempt"],
        )

    @patch("check_overall_status.build_failure_summary", return_value=("Workflow: Linux", "low (score 0)"))
    @patch("check_overall_status.overall_status_failed", return_value=True)
    @patch("check_overall_status.latest_run_attempt", return_value="3")
    def test_gate_resolves_attempt_for_manual_run(self, latest_attempt, failed, summary):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            with patch.dict(os.environ, {
                "REPO": "owner/repo", "RUN_ID": "123", "LINK": "", "RUN_ATTEMPT": "",
                "GITHUB_OUTPUT": str(output),
            }):
                main()

            latest_attempt.assert_called_once_with("owner/repo", "123")
            failed.assert_called_once_with("owner/repo", "123", "3")
            summary.assert_called_once_with("owner/repo", "123", "3")
            self.assertIn("run_attempt=3\n", output.read_text(encoding="utf-8"))

    @patch("check_overall_status.build_failure_summary", return_value=("Workflow: Linux\nFailed jobs:", "low (score 0)"))
    @patch("check_overall_status.overall_status_failed")
    def test_gate_output_and_no_target(self, failed, summary):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            with patch.dict(os.environ, {
                "REPO": "owner/repo", "RUN_ID": "123", "LINK": "", "RUN_ATTEMPT": "2",
                "GITHUB_OUTPUT": str(output),
            }):
                for result, text, effort in ((True, "Workflow: Linux\nFailed jobs:", "low (score 0)"), (False, "", "")):
                    failed.return_value = result
                    output.write_text("", encoding="utf-8")
                    main()
                    lines = output.read_text(encoding="utf-8").splitlines()
                    self.assertEqual(lines[0], f"should_investigate={str(result).lower()}")
                    self.assertEqual(lines[1:4], [
                        "repository=owner/repo",
                        "run_id=123",
                        "run_attempt=2",
                    ])
                    delimiter = lines[4].removeprefix("failure_summary<<")
                    self.assertEqual(lines[-2], delimiter)
                    self.assertEqual("\n".join(lines[5:-2]), text)
                    self.assertEqual(lines[-1], f"needed_effort={effort}")
                summary.assert_called_once_with("owner/repo", "123", "2")

                summary.side_effect = RuntimeError("API down")
                failed.return_value = True
                output.write_text("", encoding="utf-8")
                main()
                written = output.read_text(encoding="utf-8")
                self.assertIn("should_investigate=true\n", written)
                self.assertIn("Failure snapshot unavailable (RuntimeError)", written)
                self.assertIn("needed_effort=medium (failure snapshot unavailable)\n", written)

                failed.reset_mock()
                output.write_text("", encoding="utf-8")
                with patch.dict(os.environ, {"RUN_ID": ""}):
                    main()
                failed.assert_not_called()
                self.assertTrue(output.read_text(encoding="utf-8").startswith("should_investigate=false\n"))

if __name__ == "__main__":
    unittest.main()
