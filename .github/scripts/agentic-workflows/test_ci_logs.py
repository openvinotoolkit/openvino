# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import subprocess  # nosec B404 - test only: used for mocks and exception types
import unittest
from unittest.mock import patch

from ci_logs import fetch_job_log, find_hints


class FindHintsTest(unittest.TestCase):
    def test_hints_are_cleaned_numbered_and_bounded(self):
        lines = [
            "2026-01-01T00:00:00.1Z \x1b[31m##[error]Process completed with exit code 1.\x1b[0m\n",
            "/usr/include/exception.hpp\n",
            "all good\n",
            "TEST FAILURE in suite\n",
            "panic: runtime error\n",
            "exit status 2\n",
        ]
        self.assertEqual(find_hints(lines, 10), [
            (1, "##[error]Process completed with exit code 1."),
            (4, "TEST FAILURE in suite"),
            (5, "panic: runtime error"),
            (6, "exit status 2"),
        ])
        self.assertEqual(len(find_hints(lines, 2)), 2)

    def test_build_configuration_noise_is_not_a_hint(self):
        noise = [
            "Entering 'thirdparty/CMock/vendor/c_exception'\n",
            "-- Performing Test HAVE_AVX2 - Failed\n",
            "--     CMAKE_COMPILE_WARNING_AS_ERROR = OFF\n",
            "--   ONNX_DISABLE_EXCEPTIONS           : OFF\n",
            "wget --read-timeout=20 --timeout=15 https://example.com\n",
            "  installed, some tests will fail due\n",
        ]
        self.assertEqual(find_hints(noise, 10), [])
        self.assertEqual(len(find_hints(["ValueError: bad\n", "Operation timed out\n"], 10)), 2)


class FetchJobLogTest(unittest.TestCase):
    @patch("ci_logs.subprocess.run")
    def test_log_text_or_none_on_failure(self, run):
        run.return_value.stdout = b"line\xff\n"
        self.assertEqual(fetch_job_log("owner/repo", 7, 5), "line\ufffd\n")
        self.assertIn("repos/owner/repo/actions/jobs/7/logs", run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs["timeout"], 5)
        for error in (subprocess.TimeoutExpired("gh", 5), subprocess.CalledProcessError(1, "gh"), OSError()):
            run.side_effect = error
            self.assertIsNone(fetch_job_log("owner/repo", 7, 5))


if __name__ == "__main__":
    unittest.main()
