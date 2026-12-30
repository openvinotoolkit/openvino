# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import unittest
from unittest.mock import patch

from download_failure_logs import job_records, problem_jobs_for_attempt


class ProblemJobsForAttemptTest(unittest.TestCase):
    @patch("download_failure_logs.subprocess.run")
    def test_requests_the_selected_attempt_and_filters_problem_jobs(self, run):
        run.return_value.stdout = json.dumps([
            {
                "jobs": [
                    {
                        "id": 10,
                        "name": "Failed job",
                        "conclusion": "failure",
                        "steps": [{"name": "Build", "conclusion": "failure"}],
                    },
                    {"id": 11, "name": "Passing job", "conclusion": "success", "steps": []},
                ],
            },
            {
                "jobs": [
                    {"id": 12, "name": "Timed out job", "conclusion": "timed_out", "steps": []},
                ],
            },
        ])

        jobs = problem_jobs_for_attempt("owner/repo", "123", "2")

        self.assertEqual([job["id"] for job in jobs], [10, 12])
        self.assertIn(
            "repos/owner/repo/actions/runs/123/attempts/2/jobs?filter=latest&per_page=100",
            run.call_args.args[0],
        )
        self.assertEqual(
            job_records(jobs)[0],
            {"id": 10, "name": "Failed job", "failed_steps": ["Build"]},
        )

    def test_rejects_non_numeric_attempt(self):
        with self.assertRaises(SystemExit):
            problem_jobs_for_attempt("owner/repo", "123", "latest")


if __name__ == "__main__":
    unittest.main()
