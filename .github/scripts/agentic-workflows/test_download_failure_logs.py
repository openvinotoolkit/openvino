# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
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
            {
                "id": 10, "name": "Failed job", "conclusion": "failure",
                "failed_steps": ["Build"],
                "steps": [{
                    "name": "Build", "number": None, "conclusion": "failure",
                    "started_at": None, "completed_at": None,
                }],
            },
        )

    def test_preserves_step_provenance_for_api_and_pygithub_jobs(self):
        started = datetime(2026, 12, 1, tzinfo=timezone.utc)
        finished = datetime(2026, 12, 1, 0, 1, tzinfo=timezone.utc)
        steps = [
            {"name": "Setup", "number": 1, "conclusion": "success",
             "started_at": started.isoformat(), "completed_at": finished.isoformat()},
            {"name": "Test", "number": 2, "conclusion": "failure",
             "started_at": finished.isoformat(), "completed_at": None},
        ]
        raw = {"id": 10, "name": "Test job", "conclusion": "failure", "steps": steps}
        objects = SimpleNamespace(
            id=10, name="Test job", conclusion="failure",
            steps=[
                SimpleNamespace(name="Setup", number=1, conclusion="success",
                                started_at=started, completed_at=finished),
                SimpleNamespace(name="Test", number=2, conclusion="failure",
                                started_at=finished, completed_at=None),
            ],
        )
        self.assertEqual(job_records([raw]), job_records([objects]))
        self.assertEqual(job_records([raw])[0]["steps"], steps)
        self.assertEqual(job_records([raw])[0]["failed_steps"], ["Test"])
        self.assertEqual(job_records([{"id": 11, "name": "Cancelled", "conclusion": "cancelled"}])[0]["steps"], [])

    def test_rejects_non_numeric_attempt(self):
        with self.assertRaises(SystemExit):
            problem_jobs_for_attempt("owner/repo", "123", "latest")


if __name__ == "__main__":
    unittest.main()
