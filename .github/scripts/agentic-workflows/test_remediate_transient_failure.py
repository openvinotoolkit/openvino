# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess  # nosec B404 - test only: used for mocks and exception types
import tempfile
import unittest
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from remediate_transient_failure import main, readd_to_queue


class ReaddSafetyTest(unittest.TestCase):
    def setUp(self):
        self.head_sha = "a" * 40
        self.run = SimpleNamespace(
            head_sha="b" * 40,
            created_at=datetime(2026, 12, 1, 8, tzinfo=timezone.utc),
            html_url="https://github.com/owner/repo/actions/runs/123",
        )
        self.event = {
            "__typename": "RemovedFromMergeQueueEvent",
            "reason": "failed_checks",
            "createdAt": "2026-12-01T08:30:00Z",
            "beforeCommit": {"oid": self.run.head_sha},
        }
        self.data = {
            "data": {"repository": {"pullRequest": {
                "headRefOid": self.head_sha,
                "timelineItems": {"nodes": [self.event]},
            }}},
        }
        self.gh = Mock()
        self.gh.requester.requestJsonAndCheck.return_value = ({}, self.data)
        self.pull = self.gh.get_repo.return_value.get_pull.return_value
        self.pull.number = 42
        self.pull.merged = False
        self.pull.state = "open"
        self.pull.draft = False
        self.pull.get_issue_comments.return_value = []
        self.client_patch = patch("remediate_transient_failure.github_client", return_value=self.gh)
        self.command_patch = patch("remediate_transient_failure.subprocess.run")
        self.client_patch.start()
        self.command = self.command_patch.start()
        self.command.return_value.returncode = 0
        self.addCleanup(self.client_patch.stop)
        self.addCleanup(self.command_patch.stop)

    def readd(self):
        readd_to_queue("42", "owner/repo", "network timeout", "queue-token", self.run, self.head_sha)

    def assert_skipped(self):
        self.readd()
        self.command.assert_not_called()
        self.pull.create_issue_comment.assert_not_called()

    def test_unchanged_pr_removed_by_failed_checks_is_readded_with_original_head(self):
        with tempfile.TemporaryDirectory() as directory:
            github_env = Path(directory) / "env"
            with patch.dict(os.environ, {"GITHUB_ENV": str(github_env)}):
                self.readd()
            self.assertEqual(github_env.read_text(encoding="utf-8"), "READDED_TO_MQ=true\n")
        self.assertEqual(self.command.call_args.args[0], [
            "gh", "pr", "merge", "42", "--repo", "owner/repo", "--squash",
            "--match-head-commit", self.head_sha,
        ])
        self.assertEqual(self.command.call_args.kwargs["env"]["GH_TOKEN"], "queue-token")
        self.pull.create_issue_comment.assert_called_once()

    def test_push_since_investigation_skips_readd(self):
        self.data["data"]["repository"]["pullRequest"]["headRefOid"] = "c" * 40
        self.assert_skipped()

    def test_manual_unknown_and_newer_queue_events_skip_readd(self):
        for event_type, reason in (
            ("RemovedFromMergeQueueEvent", "manual"),
            ("RemovedFromMergeQueueEvent", None),
            ("RemovedFromMergeQueueEvent", "unknown_reason"),
            ("AddedToMergeQueueEvent", None),
        ):
            with self.subTest(event_type=event_type, reason=reason):
                self.event.update(__typename=event_type, reason=reason)
                self.assert_skipped()

    def test_failed_checks_for_another_merge_group_skip_readd(self):
        self.event["beforeCommit"]["oid"] = "c" * 40
        self.assert_skipped()

    def test_removal_before_analysed_run_skips_readd(self):
        self.event["createdAt"] = "2026-12-01T07:59:59Z"
        self.assert_skipped()

    def test_missing_evidence_skips_readd(self):
        for missing in ("headRefOid", "timelineItems", "beforeCommit", "createdAt"):
            with self.subTest(missing=missing):
                data = deepcopy(self.data)
                pull = data["data"]["repository"]["pullRequest"]
                if missing in pull:
                    del pull[missing]
                else:
                    del pull["timelineItems"]["nodes"][0][missing]
                self.gh.requester.requestJsonAndCheck.return_value = ({}, data)
                self.assert_skipped()
        self.gh.requester.requestJsonAndCheck.return_value = ({}, {"data": {"repository": None}})
        self.assert_skipped()

    def test_api_errors_fail_without_enqueue(self):
        self.gh.requester.requestJsonAndCheck.return_value = ({}, {"errors": [{"message": "forbidden"}]})
        with self.assertRaisesRegex(SystemExit, "Cannot verify merge-queue removal"):
            self.readd()
        self.gh.requester.requestJsonAndCheck.side_effect = OSError("API unavailable")
        with self.assertRaisesRegex(OSError, "API unavailable"):
            self.readd()
        self.command.assert_not_called()
        self.pull.create_issue_comment.assert_not_called()

    def test_push_during_enqueue_fails_without_success_comment(self):
        self.command.return_value = subprocess.CompletedProcess([], 1, stderr="head commit changed")
        with self.assertRaisesRegex(SystemExit, "head commit changed"):
            self.readd()
        self.assertEqual(self.command.call_args.args[0][-2:], ["--match-head-commit", self.head_sha])
        self.pull.create_issue_comment.assert_not_called()

    @patch("remediate_transient_failure.read_agent_item")
    def test_missing_or_invalid_investigation_head_is_rejected(self, read_item):
        for head_sha in ("", "short", "b" * 39):
            with self.subTest(head_sha=head_sha):
                read_item.return_value = {"run_id": "123", "repository": "owner/repo", "head_sha": head_sha}
                with self.assertRaisesRegex(SystemExit, "head_sha must be"):
                    main()
        self.command.assert_not_called()


if __name__ == "__main__":
    unittest.main()
