# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from notify_teams import build_statistics, main, persist_statistics


class StatisticsTest(unittest.TestCase):
    @patch("notify_teams.post_adaptive_card")
    @patch("notify_teams.read_agent_item")
    def test_notification_builds_statistics_from_the_matching_source_artifact(self, read_item, post_card):
        for source, slug in (("merge_queue", "mq"), ("post_commit", "post-commit")):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                store = root / f"ci-doctor-{slug}-investigations"
                (store / "patterns").mkdir(parents=True)
                (store / "investigations").mkdir()
                (store / "patterns" / "current.json").write_text(json.dumps({
                    "signature": "connection reset|Network", "title": "Connection reset", "category": "Network",
                    "count": 7, "first_seen": "2026-12-01T00:00:00Z", "last_seen": "2026-12-02T00:00:00Z",
                    "recent_run_urls": [],
                }))
                read_item.return_value = {"source": source, "title": "Connection reset", "occurrence_count": "7"}
                with patch.dict(os.environ, {
                    "RUNNER_TEMP": directory, "CI_DOCTOR_ARTIFACTS": directory,
                    "TEAMS_WEBHOOK_URL": "https://example.invalid/webhook", "GITHUB_OUTPUT": str(root / "output"),
                }):
                    main()
                artifact = f"ci-doctor-{slug}-statistics"
                statistics = json.loads((root / artifact / f"{artifact}.json").read_text())
                self.assertEqual(statistics["patterns"][0]["count"], 7)
                self.assertIn(f"artifact_name={artifact}", (root / "output").read_text())
                self.assertEqual(post_card.call_args.args[0], "https://example.invalid/webhook")

    def test_complete_database_larger_than_tool_limit_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "store"
            (store / "patterns").mkdir(parents=True)
            (store / "investigations").mkdir()
            (store / "investigations" / "index.json").write_text('{"entries": []}')
            (store / "investigations" / "current.json").write_text("{}")
            for number in range(45):
                record = {
                    "signature": f"error-{number}" + "x" * 300,
                    "title": f"Failure | {number}\nnext line",
                    "category": "Network",
                    "count": number + 1,
                    "first_seen": "2026-12-01T00:00:00Z",
                    "last_seen": "2026-12-02T00:00:00Z",
                    "recent_run_urls": [f"https://github.com/owner/repo/actions/runs/{number}"],
                }
                (store / "patterns" / f"{number}.json").write_text(json.dumps(record))
            with patch.dict(os.environ, {"RUNNER_TEMP": str(root)}):
                output = Path(persist_statistics(store, "ci-doctor-mq-statistics"))
            database = output / "ci-doctor-mq-statistics.json"
            self.assertGreater(database.stat().st_size, 10240)
            statistics = json.loads(database.read_text())
            self.assertEqual(statistics["total_patterns"], 45)
            self.assertEqual(statistics["total_investigations"], 1)
            self.assertEqual([pattern["count"] for pattern in statistics["patterns"]], list(range(45, 0, -1)))
            markdown = (output / "ci-doctor-mq-statistics.md").read_text()
            self.assertIn("Failure \\| 44 next line", markdown)
            self.assertEqual(len([line for line in markdown.splitlines() if line.startswith("| Failure")]), 20)

    def test_missing_empty_or_corrupt_store_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            with self.assertRaisesRegex(ValueError, "Missing CI Doctor"):
                build_statistics(store)
            (store / "patterns").mkdir()
            (store / "investigations").mkdir()
            with self.assertRaisesRegex(ValueError, "No CI Doctor pattern"):
                build_statistics(store)
            (store / "patterns" / "broken.json").write_text("{")
            with self.assertRaises(json.JSONDecodeError):
                build_statistics(store)


if __name__ == "__main__":
    unittest.main()
