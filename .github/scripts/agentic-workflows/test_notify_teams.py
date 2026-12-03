# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from notify_teams import build_statistics, main, persist_statistics, resolve_store

REPOSITORY = Path(__file__).resolve().parents[3]
SOURCES = {
    "merge_queue": ("mq", "ci-doctor-mq-statistics", "ci-doctor-mq-investigations"),
    "post_commit": ("post-commit", "ci-doctor-post-commit-statistics", "ci-doctor-post-commit-investigations"),
}


def pattern_record(source: str, **overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "schema_version": "1.0",
        "signature": "connection reset|Network",
        "signature_hash": "abcdef0123456789",
        "title": "Connection reset",
        "category": "Network",
        "count": 7,
        "first_seen": "2026-12-01T00:00:00Z",
        "last_seen": "2026-12-02T00:00:00Z",
        "recent_run_urls": ["https://github.com/owner/repo/actions/runs/123"],
        "recent_timestamps": ["2026-12-02T00:00:00Z"],
    }
    if source == "merge_queue":
        record.update({"affected_prs": [], "rerun_search_string": None})
    else:
        record["affected_commits"] = []
    record.update(overrides)
    return record


def write_store(store: Path, source: str, records: list[dict[str, object]]) -> None:
    (store / "patterns").mkdir(parents=True)
    (store / "investigations").mkdir()
    (store / "investigations" / "index.json").write_text('{"entries": []}')
    for number, record in enumerate(records):
        (store / "patterns" / f"{number}.json").write_text(json.dumps(record))


def schema_path(source: str) -> Path:
    slug = SOURCES[source][0]
    return REPOSITORY / ".github" / f"ci-doctor-{slug}" / "schemas" / "pattern.schema.json"


class StatisticsTest(unittest.TestCase):
    @patch("notify_teams.post_adaptive_card")
    @patch("notify_teams.read_agent_item")
    def test_notification_handles_single_artifact_root_and_named_directory(self, read_item, post_card):
        for source, (_, artifact, store_name) in SOURCES.items():
            for layout in ("root", "named"):
                with self.subTest(source=source, layout=layout), tempfile.TemporaryDirectory() as directory:
                    artifact_root = Path(directory)
                    store = artifact_root if layout == "root" else artifact_root / store_name
                    write_store(store, source, [pattern_record(source)])
                    read_item.return_value = {
                        "source": source, "title": "Connection reset", "occurrence_count": "7",
                    }
                    with patch.dict(os.environ, {
                        "RUNNER_TEMP": directory,
                        "CI_DOCTOR_ARTIFACTS": directory,
                        "GITHUB_WORKSPACE": str(REPOSITORY),
                        "TEAMS_WEBHOOK_URL": "https://example.invalid/webhook",
                        "GITHUB_OUTPUT": str(artifact_root / "output"),
                    }):
                        main()
                    statistics = json.loads((artifact_root / artifact / f"{artifact}.json").read_text())
                    self.assertEqual(statistics["patterns"][0]["count"], 7)
                    self.assertIn(f"artifact_name={artifact}", (artifact_root / "output").read_text())
                    self.assertEqual(post_card.call_args.args[0], "https://example.invalid/webhook")

    def test_resolves_single_artifact_directly_under_download_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            direct_store = root / "direct"
            write_store(direct_store, "merge_queue", [pattern_record("merge_queue")])
            self.assertEqual(resolve_store(direct_store, SOURCES["merge_queue"][2]), direct_store)
            self.assertEqual(resolve_store(root, "direct"), direct_store)

    def test_complete_database_larger_than_tool_limit_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "store"
            records = [
                pattern_record(
                    "merge_queue",
                    signature=f"error-{number}" + "x" * 300,
                    signature_hash=f"{number:016x}",
                    title=f"Failure | {number}\nnext line",
                    count=number + 1,
                    recent_run_urls=[f"https://github.com/owner/repo/actions/runs/{number}"],
                )
                for number in range(45)
            ]
            write_store(store, "merge_queue", records)
            with patch.dict(os.environ, {"RUNNER_TEMP": str(root)}):
                output = Path(persist_statistics(store, "ci-doctor-mq-statistics", schema_path("merge_queue")))
            database = output / "ci-doctor-mq-statistics.json"
            self.assertGreater(database.stat().st_size, 10240)
            statistics = json.loads(database.read_text())
            self.assertEqual(statistics["total_patterns"], 45)
            self.assertEqual(statistics["total_investigations"], 0)
            self.assertEqual([pattern["count"] for pattern in statistics["patterns"]], list(range(45, 0, -1)))
            markdown = (output / "ci-doctor-mq-statistics.md").read_text()
            self.assertIn("Failure \\| 44 next line", markdown)
            self.assertEqual(len([line for line in markdown.splitlines() if line.startswith("| Failure")]), 20)

    def test_schema_version_is_added_only_for_legacy_records(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            legacy = pattern_record("merge_queue")
            del legacy["schema_version"]
            write_store(store, "merge_queue", [legacy])
            statistics = build_statistics(store, schema_path("merge_queue"))
            self.assertEqual(statistics["total_patterns"], 1)

    def test_schema_invalid_records_fail_explicitly(self):
        for source, overrides in (
            ("merge_queue", {"count": -1}),
            ("merge_queue", {"last_seen": "yesterday"}),
            ("merge_queue", {"unexpected": True}),
            ("post_commit", {"count": -1}),
            ("post_commit", {"last_seen": "yesterday"}),
        ):
            with self.subTest(source=source, overrides=overrides), tempfile.TemporaryDirectory() as directory:
                store = Path(directory)
                write_store(store, source, [pattern_record(source, **overrides)])
                with self.assertRaisesRegex(ValueError, "Invalid pattern record"):
                    build_statistics(store, schema_path(source))

    def test_equal_counts_sort_by_timestamp_instant(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            records = [
                pattern_record("merge_queue", signature_hash="0000000000000001", title="Older", count=1,
                               last_seen="2026-12-02T00:00:00Z"),
                pattern_record("merge_queue", signature_hash="0000000000000002", title="Newer", count=1,
                               last_seen="2026-12-02T00:00:00.020Z"),
            ]
            write_store(store, "merge_queue", records)
            statistics = build_statistics(store, schema_path("merge_queue"))
            self.assertEqual([record["title"] for record in statistics["patterns"]], ["Newer", "Older"])

    def test_equal_counts_sort_rfc3339_timestamps_with_lowercase_and_offsets(self):
        timestamps = [
            "2026-12-02T00:00:00Z",
            "2026-12-02t00:00:00.020z",
            "2026-12-02T01:00:00.010+01:00",
            "2026-12-02T00:00:00.015z",
            "2026-12-01t23:59:59Z",
        ]
        for source in SOURCES:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                store = Path(directory)
                records = [
                    pattern_record(source, title=str(number), last_seen=timestamp)
                    for number, timestamp in enumerate(timestamps)
                ]
                write_store(store, source, records)
                statistics = build_statistics(store, schema_path(source))
                self.assertEqual(
                    [record["last_seen"] for record in statistics["patterns"]],
                    [timestamps[index] for index in (1, 3, 2, 0, 4)],
                )

    def test_missing_empty_or_corrupt_store_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            with self.assertRaisesRegex(ValueError, "Missing CI Doctor"):
                build_statistics(store, schema_path("merge_queue"))
            (store / "patterns").mkdir()
            (store / "investigations").mkdir()
            with self.assertRaisesRegex(ValueError, "No CI Doctor pattern"):
                build_statistics(store, schema_path("merge_queue"))
            (store / "patterns" / "broken.json").write_text("{")
            with self.assertRaises(json.JSONDecodeError):
                build_statistics(store, schema_path("merge_queue"))


if __name__ == "__main__":
    unittest.main()
