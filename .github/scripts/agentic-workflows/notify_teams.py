# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Send a CI failure investigation summary to Microsoft Teams.

Used by the `notify-teams` custom safe-output job of the CI Doctor MQ workflow
(.github/workflows/shared/agentic-workflows/notify-teams.md). Reads the agent
output referenced by GH_AW_AGENT_OUTPUT, persists the statistics database as a
workflow artifact, and posts an Adaptive Card to TEAMS_WEBHOOK_URL.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from common import post_adaptive_card, read_agent_item, require_env

# Per-source presentation: badge shown in the card title and the base name used
# for the uploaded statistics artifact. Defaults to merge queue for backward
# compatibility when the agent omits the `source` field.
SOURCE_META: dict[str, dict[str, str]] = {
    "merge_queue": {
        "badge": "MQ",
        "label": "Merge Queue",
        "artifact": "ci-doctor-mq-statistics",
        "store": "ci-doctor-mq-investigations",
        "schema": ".github/ci-doctor-mq/schemas/pattern.schema.json",
    },
    "post_commit": {
        "badge": "PC",
        "label": "Post-Commit",
        "artifact": "ci-doctor-post-commit-statistics",
        "store": "ci-doctor-post-commit-investigations",
        "schema": ".github/ci-doctor-post-commit/schemas/pattern.schema.json",
    },
}


def resolve_source(item: dict[str, Any]) -> dict[str, str]:
    """Map the agent-supplied `source` field to its presentation metadata."""
    raw = (item.get("source") or "merge_queue").strip().lower().replace("-", "_").replace(" ", "_")
    return SOURCE_META.get(raw, SOURCE_META["merge_queue"])


def resolve_store(artifact_root: Path, store_name: str) -> Path:
    """Resolve either a named artifact directory or download-artifact's single-match root layout."""
    named_store = artifact_root / store_name
    if named_store.is_dir():
        return named_store
    if (artifact_root / "patterns").is_dir() and (artifact_root / "investigations").is_dir():
        return artifact_root
    raise ValueError(
        f"Missing CI Doctor knowledge-base artifact {store_name} under {artifact_root}"
    )


def build_statistics(store: Path, schema_path: Path) -> dict[str, Any]:
    """Build the complete statistics database from the uploaded pattern records."""
    patterns_dir = store / "patterns"
    investigations_dir = store / "investigations"
    if not patterns_dir.is_dir() or not investigations_dir.is_dir():
        raise ValueError(f"Missing CI Doctor knowledge-base directories in {store}")
    with schema_path.open(encoding="utf-8") as handle:
        schema = json.load(handle)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    fields = ("signature", "title", "category", "count", "first_seen", "last_seen", "recent_run_urls")
    patterns = []
    for path in sorted(patterns_dir.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            record = json.load(handle)
        if "schema_version" not in record:
            record["schema_version"] = "1.0"
        errors = sorted(validator.iter_errors(record), key=lambda error: list(error.absolute_path))
        if errors:
            raise ValueError(f"Invalid pattern record {path}: {errors[0].message}")
        patterns.append({field: record[field] for field in fields})
    if not patterns:
        raise ValueError(f"No CI Doctor pattern records found in {patterns_dir}")

    def timestamp(value: str) -> datetime:
        return datetime.fromisoformat(value.upper().replace("Z", "+00:00"))

    patterns.sort(key=lambda pattern: (pattern["count"], timestamp(pattern["last_seen"])), reverse=True)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_patterns": len(patterns),
        "total_investigations": sum(path.name != "index.json" for path in investigations_dir.glob("*.json")),
        "patterns": patterns,
    }


def persist_statistics(store: Path, artifact_base: str, schema_path: Path) -> str:
    """Persist the statistics database as workflow-artifact files; return its dir."""
    statistics = build_statistics(store, schema_path)
    stats_dir = os.path.join(os.environ.get("RUNNER_TEMP", "/tmp"), f"{artifact_base}")
    os.makedirs(stats_dir, exist_ok=True)

    stats_json_path = os.path.join(stats_dir, f"{artifact_base}.json")
    with open(stats_json_path, "w", encoding="utf-8") as handle:
        json.dump(statistics, handle, indent=2)
    print(f"Wrote complete statistics JSON ({os.path.getsize(stats_json_path)} bytes)")

    def cell(value: str) -> str:
        return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    with open(os.path.join(stats_dir, f"{artifact_base}.md"), "w", encoding="utf-8") as handle:
        handle.write(f"# CI Doctor statistics\n\nPatterns: {statistics['total_patterns']}\n\n")
        handle.write(f"Retained investigations: {statistics['total_investigations']}\n\n")
        handle.write("| Pattern | Category | Count | First seen | Last seen |\n")
        handle.write("| --- | --- | --- | --- | --- |\n")
        for pattern in statistics["patterns"][:20]:
            handle.write(
                f"| {cell(pattern['title'])} | {cell(pattern['category'])} | {pattern['count']} "
                f"| {cell(pattern['first_seen'])} | {cell(pattern['last_seen'])} |\n"
            )
    return stats_dir


def record_step_output(name: str, value: str) -> None:
    """Append ``name=value`` to the GitHub Actions step output file, when set."""
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as handle:
            handle.write(f"{name}={value}\n")


def build_facts(item: dict[str, Any], source: dict[str, str]) -> list[dict[str, str]]:
    """Build the Adaptive Card FactSet, including only populated fields."""
    facts: list[dict[str, str]] = [{"title": "Source", "value": source["label"]}]
    failed_workflow = item.get("failed_workflow") or ""
    pipeline_url = item.get("pipeline_url") or ""
    pr_number = item.get("pr_number") or ""
    pr_url = item.get("pr_url") or ""
    author = item.get("author") or ""
    occurrences = item.get("occurrence_count") or ""
    db_entries = item.get("db_entries") or ""

    if failed_workflow:
        facts.append({"title": "Workflow", "value": failed_workflow})
    if pipeline_url:
        facts.append({"title": "Pipeline", "value": f"[Open run]({pipeline_url})"})
    if pr_number:
        pr_value = f"[#{pr_number}]({pr_url})" if pr_url else f"#{pr_number}"
        facts.append({"title": "PR", "value": pr_value})
    if author:
        facts.append({"title": "Author", "value": f"@{author}"})
    if occurrences:
        facts.append({"title": "Occurrences", "value": f"{occurrences}\u00d7"})
    if db_entries:
        facts.append({"title": "DB entries", "value": db_entries})
    return facts


def build_body(item: dict[str, Any], facts: list[dict[str, str]], source: dict[str, str]) -> list[dict[str, Any]]:
    """Build the Adaptive Card body blocks for the investigation notification."""
    title = item.get("title") or ""
    description = item.get("description") or ""

    # The pattern database is intentionally NOT rendered in the card; it is
    # uploaded as the statistics workflow artifact instead (see persist_statistics).
    body: list[dict[str, Any]] = [
        {"type": "TextBlock", "text": f"\U0001f534 [{source['badge']}] {title}", "weight": "Bolder", "size": "Medium", "color": "Attention", "wrap": True},
        {"type": "FactSet", "facts": facts},
        {"type": "TextBlock", "text": description, "wrap": True, "spacing": "Medium"},
    ]
    return body


def main() -> None:
    webhook_url = require_env("TEAMS_WEBHOOK_URL", "TEAMS_WEBHOOK_URL secret is not configured")
    item = read_agent_item("notify_teams")
    source = resolve_source(item)

    # Persist the full statistics database as a workflow artifact for offline review.
    artifact_root = Path(require_env("CI_DOCTOR_ARTIFACTS"))
    store = resolve_store(artifact_root, source["store"])
    schema_path = Path(require_env("GITHUB_WORKSPACE")) / source["schema"]
    stats_dir = persist_statistics(store, source["artifact"], schema_path)
    record_step_output("stats_dir", stats_dir)
    record_step_output("artifact_name", source["artifact"])

    facts = build_facts(item, source)
    body = build_body(item, facts, source)
    post_adaptive_card(webhook_url, body)


if __name__ == "__main__":
    main()
