#!/usr/bin/env python3
"""Freeze the re-stratified 50-task test set (suites/testset_v2) from suites/testset."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
TASK_COUNT = 50
EXPECTED_TIER_COUNTS = {
    "Easy": 27,
    "Medium": 10,
    "Hard": 13,
}
SELECTION = (
    "Exact 50 tasks from suites/testset/manifest.json re-stratified by clean Rust "
    "source LOC and source file count: "
    "27 Easy (<=1 file and <=15 clean LOC), 10 Medium (remaining), "
    "and 13 Hard (>=3 files or >80 clean LOC)"
)


def _load_difficulty():
    path = HERE.parent / "common/difficulty.py"
    spec = importlib.util.spec_from_file_location("suite_difficulty", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def select_tasks(testset_tasks: list[dict[str, Any]], rows_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach deterministic Easy/Medium/Hard metadata to the 50 testset tasks."""
    if len(testset_tasks) != TASK_COUNT:
        raise ValueError(f"Expected {TASK_COUNT} source tasks, found {len(testset_tasks)}")

    difficulty = _load_difficulty()
    seen_ids: set[str] = set()
    seen_images: set[str] = set()
    enriched: list[dict[str, Any]] = []

    for task in testset_tasks:
        iid = task["instance_id"]
        if iid in seen_ids:
            raise ValueError(f"{iid}: duplicate task in source testset")
        if iid not in rows_by_id:
            raise ValueError(f"{iid}: missing from rustbench-all.jsonl")
        row = rows_by_id[iid]
        if row["base_commit"] != task["base_commit"]:
            raise ValueError(f"{iid}: base_commit differs from rustbench-all.jsonl")
        seen_ids.add(iid)
        seen_images.add(task["image"])

        entry = dict(task)
        entry["difficulty"] = difficulty.classify_task(row)
        enriched.append(entry)

    if len(seen_ids) != TASK_COUNT or len(seen_images) != TASK_COUNT:
        raise ValueError(f"Selection must contain {TASK_COUNT} distinct task IDs and images")

    tier_counts = dict(Counter(t["difficulty"]["tier"] for t in enriched))
    if tier_counts != EXPECTED_TIER_COUNTS:
        raise ValueError(f"Expected tier counts {EXPECTED_TIER_COUNTS}, got {tier_counts}")

    return sorted(enriched, key=lambda item: item["instance_id"])


def build_manifest(
    testset_manifest: dict[str, Any],
    rows_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build the full testset_v2 manifest dict from the legacy testset manifest and dataset."""
    tasks = select_tasks(testset_manifest["tasks"], rows_by_id)
    difficulty = _load_difficulty()
    tier_counts = {
        tier: sum(1 for t in tasks if t["difficulty"]["tier"] == tier)
        for tier in difficulty.TIER_ORDER
    }
    legacy_counts = dict(Counter(t["size"] for t in tasks))
    return {
        "version": 2,
        "source_testset_task_count": len(testset_manifest["tasks"]),
        "selection": SELECTION,
        "difficulty_scheme": {
            "name": "two_metric_v2",
            "tiers": {
                "Easy": "rs_src_files <= 1 and clean_code_lines <= 15",
                "Medium": "otherwise",
                "Hard": "rs_src_files >= 3 or clean_code_lines > 80",
            },
            "metrics": ["clean_code_lines", "rs_src_files"],
        },
        "tier_counts": tier_counts,
        "legacy_size_counts": legacy_counts,
        "tasks": tasks,
    }


def main() -> None:
    output = HERE / "manifest.json"
    if output.exists():
        raise FileExistsError(
            f"{output} already exists; refusing to overwrite the frozen testset_v2 manifest"
        )
    testset_path = ROOT / "suites/testset/manifest.json"
    dataset_path = ROOT / "data/rustbench-all.jsonl"

    rows_by_id = {
        row["instance_id"]: row
        for row in (
            json.loads(line)
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    testset_manifest = json.loads(testset_path.read_text(encoding="utf-8"))
    manifest = build_manifest(testset_manifest, rows_by_id)
    manifest["dataset_sha256"] = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    manifest["source_testset_sha256"] = hashlib.sha256(testset_path.read_bytes()).hexdigest()
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Frozen {len(manifest['tasks'])} tasks in {output} "
        f"(tiers={manifest['tier_counts']})"
    )


if __name__ == "__main__":
    main()
