#!/usr/bin/env python3
"""Deterministic two-metric task difficulty classification and run re-aggregation."""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

TIER_ORDER = ("Easy", "Medium", "Hard")

_NON_SRC_DIRS = frozenset({"tests", "test", "benches", "examples"})


def _is_test_or_example_rs(path: str) -> bool:
    parts = PurePosixPath(path).parts
    if any(p in _NON_SRC_DIRS for p in parts[:-1]):
        return True
    name = parts[-1] if parts else path
    return name.endswith("_test.rs") or name.endswith("tests.rs")


def _is_comment_or_blank(line: str) -> bool:
    stripped = line.strip()
    return (
        not stripped
        or stripped.startswith("//")
        or stripped.startswith("/*")
        or stripped.startswith("*")
    )


def parse_patch_metrics(patch: str) -> dict[str, Any]:
    """Parse a unified diff, deduplicate per-file segments, and separate source vs noise."""
    file_data: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: {"added": [], "removed": []}
    )
    cur_file: str | None = None
    in_hunk = False
    raw_changed_lines = 0

    for line in (patch or "").splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"^diff --git (?:a/(.+?)|/dev/null) b/(.+)$", line)
            cur_file = m.group(2) if m else line[len("diff --git ") :]
            in_hunk = False
        elif line.startswith("@@ "):
            in_hunk = True
        elif in_hunk and cur_file is not None:
            if line.startswith("+"):
                raw_changed_lines += 1
                file_data[cur_file]["added"].append(line[1:])
            elif line.startswith("-"):
                raw_changed_lines += 1
                file_data[cur_file]["removed"].append(line[1:])

    rs_src_files: list[str] = []
    clean_code_lines = 0
    comment_blank_lines = 0
    non_rs_lines = 0
    test_example_lines = 0

    for fname, fd in file_data.items():
        lines = fd["added"] + fd["removed"]
        n_lines = len(lines)
        if not fname.endswith(".rs"):
            non_rs_lines += n_lines
            continue
        if _is_test_or_example_rs(fname):
            test_example_lines += n_lines
            continue

        rs_src_files.append(fname)
        for line in lines:
            if _is_comment_or_blank(line):
                comment_blank_lines += 1
            else:
                clean_code_lines += 1

    return {
        "raw_changed_lines": raw_changed_lines,
        "clean_code_lines": clean_code_lines,
        "comment_blank_lines": comment_blank_lines,
        "non_rs_lines": non_rs_lines,
        "test_example_lines": test_example_lines,
        "rs_src_files": sorted(rs_src_files),
    }


def classify_tier(clean_code_lines: int, rs_src_files: int) -> str:
    """Assign Easy/Medium/Hard tier from clean Rust source line and file counts."""
    if rs_src_files <= 1 and clean_code_lines <= 15:
        return "Easy"
    if rs_src_files >= 3 or clean_code_lines > 80:
        return "Hard"
    return "Medium"


def classify_task(row: dict[str, Any]) -> dict[str, Any]:
    """Compute deterministic two-metric difficulty rating (Easy/Medium/Hard) for a row."""
    metrics = parse_patch_metrics(row.get("patch") or "")
    rs_files = metrics["rs_src_files"]
    clean_lines = metrics["clean_code_lines"]
    nf = len(rs_files)

    return {
        "schema_version": 2,
        "tier": classify_tier(clean_lines, nf),
        "metrics": {
            "raw_changed_lines": metrics["raw_changed_lines"],
            "clean_code_lines": clean_lines,
            "comment_blank_lines": metrics["comment_blank_lines"],
            "non_rs_lines": metrics["non_rs_lines"],
            "test_example_lines": metrics["test_example_lines"],
            "rs_src_files": nf,
        },
        "files": rs_files,
    }


def _summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    resolved = sum(1 for r in records if r.get("verdict") == "resolved")
    unresolved = sum(1 for r in records if r.get("verdict") == "unresolved")
    no_patch = sum(1 for r in records if r.get("verdict") == "no_patch")
    errors = sum(
        1
        for r in records
        if r.get("verdict") in ("agent_error", "evaluation_error", "error")
    )
    secs = [float(r["seconds"]) for r in records if r.get("seconds") is not None]
    return {
        "total": total,
        "resolved": resolved,
        "resolved_pct": round(100.0 * resolved / total, 2) if total else 0.0,
        "unresolved": unresolved,
        "no_patch": no_patch,
        "errors": errors,
        "mean_seconds": round(statistics.mean(secs), 2) if secs else 0.0,
        "median_seconds": round(statistics.median(secs), 2) if secs else 0.0,
    }


def aggregate_agent_result(
    agent_entry: dict[str, Any],
    tasks_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Re-stratify a single agent's summary.json entry by Easy/Medium/Hard and legacy S/M/L."""
    instances = agent_entry.get("instances") or []
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_legacy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    matched: list[dict[str, Any]] = []

    for inst in instances:
        iid = inst.get("instance_id")
        task = tasks_by_id.get(iid)
        if not task:
            continue
        matched.append(inst)
        by_tier[task["difficulty"]["tier"]].append(inst)
        by_legacy[task.get("size", "unknown")].append(inst)

    return {
        "overall": _summarize_group(matched),
        "by_tier": {
            t: _summarize_group(by_tier[t]) for t in TIER_ORDER if by_tier[t]
        },
        "by_legacy_size": {
            s: _summarize_group(by_legacy[s])
            for s in ("small", "medium", "large")
            if by_legacy[s]
        },
    }
