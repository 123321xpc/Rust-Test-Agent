#!/usr/bin/env python3
"""Deterministic Rule H task difficulty classification and run re-aggregation."""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

TIER_ORDER = ("Easy", "Medium", "Hard")

RULE_H_SCHEME: dict[str, Any] = {
    "name": "rule_h",
    "schema_version": 4,
    "tiers": {
        "Easy": "eff_files <= 1 and eff_lines <= 20 and eff_hunks <= 2 and has_anchor",
        "Medium": "otherwise",
        "Hard": "eff_lines > 80",
    },
    "metrics": ["eff_lines", "eff_files", "eff_hunks", "has_anchor"],
}

_NON_SRC_DIRS = frozenset({"tests", "test", "benches", "examples"})
_GENERIC_ANCHOR_TOKENS = frozenset(
    {
        "new",
        "default",
        "from",
        "into",
        "fmt",
        "clone",
        "drop",
        "test",
        "tests",
        "self",
        "Self",
        "Result",
        "Option",
        "Vec",
        "String",
        "Error",
        "Ok",
        "Err",
        "Some",
        "None",
        "pub",
        "impl",
        "for",
        "where",
        "crate",
        "super",
    }
)
_HUNK_DEF_RE = re.compile(r"\b(?:fn|struct|enum|trait|impl|type|const)\s+([A-Za-z_]\w{2,})")
_IMPL_FOR_RE = re.compile(r"\bfor\s+([A-Z]\w{2,})")
_CHANGED_DEF_RE = re.compile(r"\b(?:fn|struct|enum|trait|type)\s+([A-Za-z_]\w{2,})")
_BACKTICK_IDENT_RE = re.compile(r"`([A-Za-z_]\w{2,40})`")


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


def has_issue_anchor(
    problem_statement: str | None,
    patch: str = "",
    files: list[str] | tuple[str, ...] = (),
) -> bool:
    """Return True when the issue mentions a patched filename, patch symbol, or backtick identifier present in the patch."""
    ps = problem_statement or ""
    if not ps:
        return False
    for f in files:
        name = PurePosixPath(f).name
        if name and name in ps:
            return True
    syms: set[str] = set()
    for line in patch.splitlines():
        if line.startswith("@@ "):
            ctx = line.split("@@", 2)[-1]
            syms.update(_HUNK_DEF_RE.findall(ctx))
            syms.update(_IMPL_FOR_RE.findall(ctx))
        elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            syms.update(_CHANGED_DEF_RE.findall(line[1:]))
    syms.difference_update(_GENERIC_ANCHOR_TOKENS)
    if any(re.search(rf"\b{re.escape(s)}\b", ps) for s in syms):
        return True
    bt = set(_BACKTICK_IDENT_RE.findall(ps)) - _GENERIC_ANCHOR_TOKENS
    return bool(bt and patch and any(re.search(rf"\b{re.escape(t)}\b", patch) for t in bt))


def parse_patch_metrics(patch: str) -> dict[str, Any]:
    """Parse a unified diff, separating clean Rust source from tests, lockfiles, and non-Rust files."""
    file_data: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"added": [], "removed": [], "hunks": 0}
    )
    cur_file: str | None = None
    in_hunk = False
    raw_changed_lines = 0

    for line in (patch or "").splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"^diff --git (?:a/(.+?)|/dev/null) b/(.+)$", line)
            cur_file = m.group(2) if m else line[len("diff --git ") :]
            in_hunk = False
        elif line.startswith("@@ ") and cur_file is not None:
            in_hunk = True
            file_data[cur_file]["hunks"] += 1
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
    non_lock_non_rs_files: list[str] = []
    non_lock_non_rs_lines = 0
    non_lock_non_rs_hunks = 0
    test_example_lines = 0
    rs_src_hunks = 0

    for fname, fd in file_data.items():
        lines = fd["added"] + fd["removed"]
        n_lines = len(lines)
        if not fname.endswith(".rs"):
            non_rs_lines += n_lines
            if PurePosixPath(fname).name != "Cargo.lock":
                non_lock_non_rs_files.append(fname)
                non_lock_non_rs_lines += n_lines
                non_lock_non_rs_hunks += fd["hunks"]
            continue
        if _is_test_or_example_rs(fname):
            test_example_lines += n_lines
            continue

        rs_src_files.append(fname)
        rs_src_hunks += fd["hunks"]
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
        "non_lock_non_rs_files": sorted(non_lock_non_rs_files),
        "non_lock_non_rs_lines": non_lock_non_rs_lines,
        "non_lock_non_rs_hunks": non_lock_non_rs_hunks,
        "test_example_lines": test_example_lines,
        "rs_src_files": sorted(rs_src_files),
        "rs_src_hunks": rs_src_hunks,
    }


def classify_tier(
    eff_lines: int,
    eff_files: int,
    eff_hunks: int,
    has_anchor: bool,
) -> str:
    """Assign Easy/Medium/Hard tier under Rule H."""
    if eff_lines > 80:
        return "Hard"
    if eff_files <= 1 and eff_lines <= 20 and eff_hunks <= 2 and has_anchor:
        return "Easy"
    return "Medium"


def classify_task(row: dict[str, Any]) -> dict[str, Any]:
    """Compute deterministic Rule H difficulty classification for a dataset task row."""
    patch = row.get("patch") or ""
    metrics = parse_patch_metrics(patch)
    rs_files = metrics["rs_src_files"]
    if rs_files:
        eff_files_list = rs_files
        eff_lines = metrics["clean_code_lines"]
        eff_files = len(rs_files)
        eff_hunks = metrics["rs_src_hunks"]
    else:
        eff_files_list = metrics["non_lock_non_rs_files"]
        eff_lines = metrics["non_lock_non_rs_lines"]
        eff_files = len(eff_files_list)
        eff_hunks = metrics["non_lock_non_rs_hunks"]

    anchor = has_issue_anchor(row.get("problem_statement"), patch, eff_files_list)

    return {
        "schema_version": RULE_H_SCHEME["schema_version"],
        "scheme": RULE_H_SCHEME["name"],
        "tier": classify_tier(eff_lines, eff_files, eff_hunks, anchor),
        "metrics": {
            "raw_changed_lines": metrics["raw_changed_lines"],
            "clean_code_lines": metrics["clean_code_lines"],
            "comment_blank_lines": metrics["comment_blank_lines"],
            "non_rs_lines": metrics["non_rs_lines"],
            "non_lock_non_rs_lines": metrics["non_lock_non_rs_lines"],
            "non_lock_non_rs_files": len(metrics["non_lock_non_rs_files"]),
            "non_lock_non_rs_hunks": metrics["non_lock_non_rs_hunks"],
            "test_example_lines": metrics["test_example_lines"],
            "rs_src_files": len(rs_files),
            "rs_src_hunks": metrics["rs_src_hunks"],
            "eff_lines": eff_lines,
            "eff_files": eff_files,
            "eff_hunks": eff_hunks,
            "has_anchor": anchor,
        },
        "files": eff_files_list,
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
    """Re-stratify a single agent's summary.json entry by Easy/Medium/Hard."""
    instances = agent_entry.get("instances") or []
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    matched: list[dict[str, Any]] = []

    for inst in instances:
        iid = inst.get("instance_id")
        task = tasks_by_id.get(iid)
        if not task:
            continue
        matched.append(inst)
        by_tier[task["difficulty"]["tier"]].append(inst)

    return {
        "overall": _summarize_group(matched),
        "by_tier": {
            t: _summarize_group(by_tier[t]) for t in TIER_ORDER if by_tier[t]
        },
    }
