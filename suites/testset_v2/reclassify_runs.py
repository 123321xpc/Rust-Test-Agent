#!/usr/bin/env python3
"""Read-only re-aggregation of completed testset runs under Easy/Medium/Hard tiers."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _load_difficulty():
    path = HERE.parent / "common/difficulty.py"
    spec = importlib.util.spec_from_file_location("suite_difficulty", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect_completed_runs(
    runs_dirs: list[Path],
    tasks_by_id: dict[str, dict[str, Any]],
    *,
    min_tasks: int = 50,
) -> list[dict[str, Any]]:
    """Scan run directories read-only and re-aggregate finished summary.json records."""
    difficulty = _load_difficulty()
    records: list[dict[str, Any]] = []

    for runs_dir in runs_dirs:
        if not runs_dir.is_dir():
            continue
        for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            summary_path = run_dir / "summary.json"
            if not summary_path.is_file():
                continue  # Skip active or incomplete runs safely.

            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
            meta_path = run_dir / "run_metadata.json"
            meta = (
                json.loads(meta_path.read_text(encoding="utf-8"))
                if meta_path.is_file()
                else {}
            )

            agents_out: dict[str, Any] = {}
            for agent, entry in summary_data.items():
                if not isinstance(entry, dict):
                    continue
                if int(entry.get("total") or 0) < min_tasks:
                    continue
                agents_out[agent] = difficulty.aggregate_agent_result(entry, tasks_by_id)

            if not agents_out:
                continue

            records.append(
                {
                    "run_id": run_dir.name,
                    "source_dir": str(run_dir),
                    "api": meta.get("api"),
                    "model": meta.get("model"),
                    "api_limit": meta.get("api_limit"),
                    "agents": agents_out,
                }
            )

    return records


def format_markdown_report(
    manifest: dict[str, Any],
    runs: list[dict[str, Any]],
) -> str:
    """Format a concise Markdown report comparing legacy vs Easy/Medium/Hard tiers."""
    counts = manifest["tier_counts"]
    lines = [
        "# 50任务测试集重划分汇总报告 (`testset_v2`)",
        "",
        f"- 生成时间: {dt.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"- 任务数: {len(manifest['tasks'])}",
        f"- Easy/Medium/Hard 分布: `{counts}`",
        f"- 旧 S/M/L 分布: `{manifest['legacy_size_counts']}`",
        "",
    ]

    if not runs:
        lines.append("当前未发现已完成的 `summary.json`（运行中或样本数不足的任务已跳过）。")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "## 已完成运行按 Easy/Medium/Hard 与旧 S/M/L 分层对比",
            "",
            (
                f"| Run ID | Agent | Model | Overall | "
                f"Easy ({counts.get('Easy', 0)}) | "
                f"Medium ({counts.get('Medium', 0)}) | "
                f"Hard ({counts.get('Hard', 0)}) | Legacy S/M/L |"
            ),
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    def _cell(grp: dict[str, Any] | None) -> str:
        if not grp or not grp.get("total"):
            return "-"
        return f"{grp['resolved_pct']:.1f}% ({grp['resolved']}/{grp['total']})"

    for run in runs:
        model = run.get("model") or "-"
        for agent, data in run["agents"].items():
            ov = _cell(data["overall"])
            easy = _cell(data["by_tier"].get("Easy"))
            med = _cell(data["by_tier"].get("Medium"))
            hard = _cell(data["by_tier"].get("Hard"))
            leg = " / ".join(
                f"{s[0].upper()}:{_cell(data['by_legacy_size'].get(s))}"
                for s in ("small", "medium", "large")
            )
            lines.append(
                f"| `{run['run_id']}` | `{agent}` | `{model}` | {ov} | {easy} | {med} | {hard} | {leg} |"
            )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        action="append",
        help="Run directory to scan read-only (default: suites/testset/runs and suites/testset_v2/runs)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(HERE / "reports"),
        help="Directory inside testset_v2 to write reclassified reports",
    )
    parser.add_argument(
        "--min-tasks",
        type=int,
        default=50,
        help="Minimum total tasks in summary.json to include (default: 50)",
    )
    args = parser.parse_args()

    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    tasks_by_id = {t["instance_id"]: t for t in manifest["tasks"]}
    runs_dirs = (
        [Path(p) for p in args.runs_dir]
        if args.runs_dir
        else [HERE.parent / "testset/runs", HERE / "runs"]
    )

    runs = collect_completed_runs(
        runs_dirs,
        tasks_by_id,
        min_tasks=args.min_tasks,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "suite": "testset_v2",
        "generated_at": dt.datetime.now().astimezone().isoformat(),
        "tier_counts": manifest["tier_counts"],
        "legacy_size_counts": manifest["legacy_size_counts"],
        "run_count": len(runs),
        "runs": runs,
    }
    json_path = out_dir / "reclassified_runs.json"
    md_path = out_dir / "reclassified_runs.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(format_markdown_report(manifest, runs), encoding="utf-8")
    print(f"Reclassified {len(runs)} completed runs -> {json_path} & {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
