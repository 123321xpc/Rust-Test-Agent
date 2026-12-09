#!/usr/bin/env python3
"""Freeze the 10-task test set (8 Medium, 2 Hard) from rustbench-all.jsonl under Rule H."""
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
TASK_COUNT = 10
EXPECTED_TIER_COUNTS = {
    'Easy': 0,
    'Medium': 8,
    'Hard': 2,
}
MIN_TOOLCHAIN_VERSION = (1, 50)
SELECTION = (
    '10 tasks from distinct repositories curated from rustbench-all.jsonl with Rust >= 1.50 '
    'and offline-verified Cargo cache (Rule H: 8 Medium, 2 Hard)'
)
SELECTED_INSTANCE_IDS = (
    'BurntSushi__ripgrep-2209',
    'async-graphql__async-graphql-1048',
    'aya-rs__aya-656',
    'biomejs__biome-2404',
    'boa-dev__boa-4047',
    'cargo-generate__cargo-generate-511',
    'nushell__nushell-12901',
    'tokio-rs__bytes-543',
    'tokio-rs__tokio-5343',
    'tracel-ai__burn-815',
)

_diff_spec = importlib.util.spec_from_file_location('suite_difficulty', ROOT / 'suites/common/difficulty.py')
_difficulty = importlib.util.module_from_spec(_diff_spec)
_diff_spec.loader.exec_module(_difficulty)


def toolchain_version(task):
    match = re.match(r'^(\d+)\.(\d+)', task['rust_toolchain'])
    if not match:
        return (0, 0)
    return tuple(map(int, match.groups()))


def select_tasks(tasks):
    """Return the explicit frozen 10-task selection after checking Rule H/repo/toolchain contracts."""
    by_id = {}
    for task in tasks:
        iid = task['instance_id']
        if iid in by_id:
            raise ValueError(f'{iid}: duplicate task in candidate pool')
        by_id[iid] = task
    missing = sorted(set(SELECTED_INSTANCE_IDS) - set(by_id))
    if missing:
        raise ValueError('Selected tasks are missing from the candidate pool: ' + ', '.join(missing))
    if len(SELECTED_INSTANCE_IDS) != TASK_COUNT or len(set(SELECTED_INSTANCE_IDS)) != TASK_COUNT:
        raise ValueError(f'Frozen selection must contain {TASK_COUNT} distinct task IDs')

    selected = [dict(by_id[iid]) for iid in SELECTED_INSTANCE_IDS]
    for task in selected:
        diff = task['difficulty']
        m = diff['metrics']
        expected_tier = _difficulty.classify_tier(
            m['eff_lines'], m['eff_files'], m['eff_hunks'], m['has_anchor']
        )
        if diff['tier'] != expected_tier:
            raise ValueError(f"{task['instance_id']}: tier does not match Rule H metrics")
        if toolchain_version(task) < MIN_TOOLCHAIN_VERSION:
            raise ValueError(f"{task['instance_id']}: Rust toolchain is older than 1.50")

    counts = {
        tier: sum(1 for task in selected if task['difficulty']['tier'] == tier)
        for tier in _difficulty.TIER_ORDER
    }
    if counts != EXPECTED_TIER_COUNTS:
        raise ValueError(f'Expected tier counts {EXPECTED_TIER_COUNTS}; found {counts}')
    if len({task['repo'] for task in selected}) != TASK_COUNT:
        raise ValueError(f'Frozen selection must cover {TASK_COUNT} distinct repositories')
    if len({task['image'] for task in selected}) != TASK_COUNT:
        raise ValueError(f'Frozen selection must contain {TASK_COUNT} distinct task images')
    return sorted(selected, key=lambda task: task['instance_id'])


def build_manifest(rows_by_id, reference_tasks_by_id):
    pool = []
    for iid in SELECTED_INSTANCE_IDS:
        if iid not in rows_by_id:
            raise ValueError(f'{iid}: missing from rustbench-all.jsonl')
        if iid not in reference_tasks_by_id:
            raise ValueError(f'{iid}: missing cached image metadata in reference manifest')
        row = rows_by_id[iid]
        ref = reference_tasks_by_id[iid]
        if row['base_commit'] != ref['base_commit']:
            raise ValueError(f'{iid}: base_commit differs from rustbench-all.jsonl')
        pool.append({
            'instance_id': iid,
            'repo': row['repo'],
            'base_commit': row['base_commit'],
            'image': ref['image'],
            'rust_toolchain': ref['rust_toolchain'],
            'difficulty': _difficulty.classify_task(row),
        })
    selected = select_tasks(pool)
    tier_counts = {
        tier: sum(1 for t in selected if t['difficulty']['tier'] == tier)
        for tier in _difficulty.TIER_ORDER
    }
    return {
        'version': 3,
        'source_dataset_task_count': len(rows_by_id),
        'selection': SELECTION,
        'difficulty_scheme': _difficulty.RULE_H_SCHEME,
        'tier_counts': tier_counts,
        'tasks': selected,
    }


def main():
    output = HERE / 'manifest.json'
    if output.exists():
        raise FileExistsError(f'{output} already exists; refusing to overwrite the frozen 10-task test set')
    dataset_path = ROOT / 'data/rustbench-all.jsonl'
    testset_path = ROOT / 'suites/testset/manifest.json'
    rows_by_id = {
        row['instance_id']: row
        for row in (json.loads(line) for line in dataset_path.read_text(encoding='utf-8').splitlines() if line.strip())
    }
    testset_manifest = json.loads(testset_path.read_text(encoding='utf-8'))
    ref_by_id = {t['instance_id']: t for t in testset_manifest['tasks']}
    manifest = build_manifest(rows_by_id, ref_by_id)
    manifest['dataset_sha256'] = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Frozen {len(manifest["tasks"])} tasks in {output}')


if __name__ == '__main__':
    main()
