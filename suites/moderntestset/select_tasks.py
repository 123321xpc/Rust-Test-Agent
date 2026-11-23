#!/usr/bin/env python3
"""Freeze the balanced 5-task modern test set."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
MODERN_TASK_COUNT = 5
SMALL_TASK_COUNT = 1
MEDIUM_TASK_COUNT = 2
LARGE_TASK_COUNT = 2
MIN_TOOLCHAIN_VERSION = (1, 50)
SELECTION = (
    '5 tasks from distinct repositories with Rust >= 1.50 and offline-verified Cargo cache: '
    '1 small patch (<=15 changed lines), 2 medium patches (16-150 changed lines), '
    'and 2 large patches (>150 changed lines)'
)
SELECTED_INSTANCE_IDS = (
    'BurntSushi__ripgrep-2209',
    'bevyengine__bevy-15546',
    'chronotope__chrono-999',
    'killercup__cargo-edit-732',
    'tokio-rs__tokio-5343',
)


def toolchain_version(task):
    match = re.match(r'^(\d+)\.(\d+)', task['rust_toolchain'])
    if not match:
        return (0, 0)
    return tuple(map(int, match.groups()))


def patch_size(line_count):
    return 'small' if line_count <= 15 else 'medium' if line_count <= 150 else 'large'


def select_tasks(tasks):
    """Return the explicit frozen 5-task selection after checking size/repo/toolchain contracts."""
    by_id = {}
    for task in tasks:
        iid = task['instance_id']
        if iid in by_id:
            raise ValueError(f'{iid}: duplicate task in candidate pool')
        by_id[iid] = task
    missing = sorted(set(SELECTED_INSTANCE_IDS) - set(by_id))
    if missing:
        raise ValueError('Selected tasks are missing from the candidate pool: ' + ', '.join(missing))
    if len(SELECTED_INSTANCE_IDS) != MODERN_TASK_COUNT or len(set(SELECTED_INSTANCE_IDS)) != MODERN_TASK_COUNT:
        raise ValueError(f'Frozen selection must contain {MODERN_TASK_COUNT} distinct task IDs')

    selected = [dict(by_id[iid]) for iid in SELECTED_INSTANCE_IDS]
    for task in selected:
        expected_size = patch_size(task['patch_changed_lines'])
        if task['size'] != expected_size:
            raise ValueError(f"{task['instance_id']}: size does not match changed-line count")
        if toolchain_version(task) < MIN_TOOLCHAIN_VERSION:
            raise ValueError(f"{task['instance_id']}: Rust toolchain is older than 1.50")

    counts = Counter(task['size'] for task in selected)
    expected_counts = Counter({
        'small': SMALL_TASK_COUNT,
        'medium': MEDIUM_TASK_COUNT,
        'large': LARGE_TASK_COUNT,
    })
    if counts != expected_counts:
        raise ValueError(f'Expected 1 small, 2 medium, and 2 large tasks; found {dict(counts)}')
    if len({task['repo'] for task in selected}) != MODERN_TASK_COUNT:
        raise ValueError('Frozen selection must cover 5 distinct repositories')
    if len({task['image'] for task in selected}) != MODERN_TASK_COUNT:
        raise ValueError('Frozen selection must contain 5 distinct task images')
    return sorted(selected, key=lambda task: task['instance_id'])


def build_manifest(testset_manifest):
    testset_tasks = testset_manifest['tasks']
    return {
        'version': 1,
        'source_testset_task_count': len(testset_tasks),
        'selection': SELECTION,
        'tasks': select_tasks(testset_tasks),
    }


def main():
    output = HERE / 'manifest.json'
    if output.exists():
        raise FileExistsError(f'{output} already exists; refusing to overwrite the frozen modern test set')
    testset_path = ROOT / 'suites/testset/manifest.json'
    dataset_path = ROOT / 'data/rustbench-all.jsonl'
    rows = {
        row['instance_id']: row
        for row in (json.loads(line) for line in dataset_path.read_text(encoding='utf-8').splitlines() if line.strip())
    }
    testset_manifest = json.loads(testset_path.read_text(encoding='utf-8'))
    manifest = build_manifest(testset_manifest)
    for task in manifest['tasks']:
        iid = task['instance_id']
        if iid not in rows:
            raise ValueError(f'{iid}: missing from rustbench-all.jsonl')
        if rows[iid]['base_commit'] != task['base_commit']:
            raise ValueError(f'{iid}: base_commit differs from rustbench-all.jsonl')
    manifest['dataset_sha256'] = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    manifest['testset_manifest_sha256'] = hashlib.sha256(testset_path.read_bytes()).hexdigest()
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Frozen {len(manifest["tasks"])} tasks in {output}')


if __name__ == '__main__':
    main()
