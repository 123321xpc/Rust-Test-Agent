#!/usr/bin/env python3
"""Freeze the 5-task Hard modern test set."""
import hashlib
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
MODERN_TASK_COUNT = 5
MIN_TOOLCHAIN_VERSION = (1, 50)
SELECTION = (
    '5 Hard tasks (two_metric_v2: rs_src_files >= 3 or clean_code_lines > 80) '
    'from distinct repositories with Rust >= 1.50 and offline-verified Cargo cache'
)
SELECTED_INSTANCE_IDS = (
    'async-graphql__async-graphql-1524',
    'aya-rs__aya-431',
    'bevyengine__bevy-15546',
    'biomejs__biome-2404',
    'boa-dev__boa-4047',
)

_diff_spec = importlib.util.spec_from_file_location('difficulty', ROOT / 'suites/common/difficulty.py')
_difficulty = importlib.util.module_from_spec(_diff_spec)
_diff_spec.loader.exec_module(_difficulty)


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

    dataset_path = ROOT / 'data/rustbench-all.jsonl'
    rows = {
        row['instance_id']: row
        for row in (json.loads(line) for line in dataset_path.read_text(encoding='utf-8').splitlines() if line.strip())
    }
    selected = [dict(by_id[iid]) for iid in SELECTED_INSTANCE_IDS]
    for task in selected:
        iid = task['instance_id']
        expected_size = patch_size(task['patch_changed_lines'])
        if task['size'] != expected_size:
            raise ValueError(f"{iid}: size does not match changed-line count")
        if toolchain_version(task) < MIN_TOOLCHAIN_VERSION:
            raise ValueError(f"{iid}: Rust toolchain is older than 1.50")
        metrics = _difficulty.parse_patch_metrics(rows[iid]['patch'])
        tier = _difficulty.classify_tier(metrics['clean_code_lines'], len(metrics['rs_src_files']))
        if tier != 'Hard':
            raise ValueError(f"{iid}: expected Hard difficulty, got {tier}")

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
