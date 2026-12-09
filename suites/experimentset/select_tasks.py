#!/usr/bin/env python3
"""Freeze the 100-task experiment set under Rule H difficulty stratification."""
import hashlib
import importlib.util
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_TASK_COUNT = 100
EXPECTED_TIER_COUNTS = {
    'Easy': 28,
    'Medium': 53,
    'Hard': 19,
}
EXPECTED_SOURCE_IMAGE_COUNT = 114

EXCLUDED_INSTANCE_IDS = {
    'ast-grep__ast-grep-1560',
    'ast-grep__ast-grep-1707',
    'axodotdev__cargo-dist-275',
    'axodotdev__cargo-dist-555',
    'cargo-generate__cargo-generate-785',
    'chronotope__chrono-368',
    'imsnif__bandwhich-118',
    'rust-fuzz__cargo-fuzz-231',
    'rust-fuzz__cargo-fuzz-264',
    'rust-fuzz__cargo-fuzz-388',
    'rust-lang__cc-rs-1181',
}

SELECTED_INSTANCE_IDS = (
    'BurntSushi__ripgrep-2209',
    'ast-grep__ast-grep-1558',
    'ast-grep__ast-grep-1588',
    'async-graphql__async-graphql-10',
    'async-graphql__async-graphql-1048',
    'async-graphql__async-graphql-1099',
    'async-graphql__async-graphql-1228',
    'async-graphql__async-graphql-1346',
    'async-graphql__async-graphql-1491',
    'async-graphql__async-graphql-1524',
    'async-graphql__async-graphql-1559',
    'async-graphql__async-graphql-170',
    'async-graphql__async-graphql-741',
    'axodotdev__cargo-dist-1024',
    'aya-rs__aya-253',
    'aya-rs__aya-431',
    'aya-rs__aya-656',
    'aya-rs__aya-774',
    'aya-rs__aya-897',
    'aya-rs__aya-90',
    'bevyengine__bevy-15398',
    'bevyengine__bevy-15546',
    'bevyengine__bevy-8040',
    'biomejs__biome-1441',
    'biomejs__biome-2404',
    'biomejs__biome-2621',
    'biomejs__biome-384',
    'boa-dev__boa-4047',
    'boa-dev__boa-535',
    'cargo-generate__cargo-generate-1172',
    'cargo-generate__cargo-generate-372',
    'cargo-generate__cargo-generate-474',
    'cargo-generate__cargo-generate-511',
    'cargo-generate__cargo-generate-525',
    'cargo-generate__cargo-generate-671',
    'cargo-generate__cargo-generate-677',
    'cargo-generate__cargo-generate-680',
    'cargo-generate__cargo-generate-691',
    'cargo-generate__cargo-generate-693',
    'chronotope__chrono-1157',
    'chronotope__chrono-1285',
    'chronotope__chrono-1294',
    'chronotope__chrono-1403',
    'chronotope__chrono-1621',
    'chronotope__chrono-378',
    'chronotope__chrono-445',
    'chronotope__chrono-508',
    'chronotope__chrono-686',
    'chronotope__chrono-711',
    'chronotope__chrono-991',
    'chronotope__chrono-999',
    'dtolnay__async-trait-100',
    'dtolnay__async-trait-105',
    'dtolnay__async-trait-150',
    'dtolnay__async-trait-160',
    'dtolnay__async-trait-227',
    'dtolnay__async-trait-233',
    'dtolnay__async-trait-90',
    'killercup__cargo-edit-572',
    'mozilla__cbindgen-454',
    'mozilla__cbindgen-489',
    'mozilla__cbindgen-494',
    'mozilla__cbindgen-501',
    'mozilla__cbindgen-563',
    'nushell__nushell-12901',
    'rinja-rs__askama-1097',
    'rinja-rs__askama-500',
    'rinja-rs__askama-861',
    'rinja-rs__askama-951',
    'rust-lang__cc-rs-1212',
    'rust-lang__cc-rs-1279',
    'rust-lang__cc-rs-914',
    'rust-lang__cc-rs-991',
    'rust-lang__chalk-392',
    'rust-lang__chalk-755',
    'sharkdp__fd-1162',
    'sharkdp__fd-1394',
    'starkware-libs__cairo-4777',
    'starkware-libs__cairo-4909',
    'tokio-rs__bytes-361',
    'tokio-rs__bytes-376',
    'tokio-rs__bytes-377',
    'tokio-rs__bytes-413',
    'tokio-rs__bytes-432',
    'tokio-rs__bytes-450',
    'tokio-rs__bytes-543',
    'tokio-rs__bytes-547',
    'tokio-rs__bytes-560',
    'tokio-rs__bytes-643',
    'tokio-rs__bytes-686',
    'tokio-rs__bytes-710',
    'tokio-rs__bytes-721',
    'tokio-rs__bytes-732',
    'tokio-rs__tokio-4519',
    'tokio-rs__tokio-5144',
    'tokio-rs__tokio-5343',
    'tokio-rs__tokio-6339',
    'tokio-rs__tracing-1619',
    'tracel-ai__burn-815',
    'tracel-ai__burn-888',
)

SELECTION = (
    '100 tasks stratified under Rule H (28 Easy, 53 Medium, 19 Hard); '
    'encompasses all 50 testset tasks and excludes 11 broken/PR-drifted tasks'
)

_diff_spec = importlib.util.spec_from_file_location('suite_difficulty', ROOT / 'suites/common/difficulty.py')
_difficulty = importlib.util.module_from_spec(_diff_spec)
_diff_spec.loader.exec_module(_difficulty)


def select_tasks(tasks, val_ids, ts_ids):
    by_id = {t['instance_id']: t for t in tasks}
    if len(by_id) != len(tasks):
        raise ValueError('Duplicate task in candidate pool')

    missing = sorted(set(SELECTED_INSTANCE_IDS) - set(by_id))
    if missing:
        raise ValueError('Selected tasks missing from pool: ' + ', '.join(missing))

    selected = sorted((by_id[iid] for iid in SELECTED_INSTANCE_IDS), key=lambda t: t['instance_id'])
    sel_ids = {t['instance_id'] for t in selected}
    if len(selected) != EXPERIMENT_TASK_COUNT or len(sel_ids) != EXPERIMENT_TASK_COUNT:
        raise ValueError(f'Must contain {EXPERIMENT_TASK_COUNT} distinct task IDs')
    if len({t['image'] for t in selected}) != EXPERIMENT_TASK_COUNT:
        raise ValueError(f'Must contain {EXPERIMENT_TASK_COUNT} distinct task images')
    if not ts_ids.issubset(sel_ids):
        raise ValueError('Must contain all 50 testset tasks')
    if sel_ids & EXCLUDED_INSTANCE_IDS:
        raise ValueError('Selection must not include excluded tasks')
    _ = val_ids  # Retained for signature compatibility with caller scripts.

    for t in selected:
        m = t['difficulty']['metrics']
        expected_tier = _difficulty.classify_tier(
            m['eff_lines'], m['eff_files'], m['eff_hunks'], m['has_anchor']
        )
        if t['difficulty']['tier'] != expected_tier:
            raise ValueError(f"{t['instance_id']}: tier does not match Rule H metrics")

    counts = dict(Counter(t['difficulty']['tier'] for t in selected))
    if counts != EXPECTED_TIER_COUNTS:
        raise ValueError(f'Expected tier counts {EXPECTED_TIER_COUNTS}; found {counts}')

    return selected


def build_manifest(images, rows, validation, testset):
    canonical_tag = re.compile(r'^rustbench/[^:]+:pr-\d+-rust-.+-[0-9a-f]{12}-[0-9a-f]{10}$')
    images = sorted({image for image in images if image.startswith('rustbench/') and canonical_tag.fullmatch(image)})
    if len(images) != EXPECTED_SOURCE_IMAGE_COUNT:
        raise ValueError(f'Expected exactly {EXPECTED_SOURCE_IMAGE_COUNT} images, found {len(images)}')

    val_ids = {t['instance_id'] for t in validation['tasks']}
    ts_ids = {t['instance_id'] for t in testset['tasks']}

    by_image = {}
    for r in rows:
        prefix = f"rustbench/{r['repo'].lower().replace('/', '__')}:pr-{r['pull_number']}-rust-"
        for image in images:
            if image.startswith(prefix) and f"-{r['base_commit'][:12]}-" in image:
                by_image.setdefault(image, []).append(r)

    tasks = []
    for image in images:
        matches = by_image.get(image, [])
        if len(matches) != 1:
            raise ValueError(f'{image}: expected 1 match, found {len(matches)}')
        row = matches[0]
        match = re.match(r'^.*:pr-\d+-rust-(.+)-[0-9a-f]{12}-[0-9a-f]{10}$', image)
        if not match:
            raise ValueError(f'Cannot parse toolchain from {image}')
        tasks.append({
            'instance_id': row['instance_id'],
            'repo': row['repo'],
            'base_commit': row['base_commit'],
            'image': image,
            'rust_toolchain': match.group(1),
            'difficulty': _difficulty.classify_task(row),
        })

    selected = select_tasks(tasks, val_ids, ts_ids)
    tier_counts = {
        tier: sum(1 for t in selected if t['difficulty']['tier'] == tier)
        for tier in _difficulty.TIER_ORDER
    }
    return {
        'version': 3,
        'source_image_count': len(images),
        'selection': SELECTION,
        'difficulty_scheme': _difficulty.RULE_H_SCHEME,
        'tier_counts': tier_counts,
        'tasks': selected,
    }


def main():
    output = HERE / 'manifest.json'
    dataset_path = ROOT / 'data/rustbench-all.jsonl'
    val_path = ROOT / 'suites/validation/manifest.json'
    if not val_path.is_file():
        val_path = Path.home() / 'xpc/validation/manifest.json'
    ts_path = ROOT / 'suites/testset/manifest.json'

    rows = [json.loads(line) for line in dataset_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    images = subprocess.check_output(
        ['docker', '-H', 'unix:///var/run/docker.sock', 'images', '--format', '{{.Repository}}:{{.Tag}}'],
        text=True,
    ).splitlines()

    val_data = json.loads(val_path.read_text(encoding='utf-8')) if val_path.is_file() else {'tasks': []}
    manifest = build_manifest(images, rows, val_data,
                              json.loads(ts_path.read_text(encoding='utf-8')))
    manifest['dataset_sha256'] = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    manifest['testset_manifest_sha256'] = hashlib.sha256(ts_path.read_bytes()).hexdigest()
    if val_path.is_file():
        manifest['validation_manifest_sha256'] = hashlib.sha256(val_path.read_bytes()).hexdigest()

    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Frozen {len(manifest["tasks"])} tasks in {output}')


if __name__ == '__main__':
    main()
