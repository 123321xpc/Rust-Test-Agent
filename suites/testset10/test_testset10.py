import importlib.util
import json
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('selector', HERE / 'select_tasks.py')
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)


class TestSet10Tests(unittest.TestCase):
    def test_frozen_set_is_distinct_modern_and_balanced(self):
        manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
        tasks = manifest['tasks']
        ids = {task['instance_id'] for task in tasks}
        repos = {task['repo'] for task in tasks}
        images = {task['image'] for task in tasks}

        self.assertEqual((len(tasks), len(ids), len(repos), len(images)), (10, 10, 10, 10))
        self.assertEqual(
            {
                tier: sum(1 for task in tasks if task['difficulty']['tier'] == tier)
                for tier in selector._difficulty.TIER_ORDER
            },
            selector.EXPECTED_TIER_COUNTS,
        )
        self.assertEqual(manifest['tier_counts'], selector.EXPECTED_TIER_COUNTS)
        self.assertEqual(manifest['difficulty_scheme']['name'], 'rule_h')
        self.assertTrue(all(selector.toolchain_version(task) >= selector.MIN_TOOLCHAIN_VERSION for task in tasks))
        for task in tasks:
            diff = task['difficulty']
            m = diff['metrics']
            self.assertEqual(
                diff['tier'],
                selector._difficulty.classify_tier(
                    m['eff_lines'], m['eff_files'], m['eff_hunks'], m['has_anchor']
                ),
            )

    def test_frozen_set_matches_dataset_and_reproduces(self):
        manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
        dataset_path = ROOT / 'data/rustbench-all.jsonl'
        rows_by_id = {
            row['instance_id']: row
            for row in (json.loads(line) for line in dataset_path.read_text(encoding='utf-8').splitlines() if line.strip())
        }
        self.assertEqual(manifest['source_dataset_task_count'], len(rows_by_id))
        for task in manifest['tasks']:
            row = rows_by_id[task['instance_id']]
            self.assertEqual(task['repo'], row['repo'])
            self.assertEqual(task['base_commit'], row['base_commit'])
            self.assertEqual(task['difficulty'], selector._difficulty.classify_task(row))
        self.assertEqual(manifest['tasks'], selector.select_tasks(manifest['tasks']))


if __name__ == '__main__':
    unittest.main()
