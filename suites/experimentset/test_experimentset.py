import importlib.util
import json
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('selector', HERE / 'select_tasks.py')
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)


class ExperimentSetTests(unittest.TestCase):
    def test_manifest_is_complete_and_balanced(self):
        manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
        tasks = manifest['tasks']
        ids = {task['instance_id'] for task in tasks}
        images = {task['image'] for task in tasks}

        self.assertEqual((len(tasks), len(ids), len(images)), (100, 100, 100))
        self.assertEqual(
            dict(Counter(task['difficulty']['tier'] for task in tasks)),
            selector.EXPECTED_TIER_COUNTS,
        )
        self.assertEqual(manifest['tier_counts'], selector.EXPECTED_TIER_COUNTS)
        self.assertEqual(manifest['difficulty_scheme']['name'], 'rule_h')

        testset = json.loads((HERE.parent / 'testset/manifest.json').read_text(encoding='utf-8'))
        ts_ids = {t['instance_id'] for t in testset['tasks']}
        self.assertTrue(ts_ids.issubset(ids), 'All 50 testset tasks must be in experiment set')

        self.assertFalse(selector.EXCLUDED_INSTANCE_IDS & ids, 'Excluded tasks must not be in 100-task set')
        for task in tasks:
            diff = task['difficulty']
            m = diff['metrics']
            self.assertEqual(
                diff['tier'],
                selector._difficulty.classify_tier(
                    m['eff_lines'], m['eff_files'], m['eff_hunks'], m['has_anchor']
                ),
            )

    def test_reproducible_selection(self):
        manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
        testset = json.loads((HERE.parent / 'testset/manifest.json').read_text(encoding='utf-8'))

        ts_ids = {t['instance_id'] for t in testset['tasks']}
        reproduced = selector.select_tasks(manifest['tasks'], set(), ts_ids)
        self.assertEqual(manifest['tasks'], reproduced)


if __name__ == '__main__':
    unittest.main()
