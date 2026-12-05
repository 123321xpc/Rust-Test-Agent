import importlib.util
import json
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('selector', HERE / 'select_tasks.py')
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)


class ModernTestSetTests(unittest.TestCase):
    def test_frozen_set_is_distinct_modern_and_hard(self):
        manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
        tasks = manifest['tasks']
        ids = {task['instance_id'] for task in tasks}
        repos = {task['repo'] for task in tasks}
        images = {task['image'] for task in tasks}

        self.assertEqual((len(tasks), len(ids), len(repos), len(images)), (5, 5, 5, 5))
        self.assertTrue(all(selector.toolchain_version(task) >= selector.MIN_TOOLCHAIN_VERSION for task in tasks))
        self.assertTrue(all(selector.patch_size(task['patch_changed_lines']) == task['size'] for task in tasks))
        v2 = json.loads((HERE.parent / 'testset_v2/manifest.json').read_text(encoding='utf-8'))
        v2_by_id = {task['instance_id']: task for task in v2['tasks']}
        self.assertTrue(all(v2_by_id[task['instance_id']]['difficulty']['tier'] == 'Hard' for task in tasks))

    def test_frozen_set_matches_testset_and_reproduces(self):
        manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
        testset = json.loads((HERE.parent / 'testset/manifest.json').read_text(encoding='utf-8'))
        testset_by_id = {task['instance_id']: task for task in testset['tasks']}

        self.assertEqual(manifest['source_testset_task_count'], len(testset['tasks']))
        for task in manifest['tasks']:
            self.assertEqual(task, testset_by_id[task['instance_id']])
        self.assertEqual(manifest['tasks'], selector.select_tasks(testset['tasks']))


if __name__ == '__main__':
    unittest.main()
