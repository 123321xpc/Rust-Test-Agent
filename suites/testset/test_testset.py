import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('selector', HERE / 'select_tasks.py')
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)

_reclassify_spec = importlib.util.spec_from_file_location('testset_reclassify', HERE / 'reclassify_runs.py')
reclassify = importlib.util.module_from_spec(_reclassify_spec)
_reclassify_spec.loader.exec_module(reclassify)
difficulty = selector._difficulty


class TestSetTests(unittest.TestCase):
    def test_frozen_set_is_disjoint_complete_and_balanced(self):
        manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
        tasks = manifest['tasks']
        ids = {task['instance_id'] for task in tasks}
        images = {task['image'] for task in tasks}
        self.assertEqual((len(tasks), len(ids), len(images)), (50, 50, 50))
        self.assertEqual(
            dict(Counter(task['difficulty']['tier'] for task in tasks)),
            selector.EXPECTED_TIER_COUNTS,
        )
        self.assertEqual(manifest['tier_counts'], selector.EXPECTED_TIER_COUNTS)
        self.assertEqual(manifest['difficulty_scheme']['name'], 'rule_h')
        self.assertFalse(ids & set(manifest['validation_instance_ids']))
        self.assertTrue(all(selector.toolchain_version(task) >= selector.MIN_TOOLCHAIN_VERSION
                            for task in tasks))
        for task in tasks:
            diff = task['difficulty']
            m = diff['metrics']
            self.assertEqual(
                diff['tier'],
                selector._difficulty.classify_tier(
                    m['eff_lines'], m['eff_files'], m['eff_hunks'], m['has_anchor']
                ),
            )

    def test_frozen_set_matches_explicit_selection(self):
        manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['source_image_count'], 110)
        self.assertEqual(manifest['tasks'], selector.select_tasks(manifest['tasks']))

    def test_selection_rejects_wrong_image_count(self):
        with self.assertRaisesRegex(ValueError, '110 distinct canonical task image tags'):
            selector.build_manifest([], [], {'tasks': []}, {})

    def test_rule_h_noise_filtering_anchors_and_fallbacks(self):
        patch = "\n".join(
            [
                "diff --git a/Cargo.lock b/Cargo.lock",
                "--- a/Cargo.lock",
                "+++ b/Cargo.lock",
                "@@ -1,2 +1,20 @@",
                *[f'+dep_{i} = "1.0.{i}"' for i in range(20)],
                "diff --git a/src/lib.rs b/src/lib.rs",
                "--- a/src/lib.rs",
                "+++ b/src/lib.rs",
                "@@ -10,3 +10,5 @@ pub fn helper(x: i32) -> i32 {",
                "+    // pure comment line",
                "+    let y = x + 1;",
                "diff --git a/src/lib.rs b/src/lib.rs",
                "--- a/src/lib.rs",
                "+++ b/src/lib.rs",
                "@@ -50,2 +52,3 @@ pub fn helper(x: i32) -> i32 {",
                "+    y",
                "diff --git a/tests/basic.rs b/tests/basic.rs",
                "--- a/tests/basic.rs",
                "+++ b/tests/basic.rs",
                "@@ -1,2 +1,10 @@",
                "+#[test] fn it_works() {}",
            ]
        )
        classified = difficulty.classify_task(
            {"patch": patch, "problem_statement": "Bug in `src/lib.rs` helper()."}
        )
        m = classified["metrics"]
        self.assertEqual(m["clean_code_lines"], 2)
        self.assertEqual(m["comment_blank_lines"], 1)
        self.assertEqual(m["non_rs_lines"], 20)
        self.assertEqual(m["test_example_lines"], 1)
        self.assertEqual(m["rs_src_files"], 1)
        self.assertEqual(m["rs_src_hunks"], 2)
        self.assertTrue(m["has_anchor"])
        self.assertEqual(classified["tier"], "Easy")

        no_anchor = difficulty.classify_task({"patch": patch, "problem_statement": "Something is broken."})
        self.assertFalse(no_anchor["metrics"]["has_anchor"])
        self.assertEqual(no_anchor["tier"], "Medium")
        ungrounded_anchor = difficulty.classify_task(
            {"patch": patch, "problem_statement": "See `curl: (22) 404` or `unrelated_fn`."}
        )
        self.assertFalse(ungrounded_anchor["metrics"]["has_anchor"])
        self.assertEqual(ungrounded_anchor["tier"], "Medium")

        non_rs_patch = "\n".join(
            [
                "diff --git a/Cargo.lock b/Cargo.lock",
                "--- a/Cargo.lock",
                "+++ b/Cargo.lock",
                "@@ -1,2 +1,5 @@",
                "+a = 1",
                "diff --git a/templates/install.sh.j2 b/templates/install.sh.j2",
                "--- a/templates/install.sh.j2",
                "+++ b/templates/install.sh.j2",
                "@@ -1,2 +1,25 @@",
                *[f"+line_{i}" for i in range(25)],
            ]
        )
        non_rs = difficulty.classify_task(
            {"patch": non_rs_patch, "problem_statement": "Fix `install.sh.j2` output."}
        )
        self.assertEqual(non_rs["metrics"]["eff_files"], 1)
        self.assertEqual(non_rs["metrics"]["eff_lines"], 25)
        self.assertEqual(non_rs["metrics"]["eff_hunks"], 1)
        self.assertEqual(non_rs["tier"], "Medium")

        self.assertEqual(difficulty.classify_tier(20, 1, 2, True), "Easy")
        self.assertEqual(difficulty.classify_tier(20, 1, 3, True), "Medium")
        self.assertEqual(difficulty.classify_tier(20, 1, 1, False), "Medium")
        self.assertEqual(difficulty.classify_tier(21, 1, 1, True), "Medium")
        self.assertEqual(difficulty.classify_tier(80, 2, 2, True), "Medium")
        self.assertEqual(difficulty.classify_tier(81, 1, 1, True), "Hard")
        self.assertEqual(difficulty.classify_tier(5, 3, 3, True), "Medium")

    def test_reclassify_runs_skips_incomplete_and_aggregates(self):
        manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
        tasks_by_id = {t["instance_id"]: t for t in manifest["tasks"]}

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp)
            (runs_dir / "testset_active_run").mkdir()

            done_dir = runs_dir / "testset_done_run"
            done_dir.mkdir()
            (done_dir / "run_metadata.json").write_text(
                json.dumps({"api": "yj", "model": "test-model", "api_limit": "150"}),
                encoding="utf-8",
            )
            instances = []
            for task in manifest["tasks"]:
                tier = task["difficulty"]["tier"]
                verdict = "resolved" if tier in ("Easy", "Hard") else "unresolved"
                instances.append(
                    {
                        "instance_id": task["instance_id"],
                        "seconds": 10.0 if tier == "Easy" else 20.0,
                        "verdict": verdict,
                    }
                )
            (done_dir / "summary.json").write_text(
                json.dumps({"dsh-impr": {"total": 50, "instances": instances}}),
                encoding="utf-8",
            )

            records = reclassify.collect_completed_runs([runs_dir], tasks_by_id)
            self.assertEqual(len(records), 1)
            dsh = records[0]["agents"]["dsh-impr"]
            self.assertEqual(set(dsh.keys()), {"overall", "by_tier"})
            self.assertEqual(dsh["overall"]["resolved"], 27)  # 16 Easy + 11 Hard
            self.assertEqual(dsh["by_tier"]["Easy"]["resolved_pct"], 100.0)
            self.assertEqual(dsh["by_tier"]["Medium"]["resolved_pct"], 0.0)
            self.assertEqual(dsh["by_tier"]["Hard"]["resolved_pct"], 100.0)

            md = reclassify.format_markdown_report(manifest, records)
            self.assertIn(
                "| Run ID | Agent | Model | Overall | Easy (16) | Medium (23) | Hard (11) |",
                md,
            )


if __name__ == '__main__':
    unittest.main()
