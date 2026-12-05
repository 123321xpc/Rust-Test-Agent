import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


selector = _load_module("testset_v2_selector", HERE / "select_tasks.py")
difficulty = _load_module("suite_difficulty", HERE.parent / "common/difficulty.py")
reclassify = _load_module("testset_v2_reclassify", HERE / "reclassify_runs.py")


class TestSetV2Tests(unittest.TestCase):
    def test_frozen_set_matches_testset_ids_and_tiers(self):
        manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
        testset = json.loads((HERE.parent / "testset/manifest.json").read_text(encoding="utf-8"))

        tasks = manifest["tasks"]
        ids = {t["instance_id"] for t in tasks}
        images = {t["image"] for t in tasks}
        ts_ids = {t["instance_id"] for t in testset["tasks"]}

        self.assertEqual((len(tasks), len(ids), len(images)), (50, 50, 50))
        self.assertEqual(ids, ts_ids)
        self.assertEqual(
            dict(Counter(t["difficulty"]["tier"] for t in tasks)),
            {"Easy": 27, "Medium": 10, "Hard": 13},
        )
        self.assertEqual(manifest["tier_counts"], {"Easy": 27, "Medium": 10, "Hard": 13})

        for task in tasks:
            diff = task["difficulty"]
            m = diff["metrics"]
            self.assertIn(diff["tier"], ("Easy", "Medium", "Hard"))
            self.assertEqual(
                diff["tier"],
                difficulty.classify_tier(m["clean_code_lines"], m["rs_src_files"]),
            )

    def test_reproducible_against_dataset(self):
        manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
        testset = json.loads((HERE.parent / "testset/manifest.json").read_text(encoding="utf-8"))
        dataset_path = ROOT / "data/rustbench-all.jsonl"
        rows_by_id = {
            row["instance_id"]: row
            for row in (
                json.loads(line)
                for line in dataset_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
        rebuilt = selector.build_manifest(testset, rows_by_id)
        self.assertEqual(manifest["tasks"], rebuilt["tasks"])
        self.assertEqual(manifest["tier_counts"], rebuilt["tier_counts"])
        self.assertEqual(manifest["difficulty_scheme"], rebuilt["difficulty_scheme"])

    def test_noise_filtering_and_tier_boundaries(self):
        patch = "\n".join(
            [
                "diff --git a/Cargo.lock b/Cargo.lock",
                "--- a/Cargo.lock",
                "+++ b/Cargo.lock",
                "@@ -1,2 +1,20 @@",
                *[f"+dep_{i} = \"1.0.{i}\"" for i in range(20)],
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
        classified = difficulty.classify_task({"patch": patch})
        m = classified["metrics"]
        self.assertEqual(m["clean_code_lines"], 2)
        self.assertEqual(m["comment_blank_lines"], 1)
        self.assertEqual(m["non_rs_lines"], 20)
        self.assertEqual(m["test_example_lines"], 1)
        self.assertEqual(m["rs_src_files"], 1)
        self.assertEqual(classified["tier"], "Easy")

        self.assertEqual(difficulty.classify_tier(15, 1), "Easy")
        self.assertEqual(difficulty.classify_tier(16, 1), "Medium")
        self.assertEqual(difficulty.classify_tier(15, 2), "Medium")
        self.assertEqual(difficulty.classify_tier(80, 2), "Medium")
        self.assertEqual(difficulty.classify_tier(81, 1), "Hard")
        self.assertEqual(difficulty.classify_tier(5, 3), "Hard")

    def test_reclassify_runs_skips_incomplete_and_aggregates(self):
        manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
        tasks_by_id = {t["instance_id"]: t for t in manifest["tasks"]}

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp)
            # Active run without summary.json must be skipped.
            (runs_dir / "testset_active_run").mkdir()

            # Completed 50-task run.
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
                json.dumps({"locate": {"total": 50, "instances": instances}}),
                encoding="utf-8",
            )

            records = reclassify.collect_completed_runs([runs_dir], tasks_by_id)
            self.assertEqual(len(records), 1)
            loc = records[0]["agents"]["locate"]
            self.assertEqual(loc["overall"]["resolved"], 40)  # 27 Easy + 13 Hard
            self.assertEqual(loc["by_tier"]["Easy"]["resolved_pct"], 100.0)
            self.assertEqual(loc["by_tier"]["Medium"]["resolved_pct"], 0.0)
            self.assertEqual(loc["by_tier"]["Hard"]["resolved_pct"], 100.0)

            md = reclassify.format_markdown_report(manifest, records)
            self.assertIn("Easy (27)", md)
            self.assertIn("Medium (10)", md)
            self.assertIn("Hard (13)", md)


if __name__ == "__main__":
    unittest.main()
