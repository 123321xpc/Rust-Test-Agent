"""Tests for suites/common/eval_pool.py."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

POOL_PATH = Path(__file__).resolve().with_name("eval_pool.py")
spec = importlib.util.spec_from_file_location("suite_common_eval_pool", POOL_PATH)
eval_pool = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(eval_pool)


class EvalPoolTests(unittest.TestCase):
    def test_intra_process_concurrency_limit_and_status(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pool_dir = Path(tmpdir) / "pool"
            pool = eval_pool.SharedEvalSlotPool(pool_dir, max_workers=2, poll_interval=0.02)
            lock = threading.Lock()
            active = 0
            peak = 0
            completed = 0
            observed_while_busy = []

            def worker(idx: int) -> None:
                nonlocal active, peak, completed
                with pool.acquire({"agent": "single", "instance_id": f"task-{idx}"}):
                    with lock:
                        active += 1
                        peak = max(peak, active)
                        if active == 2:
                            observed_while_busy.append(len(eval_pool.inspect_active_slots(pool_dir)))
                    time.sleep(0.06)
                    with lock:
                        active -= 1
                        completed += 1

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()

            self.assertEqual(completed, 6)
            self.assertEqual(peak, 2)
            self.assertTrue(all(count <= 2 for count in observed_while_busy))
            self.assertEqual(eval_pool.inspect_active_slots(pool_dir), [])
            self.assertEqual(list(pool_dir.glob("*.meta.json")), [])

    def test_cross_process_shared_pool_limit_including_midrun_joiner(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pool_dir = root / "pool"
            markers_dir = root / "markers"
            markers_dir.mkdir()
            worker_script = root / "child_worker.py"
            worker_script.write_text(
                "\n".join([
                    "import importlib.util, json, os, sys, time",
                    "from pathlib import Path",
                    "pool_path, pool_dir, markers_dir, label, tasks_n = sys.argv[1:]",
                    "spec = importlib.util.spec_from_file_location('ep', pool_path)",
                    "ep = importlib.util.module_from_spec(spec)",
                    "spec.loader.exec_module(ep)",
                    "pool = ep.SharedEvalSlotPool(pool_dir, max_workers=2, poll_interval=0.02)",
                    "peak = 0",
                    "for i in range(int(tasks_n)):",
                    "    with pool.acquire({'agent': label, 'instance_id': f'{label}-{i}'}):",
                    "        m = Path(markers_dir) / f'{label}-{i}'",
                    "        m.write_text(str(os.getpid()), encoding='utf-8')",
                    "        try:",
                    "            count = len(list(Path(markers_dir).iterdir()))",
                    "            peak = max(peak, count)",
                    "            time.sleep(0.08)",
                    "        finally:",
                    "            m.unlink(missing_ok=True)",
                    "print(json.dumps({'label': label, 'peak': peak}))",
                ]),
                encoding="utf-8",
            )

            p1 = subprocess.Popen(
                [sys.executable, str(worker_script), str(POOL_PATH), str(pool_dir), str(markers_dir), "single", "4"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            # Join slightly after p1 has already started holding slots.
            time.sleep(0.05)
            p2 = subprocess.Popen(
                [sys.executable, str(worker_script), str(POOL_PATH), str(pool_dir), str(markers_dir), "dsh-impr", "4"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            out1, err1 = p1.communicate(timeout=20)
            out2, err2 = p2.communicate(timeout=20)
            self.assertEqual(p1.returncode, 0, err1)
            self.assertEqual(p2.returncode, 0, err2)
            res1 = json.loads(out1.strip())
            res2 = json.loads(out2.strip())
            self.assertLessEqual(res1["peak"], 2)
            self.assertLessEqual(res2["peak"], 2)
            self.assertEqual(eval_pool.inspect_active_slots(pool_dir), [])

    def test_killed_process_releases_slot_immediately(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pool_dir = root / "pool"
            holder_script = root / "holder.py"
            holder_script.write_text(
                "\n".join([
                    "import importlib.util, sys, time",
                    "pool_path, pool_dir = sys.argv[1:]",
                    "spec = importlib.util.spec_from_file_location('ep', pool_path)",
                    "ep = importlib.util.module_from_spec(spec)",
                    "spec.loader.exec_module(ep)",
                    "pool = ep.SharedEvalSlotPool(pool_dir, max_workers=1, poll_interval=0.02)",
                    "with pool.acquire({'agent': 'single', 'instance_id': 'holder-1'}):",
                    "    print('READY', flush=True)",
                    "    time.sleep(30)",
                ]),
                encoding="utf-8",
            )

            proc = subprocess.Popen(
                [sys.executable, str(holder_script), str(POOL_PATH), str(pool_dir)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdout is not None
                line = proc.stdout.readline().strip()
                self.assertEqual(line, "READY")
                active = eval_pool.inspect_active_slots(pool_dir)
                self.assertEqual(len(active), 1)
                self.assertEqual(active[0]["pid"], proc.pid)
                self.assertEqual(active[0]["instance_id"], "holder-1")
            finally:
                proc.kill()
                proc.wait(timeout=5)

            pool = eval_pool.SharedEvalSlotPool(pool_dir, max_workers=1, poll_interval=0.02)
            with pool.acquire({"agent": "dsh-impr", "instance_id": "new-1"}) as lease:
                self.assertEqual(lease.slot, 0)
                active = eval_pool.inspect_active_slots(pool_dir)
                self.assertEqual(len(active), 1)
                self.assertEqual(active[0]["instance_id"], "new-1")

            self.assertEqual(eval_pool.inspect_active_slots(pool_dir), [])

    def test_cli_status_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pool_dir = Path(tmpdir) / "pool"
            rc = eval_pool.main(["--status", "--pool-dir", str(pool_dir)])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
