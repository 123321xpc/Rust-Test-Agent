"""Offline integration tests for runner registration and RustForger optimizations."""

import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

RUNNER_PATH = Path(__file__).resolve().with_name("runner.py")
spec = importlib.util.spec_from_file_location("suite_common_runner", RUNNER_PATH)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

if importlib.util.find_spec("loguru") is None:
    sys.modules["loguru"] = types.SimpleNamespace(logger=mock.MagicMock())

RF_SRC = runner.AGENTS_DIR / "rustforger" / "src"
if str(RF_SRC) not in sys.path:
    sys.path.insert(0, str(RF_SRC))
import agent_api  # noqa: E402
import agent_utils  # noqa: E402


class RunnerBaselinesTests(unittest.TestCase):
    def test_new_baselines_registered_and_hashed(self):
        self.assertNotIn("locate", runner.AGENTS)
        self.assertNotIn("locate", runner.CONTAINER_BASELINE_AGENTS)
        self.assertFalse((runner.AGENTS_DIR / "locate").exists())
        for name in ("openhands", "agentless", "specrover", "dsh-impr"):
            self.assertIn(name, runner.AGENTS)
            self.assertIn(name, runner.CONTAINER_BASELINE_AGENTS)
            self.assertTrue((runner.AGENTS_DIR / name / "agent.py").is_file())
        hashes = runner.compute_agent_source_hashes(["openhands", "agentless", "specrover", "dsh-impr"])
        self.assertEqual(set(hashes), {"openhands", "agentless", "specrover", "dsh-impr"})
        self.assertTrue(all(len(v) == 64 for v in hashes.values()))

    def test_docker_base_applies_and_overrides_resource_limits(self):
        args = runner.docker_base({"image": "img"}, env={})
        self.assertEqual(args[args.index("--cpus") + 1], runner.DEFAULT_DOCKER_CPUS)
        self.assertEqual(args[args.index("--memory") + 1], runner.DEFAULT_DOCKER_MEMORY)
        self.assertEqual(args[args.index("--memory-swap") + 1], runner.DEFAULT_DOCKER_MEMORY)
        self.assertEqual(args[args.index("--pids-limit") + 1], runner.DEFAULT_DOCKER_PIDS_LIMIT)
        self.assertIn(f"CARGO_BUILD_JOBS={runner.DEFAULT_CARGO_BUILD_JOBS}", args)

        custom = runner.docker_base(
            {"image": "img"},
            env={
                "RUSTBENCH_DOCKER_CPUS": "4",
                "RUSTBENCH_DOCKER_MEMORY": "12g",
                "RUSTBENCH_DOCKER_MEMORY_SWAP": "16g",
                "RUSTBENCH_DOCKER_PIDS_LIMIT": "512",
                "RUSTBENCH_CARGO_BUILD_JOBS": "4",
            },
        )
        self.assertEqual(custom[custom.index("--cpus") + 1], "4")
        self.assertEqual(custom[custom.index("--memory") + 1], "12g")
        self.assertEqual(custom[custom.index("--memory-swap") + 1], "16g")
        self.assertEqual(custom[custom.index("--pids-limit") + 1], "512")
        self.assertIn("CARGO_BUILD_JOBS=4", custom)

        disabled = runner.docker_base(
            {"image": "img"},
            env={
                "RUSTBENCH_DOCKER_CPUS": "0",
                "RUSTBENCH_DOCKER_MEMORY": "",
                "RUSTBENCH_DOCKER_PIDS_LIMIT": "0",
                "RUSTBENCH_CARGO_BUILD_JOBS": "0",
            },
        )
        self.assertNotIn("--cpus", disabled)
        self.assertNotIn("--memory", disabled)
        self.assertNotIn("--memory-swap", disabled)
        self.assertNotIn("--pids-limit", disabled)
        self.assertFalse(any(a.startswith("CARGO_BUILD_JOBS=") for a in disabled))

    def test_docker_base_mounts_ro_registry_cache_and_package_locks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_root = Path(tmpdir) / "cargo-cache"
            cache_root.mkdir()
            args = runner.docker_base({"image": "img"}, env={"RUSTBENCH_CARGO_CACHE_ROOT": str(cache_root)})
            self.assertIn(f"{cache_root}/registry/cache:/root/.cargo/registry/cache:ro", args)
            self.assertIn(f"{cache_root}/.package-cache:/root/.cargo/.package-cache:rw", args)
            self.assertIn(f"{cache_root}/.package-cache-mutate:/root/.cargo/.package-cache-mutate:rw", args)
            self.assertTrue((cache_root / ".package-cache").is_file())
            self.assertTrue((cache_root / ".package-cache-mutate").is_file())

    def test_classify_instance_verdict_distinguishes_patch_apply_fail_from_eval_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            report = root / "report.json"
            test_output = root / "test_output.txt"
            status = {"agent_exit_code": 0, "error": None}
            pred = {"model_patch": "diff --git a/x b/x"}

            report.write_text(
                json.dumps({"id1": {"patch_successfully_applied": False, "resolved": False, "error": "Patch Apply Failed"}}),
                encoding="utf-8",
            )
            self.assertEqual(runner.classify_instance_verdict("id1", status, pred, report, test_output), "unresolved")

            report.write_text(
                json.dumps({"id1": {"patch_successfully_applied": True, "resolved": False, "error": "OOMKilled"}}),
                encoding="utf-8",
            )
            self.assertEqual(runner.classify_instance_verdict("id1", status, pred, report, test_output), "error")

            test_output.write_text("ok", encoding="utf-8")
            report.write_text(
                json.dumps({"id1": {"patch_successfully_applied": True, "resolved": True}}),
                encoding="utf-8",
            )
            self.assertEqual(runner.classify_instance_verdict("id1", status, pred, report, test_output), "resolved")

    def test_run_logged_timeout_removes_container(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "agent.log"
            rm_calls = []

            def fake_run(cmd, **kwargs):
                rm_calls.append(cmd)
                return mock.Mock(returncode=0)

            with mock.patch.object(runner.subprocess, "Popen") as mock_popen, mock.patch.object(
                runner.subprocess, "run", side_effect=fake_run
            ):
                proc = mock.Mock()
                proc.pid = 12345
                proc.wait.side_effect = [runner.subprocess.TimeoutExpired(["docker"], 1), 0]
                mock_popen.return_value = proc
                with mock.patch.object(runner.os, "killpg", create=True), mock.patch.object(
                    runner.os, "getpgid", return_value=12345, create=True
                ):
                    rc, _ = runner.run_logged(
                        ["docker", "run"], log_path, Path(tmpdir), env={}, timeout=1, container_name="ctr-1"
                    )
            self.assertEqual(rc, 124)
            self.assertIn("timed out after 1 seconds", log_path.read_text(encoding="utf-8"))
            self.assertEqual(
                rm_calls,
                [["docker", "-H", "unix:///var/run/docker.sock", "rm", "-f", "ctr-1"]],
            )

    def test_run_rustforger_uses_in_place_testbed_and_cargo_exclude(self):
        captured = {}

        def fake_run_logged(args, log_path, cwd, env, **kwargs):
            captured["args"] = args
            return 0, 0.1

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
            runner, "DATA_DIR", Path(tmpdir)
        ), mock.patch.object(runner, "run_logged", side_effect=fake_run_logged):
            (Path(tmpdir) / "rb_all_bug_report.json").write_text(
                json.dumps({"clap-rs__clap-1": "bug"}), encoding="utf-8"
            )
            task_dir = Path(tmpdir) / "task"
            task_dir.mkdir()
            rc, _, _ = runner.run_rustforger(
                {"instance_id": "clap-rs__clap-1", "repo": "clap-rs/clap", "image": "img"},
                {},
                task_dir,
                env={},
            )
        self.assertEqual(rc, 0)
        args = captured["args"]
        self.assertIn("RUSTFORGER_WORKSPACE=/testbed", args)
        self.assertIn(f"{runner.AGENTS_DIR / 'shared'}:/RTAgent/shared:ro", args)
        script = args[args.index("-c") + 1]
        self.assertNotIn("cp -a /testbed", script)
        self.assertIn("/.cargo/", script)
        self.assertIn(".git/info/exclude", script)

    def test_child_env_and_docker_base_wire_fallback_proxy(self):
        home = str(Path.home())
        base_env = {"HOME": home, "USERPROFILE": home}
        self.assertEqual(runner.DEFAULT_FALLBACK_PROXY, "http://127.0.0.1:11322")
        self.assertEqual(runner.PROXY, "http://127.0.0.1:11322")
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
            runner, "ROOT", Path(tmpdir)
        ), mock.patch.object(runner, "HOST_ROOT", Path(tmpdir)):
            (Path(tmpdir) / ".env").write_text("", encoding="utf-8")
            with mock.patch.dict(os.environ, base_env, clear=True):
                with mock.patch.object(runner, "probe_proxy", return_value=True):
                    auto_env = runner.child_env("auto")
                    self.assertEqual(auto_env["HTTP_PROXY"], "http://127.0.0.1:11322")
                    self.assertEqual(auto_env["NETWORK_PROXY"], "http://127.0.0.1:11322")
                    self.assertEqual(auto_env["RUSTBENCH_FALLBACK_PROXY"], "http://127.0.0.1:11322")
                    self.assertEqual(auto_env["RUSTBENCH_STRICT_PROXY"], "")
                    docker_args = runner.docker_base({"image": "img"}, env=auto_env)
                    self.assertIn("HTTP_PROXY=http://127.0.0.1:11322", docker_args)
                    self.assertIn("RUSTBENCH_FALLBACK_PROXY=http://127.0.0.1:11322", docker_args)

                with mock.patch.object(runner, "probe_proxy", return_value=False):
                    fallback_direct_env = runner.child_env("auto")
                    self.assertEqual(fallback_direct_env["HTTP_PROXY"], "")
                    self.assertEqual(fallback_direct_env["NETWORK_PROXY"], "")
                    self.assertEqual(fallback_direct_env["RUSTBENCH_FALLBACK_PROXY"], "")

                direct_env = runner.child_env("direct")
                self.assertEqual(direct_env["HTTP_PROXY"], "")
                self.assertEqual(direct_env["NETWORK_PROXY"], "")
                self.assertEqual(direct_env["RUSTBENCH_FALLBACK_PROXY"], "")

                proxy_env = runner.child_env("proxy")
                self.assertEqual(proxy_env["HTTP_PROXY"], runner.PROXY)
                self.assertEqual(proxy_env["RUSTBENCH_FALLBACK_PROXY"], "")
                self.assertEqual(proxy_env["RUSTBENCH_STRICT_PROXY"], "1")

            with mock.patch.dict(os.environ, {**base_env, "RUSTBENCH_FALLBACK_PROXY": ""}, clear=True):
                disabled_env = runner.child_env("auto")
                self.assertEqual(disabled_env["HTTP_PROXY"], "")
                self.assertEqual(disabled_env["RUSTBENCH_FALLBACK_PROXY"], "")

            with mock.patch.object(runner, "probe_proxy", return_value=False):
                degraded = runner._resolve_runtime_proxy_env({
                    "HTTP_PROXY": "http://127.0.0.1:11322",
                    "NETWORK_PROXY": "http://127.0.0.1:11322",
                    "RUSTBENCH_FALLBACK_PROXY": "http://127.0.0.1:11322",
                    "RUSTBENCH_STRICT_PROXY": "",
                })
                self.assertEqual(degraded["HTTP_PROXY"], "")
                self.assertEqual(degraded["NETWORK_PROXY"], "")
                self.assertEqual(degraded["RUSTBENCH_FALLBACK_PROXY"], "")

        hashes = runner.compute_agent_source_hashes(["RustForger", "swe-agent"])
        self.assertEqual(set(hashes), {"RustForger", "swe-agent"})

    def test_agent_utils_workspace_env_override(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bug_file = Path(tmpdir) / "rb_all_bug_report.json"
            bug_file.write_text(json.dumps({"clap-rs__clap-1": "bug"}), encoding="utf-8")
            with mock.patch.dict(os.environ, {"RUSTBENCH_DATA_DIR": tmpdir}, clear=False):
                os.environ.pop("RUSTFORGER_WORKSPACE", None)
                _, default_ws = agent_utils.get_instance_info("clap-rs__clap-1")
                self.assertEqual(default_ws, "/workspace/clap-rs__clap__0.1")
                with mock.patch.dict(os.environ, {"RUSTFORGER_WORKSPACE": "/testbed"}):
                    _, override_ws = agent_utils.get_instance_info("clap-rs__clap-1")
                    self.assertEqual(override_ws, "/testbed")

    def test_agent_api_trace_keep_deps_and_task_report_cleanup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            test_proj = root / "test_proj"
            target_proj = root / "target_proj"
            extra_crate = root / "workspace" / "subcrate"
            for d in (test_proj, target_proj, extra_crate / "src"):
                d.mkdir(parents=True, exist_ok=True)
            (test_proj / "Cargo.toml").write_text("[package]\nname='t'\n", encoding="utf-8")
            (target_proj / "Cargo.toml").write_text("[package]\nname='x'\n", encoding="utf-8")
            (extra_crate / "Cargo.toml").write_text("[package]\nname='s'\n", encoding="utf-8")
            src_rs = extra_crate / "src" / "lib.rs"
            src_rs.write_text("pub fn f() {}\n", encoding="utf-8")

            agent_api._TRACED_PROJECTS.clear()
            with mock.patch.object(agent_api, "api_execute_bash", return_value="ok") as mock_bash:
                res = agent_api.api_trace(
                    {
                        "test_project": str(test_proj),
                        "target_project": str(target_proj),
                        "instrument": [f"{src_rs}:f"],
                        "output": str(root / "trace.json"),
                        "exec": "cargo run",
                    }
                )
            self.assertEqual(res, "ok")
            cmd = mock_bash.call_args[0][0]
            self.assertIn("--clean --keep-deps", cmd)
            self.assertNotIn("--force", cmd)
            expected_dirs = {
                os.path.abspath(str(test_proj)),
                os.path.abspath(str(target_proj)),
                os.path.abspath(str(extra_crate)),
            }
            self.assertEqual(agent_api._TRACED_PROJECTS, expected_dirs)

            clean_calls = []

            def fake_run(cmd_args, **kwargs):
                clean_calls.append(cmd_args)
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.object(agent_api.subprocess, "run", side_effect=fake_run):
                agent_api.api_task_report(
                    {"task_modify_files": "", "task_analysis": "ok", "task_resolve_success": "True"}
                )
            self.assertEqual(
                clean_calls,
                [["trace_cli", "clean", "-d", d] for d in sorted(expected_dirs)],
            )
            self.assertEqual(agent_api._TRACED_PROJECTS, set())

    def test_resolve_api_env_supports_aliyun_profile(self):
        env = {
            "ALIYUN_BASE_URL": "https://aliyun.example/v1",
            "ALIYUN_API_KEY": "aliyun-key",
            "ALIYUN_MODEL": "aliyun-model",
        }
        self.assertEqual(runner.resolve_api_env(env, api="aliyun"), "aliyun")
        self.assertEqual(env["BASE_URL"], "https://aliyun.example/v1")
        self.assertEqual(env["API_KEY"], "aliyun-key")
        self.assertEqual(env["MODEL"], "aliyun-model")
        with self.assertRaisesRegex(ValueError, "--api must be one of yj, aliyun, ollama2"):
            runner.resolve_api_env(env, api="ollama1")

    def test_rustforger_problem_statement_fallback_and_diff_filtering(self):
        captured = {}

        def fake_run_logged(args, log_path, cwd, env, **kwargs):
            captured["args"] = args
            task_log = Path(log_path).parent / "log"
            (task_log / "rustforger_log_new__repo-1.json").write_text(
                json.dumps({
                    "task_report": {
                        "task_modify_files_diff": {
                            "src/a.rs": "No changes detected by git (file is tracked but unchanged)",
                            "src/b.rs": "diff --git a/src/b.rs b/src/b.rs\n--- a/src/b.rs\n+++ b/src/b.rs\n@@ -1 +1 @@\n-a\n+b\n",
                        }
                    }
                }),
                encoding="utf-8",
            )
            return 0, 0.2

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
            runner, "DATA_DIR", Path(tmpdir)
        ), mock.patch.object(runner, "run_logged", side_effect=fake_run_logged):
            (Path(tmpdir) / "rb_all_bug_report.json").write_text("{}", encoding="utf-8")
            task_dir = Path(tmpdir) / "task"
            task_dir.mkdir()
            rc, _, patch = runner.run_rustforger(
                {"instance_id": "new__repo-1", "repo": "new/repo", "image": "img"},
                {"problem_statement": "Issue body fallback"},
                task_dir,
                env={"RUSTBENCH_CARGO_CACHE_ROOT": "/tmp/cc"},
            )
            self.assertEqual(rc, 0)
            self.assertNotIn("No changes detected", patch)
            self.assertIn("diff --git a/src/b.rs b/src/b.rs", patch)
            self.assertEqual(
                json.loads((task_dir / "data" / "rb_all_bug_report.json").read_text(encoding="utf-8")),
                {"new__repo-1": "Issue body fallback"},
            )
            self.assertIn("CARGO_NET_OFFLINE=true", captured["args"])

    def test_needs_evaluation_detects_missing_or_infra_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            report = root / "report.json"
            out = root / "test_output.txt"
            preds = {"id1": {"model_patch": "diff"}}
            self.assertTrue(runner._needs_evaluation("id1", preds, report, out))
            report.write_text(json.dumps({"id1": {"resolved": False, "infra_error": True}}), encoding="utf-8")
            out.write_text("timeout", encoding="utf-8")
            self.assertTrue(runner._needs_evaluation("id1", preds, report, out))
            report.write_text(json.dumps({"id1": {"resolved": False}}), encoding="utf-8")
            self.assertFalse(runner._needs_evaluation("id1", preds, report, out))

    def test_eval_workers_and_parse_agents_helpers(self):
        self.assertEqual(runner.DEFAULT_EVAL_WORKERS, 5)
        self.assertEqual(runner.resolve_eval_workers({}, None), 5)
        self.assertEqual(runner.resolve_eval_workers({"RUSTBENCH_EVAL_WORKERS": "4"}, None), 4)
        self.assertEqual(runner.resolve_eval_workers({"RUSTBENCH_EVAL_WORKERS": "4"}, 7), 7)
        with self.assertRaises(ValueError):
            runner.resolve_eval_workers({"RUSTBENCH_EVAL_WORKERS": "0"}, None)

        self.assertEqual(runner.parse_agents_arg(["single,dsh-impr"]), ["single", "dsh-impr"])
        self.assertEqual(runner.parse_agents_arg(["single", "dsh-impr,single"]), ["single", "dsh-impr"])
        self.assertEqual(runner.parse_agents_arg(["all"]), list(runner.AGENTS))
        with self.assertRaises(ValueError):
            runner.parse_agents_arg(["unknown-agent"])

        self.assertEqual(runner.resolve_agent_workers({}, "dsh-impr", None), 2)
        self.assertEqual(runner.resolve_agent_workers({}, "single", None), 1)
        self.assertEqual(runner.resolve_agent_workers({}, "normal", None), 1)
        self.assertEqual(runner.resolve_agent_workers({"RUSTBENCH_AGENT_WORKERS": "3"}, "dsh-impr", None), 3)
        self.assertEqual(runner.resolve_agent_workers({"RUSTBENCH_AGENT_WORKERS": "3"}, "single", None), 3)
        self.assertEqual(runner.resolve_agent_workers({"RUSTBENCH_AGENT_WORKERS": "3"}, "dsh-impr", 1), 1)
        with self.assertRaises(ValueError):
            runner.resolve_agent_workers({"RUSTBENCH_AGENT_WORKERS": "0"}, "dsh-impr", None)
        with self.assertRaises(ValueError):
            runner.resolve_agent_workers({}, "dsh-impr", 0)

    def test_main_streams_evaluation_while_fixing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            suite_dir = root / "suite"
            data_dir = root / "data"
            harness_dir = root / "Rust-bench"
            pool_dir = root / "eval-pool"
            suite_dir.mkdir()
            data_dir.mkdir()
            harness_dir.mkdir()
            tasks = [
                {"instance_id": "repo__one-1", "repo": "repo/one", "image": "img1", "rust_toolchain": "1.70.0"},
                {"instance_id": "repo__two-2", "repo": "repo/two", "image": "img2", "rust_toolchain": "1.70.0"},
            ]
            (suite_dir / "manifest.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
            (data_dir / "rustbench-all.jsonl").write_text(
                "\n".join(json.dumps({**t, "problem_statement": "bug"}) for t in tasks) + "\n",
                encoding="utf-8",
            )
            events = []
            events_lock = threading.Lock()
            eval_one_started = threading.Event()

            def fake_run_baseline(agent, task, row, folder, env, *, configs=None):
                iid = task["instance_id"]
                if iid == "repo__two-2":
                    # Proves task 1 enters the eval pool before task 2 finishes fixing.
                    self.assertTrue(eval_one_started.wait(timeout=5), "task 1 did not enter eval while task 2 was fixing")
                with events_lock:
                    events.append(("fix_done", iid))
                return 0, 0.1, f"diff --git a/{iid} b/{iid}\n"

            def fake_evaluate_instance(agent, task, prediction, folder, task_dir, run_id, env, timeout, *, retry_infra_errors=True):
                iid = task["instance_id"]
                with events_lock:
                    events.append(("eval_start", iid))
                if iid == "repo__one-1":
                    eval_one_started.set()
                rdir = harness_dir / "logs/run_evaluation" / run_id / agent / iid
                rdir.mkdir(parents=True, exist_ok=True)
                (rdir / "report.json").write_text(
                    json.dumps({iid: {"patch_successfully_applied": True, "resolved": True}}),
                    encoding="utf-8",
                )
                (rdir / "test_output.txt").write_text("ok", encoding="utf-8")
                (task_dir / "evaluation.log").write_text(f"evaluated {iid}\n", encoding="utf-8")
                return 0

            def fake_finalize(agent, eval_tasks, folder, run_id, env):
                with events_lock:
                    events.append(("finalize", [t["instance_id"] for t in eval_tasks]))
                return 0

            with (
                mock.patch.object(runner, "DATA_DIR", data_dir),
                mock.patch.object(runner, "HARNESS", harness_dir),
                mock.patch.object(runner, "child_env", return_value={"MODEL": "m", "API_LIMIT": "150"}),
                mock.patch.object(runner, "resolve_api_env", return_value="aliyun"),
                mock.patch.object(runner, "resolve_api_limit", return_value=150),
                mock.patch.object(runner, "preflight"),
                mock.patch.object(runner, "compute_agent_source_hashes", return_value={"single": "a" * 64}),
                mock.patch.object(runner, "run_baseline", side_effect=fake_run_baseline),
                mock.patch.object(runner, "evaluate_instance", side_effect=fake_evaluate_instance),
                mock.patch.object(runner, "finalize_eval_report", side_effect=fake_finalize),
                mock.patch.object(runner.subprocess, "check_output", return_value="sha256:abc\n"),
                mock.patch.object(sys, "argv", ["run.py", "--agent", "single", "--api", "aliyun", "--eval-pool-dir", str(pool_dir)]),
            ):
                rc = runner.main(suite_dir=suite_dir, set_name="testset10")

            self.assertEqual(rc, 0)
            self.assertLess(events.index(("eval_start", "repo__one-1")), events.index(("fix_done", "repo__two-2")))
            self.assertEqual(events[-1], ("finalize", ["repo__one-1", "repo__two-2"]))
            run_dirs = list((suite_dir / "runs").iterdir())
            self.assertEqual(len(run_dirs), 1)
            meta = json.loads((run_dirs[0] / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["eval_workers"], 5)
            self.assertEqual(meta["max_workers"], 5)
            self.assertEqual(meta["eval_mode"], "streaming")
            summary = json.loads((run_dirs[0] / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["single"]["counts"]["resolved"], 2)
            eval_status = json.loads((run_dirs[0] / "single" / "eval_status.json").read_text(encoding="utf-8"))
            self.assertEqual([item["verdict"] for item in eval_status], ["resolved", "resolved"])

    def test_main_multi_agent_and_midrun_joiner_share_eval_pool_limit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            suite_dir = root / "suite"
            data_dir = root / "data"
            harness_dir = root / "Rust-bench"
            pool_dir = root / "eval-pool"
            suite_dir.mkdir()
            data_dir.mkdir()
            harness_dir.mkdir()
            tasks = [
                {"instance_id": "repo__one-1", "repo": "repo/one", "image": "img1", "rust_toolchain": "1.70.0"},
                {"instance_id": "repo__two-2", "repo": "repo/two", "image": "img2", "rust_toolchain": "1.70.0"},
                {"instance_id": "repo__three-3", "repo": "repo/three", "image": "img3", "rust_toolchain": "1.70.0"},
            ]
            (suite_dir / "manifest.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
            (data_dir / "rustbench-all.jsonl").write_text(
                "\n".join(json.dumps({**t, "problem_statement": "bug"}) for t in tasks) + "\n",
                encoding="utf-8",
            )

            counter_lock = threading.Lock()
            active_evals = 0
            peak_evals = 0
            first_eval_entered = threading.Event()
            external_errors = []

            def external_midrun_joiner():
                nonlocal active_evals, peak_evals
                try:
                    self.assertTrue(first_eval_entered.wait(timeout=5))
                    ext_pool = runner.SharedEvalSlotPool(pool_dir, max_workers=2, poll_interval=0.01)
                    for idx in range(2):
                        with ext_pool.acquire({"agent": "external", "instance_id": f"ext-{idx}"}):
                            with counter_lock:
                                active_evals += 1
                                peak_evals = max(peak_evals, active_evals)
                            time.sleep(0.05)
                            with counter_lock:
                                active_evals -= 1
                except Exception as exc:
                    external_errors.append(exc)

            def fake_run_baseline(agent, task, row, folder, env, *, configs=None):
                return 0, 0.05, f"diff --git a/{task['instance_id']} b/{task['instance_id']}\n"

            def fake_evaluate_instance(agent, task, prediction, folder, task_dir, run_id, env, timeout, *, retry_infra_errors=True):
                nonlocal active_evals, peak_evals
                iid = task["instance_id"]
                with counter_lock:
                    active_evals += 1
                    peak_evals = max(peak_evals, active_evals)
                first_eval_entered.set()
                time.sleep(0.05)
                rdir = harness_dir / "logs/run_evaluation" / run_id / agent / iid
                rdir.mkdir(parents=True, exist_ok=True)
                (rdir / "report.json").write_text(
                    json.dumps({iid: {"patch_successfully_applied": True, "resolved": True}}),
                    encoding="utf-8",
                )
                (rdir / "test_output.txt").write_text("ok", encoding="utf-8")
                with counter_lock:
                    active_evals -= 1
                return 0

            joiner = threading.Thread(target=external_midrun_joiner)
            joiner.start()
            with (
                mock.patch.object(runner, "DATA_DIR", data_dir),
                mock.patch.object(runner, "HARNESS", harness_dir),
                mock.patch.object(runner, "child_env", return_value={"MODEL": "m", "API_LIMIT": "150"}),
                mock.patch.object(runner, "resolve_api_env", return_value="aliyun"),
                mock.patch.object(runner, "resolve_api_limit", return_value=150),
                mock.patch.object(runner, "preflight"),
                mock.patch.object(runner, "compute_agent_source_hashes", return_value={"single": "a" * 64, "dsh-impr": "b" * 64}),
                mock.patch.object(runner, "run_baseline", side_effect=fake_run_baseline),
                mock.patch.object(runner, "evaluate_instance", side_effect=fake_evaluate_instance),
                mock.patch.object(runner, "finalize_eval_report", return_value=0),
                mock.patch.object(runner.subprocess, "check_output", return_value="sha256:abc\n"),
                mock.patch.object(
                    sys, "argv",
                    ["run.py", "--agent", "single,dsh-impr", "--api", "aliyun", "--eval-workers", "2", "--eval-pool-dir", str(pool_dir)],
                ),
            ):
                rc = runner.main(suite_dir=suite_dir, set_name="testset10")
            joiner.join(timeout=10)

            self.assertEqual(external_errors, [])
            self.assertEqual(rc, 0)
            self.assertLessEqual(peak_evals, 2)
            run_dirs = list((suite_dir / "runs").iterdir())
            summary = json.loads((run_dirs[0] / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(set(summary), {"single", "dsh-impr"})
            self.assertEqual(summary["single"]["counts"]["resolved"], 3)
            self.assertEqual(summary["dsh-impr"]["counts"]["resolved"], 3)

    def test_resume_queues_infra_error_eval_immediately_and_api_5xx_drains_inflight(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            suite_dir = root / "suite"
            data_dir = root / "data"
            harness_dir = root / "Rust-bench"
            pool_dir = root / "eval-pool"
            suite_dir.mkdir()
            data_dir.mkdir()
            harness_dir.mkdir()
            tasks = [
                {"instance_id": "repo__one-1", "repo": "repo/one", "image": "img1", "rust_toolchain": "1.70.0"},
                {"instance_id": "repo__two-2", "repo": "repo/two", "image": "img2", "rust_toolchain": "1.70.0"},
                {"instance_id": "repo__three-3", "repo": "repo/three", "image": "img3", "rust_toolchain": "1.70.0"},
                {"instance_id": "repo__four-4", "repo": "repo/four", "image": "img4", "rust_toolchain": "1.70.0"},
            ]
            (suite_dir / "manifest.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
            (data_dir / "rustbench-all.jsonl").write_text(
                "\n".join(json.dumps({**t, "problem_statement": "bug"}) for t in tasks) + "\n",
                encoding="utf-8",
            )

            run_id = "testset10_resume_01"
            run_dir = suite_dir / "runs" / run_id
            agent_dir = run_dir / "single"
            agent_dir.mkdir(parents=True)
            (run_dir / "manifest.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
            (run_dir / "run_metadata.json").write_text(
                json.dumps({"instances": [t["instance_id"] for t in tasks], "agent_source_sha256": {"single": "a" * 64}}),
                encoding="utf-8",
            )
            (agent_dir / "predictions.jsonl").write_text(
                "\n".join(
                    json.dumps({"instance_id": iid, "model_name_or_path": "single", "model_patch": f"diff {iid}"})
                    for iid in ("repo__one-1", "repo__two-2")
                ) + "\n",
                encoding="utf-8",
            )
            (agent_dir / "agent_status.json").write_text(
                json.dumps([
                    {"instance_id": iid, "agent_exit_code": 0, "seconds": 0.1, "patch_bytes": 10, "error": None}
                    for iid in ("repo__one-1", "repo__two-2")
                ]),
                encoding="utf-8",
            )
            eval_id = f"{run_id}_single"
            r1 = harness_dir / "logs/run_evaluation" / eval_id / "single" / "repo__one-1"
            r1.mkdir(parents=True)
            (r1 / "report.json").write_text(json.dumps({"repo__one-1": {"resolved": True}}), encoding="utf-8")
            (r1 / "test_output.txt").write_text("ok", encoding="utf-8")
            r2 = harness_dir / "logs/run_evaluation" / eval_id / "single" / "repo__two-2"
            r2.mkdir(parents=True)
            (r2 / "report.json").write_text(json.dumps({"repo__two-2": {"resolved": False, "infra_error": True}}), encoding="utf-8")

            fixed = []
            evaluated = []
            r2_eval_started = threading.Event()
            release_r2_eval = threading.Event()

            def fake_run_baseline(agent, task, row, folder, env, *, configs=None):
                iid = task["instance_id"]
                fixed.append(iid)
                if iid == "repo__three-3":
                    # repo__two-2 (infra_error) must already be queued for eval before repo__three-3 finishes fixing.
                    self.assertTrue(r2_eval_started.wait(timeout=5))
                    release_r2_eval.set()
                    return runner.API_SERVER_ERROR_EXIT_CODE, 0.1, ""
                return 0, 0.1, "diff"

            def fake_evaluate_instance(agent, task, prediction, folder, task_dir, run_id, env, timeout, *, retry_infra_errors=True):
                iid = task["instance_id"]
                if iid == "repo__two-2":
                    r2_eval_started.set()
                    self.assertTrue(release_r2_eval.wait(timeout=5))
                evaluated.append(iid)
                rdir = harness_dir / "logs/run_evaluation" / run_id / agent / iid
                rdir.mkdir(parents=True, exist_ok=True)
                (rdir / "report.json").write_text(
                    json.dumps({iid: {"patch_successfully_applied": True, "resolved": True}}),
                    encoding="utf-8",
                )
                (rdir / "test_output.txt").write_text("ok", encoding="utf-8")
                return 0

            with (
                mock.patch.object(runner, "DATA_DIR", data_dir),
                mock.patch.object(runner, "HARNESS", harness_dir),
                mock.patch.object(runner, "child_env", return_value={"MODEL": "m", "API_LIMIT": "150"}),
                mock.patch.object(runner, "resolve_api_env", return_value="aliyun"),
                mock.patch.object(runner, "resolve_api_limit", return_value=150),
                mock.patch.object(runner, "preflight"),
                mock.patch.object(runner, "compute_agent_source_hashes", return_value={"single": "a" * 64}),
                mock.patch.object(runner, "run_baseline", side_effect=fake_run_baseline),
                mock.patch.object(runner, "evaluate_instance", side_effect=fake_evaluate_instance),
                mock.patch.object(sys, "argv", ["run.py", "--agent", "single", "--resume", str(run_dir), "--eval-pool-dir", str(pool_dir)]),
            ):
                rc = runner.main(suite_dir=suite_dir, set_name="testset10")

            self.assertEqual(rc, runner.API_SERVER_ERROR_EXIT_CODE)
            self.assertEqual(fixed, ["repo__three-3"])
            self.assertEqual(evaluated, ["repo__two-2"])
            self.assertFalse((run_dir / "summary.json").exists())
            eval_status = json.loads((agent_dir / "eval_status.json").read_text(encoding="utf-8"))
            self.assertEqual([x["instance_id"] for x in eval_status], ["repo__two-2"])

    def test_preflight_eval_network_online_vs_offline_and_stale_cache_detection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".env").write_text("", encoding="utf-8")
            (root / "cargo-cache").mkdir()
            (root / "cargo-cache" / "cache-manifest.json").write_text(
                json.dumps({
                    "version": 1,
                    "tasks": {
                        "repo__one-1": {"status": "offline_verified", "image_id": "sha256:old"},
                    },
                }),
                encoding="utf-8",
            )
            harness_dir = root / "Rust-bench"
            (harness_dir / "swebench/harness/logs").mkdir(parents=True)
            (harness_dir / "swebench/harness/logs/config.json").write_text("{}", encoding="utf-8")
            (harness_dir / "swebench/harness/resolve_image.py").write_text(
                "def resolve_instance_image_key(row, config_path=None): return 'img1'\n",
                encoding="utf-8",
            )
            agents_dir = root / "agents"
            (agents_dir / "single").mkdir(parents=True)
            (agents_dir / "single" / "agent.py").write_text("# ok\n", encoding="utf-8")
            py_bin = root / "python"
            py_bin.write_text("", encoding="utf-8")

            tasks = [{"instance_id": "repo__one-1", "base_commit": "abc", "image": "img1"}]
            rows = {"repo__one-1": {"instance_id": "repo__one-1", "base_commit": "abc"}}

            with (
                mock.patch.dict(sys.modules, {
                    "swebench.harness.resolve_image": types.SimpleNamespace(
                        resolve_instance_image_key=lambda row, config_path=None: "img1"
                    )
                }),
                mock.patch.object(runner, "ROOT", root),
                mock.patch.object(runner, "HOST_ROOT", root),
                mock.patch.object(runner, "HARNESS", harness_dir),
                mock.patch.object(runner, "AGENTS_DIR", agents_dir),
                mock.patch.object(runner, "PYTHON", py_bin),
                mock.patch.object(runner, "SET_NAME", "testset"),
                mock.patch.object(runner.subprocess, "run", return_value=mock.Mock(returncode=0)),
                mock.patch.object(runner.subprocess, "check_output", return_value="sha256:new\n"),
            ):
                # Online mode passes even if image_id changed in cache-manifest.json
                runner.preflight(tasks, rows, ["single"], {"RUSTBENCH_EVAL_NETWORK_MODE": "host"})
                # Offline mode rejects stale image_id
                with self.assertRaisesRegex(RuntimeError, "stale offline Cargo cache"):
                    runner.preflight(tasks, rows, ["single"], {"RUSTBENCH_EVAL_NETWORK_MODE": "none"})

    def test_main_dsh_impr_defaults_to_two_parallel_workers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            suite_dir = root / "suite"
            data_dir = root / "data"
            harness_dir = root / "Rust-bench"
            pool_dir = root / "eval-pool"
            suite_dir.mkdir()
            data_dir.mkdir()
            harness_dir.mkdir()
            tasks = [
                {"instance_id": "repo__one-1", "repo": "repo/one", "image": "img1", "rust_toolchain": "1.70.0"},
                {"instance_id": "repo__two-2", "repo": "repo/two", "image": "img2", "rust_toolchain": "1.70.0"},
                {"instance_id": "repo__three-3", "repo": "repo/three", "image": "img3", "rust_toolchain": "1.70.0"},
            ]
            (suite_dir / "manifest.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
            (data_dir / "rustbench-all.jsonl").write_text(
                "\n".join(json.dumps({**t, "problem_statement": "bug"}) for t in tasks) + "\n",
                encoding="utf-8",
            )

            lock = threading.Lock()
            active = 0
            peak = 0
            pair_barrier = threading.Barrier(2, timeout=5)
            barrier_used = False

            def fake_run_baseline(agent, task, row, folder, env, *, configs=None):
                nonlocal active, peak, barrier_used
                with lock:
                    active += 1
                    peak = max(peak, active)
                    need_wait = not barrier_used
                    if active == 2:
                        barrier_used = True
                if need_wait:
                    pair_barrier.wait()
                with lock:
                    active -= 1
                return 0, 0.1, f"diff --git a/{task['instance_id']} b/{task['instance_id']}\n"

            def fake_evaluate_instance(agent, task, prediction, folder, task_dir, run_id, env, timeout, *, retry_infra_errors=True):
                iid = task["instance_id"]
                rdir = harness_dir / "logs/run_evaluation" / run_id / agent / iid
                rdir.mkdir(parents=True, exist_ok=True)
                (rdir / "report.json").write_text(
                    json.dumps({iid: {"patch_successfully_applied": True, "resolved": True}}),
                    encoding="utf-8",
                )
                (rdir / "test_output.txt").write_text("ok", encoding="utf-8")
                return 0

            with (
                mock.patch.object(runner, "DATA_DIR", data_dir),
                mock.patch.object(runner, "HARNESS", harness_dir),
                mock.patch.object(runner, "child_env", return_value={"MODEL": "m", "API_LIMIT": "150"}),
                mock.patch.object(runner, "resolve_api_env", return_value="yj"),
                mock.patch.object(runner, "resolve_api_limit", return_value=150),
                mock.patch.object(runner, "preflight"),
                mock.patch.object(runner, "compute_agent_source_hashes", return_value={"dsh-impr": "a" * 64}),
                mock.patch.object(runner, "run_baseline", side_effect=fake_run_baseline),
                mock.patch.object(runner, "evaluate_instance", side_effect=fake_evaluate_instance),
                mock.patch.object(runner, "finalize_eval_report", return_value=0),
                mock.patch.object(runner.subprocess, "check_output", return_value="sha256:abc\n"),
                mock.patch.object(sys, "argv", ["run.py", "--agent", "dsh-impr", "--eval-pool-dir", str(pool_dir)]),
            ):
                rc = runner.main(suite_dir=suite_dir, set_name="testset10")

            self.assertEqual(rc, 0)
            self.assertEqual(peak, 2)
            run_dirs = list((suite_dir / "runs").iterdir())
            meta = json.loads((run_dirs[0] / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["agent_workers"], 2)


if __name__ == "__main__":
    unittest.main()
