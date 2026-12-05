"""Offline integration tests for runner registration and RustForger optimizations."""

import importlib.util
import json
import os
import sys
import tempfile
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
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
            runner, "ROOT", Path(tmpdir)
        ), mock.patch.object(runner, "HOST_ROOT", Path(tmpdir)):
            (Path(tmpdir) / ".env").write_text("", encoding="utf-8")
            with mock.patch.dict(os.environ, base_env, clear=True):
                direct_env = runner.child_env("direct")
                self.assertEqual(direct_env["HTTP_PROXY"], "")
                self.assertEqual(direct_env["NETWORK_PROXY"], "")
                self.assertEqual(direct_env["RUSTBENCH_FALLBACK_PROXY"], runner.DEFAULT_FALLBACK_PROXY)
                docker_args = runner.docker_base({"image": "img"}, env=direct_env)
                self.assertIn(f"RUSTBENCH_FALLBACK_PROXY={runner.DEFAULT_FALLBACK_PROXY}", docker_args)

                proxy_env = runner.child_env("proxy")
                self.assertEqual(proxy_env["HTTP_PROXY"], runner.PROXY)
                self.assertEqual(proxy_env["RUSTBENCH_FALLBACK_PROXY"], "")

            with mock.patch.dict(os.environ, {**base_env, "RUSTBENCH_FALLBACK_PROXY": ""}, clear=True):
                disabled_env = runner.child_env("direct")
                self.assertEqual(disabled_env["RUSTBENCH_FALLBACK_PROXY"], "")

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


if __name__ == "__main__":
    unittest.main()
