"""Offline tests for the OpenHands CodeActAgent baseline."""

import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "shared"


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SUPPORT = _load("shared_baseline_support", SHARED / "baseline_support.py")
OH_AGENT = _load("test_oh_agent", HERE / "agent.py")
OH_TOOLS = _load("openhands_tools", HERE / "tools.py")
OH_PROMPTS = _load("openhands_prompts", HERE / "prompts.py")


class OpenHandsTests(unittest.TestCase):
    def test_prompts_render_without_jinja_markers(self):
        sys_p = OH_PROMPTS.build_system_prompt()
        self.assertIn("OpenHands agent", sys_p)
        self.assertNotIn("security_risk_assessment.j2", sys_p)
        init_p = OH_PROMPTS.build_initial_prompt(Path("/tmp/demo"), "Fix bug", {"rustc": "rustc 1.70.0", "cargo": "cargo 1.70.0", "source": "benchmark"})
        self.assertIn("Rust code repository", init_p)
        self.assertIn("Fix bug", init_p)

    def test_str_replace_editor_and_test_file_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            (repo / "src").mkdir(parents=True)
            (repo / "tests").mkdir(parents=True)
            (repo / "src" / "lib.rs").write_text("pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n", encoding="utf-8")
            (repo / "tests" / "basic.rs").write_text("#[test]\nfn t() {}\n", encoding="utf-8")

            ws = SUPPORT.IsolatedRepoWorkspace(repo, prefix="oh-test")
            try:
                tools, state = OH_TOOLS.make_tools(ws)
                tmap = {t.name: t for t in tools}

                view_out = tmap["str_replace_editor"].invoke({"command": "view", "path": "src/lib.rs"})
                self.assertIn("     2\t    a - b", view_out)

                edit_out = tmap["str_replace_editor"].invoke({
                    "command": "str_replace",
                    "path": "src/lib.rs",
                    "old_str": "    a - b",
                    "new_str": "    a + b",
                })
                self.assertIn("has been edited", edit_out)
                self.assertIn("a + b", (ws.root / "src" / "lib.rs").read_text(encoding="utf-8"))

                undo_out = tmap["str_replace_editor"].invoke({"command": "undo_edit", "path": "src/lib.rs"})
                self.assertIn("undone successfully", undo_out)
                self.assertIn("a - b", (ws.root / "src" / "lib.rs").read_text(encoding="utf-8"))

                blocked = tmap["str_replace_editor"].invoke({
                    "command": "str_replace",
                    "path": "tests/basic.rs",
                    "old_str": "fn t() {}",
                    "new_str": "fn t() { assert!(true); }",
                })
                self.assertIn("prohibited", blocked.lower())

                tmap["str_replace_editor"].invoke({
                    "command": "str_replace",
                    "path": "src/lib.rs",
                    "old_str": "    a - b",
                    "new_str": "    a + b",
                })
                fin_out = tmap["finish"].invoke({"message": "done"})
                self.assertTrue(state.finished)
                self.assertIn("src/lib.rs", fin_out)
                patch = ws.extract_clean_patch()
                self.assertIn("+    a + b", patch)
            finally:
                ws.close()

    def test_end_to_end_mock_http_run(self):
        calls = {"n": 0}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                _ = self.rfile.read(int(self.headers["Content-Length"]))
                calls["n"] += 1
                if calls["n"] == 1:
                    tc = {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "str_replace_editor",
                            "arguments": json.dumps({
                                "command": "str_replace",
                                "path": "src/lib.rs",
                                "old_str": "    a - b",
                                "new_str": "    a + b",
                            }),
                        },
                    }
                    msg = {"role": "assistant", "content": None, "tool_calls": [tc]}
                else:
                    tc = {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "finish", "arguments": json.dumps({"message": "fixed"})},
                    }
                    msg = {"role": "assistant", "content": None, "tool_calls": [tc]}
                body = json.dumps({
                    "id": f"chatcmpl-{calls['n']}",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp) / "repo"
                (repo / "src").mkdir(parents=True)
                (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
                (repo / "src" / "lib.rs").write_text("pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n", encoding="utf-8")
                (repo / "rust-toolchain").write_text("1.70.0\n", encoding="utf-8")
                trace_path = Path(tmp) / "trace.jsonl"
                recorder = SUPPORT.TraceRecorder(trace_path, secrets=["dummy-key"])

                with mock.patch.object(SUPPORT, "prepare_rust_environment", return_value=({}, {"rustc": "rustc 1.70.0", "cargo": "cargo 1.70.0", "source": "rust-toolchain"})):
                    patch = OH_AGENT.run_agent(
                        repo=repo,
                        issue="add subtracts instead of adding",
                        model="mock-model",
                        api_key="dummy-key",
                        base_url=f"http://127.0.0.1:{server.server_port}/v1",
                        trace=recorder,
                        max_api_calls=10,
                        rust_version="1.70.0",
                    )
                self.assertIn("+    a + b", patch)
                self.assertEqual(recorder.metrics()["api_calls"], 2)
        finally:
            server.shutdown()
            th.join()
            server.server_close()

    def test_configure_cargo_cache_reuses_clean_repo_target_in_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_root = Path(tmp) / "shared_cache"
            repo = Path(tmp) / "repo"
            (repo / "target" / "debug").mkdir(parents=True)
            (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")

            orig_is_dir = SUPPORT.Path.is_dir

            def fake_is_dir(self_path):
                if str(self_path) == "/run/task":
                    return True
                return orig_is_dir(self_path)

            with mock.patch.dict(os.environ, {"RUSTBENCH_CARGO_CACHE_DIR": str(cache_root)}, clear=False), mock.patch.object(
                SUPPORT.Path, "is_dir", fake_is_dir
            ):
                os.environ.pop("CARGO_TARGET_DIR", None)
                env = {}
                info = SUPPORT.configure_cargo_cache(env, repo_path=repo, instance_id="demo__pkg-1", toolchain="1.80.0")
            self.assertEqual(info["cargo_target_dir"], str(repo / "target"))
            self.assertTrue(info["seeded"])
            self.assertEqual(env["CARGO_TARGET_DIR"], str(repo / "target"))


if __name__ == "__main__":
    unittest.main()
