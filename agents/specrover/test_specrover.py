"""Offline tests for the SpecRover (AutoCodeRover-v2) Rust baseline."""

import importlib.util
import json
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
BACKEND_MOD = _load("specrover_rust_search_backend", HERE / "rust_search_backend.py")
WF_MOD = _load("specrover_workflow", HERE / "workflow.py")
SR_AGENT = _load("test_sr_agent", HERE / "agent.py")


class SpecRoverTests(unittest.TestCase):
    def test_rust_search_backend_8_apis(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            (repo / "src").mkdir(parents=True)
            (repo / "src" / "math.rs").write_text(
                "pub struct Adder {\n    base: i32,\n}\n\n"
                "impl Adder {\n"
                "    pub fn add(&self, x: i32) -> i32 {\n"
                "        self.base - x\n"
                "    }\n"
                "}\n\n"
                "pub fn helper(v: i32) -> i32 {\n    v + 1\n}\n",
                encoding="utf-8",
            )
            backend = BACKEND_MOD.RustSearchBackend(repo)
            txt, _, ok = backend.search_class("Adder")
            self.assertTrue(ok)
            self.assertIn("pub struct Adder", txt)

            txt_m, _, ok_m = backend.search_method_in_class("add", "Adder")
            self.assertTrue(ok_m)
            self.assertIn("self.base - x", txt_m)

            _, _, ok_f = backend.search_method_in_file("helper", "src/math.rs")
            self.assertTrue(ok_f)

            _, _, ok_c = backend.search_code("self.base - x")
            self.assertTrue(ok_c)

            _, _, ok_l = backend.get_code_around_line("src/math.rs", 6, 2)
            self.assertTrue(ok_l)

    def test_end_to_end_mock_specrover_with_reproducer_and_reviewer(self):
        responses = [
            json.dumps({"has-reproducible-example": True}),
            "```rust\n#[test]\nfn test_repro() {\n    assert_eq!(demo::add(1, 2), 3);\n}\n```",
            "Let us inspect `add`.",
            json.dumps({"API_calls": ['search_method("add")'], "bug_locations": []}),
            "I see `a - b` instead of `a + b`.",
            "Ready to locate.",
            json.dumps({
                "API_calls": [],
                "bug_locations": [{
                    "file": "src/lib.rs",
                    "class": "",
                    "method": "add",
                    "intended_behavior": "Return a + b instead of a - b.",
                }],
            }),
            "```rust\n<file>src/lib.rs</file>\n<original>\n    a - b\n</original>\n<patched>\n    a + b\n</patched>\n```",
            json.dumps({
                "patch-correct": "yes",
                "patch-analysis": "Patch changes minus to plus.",
                "patch-advice": "",
                "test-correct": "yes",
                "test-analysis": "Test verifies 1+2=3.",
                "test-advice": "",
            }),
        ]
        idx = {"i": 0}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                _ = self.rfile.read(int(self.headers["Content-Length"]))
                pos = min(idx["i"], len(responses) - 1)
                idx["i"] += 1
                msg = {"role": "assistant", "content": responses[pos]}
                body = json.dumps({
                    "id": f"chatcmpl-{pos}",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        def fake_cargo_test(self, *, test_target=None, test_filter=None, lib=False, timeout=300):
            lib_text = (self.root / "src" / "lib.rs").read_text(encoding="utf-8")
            fixed = "a + b" in lib_text
            if test_target == "test_specrover_repro":
                return (0, "test result: ok. 1 passed; 0 failed;", "") if fixed else (101, "test result: FAILED. 0 passed; 1 failed;", "")
            return (0, "test result: ok. 1 passed; 0 failed;", "")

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
                recorder = SUPPORT.TraceRecorder(Path(tmp) / "trace.jsonl")

                with mock.patch.object(SUPPORT, "prepare_rust_environment", return_value=({}, {"rustc": "rustc 1.70.0", "cargo": "cargo 1.70.0", "source": "rust-toolchain"})):
                    with mock.patch.object(SUPPORT.IsolatedRepoWorkspace, "run_cargo_check", return_value=(True, "ok")):
                        with mock.patch.object(SUPPORT.IsolatedRepoWorkspace, "run_cargo_test", fake_cargo_test):
                            patch = SR_AGENT.run_agent(
                                repo=repo,
                                issue="demo::add(1, 2) returns -1 instead of 3",
                                model="mock-model",
                                api_key="dummy-key",
                                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                trace=recorder,
                                max_api_calls=20,
                                rust_version="1.70.0",
                            )
                self.assertIn("+    a + b", patch)
                self.assertNotIn("test_specrover_repro", patch)
        finally:
            server.shutdown()
            th.join()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
