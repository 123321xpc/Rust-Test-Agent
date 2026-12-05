"""Offline tests for the Agentless Rust baseline."""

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
PARSER = _load("shared_rust_parser", SHARED / "rust_parser.py")
STRUCT = _load("agentless_rust_structure", HERE / "rust_structure.py")
PIPE = _load("agentless_pipeline", HERE / "pipeline.py")
AL_AGENT = _load("test_al_agent", HERE / "agent.py")


class AgentlessTests(unittest.TestCase):
    def test_rust_skeleton_compression_and_bm25(self):
        src = (
            "pub struct Calc {\n    pub val: i32,\n}\n\n"
            "impl Calc {\n"
            "    pub fn add(&self, x: i32) -> i32 {\n"
            "        let tmp = self.val + x;\n"
            "        let extra = tmp * 2;\n"
            "        extra / 2\n"
            "    }\n"
            "}\n"
        )
        skel = PARSER.compress_rust_skeleton(src)
        self.assertIn("pub struct Calc", skel)
        self.assertIn("pub fn add(&self, x: i32) -> i32 { /* ... */ }", skel)
        self.assertNotIn("let extra = tmp * 2;", skel)

        files = [
            ("src/calc.rs", src.splitlines()),
            ("src/other.rs", ["pub fn unrelated() {}"]),
        ]
        ranked = STRUCT.bm25_retrieve_files("bug in Calc::add arithmetic", files, top_k=2)
        self.assertEqual(ranked[0], "src/calc.rs")

    def test_search_replace_parsing_and_mock_pipeline(self):
        responses = [
            "```\nsrc/lib.rs\n```",
            "```\n```",
            "```\nsrc/lib.rs\nfunction: add\n```",
            "```\nsrc/lib.rs\nline: 2\n```",
            "```rust\n### src/lib.rs\n<<<<<<< SEARCH\n    a - b\n=======\n    a + b\n>>>>>>> REPLACE\n```",
            "```rust\n### src/lib.rs\n<<<<<<< SEARCH\n    a - b\n=======\n    a + b\n>>>>>>> REPLACE\n```",
            "```rust\n### src/lib.rs\n<<<<<<< SEARCH\n    a - b\n=======\n    a + b\n>>>>>>> REPLACE\n```",
            "```rust\n### src/lib.rs\n<<<<<<< SEARCH\n    a - b\n=======\n    a + b\n>>>>>>> REPLACE\n```",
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
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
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
                recorder = SUPPORT.TraceRecorder(Path(tmp) / "trace.jsonl")

                with mock.patch.object(SUPPORT, "prepare_rust_environment", return_value=({}, {"rustc": "rustc 1.70.0", "cargo": "cargo 1.70.0", "source": "rust-toolchain"})):
                    with mock.patch.object(SUPPORT.IsolatedRepoWorkspace, "run_cargo_check", return_value=(True, "ok")):
                        with mock.patch.object(SUPPORT.IsolatedRepoWorkspace, "run_cargo_test", return_value=(0, "test result: ok. 1 passed; 0 failed;", "")):
                            patch = AL_AGENT.run_agent(
                                repo=repo,
                                issue="add subtracts instead of adding",
                                model="mock-model",
                                api_key="dummy-key",
                                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                trace=recorder,
                                max_api_calls=12,
                                rust_version="1.70.0",
                            )
                self.assertIn("+    a + b", patch)
                self.assertNotIn("test_agentless_repro", patch)
        finally:
            server.shutdown()
            th.join()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
