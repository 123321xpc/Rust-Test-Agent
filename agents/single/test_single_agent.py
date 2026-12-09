"""Offline unit tests for the standalone Vanilla Rust ReAct single baseline."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def _load(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"single_standalone_test_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_single_tools_surface_and_constraints(monkeypatch, tmp_path):
    tools_mod = _load("tools")
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "pub fn add(a: i32, b: i32) -> i32 { a + b }\n"
        "#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test] fn t() { assert_eq!(add(1, 2), 3); }\n}\n",
        encoding="utf-8",
    )
    (repo / "tests" / "it.rs").write_text("#[test] fn integration() {}\n", encoding="utf-8")

    tlist, state = tools_mod.make_tools(repo)
    tools = {t.name: t for t in tlist}
    try:
        assert set(tools) == {
            "read_file", "search_code", "write_file", "edit_file",
            "rust_symbols", "rust_error_explain", "cargo_check",
            "cargo_test", "run_command", "generate_patch",
        }
        assert "multi_agent" not in sys.modules
        assert "inspect_rust_neighborhood" not in tools
        assert "write_regression_test" not in tools

        # Prohibited test & inline #[cfg(test)] edits rejected cleanly
        bad_test = tools["write_file"].invoke({"path": "tests/it.rs", "content": "// tampered\n"})
        assert "prohibited" in bad_test.lower()
        bad_inline = tools["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "assert_eq!(add(1, 2), 3);",
            "new_text": "assert_eq!(add(1, 2), 999);",
        })
        assert "inline" in bad_inline.lower() or "cfg(test)" in bad_inline.lower()

        # Production edit + patch generation works cleanly
        ok_edit = tools["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "a + b",
            "new_text": "a + b + 0",
        })
        assert ok_edit.startswith("Updated src/lib.rs")
        preview = tools["generate_patch"].invoke({})
        assert "Unsubmitted preview" in preview and "src/lib.rs" in preview
        submitted = tools["generate_patch"].invoke({"paths": ["src/lib.rs"]})
        assert "a + b + 0" in submitted and state.patch == submitted

        # cargo_check & cargo_test execute without CKG or Red-Lock coupling
        called_cmds = []

        def fake_shell(cmd, cwd=None, timeout=300, env=None, shell=False):
            called_cmds.append(cmd)
            if len(cmd) >= 2 and cmd[1] == "check":
                stdout = json.dumps({"reason": "compiler-message", "message": {"level": "warning", "code": {"code": "W0001"}, "message": "w", "spans": []}})
                return SimpleNamespace(returncode=0, stdout=stdout, stderr="")
            return SimpleNamespace(returncode=0, stdout="test result: ok. 1 passed", stderr="")

        monkeypatch.setattr(tools_mod, "run_shell_command", fake_shell)
        chk = json.loads(tools["cargo_check"].invoke({}))
        assert chk["exit_code"] == 0 and len(chk["diagnostics"]) == 1 and "cross_file_cascade" not in chk
        tst = json.loads(tools["cargo_test"].invoke({"lib": True}))
        assert tst["status"] == "passed" and tst["exit_code"] == 0 and "cross_file_cascade" not in tst
        assert any("--lib" in c for c in called_cmds)
    finally:
        state.close()


def test_single_run_agent_and_cli_emits_single_prefix(monkeypatch, tmp_path):
    agent_mod = _load("agent")
    support = agent_mod._SUPPORT

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub fn v() -> i32 { 1 }\n", encoding="utf-8")

    # 1. Direct run_agent executes a single ReAct agent loop without multi-agent orchestrator
    monkeypatch.setattr(agent_mod, "ChatOpenAI", Mock(return_value=object()))

    def fake_create_agent(model, tools, system_prompt):
        tmap = {t.name: t for t in tools}
        assert "multi-agent" not in system_prompt.lower()

        def invoke(inputs, config):
            tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "{ 1 }", "new_text": "{ 2 }"})
            tmap["generate_patch"].invoke({"paths": ["src/lib.rs"]})
            return {"messages": inputs["messages"]}

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(agent_mod, "create_agent", fake_create_agent)
    patch = agent_mod.run_agent(repo, "Return 2 from v()", "example-model", "example-key", max_api_calls=20)
    assert "{ 2 }" in patch

    # 2. CLI records single__<model> prediction
    issue = tmp_path / "issue.txt"
    issue.write_text("issue text", encoding="utf-8")
    output = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(support, "load_dotenv", lambda *_: None)
    monkeypatch.setattr(support, "configure_network_proxy", lambda: None)
    monkeypatch.setattr(support, "configure_repair_git", lambda: None)
    monkeypatch.setenv("MODEL", "example-model")
    monkeypatch.setenv("API_KEY", "example-key")
    monkeypatch.delenv("BASE_URL", raising=False)
    monkeypatch.delenv("API_LIMIT", raising=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agent.py",
            "--repo", str(repo),
            "--instance-id", "owner__repo-1",
            "--issue-file", str(issue),
            "--output", str(output),
            "--rust-toolchain", "1.72.0",
        ],
    )
    agent_mod.main()
    rec = json.loads(output.read_text(encoding="utf-8"))
    assert rec["instance_id"] == "owner__repo-1"
    assert rec["model_name_or_path"] == "single__example-model"
    assert "{ 2 }" in rec["model_patch"]

    monkeypatch.setenv("ALIYUN_BASE_URL", "https://aliyun.example/v1")
    monkeypatch.setenv("ALIYUN_API_KEY", "aliyun-key")
    monkeypatch.setenv("ALIYUN_MODEL", "aliyun-model")
    assert support.resolve_api_settings("aliyun") == ("aliyun-model", "aliyun-key", "https://aliyun.example/v1", None)
    _, _, _, err = support.resolve_api_settings("ollama1")
    assert err == "--api must be one of yj, aliyun, ollama2"
