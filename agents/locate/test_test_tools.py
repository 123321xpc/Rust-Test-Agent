"""Behavioral tests for the minimal baseline tools."""

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def normal(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "edit.rs").write_bytes(b"before\n")
    (repo / "delete.rs").write_bytes(b"delete me\n")
    spec = importlib.util.spec_from_file_location("test_tools_test", Path(__file__).with_name("tools.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tools, state = module.make_tools(repo)
    yield repo, {tool.name: tool for tool in tools}, state
    state.close()


def test_edits_produce_applicable_complete_patch_without_mutating_checkout(normal, tmp_path):
    repo, tools, state = normal
    assert set(tools) == {"read_file", "write_file", "write_regression_test", "edit_file", "revert_file",
                          "checkpoint", "generate_patch", "read_lines", "search_code", "cargo_workspace",
                          "cargo_check", "cargo_test", "rust_symbols", "inspect_rust_neighborhood", "rust_error_explain",
                          "verifier_probe"}
    write = tools["write_file"]
    write.invoke({"path": "edit.rs", "content": "intermediate\n"})
    write.invoke({"path": "edit.rs", "content": "after\n"})
    write.invoke({"path": "new/file.rs", "content": "no newline"})
    write.invoke({"path": "delete.rs", "content": None})
    tools["write_regression_test"].invoke({"path": "tests/normal_regression_fix.rs", "content": "test"})
    assert tools["read_file"].invoke({"path": "edit.rs"}) == "after\n"
    state.pass_test(state.start_test(), test_target="normal_regression_fix")
    state.pass_test(state.start_test())
    preview = tools["generate_patch"].invoke({})
    assert "Unsubmitted preview" in preview and not state.patch
    patch = tools["generate_patch"].invoke({"paths": ["edit.rs", "new/file.rs", "delete.rs"]})
    assert state.patch == patch and "No newline at end of file" in patch
    assert (repo / "edit.rs").read_bytes() == b"before\n"
    assert (repo / "delete.rs").exists() and not (repo / "new").exists()
    copy = tmp_path / "verify"
    shutil.copytree(repo, copy)
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"], cwd=copy, input=patch.encode(), check=True, capture_output=True)
    assert (copy / "edit.rs").read_bytes() == b"after\n"
    assert (copy / "new/file.rs").read_bytes() == b"no newline"
    assert not (copy / "delete.rs").exists()
    write.invoke({"path": "edit.rs", "content": "again\n"})
    assert not state.patch
    state.pass_test(state.start_test(), test_target="normal_regression_fix")
    state.pass_test(state.start_test())
    patch = tools["generate_patch"].invoke({"paths": ["edit.rs", "new/file.rs", "delete.rs"]})
    assert "+again\n" in patch


def test_single_regression_test_and_no_auto_red_lock(tmp_path):
    spec = importlib.util.spec_from_file_location("tools_single_reg", Path(__file__).with_name("tools.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub fn f() -> i32 { 1 }\n", encoding="utf-8")
    tlist, state = mod.make_tools(repo, post_strip_check=False)
    tools = {t.name: t for t in tlist}
    try:
        tools["write_regression_test"].invoke({
            "path": "tests/test_regression_first.rs",
            "content": "#[test] fn a() { assert_eq!(1, 2); }\n",
        })
        state.fail_test(
            state.start_test(), manifest_path="Cargo.toml", test_target="test_regression_first",
            executed=1, failures=["a"], returncode=101,
        )
        # No auto Red-phase lock
        assert not state._locked_regressions

        # Writing a second regression test replaces the first so only 1 remains active
        tools["write_regression_test"].invoke({
            "path": "tests/test_regression_second.rs",
            "content": "#[test] fn b() { assert_eq!(1, 1); }\n",
        })
        targets = state.get_regression_targets()
        assert len(targets) == 1
        assert (Path("Cargo.toml"), "test_regression_second") in targets
        assert not (state.root / "tests" / "test_regression_first.rs").exists()
    finally:
        state.close()
