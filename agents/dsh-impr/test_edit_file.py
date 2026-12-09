"""Behavioral checks for exact, isolated edits and patch generation."""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def workspace(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "lib.rs").write_bytes(b"fn a() { 1; }\r\nfn b() { 1; }\r\n")
    spec = importlib.util.spec_from_file_location("edit_tools_test", Path(__file__).with_name("tools.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tools, state = module.make_tools(repo)
    yield repo, {tool.name: tool for tool in tools}, state
    state.close()


def test_edit_is_unique_and_integrates_with_write_and_patch(workspace, tmp_path):
    repo, tools, state = workspace
    edit, write = tools["edit_file"], tools["write_file"]
    assert "more than once" in edit.invoke({"path": "lib.rs", "old_text": "1;", "new_text": "2;"})
    assert "not found" in edit.invoke({"path": "lib.rs", "old_text": "missing", "new_text": "2;"})
    assert "empty" in edit.invoke({"path": "lib.rs", "old_text": "", "new_text": "2;"})
    assert not state.patch
    out = edit.invoke({"path": "lib.rs", "old_text": "fn a() { 1; }", "new_text": "fn a() { 2; }"})
    assert "Updated" in out and "1: fn a() { 2; }" in out
    write.invoke({"path": "extra.rs", "content": "before\n"})
    edit.invoke({"path": "extra.rs", "old_text": "before", "new_text": "after"})
    assert (state.root / "lib.rs").read_bytes() == b"fn a() { 2; }\r\nfn b() { 1; }\r\n"
    assert (repo / "lib.rs").read_bytes() == b"fn a() { 1; }\r\nfn b() { 1; }\r\n"
    state.pass_test(state.start_test())
    patch = tools["generate_patch"].invoke({"paths": ["lib.rs", "extra.rs"]})
    copy = tmp_path / "verify"
    shutil.copytree(repo, copy)
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"], cwd=copy, input=patch.encode(), check=True, capture_output=True)
    assert (copy / "lib.rs").read_bytes() == b"fn a() { 2; }\r\nfn b() { 1; }\r\n"
    assert (copy / "extra.rs").read_bytes() == b"after\n"


def test_edit_file_cross_file_atomic_commit_and_rollback(workspace):
    _, tools, state = workspace
    edit = tools["edit_file"]
    tools["write_file"].invoke({"path": "consumer.rs", "content": "fn use_it() { 1; }\n"})
    # Failed second item must leave the first file completely unchanged
    err = edit.invoke({
        "edits": [
            {"path": "lib.rs", "old_text": "fn a() { 1; }", "new_text": "fn a() { 9; }"},
            {"path": "consumer.rs", "old_text": "MISSING", "new_text": "2;"},
        ]
    })
    assert "Error editing" in err
    assert (state.root / "lib.rs").read_bytes() == b"fn a() { 1; }\r\nfn b() { 1; }\r\n"

    # Valid cross-file edit updates both files atomically
    ok = edit.invoke({
        "edits": [
            {"path": "lib.rs", "old_text": "fn a() { 1; }", "new_text": "fn a() { 9; }"},
            {"path": "consumer.rs", "old_text": "1;", "new_text": "9;"},
        ]
    })
    assert "Updated 2 files atomically: lib.rs, consumer.rs." in ok
    assert (state.root / "lib.rs").read_bytes() == b"fn a() { 9; }\r\nfn b() { 1; }\r\n"
    assert (state.root / "consumer.rs").read_text(encoding="utf-8") == "fn use_it() { 9; }\n"


def test_edit_file_tree_sitter_delta_syntax_gate(workspace):
    _, tools, state = workspace
    edit = tools["edit_file"]

    # Introducing a Rust AST syntax error on a valid baseline must be rejected.
    bad_edit = edit.invoke({"path": "lib.rs", "old_text": "fn a() { 1; }", "new_text": "fn a() { let = 1; }"})
    assert "Error editing" in bad_edit and "syntax error" in bad_edit.lower()
    assert (state.root / "lib.rs").read_bytes() == b"fn a() { 1; }\r\nfn b() { 1; }\r\n"

    # Pre-existing unparseable files still allow targeted edits if baseline already had syntax errors.
    (state.root / "legacy_broken.rs").write_text("fn bad() { let = 1; }\nfn ok() { 1; }\n", encoding="utf-8")
    ok_legacy = edit.invoke({"path": "legacy_broken.rs", "old_text": "fn ok() { 1; }", "new_text": "fn ok() { 2; }"})
    assert "Updated" in ok_legacy


def test_edit_and_write_reject_gateway_and_elided_placeholders(workspace):
    _, tools, _ = workspace
    edit, write = tools["edit_file"], tools["write_file"]
    for marker in (
        "fn a() {\n... [truncated 420 chars] ...\n}",
        "fn a() { /* after API gateway safety filter] */ }",
        "fn a() {\n... [earlier thought omitted (10 lines)] ...\n}",
        "fn a() {\n[earlier read_file of 'lib.rs' (whole file) elided (50 lines); re-read]\n}",
    ):
        err_e = edit.invoke({"path": "lib.rs", "old_text": "fn a() { 1; }", "new_text": marker})
        err_w = write.invoke({"path": "lib.rs", "content": marker})
        assert "compression omission placeholder" in err_e
        assert "compression omission placeholder" in err_w
