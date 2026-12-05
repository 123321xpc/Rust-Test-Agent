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


def test_unified_read_file_and_merged_check_tools(monkeypatch, tmp_path):
    import inspect

    spec = importlib.util.spec_from_file_location("tools_unified_test", Path(__file__).with_name("tools.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "\n".join(f"pub fn f_{i}() -> i32 {{ {i} }}" for i in range(1, 451)) + "\n",
        encoding="utf-8",
    )
    tlist, state = mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    tools = {t.name: t for t in tlist}
    try:
        # 1. read_file supports start_line/end_line, batch ranges, and >400-line preview points to read_file
        preview = tools["read_file"].invoke({"path": "src/lib.rs"})
        assert "displaying lines 1-120" in preview and "read_file('src/lib.rs', start_line=" in preview
        assert "read_lines(" not in preview
        single_rng = tools["read_file"].invoke({"path": "src/lib.rs", "start_line": 200, "end_line": 202})
        assert "200: pub fn f_200()" in single_rng and "202: pub fn f_202()" in single_rng
        batch_rng = tools["read_file"].invoke({"path": "src/lib.rs", "ranges": [[10, 11], [300, 301]]})
        assert "10: pub fn f_10()" in batch_rng and "301: pub fn f_301()" in batch_rng and "\n---\n" in batch_rng

        # 2. write_regression_test defaults run_now=True
        sig = inspect.signature(tools["write_regression_test"].func)
        assert sig.parameters["run_now"].default is True

        # 3. cargo_test(check_only=True) and edit_file(check=True) delegate to cargo_check
        import subprocess as _sp

        seen_cmds = []

        def fake_run(cmd, *a, **kw):
            seen_cmds.append(cmd)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(_sp, "run", fake_run)
        chk_res = json.loads(tools["cargo_test"].invoke({"check_only": True, "package": "demo"}))
        assert chk_res["exit_code"] == 0 and any(cmd[:2] == ["cargo", "check"] for cmd in seen_cmds)
        seen_cmds.clear()
        edit_out = tools["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "pub fn f_1() -> i32 { 1 }",
            "new_text": "pub fn f_1() -> i32 { 2 }",
            "check": True,
        })
        assert "[cargo_check (Cargo.toml)]:" in edit_out and any(cmd[:2] == ["cargo", "check"] for cmd in seen_cmds)

        # 4. verifier_probe(probe_type='assertion') runs baseline comparison and flags passed_on_baseline
        calls = {"n": 0}

        def fake_probe_run(cmd, *a, **kw):
            calls["n"] += 1
            return SimpleNamespace(returncode=0, stdout="test result: ok. 1 passed; 0 failed; 0 ignored;\n", stderr="")

        monkeypatch.setattr(_sp, "run", fake_probe_run)
        probe_out = json.loads(tools["verifier_probe"].invoke({
            "probe_type": "assertion",
            "assertion_code": "assert_eq!(1, 1);",
        }))
        assert calls["n"] == 2
        assert probe_out["baseline_status"] == "passed_on_baseline"
        assert probe_out["baseline_confirmed_red_green"] is False
        assert not (state.root / "tests" / "test_verifier_probe_tmp.rs").exists()
    finally:
        state.close()


def test_make_tools_can_disable_ckg(tmp_path):
    repo = tmp_path / "no_ckg_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "nockg"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub fn ok() -> i32 { 1 }\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("test_tools_no_ckg", Path(__file__).with_name("tools.py"))
    tools_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tools_mod)
    tools_list, state = tools_mod.make_tools(repo, post_strip_check=False, enable_ckg=False)
    try:
        assert state.ckg is None
        assert "inspect_rust_neighborhood" not in {t.name for t in tools_list}
    finally:
        state.close()

    (repo / "src" / "long.rs").write_text(
        "pub fn long_fn() -> i32 {\n" + "\n".join(f"    let x_{i} = {i};" for i in range(60)) + "\n    0\n}\n",
        encoding="utf-8",
    )
    tools_ckg, st_ckg = tools_mod.make_tools(repo, post_strip_check=False, enable_ckg=True)
    try:
        assert st_ckg.ckg is not None
        tmap = {t.name: t for t in tools_ckg}
        res = json.loads(tmap["inspect_rust_neighborhood"].invoke({"target": "long_fn"}))
        assert res["definitions"] and "slice_text" not in res
    finally:
        st_ckg.close()

