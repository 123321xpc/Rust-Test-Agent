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
    assert set(tools) == {"read_file", "write_file", "edit_file", "revert_file",
                          "checkpoint", "generate_patch", "read_lines", "search_code", "cargo_workspace",
                          "cargo_check", "cargo_test", "rust_symbols", "inspect_rust_neighborhood", "rust_error_explain",
                          "verifier_probe"}
    write = tools["write_file"]
    write.invoke({"path": "edit.rs", "content": "intermediate\n"})
    write.invoke({"path": "edit.rs", "content": "after\n"})
    write.invoke({"path": "new/file.rs", "content": "no newline"})
    write.invoke({"path": "delete.rs", "content": None})
    assert tools["read_file"].invoke({"path": "edit.rs"}) == "after\n"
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
    state.pass_test(state.start_test())
    patch = tools["generate_patch"].invoke({"paths": ["edit.rs", "new/file.rs", "delete.rs"]})
    assert "+again\n" in patch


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
    tlist, state = mod.make_tools(repo, post_strip_check=False)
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

        # 2. cargo_test(check_only=True) and edit_file(check=True) delegate to cargo_check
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
        assert probe_out["differential_quadrant"] == "vacuous_pass"
        assert probe_out["probe_compile_defect"] is False
        assert "assert_eq!(1, 1);" in probe_out["assertion_code"]
        assert not (state.root / "tests" / "test_verifier_probe_tmp.rs").exists()
    finally:
        state.close()


def test_verifier_probe_four_quadrants_and_compile_defect(tmp_path, monkeypatch):
    """verifier_probe classifies red_green_confirmed, induced_regression, dual_fail, and probe_compile_defect."""
    import subprocess as _sp
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("test_tools_quads", Path(__file__).with_name("tools.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    repo = tmp_path / "quad_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "quad"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub fn v() -> i32 { 1 }\n", encoding="utf-8")
    tlist, state = mod.make_tools(repo, post_strip_check=False, enable_ckg=False)
    tools = {t.name: t for t in tlist}
    try:
        tools["edit_file"].invoke({"path": "src/lib.rs", "old_text": "{ 1 }", "new_text": "{ 2 }"})

        # 1. red_green_confirmed (Patched=Pass, Base=Fail)
        seq = iter([
            SimpleNamespace(returncode=0, stdout="test result: ok. 1 passed; 0 failed; 0 ignored;\n", stderr=""),
            SimpleNamespace(returncode=101, stdout="test __verifier_probe__ ... FAILED\ntest result: FAILED. 0 passed; 1 failed; 0 ignored;\n", stderr=""),
        ])
        monkeypatch.setattr(_sp, "run", lambda *a, **kw: next(seq))
        rg = json.loads(tools["verifier_probe"].invoke({"probe_type": "assertion", "assertion_code": "assert_eq!(2, 2);"}))
        assert rg["differential_quadrant"] == "red_green_confirmed"
        assert rg["baseline_confirmed_red_green"] is True

        # 2. induced_regression (Patched=Fail, Base=Pass)
        seq = iter([
            SimpleNamespace(returncode=101, stdout="test __verifier_probe__ ... FAILED\ntest result: FAILED. 0 passed; 1 failed; 0 ignored;\n", stderr=""),
            SimpleNamespace(returncode=0, stdout="test result: ok. 1 passed; 0 failed; 0 ignored;\n", stderr=""),
        ])
        monkeypatch.setattr(_sp, "run", lambda *a, **kw: next(seq))
        reg = json.loads(tools["verifier_probe"].invoke({"probe_type": "assertion", "assertion_code": "assert_eq!(1, 2);"}))
        assert reg["differential_quadrant"] == "induced_regression"
        assert reg["baseline_status"] == "passed_on_baseline"

        # 3. dual_fail (Patched=Fail, Base=Fail)
        seq = iter([
            SimpleNamespace(returncode=101, stdout="test __verifier_probe__ ... FAILED\ntest result: FAILED. 0 passed; 1 failed; 0 ignored;\n", stderr=""),
            SimpleNamespace(returncode=101, stdout="test __verifier_probe__ ... FAILED\ntest result: FAILED. 0 passed; 1 failed; 0 ignored;\n", stderr=""),
        ])
        monkeypatch.setattr(_sp, "run", lambda *a, **kw: next(seq))
        df = json.loads(tools["verifier_probe"].invoke({"probe_type": "assertion", "assertion_code": "assert_eq!(0, 9);"}))
        assert df["differential_quadrant"] == "dual_fail"

        # 4. probe_compile_defect (0 tests ran, compile/import error -> skips baseline compare)
        calls = {"n": 0}
        def fake_compile_err(*a, **kw):
            calls["n"] += 1
            return SimpleNamespace(returncode=101, stdout="", stderr="error[E0432]: unresolved import `quad::private_fn`")
        monkeypatch.setattr(_sp, "run", fake_compile_err)
        cd = json.loads(tools["verifier_probe"].invoke({"probe_type": "assertion", "assertion_code": "use quad::private_fn;"}))
        assert calls["n"] == 1
        assert cd["probe_compile_defect"] is True
        assert cd["differential_quadrant"] == "probe_compile_defect"
    finally:
        state.close()

