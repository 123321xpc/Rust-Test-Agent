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


def test_revert_file_restores_modified_deleted_created_and_regression_files(normal):
    _, tools, state = normal
    write, revert = tools["write_file"], tools["revert_file"]
    assert "No changes to revert" in revert.invoke({"path": "edit.rs"})
    assert "Error" in revert.invoke({"path": "nonexistent.rs"})
    write.invoke({"path": "edit.rs", "content": "changed\n"})
    write.invoke({"path": "delete.rs", "content": None})
    write.invoke({"path": "scratch.rs", "content": "temp\n"})
    tools["write_regression_test"].invoke({"path": "tests/normal_regression_tmp.rs", "content": "test\n"})
    assert len(state.changed_paths()) == 4

    assert "original state" in revert.invoke({"path": "edit.rs"})
    assert (state.root / "edit.rs").read_bytes() == b"before\n"
    assert "original state" in revert.invoke({"path": "delete.rs"})
    assert (state.root / "delete.rs").read_bytes() == b"delete me\n"
    assert "removed newly created file" in revert.invoke({"path": "scratch.rs"})
    assert not (state.root / "scratch.rs").exists()
    assert "removed newly created file" in revert.invoke({"path": "tests/normal_regression_tmp.rs"})
    assert not state.regression_tests
    assert state.changed_paths() == []
    assert tools["generate_patch"].invoke({}) == "No changes to submit."


def test_red_phase_regression_is_locked_after_confirmed_failure(normal):
    _, tools, state = normal
    (state.root / "Cargo.toml").write_text(
        "[package]\nname = \"lockdemo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        encoding="utf-8",
    )
    write_test = tools["write_regression_test"]
    write_test.invoke({"path": "tests/normal_regression_lock.rs", "content": "fn main() {}\n"})
    key = ("Cargo.toml", "normal_regression_lock")
    state.fail_test(
        state.start_test(), manifest_path="Cargo.toml", test_target="normal_regression_lock",
        executed=1, failures=["normal_regression_lock"], returncode=101,
    )
    assert not state._locked_regressions
    state.lock_regressions()
    report = state.locked_regression_report()
    assert report["locked"], "a confirmed Red-phase regression must be locked"
    assert report["locked"][0]["name"] == "normal_regression_lock"
    assert report["locked"][0]["status"] == "intact"
    assert not report["tampered"]
    assert key in state._locked_regressions


def test_locked_regression_cannot_be_rewritten_or_reverted(normal):
    _, tools, state = normal
    (state.root / "Cargo.toml").write_text(
        "[package]\nname = \"lockdemo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        encoding="utf-8",
    )
    write_test = tools["write_regression_test"]
    write_test.invoke({"path": "tests/normal_regression_lock2.rs", "content": "fn main() {}\n"})
    state.fail_test(
        state.start_test(), manifest_path="Cargo.toml", test_target="normal_regression_lock2",
        executed=1, failures=["normal_regression_lock2"], returncode=101,
    )
    state.lock_regressions()
    assert state._locked_regressions
    rewrite = write_test.invoke({
        "path": "tests/normal_regression_lock2.rs",
        "content": "fn main() { /* weakened */ }\n",
    })
    assert "locked" in rewrite.lower() and "Error" in rewrite
    revert = tools["revert_file"].invoke({"path": "tests/normal_regression_lock2.rs"})
    assert "locked" in revert.lower() and "Error" in revert
    assert not state.reproduced(), "a blocked revert must clear the Red-phase evidence"
    violations = state.locked_regression_report()["violations"]
    assert any(v["action"] == "rewrite_locked_regression" for v in violations)
    assert any(v["action"] == "revert_locked_regression" for v in violations)


def test_existing_test_smoke_checks_multiple_targets_and_compares_baseline(tmp_path, monkeypatch):
    repo = tmp_path / "smoke_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
    (repo / "tests" / "cli.rs").write_text("#[test] fn cli() {}\n", encoding="utf-8")
    (repo / "tests" / "integration.rs").write_text("#[test] fn integration() {}\n", encoding="utf-8")
    (repo / "Cargo.toml").write_text(
        '[package]\nname = "smoke_repo"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8"
    )
    spec = importlib.util.spec_from_file_location("tools_smoke_compare", Path(__file__).with_name("tools.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tools_list, state = module.make_tools(repo, post_strip_check=False)
    tools = {item.name: item for item in tools_list}
    monkeypatch.setattr(module.shutil, "which", lambda _name: "/usr/bin/cargo")
    try:
        tools["write_file"].invoke({"path": "src/main.rs", "content": "fn main() { let _patched = true; }\n"})
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            source = (state.root / "src/main.rs").read_text(encoding="utf-8")
            if "_patched" in source:
                return SimpleNamespace(returncode=1, stdout="test result: FAILED. 0 passed; 1 failed\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="test result: ok. 1 passed; 0 failed\n", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        results = state.run_existing_test_smoke([Path("src/main.rs")], timeout=3)
        assert {item["target"] for item in results} == {"test:cli", "test:integration"}
        assert all(item["status"] == "failed" for item in results)
        assert all(item["classification"] == "code" for item in results)
        assert all(item["baseline_status"] == "passed" for item in results)
        assert len(calls) == 4
        assert "_patched" in (state.root / "src/main.rs").read_text(encoding="utf-8")
    finally:
        state.close()


def test_unlocked_regression_can_be_rewritten_but_only_once(normal):
    """An Architect-released oracle may be corrected; the release works only once."""
    _, tools, state = normal
    (state.root / "Cargo.toml").write_text(
        "[package]\nname = \"lockdemo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        encoding="utf-8",
    )
    write_test = tools["write_regression_test"]
    write_test.invoke({"path": "tests/normal_regression_unlock.rs", "content": "fn main() {}\n"})
    state.fail_test(
        state.start_test(), manifest_path="Cargo.toml", test_target="normal_regression_unlock",
        executed=1, failures=["normal_regression_unlock"], returncode=101,
    )
    state.lock_regressions()
    assert state._locked_regressions

    refused = state.unlock_regression("normal_regression_unlock", "too short")
    assert not refused["ok"]
    assert "20 chars" in refused["error"]

    released = state.unlock_regression(
        "normal_regression_unlock",
        "The locked test asserted the wrong expected value for the parsed date.",
        approved_by="architect",
    )
    assert released["ok"]
    assert released["unlocked"] == "normal_regression_unlock"
    assert not state._locked_regressions

    rewrite = write_test.invoke({
        "path": "tests/normal_regression_unlock.rs",
        "content": "fn main() { /* corrected oracle */ }\n",
    })
    assert rewrite.startswith("Updated") or "locked" not in rewrite.lower()

    again = state.unlock_regression(
        "normal_regression_unlock",
        "Trying to release the same oracle a second time for extra latitude.",
    )
    assert not again["ok"]
    assert "already unlocked" in again["error"]


@pytest.mark.skipif(shutil.which("cargo") is None, reason="Cargo is not installed")
def test_post_strip_check_catches_unstripped_dependency(normal):
    _, tools, state = normal
    tools["write_file"].invoke({"path": "Cargo.toml", "content": '[package]\nname = "broken"\nversion = "0.1.0"\nedition = "2021"\n'})
    # src/lib.rs contains code with a syntax/compiler error
    tools["write_file"].invoke({"path": "src/lib.rs", "content": 'pub fn broken() { let _: i32 = "wrong"; }\n'})
    tools["write_regression_test"].invoke({"path": "tests/normal_regression_check.rs", "content": '#[test]\nfn dummy() {}\n'})

    # Mock passes for the gate to reach generate_patch submission
    state.pass_test(state.start_test(), test_target="normal_regression_check")
    state.pass_test(state.start_test())
    assert state.verified()

    # Attempt to submit patch with broken src/lib.rs
    out = tools["generate_patch"].invoke({"paths": ["Cargo.toml", "src/lib.rs"]})
    assert out.startswith("diff --git")
    assert state.patch == out
    assert "Post-strip verification failed" in state._last_submit_error


def test_replace_broken_lock_reason_allows_compile_broken_or_setup_panic_but_not_assertions(normal, monkeypatch):
    _, tools, state = normal
    (state.root / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (state.root / "src").mkdir(exist_ok=True)
    (state.root / "src" / "lib.rs").write_text("pub fn ok() -> i32 { 1 }\n", encoding="utf-8")

    tools["write_regression_test"].invoke({
        "path": "tests/test_regression_assert.rs",
        "content": "#[test] fn assert_case() { assert_eq!(1, 2); }\n",
    })
    tok = state.start_test()
    state.fail_test(
        tok,
        manifest_path="Cargo.toml",
        test_target="test_regression_assert",
        executed=1,
        failures=["assert_case"],
        returncode=101,
    )
    state.lock_regressions()
    assert state._locked_regressions
    blocked = tools["write_regression_test"].invoke({
        "path": "tests/test_regression_assert.rs",
        "content": "#[test] fn assert_case() { assert_eq!(1, 1); }\n",
        "replace_broken_lock_reason": "trying to weaken a failing assertion test",
    })
    assert "cannot self-unlock" in blocked

    tools["write_regression_test"].invoke({
        "path": "tests/test_regression_compile.rs",
        "content": "#[test] fn compile_case() { assert_eq!(1, 2); }\n",
    })
    tok2 = state.start_test()
    state.fail_test(
        tok2,
        manifest_path="Cargo.toml",
        test_target="test_regression_compile",
        executed=1,
        failures=["compile_case"],
        failure_details=[{"name": "compile_case", "kind": "unexpected_panic", "output": "No such file or directory"}],
        returncode=101,
    )
    state.lock_regressions()
    replaced = tools["write_regression_test"].invoke({
        "path": "tests/test_regression_compile.rs",
        "content": "#[test] fn compile_case() { assert_eq!(1, 1); }\n",
        "replace_broken_lock_reason": "locked oracle panicked in setup with missing file path",
    })
    assert "Error" not in replaced
    assert "1, 1" in (state.root / "tests" / "test_regression_compile.rs").read_text(encoding="utf-8")

    # Smoke target matching splits underscored/hyphenated stems cleanly
    tests_dir = state.root / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "parser_v2.rs").write_text("#[test] fn t() {}\n", encoding="utf-8")
    seen_targets = []
    import subprocess as sp_mod
    orig_sp_run = sp_mod.run
    monkeypatch.setattr(
        sp_mod, "run",
        lambda cmd, **kw: (
            (seen_targets.append(cmd) or SimpleNamespace(returncode=0, stdout="", stderr=""))
            if cmd and cmd[0] == "cargo"
            else orig_sp_run(cmd, **kw)
        ),
    )
    state.run_existing_test_smoke([Path("src/parser_extra.rs")])
    assert any("parser_v2" in " ".join(c) for c in seen_targets)


def test_self_unlock_skewed_assertion_requires_non_weakening_and_red_on_base(normal, monkeypatch):
    _, tools, state = normal
    (state.root / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (state.root / "src").mkdir(exist_ok=True)
    (state.root / "src" / "lib.rs").write_text("pub fn compute() -> i32 { 0 }\n", encoding="utf-8")

    orig_test = "#[test] fn compute_case() { assert_eq!(demo::compute(), 42); }\n"
    tools["write_regression_test"].invoke({"path": "tests/test_regression_skewed.rs", "content": orig_test})
    state.fail_test(
        state.start_test(),
        manifest_path="Cargo.toml",
        test_target="test_regression_skewed",
        executed=1,
        failures=["compute_case"],
        returncode=101,
    )
    state.lock_regressions()
    assert ("Cargo.toml", "test_regression_skewed") in state._locked_regressions

    weakened = tools["write_regression_test"].invoke({
        "path": "tests/test_regression_skewed.rs",
        "content": "#[test] fn compute_case() { assert!(demo::compute() >= 0); }\n",
        "replace_broken_lock_reason": "Trying to replace assert_eq with weaker boolean check",
    })
    assert "cannot self-unlock" in weakened
    assert ("Cargo.toml", "test_regression_skewed") in state._locked_regressions

    import shutil as sh_mod
    import subprocess as sp_mod
    orig_sp_run = sp_mod.run
    monkeypatch.setattr(sh_mod, "which", lambda cmd: "/usr/bin/cargo" if cmd == "cargo" else None)

    monkeypatch.setattr(
        sp_mod, "run",
        lambda cmd, **kw: (
            SimpleNamespace(returncode=0, stdout="running 1 test\ntest result: ok. 1 passed; 0 failed; 0 ignored;\n", stderr="")
            if cmd and cmd[0] == "cargo"
            else orig_sp_run(cmd, **kw)
        ),
    )
    pass_on_base = tools["write_regression_test"].invoke({
        "path": "tests/test_regression_skewed.rs",
        "content": "#[test] fn compute_case() { assert_eq!(demo::compute(), 0); }\n",
        "replace_broken_lock_reason": "Updated expected value to 0 after inspecting issue",
    })
    assert "cannot self-unlock" in pass_on_base
    assert ("Cargo.toml", "test_regression_skewed") in state._locked_regressions
    assert "42" in (state.root / "tests" / "test_regression_skewed.rs").read_text(encoding="utf-8")

    monkeypatch.setattr(
        sp_mod, "run",
        lambda cmd, **kw: (
            SimpleNamespace(
                returncode=101,
                stdout="running 1 test\ntest compute_case ... FAILED\ntest result: FAILED. 0 passed; 1 failed; 0 ignored;\n",
                stderr="",
            )
            if cmd and cmd[0] == "cargo"
            else orig_sp_run(cmd, **kw)
        ),
    )
    valid_rewrite = tools["write_regression_test"].invoke({
        "path": "tests/test_regression_skewed.rs",
        "content": "#[test] fn compute_case() { assert_eq!(demo::compute(), 7); }\n",
        "replace_broken_lock_reason": "Issue specifies return value 7 instead of 42 for compute()",
    })
    assert "Error" not in valid_rewrite
    assert ("Cargo.toml", "test_regression_skewed") not in state._locked_regressions
    assert ("Cargo.toml", "test_regression_skewed") in state._unlocked_regressions
    assert "7" in (state.root / "tests" / "test_regression_skewed.rs").read_text(encoding="utf-8")


def test_p0_p1_guards_untouched_tests_inline_block_lockfile_dummy_and_macro_callers(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("tools_p0p1", Path(__file__).with_name("tools.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests" / "integration").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "Cargo.lock").write_text('version = 3\n[[package]]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "macro_rules! buf_get {\n    ($x:expr) => { $x };\n}\n"
        "pub fn get_int() -> i32 { buf_get!(1) }\n"
        "pub fn get_uint() -> u32 { buf_get!(1) }\n"
        "#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { assert_eq!(1, 1); }\n}\n",
        encoding="utf-8",
    )
    (repo / "tests" / "integration" / "library.rs").write_text("#[test]\nfn it() {}\n", encoding="utf-8")

    tools_list, state = mod.make_tools(repo, post_strip_check=False)
    tools = {t.name: t for t in tools_list}
    try:
        # 1. Untouched dedicated tests/ E0063 is tolerated
        diag = "error[E0063]: missing field `overwrite`\n  --> tests/integration/library.rs:1:1\n"
        assert mod._compile_errors_only_in_untouched_inline_tests(state.root, diag, state.originals)

        # 2. Inline #[cfg(test)] modification is blocked upfront when _allows_test_changes is False
        blocked = tools["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "fn t() { assert_eq!(1, 1); }",
            "new_text": "fn t() { assert_eq!(1, 2); }",
        })
        assert "Error" in blocked and "Inline-Test Isolation" in blocked

        # 3. Macro modification surfaces all callers in the file
        macro_edit = tools["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "($x:expr) => { $x };",
            "new_text": "($x:expr) => { $x + 0 };",
        })
        assert "Macro-Modification Notice" in macro_edit
        assert "get_int" in macro_edit and "get_uint" in macro_edit

        # 4. Dummy assert!(false) regression is not locked
        tools["write_regression_test"].invoke({
            "path": "tests/test_regression_dummy.rs",
            "content": "#[test]\nfn dummy() { assert!(false); }\n",
        })
        state.fail_test(
            state.start_test(), manifest_path="Cargo.toml", test_target="test_regression_dummy",
            executed=1, failures=["dummy"], returncode=101,
        )
        assert ("Cargo.toml", "test_regression_dummy") not in state._locked_regressions

        # 5. Cargo.toml edit triggers offline Cargo.lock sync when cache succeeds
        import shutil as sh_mod, subprocess as sp_mod
        orig_sp_run = sp_mod.run
        monkeypatch.setattr(sh_mod, "which", lambda cmd: "/usr/bin/cargo" if cmd == "cargo" else None)

        def fake_cargo(cmd, **kw):
            if cmd and cmd[:2] == ["cargo", "metadata"]:
                if "--locked" in cmd:
                    return SimpleNamespace(returncode=101, stdout="", stderr="error: the lock file Cargo.lock needs to be updated, but --locked was passed")
                (state.root / "Cargo.lock").write_text('version = 3\n# updated\n', encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="{}", stderr="")
            return orig_sp_run(cmd, **kw)

        monkeypatch.setattr(sp_mod, "run", fake_cargo)
        toml_res = tools["edit_file"].invoke({
            "path": "Cargo.toml",
            "old_text": 'version = "0.1.0"',
            "new_text": 'version = "0.2.0"',
        })
        assert "[Cargo.lock synced offline]" in toml_res
        assert Path("Cargo.lock") in state.changed_paths()
    finally:
        state.close()


def test_macro_invocation_callers_includes_impl_top_level_and_cross_file(tmp_path):
    spec = importlib.util.spec_from_file_location("tools_macro", Path(__file__).with_name("tools.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    src = tmp_path / "src"
    src.mkdir()
    lib_code = (
        "macro_rules! def_num {\n"
        "    ($t:ty) => {};\n"
        "}\n"
        "struct Wrap;\n"
        "impl Wrap {\n"
        "    def_num!(u8);\n"
        "}\n"
        "def_num!(i8);\n"
    )
    (src / "lib.rs").write_text(lib_code, encoding="utf-8")
    (src / "extra.rs").write_text("def_num!(u16);\n", encoding="utf-8")

    found = dict(mod._macro_invocation_callers(lib_code, [2], root=tmp_path, rel_path="src/lib.rs"))
    callers = " | ".join(found.get("def_num", []))
    assert "impl Wrap@L6" in callers
    assert "top_level@L8" in callers
    assert "src/extra.rs:top_level@L1" in callers


def test_lockfile_env_blocker_not_marked_red_or_locked(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("tools_lock_blocker", Path(__file__).with_name("tools.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub fn f() -> i32 { 1 }\n", encoding="utf-8")
    (repo / "tests" / "test_regression_lock.rs").write_text("#[test]\nfn t() { assert_eq!(1, 2); }\n", encoding="utf-8")
    state = mod.PatchState(repo, post_strip_check=False)
    try:
        state.originals[Path("tests/test_regression_lock.rs")] = None
        state.regression_tests.add(Path("tests/test_regression_lock.rs"))
        tok = state.start_test()
        state.fail_test(
            tok,
            manifest_path="Cargo.toml",
            test_target="test_regression_lock",
            executed=0,
            failures=[],
            returncode=101,
            cargo_output="error: failed to parse lock file\nCaused by:\n  lock file version `4` requires `-Znext-lockfile-bump`",
        )
        assert ("Cargo.toml", "test_regression_lock") not in state._compile_failed_regressions
        assert (Path("Cargo.toml"), "test_regression_lock") not in state._reproduced_regressions
        assert "environment/lockfile blocker" in state._reproduction_notes[(Path("Cargo.toml"), "test_regression_lock")]

        monkeypatch.setattr(mod.shutil, "which", lambda cmd: "/usr/bin/cargo" if cmd == "cargo" else None)
        monkeypatch.setattr(
            mod.subprocess,
            "run",
            lambda *a, **kw: SimpleNamespace(
                returncode=101,
                stdout="",
                stderr="error: lock file version `4` was found, but this version of Cargo does not understand this lock file",
            ),
        )
        state.verify_pre_fix_reproduction({(Path("Cargo.toml"), "test_regression_lock")})
        assert not state._locked_regressions
        assert (Path("Cargo.toml"), "test_regression_lock") not in state._reproduced_regressions
    finally:
        state.close()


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
