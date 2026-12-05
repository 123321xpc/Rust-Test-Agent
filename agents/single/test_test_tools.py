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
    import json
    from types import SimpleNamespace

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


def test_single_consolidated_role_tools_and_workspace_summary(monkeypatch, tmp_path):
    import subprocess as _sp
    from types import SimpleNamespace

    loader_spec = importlib.util.spec_from_file_location("_locate_loader", Path(__file__).with_name("_loader.py"))
    loader_mod = importlib.util.module_from_spec(loader_spec)
    loader_spec.loader.exec_module(loader_mod)
    gr = loader_mod.load_locate_module("orchestration/graph_runner.py")
    rt = loader_mod.load_locate_module("orchestration/role_tools_and_llm.py")
    pt = loader_mod.load_locate_module("orchestration/prompts_and_telemetry.py")
    ap = loader_mod.load_locate_module("agent_prompts.py")
    agent_mod = loader_mod.load_locate_module("agent.py")
    tools_mod = loader_mod.load_locate_module("tools.py")

    for removed in ("cargo_workspace", "cargo_check", "read_lines", "inspect_rust_neighborhood"):
        assert removed not in gr._SOLVER_ALLOWED
        assert removed not in pt._VERIFIER_TOOLS
    assert set(gr._SOLVER_ALLOWED) == {
        "read_file", "search_code", "rust_symbols", "edit_file", "write_file",
        "write_regression_test", "revert_file", "checkpoint", "rust_error_explain", "cargo_test",
    }
    assert pt._VERIFIER_TOOLS == ("read_file", "search_code", "rust_symbols", "verifier_probe")
    assert "read_file(" in ap.SOLVER_PROMPT and "check_only=True" in ap.SOLVER_PROMPT
    assert "read_lines" not in ap.SOLVER_PROMPT and "cargo_workspace" not in ap.SOLVER_PROMPT

    repo = tmp_path / "ws_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "alpha"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "\n".join(f"pub fn g_{i}() -> i32 {{ {i} }}" for i in range(1, 50)) + "\n",
        encoding="utf-8",
    )
    tlist, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        ws_sum = gr._build_workspace_summary(state, issue="fix alpha")
        assert "Workspace Packages" in ws_sum and "alpha" in ws_sum

        tools_by_name = {t.name: t for t in tlist}
        activity = {"files_read": []}
        wrapped = {
            t.name: t
            for t in rt._wrap_tools_for_role("solver", tools_by_name, gr._SOLVER_ALLOWED, [], [None], state, None, 0, None, activity)
        }
        r1 = wrapped["read_file"].invoke({"path": "src/lib.rs", "ranges": [[1, 5], [10, 15]]})
        assert "1: pub fn g_1()" in r1 and "10: pub fn g_10()" in r1
        r2 = wrapped["read_file"].invoke({"path": "src/lib.rs", "ranges": [[2, 4]]})
        assert "Duplicate call skipped" in r2

        monkeypatch.setattr(_sp, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""))
        activity["edits_since_check"] = 3
        wrapped["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "pub fn g_1() -> i32 { 1 }",
            "new_text": "pub fn g_1() -> i32 { 2 }",
            "check": True,
        })
        assert activity["edits_since_check"] == 0

        from langchain_core.messages import AIMessage, ToolMessage

        msgs = [
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "read_file", "args": {"path": "src/lib.rs", "ranges": [[1, 5]]}}]),
            ToolMessage(tool_call_id="c1", name="read_file", content="x\n" * 200),
            AIMessage(content="", tool_calls=[{"id": "c2", "name": "read_file", "args": {"path": "Cargo.toml"}}]),
            ToolMessage(tool_call_id="c2", name="read_file", content="ok"),
            AIMessage(content="", tool_calls=[{"id": "c3", "name": "search_code", "args": {"query": "g_1"}}]),
            ToolMessage(tool_call_id="c3", name="search_code", content="ok"),
        ]
        comp = agent_mod._compress_history_messages(msgs, keep_recent_steps=1, test_cutoff_steps=1, block_size=1)
        assert "ranges=[[1, 5]]" in comp[1].content and "read_file('src/lib.rs', start_line=..., end_line=...)" in comp[1].content
    finally:
        state.close()


def test_single_tdd_waiver_verifier_probe_and_sibling_nudge_optimizations(tmp_path, monkeypatch):
    """Verify single-agent TDD waivers, baseline repro check, solver nudge gate, and Verifier audit/reject gates."""
    import hashlib

    loader_spec = importlib.util.spec_from_file_location("_single_loader_tdd", Path(__file__).with_name("_loader.py"))
    loader_mod = importlib.util.module_from_spec(loader_spec)
    loader_spec.loader.exec_module(loader_mod)
    ma = loader_mod.load_locate_module("multi_agent.py")
    tools_mod = loader_mod.load_locate_module("tools.py")

    def _mk_repo(sub: str) -> Path:
        r = tmp_path / sub / "repo"
        (r / "src").mkdir(parents=True)
        (r / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
        (r / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 0 }\n", encoding="utf-8")
        return r

    # 1. Repeated compile failures waive TDD gate; runtime Red blocks; _det_qa_exhausted_audit prunes unpassed test
    repo1 = _mk_repo("r1")
    t1, st1 = tools_mod.make_tools(repo1, post_strip_check=False, require_reproduction=True)
    tmap1 = {t.name: t for t in t1}
    try:
        st1.set_budget(SimpleNamespace(remaining_calls=30, calls_made=5, max_calls=35))
        tmap1["edit_file"].invoke({
            "path": "src/lib.rs", "old_text": "pub fn bug() -> i32 { 0 }", "new_text": "pub fn bug() -> i32 { 1 }",
        })
        det_no_waive = ma.run_deterministic_qa_checks(st1, {"signals": {}}, blackboard={"_det_qa_tdd_rejects": 1})
        assert not det_no_waive["ok"] and "No temporary regression test" in det_no_waive["reason"]

        tmap1["write_regression_test"].invoke({
            "path": "broken_reg", "target_src": "src/lib.rs", "content": "#[test] fn broken() { let x: i32 = \"bad\"; }", "run_now": False,
        })
        assert st1._regression_write_attempts == 1
        for _ in range(2):
            tok = st1.start_test()
            st1.fail_test(
                tok, manifest_path="Cargo.toml", lib=True, test_filter="__test_regression_broken_reg",
                returncode=101, executed=0, compile_errors=[{"code": "E0428", "message": "duplicate definition"}],
            )
        assert st1._regression_compile_failures == 2

        st1._runtime_failed_regressions[(Path("Cargo.toml"), "__test_regression_broken_reg")] = {
            "revision": st1._revision, "failures": ["__test_regression_broken_reg::broken"], "executed": 1,
        }
        st1._compile_failed_regressions.discard(("Cargo.toml", "__test_regression_broken_reg"))
        det_red = ma.run_deterministic_qa_checks(st1, {"signals": {}}, blackboard={})
        assert not det_red["ok"] and "still FAILING (Red)" in det_red["reason"]

        st1._runtime_failed_regressions.clear()
        st1._compile_failed_regressions.add(("Cargo.toml", "__test_regression_broken_reg"))
        det_waived = ma.run_deterministic_qa_checks(st1, {"signals": {}}, blackboard={})
        assert det_waived["ok"] and det_waived["reproduction"] == "waived_tdd_cap" and det_waived["tdd_waived"] is True
        assert not st1.get_regression_targets()

        tmap1["write_regression_test"].invoke({
            "path": "tests/test_regression_unpassed.rs",
            "content": "#[test] fn unpassed() { assert_eq!(1, 2); }\n",
            "run_now": False,
        })
        audit_det = ma.run_deterministic_qa_checks(st1, {"signals": {}}, blackboard={"_det_qa_exhausted_audit": True})
        assert audit_det["ok"] and audit_det["reproduction"] == "unverified" and not st1.get_regression_targets()
    finally:
        st1.close()

    # 2. Blackboard-free solver sibling nudge gate + Verifier APPROVE/REJECT checks + prompt surfacing
    repo2 = _mk_repo("r2")
    t2, st2 = tools_mod.make_tools(repo2, post_strip_check=False, require_reproduction=True)
    tmap2 = {t.name: t for t in t2}
    try:
        st2.set_budget(SimpleNamespace(remaining_calls=40, calls_made=2, max_calls=42))
        tmap2["edit_file"].invoke({
            "path": "src/lib.rs", "old_text": "pub fn bug() -> i32 { 0 }", "new_text": "pub fn bug() -> i32 { 1 }",
        })
        tmap2["write_regression_test"].invoke({
            "path": "tests/test_regression_demo.rs", "content": "#[test] fn t() {}\n", "run_now": False,
        })
        st2.pass_test(st2.start_test(), manifest_path="Cargo.toml", test_target="test_regression_demo", passed_tests=["t"], executed=1)
        repro_calls = []

        def fake_verify_repro(targets=None):
            repro_calls.append(set(targets or ()))
            for k in (targets or ()):
                st2._reproduced_regressions[k] = {"clean_red": True, "runtime_failure": True}
            st2._verified_revision = st2._revision

        st2.verify_pre_fix_reproduction = fake_verify_repro
        det_repro = ma.run_deterministic_qa_checks(st2, {"signals": {}}, blackboard={"_det_qa_tdd_rejects": 1})
        assert det_repro["ok"] and repro_calls and st2.verified() and det_repro["reproduction"] == "paired_red_green"

        patch_now = st2.build_patch([Path("src/lib.rs")])
        patch_sha = hashlib.sha256(patch_now.encode("utf-8")).hexdigest()
        solver_act = {
            "files_read": [], "read_excerpts": {},
            "_pending_det_qa_nudge": {
                "patch_sha256": patch_sha,
                "items": [{"path": "src/lib.rs", "line": 1, "label": "src/lib.rs:1", "tokens": ["src/lib.rs", ":1", "lib.rs"]}],
            },
        }
        solver_handoff, solver_holder = ma._make_handoff_tools("solver", st2, None, solver_act, allow_escalate=False)
        submit_tool = {t.name: t for t in solver_handoff}["submit_for_qa"]
        assert submit_tool.invoke({"summary": "Done fixing"}).startswith("Error:") and not solver_holder["done"]

        ma._role._record_read_range(solver_act, "src/lib.rs", 1, 10, st2._revision, 1)
        ok_sub = submit_tool.invoke({"summary": "Checked src/lib.rs:1 sibling and confirmed only this branch needs updating."})
        assert "Submitted" in ok_sub and solver_holder["done"] and solver_act["_pending_det_qa_nudge"] is None
        v_prompt = ma._pt._build_verifier_prompt(
            "Fix bug", {}, det_repro, st2, None, nudge_resolution_note=solver_act["nudge_resolution_note"],
        )
        assert "Fixer Sibling-Pattern Explanation: Checked src/lib.rs:1" in v_prompt

        ver_smoke_handoff, _ = ma._make_handoff_tools("verifier", st2, None, {
            "probe_results": [{"probe_type": "assertion", "status": "passed", "tests_passed": 1, "baseline_status": "passed_on_baseline"}],
        }, det_qa_override={
            "ok": True, "reproduction": "waived_tdd_cap", "selected": [Path("src/lib.rs")],
            "existing_test_smoke": [{"target": "lib", "status": "passed"}],
        })
        assert "Error: cannot APPROVE" in {t.name: t for t in ver_smoke_handoff}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "ok"})

        (repo2 / "other").mkdir(parents=True)
        (repo2 / "other" / "Cargo.toml").write_text('[package]\nname = "other_pkg"\nversion = "0.1.0"\n', encoding="utf-8")
        ver_other_handoff, _ = ma._make_handoff_tools("verifier", st2, None, {
            "probe_results": [{"probe_type": "existing_test", "status": "passed", "tests_passed": 3, "targeted": True, "manifest_path": "other/Cargo.toml", "package": "other_pkg"}],
        }, det_qa_override={"ok": True, "reproduction": "waived_tdd_cap", "selected": [Path("src/lib.rs")], "existing_test_smoke": []})
        assert "Error: cannot APPROVE" in {t.name: t for t in ver_other_handoff}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "other"})

        ver_ok_handoff, ver_ok_holder = ma._make_handoff_tools("verifier", st2, None, {
            "probe_results": [{"probe_type": "assertion", "status": "passed", "tests_passed": 1, "baseline_status": "failed"}],
        }, det_qa_override={"ok": True, "reproduction": "waived_tdd_cap", "selected": [Path("src/lib.rs")], "existing_test_smoke": []})
        assert "QA decision recorded: APPROVE" in {t.name: t for t in ver_ok_handoff}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "confirmed"})
        assert ver_ok_holder["done"]

        ver_grounded_handoff, ver_grounded_holder = ma._make_handoff_tools("verifier", st2, None, {
            "files_read": ["src/lib.rs"], "probe_results": [{"probe_type": "assertion", "status": "passed", "tests_passed": 1}],
        }, det_qa_override={"ok": True, "selected": [Path("src/lib.rs")]})
        assert "QA decision recorded: REJECT" in {t.name: t for t in ver_grounded_handoff}["submit_qa_decision"].invoke({
            "decision": "REJECT", "summary": "wrong group", "objections": ["Rule registered in wrong group in `src/lib.rs` (`bug`)."],
        })
        assert ver_grounded_holder["done"]
    finally:
        st2.close()

    # 3. single run_graph_agent routes exhausted TDD retries via det_qa_exhausted_audit -> verifier
    repo3 = _mk_repo("r3")
    t3, st3 = tools_mod.make_tools(repo3, post_strip_check=False, require_reproduction=True)
    tmap3 = {t.name: t for t in t3}
    roles_seen = []
    prompts_mod = SimpleNamespace(SOLVER_PROMPT="solver", FIXER_PROMPT="f", VERIFIER_PROMPT="v")

    def fake_role_seq(role, *a, **kw):
        roles_seen.append(role)
        if role == "solver":
            if (st3.root / "src" / "lib.rs").read_text(encoding="utf-8").strip().endswith("{ 0 }"):
                tmap3["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn bug() -> i32 { 0 }", "new_text": "pub fn bug() -> i32 { 2 }"})
            return {"action": "qa", "summary": "edited"}, "handoff"
        return {"decision": "APPROVE", "summary": "verified via audit"}, "handoff"

    try:
        with monkeypatch.context() as mp:
            mp.setattr(ma._graph, "_run_role_agent", fake_role_seq)
            mp.setattr(ma._graph, "_extract_selected_source_paths", lambda _s: [Path("src/lib.rs")])
            patch3 = ma.run_graph_agent(
                repo3, "Fix `bug`", "m", "k",
                tools=t3, state=st3, client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
                trace=None, max_api_calls=80, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=prompts_mod,
            )
        assert roles_seen == ["solver", "solver", "solver", "verifier"]
        assert "pub fn bug() -> i32 { 2 }" in patch3
    finally:
        st3.close()
