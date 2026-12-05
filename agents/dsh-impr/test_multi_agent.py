"""Offline contract tests for the adaptive multi-agent architecture in baselines/test."""

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_ma_test", Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup_fake_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 0 }\n", encoding="utf-8")
    return repo


def test_multi_agent_fast_path_skips_suggester_and_submits(monkeypatch, tmp_path):
    agent_mod = _load("agent")
    repo = _setup_fake_repo(tmp_path)

    captured_roles = []
    states = []
    orig_make_tools = agent_mod.make_tools

    def cap_make_tools(r, *a, **kw):
        t, s = orig_make_tools(r, *a, **kw)
        s.post_strip_check = False
        s.require_reproduction = False
        states.append(s)
        return t, s

    monkeypatch.setattr(agent_mod, "make_tools", cap_make_tools)
    monkeypatch.setattr(agent_mod, "ChatOpenAI", Mock())

    def fake_create_agent(model, tools, system_prompt):
        tmap = {t.name: t for t in tools}
        if "Navigator & Reproducer" in system_prompt:
            role = "navigator"
        elif "Rust Architect / Suggester" in system_prompt:
            role = "suggester"
        elif "Rust Fixer" in system_prompt:
            role = "fixer"
        else:
            role = "verifier"
        captured_roles.append(role)

        def invoke(inputs, config):
            if role == "navigator":
                assert "edit_file" not in tmap
                tmap["write_regression_test"].invoke({"path": "tests/test_regression_bug.rs", "content": "#[test] fn t() {}"})
                tmap["submit_localization_bundle"].invoke({
                    "summary": "bug in src/lib.rs",
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "wrong return", "nodes": [{"path": "src/lib.rs", "symbol": "bug"}]}],
                    "reproduction_status": "runtime_failure",
                })
            elif role == "fixer":
                assert "generate_patch" not in tmap
                tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn bug() -> i32 { 0 }", "new_text": "pub fn bug() -> i32 { 1 }"})
                states[-1].pass_test(states[-1].start_test(), test_target="test_regression_bug")
                tmap["submit_for_qa"].invoke({"summary": "fixed return value"})
            elif role == "verifier":
                tmap["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "looks good"})
            return {"messages": inputs["messages"]}

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(agent_mod, "create_agent", fake_create_agent)
    trace_path = tmp_path / "trace.jsonl"
    trace = agent_mod.TraceRecorder(trace_path)
    patch = agent_mod.run_agent(repo, "Fix bug() returning 0 instead of 1.", "m", "k", trace=trace, max_api_calls=70)
    assert "+pub fn bug() -> i32 { 1 }" in patch
    assert captured_roles == ["fixer", "verifier"]
    events = [json.loads(line)["event"] for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert "multi_agent_start" in events
    assert "adaptive_route" in events
    assert "qa_gate" in events


def test_multi_agent_planned_path_escalation_and_qa_rejection(monkeypatch, tmp_path):
    agent_mod = _load("agent")
    repo = _setup_fake_repo(tmp_path)

    captured_roles = []
    states = []
    orig_make_tools = agent_mod.make_tools

    def cap_make_tools(r, *a, **kw):
        t, s = orig_make_tools(r, *a, **kw)
        s.post_strip_check = False
        s.require_reproduction = False
        states.append(s)
        return t, s

    monkeypatch.setattr(agent_mod, "make_tools", cap_make_tools)
    monkeypatch.setattr(agent_mod, "ChatOpenAI", Mock())

    fixer_runs = {"n": 0}
    verifier_runs = {"n": 0}

    def fake_create_agent(model, tools, system_prompt):
        tmap = {t.name: t for t in tools}
        if "Navigator & Reproducer" in system_prompt:
            role = "navigator"
        elif "Rust Architect / Suggester" in system_prompt:
            role = "suggester"
        elif "Rust Fixer" in system_prompt:
            role = "fixer"
        else:
            role = "verifier"
        captured_roles.append(role)

        def invoke(inputs, config):
            if role == "navigator":
                tmap["write_regression_test"].invoke({"path": "tests/test_regression_api.rs", "content": "#[test] fn t() {}"})
                tmap["submit_localization_bundle"].invoke({
                    "summary": "need new method",
                    "candidate_chains": [
                        {"chain_id": "C1", "hypothesis": "h1", "nodes": [{"path": "src/lib.rs", "symbol": "bug"}]},
                            {"chain_id": "C2", "hypothesis": "h2", "nodes": [{"path": "src/other.rs", "symbol": "bug"}]},
                    ],
                    "reproduction_status": "compile_reproduction",
                    "needs_architecture_planning": True,
                })
            elif role == "suggester":
                tmap["submit_repair_plan"].invoke({
                    "selected_chain_id": "C2" if fixer_runs["n"] > 0 else "C1",
                    "arbitration_rationale": "pick root and add the exact method",
                    "ordered_edits": [{"file": "src/lib.rs", "symbol": "bug", "description": "add timestamp_micros"}],
                    "forbidden_edits": ["do not rename bug"],
                })
            elif role == "fixer":
                fixer_runs["n"] += 1
                if fixer_runs["n"] == 1:
                    # Attempt 1 makes a bad edit then escalates
                    tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn bug() -> i32 { 0 }", "new_text": "pub fn bug() -> i32 { 999 }"})
                    tmap["escalate_for_replan"].invoke({"reason": "stuck on trait bound"})
                elif fixer_runs["n"] == 2:
                    # Attempt 2 forgot timestamp_micros -> QA should reject!
                    assert "pub fn bug() -> i32 { 999 }" in tmap["read_file"].invoke({"path": "src/lib.rs"})  # current edits are preserved across replanning
                    tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn bug() -> i32 { 999 }", "new_text": "pub fn timestamp_micros_opt() -> i32 { 1 }"})
                    states[-1].pass_test(states[-1].start_test(), test_target="test_regression_api")
                    tmap["submit_for_qa"].invoke({"summary": "added opt variant"})
                else:
                    # Attempt 3 fixes QA objection
                    assert "plan_conflicts" in inputs["messages"][-1]["content"]
                    assert "forbidden_edits" in inputs["messages"][-1]["content"]
                    tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn timestamp_micros_opt() -> i32 { 1 }", "new_text": "pub fn timestamp_micros() -> i32 { 1 }"})
                    states[-1].pass_test(states[-1].start_test(), test_target="test_regression_api")
                    tmap["submit_for_qa"].invoke({"summary": "added exact requested method"})
            elif role == "verifier":
                verifier_runs["n"] += 1
                if verifier_runs["n"] == 1:
                    # Confirm deterministic contract warning was injected into prompt!
                    assert "timestamp_micros" in inputs["messages"][-1]["content"]
                    assert "pick root and add the exact method" in inputs["messages"][-1]["content"]
                    assert "do not rename bug" in inputs["messages"][-1]["content"]
                    assert "+pub fn timestamp_micros_opt()" in inputs["messages"][-1]["content"]
                    tmap["submit_qa_decision"].invoke({
                        "decision": "REJECT",
                        "summary": "Missing exact public method",
                        "missing_requirements": ["timestamp_micros"],
                        "objections": ["Issue asked for timestamp_micros, only timestamp_micros_opt was added."],
                        "plan_consistency": "conflict",
                        "plan_conflicts": ["forbidden_edits says do not rename bug; diff replaces bug in src/lib.rs"],
                        "explanation": "The issue contract requires timestamp_micros, and verification shows the diff replaces bug contrary to the plan's forbidden edit.",
                    })
                else:
                    tmap["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "All requirements satisfied.",
                        "plan_consistency": "conflict",
                        "plan_conflicts": ["forbidden_edits says do not rename bug; diff replaces bug in src/lib.rs"],
                        "explanation": "The issue contract is satisfied by the final API, while verification confirms the stale plan conflict does not affect the requested behavior."})
            return {"messages": inputs["messages"]}

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(agent_mod, "create_agent", fake_create_agent)
    issue = "Add \x60timestamp_micros\x60 method to \x60Utc\x60."
    trace_path = tmp_path / "plan_audit.jsonl"
    patch = agent_mod.run_agent(repo, issue, "m", "k", max_api_calls=70,
                                trace=agent_mod.TraceRecorder(trace_path))
    assert "pub fn timestamp_micros() -> i32 { 1 }" in patch
    assert captured_roles == ["fixer", "suggester", "fixer", "verifier", "fixer", "verifier"]
    events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    audits = [event for event in events if event["event"] == "plan_consistency_audit"]
    assert len(audits) == 2 and all(event["status"] == "conflict" for event in audits)
    assert "forbidden_edits" in audits[0]["conflicts"][0]
    assert audits[0]["plan"]["present"] and audits[0]["patch"]["present"]
    handoffs = [event for event in events if event["event"] == "handoff_feature_snapshot" and event.get("stage") == "verifier_handoff"]
    assert handoffs[0]["features"]["plan_conflicts"]["items"] == audits[0]["conflicts"]


def test_snapshot_diff_smoke_is_warning_and_scope_gate_checks_all_flagged(tmp_path, monkeypatch):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = _setup_fake_repo(tmp_path)
    (repo / "tests").mkdir()
    (repo / "tests" / "cli_tests.rs").write_text("#[test]\nfn test_manifest() {}\n", encoding="utf-8")
    t_list, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        state.originals[Path("src/lib.rs")] = ((state.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (state.root / "src" / "lib.rs").write_text("pub fn v() -> i32 { 2 }\n", encoding="utf-8")
        t_by = {t.name: t for t in t_list}
        monkeypatch.setattr(tools_mod.shutil, "which", lambda _cmd: "cargo")
        import subprocess

        insta_fail = (
            "---- test_manifest stdout ----\n"
            "━━━━━━━━━━━━━━━━━━ Snapshot Summary ━━━━━━━━━━━━━━━━━━\n"
            "Snapshot file: tests/snapshots/m.snap\n"
            "-old\n+new\n"
            "To update snapshots run cargo insta review\n"
            "thread 'test_manifest' panicked at /cargo/insta-1.0.0/src/runtime.rs:10:5:\n"
            "snapshot assertion for 'manifest' failed\n\n"
            "test test_manifest ... FAILED\n\n"
            "test result: FAILED. 0 passed; 1 failed; 0 ignored\n"
        )

        def fake_smoke(cmd, cwd=None, **kw):
            cur = (Path(cwd) / "src" / "lib.rs").read_text(encoding="utf-8")
            if "{ 2 }" in cur:
                return subprocess.CompletedProcess(cmd, 1, insta_fail, "")
            return subprocess.CompletedProcess(cmd, 0, "test result: ok. 1 passed; 0 failed; 0 ignored\n", "")

        monkeypatch.setattr(tools_mod.subprocess, "run", fake_smoke)
        smoke = state.run_existing_test_smoke([Path("src/lib.rs")])
        assert smoke[0]["classification"] == "snapshot_diff"
        assert smoke[0].get("snapshot_hunks")
        gate = ma._smoke_gate_report(state, smoke)
        assert not gate["blocking"] and gate["warnings"]

        # Mixed snapshot + real panic must still block as code
        mixed_fail = insta_fail + "\n---- test_other stdout ----\nthread 'test_other' panicked at src/lib.rs:1:\nassertion failed: 1 == 2\n"
        assert not tools_mod._is_pure_insta_snapshot_failure(mixed_fail, "")

        # verifier_probe marks untouched_inline_test instead of failed
        (state.root / "src" / "lib.rs").write_text("pub struct Sec { pub a: u8 }\n#[cfg(test)]\nmod tests {\n    fn mk() -> super::Sec { super::Sec { a: 1 } }\n}\n", encoding="utf-8")
        state.originals[Path("src/lib.rs")] = ((state.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (state.root / "src" / "lib.rs").write_text("pub struct Sec { pub a: u8, pub b: u8 }\n#[cfg(test)]\nmod tests {\n    fn mk() -> super::Sec { super::Sec { a: 1 } }\n}\n", encoding="utf-8")
        monkeypatch.setattr(
            tools_mod.subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "error[E0063]: missing field `b` in initializer of `Sec`\n --> src/lib.rs:4:29\n"),
        )
        vp = json.loads(t_by["verifier_probe"].invoke({"probe_type": "existing_test", "lib": True}))
        assert vp["status"] == "untouched_inline_test" and vp["untouched_inline_test"] is True

        # Single-pass aggregated scope gate reports all unread flagged files on Call 1, then accepts with scope_dispute
        bb = {
            "scope_audit_mode": "lifetime",
            "horizontal_scope_text": (
                "Crate-Wide Lifetime / Trait Inventory:\n"
                "  * crates/a/src/loader.rs: traits/trait-fns=2, pub-lt=4\n"
                "  * crates/a/src/saver.rs: traits/trait-fns=1, pub-lt=3\n"
            ),
            "issue_contract": {},
        }
        act_sug = {}
        sug, sug_holder = ma._make_handoff_tools("suggester", state, bb, act_sug)
        sub = {t.name: t for t in sug}["submit_repair_plan"]
        plan = {
            "selected_chain_id": "C1",
            "arbitration_rationale": "Single file edit",
            "ordered_edits": [{"file": "crates/a/src/io.rs", "description": "Edit io"}],
            "repair_units": [{"unit_id": "u1", "description": "Edit io", "edit_indices": [0], "depends_on": []}],
        }
        gate_msg = sub.invoke(plan)
        assert "Scope Check Gate" in gate_msg and "crates/a/src/loader.rs" in gate_msg and "crates/a/src/saver.rs" in gate_msg and not sug_holder["done"]
        act_sug["files_read"] = ["crates/a/src/loader.rs"]  # Only 1 of 2 read: Call 2 still proceeds and hands dispute to Verifier
        assert "RepairPlan recorded" in sub.invoke(plan) and sug_holder["done"]
        assert "crates/a/src/saver.rs" in (bb.get("scope_dispute") or {}).get("flagged", [])

        ver, ver_holder = ma._make_handoff_tools("verifier", state, {**bb, "_last_det_qa": {"reproduction": "paired_red_green"}}, {"files_read": ["crates/a/src/loader.rs"], "probe_results": []})
        ver_sub = {t.name: t for t in ver}["submit_qa_decision"]
        ver_res = ver_sub.invoke({"decision": "APPROVE", "summary": "ok", "plan_consistency": "consistent"})
        assert "QA decision recorded: APPROVE" in ver_res and ver_holder["done"]
    finally:
        state.close()


def test_paired_templates_nostd_check_stdlib_siblings_and_gateway_retry(tmp_path, monkeypatch):
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")

    # 1. Both-binaries localized still activates cross_binary + paired templates force planned + Verifier read check
    repo = tmp_path / "dual_bin"
    (repo / "src" / "bin" / "upgrade").mkdir(parents=True)
    (repo / "src" / "bin" / "set-version").mkdir(parents=True)
    (repo / "templates").mkdir()
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "build.rs").write_text('fn main() {\n    println!("cargo:rustc-cfg=no_core_num_saturating");\n}\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "#![cfg_attr(not(feature = \"std\"), no_std)]\npub mod metadata;\npub use core::num::Wrapping;\n",
        encoding="utf-8",
    )
    (repo / "src" / "metadata.rs").write_text("pub fn resolve() {}\n", encoding="utf-8")
    (repo / "src" / "impls.rs").write_text("impl<T> Demo for num::Wrapping<T> {}\n", encoding="utf-8")
    (repo / "src" / "bin" / "upgrade" / "upgrade.rs").write_text("fn exec() {}\n", encoding="utf-8")
    (repo / "src" / "bin" / "set-version" / "set_version.rs").write_text("fn exec() {}\n", encoding="utf-8")
    (repo / "templates" / "installer.sh.j2").write_text("RECEIPT_HOME=1\n", encoding="utf-8")
    (repo / "templates" / "installer.ps1.j2").write_text("$receipt_home = 1\n", encoding="utf-8")

    _, state = tools_mod.make_tools(repo, post_strip_check=True, require_reproduction=False)
    try:
        state.ckg = ckg_mod.RustCodeGraph(state.root)
        bb_dual = {
            "issue_text": "Fix --manifest-path matching",
            "issue_contract": {},
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [
                        {"path": "src/bin/upgrade/upgrade.rs", "role": "root_candidate"},
                        {"path": "src/bin/set-version/set_version.rs", "role": "root_candidate"},
                    ],
                }],
            },
        }
        route_dual, reasons_dual = ma.route_after_navigation(bb_dual, state)
        assert route_dual == "fast" and bb_dual["scope_audit_mode"] == "cross_binary"
        assert any("cross-binary" in r for r in reasons_dual)

        bb_tpl = {
            "issue_text": "Honour XDG_CONFIG_HOME",
            "issue_contract": {},
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [{"path": "templates/installer.sh.j2", "role": "root_candidate"}],
                }],
            },
        }
        route_tpl, reasons_tpl = ma.route_after_navigation(bb_tpl, state)
        assert route_tpl == "fast" and any("paired template" in r for r in reasons_tpl)

        # Verifier APPROVE requires reading untouched paired sibling first
        ver_tools, ver_holder = ma._make_handoff_tools(
            "verifier",
            state,
            {"_last_det_qa": {"untouched_paired_siblings": ["templates/installer.ps1.j2"], "selected": []}},
            {"files_read": [], "probe_results": []},
        )
        ver_sub = {t.name: t for t in ver_tools}["submit_qa_decision"]
        paired_err = ver_sub.invoke({"decision": "APPROVE", "summary": "ok"})
        assert "Untouched paired sibling file(s)" in paired_err and not ver_holder["done"]

        # 2. Stdlib-module sibling helper surfaces num::Wrapping + lib.rs + build.rs
        sib_txt = ma._collect_stdlib_module_sibling_excerpts(
            state.root,
            {"issue_text": "Impl Demo for std::num::Saturating<T>", "issue_contract": {"requested_symbols": ["Saturating"]}},
            [{"nodes": [{"path": "src/impls.rs"}]}],
        )
        assert "num::Wrapping" in sib_txt and "src/lib.rs" in sib_txt and "build.rs" in sib_txt

        # 3. run_post_strip_check triggers --no-default-features check on no_std libs
        monkeypatch.setattr(tools_mod.shutil, "which", lambda _c: "cargo")
        seen_cmds = []

        def fake_check(cmd, cwd=None, **kw):
            seen_cmds.append(list(cmd))
            if "--no-default-features" in cmd:
                cur = (Path(cwd) / "src" / "impls.rs").read_text(encoding="utf-8")
                if "std::num" in cur:
                    return __import__("subprocess").CompletedProcess(cmd, 1, "", "error[E0433]: failed to resolve: use of undeclared crate or module `std`\n")
            return __import__("subprocess").CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr(tools_mod.subprocess, "run", fake_check)
        state.originals[Path("src/impls.rs")] = ((state.root / "src" / "impls.rs").read_bytes(), 0o644, 0)
        (state.root / "src" / "impls.rs").write_text("impl<T> Demo for std::num::Saturating<T> {}\n", encoding="utf-8")
        try:
            state.run_post_strip_check([Path("src/impls.rs")])
            raised = False
        except ValueError as exc:
            raised = "no_std verification failed" in str(exc)
        assert raised and any("--no-default-features" in c for c in seen_cmds)

        # 4. Gateway 400 cybersecurity risk filter retries with trimmed tool payloads
        monkeypatch.setattr(ma.time, "sleep", lambda *_: None)
        calls = {"n": 0}

        class _FakeAgent:
            def invoke(self, inp, config=None):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("Error code: 400 - {'error': {'message': 'Your request was flagged for possible cybersecurity risk'}}")
                assert "truncated" in inp["messages"][1]["content"]
                return {"messages": inp["messages"] + [{"role": "assistant", "content": "done"}]}

        events = []
        res = ma._invoke_agent_with_gateway_retry(
            _FakeAgent(),
            [
                {"role": "user", "content": "Check impl"},
                {"role": "tool", "tool_call_id": "1", "content": "A" * 800},
            ],
            {},
            trace=SimpleNamespace(record=lambda ev, **kw: events.append((ev, kw))),
            role="fixer",
        )
        assert calls["n"] == 2 and res["messages"][-1]["content"] == "done"
        assert any(ev == "api_gateway_safety_retry" for ev, _ in events)
    finally:
        state.close()


def test_replan_prune_force_fix_lockfile_overlay_uncompiled_field_smoke_and_probe(tmp_path, monkeypatch):
    agent_mod = _load("agent")
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")

    # 1. Navigator-reported new_public_apis forces planned even on a 1-file localization
    bb_new = {
        "issue_text": "Implement `lint/noConstantMinMax`",
        "issue_contract": ma.extract_issue_contract("Implement `lint/noConstantMinMax`"),
        "localization": {
            "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/lint.rs", "role": "root_candidate"}]}],
            "new_public_apis": ["noConstantMinMax"],
        },
    }
    route_new, _ = ma.route_after_navigation(bb_new, SimpleNamespace(ckg=None))
    assert route_new == "fast"

    # 2. Second Fixer escalate when replan=1 & relocalize=0 routes directly to Navigator; after relocalize=1, allow_escalate=False
    repo = _setup_fake_repo(tmp_path)
    orig_make_tools = agent_mod.make_tools

    def cap_tools(r, *a, **kw):
        t, s = orig_make_tools(r, *a, **kw)
        s.post_strip_check = False
        s.require_reproduction = False
        return t, s

    monkeypatch.setattr(agent_mod, "make_tools", cap_tools)
    monkeypatch.setattr(agent_mod, "ChatOpenAI", Mock())
    seen_escalate_tool = []
    nav_calls = {"n": 0}

    def fake_agent(model, tools, system_prompt):
        tmap = {t.name: t for t in tools}
        if "Navigator & Reproducer" in system_prompt:
            nav_calls["n"] += 1
            def inv(inp, config):
                tmap["submit_localization_bundle"].invoke({
                    "summary": f"s{nav_calls['n']}", "needs_architecture_planning": True,
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "role": "root_candidate"}]}],
                })
                return {"messages": inp["messages"]}
            return SimpleNamespace(invoke=inv)
        if "Rust Architect / Suggester" in system_prompt:
            def inv(inp, config):
                tmap["submit_repair_plan"].invoke({
                    "selected_chain_id": "C1", "arbitration_rationale": "plan",
                    "ordered_edits": [{"file": "src/lib.rs", "description": "edit"}],
                    "repair_units": [{"unit_id": "u1", "description": "edit", "edit_indices": [0], "depends_on": []}],
                })
                return {"messages": inp["messages"]}
            return SimpleNamespace(invoke=inv)
        if "Rust Fixer" in system_prompt:
            seen_escalate_tool.append("escalate_for_replan" in tmap)
            def inv(inp, config):
                if len(seen_escalate_tool) == 1:
                    tmap["escalate_for_replan"].invoke({"reason": "stuck on design"})
                elif len(seen_escalate_tool) == 2:
                    assert "escalate_for_replan" in tmap
                    tmap["escalate_for_replan"].invoke({"reason": "slash token lost before parser"})
                else:
                    assert "escalate_for_replan" not in tmap
                    tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn bug() -> i32 { 0 }", "new_text": "pub fn bug() -> i32 { 1 }"})
                    tmap["submit_for_qa"].invoke({"summary": "fixed"})
                return {"messages": inp["messages"]}
            return SimpleNamespace(invoke=inv)
        def inv(inp, config):
            tmap["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "ok"})
            return {"messages": inp["messages"]}
        return SimpleNamespace(invoke=inv)

    monkeypatch.setattr(agent_mod, "create_agent", fake_agent)
    patch_out = agent_mod.run_agent(repo, "Fix bug", "m", "k", max_api_calls=90)
    assert "+pub fn bug() -> i32 { 1 }" in patch_out
    assert nav_calls["n"] == 1 and seen_escalate_tool == [True, True, False]

    # 3. Cached lockfile overlay + uncompiled CKG missing-field gate + smoke diff-symbol union + same-dir siblings + probe import hints
    repo2 = tmp_path / "complex"
    (repo2 / "src" / "lexer").mkdir(parents=True)
    (repo2 / "tests").mkdir()
    (repo2 / "Cargo.toml").write_text('[package]\nname = "lexdemo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo2 / "Cargo.lock").write_text("# v4\nversion = 4\n", encoding="utf-8")
    (repo2 / "src" / "lexer" / "mod.rs").write_text(
        "mod operator;\npub struct Section<'a> {\n    pub data: &'a [u8],\n}\npub fn add_directive(section: &'a Section<'a>) -> usize {\n    section.data.len()\n}\n",
        encoding="utf-8",
    )
    (repo2 / "src" / "lexer" / "operator.rs").write_text("macro_rules! vop { () => {} }\n", encoding="utf-8")
    (repo2 / "tests" / "oneof_object.rs").write_text("#[test] fn a() {}\n", encoding="utf-8")
    (repo2 / "tests" / "directive.rs").write_text("use std::fmt::Display;\nuse lexdemo::add_directive;\n#[test] fn b() {}\n", encoding="utf-8")

    locks = tmp_path / "locks" / "demo__id-1"
    locks.mkdir(parents=True)
    (locks / "Cargo.lock").write_text("# v3\nversion = 3\n", encoding="utf-8")
    monkeypatch.setenv("RUSTBENCH_LOCKFILES_DIR", str(tmp_path / "locks"))

    t2, s2 = tools_mod.make_tools(repo2, post_strip_check=False, require_reproduction=False, instance_id="demo__id-1")
    try:
        assert "version = 3" in (s2.root / "Cargo.lock").read_text(encoding="utf-8")
        assert Path("Cargo.lock") not in s2.changed_paths()

        s2.ckg = ckg_mod.RustCodeGraph(s2.root)
        sib_dir_txt = ma._collect_same_dir_sibling_summary(s2.root, ["src/lexer/mod.rs"], ckg=s2.ckg)
        assert "src/lexer/operator.rs" in sib_dir_txt and "vop!" in sib_dir_txt

        # Edit calling section.size without declaring size on struct Section -> blocked in det_qa when uncompiled
        s2.originals[Path("src/lexer/mod.rs")] = ((s2.root / "src/lexer/mod.rs").read_bytes(), 0o644, 0)
        (s2.root / "src/lexer/mod.rs").write_text(
            "mod operator;\npub struct Section<'a> {\n    pub data: &'a [u8],\n}\npub fn add_directive(section: &'a Section<'a>) -> usize {\n    section.size as usize\n}\n",
            encoding="utf-8",
        )
        p_txt = s2.build_patch([Path("src/lexer/mod.rs")])
        field_errs = ma._detect_uncompiled_struct_field_errors(s2, [Path("src/lexer/mod.rs")], p_txt)
        assert field_errs and "Section" in field_errs[0] and "size" in field_errs[0]
        s2.post_strip_check = True
        s2.run_post_strip_check = lambda sel: {"status": "inconclusive", "warnings": ["lockfile blocker"]}
        monkeypatch.setattr(tools_mod.shutil, "which", lambda _c: None)
        qa_res = ma.run_deterministic_qa_checks(s2, {"signals": {}})
        assert not qa_res["ok"] and "Section" in qa_res["reason"] and "size" in qa_res["reason"]
        s2.post_strip_check = False

        # Smoke union adds tests/directive.rs when T_R only recommended oneof_object
        monkeypatch.setattr(tools_mod.shutil, "which", lambda _c: "cargo")
        seen_smoke = []
        import subprocess
        def fake_subproc(cmd, **kw):
            for idx, tok in enumerate(cmd):
                if tok == "--test" and idx + 1 < len(cmd):
                    seen_smoke.append(cmd[idx + 1])
            return subprocess.CompletedProcess(cmd, 0, "test result: ok. 1 passed; 0 failed\n", "")
        monkeypatch.setattr(tools_mod.subprocess, "run", fake_subproc)
        s2.select_reduced_tests = lambda *a, **k: {"recommended_targets": [{"manifest_path": "Cargo.toml", "test_target": "oneof_object"}]}
        s2.run_existing_test_smoke([Path("src/lexer/mod.rs")])
        assert "oneof_object" in seen_smoke and "directive" in seen_smoke

        # verifier_probe(assertion) returns crate test import examples on E0433 unresolved import
        t2_map = {t.name: t for t in t2}
        monkeypatch.setattr(
            tools_mod.subprocess, "run",
            lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "error[E0433]: failed to resolve: use of undeclared crate or module `wrong`\n"),
        )
        vp = json.loads(t2_map["verifier_probe"].invoke({"probe_type": "assertion", "assertion_code": "use wrong::X; assert!(true);"}))
        assert vp["status"] == "failed" and any("lexdemo::add_directive" in u for u in vp.get("test_import_examples", []))
    finally:
        s2.close()


def test_smoke_baseline_restores_dirty_git_files_empty_unit_red_qa_and_suspect_rpitit_gate(tmp_path, monkeypatch):
    import subprocess
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")

    # 1. Golden/schema self-updating test in git repo: baseline rerun must restore dirty tracked files outside originals while keeping overlaid Cargo.lock
    grepo = tmp_path / "git_golden"
    (grepo / "src").mkdir(parents=True)
    (grepo / "tests" / "schemas").mkdir(parents=True)
    (grepo / "Cargo.toml").write_text('[package]\nname = "gdemo"\nversion = "0.1.0"\n', encoding="utf-8")
    (grepo / "Cargo.lock").write_text("# orig lock\n", encoding="utf-8")
    (grepo / "src" / "lib.rs").write_text("pub fn sdl() -> &'static str { \"clean\" }\n", encoding="utf-8")
    (grepo / "tests" / "federation.rs").write_text("#[test] fn test_link_directive() {}\n", encoding="utf-8")
    (grepo / "tests" / "schemas" / "fed.graphql").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=grepo, check=True)
    subprocess.run(["git", "add", "."], cwd=grepo, check=True)
    subprocess.run(["git", "-c", "user.email=t@e.st", "-c", "user.name=t", "commit", "-q", "-m", "init"], cwd=grepo, check=True)

    glocks = tmp_path / "glocks" / "g__1"
    glocks.mkdir(parents=True)
    (glocks / "Cargo.lock").write_text("# cached lock\n", encoding="utf-8")
    monkeypatch.setenv("RUSTBENCH_LOCKFILES_DIR", str(tmp_path / "glocks"))

    _, gs = tools_mod.make_tools(grepo, post_strip_check=False, require_reproduction=False, instance_id="g__1")
    try:
        assert gs._is_git is True
        gs.originals[Path("src/lib.rs")] = ((gs.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (gs.root / "src" / "lib.rs").write_text("pub fn sdl() -> &'static str { \"@oneOf\" }\n", encoding="utf-8")
        orig_run = subprocess.run

        def fake_fed_test(cmd, cwd=None, **kw):
            if cmd[:2] == ["cargo", "test"]:
                root_c = Path(cwd)
                schema_f = root_c / "tests" / "schemas" / "fed.graphql"
                src_txt = (root_c / "src" / "lib.rs").read_text(encoding="utf-8")
                expected = "@oneOf\n" if "@oneOf" in src_txt else "clean\n"
                if schema_f.read_text(encoding="utf-8") != expected:
                    schema_f.write_text(expected, encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 101, "test test_link_directive ... FAILED\n\ntest result: FAILED. 0 passed; 1 failed; 0 ignored\n", "schema was not up-to-date")
                return subprocess.CompletedProcess(cmd, 0, "test result: ok. 1 passed; 0 failed; 0 ignored\n", "")
            return orig_run(cmd, cwd=cwd, **kw)

        monkeypatch.setattr(tools_mod.shutil, "which", lambda c: c)
        monkeypatch.setattr(tools_mod.subprocess, "run", fake_fed_test)
        smoke = gs.run_existing_test_smoke([Path("src/lib.rs")])
        assert smoke and smoke[0]["status"] == "failed"
        assert smoke[0]["baseline_status"] == "passed"
        assert smoke[0]["classification"] == "code"
        assert (gs.root / "tests" / "schemas" / "fed.graphql").read_text(encoding="utf-8") == "clean\n"
        assert (gs.root / "Cargo.lock").read_text(encoding="utf-8") == "# cached lock\n"
        gate = ma._smoke_gate_report(gs, smoke)
        assert gate["blocking"] and "New existing-test regression" in gate["blocking"][0]
    finally:
        gs.close()

    # 2. single-unit plans omit complete_repair_unit; multi-unit plans enforce substantive production edits; run_deterministic_qa_checks blocks compiled runtime-Red tests
    repo = _setup_fake_repo(tmp_path)
    t_list, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        coord_single = ma._repair_units.RepairUnitCoordinator(state, {t.name: t for t in t_list}, {})
        coord_single.configure({"ordered_edits": [{"file": "src/lib.rs", "description": "fix"}], "repair_units": [{"unit_id": "u1", "description": "fix", "edit_indices": [0]}]}, [])
        coord_single.select()
        assert "submit_for_qa(summary)" in coord_single.prompt() and "complete_repair_unit" not in coord_single.prompt()
        fix_tools_single, _ = ma._make_handoff_tools("fixer", state, {"issue_contract": {}}, {"unit_coordinator": coord_single})
        assert "complete_repair_unit" not in {t.name for t in fix_tools_single}

        coord = ma._repair_units.RepairUnitCoordinator(state, {t.name: t for t in t_list}, {})
        coord.configure({
            "ordered_edits": [
                {"file": "src/lib.rs", "description": "fix"},
                {"file": "src/other.rs", "description": "follow-up"},
            ],
            "repair_units": [
                {"unit_id": "u1", "description": "fix", "edit_indices": [0]},
                {"unit_id": "u2", "description": "follow-up", "edit_indices": [1], "depends_on": ["u1"]},
            ],
        }, [])
        coord.select()
        fix_tools, fix_holder = ma._make_handoff_tools("fixer", state, {"issue_contract": {}}, {"unit_coordinator": coord})
        comp_tool = next(t for t in fix_tools if t.name == "complete_repair_unit")
        empty_err = comp_tool.invoke({"summary": "done"})
        assert "no substantive production source edits" in empty_err and not fix_holder["done"] and coord.active == "u1"

        state.originals[Path("src/lib.rs")] = ((state.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (state.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 2 }\n", encoding="utf-8")
        ok_close = comp_tool.invoke({"summary": "edited lib"})
        assert "Unit handed to Coordinator" in ok_close and fix_holder["done"]

        (state.root / "tests").mkdir(exist_ok=True)
        (state.root / "tests" / "test_regression_x.rs").write_text("#[test] fn t() { assert!(false); }\n", encoding="utf-8")
        state.regression_tests.add(Path("tests/test_regression_x.rs"))
        state.originals[Path("tests/test_regression_x.rs")] = None
        tok = state.start_test()
        state.fail_test(tok, manifest_path="Cargo.toml", test_target="test_regression_x", executed=1, failures=["t"], returncode=101)
        det_red = ma.run_deterministic_qa_checks(state, {"signals": {}})
        assert not det_red["ok"] and det_red.get("runtime_red_targets") == ["Cargo.toml::test_regression_x"]
    finally:
        state.close()

    # 3. CKG StackFuture<'a> is not [suspect]; [suspect] RPITIT pub traits cannot be skipped in submit_repair_plan or Verifier APPROVE
    lt_repo = tmp_path / "rpitit"
    (lt_repo / "src").mkdir(parents=True)
    (lt_repo / "Cargo.toml").write_text('[package]\nname = "rpitit"\nversion = "0.1.0"\n', encoding="utf-8")
    (lt_repo / "src" / "lib.rs").write_text("pub mod io;\npub mod loader;\npub mod server;\n", encoding="utf-8")
    (lt_repo / "src" / "io.rs").write_text(
        "pub trait Reader {\n    fn read_to_end<'a>(&'a mut self, buf: &'a mut Vec<u8>) -> StackFuture<'a, usize>;\n}\n",
        encoding="utf-8",
    )
    (lt_repo / "src" / "loader.rs").write_text(
        "pub trait AssetLoader: Send + Sync + 'static {\n"
        "    fn load<'a>(&'a self, reader: &'a mut dyn Reader, load_context: &'a mut Ctx) -> impl ConditionalSendFuture<Output = ()>;\n"
        "}\n",
        encoding="utf-8",
    )
    (lt_repo / "src" / "server.rs").write_text("pub struct S;\nimpl S { pub fn get<'a>(&'a self) {} }\n", encoding="utf-8")
    graph = ckg_mod.RustCodeGraph(lt_repo)
    inv_txt = graph.summarize_horizontal_scope(["src/server.rs"], mode="lifetime", max_chars=2400)
    assert not any("StackFuture" in ln for ln in inv_txt.splitlines() if "[suspect]" in ln)
    assert "-> impl ConditionalSendFuture" in inv_txt

    _, st_rp = tools_mod.make_tools(lt_repo, post_strip_check=False, require_reproduction=False)
    try:
        bb_rp = {"scope_audit_mode": "lifetime", "horizontal_scope_text": inv_txt, "issue_contract": {}}
        act_rp = {"files_read": ["src/loader.rs", "src/io.rs"]}
        sug_t, sug_h = ma._make_handoff_tools("suggester", st_rp, bb_rp, act_rp)
        sub_p = {t.name: t for t in sug_t}["submit_repair_plan"]
        single_plan = {
            "selected_chain_id": "C1",
            "arbitration_rationale": "Server only",
            "ordered_edits": [{"file": "src/server.rs", "description": "Simplify"}],
            "repair_units": [{"unit_id": "u1", "description": "Simplify", "edit_indices": [0], "depends_on": []}],
        }
        gate_rpitit = sub_p.invoke(single_plan)
        assert "Scope Check Gate" in gate_rpitit and "src/loader.rs" in gate_rpitit and not sug_h["done"]
        assert "RepairPlan recorded" in sub_p.invoke(single_plan) and sug_h["done"]
        assert "src/loader.rs" in (bb_rp.get("scope_dispute") or {}).get("suspect_traits", [])

        st_rp.originals[Path("src/server.rs")] = ((st_rp.root / "src" / "server.rs").read_bytes(), 0o644, 0)
        (st_rp.root / "src" / "server.rs").write_text("pub struct S;\nimpl S { pub fn get(&self) {} }\n", encoding="utf-8")
        ver_t, ver_h = ma._make_handoff_tools(
            "verifier", st_rp, {**bb_rp, "_last_det_qa": {"reproduction": "unverified"}},
            {"files_read": ["src/loader.rs", "src/io.rs"], "probe_results": []},
        )
        ver_res = {t.name: t for t in ver_t}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "ok"})
        assert "QA decision recorded: APPROVE" in ver_res and ver_h["done"]
    finally:
        st_rp.close()


def test_untouched_cfg_test_e0195_prod_ok_unit_orphan_and_verifier_wrapup(tmp_path, monkeypatch):
    import subprocess
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    diag_mod = _load("rust_diagnostics")

    # 1. cargo_check(tests=True) with E0195/E0491 strictly inside untouched #[cfg(test)] passes production check
    repo = tmp_path / "cfg_trait"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "cfg_trait"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "loader.rs").write_text("pub trait AssetLoader { fn load(&self) {} }\n", encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "pub mod loader;\npub mod meta;\n"
        "pub struct Prod;\n"
        "#[cfg(test)]\nmod tests {\n    struct Dummy;\n    impl crate::loader::AssetLoader for Dummy { fn load(&self) {} }\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "meta.rs").write_text("pub fn ok() {}\n", encoding="utf-8")
    t_list, st = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        def fake_cargo_diag(cmd, cwd=None, **kw):
            if "--tests" in cmd:
                msg = json.dumps({
                    "reason": "compiler-message",
                    "message": {
                        "level": "error",
                        "code": {"code": "E0195"},
                        "message": "lifetime parameters or bounds on method `load` do not match the trait declaration",
                        "spans": [{"file_name": "src/lib.rs", "line_start": 7, "line_end": 7, "column_start": 5, "column_end": 10, "is_primary": True}],
                        "children": [],
                    },
                })
                return subprocess.CompletedProcess(cmd, 101, stdout=msg + "\n", stderr="error: could not compile `cfg_trait` (lib test)\n")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="Finished `dev` target\n")

        monkeypatch.setattr(diag_mod.subprocess, "run", fake_cargo_diag)
        chk = diag_mod.make_cargo_check_tool(
            st.root,
            lambda p: (st.root / p).resolve(),
            on_result=st.record_check_result,
            is_untouched_test_only=st.is_untouched_test_only_diagnostics,
        )
        res = json.loads(chk.invoke({"tests": True}))
        assert res["exit_code"] != 0
        assert res.get("production_compile_ok") is True
        assert res.get("untouched_test_only_errors") is True
        assert st.lifetime_error_files() == {}
        assert st.stuck_status()["compile_repeats"] == 0

        tools_map = {t.name: t for t in t_list}
        tools_map["cargo_check"] = chk
        coord = ma._repair_units.RepairUnitCoordinator(st, tools_map, {})
        coord.configure({
            "ordered_edits": [{"file": "src/loader.rs", "description": "elide loader"}],
            "repair_units": [{
                "unit_id": "u_loader", "description": "loader", "edit_indices": [0],
                "depends_on": [], "refutation_signals": ["E0195", "E0491"],
                "verification": [{"tool": "cargo_check", "arguments": {"tests": True}}],
            }],
        }, [])
        coord.select()
        ok_verify, _ = coord.verify(complete=True, summary="prod ok")
        assert ok_verify is True and coord._unit("u_loader")["status"] == "verified"

        # Negative control: E0195 in production lines IS still recorded and not exempted
        def fake_prod_fail(cmd, cwd=None, **kw):
            msg = json.dumps({
                "reason": "compiler-message",
                "message": {
                    "level": "error",
                    "code": {"code": "E0195"},
                    "message": "lifetime parameters do not match",
                    "spans": [{"file_name": "src/loader.rs", "line_start": 1, "line_end": 1, "column_start": 1, "column_end": 5, "is_primary": True}],
                    "children": [],
                },
            })
            return subprocess.CompletedProcess(cmd, 101, stdout=msg + "\n", stderr="error\n")

        monkeypatch.setattr(diag_mod.subprocess, "run", fake_prod_fail)
        res_neg = json.loads(chk.invoke({"tests": True}))
        assert not res_neg.get("production_compile_ok")
        assert "src/loader.rs" in st.lifetime_error_files()

        # 2. RepairUnitCoordinator shared-file rollback & replan orphan cleanup
        st.originals[Path("src/loader.rs")] = ((st.root / "src" / "loader.rs").read_bytes(), 0o644, 0)
        st.originals[Path("src/meta.rs")] = ((st.root / "src" / "meta.rs").read_bytes(), 0o644, 0)
        coord2 = ma._repair_units.RepairUnitCoordinator(st, {t.name: t for t in t_list}, {})
        coord2.configure({
            "ordered_edits": [
                {"file": "src/loader.rs", "description": "edit loader"},
                {"file": "src/meta.rs", "description": "edit meta"},
            ],
            "repair_units": [
                {"unit_id": "u_l", "description": "l", "edit_indices": [0], "depends_on": []},
                {"unit_id": "u_m", "description": "m", "edit_indices": [1], "depends_on": []},
            ],
        }, [])
        coord2.select()
        (st.root / "src" / "loader.rs").write_text("pub trait AssetLoader { fn load(&self); }\n", encoding="utf-8")
        coord2._unit("u_l")["completed_changes"] = ["src/loader.rs"]
        coord2._unit("u_l")["status"] = "verified"
        coord2.active = None
        coord2.select()
        (st.root / "src" / "meta.rs").write_text("pub fn changed() {}\n", encoding="utf-8")
        # Replan drops u_l & u_m without explicit forbidden_edits -> unplanned changes stay preserved
        st.originals[Path("src/lib.rs")] = ((st.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        coord2.configure({
            "ordered_edits": [{"file": "src/lib.rs", "description": "only lib"}],
            "repair_units": [{"unit_id": "u_lib", "description": "lib", "edit_indices": [0], "depends_on": []}],
        }, [])
        assert (st.root / "src" / "loader.rs").read_text(encoding="utf-8") == "pub trait AssetLoader { fn load(&self); }\n"
        assert (st.root / "src" / "meta.rs").read_text(encoding="utf-8") == "pub fn changed() {}\n"
        assert coord2.blackboard.get("preserved_unplanned_paths") == ["src/loader.rs", "src/meta.rs"]

        # Explicit forbidden_edits on replan DOES restore those unplanned prior files
        coord2_forbid = ma._repair_units.RepairUnitCoordinator(st, {t.name: t for t in t_list}, {})
        coord2_forbid.configure({
            "ordered_edits": [
                {"file": "src/loader.rs", "description": "edit loader"},
                {"file": "src/meta.rs", "description": "edit meta"},
            ],
            "repair_units": [
                {"unit_id": "u_l", "description": "l", "edit_indices": [0], "depends_on": []},
                {"unit_id": "u_m", "description": "m", "edit_indices": [1], "depends_on": []},
            ],
        }, [])
        coord2_forbid.configure({
            "ordered_edits": [{"file": "src/lib.rs", "description": "only lib"}],
            "forbidden_edits": ["Do not modify src/loader.rs or src/meta.rs"],
            "repair_units": [{"unit_id": "u_lib", "description": "lib", "edit_indices": [0], "depends_on": []}],
        }, [])
        assert (st.root / "src" / "loader.rs").read_text(encoding="utf-8") == "pub trait AssetLoader { fn load(&self) {} }\n"
        assert (st.root / "src" / "meta.rs").read_text(encoding="utf-8") == "pub fn ok() {}\n"
    finally:
        st.close()

    # 3. Verifier wrapup preserves blocked APPROVE error & fallback emits specific missing_requirements
    repo_v = tmp_path / "ver_wrap"
    (repo_v / "src").mkdir(parents=True)
    (repo_v / "Cargo.toml").write_text('[package]\nname = "vw"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo_v / "src" / "loader.rs").write_text(
        "pub trait L { fn load<'a>(&'a self, ctx: &'a mut C) -> impl Future<Output = ()>; }\n", encoding="utf-8"
    )
    (repo_v / "src" / "server.rs").write_text("pub struct S;\nimpl S { pub fn get<'a>(&'a self) {} }\n", encoding="utf-8")
    _, st_v = tools_mod.make_tools(repo_v, post_strip_check=False, require_reproduction=False)
    try:
        st_v.originals[Path("src/server.rs")] = ((st_v.root / "src" / "server.rs").read_bytes(), 0o644, 0)
        (st_v.root / "src" / "server.rs").write_text("pub struct S;\nimpl S { pub fn get(&self) {} }\n", encoding="utf-8")
        scope_inv = _load("rust_ckg").RustCodeGraph(repo_v).summarize_horizontal_scope(["src/server.rs"], mode="lifetime", max_chars=2000)
        bb_v = {"scope_audit_mode": "lifetime", "horizontal_scope_text": scope_inv, "_last_det_qa": {"reproduction": "unverified"}, "qa_history": []}
        act_v = {"files_read": ["src/loader.rs"], "probe_results": []}
        ver_tools, ver_holder = ma._make_handoff_tools("verifier", st_v, bb_v, act_v)
        sub_dec = {t.name: t for t in ver_tools}["submit_qa_decision"]
        blocked_msg = sub_dec.invoke({"decision": "APPROVE", "summary": "try approve"})
        assert "QA decision recorded: APPROVE" in blocked_msg and ver_holder["done"]

        # Shared-file cross-unit rollback pulls in co-owning units so partial edits aren't split
        coord3 = ma._repair_units.RepairUnitCoordinator(st_v, {}, {})
        st_v.originals[Path("src/loader.rs")] = ((st_v.root / "src" / "loader.rs").read_bytes(), 0o644, 0)
        coord3.configure({
            "ordered_edits": [
                {"file": "src/loader.rs", "description": "loader"},
                {"file": "src/server.rs", "description": "server"},
            ],
            "repair_units": [
                {"unit_id": "u1", "description": "u1", "edit_indices": [0], "depends_on": []},
                {"unit_id": "u2", "description": "u2", "edit_indices": [1], "depends_on": []},
            ],
        }, [])
        coord3.select()
        coord3._unit("u1")["completed_changes"] = ["src/shared.rs"]
        coord3._unit("u1")["inputs"] = {}
        coord3._unit("u1")["status"] = "verified"
        coord3.active = None
        coord3.select()
        assert coord3.active == "u2"
        st_v.originals[Path("src/shared.rs")] = (b"orig\n", 0o644, 0)
        (st_v.root / "src" / "shared.rs").write_text("dirty\n", encoding="utf-8")
        coord3._unit("u2")["touched"].add("src/shared.rs")
        rolled = coord3.rollback({"u2"})
        assert set(rolled) == {"u1", "u2"}
        assert coord3._unit("u1")["status"] == "pending"

        # _run_role_agent wrapup preserves blocked tool feedback and _exec_verifier_step surfaces missing_requirements
        def fake_wrapup_blocked(role, *a, **kw):
            return None, "stage_cap_reached"

        orig_make_handoff = ma._make_handoff_tools

        def wrapped_handoff(role, state_a, bb_a, act_a, **kw):
            tools_h, holder_h = orig_make_handoff(role, state_a, bb_a, act_a, **kw)
            if role == "verifier":
                {t.name: t for t in tools_h}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "try"})
            return tools_h, holder_h

        monkeypatch.setattr(ma, "_run_role_agent", fake_wrapup_blocked)
        monkeypatch.setattr(ma, "_make_handoff_tools", wrapped_handoff)
        ctx_v = SimpleNamespace(
            issue="Simplify lifetimes",
            issue_contract={"signals": {}},
            state=st_v,
            blackboard=bb_v,
            tools_by_name={},
            client=SimpleNamespace(_calls_made=0, _max_calls=80),
            trace=None,
            model="m",
            api_key="k",
            base_url=None,
            compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None,
            chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(VERIFIER_PROMPT="ver"),
            role_callback_cls=None,
            budgets={"verifier_cap": 4, "verifier_reserve": 2},
            qa_rounds=0,
        )
        dec_fb, pay_fb, _ = ma._exec_verifier_step(ctx_v, {"selected": [Path("src/server.rs")], "hygiene": {"patch": "--- a/src/server.rs\n+++ b/src/server.rs\n"}, "reproduction": "unverified"})
        assert dec_fb == "REJECT"
    finally:
        st_v.close()


def test_in_module_regression_does_not_mask_untouched_inline_test_exemptions(tmp_path, monkeypatch):
    tools_mod = _load("tools")
    repo = tmp_path / "aya_like"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "Cargo.toml").write_text('[package]\nname = "aya_like"\nversion = "0.1.0"\n', encoding="utf-8")
    orig_mod = (
        "pub struct Section { pub address: u64 }\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use super::*;\n"
        "    fn fake_section() -> Section {\n"
        "        Section {\n"
        "            address: 0,\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    (repo / "src" / "lib.rs").write_text("pub mod obj;\n", encoding="utf-8")
    (repo / "src" / "obj.rs").write_text(orig_mod, encoding="utf-8")
    (repo / "tests" / "test_regression_standalone.rs").write_text(
        "#[test] fn standalone() { let _ = aya_like::obj::Section { address: 0 }; }\n",
        encoding="utf-8",
    )

    t_list, st = tools_mod.make_tools(repo, post_strip_check=True, require_reproduction=False)
    try:
        obj_rel = Path("src/obj.rs")
        standalone_rel = Path("tests/test_regression_standalone.rs")
        st.originals[obj_rel] = (orig_mod.encode("utf-8"), 0o644, 0)
        st.regression_tests.add(obj_rel)
        st.regression_tests.add(standalone_rel)
        st.in_module_regressions[obj_rel] = {
            "name": "__test_regression_bss_size",
            "manifest": Path("Cargo.toml"),
            "content": "#[test] fn reg() {}",
            "fn_names": {"reg"},
        }
        updated_mod = (
            "pub struct Section { pub address: u64, pub size: u64 }\n"
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    use super::*;\n"
            "    fn fake_section() -> Section {\n"
            "        Section {\n"
            "            address: 0,\n"
            "        }\n"
            "    }\n"
            "}\n"
            "// __TEST_REGRESSION_START: __test_regression_bss_size__\n"
            "#[cfg(test)]\n"
            "mod __test_regression_bss_size {\n"
            "    use super::*;\n"
            "    #[test]\n"
            "    fn reg() {\n"
            "        let _ = Section { address: 0 };\n"
            "    }\n"
            "}\n"
            "// __TEST_REGRESSION_END: __test_regression_bss_size__\n"
        )
        (st.root / obj_rel).write_text(updated_mod, encoding="utf-8")

        # 1. Pre-existing untouched #[cfg(test)] block inside the same file as in_module_regressions IS exempted
        diag_existing = [{
            "level": "error",
            "code": "E0063",
            "message": "missing field `size` in initializer of `Section`",
            "spans": [{"file_name": "src/obj.rs", "line_start": 6, "is_primary": True}],
        }]
        assert st.is_untouched_test_only_diagnostics(diag_existing) is True
        err_existing = "error[E0063]: missing field `size` in initializer of `Section`\n --> src/obj.rs:6:9\n"
        assert tools_mod._compile_errors_only_in_untouched_inline_tests(
            st.root, err_existing, st.originals, st.regression_tests, st.in_module_regressions
        ) is True

        # 2. Error inside the injected __TEST_REGRESSION_START..END block is NOT treated as untouched (even without originals)
        diag_injected = [{
            "level": "error",
            "code": "E0063",
            "message": "missing field `size` in initializer of `Section`",
            "spans": [{"file_name": "src/obj.rs", "line_start": 17, "is_primary": True}],
        }]
        assert st.is_untouched_test_only_diagnostics(diag_injected) is False
        err_injected = "error[E0063]: missing field `size` in initializer of `Section`\n --> src/obj.rs:17:17\n"
        assert tools_mod._compile_errors_only_in_untouched_inline_tests(
            st.root, err_injected, {}, st.regression_tests, st.in_module_regressions
        ) is False

        # 3. Standalone regression test file (not in in_module_regressions) is STILL rejected
        assert tools_mod._loc_in_untouched_tests(
            st.root, "tests/test_regression_standalone.rs", 1,
            st.originals, st.regression_tests, st.in_module_regressions,
        ) is False

        # 4. run_post_strip_check strips in-module test and succeeds when only untouched #[cfg(test)] fails
        monkeypatch.setattr(tools_mod.shutil, "which", lambda name: "/usr/bin/cargo" if name == "cargo" else None)

        def fake_post_strip_run(cmd, cwd=None, **kw):
            cur = (st.root / obj_rel).read_text(encoding="utf-8")
            if "--tests" in cmd and "pub size: u64" in cur:
                assert "__TEST_REGRESSION_START" not in cur
                return subprocess.CompletedProcess(
                    cmd, 101, stdout="", stderr=err_existing + "error: could not compile `aya_like` (lib test)\n",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="Finished `dev` target\n")

        monkeypatch.setattr(tools_mod.subprocess, "run", fake_post_strip_run)
        res_post = st.run_post_strip_check([obj_rel])
        assert any("Production targets passed under post-strip check" in w for w in res_post["warnings"])
        assert (st.root / obj_rel).read_text(encoding="utf-8") == updated_mod
    finally:
        st.close()


def test_p2_rpitit_saved_asset_impl_mismatch_and_scope_gap_qa_routing(tmp_path, monkeypatch):
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")
    diag_mod = _load("rust_diagnostics")

    # 1. SavedAsset<'a, T> generic param lifetime does not flag [suspect] RPITIT; ref-only RPITIT traits still do
    repo = tmp_path / "p2_asset"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "p2_asset"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub mod loader;\npub mod meta;\npub mod process;\npub mod saver;\npub mod server;\n", encoding="utf-8")
    (repo / "src" / "saver.rs").write_text(
        "pub trait AssetSaver {\n"
        "    fn save<'a>(&'a self, writer: &'a mut Writer, asset: SavedAsset<'a, Self::Asset>, settings: &'a Self::Settings) -> impl Future<Output = ()>;\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "process.rs").write_text(
        "pub trait Process {\n    fn process<'a>(&'a self, ctx: &'a mut Ctx, writer: &'a mut Writer) -> impl Future<Output = ()>;\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "loader.rs").write_text(
        "pub trait AssetLoader {\n    fn load<'a>(&'a self, ctx: &'a mut Ctx) -> impl Future<Output = ()>;\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "meta.rs").write_text(
        "impl crate::loader::AssetLoader for () {\n    fn load<'a>(&'a self, _ctx: &'a mut Ctx) {}\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "server.rs").write_text("pub struct S;\nimpl S { pub fn get<'a>(&'a self) {} }\n", encoding="utf-8")
    inv_txt = ckg_mod.RustCodeGraph(repo).summarize_horizontal_scope(["src/server.rs"], mode="lifetime", max_chars=4000)
    suspect_traits = ma._extract_suspect_rpitit_trait_files(inv_txt)
    assert "src/saver.rs" not in suspect_traits
    assert "src/process.rs" in suspect_traits and "src/loader.rs" in suspect_traits

    # 2. Untouched companion impl signature mismatch (meta.rs) must NOT refute or exempt loader.rs with E0491
    t_list, st = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        def fake_untouched_impl_check(cmd, cwd=None, **kw):
            msgs = [
                json.dumps({
                    "reason": "compiler-message",
                    "message": {
                        "level": "error",
                        "code": {"code": "E0491"},
                        "message": "in type `&mut Ctx`, reference has a longer lifetime",
                        "spans": [{"file_name": "src/meta.rs", "line_start": 2, "is_primary": True}],
                        "children": [],
                    },
                }),
                json.dumps({
                    "reason": "compiler-message",
                    "message": {
                        "level": "error",
                        "code": None,
                        "message": "`impl` item signature doesn't match `trait` item signature",
                        "spans": [{"file_name": "src/meta.rs", "line_start": 2, "is_primary": True}],
                        "children": [],
                    },
                }),
            ]
            return subprocess.CompletedProcess(cmd, 101, stdout="\n".join(msgs) + "\n", stderr="error\n")

        with monkeypatch.context() as mp:
            mp.setattr(diag_mod.subprocess, "run", fake_untouched_impl_check)
            chk = diag_mod.make_cargo_check_tool(st.root, lambda p: (st.root / p).resolve(), on_result=st.record_check_result)
            tools_map = {t.name: t for t in t_list}
            tools_map["cargo_check"] = chk
            coord = ma._repair_units.RepairUnitCoordinator(st, tools_map, {})
            coord.configure({
                "ordered_edits": [
                    {"file": "src/loader.rs", "description": "elide loader"},
                    {"file": "src/meta.rs", "description": "elide meta impl"},
                ],
                "repair_units": [{
                    "unit_id": "u_loader", "description": "loader+impl", "edit_indices": [0, 1], "depends_on": [],
                    "refutation_signals": ["E0491", "E0195"],
                    "verification": [{"tool": "cargo_check", "arguments": {"tests": True}}],
                }],
            }, [])
            coord.select()
            st.originals[Path("src/loader.rs")] = ((st.root / "src" / "loader.rs").read_bytes(), 0o644, 0)
            st.invalidate_write()
            (st.root / "src" / "loader.rs").write_text("pub trait AssetLoader { fn load(&self, ctx: &mut Ctx) -> impl Future<Output = ()>; }\n", encoding="utf-8")
            ok_u, _ = coord.verify(complete=False, summary="loader")
            assert ok_u is False
            assert coord._unit("u_loader")["refuted_by"] == ""
            assert "src/meta.rs" in coord._unit("u_loader")["blocker"]
            assert "src/loader.rs" not in st.lifetime_error_files()

            # Once meta.rs itself is edited and still emits E0491, real counterevidence and refutation DO trigger
            st.originals[Path("src/meta.rs")] = ((st.root / "src" / "meta.rs").read_bytes(), 0o644, 0)
            st.invalidate_write()
            (st.root / "src" / "meta.rs").write_text("impl crate::loader::AssetLoader for () { fn load(&self, _ctx: &mut Ctx) {} }\n", encoding="utf-8")
            ok_u2, _ = coord.verify(complete=True, summary="loader+meta")
            assert ok_u2 is False and coord._unit("u_loader")["refuted_by"] == "E0491"
            assert "src/meta.rs" in st.lifetime_error_files()
    finally:
        st.close()

    # 3. Verifier missing_requirements outside planned_scope escalates directly to Suggester on QA Round 1
    #    even when Fixer already consumed ctx.max_escalations, and passes last_qa_feedback to suggester.
    qa_dir = tmp_path / "qa_scope_gap"
    qa_dir.mkdir()
    repo3 = _setup_fake_repo(qa_dir)
    (repo3 / "src" / "process.rs").write_text("pub fn proc() {}\n", encoding="utf-8")
    t_list3, st3 = tools_mod.make_tools(repo3, post_strip_check=False, require_reproduction=False)
    try:
        prompts_mod = SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver")
        role_calls = []
        sug_prompts_seen = []
        fix_phase = 0

        def fake_run_role3(role, sys_p, user_p, *a, **kw):
            nonlocal fix_phase
            role_calls.append(role)
            if role == "navigator":
                return {
                    "summary": "bug in lib",
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
                    "reproduction_status": "not_reproduced",
                    "needs_architecture_planning": True,
                }, "handoff"
            if role == "suggester":
                sug_prompts_seen.append(user_p)
                if len(sug_prompts_seen) <= 2:
                    return {
                        "action": "plan",
                        "selected_chain_id": "C1",
                        "arbitration_rationale": "lib only",
                        "ordered_edits": [{"file": "src/lib.rs", "description": "edit lib"}],
                        "repair_units": [{"unit_id": "u_lib", "description": "lib", "edit_indices": [0], "depends_on": []}],
                    }, "handoff"
                return {
                    "action": "plan",
                    "selected_chain_id": "C1",
                    "arbitration_rationale": "include process.rs from QA",
                    "ordered_edits": [
                        {"file": "src/lib.rs", "description": "edit lib"},
                        {"file": "src/process.rs", "description": "edit process"},
                    ],
                    "repair_units": [
                        {"unit_id": "u_lib", "description": "lib", "edit_indices": [0], "depends_on": []},
                        {"unit_id": "u_proc", "description": "proc", "edit_indices": [1], "depends_on": []},
                    ],
                }, "handoff"
            if role == "fixer":
                fix_phase += 1
                if fix_phase == 1:
                    return {"action": "escalate", "reason": "need replan"}, "handoff"
                if fix_phase == 2:
                    st3.originals[Path("src/lib.rs")] = ((st3.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
                    (st3.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
                    return {"action": "qa", "summary": "lib fixed"}, "handoff"
                st3.originals[Path("src/process.rs")] = ((st3.root / "src" / "process.rs").read_bytes(), 0o644, 0)
                (st3.root / "src" / "process.rs").write_text("pub fn proc() -> i32 { 2 }\n", encoding="utf-8")
                return {"action": "qa", "summary": "process added"}, "handoff"
            if role == "verifier":
                if not (st3.root / "src" / "process.rs").read_text(encoding="utf-8").endswith("{ 2 }\n"):
                    return {
                        "decision": "REJECT",
                        "summary": "Missing src/process.rs",
                        "missing_requirements": ["src/process.rs"],
                    }, "handoff"
                return {"decision": "APPROVE", "summary": "complete"}, "handoff"
            raise AssertionError(f"unexpected role {role}")

        def fake_det_qa3(st_arg, contract, **kw):
            sel = list(st_arg.changed_paths())
            return {
                "ok": True, "reason": "", "selected": sel,
                "hygiene": {"patch": st_arg.build_patch(sel), "doctest_shifts": []},
                "missing_contract_apis": [], "existing_test_failures": [],
                "added_inline_tests": [], "modified_inline_tests": [],
                "static_manifest_tests": [], "existing_test_smoke": [],
                "reproduction": "unverified", "passed_on_original": False,
            }

        monkeypatch.setattr(ma, "_run_role_agent", fake_run_role3)
        monkeypatch.setattr(st3, "verified", lambda: True)
        monkeypatch.setattr(ma, "run_deterministic_qa_checks", fake_det_qa3)
        patch3 = ma.run_graph_agent(
            repo3, "Simplify `bug`", "m", "k",
            tools=t_list3,
            state=st3, client=SimpleNamespace(_calls_made=0, _max_calls=40),
            trace=None, max_api_calls=40, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None, prompts_mod=prompts_mod,
        )
        assert "+++ b/src/lib.rs" in patch3
        assert role_calls == ["navigator", "fixer", "suggester", "fixer", "verifier", "fixer", "verifier"]
    finally:
        st3.close()


def test_slim_contract_task_kind_skip_redundant_align_and_aggregated_plan_gate(tmp_path, monkeypatch):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = _setup_fake_repo(tmp_path)
    (repo / "src" / "other.rs").write_text("pub fn helper() -> i32 { 1 }\n", encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub mod other;\npub fn bug() -> i32 { 0 }\n", encoding="utf-8")
    (repo / "templates").mkdir()
    (repo / "templates" / "inst.sh.j2").write_text("echo sh\n", encoding="utf-8")
    (repo / "templates" / "inst.ps1.j2").write_text("Write-Host ps\n", encoding="utf-8")
    tools, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        # 1. Ordinary bug report mentioning "failing test" & "expected" never enables _allows_test_changes
        bug_issue = "Failing test assertion in `bug`: expected 1, got 0. Existing tests fail."
        ctx = ma._init_orchestration_ctx(
            repo, bug_issue, "m", "k", None,
            tools=tools, state=state, client=SimpleNamespace(_calls_made=0, _max_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver"),
            role_callback_cls=None,
        )
        assert state._allows_test_changes is False

        nav_tools, nav_holder = ma._make_handoff_tools("navigator", state, ctx.blackboard, {})
        sub_nav = next(t for t in nav_tools if t.name == "submit_localization_bundle")
        sub_nav.invoke({
            "summary": "Fix bug in src/lib.rs and add new_api",
            "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
            "new_public_apis": ["new_api"],
            "task_kind": "code",
        })
        assert state._allows_test_changes is False
        assert nav_holder["payload"]["new_public_apis"] == ["new_api"]
        assert "new_api" in ctx.blackboard["issue_contract"]["new_api_candidates"]
        assert ma._check_missing_contract_apis(ctx.blackboard["issue_contract"], "+pub fn x() {}\n", state) == ["new_api"]

        # Explicit task_kind="test_update" unlocks test changes; "docs_only" sets doc signals
        sub_nav.invoke({
            "summary": "Update snapshot test expectations",
            "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
            "task_kind": "test_update",
        })
        assert state._allows_test_changes is True
        sub_nav.invoke({
            "summary": "Clarify rustdoc",
            "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
            "task_kind": "docs_only",
        })
        assert state._allows_test_changes is False
        assert ctx.blackboard["issue_contract"]["signals"]["requests_documentation_change"] is True

        # 2. Prompts omit duplicated Issue Contract JSON and handoff card uses rationale/summary
        ctx.blackboard["localization"] = {
            "summary": "loc summary",
            "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
        }
        ctx.candidate_policy = ma._repair_candidates.CandidatePolicy(ctx.blackboard, state, None)
        seen_sug_prompts = []
        monkeypatch.setattr(
            ma,
            "_run_role_agent",
            lambda role, sys_p, user_p, *a, **kw: (seen_sug_prompts.append(user_p) or {"action": "plan", "selected_chain_id": "C1", "arbitration_rationale": "plan rationale", "ordered_edits": [{"file": "src/lib.rs", "description": "fix"}]}, "completed"),
        )
        ma._exec_suggester_step(ctx, attempt=1)
        assert "Issue Contract:" not in seen_sug_prompts[0] and "Issue:\n" in seen_sug_prompts[0]
        ver_prompt = ma._build_verifier_prompt(
            bug_issue, ctx.issue_contract,
            {"selected": [Path("src/lib.rs")], "hygiene": {"patch": "--- a/src/lib.rs\n+++ b/src/lib.rs\n", "doctest_shifts": []}},
            state, ctx.blackboard,
        )
        assert "Issue Contract:" not in ver_prompt and "Issue:\n" in ver_prompt
        card = ma.build_handoff_card(ctx.issue_contract, ctx.blackboard)
        assert "expected=plan rationale" in card

        # 3. _run_nav_reflective_alignment skips extra LLM call when suggester_locked=True
        align_calls = {"n": 0}
        monkeypatch.setattr(ma, "_build_nav_wrapup_context", lambda *a, **kw: (align_calls.__setitem__("n", align_calls["n"] + 1) or []))
        two_chains = {
            "candidate_chains": [
                {"chain_id": "C1", "nodes": [{"path": "src/lib.rs"}]},
                {"chain_id": "C2", "nodes": [{"path": "src/other.rs"}]},
            ],
            "needs_architecture_planning": True,
        }
        out_locked = ma._run_nav_reflective_alignment(
            ctx, [sub_nav], {"done": False, "payload": None}, two_chains,
            nav_auto_synthesized=False, nav_outcome="completed", suggester_locked=True,
        )
        assert out_locked is two_chains and align_calls["n"] == 0

        # 4. Single-pass aggregated gate combines Scope Check + Companion File Notice in ONE rejection
        bb_agg = {
            "scope_audit_mode": "lifetime",
            "horizontal_scope_text": "Crate-Wide Lifetime / Trait Inventory:\n  * src/other.rs: traits/trait-fns=1, pub-lt=2\n",
            "localization": {"candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/lib.rs", "role": "root_candidate"}]}]},
            "issue_contract": {},
        }
        sug_t, sug_h = ma._make_handoff_tools("suggester", state, bb_agg, {})
        sub_plan = next(t for t in sug_t if t.name == "submit_repair_plan")
        agg_msg = sub_plan.invoke({
            "selected_chain_id": "C1",
            "arbitration_rationale": "edit template",
            "ordered_edits": [{"file": "templates/inst.sh.j2", "description": "fix sh"}],
        })
        assert "Scope Check Gate" in agg_msg and "Companion File Notice" in agg_msg and not sug_h["done"]
        ok_msg = sub_plan.invoke({
            "selected_chain_id": "C1",
            "arbitration_rationale": "edit template",
            "ordered_edits": [{"file": "templates/inst.sh.j2", "description": "fix sh"}],
        })
        assert "RepairPlan recorded" in ok_msg and sug_h["done"]
    finally:
        state.close()


def test_verbatim_root_fn_slicing_dedup_and_fixer_range_preseed(tmp_path, monkeypatch):
    """Verify root leaf fn <=120 lines is verbatim, budget-safe, deduped in shared ctx, and pre-seeded in Fixer."""
    slicer = _load("rust_slicer")
    ckg_mod = _load("rust_ckg")
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = tmp_path / "slice_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")

    body_80 = "\n".join(f"    let x_{i} = {i};" for i in range(78))
    body_130 = "\n".join(f"    let y_{i} = {i};" for i in range(128))
    lib_src = (
        "pub struct Big;\n"
        f"pub fn target_fn() -> i32 {{\n{body_80}\n    0\n}}\n"
        f"pub fn huge_fn() -> i32 {{\n{body_130}\n    0\n}}\n"
        f"pub fn helper_fn() -> i32 {{\n{body_80}\n    1\n}}\n"
        "impl Big {\n" + "\n".join(f"    pub fn m_{i}(&self) -> i32 {{ {i} }}" for i in range(65)) + "\n}\n"
    )
    (repo / "src" / "lib.rs").write_text(lib_src, encoding="utf-8")

    ckg = ckg_mod.RustCodeGraph(repo)
    chains = [{
        "chain_id": "C1",
        "nodes": [
            {"path": "src/lib.rs", "symbol": "target_fn", "line_start": 2, "role": "root_candidate"},
            {"path": "src/lib.rs", "symbol": "huge_fn", "line_start": 83, "role": "root_candidate"},
            {"path": "src/lib.rs", "symbol": "impl Big", "line_start": 295, "role": "root_candidate"},
            {"path": "src/lib.rs", "symbol": "helper_fn", "line_start": 214, "role": "bridge_or_helper"},
        ],
    }]
    txt, stats = slicer.build_sliced_snippet_context(repo, chains, ckg=ckg, max_chars=12000)
    assert "(target_fn) [VERBATIM]" in txt
    assert "(huge_fn) [WINDOW]" in txt
    assert "(impl Big) [WINDOW]" in txt
    assert "(helper_fn) [WINDOW]" in txt
    assert stats["verbatim_roots"] == 1
    assert ("src/lib.rs", 2, 82) in stats["verbatim_ranges"]
    assert all(r[1] == 2 for r in stats["verbatim_ranges"])

    # Tight max_chars gracefully degrades verbatim root fn to contiguous window without char truncation
    txt_tight, stats_tight = slicer.build_sliced_snippet_context(
        repo, [{"chain_id": "C1", "nodes": [{"path": "src/lib.rs", "symbol": "target_fn", "line_start": 2, "role": "root_candidate"}]}],
        ckg=ckg, max_chars=1400,
    )
    assert "(target_fn) [WINDOW]" in txt_tight and "... [truncated]" not in txt_tight
    assert stats_tight["verbatim_ranges"] == []

    # _build_shared_context stays <= max_chars and skips shared_read_excerpts covered by verbatim_ranges
    bb = {
        "issue_contract": {},
        "shared_read_excerpts": {
            "src/lib.rs:5-40": "5:     let x_3 = 3;\n6:     let x_4 = 4;",
            "src/lib.rs:214-230": "214: pub fn helper_fn() -> i32 {",
        },
    }
    shared_out = ma._build_shared_context(repo, bb, [chains[0]], max_chars=5500, ckg=ckg)
    assert len(shared_out) <= 5500
    assert "Cached Read (src/lib.rs:5-40)" not in shared_out

    # Pre-seeded _session_read_ranges skips contained read_lines, allows wider reads, clears on edit
    t_list, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        tools_by_name = {t.name: t for t in t_list}
        fix_act = {"files_read": [], "symbols_queried": []}
        ma._record_read_range(fix_act, "src/lib.rs", 2, 82, state._revision, 0)
        wrapped = ma._wrap_tools_for_role(
            "fixer", tools_by_name, ["read_lines", "edit_file"], [], {"done": False},
            state, SimpleNamespace(_calls_made=0, _max_calls=50), 0, 20, fix_act,
        )
        wmap = {t.name: t for t in wrapped}
        skipped = wmap["read_lines"].invoke({"path": "src/lib.rs", "start_line": 10, "end_line": 30})
        assert "Duplicate call skipped" in skipped and "Targeted Source Excerpts" in skipped
        wider = wmap["read_lines"].invoke({"path": "src/lib.rs", "start_line": 1, "end_line": 90})
        assert "Duplicate call skipped" not in wider and "1: pub struct Big;" in wider
        wmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "    0\n}", "new_text": "    42\n}"})
        after_edit = wmap["read_lines"].invoke({"path": "src/lib.rs", "start_line": 10, "end_line": 30})
        assert "Duplicate call skipped" not in after_edit and "10: " in after_edit

        # _run_scheduled_fixer clears seq=0 pre-seeded ranges after Slice 1 in multi-unit mode
        sched_act = {}
        ma._record_read_range(sched_act, "src/lib.rs", 2, 82, state._revision, 0)
        ma._record_read_range(sched_act, "src/lib.rs", 90, 120, state._revision, 3)
        seen_ranges_slice2 = []
        unit_objs = [{"unit_id": "u1", "paths": ["src/lib.rs"], "touched": set(), "status": "pending"},
                     {"unit_id": "u2", "paths": ["src/lib.rs"], "touched": set(), "status": "pending"}]
        fake_coord = SimpleNamespace(
            state=state,
            units=unit_objs,
            active="u1",
            candidate_policy=None,
            select=lambda: unit_objs[0] if unit_objs[0]["status"] == "pending" else unit_objs[1],
            all_done=lambda: all(u["status"] == "verified" for u in unit_objs),
            _unit=lambda uid: next(u for u in unit_objs if u["unit_id"] == uid),
            delta_paths=lambda u: [Path("src/lib.rs")],
            verify=lambda **kw: (unit_objs[0].__setitem__("status", "verified") or True, "ok"),
            prompt=lambda: "",
        )
        call_n = {"i": 0}

        def fake_role_sched(role, *a, **kw):
            call_n["i"] += 1
            if call_n["i"] == 1:
                return {"action": "unit_complete", "summary": "u1"}, "handoff"
            seen_ranges_slice2.extend(sched_act.get("_session_read_ranges") or ())
            return {"action": "qa", "summary": "done"}, "handoff"

        monkeypatch.setattr(ma, "_run_role_agent", fake_role_sched)
        ma._run_scheduled_fixer(
            "sys", "usr", [], {"done": False}, coordinator=fake_coord, allow_escalate=False,
            activity=sched_act, stage_cap=10, client=SimpleNamespace(_calls_made=0, _max_calls=20),
            model="m", api_key="k", base_url=None, trace=None, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None, role_callback_cls=None,
        )
        assert seen_ranges_slice2 == [("src/lib.rs", 90, 120, state._revision, 3)]
    finally:
        state.close()


def test_objective_four_rule_routing_exemptions_and_navigator_dispatch(tmp_path, monkeypatch):
    """Verify the 4 objective routing gates, exemptions (bytes-732/tokio-5343/ripgrep), and navigator_node dispatch."""
    agent_mod = _load("agent")
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")

    # 1. Rule 2: bytes-732 exemptions (default trait method + private macro) vs bodyless/header trait & macro_export & pub enum/struct
    ws = tmp_path / "routing_ws"
    (ws / "crates" / "crate_a" / "src").mkdir(parents=True)
    (ws / "crates" / "crate_b" / "src").mkdir(parents=True)
    (ws / "crates" / "cli").mkdir(parents=True)
    (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/crate_a", "crates/crate_b"]\n', encoding="utf-8")
    (ws / "crates" / "crate_a" / "Cargo.toml").write_text('[package]\nname = "crate-a"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws / "crates" / "crate_b" / "Cargo.toml").write_text('[package]\nname = "crate-b"\nversion = "0.1.0"\n', encoding="utf-8")

    (ws / "crates" / "crate_a" / "src" / "buf.rs").write_text(
        "macro_rules! buf_get_impl {\n"
        "    ($this:ident) => { 1 };\n"
        "}\n"
        "#[macro_export]\n"
        "macro_rules! exported_mac {\n"
        "    ($x:expr) => { $x + 1 };\n"
        "}\n"
        "pub trait Buf {\n"
        "    fn remaining(&self) -> usize;\n"
        "    fn get_int(&self) -> i32 {\n"
        "        buf_get_impl!(self)\n"
        "    }\n"
        "}\n"
        "pub enum Mode {\n"
        "    Fast,\n"
        "    Full,\n"
        "}\n"
        "impl Mode {\n"
        "    pub fn is_fast(&self) -> bool { false }\n"
        "}\n"
        "pub struct Cfg {\n"
        "    pub flag: bool,\n"
        "}\n"
        "impl Cfg {\n"
        "    pub fn get_flag(&self) -> bool { self.flag }\n"
        "}\n",
        encoding="utf-8",
    )
    (ws / "crates" / "crate_a" / "src" / "impl_and_consumers.rs").write_text(
        "use crate::buf::{Buf, Mode, Cfg};\n"
        "pub struct MyBuf;\n"
        "impl Buf for MyBuf {\n"
        "    fn remaining(&self) -> usize { 0 }\n"
        "}\n"
        "pub fn use_macro_and_types(m: Mode) -> i32 {\n"
        "    let c = Cfg {\n"
        "        flag: true,\n"
        "    };\n"
        "    let v = match m {\n"
        "        Mode::Fast => 1,\n"
        "        Mode::Full => 2,\n"
        "    };\n"
        "    let _ = c.flag;\n"
        "    exported_mac!(v)\n"
        "}\n",
        encoding="utf-8",
    )
    (ws / "crates" / "crate_a" / "src" / "wildcard_only.rs").write_text(
        "use crate::buf::Mode;\n"
        "pub fn wild(m: Mode) -> i32 {\n"
        "    match m {\n"
        "        Mode::Fast => 1,\n"
        "        _ => 0,\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (ws / "crates" / "crate_a" / "src" / "sender_bounded.rs").write_text("pub struct Sender; impl Sender { pub fn send(&self) {} }\n", encoding="utf-8")
    (ws / "crates" / "crate_a" / "src" / "sender_unbounded.rs").write_text("pub struct UnboundedSender; impl UnboundedSender { pub fn send(&self) {} }\n", encoding="utf-8")
    (ws / "crates" / "crate_b" / "src" / "lib.rs").write_text("pub fn helper_b() -> i32 { 2 }\n", encoding="utf-8")
    (ws / "crates" / "cli" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
    (ws / "crates" / "cli" / "app.rs").write_text("pub fn app() {}\n", encoding="utf-8")
    (ws / "crates" / "cli" / "args.rs").write_text("pub fn parse() {}\n", encoding="utf-8")

    st = SimpleNamespace(root=ws, ckg=ckg_mod.RustCodeGraph(ws))

    # Default trait method body (line 10..12) + needs_architecture_planning=True stays FAST!
    r, rs = ma.route_after_navigation({
        "issue_text": "Fix `Buf::get_int` calculation",
        "issue_contract": ma.extract_issue_contract("Fix `Buf::get_int` calculation"),
        "localization": {
            "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "crates/crate_a/src/buf.rs", "symbol": "Buf::get_int", "line_start": 10, "line_end": 12, "role": "root_candidate"}]}],
            "needs_architecture_planning": True,
        },
    }, st)
    assert r == "fast", rs

    # Private macro_rules! (line 1..3) stays FAST!
    r, rs = ma.route_after_navigation({
        "issue_text": "Fix `buf_get_impl` macro overflow check",
        "issue_contract": ma.extract_issue_contract("Fix `buf_get_impl` macro"),
        "localization": {
            "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "crates/crate_a/src/buf.rs", "symbol": "buf_get_impl", "line_start": 1, "line_end": 3, "role": "root_candidate"}]}],
        },
    }, st)
    assert r == "fast", rs

    # Bodyless trait method (line 9) -> PLANNED because impl_and_consumers.rs has impl Buf!
    r, rs = ma.route_after_navigation({
        "issue_text": "Change `Buf::remaining` signature",
        "issue_contract": ma.extract_issue_contract("Change `Buf::remaining` signature"),
        "localization": {
            "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "crates/crate_a/src/buf.rs", "symbol": "Buf::remaining", "line_start": 9, "line_end": 9, "role": "root_candidate"}]}],
        },
    }, st)
    assert r == "fast" and any("trait contract" in x for x in rs), rs

    # #[macro_export] macro (line 5..7) called externally -> FAST initial with signal!
    r, rs = ma.route_after_navigation({
        "issue_text": "Fix `exported_mac` expansion",
        "issue_contract": ma.extract_issue_contract("Fix `exported_mac` expansion"),
        "localization": {
            "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "crates/crate_a/src/buf.rs", "symbol": "exported_mac", "line_start": 5, "line_end": 7, "role": "root_candidate"}]}],
        },
    }, st)
    assert r == "fast" and any("macro_export" in x for x in rs), rs

    # Edit method inside impl Mode / impl Cfg (lines 18..20 / 24..26) -> FAST!
    r, rs = ma.route_after_navigation({
        "issue_text": "Fix `Mode::is_fast`",
        "issue_contract": ma.extract_issue_contract("Fix `Mode::is_fast`"),
        "localization": {
            "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "crates/crate_a/src/buf.rs", "symbol": "Mode::is_fast", "line_start": 18, "line_end": 20, "role": "root_candidate"}]}],
        },
    }, st)
    assert r == "fast", rs

    # Edit pub enum Mode definition directly (lines 14..17) with non-wildcard match -> FAST initial with signal!
    r, rs = ma.route_after_navigation({
        "issue_text": "Add variant to `Mode`",
        "issue_contract": ma.extract_issue_contract("Add variant to `Mode`"),
        "localization": {
            "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "crates/crate_a/src/buf.rs", "symbol": "Mode", "line_start": 14, "line_end": 17, "role": "root_candidate"}]}],
        },
    }, st)
    assert r == "fast" and any("enum/struct contract" in x for x in rs), rs

    # Edit pub struct Cfg definition directly (lines 21..23) with external struct literal -> FAST initial with signal!
    r, rs = ma.route_after_navigation({
        "issue_text": "Add field to `Cfg`",
        "issue_contract": ma.extract_issue_contract("Add field to `Cfg`"),
        "localization": {
            "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "crates/crate_a/src/buf.rs", "symbol": "Cfg", "line_start": 21, "line_end": 23, "role": "root_candidate"}]}],
        },
    }, st)
    assert r == "fast" and any("struct literal" in x for x in rs), rs

    # Rule 3 exemption: inherent method Sender::len in <= 2 files within 1 crate -> FAST!
    r, rs = ma.route_after_navigation({
        "issue_text": "Add `Sender::len` method",
        "issue_contract": ma.extract_issue_contract("Add `Sender::len` method"),
        "localization": {
            "candidate_chains": [{"chain_id": "C1", "nodes": [
                {"path": "crates/crate_a/src/sender_bounded.rs", "symbol": "Sender", "role": "root_candidate"},
                {"path": "crates/crate_a/src/sender_unbounded.rs", "symbol": "UnboundedSender", "role": "root_candidate"},
            ]}],
            "new_public_apis": ["Sender::len"],
            "needs_architecture_planning": True,
        },
    }, st)
    assert r == "fast", rs

    # Rule 4: Entrypoint/CLI wrapper exclusion keeps 1 core file in 1 crate FAST!
    r, rs = ma.route_after_navigation({
        "issue_text": "Fix `--max-count` handling",
        "issue_contract": ma.extract_issue_contract("Fix `--max-count` handling"),
        "localization": {
            "candidate_chains": [{"chain_id": "C1", "nodes": [
                {"path": "crates/cli/main.rs", "symbol": "main", "role": "root_candidate"},
                {"path": "crates/cli/app.rs", "symbol": "app", "role": "root_candidate"},
                {"path": "crates/cli/args.rs", "symbol": "parse", "role": "root_candidate"},
                {"path": "crates/crate_a/src/sender_bounded.rs", "symbol": "send", "role": "root_candidate"},
            ]}],
            "needs_architecture_planning": True,
        },
    }, st)
    assert r == "fast", rs

    # Uncoupled >= 2 workspace crates and unresolved_chain_ids stay FAST (no breadth false positives)
    r, rs = ma.route_after_navigation({
        "issue_text": "Coordinate crate-a and crate-b",
        "issue_contract": {},
        "localization": {
            "candidate_chains": [{"chain_id": "C1", "nodes": [
                {"path": "crates/crate_a/src/sender_bounded.rs", "symbol": "send", "role": "root_candidate"},
                {"path": "crates/crate_b/src/lib.rs", "symbol": "helper_b", "role": "root_candidate"},
            ]}],
        },
    }, st)
    assert r == "fast", rs

    r, rs = ma.route_after_navigation({
        "issue_text": "Ambiguous root cause",
        "issue_contract": {},
        "localization": {
            "candidate_chains": [
                {"chain_id": "C1", "nodes": [{"path": "crates/crate_a/src/sender_bounded.rs", "symbol": "send"}]},
                {"chain_id": "C2", "nodes": [{"path": "crates/crate_a/src/sender_unbounded.rs", "symbol": "send"}]},
            ],
            "unresolved_chain_ids": ["C1", "C2"],
            "ambiguity_reason": "Both bounded and unbounded fail identically.",
        },
    }, st)
    assert r == "fast", rs

    # Horizontal sibling group: category/plural wording discovers sibling sender_unbounded -> PLANNED!
    bb_sib = {
        "issue_text": "Update both senders to track capacity",
        "issue_contract": ma.extract_issue_contract("Update both senders to track capacity"),
        "localization": {
            "candidate_chains": [{
                "chain_id": "C1",
                "nodes": [{"path": "crates/crate_a/src/sender_bounded.rs", "symbol": "send", "role": "root_candidate"}],
            }],
        },
    }
    r, rs = ma.route_after_navigation(bb_sib, st)
    assert r == "fast" and any("horizontal sibling group" in x for x in rs), rs
    assert "crates/crate_a/src/sender_unbounded.rs" in (bb_sib.get("horizontal_sibling_candidates") or [])

    # End-to-end navigator_node wiring: routes directly to suggester when Rule 3 (new API + lib.rs) triggers!
    repo = _setup_fake_repo(tmp_path)
    (repo / "src" / "extra1.rs").write_text("pub fn e1() -> i32 { 1 }\n", encoding="utf-8")
    (repo / "src" / "extra2.rs").write_text("pub fn e2() -> i32 { 2 }\n", encoding="utf-8")
    orig_make_tools = agent_mod.make_tools

    def cap_tools(r_path, *a, **kw):
        t, s = orig_make_tools(r_path, *a, **kw)
        s.post_strip_check = False
        s.require_reproduction = False
        return t, s

    monkeypatch.setattr(agent_mod, "make_tools", cap_tools)
    monkeypatch.setattr(agent_mod, "ChatOpenAI", Mock())
    dispatched_roles = []

    def fake_create(model, tools, system_prompt):
        tmap = {t.name: t for t in tools}
        role = (
            "navigator" if "Navigator & Reproducer" in system_prompt
            else "suggester" if "Rust Architect / Suggester" in system_prompt
            else "fixer" if "Rust Fixer" in system_prompt
            else "verifier"
        )
        dispatched_roles.append(role)

        def invoke(inputs, config):
            if role == "navigator":
                tmap["write_regression_test"].invoke({"path": "tests/test_reg.rs", "content": "#[test] fn t() {}"})
                tmap["submit_localization_bundle"].invoke({
                    "summary": "3 core files",
                    "new_public_apis": ["new_fn"],
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [
                        {"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"},
                        {"path": "src/extra1.rs", "symbol": "e1", "role": "root_candidate"},
                        {"path": "src/extra2.rs", "symbol": "e2", "role": "root_candidate"},
                    ]}],
                })
            elif role == "suggester":
                tmap["submit_repair_plan"].invoke({
                    "selected_chain_id": "C1",
                    "arbitration_rationale": "edit all",
                    "ordered_edits": [{"file": "src/lib.rs", "symbol": "bug", "description": "fix bug"}],
                })
            elif role == "fixer":
                tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn bug() -> i32 { 0 }", "new_text": "pub fn bug() -> i32 { 1 }"})
                tmap["submit_for_qa"].invoke({"summary": "fixed"})
            else:
                tmap["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "ok"})
            return {"messages": inputs["messages"]}

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(agent_mod, "create_agent", fake_create)
    patch = agent_mod.run_agent(repo, "Fix across 3 core files.", "m", "k", max_api_calls=70)
    assert "pub fn bug() -> i32 { 1 }" in patch
    assert dispatched_roles[:2] == ["fixer", "verifier"], dispatched_roles


def test_stage2_modular_loader_additive_plan_qa_budget_and_test_boundary(tmp_path, monkeypatch):
    """Verify _loader idempotency, facade forwarding, budgets, additive plan, QA loop, and #[cfg(test)] guard."""
    import importlib.util
    import subprocess as sp_mod

    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. _loader idempotency and facade monkeypatch forwarding
    loader_spec = importlib.util.spec_from_file_location("_locate_loader_unit_chk", Path(__file__).with_name("_loader.py"))
    loader_mod = importlib.util.module_from_spec(loader_spec)
    loader_spec.loader.exec_module(loader_mod)
    assert loader_mod.load_locate_module("repair_units.py") is loader_mod.load_locate_module("repair_units.py")

    repo = _setup_fake_repo(tmp_path)
    (repo / "src" / "other.rs").write_text("pub fn o() -> i32 { 0 }\n", encoding="utf-8")
    (repo / "src" / "extra.rs").write_text("pub fn e() -> i32 { 0 }\n", encoding="utf-8")
    t_list, st = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        st.originals[Path("src/lib.rs")] = ((st.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (st.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
        with monkeypatch.context() as mp:
            mp.setattr(ma, "_extract_selected_source_paths", lambda _st: [])
            fix_t, fix_h = ma._make_handoff_tools("fixer", st, {"issue_contract": {}}, {})
            res_qa = next(t for t in fix_t if t.name == "submit_for_qa").invoke({"summary": "try"})
            assert "no source code changes detected" in res_qa and not fix_h["done"]

        # 2. Upgraded stage budgets for max_api_calls=150
        b150 = ma.allocate_stage_budgets(150)
        assert b150 == {
            "total": 150,
            "navigator_cap": 16,
            "suggester_cap": 9,
            "fixer_attempt_cap": 45,
            "verifier_cap": 8,
            "verifier_reserve": 3,
        }

        # 3. Additive plan handoff + de-anchored Verifier prompt
        bb = {
            "issue_contract": {},
            "localization": {
                "summary": "s",
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [
                        {"path": "src/lib.rs", "role": "root_candidate"},
                        {"path": "src/other.rs", "role": "root_candidate"},
                    ],
                }],
            },
            "horizontal_sibling_candidates": ["src/extra.rs"],
        }
        sug_t, sug_h = ma._make_handoff_tools("suggester", st, bb, {"files_read": ["src/other.rs"]})
        plan_res = next(t for t in sug_t if t.name == "submit_repair_plan").invoke({
            "selected_chain_id": "C1",
            "arbitration_rationale": "anchor on lib.rs",
            "ordered_edits": [
                {"file": "src/lib.rs", "symbol": "bug", "description": "fix"},
                {"file": "src/other.rs", "symbol": "o", "action": "preserve", "description": "already ok"},
            ],
        })
        assert "RepairPlan recorded" in plan_res and sug_h["done"]
        comp_list = sug_h["payload"]["companion_checklist"]
        assert "src/other.rs" in comp_list and "src/extra.rs" in comp_list
        bb["repair_plan"] = sug_h["payload"]
        card = ma.build_handoff_card({}, bb)
        assert "companion_checklist=" in card and "src/other.rs" in card and "src/extra.rs" in card
        vp = ma._build_verifier_prompt(
            "Fix bug",
            {},
            {"selected": [Path("src/lib.rs")], "hygiene": {"patch": "--- a/src/lib.rs\n+++ b/src/lib.rs\n", "doctest_shifts": []}},
            st,
            bb,
        )
        assert "Untouched Candidate & Sibling Checklist" in vp and "src/other.rs" in vp and "src/extra.rs" in vp
        assert "Architect RepairPlan (actual plan used by Fixer):" not in vp

        # 4. _extract_out_of_plan_reqs filters Cargo.toml vs Cargo.toml::__test_regression_*
        assert ma._extract_out_of_plan_reqs(
            {"missing_requirements": ["Update Cargo.toml to enable serde feature"]},
            {"src/lib.rs"},
            st.root,
        ) == ["Cargo.toml"]
        assert ma._extract_out_of_plan_reqs(
            {"missing_requirements": ["Run Cargo.toml::__test_regression_x"]},
            {"src/lib.rs"},
            st.root,
        ) == []

        # 5. Dynamic effective_max_qa=3 + live Cargo.toml additive authorization + qa_budget_end snapshot fallback
        prompts_mod = SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver")
        d1 = tmp_path / "qa_dyn"
        d1.mkdir()
        r_dyn = _setup_fake_repo(d1)
        (r_dyn / "src" / "other.rs").write_text("pub fn o() -> i32 { 0 }\n", encoding="utf-8")
        tl_dyn, st_dyn = tools_mod.make_tools(r_dyn, post_strip_check=False, require_reproduction=False)
        try:
            ver_round = 0
            fix_prompts = []
            role_seq = []

            fix_edit_round = 0

            def fake_role_dyn(role, sys_p, user_p, *a, **kw):
                nonlocal ver_round, fix_edit_round
                role_seq.append(role)
                if role == "navigator":
                    return {
                        "summary": "s",
                        "new_public_apis": ["bug_v2"],
                        "candidate_chains": [{"chain_id": "C1", "nodes": [
                            {"path": "src/lib.rs", "role": "root_candidate"},
                            {"path": "src/other.rs", "role": "root_candidate"},
                        ]}],
                    }, "handoff"
                if role == "fixer":
                    if "suggester" not in role_seq:
                        return {"action": "escalate", "reason": "need planned scope"}, "handoff"
                    fix_prompts.append(user_p)
                    fix_edit_round += 1
                    st_dyn.originals[Path("src/lib.rs")] = ((st_dyn.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
                    (st_dyn.root / "src" / "lib.rs").write_text(f"pub fn bug() -> i32 {{ {fix_edit_round} }}\n", encoding="utf-8")
                    return {"action": "qa", "summary": "try"}, "handoff"
                if role == "suggester":
                    return {
                        "action": "plan",
                        "selected_chain_id": "C1",
                        "arbitration_rationale": "lib only",
                        "ordered_edits": [{"file": "src/lib.rs", "description": "fix"}],
                        "repair_units": [{"unit_id": "u1", "description": "fix", "edit_indices": [0], "depends_on": []}],
                    }, "handoff"
                ver_round += 1
                if ver_round == 1:
                    return {"decision": "REJECT", "summary": "need serde", "missing_requirements": ["Update Cargo.toml to enable serde feature"]}, "handoff"
                if ver_round == 2:
                    return {"decision": "REJECT", "summary": "need other", "missing_requirements": ["Update src/other.rs"]}, "handoff"
                return {"decision": "APPROVE", "summary": "ok"}, "handoff"

            with monkeypatch.context() as mp:
                mp.setattr(ma, "_run_role_agent", fake_role_dyn)
                mp.setattr(st_dyn, "verified", lambda: True)
                mp.setattr(
                    ma,
                    "run_deterministic_qa_checks",
                    lambda st_a, c, **kw: {
                        "ok": True, "reason": "", "selected": list(st_a.changed_paths()),
                        "hygiene": {"patch": st_a.build_patch(list(st_a.changed_paths())), "doctest_shifts": []},
                        "missing_contract_apis": [], "existing_test_failures": [],
                        "added_inline_tests": [], "modified_inline_tests": [],
                        "static_manifest_tests": [], "existing_test_smoke": [],
                        "reproduction": "unverified", "passed_on_original": False,
                    },
                )
                patch_dyn = ma.run_graph_agent(
                    r_dyn, "Add `bug_v2`", "m", "k",
                    tools=tl_dyn, state=st_dyn,
                    client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=50),
                    trace=None, max_api_calls=80, compress_fn=lambda m: m,
                    create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None, prompts_mod=prompts_mod,
                )
            assert ver_round == 3 and "pub fn bug() -> i32 { 3 }" in patch_dyn
            assert "Authorized out-of-plan scope expansion" in fix_prompts[1] and "Cargo.toml" in fix_prompts[1]
            assert role_seq == ["navigator", "fixer", "suggester", "fixer", "verifier", "fixer", "verifier", "fixer", "verifier"]
        finally:
            st_dyn.close()

        d2 = tmp_path / "qa_fb"
        d2.mkdir()
        r_fb = _setup_fake_repo(d2)
        (r_fb / "tests").mkdir()
        (r_fb / "tests" / "test_regression_fb.rs").write_text("#[test] fn fb() {}\n", encoding="utf-8")
        tl_fb, st_fb = tools_mod.make_tools(r_fb, post_strip_check=False, require_reproduction=False)
        try:
            st_fb.regression_tests.add(Path("tests/test_regression_fb.rs"))
            st_fb.originals[Path("tests/test_regression_fb.rs")] = None
            client_fb = SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=50)
            fb_fix_n = 0
            fb_ver_n = 0

            def fake_role_fb(role, *a, **kw):
                nonlocal fb_fix_n, fb_ver_n
                if role == "navigator":
                    return {"summary": "s", "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/lib.rs", "role": "root_candidate"}]}]}, "handoff"
                if role == "fixer":
                    fb_fix_n += 1
                    st_fb.originals[Path("src/lib.rs")] = ((st_fb.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
                    st_fb.invalidate_write()
                    if fb_fix_n == 1:
                        (st_fb.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 42 }\n", encoding="utf-8")
                        st_fb.pass_test(st_fb.start_test(), manifest_path="Cargo.toml", test_target="test_regression_fb")
                    else:
                        (st_fb.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 99 }\n", encoding="utf-8")
                    return {"action": "qa", "summary": "try"}, "handoff"
                fb_ver_n += 1
                if fb_ver_n == 2:
                    client_fb.remaining_calls = 3
                return {"decision": "REJECT", "summary": "bad", "objections": ["broken"]}, "handoff"

            with monkeypatch.context() as mp:
                mp.setattr(ma, "_run_role_agent", fake_role_fb)
                mp.setattr(
                    ma,
                    "run_deterministic_qa_checks",
                    lambda st_a, c, **kw: {
                        "ok": True, "reason": "", "selected": list(st_a.changed_paths()),
                        "hygiene": {"patch": st_a.build_patch(list(st_a.changed_paths())), "doctest_shifts": []},
                        "missing_contract_apis": [],
                        "existing_test_failures": [] if "42" in (st_a.root / "src" / "lib.rs").read_text(encoding="utf-8") else ["regression"],
                        "added_inline_tests": [], "modified_inline_tests": [],
                        "static_manifest_tests": [], "existing_test_smoke": [],
                        "reproduction": "unverified", "passed_on_original": False,
                    },
                )
                patch_fb = ma.run_graph_agent(
                    r_fb, "Fix `bug`", "m", "k",
                    tools=tl_fb, state=st_fb, client=client_fb,
                    trace=None, max_api_calls=80, compress_fn=lambda m: m,
                    create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None, prompts_mod=prompts_mod,
                )
            assert "pub fn bug() -> i32 { 42 }" in patch_fb and "{ 99 }" not in patch_fb
        finally:
            st_fb.close()

        # 6. #[cfg(test)] boundary conflict warning & non-blocking E0063 note
        orig_rs = (
            "pub fn a() -> i32 { 1 }\n"
            + "".join(f"// ctx {i}\n" for i in range(10))
            + "\n"
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    #[test]\n"
            "    fn ok() {}\n"
            "}\n"
        )
        bad_upd = orig_rs.replace(
            "#[cfg(test)]",
            "fn bad_helper() -> i32 {\n    1\n}\n#[cfg(test)]",
            1,
        )
        assert "[Inline-Test Boundary Conflict Warning" in tools_mod._eof_append_warning(orig_rs, bad_upd, "src/lib.rs")
        safe_upd = orig_rs.replace(
            "// ctx 0\n",
            "fn safe_helper() -> i32 { 1 }\n// ctx 0\n",
            1,
        )
        assert tools_mod._eof_append_warning(orig_rs, safe_upd, "src/lib.rs") == ""

        (st.root / "src" / "lib.rs").write_text(
            "pub struct S { pub a: u8 }\n#[cfg(test)]\nmod tests {\n    fn mk() -> super::S { super::S { a: 1 } }\n}\n",
            encoding="utf-8",
        )
        st.originals[Path("src/lib.rs")] = ((st.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (st.root / "src" / "lib.rs").write_text(
            "pub struct S { pub a: u8, pub b: u8 }\n#[cfg(test)]\nmod tests {\n    fn mk() -> super::S { super::S { a: 1 } }\n}\n",
            encoding="utf-8",
        )
        with monkeypatch.context() as mp:
            mp.setattr(tools_mod.shutil, "which", lambda _c: "cargo")
            mp.setattr(
                tools_mod.subprocess,
                "run",
                lambda *a, **k: sp_mod.CompletedProcess(
                    a[0], 101, "",
                    "error[E0063]: missing field `b` in initializer of `S`\n --> src/lib.rs:4:27\n",
                ),
            )
            note = st.check_existing_tests_compile_warning([st.root / "Cargo.toml"])
            assert "Note: untouched inline #[cfg(test)] target(s)" in note
    finally:
        st.close()


def test_route_b_v2_speedups_and_p0_fixes(tmp_path, monkeypatch):
    """Verify Route B-v2 fixes: target reuse without wipe, static preview, new-file diff cap, regression block, direct-Fixer horizontal scope."""
    tools_mod = _load("tools")
    ma = _load("multi_agent")
    env_mod = _load("rust_environment")
    ckg_mod = _load("rust_ckg")

    # 1. configure_cargo_cache reuses clean repo/target in /run/task container without copytree or clean_crate_artifacts
    repo_tc = tmp_path / "tc_repo"
    (repo_tc / "src").mkdir(parents=True)
    (repo_tc / "target" / "debug").mkdir(parents=True)
    (repo_tc / "Cargo.toml").write_text('[package]\nname = "demo_pkg"\nversion = "0.1.0"\n', encoding="utf-8")
    clean_calls = []
    copy_calls = []
    orig_is_dir = env_mod.Path.is_dir
    test_env: dict[str, str] = {}
    with monkeypatch.context() as mp:
        mp.setattr(
            env_mod.Path,
            "is_dir",
            lambda p: True if str(p).replace("\\", "/") == "/run/task" else orig_is_dir(p),
        )
        mp.setattr(env_mod, "clean_crate_artifacts", lambda *a, **kw: clean_calls.append(a))
        mp.setattr(env_mod.shutil, "copytree", lambda *a, **kw: copy_calls.append(a))
        info = env_mod.configure_cargo_cache(test_env, repo_path=repo_tc, instance_id="demo__pkg-1", toolchain="1.80.0")
    assert Path(info["cargo_target_dir"]).resolve() == (repo_tc / "target").resolve()
    assert not clean_calls and not copy_calls

    # 2. _detect_diff_conflict_risks ignores new files & .snap/.json for oversized diff, but keeps oversized existing src edits
    new_rule_body = "\n".join(f"+// line {i} {'x' * 50}" for i in range(250))
    new_file_diff = (
        "diff --git a/crates/foo/src/new_rule.rs b/crates/foo/src/new_rule.rs\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/crates/foo/src/new_rule.rs\n"
        "@@ -0,0 +1,250 @@\n"
        f"{new_rule_body}\n"
    )
    risks_new, _ = ma._detect_diff_conflict_risks(new_file_diff, {"signals": {}})
    assert not any(r.startswith("oversized diff") for r in risks_new)
    existing_file_diff = (
        "diff --git a/crates/foo/src/existing.rs b/crates/foo/src/existing.rs\n"
        "--- a/crates/foo/src/existing.rs\n"
        "+++ b/crates/foo/src/existing.rs\n"
        "@@ -1,1 +1,250 @@\n"
        "-// old\n"
        f"{new_rule_body}\n"
    )
    risks_old, _ = ma._detect_diff_conflict_risks(existing_file_diff, {"signals": {}})
    assert any(r.startswith("oversized diff") for r in risks_old)

    # 3. preview (generate_patch without paths/submit) skips cargo compile/repro subprocesses,
    #    and degraded fallback blocks confirmed code regressions cleanly without raising
    repo = tmp_path / "preview_reg_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "pub fn add(a: i32, b: i32) -> i32 { a + b }\n" + "".join(f"// padding {i}\n" for i in range(8)),
        encoding="utf-8",
    )
    t_list, st = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=True)
    tmap = {t.name: t for t in t_list}
    try:
        st.ckg = ckg_mod.RustCodeGraph(st.root)
        edit_res = tmap["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "pub fn add(a: i32, b: i32) -> i32 { a + b }",
            "new_text": "pub fn add(a: i32, b: i32) -> i32 { a + b + 1 }",
        })
        assert "Error" not in edit_res, edit_res
        cargo_calls = []
        monkeypatch.setattr(st, "check_existing_tests_compile_warning", lambda *a, **kw: cargo_calls.append("warn") or "")
        monkeypatch.setattr(st, "verify_pre_fix_reproduction", lambda *a, **kw: cargo_calls.append("repro"))
        prev_out = tmap["generate_patch"].invoke({})
        assert "Unsubmitted preview" in prev_out and not cargo_calls

        st._existing_test_smoke_cache = (
            (st._revision, ("src/lib.rs",), (), 90),
            [{"manifest": "Cargo.toml", "target": "test:federation", "status": "failed", "classification": "code", "observed_revision": st._revision}],
        )
        assert ma._try_degraded_patch_fallback(st, allow_unverified_compiling=True, issue_contract={}) == ""
        assert st._fallback_blocked_regression is True
        ctx_fb = SimpleNamespace(state=st, issue_contract={}, blackboard={}, trace=None)
        assert ma._resolve_fallback_patch(ctx_fb) == ""
    finally:
        st.close()

    # 4. _init_direct_fixer_state propagates lifetime horizontal scope and task_kind
    lt_repo = tmp_path / "lt_repo"
    (lt_repo / "src").mkdir(parents=True)
    (lt_repo / "Cargo.toml").write_text('[package]\nname = "asset"\nversion = "0.1.0"\n', encoding="utf-8")
    (lt_repo / "src" / "server.rs").write_text(
        "pub trait AssetReader { async fn read<'a>(&'a self, p: &'a str); }\n"
        "pub struct MyReader;\n"
        "impl AssetReader for MyReader { async fn read<'a>(&'a self, p: &'a str) {} }\n",
        encoding="utf-8",
    )
    lt_tools, lt_st = tools_mod.make_tools(lt_repo, post_strip_check=False, require_reproduction=False)
    try:
        lt_st.ckg = ckg_mod.RustCodeGraph(lt_st.root)
        ctx_lt = ma._init_orchestration_ctx(
            lt_repo,
            "AssetReader lifetimes in src/server.rs can probably be simplified across impls",
            "m", "k", None,
            tools=lt_tools, state=lt_st, client=SimpleNamespace(_calls_made=0, _max_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
            role_callback_cls=None, skip_initial_navigator=True,
        )
        ma._graph._init_direct_fixer_state(ctx_lt)
        assert ctx_lt.blackboard["scope_audit_mode"] == "lifetime"
        assert ctx_lt.blackboard["horizontal_scope_text"]
    finally:
        lt_st.close()


def test_route_b_v3_optimizations(tmp_path, monkeypatch):
    """Verify Route B-v3: smoke --test batching/fallback, fixture symlink & rg discovery, Verifier convergence, and same-dir sibling nudge."""
    tools_mod = _load("tools")
    ma = _load("multi_agent")
    ckg_mod = _load("rust_ckg")

    # 1 & 2. Fast copytree symlinks bulky non-Cargo fixtures, search_code excludes them & checks sibling rg,
    #        and run_existing_test_smoke batches up to 6+ targets in one call with per-target fallback on failure.
    repo = tmp_path / "cov_smoke_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "covpkg"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub fn ok() -> bool { true }\n", encoding="utf-8")
    tests_dir = repo / "tests"
    tests_dir.mkdir()
    for tname in ("t1", "t2", "t3", "t4", "t5", "t6"):
        (tests_dir / f"{tname}.rs").write_text("#[test]\nfn it() {}\n", encoding="utf-8")
    cov_src = repo / "xtask" / "coverage" / "src"
    cov_src.mkdir(parents=True)
    (repo / "xtask" / "coverage" / "Cargo.toml").write_text('[package]\nname = "cov_bin"\nversion = "0.1.0"\n', encoding="utf-8")
    (cov_src / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
    (repo / "xtask" / "coverage" / "test262").mkdir(parents=True)
    (repo / "xtask" / "coverage" / "test262" / "fixture.js").write_text("NEEDLE_FIXTURE\n", encoding="utf-8")
    (repo / "xtask" / "coverage" / "Typescript").mkdir(parents=True)
    (repo / "xtask" / "coverage" / "Typescript" / "fixture.ts").write_text("NEEDLE_FIXTURE\n", encoding="utf-8")

    t_list, st = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    tmap = {t.name: t for t in t_list}
    try:
        assert (st.root / "xtask" / "coverage" / "src" / "main.rs").is_file()
        assert (repo / "xtask" / "coverage" / "test262" / "fixture.js").is_file()

        # search_code skips fixture trees & checks sys.executable sibling rg fallback cleanly
        assert tmap["search_code"].invoke({"query": "NEEDLE_FIXTURE", "file_glob": "*"}) == "(no matches)"
        import os
        import sys
        fake_py_dir = tmp_path / "fake_bin"
        fake_py_dir.mkdir()
        rg_name = "rg.exe" if os.name == "nt" else "rg"
        fake_rg = fake_py_dir / rg_name
        fake_rg.write_text("", encoding="utf-8")
        seen_rg_cmds = []
        orig_run = subprocess.run
        with monkeypatch.context() as mp:
            mp.setattr(sys, "executable", str(fake_py_dir / "python"))
            mp.setattr(shutil, "which", lambda _c: None)
            def fake_rg_run(cmd, **kw):
                if Path(cmd[0]) == fake_rg:
                    seen_rg_cmds.append(list(cmd))
                    return subprocess.CompletedProcess(cmd, 0, str(st.root / "src" / "lib.rs") + "\n", "")
                return orig_run(cmd, **kw)
            mp.setattr(subprocess, "run", fake_rg_run)
            rg_hit = tmap["search_code"].invoke({"query": "pub fn ok"})
        assert seen_rg_cmds and "src/lib.rs:1:" in rg_hit

        # Opt 1: batch execution combines 6 targets + lib into ONE cargo test --no-fail-fast invocation
        batch_cmds = []
        def fake_batch_ok(cmd, **kw):
            batch_cmds.append(list(cmd))
            stdout = (
                "     Running unittests src/lib.rs (target/debug/deps/covpkg-1)\n"
                "test result: ok. 2 passed; 0 failed; 0 ignored\n"
                "     Running tests/t1.rs (target/debug/deps/t1-1)\n"
                "test result: ok. 1 passed; 0 failed; 0 ignored\n"
                "     Running tests/t2.rs (target/debug/deps/t2-1)\n"
                "test result: ok. 1 passed; 0 failed; 0 ignored\n"
                "     Running tests/t3.rs (target/debug/deps/t3-1)\n"
                "test result: ok. 1 passed; 0 failed; 0 ignored\n"
                "     Running tests/t4.rs (target/debug/deps/t4-1)\n"
                "test result: ok. 1 passed; 0 failed; 0 ignored\n"
                "     Running tests/t5.rs (target/debug/deps/t5-1)\n"
                "test result: ok. 1 passed; 0 failed; 0 ignored\n"
                "     Running tests/t6.rs (target/debug/deps/t6-1)\n"
                "test result: ok. 1 passed; 0 failed; 0 ignored\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout, "")

        with monkeypatch.context() as mp:
            mp.setattr(tools_mod.shutil, "which", lambda c: "cargo")
            mp.setattr(tools_mod.subprocess, "run", fake_batch_ok)
            st.select_reduced_tests = lambda *a, **k: {
                "recommended_targets": [
                    {"manifest_path": "Cargo.toml", "lib": True},
                    *[{"manifest_path": "Cargo.toml", "test_target": t} for t in ("t1", "t2", "t3", "t4", "t5", "t6")],
                ]
            }
            smoke = st.run_existing_test_smoke([Path("src/lib.rs")])
        assert len(batch_cmds) == 1 and "--no-fail-fast" in batch_cmds[0]
        assert sum(1 for item in smoke if item["target"].startswith("test:")) == 6
        assert all(item["status"] == "passed" for item in smoke)

        # Fallback to per-target runs cleanly when batch returns non-zero
        st.invalidate_write()
        fallback_cmds = []
        def fake_batch_fallback(cmd, **kw):
            fallback_cmds.append(list(cmd))
            if "--no-fail-fast" in cmd:
                return subprocess.CompletedProcess(cmd, 101, "test failing_case ... FAILED\ntest result: FAILED. 0 passed; 1 failed\n", "")
            return subprocess.CompletedProcess(cmd, 0, "test result: ok. 1 passed; 0 failed\n", "")

        with monkeypatch.context() as mp:
            mp.setattr(tools_mod.shutil, "which", lambda c: "cargo")
            mp.setattr(tools_mod.subprocess, "run", fake_batch_fallback)
            smoke_fb = st.run_existing_test_smoke([Path("src/lib.rs")])
        assert len(fallback_cmds) == 8  # 1 failed batch + 7 individual targets
        assert len(smoke_fb) == 7 and all(item["status"] == "passed" for item in smoke_fb)
    finally:
        st.close()
    assert (repo / "xtask" / "coverage" / "test262" / "fixture.js").is_file()

    # 3 & 4. Verifier convergence circuit breaker + same-dir sibling diagnostic soft nudge
    lex_repo = tmp_path / "lex_repo"
    (lex_repo / "src" / "lexer").mkdir(parents=True)
    (lex_repo / "Cargo.toml").write_text('[package]\nname = "lexdemo"\nversion = "0.1.0"\n', encoding="utf-8")
    (lex_repo / "src" / "lib.rs").write_text("pub mod lexer;\n", encoding="utf-8")
    (lex_repo / "src" / "lexer" / "mod.rs").write_text(
        'pub mod operator;\npub fn lex(s: &str) -> Result<(), &\'static str> {\n    Err("Abrupt end: Expecting Token /,*,= or regex")\n}\n',
        encoding="utf-8",
    )
    (lex_repo / "src" / "lexer" / "operator.rs").write_text(
        'pub fn lex_op() -> Result<(), &\'static str> {\n    Err("abrupt end - could not preview next value as part of the operator")\n}\n',
        encoding="utf-8",
    )

    tl_lex, st_lex = tools_mod.make_tools(lex_repo, post_strip_check=False, require_reproduction=False)
    try:
        st_lex.ckg = ckg_mod.RustCodeGraph(st_lex.root)
        t_lex = {t.name: t for t in tl_lex}
        ed = t_lex["edit_file"].invoke({
            "path": "src/lexer/mod.rs",
            "old_text": 'Err("Abrupt end: Expecting Token /,*,= or regex")',
            "new_text": "Ok(())",
        })
        assert "Error" not in ed
        dir_hits = ma._detect_same_dir_sibling_patterns(st_lex, [Path("src/lexer/mod.rs")])
        assert dir_hits and dir_hits[0]["sibling"] == "src/lexer/operator.rs" and dir_hits[0]["pattern"] == "abrupt end"

        fixer_prompts = []
        ver_dir_calls = []
        def fake_fixer_dir(sys_p, user_p, *a, **kw):
            fixer_prompts.append(user_p)
            return {"action": "qa", "summary": "done"}, "handoff"

        with monkeypatch.context() as mp:
            mp.setattr(ma._graph, "_run_scheduled_fixer", fake_fixer_dir)
            mp.setattr(ma._graph, "_extract_selected_source_paths", lambda _s: [Path("src/lexer/mod.rs")])
            mp.setattr(
                ma._graph, "_exec_verifier_step",
                lambda ctx, det_qa: (
                    ver_dir_calls.append(1) or "APPROVE",
                    {"decision": "APPROVE", "summary": "ok", "missing_requirements": [], "objections": [], "plan_consistency": "consistent", "plan_conflicts": []},
                    "completed",
                ),
            )
            mp.setattr(
                ma._graph, "run_deterministic_qa_checks",
                lambda _s, _c, **kw: {
                    "ok": True, "reason": "", "selected": [Path("src/lexer/mod.rs")],
                    "hygiene": {"patch": st_lex.build_patch([Path("src/lexer/mod.rs")]), "doctest_shifts": []},
                    "missing_contract_apis": [], "existing_test_failures": [],
                    "added_inline_tests": [], "modified_inline_tests": [],
                    "static_manifest_tests": [], "existing_test_smoke": [],
                    "sibling_pattern_matches": [], "sibling_dir_pattern_matches": dir_hits,
                    "untouched_paired_siblings": [], "diff_conflict_risks": [],
                    "reproduction": "paired_red_green", "passed_on_original": False,
                },
            )
            patch_dir = ma.run_graph_agent(
                lex_repo, "Fix abrupt end at EOF", "m", "k",
                tools=tl_lex, state=st_lex,
                client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
                trace=None, max_api_calls=80, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
                skip_initial_navigator=True,
            )
        assert len(fixer_prompts) == 2 and len(ver_dir_calls) == 1 and "src/lexer/operator.rs" in fixer_prompts[1]
        assert "+++ b/src/lexer/mod.rs" in patch_dir

        # Opt 3: Verifier repeated theoretical rejection converges immediately on round 2 instead of looping to qa_budget_end
        st_lex._passed_regressions = {("Cargo.toml", "reg")}
        st_lex.get_regression_targets = lambda: {("Cargo.toml", "reg"): {"is_in_module": False, "path": Path("tests/r.rs"), "name": "reg", "content": ""}}
        st_lex._reproduced_regressions = {("Cargo.toml", "reg"): {"clean_red": True}}
        ver_calls = []
        with monkeypatch.context() as mp:
            mp.setattr(ma._graph, "_run_scheduled_fixer", lambda *a, **kw: ({"action": "qa", "summary": "done"}, "handoff"))
            mp.setattr(ma._graph, "_extract_selected_source_paths", lambda _s: [Path("src/lexer/mod.rs")])
            mp.setattr(
                ma._graph, "_exec_verifier_step",
                lambda ctx, det_qa: (
                    ver_calls.append(1) or "REJECT",
                    {"decision": "REJECT", "summary": "Speculative objection", "missing_requirements": [], "objections": ["Speculative slot objection"], "plan_consistency": "consistent", "plan_conflicts": []},
                    "completed",
                ),
            )
            mp.setattr(
                ma._graph, "run_deterministic_qa_checks",
                lambda _s, _c, **kw: {
                    "ok": True, "reason": "", "selected": [Path("src/lexer/mod.rs")],
                    "hygiene": {"patch": st_lex.build_patch([Path("src/lexer/mod.rs")]), "doctest_shifts": []},
                    "missing_contract_apis": [], "existing_test_failures": [],
                    "added_inline_tests": [], "modified_inline_tests": [],
                    "static_manifest_tests": [], "existing_test_smoke": [],
                    "sibling_pattern_matches": [], "sibling_dir_pattern_matches": [],
                    "untouched_paired_siblings": ["src/lexer/operator.rs"],  # blocks clean_det_qa_bypass so Verifier runs
                    "diff_conflict_risks": [],
                    "reproduction": "paired_red_green", "passed_on_original": False,
                },
            )
            patch_conv = ma.run_graph_agent(
                lex_repo, "Fix abrupt end at EOF", "m", "k",
                tools=tl_lex, state=st_lex,
                client=SimpleNamespace(_calls_made=0, _max_calls=120, remaining_calls=120),
                trace=None, max_api_calls=120, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
                skip_initial_navigator=True,
            )
        assert len(ver_calls) == 2 and "+++ b/src/lexer/mod.rs" in patch_conv
    finally:
        st_lex.close()


def test_paired_red_green_fallback_macro_bypass_and_direct_fixer_ro_limit(tmp_path, monkeypatch):
    """Verify paired Red-Green fallback survival, macro/smoke bypass blocking, and direct-Fixer read-only limit."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. Paired Red-Green patch is preserved on degraded fallback even if an existing test fails
    repo = _setup_fake_repo(tmp_path)
    (repo / "src" / "lib.rs").write_text(
        "macro_rules! buf_get_impl {\n"
        "    (be => $this:ident) => {{\n"
        "        let x = 1;\n"
        "        x\n"
        "    }};\n"
        "    (le => $this:ident) => {{\n"
        "        let y = 1;\n"
        "        y\n"
        "    }};\n"
        "}\n"
        "pub fn bug() -> i32 { buf_get_impl!(be => dummy) }\n",
        encoding="utf-8",
    )
    t_list, st = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=True)
    tmap = {t.name: t for t in t_list}
    try:
        ed = tmap["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "        let x = 1;",
            "new_text": "        let x = 2;",
        })
        assert "Error" not in ed, ed
        patch_txt = st.build_patch([Path("src/lib.rs")])

        # Macro paired arm detection & macro_rules! touch detection
        paired = ma._detect_untouched_paired_methods(patch_txt, st)
        assert any("buf_get_impl" in p and "le" in p for p in paired), paired
        assert ma._qa._patch_touches_macro_rules(patch_txt, st) is True

        # Paired Red-Green overrides _fallback_blocked_regression
        st.get_regression_targets = lambda: {("Cargo.toml", "reg"): {"is_in_module": False, "path": Path("tests/r.rs"), "name": "reg", "content": ""}}
        st._reproduced_regressions = {("Cargo.toml", "reg"): {"clean_red": True, "runtime_failure": True}}
        st._passed_regressions = {("Cargo.toml", "reg")}
        st._existing_test_smoke_cache = (
            (st._revision, ("src/lib.rs",), (), 90),
            [{"manifest": "Cargo.toml", "target": "lib", "status": "failed", "classification": "code", "observed_revision": st._revision}],
        )
        recovered = ma._try_degraded_patch_fallback(st, allow_unverified_compiling=False, issue_contract={})
        assert "let x = 2;" in recovered and not st._fallback_blocked_regression

        # 2. Macro edit or smoke_passed==0 (with non-empty smoke) blocks clean_det_qa_bypass -> invokes Verifier
        ver_seen = []
        with monkeypatch.context() as mp:
            mp.setattr(ma._graph, "_run_scheduled_fixer", lambda *a, **kw: ({"action": "qa", "summary": "done"}, "handoff"))
            mp.setattr(ma._graph, "_extract_selected_source_paths", lambda _s: [Path("src/lib.rs")])
            mp.setattr(
                ma._graph, "_exec_verifier_step",
                lambda ctx, det_qa: (ver_seen.append(1) or "APPROVE", {"decision": "APPROVE", "summary": "ok"}, "completed"),
            )
            mp.setattr(
                ma._graph, "run_deterministic_qa_checks",
                lambda _s, _c, **kw: {
                    "ok": True, "reason": "", "selected": [Path("src/lib.rs")],
                    "hygiene": {"patch": patch_txt, "doctest_shifts": []},
                    "missing_contract_apis": [], "existing_test_failures": [],
                    "added_inline_tests": [], "modified_inline_tests": [],
                    "static_manifest_tests": [], "existing_test_smoke": [{"target": "lib", "status": "no_tests"}],
                    "sibling_pattern_matches": [], "sibling_dir_pattern_matches": [],
                    "untouched_paired_siblings": [], "diff_conflict_risks": [],
                    "reproduction": "paired_red_green", "passed_on_original": False,
                },
            )
            ma.run_graph_agent(
                repo, "Fix `buf_get_impl`", "m", "k",
                tools=t_list, state=st,
                client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
                trace=None, max_api_calls=80, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
                skip_initial_navigator=True,
            )
        assert len(ver_seen) == 1

        # 3. Direct Fixer entry allows up to 14 read-only turns before auto-escalating on turn 15
        activity = {"read_excerpts": {}, "ckg_notes": {}, "files_read": [], "symbols_queried": []}
        holder = {"done": False, "payload": None}
        client = SimpleNamespace(calls_made=0, max_calls=80)
        bb = {"_direct_fixer_entry": True}
        fix_tools = ma._wrap_tools_for_role(
            "fixer", {t.name: t for t in t_list}, ["read_lines"], [], holder,
            st, client, 0, 80, activity, auto_escalate_on_stuck=True, blackboard=bb,
        )
        rl = fix_tools[0]
        for turn in range(1, 15):
            client.calls_made = turn
            res = rl.func(path="src/lib.rs", start_line=1, end_line=2)
            assert "Error" not in res
        client.calls_made = 15
        with pytest.raises(ma._role._AutoEscalate):
            rl.func(path="src/lib.rs", start_line=1, end_line=2)
    finally:
        st.close()


def test_non_model_optimizations_crate_insert_imports_and_inline_fallback(tmp_path, monkeypatch):
    """Verify crate affinity retrieval, insert-anchor siblings/pub-API bypass, mod tests import QA, and inline-test fallback fixes."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    rust_ckg = _load("rust_ckg")

    # 1. Optimization #2: workspace crate affinity boosts named crate items over unrelated sibling crates
    ws = tmp_path / "ws"
    (ws / "burn-autodiff" / "src").mkdir(parents=True)
    (ws / "burn-train" / "src").mkdir(parents=True)
    (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["burn-autodiff", "burn-train"]\n', encoding="utf-8")
    (ws / "burn-autodiff" / "Cargo.toml").write_text('[package]\nname = "burn-autodiff"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws / "burn-train" / "Cargo.toml").write_text('[package]\nname = "burn-train"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws / "burn-autodiff" / "src" / "lib.rs").write_text(
        "pub fn progress_checkpoint_ops() -> usize {\n    let checkpoint = 1;\n    let progress = checkpoint;\n    progress\n}\n",
        encoding="utf-8",
    )
    (ws / "burn-train" / "src" / "lib.rs").write_text(
        "pub fn progress_trainer() -> usize {\n    let checkpoint = 1;\n    checkpoint\n}\n",
        encoding="utf-8",
    )
    ckg = rust_ckg.RustCodeGraph(ws)
    pref = ma._graph._extract_preferred_crates(ckg, "Fix burn-train checkpoint progress on resume", [])
    assert pref == {"burn_train"}
    hits = ckg.retrieve_relevant_items("progress checkpoint", top_k=2, preferred_crates=pref)
    assert hits and hits[0]["path"].startswith("burn-train/")

    # 2a. Optimization #3: pure insert hunks detect matching untouched adjacent anchor pairs
    orig_sdl = (
        "fn emit_enum(tags: &[&str]) {\n"
        "    for tag in tags {\n"
        "        emit_tag(tag);\n"
        "    }\n"
        "    writeln_open_brace();\n"
        "}\n"
        "fn emit_input(tags: &[&str]) {\n"
        "    for tag in tags {\n"
        "        emit_tag(tag);\n"
        "    }\n"
        "    writeln_open_brace();\n"
        "}\n"
    )
    upd_sdl = (
        "fn emit_enum(tags: &[&str]) {\n"
        "    for tag in tags {\n"
        "        emit_tag(tag);\n"
        "    }\n"
        "    emit_space();\n"
        "    writeln_open_brace();\n"
        "}\n"
        "fn emit_input(tags: &[&str]) {\n"
        "    for tag in tags {\n"
        "        emit_tag(tag);\n"
        "    }\n"
        "    writeln_open_brace();\n"
        "}\n"
    )
    sibs = tools_mod.find_unmodified_sibling_patterns(orig_sdl, upd_sdl, "src/export_sdl.rs")
    assert sibs and any(s["pattern"] == "writeln_open_brace();" and s["line"] == 12 for s in sibs), sibs

    # 2b. Optimization #3: introducing a new `pub` item blocks clean_det_qa_bypass -> invokes Verifier
    d_pub = tmp_path / "r_pub"
    d_pub.mkdir()
    repo_pub = _setup_fake_repo(d_pub)
    (repo_pub / "src" / "lib.rs").write_text("pub fn existing() {}\n", encoding="utf-8")
    t_pub, st_pub = tools_mod.make_tools(repo_pub, post_strip_check=False, require_reproduction=True)
    try:
        assert {t.name: t for t in t_pub}["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "pub fn existing() {}",
            "new_text": "pub fn existing() {}\npub struct ExtendedError;",
        }).startswith("Updated ")
        patch_pub = st_pub.build_patch([Path("src/lib.rs")])
        ver_seen = []
        with monkeypatch.context() as mp:
            mp.setattr(ma._graph, "_run_scheduled_fixer", lambda *a, **kw: ({"action": "qa", "summary": "done"}, "handoff"))
            mp.setattr(ma._graph, "_extract_selected_source_paths", lambda _s: [Path("src/lib.rs")])
            mp.setattr(
                ma._graph, "_exec_verifier_step",
                lambda ctx, det_qa: (ver_seen.append(1) or "APPROVE", {"decision": "APPROVE", "summary": "ok"}, "completed"),
            )
            mp.setattr(
                ma._graph, "run_deterministic_qa_checks",
                lambda _s, _c, **kw: {
                    "ok": True, "reason": "", "selected": [Path("src/lib.rs")],
                    "hygiene": {"patch": patch_pub, "doctest_shifts": []},
                    "missing_contract_apis": [], "existing_test_failures": [],
                    "added_inline_tests": [], "modified_inline_tests": [],
                    "static_manifest_tests": [], "existing_test_smoke": [{"target": "lib", "status": "passed"}],
                    "sibling_pattern_matches": [], "sibling_dir_pattern_matches": [],
                    "mod_test_import_gaps": [], "untouched_paired_siblings": [],
                    "diff_conflict_risks": [], "reproduction": "paired_red_green", "passed_on_original": False,
                },
            )
            ma.run_graph_agent(
                repo_pub, "Add ExtendedError", "m", "k",
                tools=t_pub, state=st_pub,
                client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
                trace=None, max_api_calls=80, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
                skip_initial_navigator=True,
            )
        assert len(ver_seen) == 1
    finally:
        st_pub.close()

    # 3. Optimization #4: qualified crate::<NewSym> without top-level `use` is flagged when mod tests uses super::*
    d_imp = tmp_path / "r_imp"
    d_imp.mkdir()
    repo_imp = _setup_fake_repo(d_imp)
    (repo_imp / "src" / "lib.rs").write_text("mod http;\n", encoding="utf-8")
    (repo_imp / "src" / "http.rs").write_text(
        "use std::fmt;\n\n"
        "pub fn handle() -> bool { false }\n\n"
        "#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn it_works() { assert!(!handle()); }\n}\n",
        encoding="utf-8",
    )
    t_imp, st_imp = tools_mod.make_tools(repo_imp, post_strip_check=False, require_reproduction=False)
    tmap_imp = {t.name: t for t in t_imp}
    try:
        assert tmap_imp["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "mod http;",
            "new_text": "mod http;\npub struct ExtendedError;",
        }).startswith("Updated ")
        assert tmap_imp["edit_file"].invoke({
            "path": "src/http.rs",
            "old_text": "pub fn handle() -> bool { false }",
            "new_text": "pub fn handle() -> bool { let _ = crate::ExtendedError; true }",
        }).startswith("Updated ")
        patch_gap = st_imp.build_patch([Path("src/lib.rs"), Path("src/http.rs")])
        gaps = ma._qa._detect_mod_test_import_gaps(st_imp, [Path("src/lib.rs"), Path("src/http.rs")], patch_gap)
        assert gaps and "ExtendedError" in gaps[0] and "src/http.rs" in gaps[0], gaps

        assert tmap_imp["edit_file"].invoke({
            "path": "src/http.rs",
            "old_text": "use std::fmt;",
            "new_text": "use std::fmt;\nuse crate::ExtendedError;",
        }).startswith("Updated ")
        patch_ok = st_imp.build_patch([Path("src/lib.rs"), Path("src/http.rs")])
        assert ma._qa._detect_mod_test_import_gaps(st_imp, [Path("src/lib.rs"), Path("src/http.rs")], patch_ok) == []
    finally:
        st_imp.close()

    # 4. Optimization #5: trimmed inline-test boundary + __TEST_REGRESSION strip in fallback + conflict block on 0 pass
    orig_prog = (
        "fn format_eta(s: u64) -> u64 {\n"
        "    s\n"
        "}\n\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use super::*;\n"
        "    #[test]\n"
        "    fn test_eta() { assert_eq!(format_eta(1), 1); }\n"
        "}\n"
    )
    upd_prod_only = (
        "fn format_eta(s: u64) -> u64 {\n"
        "    s * 2\n"
        "}\n"
        "fn calc() -> u64 { 2 }\n\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use super::*;\n"
        "    #[test]\n"
        "    fn test_eta() { assert_eq!(format_eta(1), 1); }\n"
        "}\n"
    )
    upd_touch_test = orig_prog.replace("assert_eq!(format_eta(1), 1)", "assert_eq!(format_eta(1), 2)")
    assert tools_mod._edited_inline_test_warning(orig_prog, upd_prod_only, "src/progress.rs") == ""
    assert "[Inline-Test Isolation Warning" in tools_mod._edited_inline_test_warning(orig_prog, upd_touch_test, "src/progress.rs")

    d_fb = tmp_path / "r_fb"
    d_fb.mkdir()
    repo_fb = _setup_fake_repo(d_fb)
    (repo_fb / "src" / "lib.rs").write_text(orig_prog, encoding="utf-8")
    t_fb, st_fb = tools_mod.make_tools(repo_fb, post_strip_check=False, require_reproduction=True)
    try:
        st_fb.originals[Path("src/lib.rs")] = (orig_prog.encode("utf-8"), 0o644, 0)
        with_inmod = (
            "fn format_eta(s: u64) -> u64 {\n"
            "    s * 2\n"
            "}\n"
            "// kept comment\n"
            "\n// __TEST_REGRESSION_START: reg\n"
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    use super::*;\n"
            "    #[test]\n"
            "    fn reg() {}\n"
            "}\n"
            "// __TEST_REGRESSION_END: reg\n"
        )
        (st_fb.root / "src" / "lib.rs").write_text(with_inmod, encoding="utf-8")
        st_fb.in_module_regressions[Path("src/lib.rs")] = {"manifest": Path("Cargo.toml"), "name": "reg"}
        st_fb.regression_tests.add(Path("src/lib.rs"))
        kept, restored_patch = ma._qa._strip_inline_test_edits_for_fallback(st_fb, {}, [Path("src/lib.rs")])
        assert kept == [Path("src/lib.rs")] and restored_patch
        assert "-#[cfg(test)]" not in restored_patch and "+    s * 2" in restored_patch

        # Persistent benchmark-test conflict with passed_regressions == 0 rejects degraded fallback cleanly
        st_fb.in_module_regressions.clear()
        st_fb.regression_tests.clear()
        (st_fb.root / "tests").mkdir(exist_ok=True)
        st_fb.originals[Path("tests/existing.rs")] = (b"#[test] fn old() {}\n", 0o644, 0)
        (st_fb.root / "tests" / "existing.rs").write_text("#[test] fn old() { assert!(true); }\n", encoding="utf-8")
        # Restore lib.rs clean so only standalone test file remains modified (cannot be stripped without empty selection)
        (st_fb.root / "src" / "lib.rs").write_text(orig_prog, encoding="utf-8")
        assert ma._try_degraded_patch_fallback(st_fb, allow_unverified_compiling=False, issue_contract={}) == ""
        assert st_fb._fallback_blocked_regression is True
    finally:
        st_fb.close()


def test_refined_high_threshold_initial_entry_routing(tmp_path):
    """Verify simple lifetime/<=2-impl stays fixer, >=3-impl trait / multi-crate enters suggester, and blind >=8-file enters navigator."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # Build a 9-file repo containing:
    # - AssetServer inherent method with unused lifetime
    # - AssetLoader pub trait with 3 external impl files (impl1..impl3)
    # - SmallTrait pub trait with only 2 external impl files (small1..small2)
    d_rt = tmp_path / "r_rt"
    d_rt.mkdir()
    repo_rt = _setup_fake_repo(d_rt)
    (repo_rt / "src" / "lib.rs").write_text(
        "pub mod server;\npub mod loader;\npub mod small;\n"
        "pub mod impl1;\npub mod impl2;\npub mod impl3;\npub mod small1;\npub mod small2;\n",
        encoding="utf-8",
    )
    (repo_rt / "src" / "server.rs").write_text(
        "pub struct AssetServer;\n"
        "impl AssetServer {\n"
        "    pub fn get_source<'a>(&'a self) -> &'a AssetServer { self }\n"
        "}\n",
        encoding="utf-8",
    )
    (repo_rt / "src" / "loader.rs").write_text(
        "pub trait AssetLoader {\n"
        "    fn load<'a>(&'a self, path: &str) -> usize;\n"
        "}\n",
        encoding="utf-8",
    )
    for idx in (1, 2, 3):
        (repo_rt / "src" / f"impl{idx}.rs").write_text(
            f"use crate::loader::AssetLoader;\npub struct L{idx};\n"
            f"impl AssetLoader for L{idx} {{\n    fn load<'a>(&'a self, path: &str) -> usize {{ path.len() }}\n}}\n",
            encoding="utf-8",
        )
    (repo_rt / "src" / "small.rs").write_text(
        "pub trait SmallTrait {\n    fn run<'a>(&'a self) -> usize;\n}\n",
        encoding="utf-8",
    )
    for idx in (1, 2):
        (repo_rt / "src" / f"small{idx}.rs").write_text(
            f"use crate::small::SmallTrait;\npub struct S{idx};\n"
            f"impl SmallTrait for S{idx} {{\n    fn run<'a>(&'a self) -> usize {{ {idx} }}\n}}\n",
            encoding="utf-8",
        )

    t_rt, st_rt = tools_mod.make_tools(repo_rt, post_strip_check=False, require_reproduction=False)
    prompts_stub = SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v")

    def _eval_entry(state_obj, repo_path, issue_str):
        ctx = ma._graph._init_orchestration_ctx(
            repo_path, issue_str, "m", "k", None,
            tools=t_rt, state=state_obj,
            client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=prompts_stub, role_callback_cls=None, skip_initial_navigator=True,
        )
        entry = ma._graph._init_direct_fixer_state(ctx)
        return entry, ctx

    try:
        # 1a. Inherent method lifetime cleanup in a crate that also has a wide pub trait stays in 'fixer' ('fast')
        entry_inh, ctx_inh = _eval_entry(st_rt, repo_rt, "Simplify unused `'a` lifetime on `AssetServer::get_source`")
        assert entry_inh == "fixer" and ctx_inh.route == "fast" and ctx_inh.blackboard["_direct_fixer_entry"] is True

        # 1b. Pub trait with only 2 external impl files (< 3) ALSO stays in 'fixer' ('fast')
        entry_sm, ctx_sm = _eval_entry(st_rt, repo_rt, "Remove unused `'a` lifetime on trait `SmallTrait::run`")
        assert entry_sm == "fixer" and ctx_sm.route == "fast"

        # 2. Pub trait signature change with >= 3 external impl files routes to 'suggester' ('planned')
        entry_wide, ctx_wide = _eval_entry(st_rt, repo_rt, "Remove unused `'a` lifetime from trait `AssetLoader::load` across impls")
        assert entry_wide == "suggester" and ctx_wide.route == "planned" and ctx_wide.blackboard["_direct_fixer_entry"] is False

        # 3. Blind symptom-only issue in >= 8-file repo with zero symbol/chain hits routes to 'navigator'
        entry_blind, ctx_blind = _eval_entry(st_rt, repo_rt, "Application freezes on unexpected SIGTSTP terminal signal")
        assert entry_blind == "navigator" and ctx_blind.blackboard["localization"] is None

        # 3b. High-diffusion slice (>25 direct or >300 impact) & unreproduced runtime panic route to 'navigator'
        ctx_rt_gate = ma._graph._init_orchestration_ctx(
            repo_rt, "Fix `AssetServer::get_source`", "m", "k", None,
            tools=t_rt, state=st_rt,
            client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=prompts_stub, role_callback_cls=None, skip_initial_navigator=False,
        )
        ctx_rt_gate.blackboard["reduced_tests"] = {"direct_count": 30, "impact_count": 50}
        entry_hd, reasons_hd = ma._graph._select_initial_entry_node(ctx_rt_gate, [], [{"chain_id": "C1", "nodes": []}])
        assert entry_hd == "navigator" and reasons_hd == ["high_diffusion_initial_slice"]

        ctx_panic = ma._graph._init_orchestration_ctx(
            repo_rt, "Fix `AssetServer::get_source` panicking on year 262143", "m", "k", None,
            tools=t_rt, state=st_rt,
            client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=prompts_stub, role_callback_cls=None, skip_initial_navigator=False,
        )
        ctx_panic.blackboard["reduced_tests"] = {"direct_count": 1, "impact_count": 5}
        entry_pan, reasons_pan = ma._graph._select_initial_entry_node(ctx_panic, [], [{"chain_id": "C1", "nodes": []}])
        assert entry_pan == "navigator" and reasons_pan == ["runtime_panic_requires_reproduction"]
    finally:
        st_rt.close()

    # 4. Multi-crate anchored root cause (>= 2 distinct workspace crates) routes to 'suggester'
    ws_mc = tmp_path / "ws_mc"
    (ws_mc / "aya" / "src").mkdir(parents=True)
    (ws_mc / "aya-bpf" / "src").mkdir(parents=True)
    (ws_mc / "Cargo.toml").write_text('[workspace]\nmembers = ["aya", "aya-bpf"]\n', encoding="utf-8")
    (ws_mc / "aya" / "Cargo.toml").write_text('[package]\nname = "aya"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws_mc / "aya-bpf" / "Cargo.toml").write_text('[package]\nname = "aya-bpf"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws_mc / "aya" / "src" / "lib.rs").write_text("pub fn host_insert() -> usize { 1 }\n", encoding="utf-8")
    (ws_mc / "aya-bpf" / "src" / "lib.rs").write_text("pub fn bpf_insert() -> usize { 2 }\n", encoding="utf-8")
    t_mc, st_mc = tools_mod.make_tools(ws_mc, post_strip_check=False, require_reproduction=False)
    try:
        ctx_mc = ma._graph._init_orchestration_ctx(
            ws_mc, "Update `aya/src/lib.rs` and `aya-bpf/src/lib.rs` for `host_insert` and `bpf_insert`",
            "m", "k", None,
            tools=t_mc, state=st_mc,
            client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=prompts_stub, role_callback_cls=None, skip_initial_navigator=True,
        )
        entry_mc = ma._graph._init_direct_fixer_state(ctx_mc)
        assert entry_mc == "suggester" and ctx_mc.route == "planned"
    finally:
        st_mc.close()


def test_unified_locate_navigator_suggester_and_qa_optimizations(tmp_path, monkeypatch):
    """Verify contract derive/@ extraction, RPITIT escalation/Verifier gate, Navigator/Suggester loop fixes, and QA checks."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. Extract derive macros and @directives without stdlib Debug/Clone noise
    c_gql = ma.extract_issue_contract("Fix `#[derive(GraphQLObject, Debug)]` and `@oneOf` validator")
    assert "GraphQLObject" in c_gql["requested_symbols"] and "oneOf" in c_gql["requested_symbols"]
    assert "Debug" not in c_gql["requested_symbols"]

    # 2. RPITIT [suspect] pub trait routes to suggester even with <3 impls & blocks fast-path Verifier APPROVE
    d_rp = tmp_path / "rpitit_d"
    d_rp.mkdir()
    rpitit_repo = _setup_fake_repo(d_rp)
    (rpitit_repo / "src" / "lib.rs").write_text("pub mod server;\npub mod loader;\n", encoding="utf-8")
    (rpitit_repo / "src" / "server.rs").write_text(
        "pub struct Server;\nimpl Server { pub fn load_one<'a>(&'a self) -> &'a str { \"\" } }\n",
        encoding="utf-8",
    )
    (rpitit_repo / "src" / "loader.rs").write_text(
        "pub trait AssetLoader {\n    fn load<'a>(&'a self, path: &'a str) -> impl core::future::Future<Output = usize>;\n}\n",
        encoding="utf-8",
    )
    t_rp, st_rp = tools_mod.make_tools(rpitit_repo, post_strip_check=True, require_reproduction=False)
    prompts_stub = SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v")
    try:
        ctx_rp = ma._graph._init_orchestration_ctx(
            rpitit_repo,
            "Simplify `'a` lifetimes in `server.rs` and traits",
            "m", "k", None,
            tools=t_rp, state=st_rp,
            client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=prompts_stub, role_callback_cls=None, skip_initial_navigator=True,
        )
        entry_rp = ma._graph._init_direct_fixer_state(ctx_rp)
        assert entry_rp == "suggester" and ctx_rp.route == "planned"
        assert "src/loader.rs" in ma._ctx._extract_suspect_rpitit_trait_files(str(ctx_rp.blackboard.get("horizontal_scope_text") or ""))
        ver_t, ver_h = ma._make_handoff_tools(
            "verifier", st_rp,
            {**ctx_rp.blackboard, "_last_det_qa": {"reproduction": "paired_red_green", "selected": []}},
            {"files_read": ["src/loader.rs"], "probe_results": []},
        )
        ver_err = {t.name: t for t in ver_t}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "ok"})
        assert "RPITIT" in ver_err and "src/loader.rs" in ver_err and not ver_h["done"]
        v_prompt = ma._pt._build_verifier_prompt(
            "Fix lifetimes", ctx_rp.issue_contract, {"selected": [], "hygiene": {"patch": ""}}, st_rp, ctx_rp.blackboard,
        )
        assert "Unresolved Lifetime Trait Scope" in v_prompt
    finally:
        st_rp.close()

    # 3. Blind threshold 0.025, stall route on direct_fixer_entry, wrap-up ToolMessage error, relocalize None synthesis, and post-Navigator Suggester
    assert ma._ctx._classify_failure_route("read-only exploration stalled", {}, prefer_navigator_on_stall=True) == "navigator"
    assert ma._ctx._classify_failure_route("read-only exploration stalled", {}, prefer_navigator_on_stall=False) == "architect"

    nav_repo = tmp_path / "nav_fix_repo"
    (nav_repo / "crates" / "bad" / "src").mkdir(parents=True)
    (nav_repo / "crates" / "good" / "src").mkdir(parents=True)
    (nav_repo / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/bad", "crates/good"]\n', encoding="utf-8")
    for cr in ("bad", "good"):
        (nav_repo / "crates" / cr / "Cargo.toml").write_text(f'[package]\nname = "{cr}"\nversion = "0.1.0"\n', encoding="utf-8")
    (nav_repo / "crates" / "bad" / "src" / "lib.rs").write_text(
        "\n".join(f"pub mod m{i};" for i in range(6)) + "\npub fn wrong_fn() -> usize { 1 }\n",
        encoding="utf-8",
    )
    for i in range(6):
        (nav_repo / "crates" / "bad" / "src" / f"m{i}.rs").write_text(f"pub fn extra_{i}() {{}}\n", encoding="utf-8")
    (nav_repo / "crates" / "good" / "src" / "lib.rs").write_text("pub fn target_calc() -> usize { 2 }\n", encoding="utf-8")

    t_nf, st_nf = tools_mod.make_tools(nav_repo, post_strip_check=False, require_reproduction=False)
    try:
        # 3a. submit_localization_bundle sanitizes single unresolved_chain_id & _build_nav_wrapup_context includes ToolMessage error
        bb_nav = {"issue_contract": {"requested_symbols": ["target_calc"], "referenced_files": []}, "locate_falsified_nodes": []}
        nav_t, nav_h = ma._make_handoff_tools("navigator", st_nf, bb_nav, {"files_read": ["crates/good/src/lib.rs"], "symbols_queried": []})
        bundle_res = nav_t[0].invoke({
            "summary": "Found good",
            "candidate_chains": [{
                "chain_id": "C1", "hypothesis": "target",
                "nodes": [{"path": "crates/good/src/lib.rs", "symbol": "target_calc", "role": "root_candidate"}],
            }],
            "unresolved_chain_ids": ["C1"],
            "ambiguity_reason": "",
        })
        assert "LocalizationBundle recorded" in bundle_res and nav_h["done"]
        assert nav_h["payload"]["unresolved_chain_ids"] == []
        wrap_ctx = ma._ctx._build_nav_wrapup_context(
            "Fix target_calc", bb_nav["issue_contract"], st_nf, {"files_read": ["crates/good/src/lib.rs"]}, bb_nav,
            [{"role": "tool", "content": "Error: previous bundle rejected due to missing chain."}],
            "Submit now",
        )
        assert "previous bundle rejected" in wrap_ctx[0]["content"]

        # 3b. Top RRF 0.013 < 0.015 with blind issue triggers navigator
        ctx_nf = ma._graph._init_orchestration_ctx(
            nav_repo, "Fix runtime bug", "m", "k", None,
            tools=t_nf, state=st_nf,
            client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=prompts_stub, role_callback_cls=None, skip_initial_navigator=False,
        )
        entry_rrf, _ = ma._graph._select_initial_entry_node(
            ctx_nf,
            [{"path": "crates/bad/src/lib.rs", "rrf_score": 0.013}],
            [{"chain_id": "C1", "nodes": [{"path": "crates/bad/src/lib.rs", "symbol": "wrong_fn"}]}],
        )
        assert entry_rrf == "navigator"

        # 3c. _exec_navigator_relocalize synthesizes replacement localization when new_nav is None
        ctx_nf.candidate_policy = ma._repair_candidates.CandidatePolicy(ctx_nf.blackboard, st_nf, None)
        ctx_nf.blackboard["localization"] = {
            "summary": "Old wrong chain",
            "candidate_chains": [{"chain_id": "C1", "rationale": "wrong", "nodes": [{"path": "crates/bad/src/lib.rs", "symbol": "wrong_fn", "role": "root_candidate"}]}],
        }
        ctx_nf.blackboard["repair_plan"] = {"action": "plan", "selected_chain_id": "C1", "ordered_edits": [{"file": "crates/bad/src/lib.rs", "symbol": "wrong_fn", "description": "stale"}]}
        ctx_nf.nav_activity["files_read"] = ["crates/good/src/lib.rs"]
        ctx_nf.nav_activity["symbols_queried"] = ["target_calc"]
        with monkeypatch.context() as mp:
            mp.setattr(ma._graph, "_run_role_agent", lambda *a, **kw: (None, "stage_cap_reached"))
            ma._graph._exec_navigator_relocalize(ctx_nf, "wrong file", attempt=1, allow_fast_return=False)
        reloc_paths = [n["path"] for ch in ctx_nf.blackboard["localization"]["candidate_chains"] for n in ch.get("nodes", [])]
        assert "crates/good/src/lib.rs" in reloc_paths and "crates/bad/src/lib.rs" not in reloc_paths

        # 3d. _exec_suggester_step after Navigator disables request_relocalization and does NOT keep stale prior_plan
        seen_sug_tools = []
        with monkeypatch.context() as mp:
            def _fake_sug_run(role, sys_p, u_p, tools, *a, **kw):
                seen_sug_tools.append([t.name for t in tools])
                assert "resolved_by_navigator_relocalization" in u_p
                return None, "stage_cap_reached"
            mp.setattr(ma._graph, "_run_role_agent", _fake_sug_run)
            ctx_nf.blackboard["escalations"].append({"from_role": "fixer", "failure_route": "navigator", "reason": "wrong file"})
            ma._graph._exec_suggester_step(ctx_nf, attempt=2, previous_role="navigator")
        assert "request_relocalization" not in seen_sug_tools[0]
        assert ctx_nf.blackboard["repair_plan"]["ordered_edits"][0]["file"] == "crates/good/src/lib.rs"

        # 3e. submit_repair_plan rejects directory path & refreshes disjoint stale candidate_chains
        sug_t2, sug_h2 = ma._make_handoff_tools(
            "suggester", st_nf, ctx_nf.blackboard,
            {"files_read": ["crates/bad/src/lib.rs", "crates/good/src/lib.rs"]},
        )
        sub_p2 = {t.name: t for t in sug_t2}["submit_repair_plan"]
        dir_err = sub_p2.invoke({
            "selected_chain_id": "C1", "arbitration_rationale": "bad dir",
            "ordered_edits": [{"file": "crates/good/src", "description": "dir target"}],
        })
        assert "directory path(s)" in dir_err and not sug_h2["done"]
        ctx_nf.blackboard["localization"]["candidate_chains"] = [
            {"chain_id": "C1", "rationale": "stale", "nodes": [{"path": "crates/bad/src/lib.rs", "symbol": "wrong_fn", "role": "root_candidate"}]}
        ]
        ok_p = sub_p2.invoke({
            "selected_chain_id": "C1", "arbitration_rationale": "good file",
            "ordered_edits": [{"file": "crates/good/src/lib.rs", "symbol": "target_calc", "description": "edit good"}],
        })
        assert "RepairPlan recorded" in ok_p
        assert ctx_nf.blackboard["localization"]["candidate_chains"][0]["nodes"][0]["path"] == "crates/good/src/lib.rs"

        # 3f. CandidatePolicy.repeated_test_failure skips single-chain debate and triggers only with ambiguity
        st_nf._last_test_failure_signature = lambda: "sig1"
        st_nf.stuck_status = lambda: {"test_repeats": 2, "compile_repeats": 0, "stalled": False, "last_error": "fail"}
        st_nf._revision = 2
        pol = ma._repair_candidates.CandidatePolicy(
            {"localization": {"candidate_chains": [{"chain_id": "C1", "nodes": []}]}}, st_nf, None,
        )
        pol.data["evidence"].append({
            "evidence_id": "E1", "episode": pol.data["episode"], "candidate_id": pol.data["active_candidate"],
            "revision": 1, "runtime": True, "exit_code": 1, "superseded_by": None,
        })
        pol.data["evidence"].append({
            "evidence_id": "E2", "episode": pol.data["episode"], "candidate_id": pol.data["active_candidate"],
            "revision": 2, "runtime": True, "exit_code": 1, "superseded_by": None,
        })
        pol.repeated_test_failure()
        assert pol.data["pending"] is None
        pol.board["localization"]["candidate_chains"].append({"chain_id": "C2", "nodes": []})
        pol.repeated_test_failure()
        assert (pol.data["pending"] or {}).get("kind") == "verification_counterevidence"
    finally:
        st_nf.close()

    # 4. Same-dir sibling detection on pure `else if` insert before `Err(...)` & regression-test 1-hop import gap
    ins_repo = tmp_path / "ins_repo"
    (ins_repo / "src" / "lexer").mkdir(parents=True)
    (ins_repo / "Cargo.toml").write_text('[package]\nname = "ins_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (ins_repo / "src" / "lib.rs").write_text("pub mod lexer;\npub mod dash;\n", encoding="utf-8")
    orig_mod_src = 'pub fn div(eof: bool) -> Result<(), &\'static str> {\n    Err("Abrupt end: Expecting Token /,*,= or regex")\n}\n'
    (ins_repo / "src" / "lexer" / "mod.rs").write_text(orig_mod_src, encoding="utf-8")
    (ins_repo / "src" / "lexer" / "operator.rs").write_text(
        'pub fn op(eof: bool) -> Result<(), &\'static str> {\n    Err("Abrupt end: Expecting Token *")\n}\n',
        encoding="utf-8",
    )
    (ins_repo / "src" / "dash.rs").write_text(
        "pub struct Progress { pub n: usize }\n"
        "pub struct TrainingProgress { pub progress: Progress }\n",
        encoding="utf-8",
    )
    (ins_repo / "src" / "progress.rs").write_text(
        "use crate::dash::TrainingProgress;\n"
        "pub fn existing() -> usize { 0 }\n"
        "#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn t0() { assert_eq!(existing(), 0); }\n}\n",
        encoding="utf-8",
    )
    (ins_repo / "src" / "lib.rs").write_text("pub mod lexer;\npub mod dash;\npub mod progress;\n", encoding="utf-8")
    t_ins, st_ins = tools_mod.make_tools(ins_repo, post_strip_check=False, require_reproduction=False)
    tmap_ins = {t.name: t for t in t_ins}
    try:
        tmap_ins["edit_file"].invoke({
            "path": "src/lexer/mod.rs",
            "old_text": 'pub fn div(eof: bool) -> Result<(), &\'static str> {\n    Err("Abrupt end: Expecting Token /,*,= or regex")\n}',
            "new_text": 'pub fn div(eof: bool) -> Result<(), &\'static str> {\n    if eof {\n        return Ok(());\n    }\n    Err("Abrupt end: Expecting Token /,*,= or regex")\n}',
        })
        sib_ins = ma._detect_same_dir_sibling_patterns(st_ins, [Path("src/lexer/mod.rs")])
        assert sib_ins and sib_ins[0]["sibling"] == "src/lexer/operator.rs", sib_ins

        tmap_ins["edit_file"].invoke({
            "path": "src/progress.rs",
            "old_text": "pub fn existing() -> usize { 0 }",
            "new_text": "pub fn calculate_progress(_p: &TrainingProgress) -> usize { 1 }\npub fn existing() -> usize { 0 }",
        })
        st_ins.get_regression_targets = lambda: {
            ("Cargo.toml", "reg_prog"): {
                "is_in_module": False, "path": Path("tests/reg_prog.rs"), "name": "reg_prog",
                "content": "use crate::dash::{TrainingProgress, Progress};\n#[test]\nfn t() { let _ = Progress { n: 1 }; }\n",
            }
        }
        patch_p = st_ins.build_patch([Path("src/progress.rs")])
        imp_gaps = ma._qa._detect_mod_test_import_gaps(st_ins, [Path("src/progress.rs")], patch_p)
        assert imp_gaps and "use crate::dash::Progress;" in imp_gaps[0], imp_gaps
    finally:
        st_ins.close()


def test_four_general_qa_verifier_and_rpitit_fixes(tmp_path, monkeypatch):
    """Verify multiline Err( insert sibling detection, det_qa_soft_nudge after retries, Verifier visibility/strip, and primary E0491 filtering."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1 & 2. Multiline Err(...) literal extraction on insert + disk-backed standalone regression import check + Verifier visibility/strip
    d_ml = tmp_path / "ml_repo"
    (d_ml / "src" / "lexer").mkdir(parents=True)
    (d_ml / "tests").mkdir(parents=True)
    (d_ml / "Cargo.toml").write_text('[package]\nname = "ml_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (d_ml / "src" / "lib.rs").write_text("pub mod lexer;\npub mod dash;\npub mod progress;\n", encoding="utf-8")
    (d_ml / "src" / "lexer" / "mod.rs").write_text(
        'pub fn div(eof: bool) -> Result<(), &\'static str> {\n    Err(\n        "Abrupt end: Expecting Token /,*,= or regex",\n    )\n}\n',
        encoding="utf-8",
    )
    (d_ml / "src" / "lexer" / "operator.rs").write_text(
        'pub fn op(eof: bool) -> Result<(), &\'static str> {\n    Err(\n        "Abrupt end: Expecting Token *",\n    )\n}\n',
        encoding="utf-8",
    )
    (d_ml / "src" / "dash.rs").write_text(
        "pub struct Progress { pub n: usize }\n"
        "pub struct TrainingProgress { pub progress: Progress }\n",
        encoding="utf-8",
    )
    (d_ml / "src" / "progress.rs").write_text(
        "use crate::dash::TrainingProgress;\n"
        "pub fn existing() -> usize { 0 }\n"
        "#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn t0() { assert_eq!(existing(), 0); }\n}\n",
        encoding="utf-8",
    )
    (d_ml / "tests" / "reg_standalone.rs").write_text(
        "use crate::dash::{TrainingProgress, Progress};\n#[test]\nfn t() { let _ = Progress { n: 1 }; }\n",
        encoding="utf-8",
    )

    t_ml, st_ml = tools_mod.make_tools(d_ml, post_strip_check=False, require_reproduction=False)
    tmap_ml = {t.name: t for t in t_ml}
    try:
        tmap_ml["edit_file"].invoke({
            "path": "src/lexer/mod.rs",
            "old_text": 'pub fn div(eof: bool) -> Result<(), &\'static str> {',
            "new_text": 'pub fn div(eof: bool) -> Result<(), &\'static str> {\n    if eof {\n        return Ok(());\n    }',
        })
        sib_ml = ma._detect_same_dir_sibling_patterns(st_ml, [Path("src/lexer/mod.rs")])
        assert sib_ml and sib_ml[0]["sibling"] == "src/lexer/operator.rs", sib_ml

        # Inject framework regression block into progress.rs after editing production fn
        res_prog_ed = tmap_ml["edit_file"].invoke({
            "path": "src/progress.rs",
            "old_text": "pub fn existing() -> usize { 0 }",
            "new_text": "pub fn calculate_progress(_p: &TrainingProgress) -> usize { 1 }\npub fn existing() -> usize { 0 }",
        })
        assert res_prog_ed.startswith("Updated "), res_prog_ed
        p_prog_disk = st_ml.root / "src" / "progress.rs"
        p_prog_disk.write_text(
            p_prog_disk.read_text(encoding="utf-8")
            + "\n// __TEST_REGRESSION_START: __test_regression_prog__\n"
            + "#[cfg(test)]\nmod __test_regression_prog {\n    use crate::dash::Progress;\n}\n"
            + "// __TEST_REGRESSION_END: __test_regression_prog__\n",
            encoding="utf-8",
        )
        st_ml.get_regression_targets = lambda: {
            ("Cargo.toml", "reg_standalone"): {
                "is_in_module": False, "path": Path("tests/reg_standalone.rs"), "name": "reg_standalone", "content": "",
            }
        }
        patch_ml = st_ml.build_patch([Path("src/progress.rs")])
        gaps_ml = ma._qa._detect_mod_test_import_gaps(st_ml, [Path("src/progress.rs")], patch_ml)
        assert gaps_ml and "use crate::dash::Progress;" in gaps_ml[0], gaps_ml

        # Verifier prompt surfaces mod_test_import_gaps & Verifier read_lines omits __TEST_REGRESSION_START blocks
        det_qa_stub = {"selected": [Path("src/progress.rs")], "hygiene": {"patch": patch_ml}, "mod_test_import_gaps": gaps_ml}
        v_prompt = ma._pt._build_verifier_prompt("Fix progress", {}, det_qa_stub, st_ml, {})
        assert "In-File Test Scope / Top-Level Import Gaps" in v_prompt and "use crate::dash::Progress;" in v_prompt
        assert "__TEST_REGRESSION_START..END" in v_prompt

        ver_act = {"files_read": ["src/progress.rs"], "read_excerpts": {}, "probe_results": []}
        ver_handoff, ver_holder = ma._make_handoff_tools(
            "verifier", st_ml, {"_last_det_qa": {**det_qa_stub, "reproduction": "paired_red_green"}}, ver_act,
        )
        ver_wrapped = ma._role._wrap_tools_for_role(
            "verifier", tmap_ml, frozenset({"read_lines"}), ver_handoff, ver_holder, st_ml, None, 0, 10, ver_act, blackboard={},
        )
        ver_read_lines = {t.name: t for t in ver_wrapped}["read_lines"]
        ver_view = ver_read_lines.invoke({"path": "src/progress.rs", "start_line": 1, "end_line": 30})
        assert "__TEST_REGRESSION_START" not in ver_view and "Temporary framework regression test block omitted" in ver_view
        ver_block_err = {t.name: t for t in ver_handoff}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "ok"})
        assert "import gap(s)" in ver_block_err and not ver_holder["done"]

        # 3. det_qa_soft_nudge still fires even if ctx.qa_rounds >= max_qa_rounds when det_qa transitions from fail->ok
        qa_round_calls = [0]
        fixer_prompts_nudge = []
        ver_nudge_calls = []

        def fake_fixer_nudge(sys_p, user_p, *a, **kw):
            fixer_prompts_nudge.append(user_p)
            return {"action": "qa", "summary": "done"}, "handoff"

        def fake_det_qa_seq(_s, _c, **kw):
            qa_round_calls[0] += 1
            if qa_round_calls[0] <= 2:
                return {
                    "ok": False, "reason": "Missing public API", "selected": [Path("src/lexer/mod.rs")],
                    "hygiene": {"patch": patch_ml, "doctest_shifts": []},
                    "missing_contract_apis": ["dummy"], "existing_test_failures": [],
                    "added_inline_tests": [], "modified_inline_tests": [],
                    "static_manifest_tests": [], "existing_test_smoke": [],
                    "sibling_pattern_matches": [], "sibling_dir_pattern_matches": [],
                    "untouched_paired_siblings": [], "diff_conflict_risks": [],
                    "mod_test_import_gaps": [], "reproduction": "paired_red_green", "passed_on_original": False,
                }
            return {
                "ok": True, "reason": "", "selected": [Path("src/progress.rs")],
                "hygiene": {"patch": patch_ml, "doctest_shifts": []},
                "missing_contract_apis": [], "existing_test_failures": [],
                "added_inline_tests": [], "modified_inline_tests": [],
                "static_manifest_tests": [], "existing_test_smoke": [],
                "sibling_pattern_matches": [], "sibling_dir_pattern_matches": [],
                "untouched_paired_siblings": [], "diff_conflict_risks": [],
                "mod_test_import_gaps": gaps_ml, "reproduction": "paired_red_green", "passed_on_original": False,
            }

        with monkeypatch.context() as mp:
            mp.setattr(ma._graph, "_run_scheduled_fixer", fake_fixer_nudge)
            mp.setattr(ma._graph, "_extract_selected_source_paths", lambda _s: [Path("src/progress.rs")])
            mp.setattr(ma._graph, "run_deterministic_qa_checks", fake_det_qa_seq)
            mp.setattr(
                ma._graph, "_exec_verifier_step",
                lambda ctx, det_qa: (
                    ver_nudge_calls.append(1) or "APPROVE",
                    {"decision": "APPROVE", "summary": "ok", "missing_requirements": [], "objections": [], "plan_consistency": "consistent", "plan_conflicts": []},
                    "completed",
                ),
            )
            ma.run_graph_agent(
                d_ml, "Fix progress calculation", "m", "k",
                tools=t_ml, state=st_ml,
                client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
                trace=None, max_api_calls=80, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
                skip_initial_navigator=True,
            )
        assert any("Add separate top-level `use` imports" in p for p in fixer_prompts_nudge)
        assert len(ver_nudge_calls) == 1
    finally:
        st_ml.close()

    # 4. record_check_result & _record_unit_lifetime_errors do NOT mark trait file as E0491 counterevidence from secondary spans
    r_lt = tmp_path / "lt_pri"
    (r_lt / "src").mkdir(parents=True)
    (r_lt / "Cargo.toml").write_text('[package]\nname = "lt_pri"\nversion = "0.1.0"\n', encoding="utf-8")
    (r_lt / "src" / "lib.rs").write_text("pub mod loader;\npub mod loaders;\n", encoding="utf-8")
    (r_lt / "src" / "loader.rs").write_text("pub trait AssetLoader { fn load(&self); }\n", encoding="utf-8")
    (r_lt / "src" / "loaders.rs").write_text("pub struct W;\nimpl crate::loader::AssetLoader for W { fn load(&self) {} }\n", encoding="utf-8")
    t_lt, st_lt = tools_mod.make_tools(r_lt, post_strip_check=False, require_reproduction=False)
    try:
        st_lt.originals[Path("src/loader.rs")] = ((r_lt / "src" / "loader.rs").read_bytes(), 0o644, 0)
        st_lt.originals[Path("src/loaders.rs")] = ((r_lt / "src" / "loaders.rs").read_bytes(), 0o644, 0)
        (r_lt / "src" / "loader.rs").write_text("pub trait AssetLoader { fn load(&self, _x: &u8); }\n", encoding="utf-8")
        (r_lt / "src" / "loaders.rs").write_text("pub struct W;\nimpl crate::loader::AssetLoader for W { fn load(&self, _x: &u8) {} }\n", encoding="utf-8")
        st_lt.invalidate_write()
        diags = [{
            "level": "error",
            "code": "E0491",
            "message": "in type `&mut LoadContext<'_>`",
            "spans": [
                {"file_name": "src/loaders.rs", "line_start": 2, "is_primary": True},
                {"file_name": "src/loader.rs", "line_start": 1, "is_primary": False},
            ],
        }]
        st_lt.record_check_result(101, diags)
        assert "src/loader.rs" not in st_lt.lifetime_error_files()
        assert "src/loaders.rs" in st_lt.lifetime_error_files()

        # Unit coordinator intersection also only exempts primary file (loaders.rs), not trait file (loader.rs)
        st_lt2_map = dict(st_lt.lifetime_error_files())
        assert "src/loader.rs" not in st_lt2_map
        st_lt._lifetime_error_files.clear()
        coord = ma._repair_units.RepairUnitCoordinator(st_lt, {t.name: t for t in t_lt}, {})
        unit = {"unit_id": "u1", "paths": ["src/loader.rs", "src/loaders.rs"], "strict_scope": True, "baseline": {"files": {}}}
        coord._record_unit_lifetime_errors(unit, json.dumps({"exit_code": 101, "diagnostics": diags}))
        assert "src/loader.rs" not in st_lt.lifetime_error_files()
        assert "src/loaders.rs" in st_lt.lifetime_error_files()
    finally:
        st_lt.close()


def test_pr_review_scope_hint_low_budget_gate_and_verifier_diff_guidance(tmp_path, monkeypatch):
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")

    repo = tmp_path / "pr_review_rpitit"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "pr_review_rpitit"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub mod loader;\npub mod server;\n", encoding="utf-8")
    (repo / "src" / "loader.rs").write_text(
        "pub trait AssetLoader: Send + Sync + 'static {\n"
        "    fn load<'a>(&'a self, reader: &'a mut [u8]) -> impl core::future::Future<Output = ()>;\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "server.rs").write_text(
        "pub struct AssetServer;\nimpl AssetServer { pub fn get<'a>(&'a self) {} }\n",
        encoding="utf-8",
    )
    t_list, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        state.ckg = ckg_mod.RustCodeGraph(repo)
        pr_issue = (
            "AssetServer lifetimes can probably be simplified\n"
            "> There's also other functions in the same file that has unused `'a` lifetimes.\n"
            "_Originally posted by @reviewer in https://github.com/org/repo/pull/1#pullrequestreview-2_"
        )
        bb = {
            "issue_text": pr_issue,
            "issue_contract": ma.extract_issue_contract(pr_issue),
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [{"path": "src/server.rs", "symbol": "get", "role": "root_candidate"}],
                }]
            },
        }
        route, reasons = ma.route_after_navigation(bb, state)
        assert route in ("fast", "planned")
        assert any("lifetime/trait" in r for r in reasons)
        assert bb.get("scope_audit_mode") == "lifetime"
        assert bb.get("pr_review_scope_hint") is True

        # Suggester with all flagged files already read must still receive Scope Check Gate when rem_calls == 1
        sug_t, sug_h = ma._make_handoff_tools(
            "suggester", state, bb,
            {"files_read": ["src/server.rs", "src/loader.rs"], "calls_remaining_in_stage": 1},
        )
        sub_p = {t.name: t for t in sug_t}["submit_repair_plan"]
        narrow_plan = {
            "selected_chain_id": "C1",
            "arbitration_rationale": "Only server",
            "ordered_edits": [{"file": "src/server.rs", "description": "Simplify"}],
            "repair_units": [{"unit_id": "u1", "description": "Simplify", "edit_indices": [0], "depends_on": []}],
        }
        nudge = sub_p.invoke(narrow_plan)
        assert "Scope Check Gate (lifetime)" in nudge and "src/loader.rs" in nudge and not sug_h["done"]

        # Suggester prompt injects PR review scope guidance + BoxedFuture exclusion
        ctx = ma._init_orchestration_ctx(
            repo, pr_issue, "m", "k", None,
            tools=t_list, state=state, client=SimpleNamespace(_calls_made=0, _max_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver"),
            role_callback_cls=None,
        )
        ctx.blackboard.update(bb)
        ctx.candidate_policy = ma._repair_candidates.CandidatePolicy(ctx.blackboard, state, None)
        seen_sug_prompts = []
        monkeypatch.setattr(
            ma._graph, "_run_role_agent",
            lambda role, sp, up, *a, **kw: (seen_sug_prompts.append(up) or {"action": "plan"}, "completed"),
        )
        ma._exec_suggester_step(ctx, attempt=1)
        assert "PR review / crate-wide lifetime simplification" in seen_sug_prompts[0]
        assert "BoxedFuture<'a" in seen_sug_prompts[0]

        # Verifier prompt expands multi-file patch cap > 6000, annotates truncation, and exempts BoxedFuture<'a>
        big_diff = (
            "diff --git a/src/a.rs b/src/a.rs\n+// a\n"
            + "diff --git a/src/b.rs b/src/b.rs\n+// b\n"
            + "diff --git a/src/c.rs b/src/c.rs\n" + "+// c\n" * 2600
            + "diff --git a/src/d.rs b/src/d.rs\n+// tail\n"
        )
        ver_prompt = ma._build_verifier_prompt(
            pr_issue,
            bb["issue_contract"],
            {
                "selected": [Path("src/a.rs"), Path("src/b.rs"), Path("src/c.rs"), Path("src/d.rs")],
                "hygiene": {"patch": big_diff},
                "reproduction": "unverified",
            },
            state,
            {**bb, "scope_dispute": {"mode": "lifetime", "plan_files": ["src/server.rs"], "flagged": ["src/loader.rs"], "suspect_traits": ["src/loader.rs"]}},
        )
        assert "BoxedFuture<'a" in ver_prompt
        assert "truncated at 12000/" in ver_prompt
        assert "unshown files: ['src/d.rs']" in ver_prompt
        assert "do NOT REJECT solely due to diff truncation" in ver_prompt
    finally:
        state.close()


def test_consolidated_role_tools_and_workspace_summary(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = _setup_fake_repo(tmp_path)
    (repo / "Cargo.toml").write_text(
        '[package]\nname = "demo"\nversion = "0.1.0"\n\n[features]\nfast = []\n',
        encoding="utf-8",
    )
    (repo / "src" / "big.rs").write_text(
        "\n".join(f"pub fn g_{i}() -> i32 {{ {i} }}" for i in range(1, 451)) + "\n",
        encoding="utf-8",
    )
    t_list, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        for role_list in (ma._graph._NAV_ALLOWED, ma._graph._SUG_ALLOWED, ma._graph._FIX_ALLOWED, ma._pt._VERIFIER_TOOLS):
            assert "read_lines" not in role_list
            assert "cargo_workspace" not in role_list
            assert "inspect_rust_neighborhood" not in role_list
            assert "cargo_check" not in role_list
        assert "read_file" in ma._graph._FIX_ALLOWED and "cargo_test" in ma._graph._FIX_ALLOWED

        ctx = ma._init_orchestration_ctx(
            repo, "Fix `demo` bug", "m", "k", None,
            tools=t_list, state=state, client=SimpleNamespace(_calls_made=0, _max_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver"),
            role_callback_cls=None,
        )
        assert "demo (import: demo, manifest: Cargo.toml, lib, features=[fast])" in ctx.blackboard["workspace_summary"]

        # Truncated read_file only records 1..120 so follow-up read_file(start_line=150, end_line=220) is NOT skipped,
        # and ranges=[[150, 155], [200, 205]] deduplicates once read.
        fix_act = {"files_read": [], "symbols_queried": []}
        wrapped = ma._wrap_tools_for_role(
            "fixer", {t.name: t for t in t_list}, ["read_file", "edit_file"], [], {"done": False},
            state, SimpleNamespace(_calls_made=0, _max_calls=50), 0, 20, fix_act,
        )
        wmap = {t.name: t for t in wrapped}
        preview = wmap["read_file"].invoke({"path": "src/big.rs"})
        assert "displaying lines 1-120" in preview
        mid = wmap["read_file"].invoke({"path": "src/big.rs", "start_line": 150, "end_line": 220})
        assert "Duplicate call skipped" not in mid and "150: pub fn g_150()" in mid
        dup_batch = wmap["read_file"].invoke({"path": "src/big.rs", "ranges": [[155, 160], [200, 205]]})
        assert "Duplicate call skipped" in dup_batch
    finally:
        state.close()


def test_bounded_soft_tdd_waivers_pruning_and_verifier_gate(tmp_path, monkeypatch):
    """Verify bounded Soft-TDD waivers, broken test pruning, runtime Red preservation, and Verifier guardrails."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. First missing-test submission still blocks once; second attempt (or compile-fail cap >= 2) waives and prunes broken tests
    (tmp_path / "r1").mkdir()
    repo1 = _setup_fake_repo(tmp_path / "r1")
    t1, st1 = tools_mod.make_tools(repo1, post_strip_check=False, require_reproduction=True)
    tmap1 = {t.name: t for t in t1}
    try:
        st1.set_budget(SimpleNamespace(remaining_calls=30, calls_made=5, max_calls=35))
        tmap1["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "pub fn bug() -> i32 { 0 }",
            "new_text": "pub fn bug() -> i32 { 1 }",
        })

        # 1a. First submission without regression test still rejects
        det_first = ma.run_deterministic_qa_checks(st1, {"signals": {}}, blackboard={})
        assert not det_first["ok"] and "No temporary regression test" in det_first["reason"]

        # 1b. Write a broken in-module regression test and record 2 non-API compile failures
        tmap1["write_regression_test"].invoke({
            "path": "broken_reg",
            "target_src": "src/lib.rs",
            "content": "#[test] fn broken() { let x: i32 = \"bad\"; }",
            "run_now": False,
        })
        assert st1._regression_write_attempts == 1
        for _ in range(2):
            tok = st1.start_test()
            st1.fail_test(
                tok,
                manifest_path="Cargo.toml",
                lib=True,
                test_filter="__test_regression_broken_reg",
                returncode=101,
                executed=0,
                compile_errors=[{"code": "E0428", "message": "duplicate definition"}],
            )
        assert st1._regression_compile_failures == 2

        # 1c. Runtime Red failure must NEVER be waived even when write/compile caps are exceeded
        st1._runtime_failed_regressions[(Path("Cargo.toml"), "__test_regression_broken_reg")] = {
            "revision": st1._revision,
            "failures": ["__test_regression_broken_reg::broken"],
            "executed": 1,
        }
        st1._compile_failed_regressions.discard(("Cargo.toml", "__test_regression_broken_reg"))
        det_red = ma.run_deterministic_qa_checks(st1, {"signals": {}}, blackboard={})
        assert not det_red["ok"] and "still FAILING (Red)" in det_red["reason"]

        # 1d. Restore compile-failed state (no runtime Red) -> waives as waived_tdd_cap and strips broken in-module test
        st1._runtime_failed_regressions.clear()
        st1._compile_failed_regressions.add(("Cargo.toml", "__test_regression_broken_reg"))
        det_waived = ma.run_deterministic_qa_checks(st1, {"signals": {}}, blackboard={})
        assert det_waived["ok"]
        assert det_waived["reproduction"] == "waived_tdd_cap"
        assert det_waived["tdd_waived"] is True
        assert not st1.get_regression_targets()
        lib_txt = (st1.root / "src" / "lib.rs").read_text(encoding="utf-8")
        assert "__TEST_REGRESSION_" not in lib_txt and "pub fn bug() -> i32 { 1 }" in lib_txt
        assert "cargo_test" in st1.missing_verification_steps()
    finally:
        st1.close()

    # 2. Lifetime refactor waives immediately without temporary regression test, and NEVER bypasses Verifier
    (tmp_path / "r2").mkdir()
    repo2 = _setup_fake_repo(tmp_path / "r2")
    t2, st2 = tools_mod.make_tools(repo2, post_strip_check=False, require_reproduction=True)
    try:
        st2.originals[Path("src/lib.rs")] = ((st2.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (st2.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 2 }\n", encoding="utf-8")
        st2.set_budget(SimpleNamespace(remaining_calls=40, calls_made=5, max_calls=45))
        det_lt = ma.run_deterministic_qa_checks(
            st2, {"signals": {"mentions_lifetime_cleanup": True}}, blackboard={"scope_audit_mode": "lifetime"},
        )
        assert det_lt["ok"] and det_lt["reproduction"] == "not_applicable_refactor" and det_lt["tdd_waived"] is True

        roles_seen = []
        prompts_mod = SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver")

        def fake_fixer(*a, **kw):
            roles_seen.append("fixer")
            return {"action": "qa", "summary": "done"}, "handoff"

        def fake_role(role, *a, **kw):
            roles_seen.append(role)
            if role == "verifier":
                return {"decision": "APPROVE", "summary": "verified refactor"}, "handoff"
            raise AssertionError(f"unexpected role {role}")

        monkeypatch.setattr(ma._graph, "_run_scheduled_fixer", fake_fixer)
        monkeypatch.setattr(ma._graph, "_run_role_agent", fake_role)
        monkeypatch.setattr(ma._graph, "_extract_selected_source_paths", lambda _s: [Path("src/lib.rs")])
        monkeypatch.setattr(
            ma._graph, "run_deterministic_qa_checks",
            lambda _s, _c, **kw: {
                "ok": True, "reason": "", "selected": [Path("src/lib.rs")],
                "hygiene": {"patch": "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new\n", "doctest_shifts": []},
                "missing_contract_apis": [], "existing_test_failures": [],
                "added_inline_tests": [], "modified_inline_tests": [],
                "static_manifest_tests": [], "existing_test_smoke": [{"target": "lib", "status": "passed"}],
                "reproduction": "waived_tdd_cap", "tdd_waived": True, "tdd_waiver_reason": "cap reached",
                "passed_on_original": False,
            },
        )
        patch2 = ma.run_graph_agent(
            repo2, "Fix `bug`", "m", "k",
            tools=t2, state=st2, client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=prompts_mod, skip_initial_navigator=True,
        )
        assert roles_seen == ["fixer", "verifier"] and "+++ b/src/lib.rs" in patch2
    finally:
        st2.close()

    # 3. Verifier APPROVE gate: waived_tdd_cap blocks bare smoke / passed_on_baseline probe, allows targeted or Red->Green assertion probe
    (tmp_path / "r3").mkdir()
    repo3 = _setup_fake_repo(tmp_path / "r3")
    _, st3 = tools_mod.make_tools(repo3, post_strip_check=False, require_reproduction=True)
    try:
        ver_tools_no_smoke, _ = ma._make_handoff_tools("verifier", st3, {
            "_last_det_qa": {
                "ok": True, "reproduction": "waived_tdd_cap", "existing_test_smoke": [],
                "missing_contract_apis": [], "existing_test_failures": [], "passed_on_original": False,
            },
        }, {"probe_results": []})
        blocked_msg = {t.name: t for t in ver_tools_no_smoke}["submit_qa_decision"].invoke({
            "decision": "APPROVE", "summary": "no smoke or probe",
        })
        assert "Error: cannot APPROVE" in blocked_msg

        ver_tools_smoke, _ = ma._make_handoff_tools("verifier", st3, {
            "_last_det_qa": {
                "ok": True, "reproduction": "waived_tdd_cap",
                "existing_test_smoke": [{"target": "lib", "status": "passed"}],
                "missing_contract_apis": [], "existing_test_failures": [], "passed_on_original": False,
            },
        }, {"probe_results": [{"probe_type": "assertion", "status": "passed", "tests_passed": 1, "baseline_status": "passed_on_baseline"}]})
        blocked_smoke_msg = {t.name: t for t in ver_tools_smoke}["submit_qa_decision"].invoke({
            "decision": "APPROVE", "summary": "only unrelated smoke or baseline-passing probe",
        })
        assert "Error: cannot APPROVE" in blocked_smoke_msg

        ver_tools_probe, ver_h_probe = ma._make_handoff_tools("verifier", st3, {
            "_last_det_qa": {
                "ok": True, "reproduction": "waived_tdd_cap",
                "existing_test_smoke": [{"target": "lib", "status": "passed"}],
                "missing_contract_apis": [], "existing_test_failures": [], "passed_on_original": False,
            },
        }, {"probe_results": [{"probe_type": "assertion", "status": "passed", "tests_passed": 1, "baseline_status": "failed"}]})
        ok_msg = {t.name: t for t in ver_tools_probe}["submit_qa_decision"].invoke({
            "decision": "APPROVE", "summary": "assertion probe confirmed Red->Green",
        })
        assert "QA decision recorded: APPROVE" in ok_msg and ver_h_probe["done"]
    finally:
        st3.close()


def test_tdd_waiver_repro_gate_and_sibling_nudge_enforcement(tmp_path):
    """Verify paired repro runs after tdd reject, bare no-test retry is not waived, and same-fn sibling nudges are enforced."""
    import hashlib
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub fn f() -> i32 { 0 }\n", encoding="utf-8")
    tlist, st = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=True)
    tmap = {t.name: t for t in tlist}
    try:
        st.set_budget(SimpleNamespace(remaining_calls=40, calls_made=2, max_calls=42))
        tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn f() -> i32 { 0 }", "new_text": "pub fn f() -> i32 { 1 }"})

        # 1. _det_qa_tdd_rejects=1 without compile failures must NOT waive missing temporary regression test
        bb = {"_det_qa_tdd_rejects": 1}
        det_no_waive = ma.run_deterministic_qa_checks(st, {"signals": {}}, blackboard=bb)
        assert not det_no_waive["ok"] and "No temporary regression test" in det_no_waive["reason"]

        # 2. Once a regression test passes, verify_pre_fix_reproduction STILL runs even if _det_qa_tdd_rejects=1
        tmap["write_regression_test"].invoke({
            "path": "tests/test_regression_demo.rs",
            "content": "#[test] fn t() {}\n",
            "run_now": False,
        })
        st.pass_test(st.start_test(), manifest_path="Cargo.toml", test_target="test_regression_demo", passed_tests=["t"], executed=1)
        repro_calls = []

        def fake_verify_repro(targets=None):
            repro_calls.append(set(targets or ()))
            for k in (targets or ()):
                st._reproduced_regressions[k] = {"clean_red": True, "runtime_failure": True}
            st._verified_revision = st._revision

        st.verify_pre_fix_reproduction = fake_verify_repro
        det_repro = ma.run_deterministic_qa_checks(st, {"signals": {}}, blackboard=bb)
        assert det_repro["ok"] and repro_calls and st.verified()
        assert det_repro["reproduction"] == "paired_red_green"

        # 3. submit_for_qa blocks unchanged diff after same-function sibling nudge unless read + explained
        patch_now = st.build_patch([Path("src/lib.rs")])
        patch_sha = hashlib.sha256(patch_now.encode("utf-8")).hexdigest()
        nudge_bb = {
            "_pending_det_qa_nudge": {
                "patch_sha256": patch_sha,
                "items": [{"path": "src/lib.rs", "line": 1, "label": "src/lib.rs:1", "tokens": ["src/lib.rs", ":1", "lib.rs"]}],
            }
        }
        fix_act = {"files_read": [], "read_excerpts": {}}
        fix_handoff, fix_holder = ma._make_handoff_tools("fixer", st, nudge_bb, fix_act, allow_escalate=False)
        submit_tool = {t.name: t for t in fix_handoff}["submit_for_qa"]
        err_msg = submit_tool.invoke({"summary": "Done fixing"})
        assert err_msg.startswith("Error:") and not fix_holder["done"]

        ma._role._record_read_range(fix_act, "src/lib.rs", 1, 10, st._revision, 1)
        ok_sub = submit_tool.invoke({"summary": "Checked src/lib.rs:1 sibling and confirmed only this branch needs updating."})
        assert "Submitted" in ok_sub and fix_holder["done"] and "nudge_resolution_note" in nudge_bb

        # 4. Verifier can REJECT on sibling_pattern_matches and APPROVE checks same_enclosing_fn reads
        ver_act = {"files_read": [], "probe_results": [], "_session_read_ranges": [("src/lib.rs", 1, 5, st._revision, 1)]}
        ver_bb = {
            "_last_det_qa": {
                "ok": True,
                "reproduction": "paired_red_green",
                "sibling_pattern_matches": [{"path": "src/lib.rs", "line": 42, "same_enclosing_fn": True}],
                "sibling_dir_pattern_matches": [],
            }
        }
        ver_handoff, _ = ma._make_handoff_tools("verifier", st, ver_bb, ver_act)
        vmap = {t.name: t for t in ver_handoff}
        app_err = vmap["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "looks ok"})
        assert "Same-function sibling pattern" in app_err
        rej_ok = vmap["submit_qa_decision"].invoke({
            "decision": "REJECT", "summary": "missed sibling", "missing_requirements": ["Update src/lib.rs:42"],
        })
        assert "QA decision recorded: REJECT" in rej_ok

        # 5. Unrelated-crate targeted existing_test probe cannot clear APPROVE on waived_tdd_cap
        (repo / "other").mkdir(parents=True)
        (repo / "other" / "Cargo.toml").write_text('[package]\nname = "other_pkg"\nversion = "0.1.0"\n', encoding="utf-8")
        ver_other_handoff, _ = ma._make_handoff_tools(
            "verifier",
            st,
            {"_last_det_qa": {"ok": True, "reproduction": "waived_tdd_cap", "selected": [Path("src/lib.rs")], "existing_test_smoke": []}},
            {"probe_results": [{"probe_type": "existing_test", "status": "passed", "tests_passed": 3, "targeted": True, "manifest_path": "other/Cargo.toml", "package": "other_pkg"}]},
        )
        other_err = {t.name: t for t in ver_other_handoff}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "other pkg passed"})
        assert "Error: cannot APPROVE" in other_err

        # 6. Grounded source REJECT succeeds after inspecting modified file + probing, while bare REJECT without reading/probing blocks
        ver_bare_act = {"files_read": [], "probe_results": []}
        ver_bare_handoff, _ = ma._make_handoff_tools(
            "verifier", st, {"_last_det_qa": {"ok": True, "selected": [Path("src/lib.rs")]}}, ver_bare_act,
        )
        bare_rej = {t.name: t for t in ver_bare_handoff}["submit_qa_decision"].invoke({
            "decision": "REJECT", "summary": "unclear", "objections": ["maybe wrong"],
        })
        assert bare_rej.startswith("Error:")

        ver_grounded_act = {"files_read": ["src/lib.rs"], "probe_results": [{"probe_type": "assertion", "status": "passed", "tests_passed": 1}]}
        ver_grounded_handoff, ver_grounded_holder = ma._make_handoff_tools(
            "verifier", st, {"_last_det_qa": {"ok": True, "selected": [Path("src/lib.rs")]}}, ver_grounded_act,
        )
        grounded_rej = {t.name: t for t in ver_grounded_handoff}["submit_qa_decision"].invoke({
            "decision": "REJECT", "summary": "wrong group", "objections": ["Rule registered in wrong group in `src/lib.rs` (`f`)."],
        })
        assert "QA decision recorded: REJECT" in grounded_rej and ver_grounded_holder["done"]

        # 7. _det_qa_exhausted_audit prunes unpassed temporary test and returns ok=True unverified det_qa for Verifier
        tmap["write_regression_test"].invoke({
            "path": "tests/test_regression_unpassed.rs",
            "content": "#[test] fn broken() { assert_eq!(1, 2); }\n",
            "run_now": False,
        })
        audit_det = ma.run_deterministic_qa_checks(
            st, {"signals": {}}, blackboard={"_det_qa_exhausted_audit": True},
        )
        assert audit_det["ok"] and audit_det["reproduction"] == "unverified"
        assert not st.get_regression_targets()
    finally:
        st.close()


def test_cosil_and_ckg_decoupled_modes_and_frontier_expansion(tmp_path):
    """Verify independent CoSIL/CKG toggles and CKG-backed frontier expansion via read_file/rust_symbols."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = tmp_path / "decoupled_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "decoupled"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "helper.rs").write_text(
        "pub fn leaf_compute(x: i32) -> i32 {\n    x + 1\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "lib.rs").write_text(
        "pub mod helper;\nuse crate::helper::leaf_compute;\n"
        "pub fn entry_api(x: i32) -> i32 {\n    leaf_compute(x)\n}\n",
        encoding="utf-8",
    )
    for idx in range(7):
        (repo / "src" / f"extra_{idx}.rs").write_text(f"pub fn f_{idx}() -> i32 {{ {idx} }}\n", encoding="utf-8")

    # 1. CoSIL works independently when ckg_enabled=False (state.ckg is None)
    t_nockg, st_nockg = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False, enable_ckg=False)
    try:
        assert st_nockg.ckg is None
        ctx_nockg = ma._init_orchestration_ctx(
            repo, "Fix runtime failure", "m", "k", None,
            tools=t_nockg, state=st_nockg,
            client=SimpleNamespace(_calls_made=0, _max_calls=60),
            trace=None, max_api_calls=60, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver"),
            role_callback_cls=None,
            ckg_enabled=False,
            cosil_enabled=True,
        )
        entry_nockg, _ = ma._graph._select_initial_entry_node(ctx_nockg, [], [])
        assert entry_nockg == "navigator"
        nav_act_nockg = {"read_excerpts": {}, "ckg_notes": {}, "files_read": [], "symbols_queried": [], "cosil_enabled": True}
        nav_tools_nockg = {
            t.name: t
            for t in ma._wrap_tools_for_role(
                "navigator", {t.name: t for t in t_nockg}, ["read_file"], [], {"done": False},
                st_nockg, SimpleNamespace(_calls_made=0, _max_calls=60), 0, 20, nav_act_nockg,
                blackboard=ctx_nockg.blackboard,
            )
        }
        out_r = nav_tools_nockg["read_file"].invoke({"path": "src/lib.rs"})
        assert "entry_api" in out_r
        assert any(cn.get("path") == "src/lib.rs" for cn in nav_act_nockg.get("context_nodes", []))
        wrap_nockg = ma._build_nav_wrapup_context(
            "Fix runtime failure", ctx_nockg.issue_contract, st_nockg, nav_act_nockg, ctx_nockg.blackboard, [], "Submit",
        )
        assert "Verified Graph Context Nodes:" in wrap_nockg[0]["content"]
    finally:
        st_nockg.close()

    # 2. Integrated mode expands visible_nodes on read_file & rust_symbols; cosil_enabled=False skips Soft Pruner
    t_full, st_full = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False, enable_ckg=True)
    try:
        assert st_full.ckg is not None
        bb_full = {"issue_contract": {"requested_symbols": ["entry_api"], "referenced_files": []}, "ckg_enabled": True, "cosil_enabled": True}
        act_full = {"read_excerpts": {}, "ckg_notes": {}, "files_read": [], "symbols_queried": [], "cosil_enabled": True}
        nav_full = {
            t.name: t
            for t in ma._wrap_tools_for_role(
                "navigator", {t.name: t for t in t_full}, ["read_file", "rust_symbols", "inspect_rust_neighborhood"], [],
                {"done": False}, st_full, SimpleNamespace(_calls_made=0, _max_calls=60), 0, 20, act_full,
                blackboard=bb_full,
            )
        }
        nav_full["read_file"].invoke({"path": "src/lib.rs"})
        assert any("src/helper.rs" in v for v in act_full.get("visible_nodes", []))
        nav_full["rust_symbols"].invoke({"name": "leaf_compute", "exact": True})
        assert "src/lib.rs:entry_api" in act_full.get("visible_nodes", [])
        nav_full["inspect_rust_neighborhood"].invoke({"target": "src/lib.rs", "discard_node": "src/helper.rs"})
        assert "src/helper.rs" in act_full.get("pruned_nodes", [])

        # CKG-only (cosil_enabled=False): keeps reads without Soft Pruner gating and skips reflective alignment
        ctx_nocosil = ma._init_orchestration_ctx(
            repo, "Fix entry_api", "m", "k", None,
            tools=t_full, state=st_full,
            client=SimpleNamespace(_calls_made=0, _max_calls=60),
            trace=None, max_api_calls=60, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver"),
            role_callback_cls=None,
            ckg_enabled=True,
            cosil_enabled=False,
        )
        act_nocosil = ctx_nocosil.nav_activity
        nav_nocosil = {
            t.name: t
            for t in ma._wrap_tools_for_role(
                "navigator", {t.name: t for t in t_full}, ["read_file"], [],
                {"done": False}, st_full, SimpleNamespace(_calls_made=0, _max_calls=60), 0, 20, act_nocosil,
                blackboard=ctx_nocosil.blackboard,
            )
        }
        nav_nocosil["read_file"].invoke({"path": "src/extra_0.rs"})
        assert not act_nocosil.get("pruned_nodes")
        assert not act_nocosil.get("visible_nodes")
        assert "src/extra_0.rs" in act_nocosil.get("read_excerpts", {})
        two_chains = {
            "candidate_chains": [
                {"chain_id": "C1", "nodes": [{"path": "src/lib.rs"}]},
                {"chain_id": "C2", "nodes": [{"path": "src/helper.rs"}]},
            ],
        }
        assert ma._run_nav_reflective_alignment(
            ctx_nocosil, [object()], {"done": False, "payload": None}, two_chains,
            nav_auto_synthesized=True, nav_outcome="budget",
        ) is two_chains

        # 3. Excerpts use contiguous [WINDOW] without intra-procedural folding
        (repo / "src" / "big_slice.rs").write_text(
            "pub struct WinCfg;\n"
            "pub fn huge_win(_c: &WinCfg) -> i32 {\n"
            + "\n".join(f"    let w_{i} = {i};" for i in range(1, 140))
            + "\n    w_70\n}\n",
            encoding="utf-8",
        )
        st_full.ckg.invalidate_cache()
        bb_window = {
            "issue_contract": {"requested_symbols": ["huge_win"]},
            "shared_read_excerpts": {
                "src/big_slice.rs:1-80": "\n".join(f"{i}: let line_{i} = {i};" for i in range(1, 81)),
            },
        }
        shared_window = ma._build_shared_context(
            repo,
            bb_window,
            [{"chain_id": "C1", "nodes": [{"path": "src/big_slice.rs", "symbol": "huge_win", "line_start": 2, "line": 70, "role": "root_candidate"}]}],
            max_chars=7500,
            ckg=st_full.ckg,
        )
        assert "[WINDOW]" in shared_window
        assert "[SLICED]" not in shared_window
    finally:
        st_full.close()


def test_cosil_toml_blind_guard_and_ckg_anchor_precision(tmp_path):
    """Verify Cargo.toml does not steal warm_keep, blind/reread .rs stays in shared cache, and prose words skip exact_name_match."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")

    repo = tmp_path / "opt_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "opt_repo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "version.rs").write_text("pub fn version() -> &'static str { \"1.0\" }\n", encoding="utf-8")
    (repo / "src" / "helper.rs").write_text("pub fn leaf_op(x: i32) -> i32 { x + 1 }\n", encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "pub mod version;\npub mod helper;\nuse crate::helper::leaf_op;\n"
        "pub fn entry_point(x: i32) -> i32 { leaf_op(x) }\n",
        encoding="utf-8",
    )
    for i in range(6):
        (repo / "src" / f"pad_{i}.rs").write_text(f"pub fn pad_{i}() -> i32 {{ {i} }}\n", encoding="utf-8")

    # 1. Plain prose word "Version" must not get exact_name_match=True; backticked `version` or snake_case `leaf_op` does
    graph = ckg_mod.RustCodeGraph(repo)
    hits_prose = graph.retrieve_relevant_items("Describe the bug.\nVersion: 1.0\nExpected behavior", top_k=3)
    assert all(h["name"] != "version" or not h["exact_name_match"] for h in hits_prose)
    hits_code = graph.retrieve_relevant_items("Fix `version` output and leaf_op", top_k=3)
    assert any(h["name"] in ("version", "leaf_op") and h["exact_name_match"] for h in hits_code)

    # 2. Cargo.toml does not enter context_nodes / pruned_nodes; blind .rs reads survive and surface [Graph Frontier]; wrap-up preserves files_read
    t_list, st = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False, enable_ckg=True)
    try:
        ctx = ma._init_orchestration_ctx(
            repo, "Describe the bug.\nVersion: 1.0\nExpected behavior", "m", "k", None,
            tools=t_list, state=st, client=SimpleNamespace(_calls_made=0, _max_calls=60),
            trace=None, max_api_calls=60, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver"),
            role_callback_cls=None, skip_initial_navigator=True,
        )
        entry_node = ma._graph._init_direct_fixer_state(ctx)
        assert entry_node == "navigator"
        assert ctx.blackboard.get("shared_read_excerpts") == {}
        assert not ctx.blackboard.get("ckg_impact_consumers")

        act = {"read_excerpts": {}, "ckg_notes": {}, "files_read": ["Cargo.toml", "src/lib.rs", "src/helper.rs"], "symbols_queried": [], "cosil_enabled": True}
        nav = {
            t.name: t
            for t in ma._wrap_tools_for_role(
                "navigator", {t.name: t for t in t_list}, ["read_file", "rust_symbols"], [],
                {"done": False}, st, SimpleNamespace(_calls_made=0, _max_calls=60), 0, 20, act,
                blackboard=ctx.blackboard,
            )
        }
        nav["read_file"].invoke({"path": "Cargo.toml"})
        assert not act.get("context_nodes")
        assert not act.get("pruned_nodes")

        out_lib = nav["read_file"].invoke({"path": "src/lib.rs"})
        assert "[Graph Frontier (visible_nodes):" in out_lib
        nav["read_file"].invoke({"path": "src/pad_0.rs"})
        nav["read_file"].invoke({"path": "src/pad_1.rs"})
        assert "src/pad_1.rs" in act.get("read_excerpts", {})
        assert "src/pad_1.rs" not in (act.get("pruned_nodes") or [])

        wrap_ctx = ma._build_nav_wrapup_context(
            ctx.issue, ctx.issue_contract, st, act, ctx.blackboard, [], "Submit now",
        )
        assert "Navigator Production .rs Files Read: src/lib.rs, src/helper.rs" in wrap_ctx[0]["content"]

        # 3. _smoke_gate_report appends Paired Red-Green guidance when no paired regression exists
        gate = ma._smoke_gate_report(st, [{
            "target": "lib", "status": "failed", "baseline_status": "passed",
            "details": "test old_assert ... FAILED", "tests_executed": 1,
        }])
        assert gate["blocking"] and "New existing-test regression" in gate["blocking"][0]
        assert "Paired Red-Green" in gate["blocking"][0]
    finally:
        st.close()


def test_post_slicing_p0_p2_optimizations(tmp_path, monkeypatch):
    """Verify P0-P2 fixes: det_qa_exhausted_audit NameError, Verifier->Suggester escalation, proc-macro routing, cousin siblings, lifetime waiver, CoSIL rust_symbols/search_code, header guard, and integration/proc-macro QA gates."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")
    prompts_stub = SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver")

    # 1. P0-1 & P0-2: det_qa_exhausted_audit does not raise NameError, and Verifier repeated REJECT escalates to Suggester
    d1 = tmp_path / "p0_repo"
    d1.mkdir()
    r1 = _setup_fake_repo(d1)
    t1, st1 = tools_mod.make_tools(r1, post_strip_check=False, require_reproduction=True)
    try:
        role_seq = []
        sug_prompts = []

        def fake_role_p0(role, sys_p, user_p, *a, **kw):
            role_seq.append(role)
            if role == "fixer":
                (st1.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
                st1.originals[Path("src/lib.rs")] = (b"pub fn bug() -> i32 { 0 }\n", 0o644, 0)
                return {"action": "qa", "summary": "edited"}, "handoff"
            if role == "verifier":
                if "suggester" not in role_seq:
                    return {
                        "decision": "REJECT",
                        "summary": "Still wrong cfg check",
                        "missing_requirements": ["Parse cfg attribute instead of literal string match"],
                        "objections": ["String match on #[cfg(test)] misses cfg(all(test, foo))"],
                    }, "handoff"
                return {"decision": "APPROVE", "summary": "fixed cleanly"}, "handoff"
            sug_prompts.append(user_p)
            return {
                "action": "plan",
                "selected_chain_id": "C1",
                "arbitration_rationale": "Parse cfg tree properly",
                "ordered_edits": [{"file": "src/lib.rs", "description": "parse cfg attrs"}],
            }, "handoff"

        with monkeypatch.context() as mp:
            # 1a. End-to-end det_qa_exhausted_audit runs without NameError on _call_extract_selected
            st1._regression_compile_failures = 0
            aud_seq = []

            def fake_role_aud(role, sys_p, user_p, *a, **kw):
                aud_seq.append(role)
                if role == "fixer":
                    st1.originals[Path("src/lib.rs")] = (b"pub fn bug() -> i32 { 0 }\n", 0o644, 0)
                    (st1.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
                    return {"action": "qa", "summary": "fix without test"}, "handoff"
                return {"decision": "APPROVE", "summary": "verified"}, "handoff"

            mp.setattr(ma, "_run_role_agent", fake_role_aud)
            aud_patch = ma.run_graph_agent(
                r1, "Fix bug", "m", "k", tools=t1, state=st1,
                client=SimpleNamespace(_calls_made=0, _max_calls=120, remaining_calls=90),
                trace=None, max_api_calls=120, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=prompts_stub, skip_initial_navigator=True,
            )
            assert "verifier" in aud_seq and "pub fn bug() -> i32 { 1 }" in aud_patch

            # 1b. Verifier repeated REJECT -> Suggester escalation (P0-2) on clean repo/state
            d1b = tmp_path / "p0_esc_repo"
            d1b.mkdir()
            r1b = _setup_fake_repo(d1b)
            t1b, st1b = tools_mod.make_tools(r1b, post_strip_check=False, require_reproduction=True)
            try:
                st1b._passed_regressions = {(Path("Cargo.toml"), "reg")}
                st1b.get_regression_targets = lambda: {(Path("Cargo.toml"), "reg"): {"is_in_module": False, "path": Path("tests/r.rs"), "name": "reg", "content": ""}}
                st1b._reproduced_regressions = {(Path("Cargo.toml"), "reg"): {"clean_red": True}}
                st1b._verified_revision = st1b._revision
                edit_n = {"n": 0}

                def fake_qa_esc(s, ic, **kw):
                    return {
                        "ok": True, "reason": "", "selected": [Path("src/lib.rs")],
                        "hygiene": {"patch": f"diff --git a/src/lib.rs b/src/lib.rs\n+#{edit_n['n']}\n", "doctest_shifts": []},
                        "missing_contract_apis": [], "existing_test_failures": [],
                        "added_inline_tests": [], "modified_inline_tests": [],
                        "static_manifest_tests": [], "existing_test_smoke": [],
                        "untouched_paired_siblings": ["src/other_dummy.rs"],
                        "reproduction": "paired_red_green", "passed_on_original": False,
                        "post_strip_status": "passed",
                    }

                def fake_role_esc(role, sys_p, user_p, *a, **kw):
                    role_seq.append(role)
                    if role == "fixer":
                        edit_n["n"] += 1
                        st1b.originals[Path("src/lib.rs")] = (b"pub fn bug() -> i32 { 0 }\n", 0o644, 0)
                        (st1b.root / "src" / "lib.rs").write_text(f"pub fn bug() -> i32 {{ {edit_n['n']} }}\n", encoding="utf-8")
                        return {"action": "qa", "summary": "edited"}, "handoff"
                    if role == "verifier":
                        if "suggester" not in role_seq:
                            return {
                                "decision": "REJECT", "summary": "Still literal cfg check",
                                "missing_requirements": ["Parse cfg attribute AST"],
                                "objections": ["Literal #[cfg(test)] check fails for cfg(all(test, x))"],
                            }, "handoff"
                        return {"decision": "APPROVE", "summary": "verified parsed cfg"}, "handoff"
                    sug_prompts.append(user_p)
                    return {
                        "action": "plan", "selected_chain_id": "C1",
                        "arbitration_rationale": "Use AST cfg parsing",
                        "ordered_edits": [{"file": "src/lib.rs", "description": "parse cfg"}],
                    }, "handoff"

                role_seq.clear()
                mp.setattr(ma, "_run_role_agent", fake_role_esc)
                mp.setattr(ma, "run_deterministic_qa_checks", fake_qa_esc)
                out_patch = ma.run_graph_agent(
                    r1b, "Fix bug", "m", "k", tools=t1b, state=st1b,
                    client=SimpleNamespace(_calls_made=0, _max_calls=120, remaining_calls=90),
                    trace=None, max_api_calls=120, compress_fn=lambda m: m,
                    create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                    prompts_mod=prompts_stub, skip_initial_navigator=True,
                )
                assert role_seq == ["fixer", "verifier", "fixer", "verifier", "suggester", "fixer", "verifier"]
                assert sug_prompts and "VERIFIER QA REJECTION FEEDBACK TO RESOLVE" in sug_prompts[0]
                assert out_patch
            finally:
                st1b.close()
    finally:
        st1.close()

    # 2. P1-1: proc-macro facade skips direct_fixer_entry; _has_high_fanout catches >=2 struct_literal consumers & cross_binary
    pm_repo = tmp_path / "pm_repo"
    (pm_repo / "src").mkdir(parents=True)
    (pm_repo / "Cargo.toml").write_text('[package]\nname = "pm_demo"\nversion = "0.1.0"\n\n[lib]\nproc-macro = true\n', encoding="utf-8")
    (pm_repo / "src" / "lib.rs").write_text("pub fn pm_attr() {}\n", encoding="utf-8")
    (pm_repo / "src" / "expand.rs").write_text("pub fn expand_item() {}\n", encoding="utf-8")
    t_pm, st_pm = tools_mod.make_tools(pm_repo, post_strip_check=False, require_reproduction=False)
    try:
        ctx_pm = ma._init_orchestration_ctx(
            pm_repo, "Fix `pm_attr` expansion bug with `Fn`", "m", "k", None,
            tools=t_pm, state=st_pm, client=SimpleNamespace(_calls_made=0, _max_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=prompts_stub, role_callback_cls=None, skip_initial_navigator=True,
        )
        assert ma._graph._init_direct_fixer_state(ctx_pm) == "navigator"
    finally:
        st_pm.close()

    # 3. P1-2: cousin submodule sibling discovery + Unverified Fixer Excuse banner
    cousin_repo = tmp_path / "cousin_repo"
    (cousin_repo / "src" / "maps" / "array").mkdir(parents=True)
    (cousin_repo / "src" / "maps" / "hash_map").mkdir(parents=True)
    (cousin_repo / "Cargo.toml").write_text('[package]\nname = "maps_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (cousin_repo / "src" / "lib.rs").write_text("pub mod maps;\n", encoding="utf-8")
    (cousin_repo / "src" / "maps" / "mod.rs").write_text("pub mod array;\npub mod hash_map;\n", encoding="utf-8")
    (cousin_repo / "src" / "maps" / "array" / "array.rs").write_text("pub fn update() {}\n", encoding="utf-8")
    (cousin_repo / "src" / "maps" / "hash_map" / "per_cpu_hash_map.rs").write_text("pub fn update() {}\n", encoding="utf-8")
    ckg_c = ckg_mod.RustCodeGraph(cousin_repo)
    sibs_c = ma._contracts._collect_horizontal_sibling_candidates(
        ckg_c, {"src/maps/array/array.rs"}, [], "Update all maps to accept borrowed values",
    )
    assert "src/maps/hash_map/per_cpu_hash_map.rs" in sibs_c
    v_prompt_exc = ma._pt._build_verifier_prompt(
        "Fix all branches", {},
        {
            "selected": [Path("src/lib.rs")],
            "hygiene": {"patch": "+x"},
            "sibling_pattern_matches": [{"path": "src/lib.rs", "line": 370, "same_enclosing_fn": True}],
        },
        SimpleNamespace(root=cousin_repo, _revision=1, stuck_status=lambda: {}, get_regression_targets=lambda: {}, _executed_test_targets=[]),
        {"nudge_resolution_note": "Skipped line 370 deliberately"},
    )
    assert "Unverified Fixer Excuse" in v_prompt_exc

    # 4. P1-3: _classify_tdd_waiver waives lifetime cleanup even with inconclusive post-strip timeout
    waived, w_label, _ = ma._qa._classify_tdd_waiver(
        SimpleNamespace(),
        {"signals": {"mentions_lifetime_cleanup": True}},
        [Path("src/lib.rs")],
        blackboard={"scope_audit_mode": "lifetime"},
        post_strip_status="inconclusive",
    )
    assert waived and w_label == "not_applicable_refactor"

    # 5. P2-1 & P2-2: CoSIL search_code observation, symbol focus windowing, top-header bulk insert warning, and integration target gate
    nav_act_sc = {"read_excerpts": {}, "ckg_notes": {}, "files_read": [], "symbols_queried": [], "cosil_enabled": True}
    keep_sc, _ = ma._cosil.observe_navigation_tool(
        "search_code", (), {"query": "per_cpu_hash_map"},
        "src/maps/hash_map/per_cpu_hash_map.rs:1: pub fn update() {}",
        activity=nav_act_sc, blackboard={"issue_contract": {"requested_symbols": ["update"]}},
        state=SimpleNamespace(ckg=ckg_c), cache_hit=False, graph_provider=ckg_c, cosil_enabled=True,
    )
    assert not keep_sc and any(cn.get("path") == "src/maps/hash_map/per_cpu_hash_map.rs" for cn in nav_act_sc.get("context_nodes", []))

    warn_hdr = tools_mod._top_use_rewrite_warning(
        "use crate::a::Foo;\n\npub fn existing() {}\n",
        "use crate::a::Foo;\npub enum AddedA { X }\npub trait AddedB {}\npub struct AddedC;\npub fn helper() {}\npub impl AddedC {}\n\npub fn existing() {}\n",
        "src/round.rs",
    )
    assert "[Top-Header Conflict Warning" in warn_hdr

    # Untested related integration target blocks Verifier APPROVE until probed
    ver_int_tools, _ = ma._make_handoff_tools(
        "verifier",
        SimpleNamespace(root=cousin_repo, _revision=1, require_reproduction=False, _reproduction_notes={}, _compile_failed_regressions=set(), _passed_regression_configs={}),
        {
            "_last_det_qa": {
                "ok": True, "reproduction": "paired_red_green", "selected": [Path("src/lib.rs")],
                "existing_test_smoke": [], "untested_integration_targets": ["Cargo.toml:test"],
                "related_existing_tests": ["tests/test.rs::gnu_smoke"],
            },
        },
        {"files_read": ["src/lib.rs"], "probe_results": []},
    )
    int_err = {t.name: t for t in ver_int_tools}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "looks ok"})
    assert "related/snapshot integration test target(s)" in int_err


def test_round2_fixes_proc_macro_smoke_target_macro_sibling_impl_mismatch_and_fallback(tmp_path, monkeypatch):
    """Verify round-2 fixes: proc-macro summary, smoke test target matching, macro sibling detection, trait-impl mismatch suppression, and non-substantive fallback/replan."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. _build_workspace_summary emits `proc-macro` for proc-macro crates and Verifier prompt warns on consumer-only edits
    pm_ws = tmp_path / "pm_ws"
    (pm_ws / "pm-macros" / "src").mkdir(parents=True)
    (pm_ws / "consumer" / "src").mkdir(parents=True)
    (pm_ws / "Cargo.toml").write_text('[workspace]\nmembers = ["pm-macros", "consumer"]\n', encoding="utf-8")
    (pm_ws / "pm-macros" / "Cargo.toml").write_text(
        '[package]\nname = "pm-macros"\nversion = "0.1.0"\n\n[lib]\nproc-macro = true\n', encoding="utf-8",
    )
    (pm_ws / "pm-macros" / "src" / "lib.rs").write_text("pub fn pm() {}\n", encoding="utf-8")
    (pm_ws / "consumer" / "Cargo.toml").write_text('[package]\nname = "consumer"\nversion = "0.1.0"\n', encoding="utf-8")
    (pm_ws / "consumer" / "src" / "lib.rs").write_text("pub fn parse_sec() {}\n", encoding="utf-8")
    t_pm, st_pm = tools_mod.make_tools(pm_ws, post_strip_check=False, require_reproduction=False)
    try:
        ws_txt = ma._graph._build_workspace_summary(st_pm, issue="#[my_attr] failed")
        assert "pm-macros (import: pm_macros, manifest: pm-macros/Cargo.toml, proc-macro)" in ws_txt
        v_pm_prompt = ma._pt._build_verifier_prompt(
            "#[my_attr] failed", {},
            {
                "selected": [Path("consumer/src/lib.rs")], "hygiene": {"patch": "+x"},
                "unverified_proc_macro_producer": True, "proc_macro_crates": ["pm-macros/Cargo.toml"],
            },
            st_pm, {},
        )
        assert "Proc-Macro Producer vs Consumer Warning" in v_pm_prompt and "pm-macros/Cargo.toml" in v_pm_prompt
    finally:
        st_pm.close()

    # 2. _find_untested_integration_targets recognizes passed `test:<target>` from smoke cache & normalizes `test:` prefix
    int_repo = tmp_path / "int_repo"
    (int_repo / "src").mkdir(parents=True)
    (int_repo / "tests").mkdir(parents=True)
    (int_repo / "Cargo.toml").write_text('[package]\nname = "int_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (int_repo / "src" / "lib.rs").write_text("pub fn f() {}\n", encoding="utf-8")
    (int_repo / "tests" / "test.rs").write_text("#[test] fn smoke() {}\n", encoding="utf-8")
    (int_repo / "tests" / "extra.rs").write_text("#[test] fn more() {}\n", encoding="utf-8")
    st_int = SimpleNamespace(
        root=int_repo,
        _executed_test_targets=[{"manifest": "Cargo.toml", "target": "test:extra", "status": "passed"}],
        _existing_test_smoke_cache=((1,), [{"manifest": "Cargo.toml", "target": "test:test", "status": "passed"}]),
    )
    assert ma._qa._find_untested_integration_targets(st_int, [Path("src/lib.rs")]) == []

    # 3. _detect_untouched_paired_methods catches macro invocation sibling with paired modifier variant in same file
    mac_repo = tmp_path / "mac_repo"
    (mac_repo / "src").mkdir(parents=True)
    (mac_repo / "src" / "maps.rs").write_text(
        "pub enum Map { HashMap, LruHashMap, PerCpuHashMap, PerCpuLruHashMap }\n"
        "macro_rules! impl_try_from_map { ($t:tt) => {} }\n"
        "impl_try_from_map!((K, V) {\n"
        "    HashMap from HashMap|LruHashMap,\n"
        "    PerCpuHashMap,\n"
        "});\n",
        encoding="utf-8",
    )
    mac_diff = (
        "diff --git a/src/maps.rs b/src/maps.rs\n"
        "--- a/src/maps.rs\n"
        "+++ b/src/maps.rs\n"
        "@@ -3,4 +3,4 @@ macro_rules! impl_try_from_map\n"
        " impl_try_from_map!((K, V) {\n"
        "-    HashMap,\n"
        "+    HashMap from HashMap|LruHashMap,\n"
        "     PerCpuHashMap,\n"
    )
    paired_hits = ma._detect_untouched_paired_methods(mac_diff, SimpleNamespace(root=mac_repo))
    assert any("PerCpuHashMap" in h and "PerCpuLruHashMap" in h for h in paired_hits), paired_hits

    # 4. E0491 with child trait-impl mismatch does NOT poison lifetime_error_files; fallback rejects comment-only patches
    lt_repo = tmp_path / "lt_repo"
    (lt_repo / "src").mkdir(parents=True)
    (lt_repo / "Cargo.toml").write_text('[package]\nname = "lt_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (lt_repo / "src" / "loader.rs").write_text("pub trait Loader { fn load(&self); }\n", encoding="utf-8")
    (lt_repo / "src" / "loaders.rs").write_text("impl Loader for () { fn load(&self) {} }\n", encoding="utf-8")
    t_lt2, st_lt2 = tools_mod.make_tools(lt_repo, post_strip_check=False, require_reproduction=False)
    try:
        diags_child = [{
            "level": "error",
            "code": "E0491",
            "message": "in type `&mut LoadContext<'_>`, reference has a longer lifetime",
            "spans": [{"file_name": "src/loaders.rs", "line_start": 1, "is_primary": True}],
            "children": [{"level": "help", "message": "the lifetime requirements from the `impl` do not correspond to the requirements in the `trait`"}],
        }]
        st_lt2.record_check_result(101, diags_child)
        assert st_lt2.lifetime_error_files() == {}
        coord_lt2 = ma._repair_units.RepairUnitCoordinator(st_lt2, {t.name: t for t in t_lt2}, {})
        unit_lt2 = {"unit_id": "u1", "paths": ["src/loader.rs", "src/loaders.rs"], "strict_scope": True, "baseline": {"files": {}}}
        coord_lt2._record_unit_lifetime_errors(unit_lt2, json.dumps({"exit_code": 101, "diagnostics": diags_child}))
        assert st_lt2.lifetime_error_files() == {}

        # Non-substantive comment-only fallback is rejected cleanly even with no hygiene_conflicts
        st_lt2.originals[Path("src/loader.rs")] = (b"pub trait Loader { fn load(&self); }\n", 0o644, 0)
        (st_lt2.root / "src" / "loader.rs").write_bytes(b"// only a comment\npub trait Loader { fn load(&self); }\n")
        fb_comment = ma._try_degraded_patch_fallback(st_lt2, allow_unverified_compiling=False, issue_contract={})
        assert fb_comment == "" and st_lt2._fallback_blocked_regression is True
    finally:
        st_lt2.close()

    # 5. Non-substantive comment-only det_qa retries once cleanly then escalates to suggester instead of looping to fallback
    ns_dir = tmp_path / "ns_repo"
    ns_dir.mkdir()
    ns_repo = _setup_fake_repo(ns_dir)
    t_ns, st_ns = tools_mod.make_tools(ns_repo, post_strip_check=False, require_reproduction=False)
    try:
        ns_seq = []
        fix_cnt = 0
        orig_bytes = (st_ns.root / "src" / "lib.rs").read_bytes()

        def fake_role_ns(role, sys_p, user_p, *a, **kw):
            nonlocal fix_cnt
            ns_seq.append(role)
            if role == "fixer":
                fix_cnt += 1
                st_ns.originals[Path("src/lib.rs")] = (orig_bytes, 0o644, 0)
                if fix_cnt <= 2:
                    (st_ns.root / "src" / "lib.rs").write_bytes(b"// dangling comment\n" + orig_bytes)
                else:
                    (st_ns.root / "src" / "lib.rs").write_bytes(b"pub fn add(a: i32, b: i32) -> i32 { a + b }\n")
                return {"action": "qa", "summary": "done"}, "handoff"
            if role == "suggester":
                return {
                    "action": "plan", "selected_chain_id": "C1",
                    "arbitration_rationale": "Apply real code fix",
                    "ordered_edits": [{"file": "src/lib.rs", "description": "fix add"}],
                }, "handoff"
            return {"decision": "APPROVE", "summary": "ok"}, "handoff"

        with monkeypatch.context() as mp:
            mp.setattr(ma, "_run_role_agent", fake_role_ns)
            out_ns = ma.run_graph_agent(
                ns_repo, "Fix add", "m", "k",
                tools=t_ns, state=st_ns, client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=60),
                compress_fn=lambda m: m, create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
                skip_initial_navigator=True, ckg_enabled=False, cosil_enabled=False, max_api_calls=80,
            )
        assert ns_seq == ["fixer", "fixer", "suggester", "fixer", "verifier"], ns_seq
        assert "a + b" in out_ns
    finally:
        st_ns.close()


def test_dsh_p0_prefix_pinning_and_block_compaction(tmp_path):
    ma = _load("multi_agent")
    agent_mod = _load("agent")

    # 1. _bound_slice_history keeps initial user contract pinned and un-folded across slices
    first_contract = "Issue:\n" + ("Fix important trait contract in src/lib.rs. " * 25)
    mid_prompt = "Continue unit u1:\n" + ("intermediate prompt details " * 35)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": first_contract},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "read_file", "args": {"path": "a.rs"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a"},
        {"role": "user", "content": mid_prompt},
    ]
    for idx in range(10):
        cid = f"c_extra_{idx}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "name": "read_file", "args": {"path": "b.rs"}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"body_{idx}"})
    msgs.append({"role": "user", "content": "Latest unit instruction"})

    bounded = ma._bound_slice_history(msgs, max_messages=8)
    assert bounded[0]["content"] == first_contract
    assert len(bounded) <= 8
    assert bounded[1]["role"] != "tool"
    assert bounded[-1]["content"] == "Latest unit instruction"

    # Also verify intermediate user prompt before tail cutoff is folded while pinned index 0 stays intact
    msgs_short = [
        {"role": "user", "content": first_contract},
        {"role": "user", "content": mid_prompt},
        {"role": "assistant", "content": "working"},
        {"role": "user", "content": "tail prompt"},
    ]
    bounded_short = ma._bound_slice_history(msgs_short, max_messages=10)
    assert bounded_short[0]["content"] == first_contract
    assert bounded_short[1]["content"].startswith("[earlier prompt omitted")

    # 2. _guard_and_compress truncates old tool outputs (>900 chars) before len-6 while preserving the recent 6 messages
    long_tool_body = "x" * 1400
    history = [{"role": "user", "content": "start"}]
    for idx in range(5):
        cid = f"t{idx}"
        history.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "name": "read_file", "args": {"path": f"f{idx}.rs"}}]})
        history.append({"role": "tool", "tool_call_id": cid, "content": long_tool_body})

    captured_inputs = []

    class FakeLLM:
        def bind_tools(self, tools):
            def invoke(msgs):
                captured_inputs.append(msgs)
                return msgs
            from langchain_core.runnables import RunnableLambda
            return RunnableLambda(invoke)

    guarded = ma._make_guarded_llm(
        lambda **kw: FakeLLM(), "m", "k", None,
        SimpleNamespace(_calls_made=0, remaining_calls=50),
        lambda m: agent_mod._compress_history_messages(m, keep_recent_steps=18, test_cutoff_steps=2, block_size=6),
        "fixer", 0, 20, 3,
    )
    bound_chain = guarded.bind_tools([])
    bound_chain.invoke(history)
    tool_contents = [m["content"] for m in captured_inputs[0] if m.get("role") == "tool"]
    assert len(tool_contents) == 5
    assert all("... [truncated 700 chars] ..." in c for c in tool_contents[:2])
    assert all(len(c) == 1400 for c in tool_contents[2:])


def test_dsh_p1_watchdog_oscillation_and_divergence(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    repo = _setup_fake_repo(tmp_path)
    t_list, st = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        lib_rel = Path("src/lib.rs")
        lib_abs = st.root / lib_rel
        orig_bytes = lib_abs.read_bytes()
        st.originals[lib_rel] = (orig_bytes, 0o644, 0)

        err_a = [{"level": "error", "code": "E0308", "message": "mismatched types A", "spans": [{"file_name": "src/lib.rs"}]}]
        err_b = [{"level": "error", "code": "E0277", "message": "trait bound B", "spans": [{"file_name": "src/lib.rs"}]}]

        # Revision 1: State A fails
        st.invalidate_write()
        lib_abs.write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
        assert st.record_check_result(101, err_a) is None

        # Revision 2: State B fails with different signature
        st.invalidate_write()
        lib_abs.write_text("pub fn bug() -> i32 { 2 }\n", encoding="utf-8")
        assert st.record_check_result(101, err_b) is None

        # Revision 3: Return to State A -> oscillation hit #1
        st.invalidate_write()
        lib_abs.write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
        w1 = st.record_check_result(101, err_a)
        assert w1 is not None and "Watchdog oscillation warning" in w1
        assert st.stuck_status()["oscillation_hits"] == 1

        # Revision 4: Return to State B -> oscillation hit #2 -> _AutoEscalate in _wrap_tools_for_role
        st.invalidate_write()
        lib_abs.write_text("pub fn bug() -> i32 { 2 }\n", encoding="utf-8")
        w2 = st.record_check_result(101, err_b)
        assert w2 is not None and st.stuck_status()["oscillation_hits"] == 2

        t_by = {t.name: t for t in t_list}
        wrapped = ma._wrap_tools_for_role(
            "fixer", t_by, ["cargo_test"], [], {"done": False, "payload": None},
            st, SimpleNamespace(_calls_made=0, remaining_calls=40), 0, 20, {},
            auto_escalate_on_stuck=True, blackboard={},
        )
        # Stub cargo_test function to avoid invoking real cargo binary
        wrapped[0].func.__wrapped__  # ensure wrapped cleanly
        orig_cargo_test = t_by["cargo_test"].func
        t_by["cargo_test"].func = lambda **kw: json.dumps({"status": "failed", "exit_code": 101})
        try:
            wrapped2 = ma._wrap_tools_for_role(
                "fixer", t_by, ["cargo_test"], [], {"done": False, "payload": None},
                st, SimpleNamespace(_calls_made=0, remaining_calls=40), 0, 20, {},
                auto_escalate_on_stuck=True, blackboard={},
            )
            with pytest.raises(ma._AutoEscalate, match="oscillation"):
                wrapped2[0].func()
        finally:
            t_by["cargo_test"].func = orig_cargo_test

        # Compile pass resets watchdog counters, then test monotonic divergence detection
        assert st.record_check_result(0, []) is None
        assert st.stuck_status()["oscillation_hits"] == 0
        assert st.stuck_status()["compile_divergence_streak"] == 0

        for step_idx in range(1, 5):
            st.invalidate_write()
            lib_abs.write_text(f"pub fn bug() -> i32 {{ {step_idx + 10} }}\n", encoding="utf-8")
            diags = [
                {"level": "error", "code": f"E000{k}", "message": f"err {k}", "spans": [{"file_name": f"src/f{k}.rs"}]}
                for k in range(step_idx)
            ]
            warn_div = st.record_check_result(101, diags)
            if step_idx >= 3:
                assert warn_div is not None and "Watchdog divergence warning" in warn_div
        assert st.stuck_status()["compile_divergence_streak"] == 3
    finally:
        st.close()


def test_moderntestset_bugfixes_rpitit_units_smoke_and_diagnostics(tmp_path, monkeypatch):
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    diag_mod = _load("rust_diagnostics")
    cargo_mod = _load("cargo_testing")

    # 1. Long >2500-char cargo_check output in RepairUnitCoordinator.verify() preserves JSON parsing
    #    and does NOT mark loader.rs with E0491 when untouched meta.rs has impl mismatch;
    #    submit_repair_plan nudges when a [suspect] RPITIT trait unit omits its workspace impl file.
    repo = tmp_path / "rpitit_long"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "rpitit_long"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub mod loader;\npub mod meta;\n", encoding="utf-8")
    (repo / "src" / "loader.rs").write_text(
        "pub trait AssetLoader { fn load<'a>(&'a self, ctx: &'a mut u8) -> impl core::future::Future<Output = ()>; }\n",
        encoding="utf-8",
    )
    (repo / "src" / "meta.rs").write_text(
        "pub struct Dummy;\nimpl crate::loader::AssetLoader for Dummy { fn load<'a>(&'a self, _ctx: &'a mut u8) {} }\n",
        encoding="utf-8",
    )
    t_list, st = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        long_pad = "x" * 2200
        long_payload = {
            "status": "failed",
            "exit_code": 101,
            "diagnostics": [
                {
                    "level": "error",
                    "code": "E0491",
                    "message": f"in type `&mut Ctx`, reference has a longer lifetime ({long_pad})",
                    "spans": [{"file_name": "src/meta.rs", "line_start": 2, "is_primary": True}],
                    "children": [],
                },
                {
                    "level": "error",
                    "code": "E0195",
                    "message": "`impl` item signature doesn't match `trait` item signature",
                    "spans": [{"file_name": "src/meta.rs", "line_start": 2, "is_primary": True}],
                    "children": [],
                },
            ],
        }
        tools_map = {t.name: t for t in t_list}
        tools_map["cargo_check"] = SimpleNamespace(invoke=lambda args: json.dumps(long_payload))
        coord = ma._repair_units.RepairUnitCoordinator(st, tools_map, {})
        coord.configure({
            "ordered_edits": [{"file": "src/loader.rs", "description": "elide loader"}],
            "repair_units": [{
                "unit_id": "u_loader", "description": "loader", "edit_indices": [0],
                "depends_on": [], "refutation_signals": ["E0491"],
                "verification": [{"tool": "cargo_check", "arguments": {"tests": True}}],
            }],
        }, [])
        coord.select()
        st.originals[Path("src/loader.rs")] = ((st.root / "src" / "loader.rs").read_bytes(), 0o644, 0)
        (st.root / "src" / "loader.rs").write_text(
            "pub trait AssetLoader { fn load(&self, ctx: &mut u8) -> impl core::future::Future<Output = ()>; }\n",
            encoding="utf-8",
        )
        ok_v, _ = coord.verify(complete=False, summary="loader")
        assert ok_v is False
        assert st.lifetime_error_files() == {}
        assert "src/meta.rs" in coord._unit("u_loader")["blocker"]

        # Empty/preserve-only placeholder units are dropped in normalize_units
        norm = ma._repair_units.normalize_units({
            "ordered_edits": [
                {"file": "src/loader.rs", "action": "preserve", "description": "keep closed"},
                {"file": "src/meta.rs", "action": "modify", "description": "fix meta"},
            ],
            "repair_units": [
                {"unit_id": "closed_refuted", "description": "refuted", "edit_indices": [0], "depends_on": []},
                {"unit_id": "real_fix", "description": "fix", "edit_indices": [1], "depends_on": ["closed_refuted"]},
            ],
        }, [])
        assert [u["unit_id"] for u in norm] == ["real_fix"]
        assert norm[0]["depends_on"] == []

        # submit_repair_plan lifetime impl co-unit check
        scope_txt = (
            "Crate-Wide Lifetime / Trait Inventory:\n"
            "  * src/loader.rs: traits/trait-fns=1, pub-lt=2\n"
            "- src/loader.rs:1 [suspect] [fn] load (pub trait AssetLoader): fn load<'a>(&'a self) -> impl Future<Output = ()>\n\n"
            "Workspace Trait Impls:\n"
            "- src/meta.rs:2 impl AssetLoader for Dummy\n"
        )
        bb_imp = {"scope_audit_mode": "lifetime", "horizontal_scope_text": scope_txt, "issue_contract": {}}
        sug_t, sug_h = ma._make_handoff_tools("suggester", st, bb_imp, {"files_read": ["src/loader.rs", "src/meta.rs"]})
        sub_p = next(t for t in sug_t if t.name == "submit_repair_plan")
        imp_nudge = sub_p.invoke({
            "selected_chain_id": "C1",
            "arbitration_rationale": "Split trait and impl",
            "ordered_edits": [
                {"file": "src/loader.rs", "description": "elide"},
                {"file": "src/meta.rs", "description": "sync impl"},
            ],
            "repair_units": [
                {"unit_id": "u_trait", "description": "trait", "edit_indices": [0], "depends_on": []},
                {"unit_id": "u_impl", "description": "impl", "edit_indices": [1], "depends_on": ["u_trait"]},
            ],
        })
        assert "Scope Check Gate (lifetime impls)" in imp_nudge and "src/meta.rs" in imp_nudge and not sug_h["done"]
    finally:
        st.close()

    # 2. _smoke_gate_report surfaces command_hint + schema snapshot hint;
    #    direct_fixer_entry det_qa_exhausted escalates to navigator when budget allows.
    st_sm = SimpleNamespace(
        _revision=1,
        _existing_test_failures=[],
        _existing_test_smoke_cache=None,
        get_regression_targets=lambda: {},
        reproduced_cleanly=lambda: False,
        _passed_regressions=set(),
    )
    gate = ma._smoke_gate_report(st_sm, [{
        "manifest": "Cargo.toml",
        "target": "test:federation",
        "command_hint": "cargo test --manifest-path Cargo.toml --all-features --test federation",
        "status": "failed",
        "classification": "code",
        "baseline_status": "passed",
        "tests_executed": 1,
        "details": "thread 'test_link_directive' panicked: schema was not up-to-date",
        "observed_revision": 1,
    }])
    assert gate["blocking"]
    assert "--all-features" in gate["blocking"][0]
    assert "export_sdl" in gate["blocking"][0]

    nav_dir = tmp_path / "nav_esc"
    nav_dir.mkdir()
    nav_repo = _setup_fake_repo(nav_dir)
    t_nv, st_nv = tools_mod.make_tools(nav_repo, post_strip_check=False, require_reproduction=False)
    try:
        seq = []

        def fake_role_nv(role, sp, up, *a, **kw):
            seq.append(role)
            if role == "fixer":
                if "navigator" not in seq:
                    return {"action": "qa", "summary": "try"}, "handoff"
                st_nv.originals[Path("src/lib.rs")] = ((st_nv.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
                (st_nv.root / "src" / "lib.rs").write_text("pub fn add(a: i32, b: i32) -> i32 { a + b }\n", encoding="utf-8")
                return {"action": "qa", "summary": "fixed"}, "handoff"
            if role == "navigator":
                return {
                    "action": "localize",
                    "summary": "Found src/lib.rs",
                    "candidate_chains": [{"chain_id": "C1", "rationale": "x", "nodes": [{"path": "src/lib.rs", "symbol": "add", "role": "root_candidate"}]}],
                    "reproduction_status": "not_reproduced",
                }, "handoff"
            return {"decision": "APPROVE", "summary": "ok"}, "handoff"

        with monkeypatch.context() as mp:
            mp.setattr(ma, "_run_role_agent", fake_role_nv)
            out_nv = ma.run_graph_agent(
                nav_repo, "Fix add", "m", "k",
                tools=t_nv, state=st_nv, client=SimpleNamespace(_calls_made=0, _max_calls=150, remaining_calls=120),
                compress_fn=lambda m: m, create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
                skip_initial_navigator=True, ckg_enabled=False, cosil_enabled=False, max_api_calls=150,
            )
        assert seq == ["fixer", "fixer", "fixer", "navigator", "fixer", "verifier"], seq
        assert "a + b" in out_nv
    finally:
        st_nv.close()

    # 3. Diagnostics prioritization puts errors ahead of warnings & captures runtime_abort
    diags_many_warn = [
        {"level": "warning", "code": "unused", "message": f"w{i}", "spans": [{"file_name": "a.rs", "line_start": i}]}
        for i in range(15)
    ] + [{"level": "error", "code": "E0308", "message": "mismatched types", "spans": [{"file_name": "b.rs", "line_start": 1}]}]
    kept_c, _ = cargo_mod._compact_diagnostics(diags_many_warn, max_warnings=5, max_errors=12)
    kept_r, _ = diag_mod.compact_diagnostics(diags_many_warn, max_warnings=5, max_errors=12)
    assert kept_c[0]["level"] == "error" and kept_r[0]["level"] == "error"

    abort_details = cargo_mod._extract_test_failure_details(
        "", stderr="thread 'large_pod' has overflowed its stack\nfatal runtime error: stack overflow, aborting\n",
        failed_target="test_regression_large_pod",
    )
    assert abort_details and abort_details[0]["kind"] == "runtime_abort"
    assert "overflowed its stack" in abort_details[0]["output"]






