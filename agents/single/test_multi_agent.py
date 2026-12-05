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


def test_plan_forbids_non_prod_units_and_qa_bypass_works_on_planned(monkeypatch, tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = _setup_fake_repo(tmp_path)
    tools, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        # 1. submit_repair_plan rejects tests/ targets when issue doesn't allow test changes
        sug_tools, _ = ma._make_handoff_tools("suggester", state, {"issue_contract": {}}, {})
        plan_tool = next(t for t in sug_tools if t.name == "submit_repair_plan")
        bad_plan = plan_tool.invoke({
            "selected_chain_id": "C1",
            "arbitration_rationale": "edit src and add fixture",
            "ordered_edits": [
                {"file": "src/lib.rs", "description": "fix bug"},
                {"file": "tests/fixtures/Cargo.lock", "description": "add fixture"},
            ],
        })
        assert "must NOT target tests/" in bad_plan

        # 2. normalize_units drops fixture-only units while keeping production units
        units = ma._repair_units.normalize_units({
            "ordered_edits": [
                {"file": "src/lib.rs", "description": "fix"},
                {"file": "tests/fixture.rs", "description": "fixture"},
            ],
            "repair_units": [
                {"unit_id": "prod", "description": "prod", "edit_indices": [0]},
                {"unit_id": "fixt", "description": "fixt", "edit_indices": [1], "depends_on": ["prod"]},
            ],
        }, [])
        assert [u["unit_id"] for u in units] == ["prod"]

        # 3. submit_qa_decision blocks REJECT without failed probe when paired_red_green + smoke passed
        ver_tools, _ = ma._make_handoff_tools("verifier", state, {
            "_last_det_qa": {
                "reproduction": "paired_red_green",
                "existing_test_smoke": [{"target": "lib", "status": "passed"}],
                "missing_contract_apis": [],
                "existing_test_failures": [],
            },
        }, {"probe_results": []})
        rej_err = ver_tools[0].invoke({
            "decision": "REJECT",
            "summary": "theoretical edge concern",
            "objections": ["might fail edge"],
        })
        assert "Run verifier_probe" in rej_err

        # 4. submit_for_qa succeeds directly even when recommended_targets exist (without blocking pre-QA handoff)
        state.originals[Path("src/lib.rs")] = (b"pub fn bug() -> i32 { 0 }\n", 0o644, 0)
        (state.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
        fix_tools, holder = ma._make_handoff_tools("fixer", state, {
            "reduced_tests": {"recommended_targets": ["test_cli"]},
        }, {})
        sqa = next(t for t in fix_tools if t.name == "submit_for_qa")
        res_qa = sqa.invoke({"summary": "fixed"})
        assert "Submitted to Patch QA" in res_qa and holder["done"]

        # 5. Planned path bypasses verifier when paired_red_green + smoke pass and no plan conflict
        prompts_mod = SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver")
        roles_seen = []

        def fake_run_role(role, *a, **kw):
            roles_seen.append(role)
            if role == "navigator":
                return {
                    "summary": "bug in lib",
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
                    "reproduction_status": "runtime_failure",
                    "needs_architecture_planning": True,
                }, "handoff"
            if role == "suggester":
                return {
                    "action": "plan",
                    "selected_chain_id": "C1",
                    "arbitration_rationale": "edit lib",
                    "ordered_edits": [{"file": "src/lib.rs", "symbol": "bug", "action": "modify", "description": "fix"}],
                    "forbidden_edits": ["Do not modify Cargo.lock or unrelated assertions."],
                }, "handoff"
            if role == "fixer":
                return {"action": "qa", "summary": "fixed"}, "handoff"
            raise AssertionError(f"unexpected role {role}")

        monkeypatch.setattr(ma, "_run_role_agent", fake_run_role)
        monkeypatch.setattr(ma, "_extract_selected_source_paths", lambda st: [Path("src/lib.rs")])
        monkeypatch.setattr(
            ma,
            "run_deterministic_qa_checks",
            lambda st, contract, **kw: {
                "ok": True,
                "reason": "",
                "selected": [Path("src/lib.rs")],
                "hygiene": {"patch": "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new\n", "doctest_shifts": []},
                "missing_contract_apis": [],
                "existing_test_failures": [],
                "added_inline_tests": [],
                "modified_inline_tests": [],
                "static_manifest_tests": [],
                "existing_test_smoke": [{"target": "lib", "status": "passed"}],
                "reproduction": "paired_red_green",
                "passed_on_original": False,
            },
        )
        patch = ma.run_graph_agent(
            repo, "Fix `bug`", "m", "k",
            tools=tools, state=state, client=SimpleNamespace(_calls_made=0, _max_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None, prompts_mod=prompts_mod,
        )
        assert "+++ b/src/lib.rs" in patch
        assert roles_seen == ["navigator", "fixer"]
    finally:
        state.close()


def test_horizontal_routing_granularity_and_scope_inventory(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. Slim extract_issue_contract returns only lexical anchors (no heuristic signal guessing)
    rg_contract = ma.extract_issue_contract("Adding --replace to a --multiline search in `src/search.rs` can expand `MatchSpec`")
    assert set(rg_contract.keys()) == {"requested_symbols", "referenced_files"}
    assert "MatchSpec" in rg_contract["requested_symbols"] and "src/search.rs" in rg_contract["referenced_files"]
    assert ma._infer_fallback_task_kind("Failing test assertion: expected 1, got 2 in tests") == "code"
    assert ma._infer_fallback_task_kind("Update existing unit tests for new format") == "test_update"

    # 2. Cross-binary sibling alignment routes single-root_candidate to planned + surfaces lib.rs/metadata
    bin_repo = tmp_path / "bin_repo"
    (bin_repo / "src" / "bin" / "upgrade").mkdir(parents=True)
    (bin_repo / "src" / "bin" / "set-version").mkdir(parents=True)
    (bin_repo / "Cargo.toml").write_text('[package]\nname = "bin_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (bin_repo / "src" / "metadata.rs").write_text("pub fn workspace_members() {}\n", encoding="utf-8")
    (bin_repo / "src" / "lib.rs").write_text("pub mod metadata;\npub use metadata::workspace_members;\n", encoding="utf-8")
    (bin_repo / "src" / "bin" / "upgrade" / "upgrade.rs").write_text("fn resolve_local() {}\n", encoding="utf-8")
    (bin_repo / "src" / "bin" / "set-version" / "main.rs").write_text("use crate::metadata::workspace_members;\nfn main() {}\n", encoding="utf-8")

    _, st_bin = tools_mod.make_tools(bin_repo, post_strip_check=False)
    try:
        bin_issue = "`cargo upgrade --manifest-path` fails; `cargo-set-version` should have the needed logic."
        bb_bin = {
            "issue_text": bin_issue,
            "issue_contract": ma.extract_issue_contract(bin_issue),
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [{"path": "src/bin/upgrade/upgrade.rs", "symbol": "resolve_local", "role": "root_candidate"}],
                }],
                "needs_architecture_planning": False,
            },
        }
        route_bin, bin_reasons = ma.route_after_navigation(bb_bin, st_bin)
        assert route_bin == "fast"
        assert any("cross-binary" in r for r in bin_reasons)
        assert bb_bin.get("scope_audit_mode") == "cross_binary"
        assert "workspace_members" in (bb_bin.get("horizontal_scope_text") or "")
    finally:
        st_bin.close()

    # 3. Crate-wide lifetime simplification routes single-root_candidate to planned + lists sibling traits
    lt_repo = tmp_path / "lt_repo"
    (lt_repo / "src").mkdir(parents=True)
    (lt_repo / "Cargo.toml").write_text('[package]\nname = "lt_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (lt_repo / "src" / "server.rs").write_text(
        "pub struct Server;\nimpl Server {\n    pub fn get<'a>(&'a self) -> &'a str { \"\" }\n}\n",
        encoding="utf-8",
    )
    (lt_repo / "src" / "loader.rs").write_text(
        "pub trait AssetLoader {\n    fn load<'a>(&'a self, buf: &'a str);\n}\n",
        encoding="utf-8",
    )
    (lt_repo / "src" / "lib.rs").write_text("pub mod server;\npub mod loader;\n", encoding="utf-8")

    _, st_lt = tools_mod.make_tools(lt_repo, post_strip_check=False)
    try:
        lt_issue = "Server lifetimes can probably be simplified. There are also other functions with unused `'a` lifetimes."
        bb_lt = {
            "issue_text": lt_issue,
            "issue_contract": ma.extract_issue_contract(lt_issue),
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [{"path": "src/server.rs", "symbol": "get", "role": "root_candidate"}],
                }],
                "needs_architecture_planning": False,
            },
        }
        route_lt, lt_reasons = ma.route_after_navigation(bb_lt, st_lt)
        assert route_lt == "fast"
        assert any("lifetime" in r for r in lt_reasons)
        assert bb_lt.get("scope_audit_mode") == "lifetime"
        assert "src/loader.rs" in (bb_lt.get("horizontal_scope_text") or "")
        assert "AssetLoader" in (bb_lt.get("horizontal_scope_text") or "")
    finally:
        st_lt.close()


def test_contract_extraction_wrapper_workaround_and_diff_conflict_checks(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. Lexical symbol/path extraction + Navigator new_public_apis check without leaking prose sentences from api_checklist
    c = ma.extract_issue_contract("Implement `lint/noConstantMinMax` and add `DateTime::round(&self)` method.")
    assert "noConstantMinMax" in c["requested_symbols"] and "DateTime::round" in c["requested_symbols"]
    assert set(c.keys()) == {"requested_symbols", "referenced_files"}
    missing = ma._check_missing_contract_apis(
        {"new_api_candidates": []},
        "diff --git a/src/lib.rs b/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n+pub fn ok() {}\n",
        SimpleNamespace(ckg=None),
        repair_plan={"api_checklist": ["No public signature changes", "compile_intermediates"]},
    )
    assert missing == ["compile_intermediates"]

    # 2. Wrapper workaround detection catches SectionWithSize when Section itself is unextended
    wrapper_diff = (
        "diff --git a/src/mod.rs b/src/mod.rs\n"
        "--- a/src/mod.rs\n+++ b/src/mod.rs\n@@ -10,3 +10,7 @@\n"
        "+struct SectionWithSize<'a> {\n+    section: Section<'a>,\n+    size: u64,\n+}\n"
    )
    assert ma._detect_wrapper_workarounds(wrapper_diff)
    inplace_diff = (
        "diff --git a/src/mod.rs b/src/mod.rs\n"
        "--- a/src/mod.rs\n+++ b/src/mod.rs\n@@ -10,3 +10,4 @@\n"
        " struct Section<'a> {\n     name: &'a str,\n+    size: u64,\n }\n"
    )
    assert not ma._detect_wrapper_workarounds(inplace_diff)

    # 3. Diff conflict risks flag large rewrite hunks and in-place `use` rewrites
    old_block = "\n".join(f"-old_line_{i}();" for i in range(26))
    new_block = "\n".join(f"+new_line_{i}();" for i in range(26))
    bloat_diff = (
        "diff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/src/lib.rs\n"
        f"@@ -1,3 +1,3 @@\n-use Timelike;\n+use {{DateTime, Timelike}};\n"
        f"@@ -10,26 +10,26 @@\n{old_block}\n{new_block}\n"
    )
    risks, warns = ma._detect_diff_conflict_risks(bloat_diff)
    assert any("large rewrite hunk" in r for r in risks)
    assert any("in-place `use` rewrite" in w for w in warns)

    # 4. Sibling-pattern detection finds untouched copy inside the same function
    orig_rs = (
        "fn export_type(kind: u8) {\n"
        "    match kind {\n"
        "        0 => {\n"
        '            writeln!(sdl, "{{").ok();\n'
        "        }\n"
        "        1 => {\n"
        '            writeln!(sdl, "{{").ok();\n'
        "        }\n"
        "        _ => {}\n"
        "    }\n"
        "}\n"
    )
    upd_rs = orig_rs.replace(
        "        1 => {\n"
        '            writeln!(sdl, "{{").ok();',
        "        1 => {\n"
        '            writeln!(sdl, " {{").ok();',
    )
    sibs = tools_mod.find_unmodified_sibling_patterns(orig_rs, upd_rs, "src/export.rs")
    assert len(sibs) == 1 and sibs[0]["line"] == 4 and sibs[0]["same_enclosing_fn"] is True


def test_plan_inline_test_rejection_companion_nudge_and_untouched_inline_smoke(tmp_path, monkeypatch):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = _setup_fake_repo(tmp_path)
    (repo / "src" / "round.rs").write_text("pub fn round_fn() {}\n", encoding="utf-8")
    (repo / "templates").mkdir()
    (repo / "templates" / "inst.sh.j2").write_text("echo hi\n", encoding="utf-8")
    (repo / "templates" / "inst.ps1.j2").write_text("Write-Host hi\n", encoding="utf-8")

    _, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        bb = {
            "issue_contract": {},
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [
                        {"path": "src/round.rs", "role": "root_candidate"},
                        {"path": "src/lib.rs", "role": "intermediate"},
                    ],
                }],
            },
        }
        act = {}
        sug_tools, holder = ma._make_handoff_tools("suggester", state, bb, act)
        submit = {t.name: t for t in sug_tools}["submit_repair_plan"]

        # 1. Rejects inline unit-test step inside production .rs file
        inline_err = submit.invoke({
            "selected_chain_id": "C1",
            "arbitration_rationale": "add api and inline tests",
            "ordered_edits": [
                {"file": "src/round.rs", "symbol": "round_fn", "action": "modify", "description": "fix"},
                {"file": "src/round.rs", "symbol": "duration rounding unit tests", "action": "add", "description": "add unit tests"},
            ],
        })
        assert "must NOT schedule inline #[cfg(test)]/unit-test edits" in inline_err

        # 2. Nudges once when Navigator's lib.rs companion or paired .ps1.j2 template is dropped
        nudge = submit.invoke({
            "selected_chain_id": "C1",
            "arbitration_rationale": "edit round and sh template",
            "ordered_edits": [
                {"file": "src/round.rs", "symbol": "round_fn", "action": "modify", "description": "fix"},
                {"file": "templates/inst.sh.j2", "symbol": "inst", "action": "modify", "description": "fix sh"},
            ],
        })
        assert "Companion File Notice" in nudge
        assert "src/lib.rs" in nudge and "templates/inst.ps1.j2" in nudge
        assert not holder["done"]

        # Explicit preserve clears the companion notice cleanly
        ok = submit.invoke({
            "selected_chain_id": "C1",
            "arbitration_rationale": "edit round and preserve others",
            "ordered_edits": [
                {"file": "src/round.rs", "symbol": "round_fn", "action": "modify", "description": "fix"},
                {"file": "templates/inst.sh.j2", "symbol": "inst", "action": "modify", "description": "fix sh"},
                {"file": "src/lib.rs", "symbol": "reexport", "action": "preserve", "description": "already exported"},
                {"file": "templates/inst.ps1.j2", "symbol": "inst", "action": "preserve", "description": "unrelated"},
            ],
        })
        assert "RepairPlan recorded" in ok and holder["done"]
        assert "dropped_nav_companions" not in bb

        # 3. Untouched inline #[cfg(test)] E0063 in smoke does not block _smoke_gate_report
        (state.root / "src" / "lib.rs").write_text(
            "pub struct Sec { pub a: u8 }\n#[cfg(test)]\nmod tests {\n    fn mk() -> super::Sec { super::Sec { a: 1 } }\n}\n",
            encoding="utf-8",
        )
        state.originals[Path("src/lib.rs")] = ((state.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (state.root / "src" / "lib.rs").write_text(
            "pub struct Sec { pub a: u8, pub size: u64 }\n#[cfg(test)]\nmod tests {\n    fn mk() -> super::Sec { super::Sec { a: 1 } }\n}\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(tools_mod.shutil, "which", lambda _cmd: "cargo")
        import subprocess
        monkeypatch.setattr(
            tools_mod.subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(
                a[0], 1, "",
                "error[E0063]: missing field `size` in initializer of `Sec`\n --> src/lib.rs:4:29\n",
            ),
        )
        smoke = state.run_existing_test_smoke([Path("src/lib.rs")])
        assert smoke and smoke[0]["classification"] == "untouched_inline_test"
        gate = ma._smoke_gate_report(state, smoke)
        assert not gate["blocking"]
        assert gate["warnings"]

        # 4. Verifier REJECT cannot reject solely on untouched mod tests E0063
        ver_tools, ver_holder = ma._make_handoff_tools(
            "verifier", state,
            {"_last_det_qa": {"existing_test_smoke": smoke, "post_strip_status": "passed"}},
            {"probe_results": [{"status": "untouched_inline_test"}]},
        )
        submit_qa = {t.name: t for t in ver_tools}["submit_qa_decision"]
        rej_inline = submit_qa.invoke({
            "decision": "REJECT",
            "summary": "Leaves #[cfg(test)] fixture uncompilable",
            "missing_requirements": ["Add size to mk Sec initializer in src/lib.rs:4."],
            "objections": ["In src/lib.rs:4 inside #[cfg(test)] mod tests, Sec initializer misses size."],
        })
        assert "do NOT reject solely for E0063/E0560" in rej_inline and not ver_holder["done"]
    finally:
        state.close()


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


def test_p0_nongit_schema_snapshot_restore(tmp_path, monkeypatch):
    import subprocess
    tools_mod = _load("tools")

    # P0: Non-git container checkout (rm -rf .git) restores dirtied test/schema assets from self._repo
    ng_repo = tmp_path / "nongit_schema"
    (ng_repo / "src").mkdir(parents=True)
    (ng_repo / "tests" / "schemas").mkdir(parents=True)
    (ng_repo / "Cargo.toml").write_text('[package]\nname = "ng"\nversion = "0.1.0"\n', encoding="utf-8")
    (ng_repo / "Cargo.lock").write_text("# orig lock\n", encoding="utf-8")
    (ng_repo / "src" / "lib.rs").write_text("pub fn v() -> i32 { 1 }\n", encoding="utf-8")
    (ng_repo / "tests" / "federation.rs").write_text("#[test] fn fed() {}\n", encoding="utf-8")
    (ng_repo / "tests" / "schemas" / "fed.graphql").write_text("clean\n", encoding="utf-8")
    _, ngs = tools_mod.make_tools(ng_repo, post_strip_check=False, require_reproduction=False)
    try:
        assert not ngs._is_git
        ngs.originals[Path("src/lib.rs")] = ((ngs.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (ngs.root / "src" / "lib.rs").write_text("pub fn v() -> i32 { 2 }\n", encoding="utf-8")
        ngs._overlaid_lockfiles.add("Cargo.lock")
        (ngs.root / "Cargo.lock").write_text("# cached lock\n", encoding="utf-8")
        real_run = subprocess.run

        def fake_ng_test(cmd, cwd=None, **kwargs):
            if not cmd or cmd[0] != "cargo":
                return real_run(cmd, cwd=cwd, **kwargs)
            root_d = Path(cwd)
            schema = root_d / "tests" / "schemas" / "fed.graphql"
            extra_snap = root_d / "tests" / "schemas" / "extra.snap.new"
            if schema.read_text(encoding="utf-8") != "clean\n":
                return subprocess.CompletedProcess(cmd, 101, stdout="test fed ... FAILED\ntest result: FAILED. 0 passed; 1 failed\n", stderr="")
            is_patched = "{ 2 }" in (root_d / "src" / "lib.rs").read_text(encoding="utf-8")
            schema.write_text("dirty\n", encoding="utf-8")
            extra_snap.write_text("temp\n", encoding="utf-8")
            if is_patched:
                return subprocess.CompletedProcess(cmd, 101, stdout="test fed ... FAILED\ntest result: FAILED. 0 passed; 1 failed\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="test fed ... ok\ntest result: ok. 1 passed; 0 failed\n", stderr="")

        monkeypatch.setattr(tools_mod.shutil, "which", lambda c: c)
        monkeypatch.setattr(tools_mod.subprocess, "run", fake_ng_test)
        smoke = ngs.run_existing_test_smoke([Path("src/lib.rs")])
        assert smoke and smoke[0]["status"] == "failed"
        assert smoke[0]["baseline_status"] == "passed"
        assert smoke[0]["classification"] == "code"
        assert (ngs.root / "tests" / "schemas" / "fed.graphql").read_text(encoding="utf-8") == "clean\n"
        assert not (ngs.root / "tests" / "schemas" / "extra.snap.new").exists()
        assert (ngs.root / "Cargo.lock").read_text(encoding="utf-8") == "# cached lock\n"
    finally:
        ngs.close()


def test_p1_rpitit_trait_unit_split_and_e0491_counterevidence(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")

    # P1: Multi-file incomplete lifetime patches remain blocked; multiple [suspect] traits must use separate units;
    # E0491 compiler counterevidence exempts only the failing trait unit & allows dropping that trait.
    lt_repo = tmp_path / "multi_rpitit"
    (lt_repo / "src").mkdir(parents=True)
    (lt_repo / "Cargo.toml").write_text('[package]\nname = "mr"\nversion = "0.1.0"\n', encoding="utf-8")
    (lt_repo / "src" / "lib.rs").write_text("pub mod loader;\npub mod process;\npub mod server;\npub mod transformer;\n", encoding="utf-8")
    (lt_repo / "src" / "loader.rs").write_text(
        "pub trait AssetLoader { fn load<'a>(&'a self, ctx: &'a mut Ctx) -> impl Future<Output = ()>; }\n",
        encoding="utf-8",
    )
    (lt_repo / "src" / "process.rs").write_text(
        "pub trait Process { fn process<'a>(&'a self, ctx: &'a mut Ctx) -> impl Future<Output = ()>; }\n",
        encoding="utf-8",
    )
    (lt_repo / "src" / "transformer.rs").write_text("pub trait Transformer { fn xform<'a>(&'a self); }\n", encoding="utf-8")
    (lt_repo / "src" / "server.rs").write_text("pub struct S;\nimpl S { pub fn get<'a>(&'a self) {} }\n", encoding="utf-8")
    inv_txt = ckg_mod.RustCodeGraph(lt_repo).summarize_horizontal_scope(["src/server.rs"], mode="lifetime", max_chars=2400)
    t_mr, st_mr = tools_mod.make_tools(lt_repo, post_strip_check=False, require_reproduction=False)
    try:
        bb_mr = {"scope_audit_mode": "lifetime", "horizontal_scope_text": inv_txt, "issue_contract": {}}
        act_mr = {"files_read": ["src/loader.rs", "src/process.rs", "src/transformer.rs", "src/server.rs"]}
        sug_t, sug_h = ma._make_handoff_tools("suggester", st_mr, bb_mr, act_mr)
        sub_p = {t.name: t for t in sug_t}["submit_repair_plan"]
        bundled_plan = {
            "selected_chain_id": "C1",
            "arbitration_rationale": "Bundle both traits",
            "ordered_edits": [
                {"file": "src/loader.rs", "description": "elide loader"},
                {"file": "src/process.rs", "description": "elide process"},
            ],
            "repair_units": [
                {"unit_id": "u_all", "description": "both", "edit_indices": [0, 1], "depends_on": []},
            ],
        }
        bundled_res = sub_p.invoke(bundled_plan)
        assert "bundle multiple [suspect] RPITIT pub trait files" in bundled_res and not sug_h["done"]

        st_mr.originals[Path("src/server.rs")] = ((st_mr.root / "src" / "server.rs").read_bytes(), 0o644, 0)
        (st_mr.root / "src" / "server.rs").write_text("pub struct S;\nimpl S { pub fn get(&self) {} }\n", encoding="utf-8")
        st_mr.originals[Path("src/transformer.rs")] = ((st_mr.root / "src" / "transformer.rs").read_bytes(), 0o644, 0)
        (st_mr.root / "src" / "transformer.rs").write_text("pub trait Transformer { fn xform(&self); }\n", encoding="utf-8")

        ver_t2, ver_h2 = ma._make_handoff_tools(
            "verifier", st_mr, {**bb_mr, "_last_det_qa": {"reproduction": "unverified"}},
            {"files_read": ["src/loader.rs", "src/process.rs"], "probe_results": []},
        )
        ver_multi_ok = {t.name: t for t in ver_t2}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "2 files"})
        assert "QA decision recorded: APPROVE" in ver_multi_ok and ver_h2["done"]

        split_plan_after_e0491 = {
            "selected_chain_id": "C1",
            "arbitration_rationale": "Drop process.rs after E0491, keep loader.rs and transformer.rs",
            "ordered_edits": [
                {"file": "src/loader.rs", "description": "elide loader"},
                {"file": "src/transformer.rs", "description": "elide transformer"},
            ],
            "repair_units": [
                {"unit_id": "u_loader", "description": "loader", "edit_indices": [0], "depends_on": []},
                {"unit_id": "u_xform", "description": "xform", "edit_indices": [1], "depends_on": []},
            ],
        }
        assert "RepairPlan recorded" in sub_p.invoke(split_plan_after_e0491) and sug_h["done"]

        st_mr.originals[Path("src/loader.rs")] = ((st_mr.root / "src" / "loader.rs").read_bytes(), 0o644, 0)
        (st_mr.root / "src" / "loader.rs").write_text(
            "pub trait AssetLoader { fn load(&self, ctx: &mut Ctx) -> impl Future<Output = ()>; }\n",
            encoding="utf-8",
        )
        ver_ok = {t.name: t for t in ver_t2}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "complete"})
        assert "QA decision recorded: APPROVE" in ver_ok and ver_h2["done"]
    finally:
        st_mr.close()


def test_p2_det_qa_decouples_compile_and_red_retries(tmp_path, monkeypatch):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # P2: Post-strip compile failure does not consume runtime_red or max_qa_rounds retry budget
    p2_dir = tmp_path / "p2"
    p2_dir.mkdir()
    repo2 = _setup_fake_repo(p2_dir)
    tools2, state2 = tools_mod.make_tools(repo2, post_strip_check=False, require_reproduction=False)
    try:
        state2.originals[Path("src/lib.rs")] = ((state2.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (state2.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
        prompts_mod = SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver")
        det_calls = 0

        def fake_run_role2(role, *a, **kw):
            if role == "navigator":
                return {
                    "summary": "bug in lib",
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
                    "reproduction_status": "not_reproduced",
                    "needs_architecture_planning": False,
                }, "handoff"
            if role == "fixer":
                return {"action": "qa", "summary": "fixed"}, "handoff"
            if role == "verifier":
                return {"decision": "APPROVE", "summary": "ok"}, "handoff"
            raise AssertionError(f"unexpected role {role}")

        def fake_det_qa(st, contract, **kw):
            nonlocal det_calls
            det_calls += 1
            if det_calls == 1:
                return {"ok": False, "reason": "Post-strip check failed: E0308"}
            if det_calls == 2:
                return {
                    "ok": False,
                    "reason": "Compiled temporary regression test(s) still FAILING (Red): Cargo.toml::t",
                    "runtime_red_targets": ["Cargo.toml::t"],
                }
            return {
                "ok": True,
                "reason": "",
                "selected": [Path("src/lib.rs")],
                "hygiene": {"patch": "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new\n", "doctest_shifts": []},
                "missing_contract_apis": [],
                "existing_test_failures": [],
                "added_inline_tests": [],
                "modified_inline_tests": [],
                "static_manifest_tests": [],
                "existing_test_smoke": [{"target": "lib", "status": "passed"}],
                "reproduction": "unverified",
                "passed_on_original": False,
            }

        monkeypatch.setattr(ma, "_run_role_agent", fake_run_role2)
        monkeypatch.setattr(ma, "_extract_selected_source_paths", lambda st: [Path("src/lib.rs")])
        monkeypatch.setattr(state2, "verified", lambda: det_calls >= 3)
        monkeypatch.setattr(ma, "run_deterministic_qa_checks", fake_det_qa)
        patch2 = ma.run_graph_agent(
            repo2, "Fix `bug`", "m", "k",
            tools=tools2, state=state2, client=SimpleNamespace(_calls_made=0, _max_calls=120),
            trace=None, max_api_calls=120, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None, prompts_mod=prompts_mod,
        )
        assert "+++ b/src/lib.rs" in patch2 and det_calls == 3
    finally:
        state2.close()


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


def test_post_strip_inline_brace_in_string_and_json_diagnostics(tmp_path, monkeypatch):
    import json
    import subprocess

    tools_mod = _load("tools")
    src = (
        "pub struct S { pub a: u8 }\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    fn mk() {\n"
        '        let _ = "}{";\n'
        "        let _ = super::S { a: 1 };\n"
        "    }\n"
        "}\n"
    )
    assert tools_mod.inline_test_line_ranges(src) == [(2, 8)]

    repo = tmp_path / "json_post_strip"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "json_post_strip"\nversion = "0.1.0"\n', encoding="utf-8")
    lib_rel = Path("src/lib.rs")
    (repo / lib_rel).write_text(src, encoding="utf-8")
    _, st = tools_mod.make_tools(repo, post_strip_check=True, require_reproduction=False)
    try:
        st.originals[lib_rel] = (src.encode("utf-8"), 0o644, 0)
        (st.root / lib_rel).write_text(src.replace("pub a: u8", "pub a: u8, pub b: u8", 1), encoding="utf-8")
        diag_json = json.dumps({
            "reason": "compiler-message",
            "message": {
                "level": "error",
                "code": {"code": "E0063"},
                "message": "missing field `b` in initializer of `S`",
                "spans": [{"file_name": "src/lib.rs", "line_start": 6, "is_primary": True}],
            },
        })
        trailing_warnings = ("warning: unused item in crate\n" * 250) + "error: could not compile `json_post_strip` (lib test)\n"
        monkeypatch.setattr(tools_mod.shutil, "which", lambda name: "/usr/bin/cargo" if name == "cargo" else None)
        monkeypatch.setattr(
            tools_mod.subprocess,
            "run",
            lambda cmd, **kw: (
                subprocess.CompletedProcess(cmd, 101, stdout=diag_json + "\n", stderr=trailing_warnings)
                if "--tests" in cmd and "pub b: u8" in (Path(kw["cwd"]) / lib_rel).read_text(encoding="utf-8")
                else subprocess.CompletedProcess(cmd, 0, stdout="", stderr="Finished `dev` target\n")
            ),
        )
        res = st.run_post_strip_check([lib_rel])
        assert res["status"] == "passed"
        assert any("Production targets passed under post-strip check" in w for w in res["warnings"])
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


def test_codeless_impl_mismatch_cargo_test_guidance_and_cargo_toml_scope_gap(tmp_path, monkeypatch):
    import subprocess as sp_mod

    orig_sp_run = sp_mod.run
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. Codeless "`impl` item signature doesn't match `trait` item signature" in untouched #[cfg(test)]
    t1_dir = tmp_path / "t1"
    t1_dir.mkdir()
    repo = _setup_fake_repo(t1_dir)
    (repo / "src" / "lib.rs").write_text(
        "pub struct Sec { pub a: u8 }\n"
        "pub trait Loader { fn load(&self); }\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    struct L;\n"
        "    impl super::Loader for L {\n"
        "        fn load(&self) {}\n"
        "    }\n"
        "    fn mk() -> super::Sec { super::Sec { a: 1 } }\n"
        "}\n",
        encoding="utf-8",
    )
    t_list, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        state.originals[Path("src/lib.rs")] = ((state.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (state.root / "src" / "lib.rs").write_text(
            "pub struct Sec { pub a: u8, pub size: u64 }\n"
            "pub trait Loader { fn load(&self, n: usize); }\n"
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    struct L;\n"
            "    impl super::Loader for L {\n"
            "        fn load(&self) {}\n"
            "    }\n"
            "    fn mk() -> super::Sec { super::Sec { a: 1 } }\n"
            "}\n",
            encoding="utf-8",
        )
        impl_sig_msg = "`impl` item signature doesn't match `trait` item signature"
        diag_untouched = {
            "level": "error",
            "code": "",
            "message": impl_sig_msg,
            "spans": [{"file_name": "src/lib.rs", "line_start": 7, "is_primary": True}],
        }
        diag_summary = {"level": "error", "code": "", "message": "aborting due to 1 previous error", "spans": []}
        assert state.is_untouched_test_only_diagnostics([diag_untouched, diag_summary])
        # Negative controls: summary-only, codeless lifetime error, or production-line trait-impl mismatch must fail
        assert not state.is_untouched_test_only_diagnostics([diag_summary])
        assert not state.is_untouched_test_only_diagnostics([{
            "level": "error", "code": "", "message": "lifetime may not live long enough",
            "spans": [{"file_name": "src/lib.rs", "line_start": 7, "is_primary": True}],
        }])
        assert not state.is_untouched_test_only_diagnostics([{
            "level": "error", "code": "", "message": impl_sig_msg,
            "spans": [{"file_name": "src/lib.rs", "line_start": 2, "is_primary": True}],
        }])

        raw_rustc_ok = (
            f"error: {impl_sig_msg}\n"
            "   --> src/lib.rs:7:9\n"
            "\nerror: could not compile `demo` (lib test) due to 1 previous error\n"
        )
        assert tools_mod._compile_errors_only_in_untouched_inline_tests(state.root, raw_rustc_ok, state.originals)
        assert not tools_mod._compile_errors_only_in_untouched_inline_tests(
            state.root, "error: lifetime may not live long enough\n   --> src/lib.rs:7:9\n", state.originals
        )
        assert not tools_mod._compile_errors_only_in_untouched_inline_tests(
            state.root, f"error: {impl_sig_msg}\n   --> src/lib.rs:2:9\n", state.originals
        )

        monkeypatch.setattr(tools_mod.shutil, "which", lambda _cmd: "cargo")
        monkeypatch.setattr(
            tools_mod.subprocess,
            "run",
            lambda *a, **k: sp_mod.CompletedProcess(a[0], 101, "", raw_rustc_ok),
        )
        smoke = state.run_existing_test_smoke([Path("src/lib.rs")])
        assert smoke and smoke[0]["classification"] == "untouched_inline_test"
        assert not ma._smoke_gate_report(state, smoke)["blocking"]

        # 2. cargo_test checks production targets when compile fails only in untouched #[cfg(test)]
        cargo_test_tool = next(t for t in t_list if t.name == "cargo_test")
        e0063_msg = json.dumps({
            "reason": "compiler-message",
            "message": {
                "level": "error",
                "code": {"code": "E0063"},
                "message": "missing field `size` in initializer of `Sec`",
                "spans": [{"file_name": "src/lib.rs", "line_start": 9, "is_primary": True}],
                "children": [],
            },
        })
        summary_msg = json.dumps({
            "reason": "compiler-message",
            "message": {"level": "error", "code": None, "message": "aborting due to 1 previous error", "spans": [], "children": []},
        })
        prod_cmds = []
        prod_rc = {"val": 0}

        def fake_sp_run(cmd, *a, **k):
            if len(cmd) >= 2 and cmd[0] == "cargo" and cmd[1] == "test":
                return sp_mod.CompletedProcess(cmd, 101, e0063_msg + "\n" + summary_msg + "\n", "could not compile `demo`")
            if len(cmd) >= 2 and cmd[0] == "cargo" and cmd[1] == "check":
                prod_cmds.append(list(cmd))
                return sp_mod.CompletedProcess(cmd, prod_rc["val"], "", "")
            return orig_sp_run(cmd, *a, **k)

        monkeypatch.setattr(sp_mod, "run", fake_sp_run)
        out_ok = json.loads(cargo_test_tool.invoke({"package": "demo", "tests": True, "test_filter": "mk_test"}))
        assert len(prod_cmds) == 1
        assert "--tests" not in prod_cmds[0] and "--no-fail-fast" not in prod_cmds[0] and "mk_test" not in prod_cmds[0]
        assert "--package=demo" in prod_cmds[0]
        assert out_ok["status"] == "failed"
        assert out_ok.get("production_compile_ok") is True
        assert out_ok.get("untouched_test_only_errors") is True
        assert "Do NOT roll back valid production" in out_ok.get("untouched_test_guidance", "")

        prod_rc["val"] = 1
        out_fail = json.loads(cargo_test_tool.invoke({"tests": True}))
        assert "production_compile_ok" not in out_fail
    finally:
        monkeypatch.setattr(sp_mod, "run", orig_sp_run)
        state.close()

    # 3. Verifier REJECT naming Cargo.toml::__test_regression_git does not escalate Cargo.toml as out-of-plan
    t2_dir = tmp_path / "t2"
    t2_dir.mkdir()
    repo2 = _setup_fake_repo(t2_dir)
    t_list2, st2 = tools_mod.make_tools(repo2, post_strip_check=False, require_reproduction=False)
    try:
        prompts_mod = SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver")
        role_calls = []
        fix_phase = 0
        ver_phase = 0

        def fake_run_role(role, *a, **kw):
            nonlocal fix_phase, ver_phase
            role_calls.append(role)
            if role == "navigator":
                return {
                    "summary": "bug in lib",
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
                    "reproduction_status": "not_reproduced",
                    "needs_architecture_planning": True,
                }, "handoff"
            if role == "suggester":
                return {
                    "action": "plan",
                    "selected_chain_id": "C1",
                    "arbitration_rationale": "edit lib",
                    "ordered_edits": [{"file": "src/lib.rs", "symbol": "bug", "action": "modify", "description": "edit lib"}],
                    "repair_units": [{"unit_id": "u_lib", "description": "lib", "edit_indices": [0], "depends_on": []}],
                }, "handoff"
            if role == "fixer":
                fix_phase += 1
                if fix_phase == 1:
                    st2.originals[Path("src/lib.rs")] = ((st2.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
                    (st2.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
                    return {"action": "qa", "summary": "first try"}, "handoff"
                (st2.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 2 }\n", encoding="utf-8")
                return {"action": "qa", "summary": "addressed verifier"}, "handoff"
            if role == "verifier":
                ver_phase += 1
                if ver_phase == 1:
                    return {
                        "decision": "REJECT",
                        "summary": "Check Cargo.toml::__test_regression_git coverage",
                        "missing_requirements": ["Run Cargo.toml::__test_regression_git regression"],
                    }, "handoff"
                return {"decision": "APPROVE", "summary": "verified"}, "handoff"
            raise AssertionError(f"unexpected role {role}")

        monkeypatch.setattr(ma, "_run_role_agent", fake_run_role)
        monkeypatch.setattr(st2, "verified", lambda: True)
        monkeypatch.setattr(
            ma,
            "run_deterministic_qa_checks",
            lambda st_arg, contract, **kw: {
                "ok": True, "reason": "", "selected": list(st_arg.changed_paths()),
                "hygiene": {"patch": st_arg.build_patch(list(st_arg.changed_paths())), "doctest_shifts": []},
                "missing_contract_apis": [], "existing_test_failures": [],
                "added_inline_tests": [], "modified_inline_tests": [],
                "static_manifest_tests": [], "existing_test_smoke": [],
                "reproduction": "unverified", "passed_on_original": False,
            },
        )
        patch2 = ma.run_graph_agent(
            repo2, "Fix `bug`", "m", "k",
            tools=t_list2, state=st2, client=SimpleNamespace(_calls_made=0, _max_calls=40),
            trace=None, max_api_calls=40, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None, prompts_mod=prompts_mod,
        )
        assert "pub fn bug() -> i32 { 2 }" in patch2
        assert role_calls == ["navigator", "fixer", "verifier", "fixer", "verifier"]
    finally:
        st2.close()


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


def test_len_without_is_empty_and_qa_repair_unit_missing_file(tmp_path):
    """Verify pub fn len without companion is_empty is flagged and QA-missing unit files block unit_complete."""
    ma = _load("multi_agent")
    (tmp_path / "src").mkdir(parents=True)
    (tmp_path / "src" / "broadcast.rs").write_text(
        "impl<T> Sender<T> {\n    pub fn len(&self) -> usize { 0 }\n}\n"
        "impl<T> Receiver<T> {\n    pub fn is_empty(&self) -> bool { true }\n}\n",
        encoding="utf-8",
    )
    patch_missing = (
        "diff --git a/src/broadcast.rs b/src/broadcast.rs\n"
        "--- a/src/broadcast.rs\n+++ b/src/broadcast.rs\n@@ -1,2 +1,3 @@\n"
        "+    pub fn len(&self) -> usize { 0 }\n"
    )
    state = SimpleNamespace(root=tmp_path, ckg=None)
    missing = ma._check_missing_contract_apis({"new_api_candidates": ["len"]}, patch_missing, state)
    assert any("Sender::is_empty" in m for m in missing)

    patch_with_empty = patch_missing + "+    pub fn is_empty(&self) -> bool { true }\n"
    assert ma._check_missing_contract_apis({"new_api_candidates": ["len"]}, patch_with_empty, state) == []

    # QA-rejected missing file in the active unit must not be satisfied by an already-edited sibling file
    coord = SimpleNamespace(
        active="u1",
        units=[{"unit_id": "u1"}, {"unit_id": "u2"}],
        _unit=lambda uid: {"paths": ["src/server.rs", "src/loader.rs"], "touched": set()},
    )
    fix_state = SimpleNamespace(
        changed_paths=lambda: [Path("src/server.rs")],
        _substantive_changed_paths=lambda: [Path("src/server.rs")],
        regression_tests=set(),
        in_module_regressions=set(),
        build_patch=lambda paths=None: "",
    )
    bb = {
        "issue_contract": {},
        "_qa_repair_pending": True,
        "_last_qa_payload": {"missing_requirements": ["Update src/loader.rs lifetime"]},
    }
    fix_tools, fix_holder = ma._make_handoff_tools(
        "fixer", fix_state, bb, {"unit_coordinator": coord}, allow_escalate=False,
    )
    comp = next(t for t in fix_tools if t.name == "complete_repair_unit")
    msg = comp.invoke({"summary": "done"})
    assert "no substantive production source edits" in msg and not fix_holder["done"]


def test_in_stage_tool_truncation_and_paired_methods(tmp_path):
    """Verify old ToolMessages are truncated in-stage and paired _le/_be methods are flagged."""
    ma = _load("multi_agent")
    (tmp_path / "src").mkdir(parents=True)
    (tmp_path / "src" / "buf.rs").write_text(
        "pub trait Buf {\n    fn get_int(&mut self, n: usize) -> i64 {\n        0\n    }\n    fn get_int_le(&mut self, n: usize) -> i64 {\n        0\n    }\n}\n",
        encoding="utf-8",
    )
    patch_one = (
        "diff --git a/src/buf.rs b/src/buf.rs\n--- a/src/buf.rs\n+++ b/src/buf.rs\n"
        "@@ -2,3 +2,3 @@ pub trait Buf {\n     fn get_int(&mut self, n: usize) -> i64 {\n-        0\n+        1\n     }\n"
    )
    st = SimpleNamespace(root=tmp_path)
    hits = ma._detect_untouched_paired_methods(patch_one, st)
    assert len(hits) == 1 and "get_int_le" in hits[0]
    patch_both = patch_one + "@@ -5,3 +5,3 @@ pub trait Buf {\n-        0\n+        2\n"
    assert ma._detect_untouched_paired_methods(patch_both, st) == []

    # Guarded LLM compresses old ToolMessage > 900 chars while keeping recent 6 intact
    captured = {}

    class _Bound:
        def __call__(self, msgs, **kw):
            captured["msgs"] = msgs
            return "ok"

    class _FakeLLM:
        def bind_tools(self, *a, **kw):
            return _Bound()

    guarded = ma._make_guarded_llm(
        lambda **kw: _FakeLLM(), "m", "k", None,
        SimpleNamespace(_calls_made=0, _max_calls=50),
        lambda m: m, "fixer", 0, 20, 2,
    )
    msgs = [{"role": "user", "content": "hi"}] + [
        {"role": "tool", "content": ("x" * 1200) if i == 0 else f"msg{i}"}
        for i in range(9)
    ]
    guarded.bind_tools([]).invoke(msgs)
    assert "[truncated " in captured["msgs"][1]["content"] and len(captured["msgs"][1]["content"]) < 800
    assert captured["msgs"][-1]["content"] == "msg8"


def test_horizontal_trait_scope_injection_and_bundle_nudge(tmp_path, monkeypatch):
    """Verify horizontal pub-trait/impl scope surfaces in Navigator, bundle gate, and Fixer."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")

    repo = tmp_path / "trait_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "asset_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "pub mod server;\npub mod loader;\npub mod consumer;\n", encoding="utf-8",
    )
    (repo / "src" / "server.rs").write_text(
        "pub struct AssetServer;\nimpl AssetServer {\n    pub fn get_source<'a>(&'a self) -> &'a str { \"\" }\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "loader.rs").write_text(
        "pub trait AssetLoader: Send + Sync + 'static {\n    fn load<'a, 'b>(&'a self, path: &'b str) -> &'a str;\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "consumer.rs").write_text(
        "use crate::loader::AssetLoader;\npub struct ImgLoader;\n"
        "impl AssetLoader for ImgLoader {\n    fn load<'a, 'b>(&'a self, path: &'b str) -> &'a str { path }\n}\n",
        encoding="utf-8",
    )

    t_list, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        state.ckg = ckg_mod.RustCodeGraph(repo)
        issue = "AssetServer lifetimes can probably be simplified; there are other functions with unused 'a lifetimes"
        h_scope = ma._collect_horizontal_trait_scope(state.ckg, ["src/server.rs"], issue, max_chars=1200)
        assert h_scope["active"] is True
        assert "AssetLoader" in h_scope["trait_names"]
        assert "src/loader.rs" in h_scope["trait_files"]
        assert "src/consumer.rs" in h_scope["impl_files"]
        assert "impl AssetLoader for ImgLoader" in h_scope["impl_summary"]

        bb = {"issue_text": issue, "issue_contract": ma.extract_issue_contract(issue)}
        act = {"calls_remaining_in_stage": 5, "files_read": ["src/server.rs"]}
        nav_tools, nav_holder = ma._make_handoff_tools("navigator", state, bb, act)
        sub_nav = next(t for t in nav_tools if t.name == "submit_localization_bundle")
        narrow_bundle = {
            "summary": "AssetServer lifetimes",
            "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/server.rs", "symbol": "get_source", "role": "root_candidate"}]}],
        }
        nudge = sub_nav.invoke(narrow_bundle)
        assert "Horizontal Scope Notice" in nudge
        assert "src/loader.rs" in nudge and "src/consumer.rs" in nudge and not nav_holder["done"]
        ok_msg = sub_nav.invoke(narrow_bundle)
        assert "LocalizationBundle recorded" in ok_msg and nav_holder["done"]

        bb["localization"] = nav_holder["payload"]
        _route, reasons = ma.route_after_navigation(bb, state)
        assert bb.get("scope_audit_mode") == "lifetime"
        assert "src/loader.rs" in bb.get("horizontal_scope_text", "")
        assert "src/consumer.rs" in bb.get("horizontal_scope_text", "")
        assert any("lifetime/trait" in r for r in reasons)

        # _exec_fixer_step forwards Horizontal Scope Inventory even without Suggester
        ctx = ma._init_orchestration_ctx(
            repo, issue, "m", "k", None,
            tools=t_list, state=state, client=SimpleNamespace(_calls_made=0, _max_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver"),
            role_callback_cls=None,
        )
        ctx.blackboard.update(bb)
        ctx.candidate_policy = ma._repair_candidates.CandidatePolicy(ctx.blackboard, state, None)
        ctx.unit_coordinator = ma._repair_units.RepairUnitCoordinator(state, ctx.tools_by_name, ctx.blackboard)
        seen_fix_prompts = []
        monkeypatch.setattr(ma, "_run_scheduled_fixer", lambda sp, up, *a, **kw: (seen_fix_prompts.append(up) or {"action": "qa", "summary": "ok"}, "handoff"))
        ma._exec_fixer_step(ctx, attempt=1)
        assert "Horizontal Scope Inventory (trait + workspace impls):" in seen_fix_prompts[0]
        assert "src/loader.rs" in seen_fix_prompts[0]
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
    assert "(huge_fn) [SLICED]" in txt
    assert "(impl Big) [SLICED]" in txt
    assert "(helper_fn) [SLICED]" in txt
    assert stats["verbatim_roots"] == 1
    assert ("src/lib.rs", 2, 82) in stats["verbatim_ranges"]
    assert all(r[1] == 2 for r in stats["verbatim_ranges"])

    # Tight max_chars gracefully degrades verbatim root fn to skeleton slice without char truncation
    txt_tight, stats_tight = slicer.build_sliced_snippet_context(
        repo, [{"chain_id": "C1", "nodes": [{"path": "src/lib.rs", "symbol": "target_fn", "line_start": 2, "role": "root_candidate"}]}],
        ckg=ckg, max_chars=1400,
    )
    assert "(target_fn) [SLICED]" in txt_tight and "... [truncated]" not in txt_tight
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


def test_tightened_qa_bypass_verifier_probe_gate_and_rewrite_nudge(tmp_path, monkeypatch):
    """Verify clean_det_qa_bypass gating, probe requirement for Verifier REJECT, and 20-line rewrite nudge."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = _setup_fake_repo(tmp_path)
    t_list, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        # 1. submit_qa_decision blocks REJECT without failed probe even when smoke_passed == 0 and reproduction == unverified
        ver_tools, _ = ma._make_handoff_tools("verifier", state, {
            "_last_det_qa": {
                "ok": True,
                "reproduction": "unverified",
                "existing_test_smoke": [],
                "missing_contract_apis": [],
                "existing_test_failures": [],
            },
        }, {"probe_results": []})
        sub_ver = {t.name: t for t in ver_tools}["submit_qa_decision"]
        rej_no_probe = sub_ver.invoke({"decision": "REJECT", "summary": "guess", "objections": ["might fail concurrency"]})
        assert "Run verifier_probe" in rej_no_probe

        # Allows REJECT when a failed probe exists
        ver_tools_p, ver_h_p = ma._make_handoff_tools("verifier", state, {
            "_last_det_qa": {"ok": True, "reproduction": "unverified", "existing_test_smoke": [], "missing_contract_apis": [], "existing_test_failures": []},
        }, {"probe_results": [{"status": "failed", "tests_failed": 1}]})
        rej_with_probe = {t.name: t for t in ver_tools_p}["submit_qa_decision"].invoke({
            "decision": "REJECT", "summary": "failed", "objections": ["probe failed"],
        })
        assert "QA decision recorded: REJECT" in rej_with_probe and ver_h_p["done"]

        # Allows REJECT without probe when scope_audit_mode cites an untouched .rs file
        ver_tools_s, ver_h_s = ma._make_handoff_tools("verifier", state, {
            "scope_audit_mode": "lifetime",
            "_last_det_qa": {"ok": True, "reproduction": "unverified", "existing_test_smoke": [], "missing_contract_apis": [], "existing_test_failures": []},
        }, {"probe_results": []})
        rej_scope = {t.name: t for t in ver_tools_s}["submit_qa_decision"].invoke({
            "decision": "REJECT", "summary": "missing trait", "missing_requirements": ["Update src/loader.rs trait signature"],
        })
        assert "QA decision recorded: REJECT" in rej_scope and ver_h_s["done"]

        # 2. _detect_diff_conflict_risks triggers at 20 lines bilateral rewrite
        old_20 = "\n".join(f"-old_{i}();" for i in range(20))
        new_20 = "\n".join(f"+new_{i}();" for i in range(20))
        diff_20 = f"diff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,20 +1,20 @@\n{old_20}\n{new_20}\n"
        risks_20, _ = ma._detect_diff_conflict_risks(diff_20)
        assert any("large rewrite hunk (-20/+20" in r for r in risks_20)

        # 3. unverified + smoke_passed > 0 does NOT bypass Verifier
        prompts_mod = SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver")
        roles_seen = []

        def fake_role(role, *a, **kw):
            roles_seen.append(role)
            if role == "navigator":
                return {"summary": "s", "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/lib.rs", "role": "root_candidate"}]}]}, "handoff"
            if role == "fixer":
                return {"action": "qa", "summary": "done"}, "handoff"
            if role == "verifier":
                return {"decision": "APPROVE", "summary": "verified"}, "handoff"
            raise AssertionError(role)

        monkeypatch.setattr(ma, "_run_role_agent", fake_role)
        monkeypatch.setattr(ma, "_extract_selected_source_paths", lambda st: [Path("src/lib.rs")])
        monkeypatch.setattr(
            ma, "run_deterministic_qa_checks",
            lambda st, contract, **kw: {
                "ok": True, "reason": "", "selected": [Path("src/lib.rs")],
                "hygiene": {"patch": "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-a\n+b\n", "doctest_shifts": []},
                "missing_contract_apis": [], "existing_test_failures": [],
                "added_inline_tests": [], "modified_inline_tests": [],
                "static_manifest_tests": [], "existing_test_smoke": [{"target": "lib", "status": "passed"}],
                "reproduction": "unverified", "passed_on_original": False,
            },
        )
        ma.run_graph_agent(
            repo, "Fix `bug`", "m", "k",
            tools=t_list, state=state, client=SimpleNamespace(_calls_made=0, _max_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None, prompts_mod=prompts_mod,
        )
        assert roles_seen == ["navigator", "fixer", "verifier"]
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


def test_p0_api_sig_norm_p1_rpitit_verifier_gate_and_p2_scattered_fn_risk(tmp_path):
    """Verify P0 API normalization & Rule 2.3 exemption, P1 RPITIT signature/Verifier gate, and P2 scattered fn risk."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    ckg_mod = _load("rust_ckg")

    # 1. P0: _normalize_api_symbol + _check_missing_contract_apis + Rule 2.3 exemption on Sender::len()
    assert ma._normalize_api_symbol("tokio::sync::broadcast::Sender::len() -> usize") == "tokio::sync::broadcast::Sender::len"
    assert ma._normalize_api_symbol("pub fn DateTime::round(&self)") == "DateTime::round"
    assert ma._normalize_api_symbol("No public signature changes") == ""

    repo = tmp_path / "p0_tokio"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "p0_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "broadcast.rs").write_text(
        "pub struct Sender { pub count: usize }\n"
        "impl Sender {\n"
        "    pub fn len(&self) -> usize { self.count }\n"
        "    pub fn is_empty(&self) -> bool { self.count == 0 }\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "consumer.rs").write_text(
        "use crate::broadcast::Sender;\n"
        "pub fn mk() -> Sender {\n    Sender {\n        count: 0,\n    }\n}\n",
        encoding="utf-8",
    )
    _, st_p0 = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        patch_p0 = (
            "diff --git a/src/broadcast.rs b/src/broadcast.rs\n"
            "--- a/src/broadcast.rs\n+++ b/src/broadcast.rs\n@@ -2,3 +2,5 @@ impl Sender {\n"
            "+    pub fn len(&self) -> usize { self.count }\n"
            "+    pub fn is_empty(&self) -> bool { self.count == 0 }\n"
        )
        assert ma._check_missing_contract_apis(
            {"new_api_candidates": ["Sender::len() -> usize"]}, patch_p0, st_p0,
        ) == []

        st_p0.ckg = ckg_mod.RustCodeGraph(repo)
        r_p0, rs_p0 = ma.route_after_navigation({
            "issue_text": "Add `Sender::len` method",
            "issue_contract": ma.extract_issue_contract("Add `Sender::len` method"),
            "localization": {
                "candidate_chains": [{"chain_id": "C1", "nodes": [
                    {"path": "src/broadcast.rs", "symbol": "Sender", "line_start": 1, "line_end": 5, "role": "root_candidate"},
                ]}],
                "new_public_apis": ["Sender::len() -> usize"],
            },
        }, st_p0)
        assert r_p0 == "fast", rs_p0
    finally:
        st_p0.close()

    # 2. P1: long multi-line RPITIT signature (>240 chars) + post_strip_check=True Verifier gate blocks APPROVE
    lt_repo = tmp_path / "p1_rpitit"
    (lt_repo / "src").mkdir(parents=True)
    (lt_repo / "Cargo.toml").write_text('[package]\nname = "p1_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (lt_repo / "src" / "lib.rs").write_text("pub mod loader;\npub mod server;\n", encoding="utf-8")
    (lt_repo / "src" / "loader.rs").write_text(
        "pub trait LongAssetLoader: Send + Sync + 'static {\n"
        "    fn load<'a>(\n"
        "        &'a self,\n"
        "        very_long_reader_argument_name: &'a mut VeryLongDynamicReaderTypeNameThatPushesPast240Chars,\n"
        "        very_long_settings_argument_name: &'a Self::VeryLongSettingsAssociatedType,\n"
        "        very_long_load_context_argument_name: &'a mut VeryLongLoadContextStructType,\n"
        "    ) -> impl ConditionalSendFuture<Output = Result<(), ()>>;\n"
        "}\n",
        encoding="utf-8",
    )
    (lt_repo / "src" / "server.rs").write_text("pub struct S;\nimpl S { pub fn get<'a>(&'a self) {} }\n", encoding="utf-8")
    inv_txt = ckg_mod.RustCodeGraph(lt_repo).summarize_horizontal_scope(["src/server.rs"], mode="lifetime", max_chars=2400)
    assert "-> impl ConditionalSendFuture" in inv_txt
    assert "src/loader.rs" in ma._extract_suspect_rpitit_trait_files(inv_txt)

    _, st_p1 = tools_mod.make_tools(lt_repo, post_strip_check=True, require_reproduction=False)
    try:
        st_p1.originals[Path("src/server.rs")] = ((st_p1.root / "src" / "server.rs").read_bytes(), 0o644, 0)
        (st_p1.root / "src" / "server.rs").write_text("pub struct S;\nimpl S { pub fn get(&self) {} }\n", encoding="utf-8")
        bb_p1 = {
            "scope_audit_mode": "lifetime",
            "horizontal_scope_text": inv_txt,
            "scope_dispute": {"mode": "lifetime", "plan_files": ["src/server.rs"], "flagged": ["src/loader.rs"], "suspect_traits": ["src/loader.rs"]},
            "_last_det_qa": {"reproduction": "unverified", "selected": [Path("src/server.rs")]},
        }
        ver_t, ver_h = ma._make_handoff_tools("verifier", st_p1, bb_p1, {"files_read": ["src/loader.rs"], "probe_results": []})
        blocked = {t.name: t for t in ver_t}["submit_qa_decision"].invoke({"decision": "APPROVE", "summary": "ok"})
        assert "Error: cannot APPROVE while [suspect] RPITIT" in blocked and not ver_h["done"]
    finally:
        st_p1.close()

    # 3. P2: _detect_diff_conflict_risks catches >= 4 scattered hunks + col-0 free fn in .rs
    scattered_diff = (
        "diff --git a/src/git.rs b/src/git.rs\n--- a/src/git.rs\n+++ b/src/git.rs\n"
        "@@ -2,2 +2,3 @@\n+use git2::Cred;\n"
        "@@ -18,2 +19,3 @@ impl GitConfig {\n+    // edit 1\n"
        "@@ -65,2 +67,3 @@ impl GitConfig {\n+    // edit 2\n"
        "@@ -90,2 +93,5 @@\n+fn scp_remote_parts(git: &str) -> Option<(&str, &str)> {\n+    None\n+}\n"
    )
    risks_p2, _ = ma._detect_diff_conflict_risks(scattered_diff)
    assert any("scattered hunks with new top-level free fn" in r for r in risks_p2), risks_p2


def test_stage2_modular_loader_additive_plan_qa_budget_and_test_boundary(tmp_path, monkeypatch):
    """Verify _loader idempotency, facade forwarding, budgets, additive plan, QA loop, and #[cfg(test)] guard."""
    import importlib.util
    import subprocess as sp_mod

    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. _loader idempotency and facade monkeypatch forwarding
    loader_spec = importlib.util.spec_from_file_location("_single_loader_unit_chk", Path(__file__).with_name("_loader.py"))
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


def test_four_targeted_fixes_regression(tmp_path, monkeypatch):
    """Verify tightened E0063 exemption, top-use warning, unverified-snapshot fallback gate, and Verifier 400 recovery."""
    tools_mod = _load("tools")
    ma = _load("multi_agent")
    role_llm = ma._graph._role

    # 1. Dedicated test files (e.g. src/tests/cases/raw_mode.rs) & unrequested internal struct breaks are NOT exempted
    repo = tmp_path / "tight_e0063"
    (repo / "src" / "tests" / "cases").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "pub struct RenderOpts { pub flag: bool }\n#[cfg(test)]\nmod tests {\n    fn mk() { let _ = super::RenderOpts { flag: true }; }\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "tests" / "cases" / "raw_mode.rs").write_text(
        "fn raw() { let _ = crate::RenderOpts { flag: true }; }\n",
        encoding="utf-8",
    )
    _, st = tools_mod.make_tools(repo, post_strip_check=True, require_reproduction=False)
    try:
        st._issue_contract = ma.extract_issue_contract("Add CLI option `--default-view`")
        st._issue_text = "Option to change the default window when terminal is small"
        diag_ded = [{
            "level": "error", "code": "E0063",
            "message": "missing field `default_view` in initializer of `RenderOpts`",
            "spans": [{"file_name": "src/tests/cases/raw_mode.rs", "line_start": 1, "is_primary": True}],
        }]
        assert st.is_untouched_test_only_diagnostics(diag_ded) is True

        diag_inline = [{
            "level": "error", "code": "E0063",
            "message": "missing field `default_view` in initializer of `RenderOpts`",
            "spans": [{"file_name": "src/lib.rs", "line_start": 4, "is_primary": True}],
        }]
        assert st.is_untouched_test_only_diagnostics(diag_inline) is True

        st._issue_contract = ma.extract_issue_contract("Add CLI option `--default-view`")
        assert ma._rejection_only_targets_untouched_inline_tests(
            st,
            {"existing_test_smoke": [], "post_strip_status": "passed"},
            [],
            ["Fix E0063 missing field default_view in initializer of RenderOpts in src/tests/cases/raw_mode.rs:1"],
            ["E0063 breaks compilation in src/tests/cases/raw_mode.rs:1"],
        ) is True
        assert ma._rejection_only_targets_untouched_inline_tests(
            st,
            {"existing_test_smoke": [], "post_strip_status": "passed"},
            [{"status": "untouched_inline_test"}],
            ["Fix E0063 missing field default_view in initializer of RenderOpts in src/lib.rs:4"],
            ["Unrequested RenderOpts field breaks #[cfg(test)] mod tests initializer"],
        ) is True

        # Modified dedicated test file is NOT exempted
        st.originals[Path("src/tests/cases/raw_mode.rs")] = (b"fn raw() {}\n", 0o644, 0)
        assert st.is_untouched_test_only_diagnostics(diag_ded) is False
        assert ma._rejection_only_targets_untouched_inline_tests(
            st,
            {"existing_test_smoke": [], "post_strip_status": "passed"},
            [],
            ["Fix E0063 missing field default_view in initializer of RenderOpts in src/tests/cases/raw_mode.rs:1"],
            ["E0063 breaks compilation in src/tests/cases/raw_mode.rs:1"],
        ) is False
        st.originals.pop(Path("src/tests/cases/raw_mode.rs"), None)

        # 2. _top_use_rewrite_warning flags rewritten top-level use lines and allows separate additions
        orig_round = "use core::ops::Add;\nuse Timelike;\n\npub fn f() {}\n"
        bad_round = "use core::ops::Add;\nuse {DateTime, Timelike};\n\npub fn f() {}\n"
        good_round = "use core::ops::Add;\nuse Timelike;\nuse DateTime;\n\npub fn f() {}\n"
        assert "[Top-Use Import Conflict Warning" in tools_mod._top_use_rewrite_warning(orig_round, bad_round, "src/round.rs")
        assert tools_mod._top_use_rewrite_warning(orig_round, good_round, "src/round.rs") == ""

        # 3. _try_degraded_patch_fallback rejects uncompiling patches even when _last_compiling_prod_snapshot is None
        st.originals[Path("src/lib.rs")] = ((st.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (st.root / "src" / "lib.rs").write_text(
            "pub struct RenderOpts { pub flag: bool, pub default_view: u8 }\n#[cfg(test)]\nmod tests {\n    fn mk() { let _ = super::RenderOpts { flag: true }; }\n}\n",
            encoding="utf-8",
        )
        assert st._last_compiling_prod_snapshot is None
        with monkeypatch.context() as mp:
            mp.setattr(tools_mod.shutil, "which", lambda _c: "cargo")
            mp.setattr(ma._qa.shutil, "which", lambda _c: "cargo")
            mp.setattr(st, "run_post_strip_check", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("E0063 failed")))
            assert ma._try_degraded_patch_fallback(st, allow_unverified_compiling=True, issue_contract=st._issue_contract) == ""

        # fail_test without compile errors captures _last_compiling_prod_snapshot
        tok = st.start_test()
        st.fail_test(tok, executed=1, failures=["smoke_test"], returncode=101, compile_errors=[])
        assert st._last_compiling_prod_snapshot is not None
    finally:
        st.close()

    # 4. _is_cybersecurity_400_error catches policy 400 and _exec_verifier_step falls back to det_qa_clean
    assert role_llm._is_cybersecurity_400_error(RuntimeError("Error code: 400 - Invalid prompt: your prompt was flagged as potentially violating our usage policy"))
    repo2 = _setup_fake_repo(tmp_path)
    t_list, st2 = tools_mod.make_tools(repo2, post_strip_check=False, require_reproduction=False)
    try:
        trace_events = []
        trace_stub = SimpleNamespace(record=lambda ev, **kw: trace_events.append((ev, kw)))
        ctx = ma._init_orchestration_ctx(
            repo2, "Fix bug", "m", "k", None,
            tools=t_list, state=st2, client=SimpleNamespace(_calls_made=1, _max_calls=80),
            trace=trace_stub, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
            role_callback_cls=None,
        )
        det_qa = {
            "ok": True, "selected": [Path("src/lib.rs")], "hygiene": {"patch": "diff --git a/src/lib.rs b/src/lib.rs\n", "doctest_shifts": []},
            "missing_contract_apis": [], "existing_test_failures": [], "passed_on_original": False,
        }
        monkeypatch.setattr(
            ma._graph, "_run_role_agent",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Error code: 400 - Invalid prompt: your prompt was flagged as potentially violating our usage policy")),
        )
        decision, payload, outcome = ma._exec_verifier_step(ctx, det_qa)
        assert decision == "APPROVE" and outcome == "gateway_400_blocked"
        assert any(ev == "verifier_gateway_400" for ev, _ in trace_events)
    finally:
        st2.close()


def test_route_b_repro_gate_revert_unlock_and_direct_fixer(tmp_path, monkeypatch):
    """Verify Route B fixes: APPROVE kept at stage_cap, mandatory repro gate, revert clears Red lock, direct Fixer."""
    tools_mod = _load("tools")
    ma = _load("multi_agent")
    repo = _setup_fake_repo(tmp_path)
    t_list, st = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=True)
    tmap = {t.name: t for t in t_list}
    try:
        # 1. Explicit APPROVE at stage_cap_reached is NOT flipped to REJECT
        ctx_v = ma._init_orchestration_ctx(
            repo, "Fix `bug`", "m", "k", None,
            tools=t_list, state=st, client=SimpleNamespace(_calls_made=1, _max_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
            role_callback_cls=None, skip_initial_navigator=True,
        )
        assert ctx_v.budgets["fixer_attempt_cap"] >= 40
        monkeypatch.setattr(
            ma._graph, "_run_role_agent",
            lambda *a, **kw: ({"decision": "APPROVE", "summary": "ok"}, "stage_cap_reached"),
        )
        dec_cap, _, out_cap = ma._exec_verifier_step(ctx_v, {
            "selected": [Path("src/lib.rs")],
            "hygiene": {"patch": "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-a\n+b\n", "doctest_shifts": []},
            "existing_test_smoke": [],
            "existing_test_failures": [],
            "missing_contract_apis": [],
            "passed_on_original": False,
        })
        assert dec_cap == "APPROVE" and out_cap == "stage_cap_reached"

        # 2. revert_file cleanly removes a locked regression test and clears its lock
        tmap["write_regression_test"].invoke({
            "path": "tests/test_regression_wrong_layer.rs",
            "content": "#[test] fn wrong() { assert!(false); }\n",
        })
        st.lock_regressions()
        assert st._locked_regressions
        rev_msg = tmap["revert_file"].invoke({"path": "tests/test_regression_wrong_layer.rs"})
        assert "Reverted tests/test_regression_wrong_layer.rs" in rev_msg
        assert not st._locked_regressions
        assert not (st.root / "tests" / "test_regression_wrong_layer.rs").exists()

        # 3. det_qa enforces temporary regression test when require_reproduction=True and budget > 4
        st.originals[Path("src/lib.rs")] = ((st.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (st.root / "src" / "lib.rs").write_text("pub fn add(a: i32, b: i32) -> i32 { a + b + 1 }\n", encoding="utf-8")
        st.set_budget(SimpleNamespace(remaining_calls=20, calls_made=5, max_calls=25))
        det_no_reg = ma.run_deterministic_qa_checks(st, {"signals": {}})
        assert not det_no_reg["ok"] and "No temporary regression test" in det_no_reg["reason"]

        # 4. skip_initial_navigator=True enters fixer directly and bypasses verifier cleanly when paired_red_green passes
        roles_seen = []
        monkeypatch.setattr(
            ma._graph, "_run_scheduled_fixer",
            lambda *a, **kw: (roles_seen.append("fixer") or {"action": "qa", "summary": "done"}, "handoff"),
        )
        monkeypatch.setattr(ma._graph, "_extract_selected_source_paths", lambda _s: [Path("src/lib.rs")])
        monkeypatch.setattr(
            ma._graph, "run_deterministic_qa_checks",
            lambda _s, _c, **kw: {
                "ok": True, "reason": "", "selected": [Path("src/lib.rs")],
                "hygiene": {"patch": "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new\n", "doctest_shifts": []},
                "missing_contract_apis": [], "existing_test_failures": [],
                "added_inline_tests": [], "modified_inline_tests": [],
                "static_manifest_tests": [], "existing_test_smoke": [],
                "reproduction": "paired_red_green", "passed_on_original": False,
            },
        )
        patch = ma.run_graph_agent(
            repo, "Fix `add`", "m", "k",
            tools=t_list, state=st, client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
            trace=None, max_api_calls=80, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
            skip_initial_navigator=True,
        )
        assert roles_seen == ["fixer"]
        assert "+++ b/src/lib.rs" in patch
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


def test_same_fn_siblings_conditional_wrap_dir_siblings_and_test_adapt_codes(tmp_path, monkeypatch):
    """Verify same-fn sibling nudge/bypass, conditional-wrap dir sibling detection, and E0282/E0308 calibration."""
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. same_fn_siblings triggers one-time QA soft nudge and blocks clean_det_qa_bypass
    d1 = tmp_path / "r1"
    d1.mkdir()
    repo1 = _setup_fake_repo(d1)
    (repo1 / "src" / "lib.rs").write_text("pub fn parse() -> i32 { 1 }\n", encoding="utf-8")
    t_list1, st1 = tools_mod.make_tools(repo1, post_strip_check=False, require_reproduction=True)
    tmap1 = {t.name: t for t in t_list1}
    try:
        assert "Error" not in tmap1["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "pub fn parse() -> i32 { 1 }",
            "new_text": "pub fn parse() -> i32 { 2 }",
        })
        patch1 = st1.build_patch([Path("src/lib.rs")])
        fixer_prompts = []
        ver_seen = []

        def fake_fixer(_sys_prompt, fix_prompt, *a, **kw):
            fixer_prompts.append(fix_prompt)
            return {"action": "qa", "summary": "done"}, "handoff"

        with monkeypatch.context() as mp:
            mp.setattr(ma._graph, "_run_scheduled_fixer", fake_fixer)
            mp.setattr(ma._graph, "_extract_selected_source_paths", lambda _s: [Path("src/lib.rs")])
            mp.setattr(
                ma._graph, "_exec_verifier_step",
                lambda ctx, det_qa: (ver_seen.append(1) or "APPROVE", {"decision": "APPROVE", "summary": "ok"}, "completed"),
            )
            mp.setattr(
                ma._graph, "run_deterministic_qa_checks",
                lambda _s, _c, **kw: {
                    "ok": True, "reason": "", "selected": [Path("src/lib.rs")],
                    "hygiene": {"patch": patch1, "doctest_shifts": []},
                    "missing_contract_apis": [], "existing_test_failures": [],
                    "added_inline_tests": [], "modified_inline_tests": [],
                    "static_manifest_tests": [], "existing_test_smoke": [{"target": "lib", "status": "passed"}],
                    "sibling_pattern_matches": [{
                        "path": "src/lib.rs", "line": 12, "enclosing_fn": "parse",
                        "pattern": "expected token", "same_enclosing_fn": True,
                    }],
                    "sibling_dir_pattern_matches": [],
                    "untouched_paired_siblings": [], "diff_conflict_risks": [],
                    "reproduction": "paired_red_green", "passed_on_original": False,
                },
            )
            ma.run_graph_agent(
                repo1, "Fix parser branch", "m", "k",
                tools=t_list1, state=st1,
                client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
                trace=None, max_api_calls=80, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
                skip_initial_navigator=True,
            )
        assert len(fixer_prompts) == 2
        assert "Check matching pattern(s) inside the same function: src/lib.rs:12 (parse: expected token)" in fixer_prompts[1]
        assert len(ver_seen) == 1
    finally:
        st1.close()

    # 2. Wrapping an existing error literal in a new match/if still flags untouched sibling files
    d2 = tmp_path / "r2"
    d2.mkdir()
    repo2 = _setup_fake_repo(d2)
    (repo2 / "src" / "lexer").mkdir(parents=True, exist_ok=True)
    (repo2 / "src" / "lexer" / "mod.rs").write_text(
        "pub fn next(flag: bool) -> Result<(), &'static str> {\n"
        "    return Err(\"Abrupt end: EOF\");\n"
        "}\n",
        encoding="utf-8",
    )
    (repo2 / "src" / "lexer" / "operator.rs").write_text(
        "pub fn op() -> Result<(), &'static str> {\n"
        "    return Err(\"Abrupt end: operator\");\n"
        "}\n",
        encoding="utf-8",
    )
    t_list2, st2 = tools_mod.make_tools(repo2, post_strip_check=False, require_reproduction=False)
    tmap2 = {t.name: t for t in t_list2}
    try:
        assert "Error" not in tmap2["edit_file"].invoke({
            "path": "src/lexer/mod.rs",
            "old_text": "    return Err(\"Abrupt end: EOF\");",
            "new_text": (
                "    match flag {\n"
                "        true => return Ok(()),\n"
                "        false => return Err(\"Abrupt end: EOF\"),\n"
                "    }"
            ),
        })
        dir_hits = ma._detect_same_dir_sibling_patterns(st2, [Path("src/lexer/mod.rs")])
        assert dir_hits and dir_hits[0]["sibling"] == "src/lexer/operator.rs" and dir_hits[0]["pattern"] == "abrupt end", dir_hits
    finally:
        st2.close()

    # 3. E0282 is treated as untouched-test-only while E0308 is rejected
    d3 = tmp_path / "r3"
    d3.mkdir()
    repo3 = _setup_fake_repo(d3)
    (repo3 / "src" / "lib.rs").write_text(
        "pub fn make(x: i32) -> i32 { x }\n"
        "\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn t() {\n"
        "        let _ = super::make(1);\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    t_list3, st3 = tools_mod.make_tools(repo3, post_strip_check=False, require_reproduction=False)
    tmap3 = {t.name: t for t in t_list3}
    try:
        assert "Error" not in tmap3["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "pub fn make(x: i32) -> i32 { x }",
            "new_text": "pub fn make(x: i64) -> i64 { x }",
        })
        diag_e0282 = [{
            "level": "error", "code": "E0282", "message": "type annotations needed",
            "spans": [{"file_name": "src/lib.rs", "line_start": 7, "is_primary": True}],
        }]
        diag_e0308 = [{
            "level": "error", "code": "E0308", "message": "mismatched types",
            "spans": [{"file_name": "src/lib.rs", "line_start": 7, "is_primary": True}],
        }]
        assert st3.is_untouched_test_only_diagnostics(diag_e0282) is True
        assert st3.is_untouched_test_only_diagnostics(diag_e0308) is False
        assert tools_mod._compile_errors_only_in_untouched_inline_tests(
            st3.root, "error[E0282]: type annotations needed\n --> src/lib.rs:7:13\n", st3.originals
        ) is True
        assert tools_mod._compile_errors_only_in_untouched_inline_tests(
            st3.root, "error[E0308]: mismatched types\n --> src/lib.rs:7:31\n", st3.originals
        ) is False
    finally:
        st3.close()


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
