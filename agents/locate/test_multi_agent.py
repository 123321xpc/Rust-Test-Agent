"""Offline contract tests for the adaptive multi-agent architecture in baselines/test."""

import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_ma_test", Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_extract_issue_contract_and_adaptive_routing(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    issue = "Add \x60timestamp_micros\x60 method to \x60Utc\x60 implementing \x60TimeZone\x60 trait with lifetime 'a."
    contract = ma.extract_issue_contract(issue)
    assert "timestamp_micros" in contract["requested_symbols"]
    assert "timestamp_micros" in contract["new_api_candidates"]
    assert contract["signals"]["mentions_trait_or_lifetime"] is True
    assert contract["signals"]["mentions_new_api"] is True

    # Simple single-file localized bug -> Fast Path
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "lib.rs").write_text("pub fn f() {}\n", encoding="utf-8")
    _, state = tools_mod.make_tools(tmp_path)
    try:
        bb_simple = {
            "issue_contract": ma.extract_issue_contract("Fix off-by-one in \x60parse_count\x60"),
            "localization": {
                "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/lib.rs", "symbol": "parse_count"}]}],
                "reproduction_status": "runtime_failure",
                "needs_architecture_planning": False,
            },
        }
        route_fast, _ = ma.route_after_navigation(bb_simple, state)
        assert route_fast == "fast"

        # Multi-file / multi-chain -> Planned Path
        bb_complex = {
            "issue_contract": contract,
            "localization": {
                "candidate_chains": [
                    {"chain_id": "C1", "nodes": [{"path": "src/a.rs", "symbol": "f1"}]},
                    {"chain_id": "C2", "nodes": [{"path": "src/b.rs", "symbol": "f2"}]},
                ],
                "reproduction_status": "runtime_failure",
                "needs_architecture_planning": False,
            },
        }
        route_planned, reasons = ma.route_after_navigation(bb_complex, state)
        assert route_planned == "planned"
        assert any("multiple candidate" in r for r in reasons)
    finally:
        state.close()


def test_suggester_can_release_a_locked_regression_once():
    ma = _load("multi_agent")
    released = {}

    def unlock(name, reason, approved_by=""):
        if released:
            return {"ok": False, "error": "already unlocked"}
        released["name"] = name
        released["reason"] = reason
        released["approved_by"] = approved_by
        return {"ok": True, "unlocked": name, "path": "tests/test_regression_x.rs", "reason": reason}

    state = SimpleNamespace(unlock_regression=unlock)
    tools, holder = ma._make_handoff_tools("suggester", state, {}, {})
    release = next(t for t in tools if t.name == "release_locked_regression")
    response = release.invoke({
        "name": "test_regression_x",
        "reason": "The locked test asserted the wrong crate path for the public API.",
    })
    assert "Released" in response
    assert holder["done"]
    assert holder["payload"]["action"] == "unlock"
    assert holder["payload"]["unlocked"] == "test_regression_x"
    assert released["approved_by"] == "architect"


def _setup_fake_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 0 }\n", encoding="utf-8")
    return repo


def test_submission_gates_reject_docs_and_existing_tests_but_allow_production_edits():
    ma = _load("multi_agent")
    contract = ma.extract_issue_contract("Fix `bug` behavior")
    docs = "--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-old\n+new\n"
    assert ma._detect_non_substantive_patch(docs, issue_contract=contract)

    comments = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-// old\n+// new\n"
    assert ma._detect_non_substantive_patch(comments, issue_contract=contract)

    string_literal = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-pub fn bug() { let _ = 1; }\n+pub fn bug() { let _ = \"//\"; }\n"
    assert ma._detect_non_substantive_patch(string_literal, issue_contract=contract) == []

    template = "--- a/templates/install.sh.j2\n+++ b/templates/install.sh.j2\n@@ -1 +1 @@\n-echo old\n+echo new\n"
    assert ma._detect_non_substantive_patch(template, issue_contract=contract) == []

    state = SimpleNamespace(regression_tests=set(), in_module_regressions={}, originals={})
    existing_test = "--- a/src/tests.rs\n+++ b/src/tests.rs\n@@ -1 +1 @@\n-#[test]\n+#[test]\n"
    assert ma._detect_benchmark_test_conflicts(existing_test, state, contract)
    test_contract = ma.extract_issue_contract("Update the existing snapshot test expected output")
    assert ma._detect_benchmark_test_conflicts(existing_test, state, test_contract) == []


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
    assert captured_roles == ["navigator", "fixer", "verifier"]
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
    assert captured_roles == ["navigator", "suggester", "fixer", "suggester", "fixer", "verifier", "fixer", "verifier"]
    events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    audits = [event for event in events if event["event"] == "plan_consistency_audit"]
    assert len(audits) == 2 and all(event["status"] == "conflict" for event in audits)
    assert "forbidden_edits" in audits[0]["conflicts"][0]
    assert audits[0]["plan"]["present"] and audits[0]["patch"]["present"]
    handoffs = [event for event in events if event["event"] == "handoff_feature_snapshot" and event.get("stage") == "verifier_handoff"]
    assert handoffs[0]["features"]["plan_conflicts"]["items"] == audits[0]["conflicts"]


def test_graph_agent_red_lock_routes_unlock_followup_and_stall_breaker(monkeypatch, tmp_path):
    agent_mod = _load("agent")
    repo = _setup_fake_repo(tmp_path)

    roles = []
    states = []
    fixer_prompts = []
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
        roles.append(role)
        sug_count = sum(1 for r in roles if r == "suggester")
        fix_count = sum(1 for r in roles if r == "fixer")
        ver_count = sum(1 for r in roles if r == "verifier")

        def invoke(inputs, config):
            prompt = inputs["messages"][-1]["content"]
            if role == "navigator":
                tmap["write_regression_test"].invoke({
                    "path": "tests/test_regression_x.rs",
                    "content": "#[test]\nfn oracle_x() { assert_eq!(1, 2); }\n",
                })
                states[-1].fail_test(
                    states[-1].start_test(), test_target="test_regression_x",
                    executed=1, failures=["oracle_x"], returncode=101,
                )
                states[-1].lock_regressions()
                tmap["submit_localization_bundle"].invoke({
                    "summary": "bug in lib.rs",
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "in lib", "nodes": [{"path": "src/lib.rs", "symbol": "bug"}]}],
                    "reproduction_status": "runtime_failure",
                })
            elif role == "fixer" and fix_count == 1:
                fixer_prompts.append(prompt)
                # Fixer makes a partial edit, hits Red-phase lock violation, and submits unverified
                tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn bug() -> i32 { 0 }", "new_text": "pub fn bug() -> i32 { -1 }"})
                tmap["write_regression_test"].invoke({
                    "path": "tests/test_regression_x.rs",
                    "content": "#[test]\nfn oracle_x() { assert_eq!(1, 1); }\n",
                })
                tmap["submit_for_qa"].invoke({"summary": "partial edit blocked by locked test"})
            elif role == "suggester" and sug_count == 1:
                # First call unlocks ONLY (terminates turn with action='unlock')
                tmap["release_locked_regression"].invoke({
                    "name": "oracle_x",
                    "reason": "The locked test asserted 1 == 2 which violates the documented API.",
                })
            elif role == "suggester" and sug_count == 2:
                # Automatic follow-up turn submits the RepairPlan
                assert "Red-phase regression lock has been released" in prompt
                tmap["submit_repair_plan"].invoke({
                    "selected_chain_id": "C1",
                    "arbitration_rationale": "Update test and fix bug()",
                    "ordered_edits": [{"file": "src/lib.rs", "symbol": "bug", "action": "modify", "description": "Return 1"}],
                })
            elif role == "fixer" and fix_count == 2:
                fixer_prompts.append(prompt)
                tmap["write_regression_test"].invoke({
                    "path": "tests/test_regression_x.rs",
                    "content": "#[test]\nfn oracle_x() { assert_eq!(1, 1); }\n",
                })
                tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn bug() -> i32 { -1 }", "new_text": "pub fn bug() -> i32 { 1 }"})
                states[-1].pass_test(states[-1].start_test(), test_target="test_regression_x")
                tmap["submit_for_qa"].invoke({"summary": "fixed"})
            elif role == "verifier" and ver_count >= 1:
                # Rejections with no progress: #1 -> qa_reject_fix, #2 -> qa_escalate_architect, #3 -> qa_stall_stop
                tmap["submit_qa_decision"].invoke({
                    "decision": "REJECT",
                    "summary": "missing edge check",
                    "missing_requirements": ["check overflow"],
                    "objections": ["edge case"],
                    "plan_consistency": "consistent",
                })
            elif role == "suggester" and sug_count == 3:
                tmap["submit_repair_plan"].invoke({
                    "selected_chain_id": "C1",
                    "arbitration_rationale": "Verify edge case without reverting working edit",
                    "ordered_edits": [{"file": "src/lib.rs", "symbol": "bug", "action": "modify", "description": "Keep 1"}],
                })
            elif role == "fixer" and fix_count >= 3:
                fixer_prompts.append(prompt)
                # Resubmit same state without edits -> same _repair_progress_signature
                states[-1].pass_test(states[-1].start_test(), test_target="test_regression_x")
                tmap["submit_for_qa"].invoke({"summary": "resubmit unchanged"})
            return {"messages": inputs["messages"]}

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(agent_mod, "create_agent", fake_create_agent)
    trace_path = tmp_path / "opt_trace.jsonl"
    trace = agent_mod.TraceRecorder(trace_path)
    patch = agent_mod.run_agent(repo, "Fix `bug`", "m", "k", trace=trace, max_api_calls=100)
    assert "+pub fn bug() -> i32 { 1 }" in patch
    assert "Current Candidate Unified Diff" in fixer_prompts[-1]
    events = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines()]
    transitions = [(e["from_role"], e["to_role"], e["relation"]) for e in events if e["event"] == "graph_transition"]
    assert ("fixer", "suggester", "replan_red_lock") in transitions
    assert ("verifier", "__end__", "qa_stall_stop") in transitions


def test_write_regression_test_pacing_nudges_earlier_in_navigator_and_fixer(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    repo = _setup_fake_repo(tmp_path)
    tlist, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        by_name = {t.name: t for t in tlist}
        nav_activity = {"files_read": [], "symbols_queried": [], "calls_remaining_in_stage": 20}
        nav_wrapped = ma._wrap_tools_for_role(
            "navigator", by_name, {"write_regression_test"}, [], {}, state, None, 0, 20, nav_activity,
        )
        nav_wrt = next(t for t in nav_wrapped if t.name == "write_regression_test")
        nav_wrt.invoke({"path": "tests/test_regression_a.rs", "content": "#[test] fn a() { assert_eq!(1, 1); }\n"})
        nav_out2 = nav_wrt.invoke({"path": "tests/test_regression_a.rs", "content": "#[test] fn a() { assert_eq!(1, 2); }\n"})
        assert "2+ write_regression_test attempts without clean reproduction" in nav_out2

        fix_activity = {"files_read": [], "symbols_queried": [], "calls_remaining_in_stage": 20}
        fix_wrapped = ma._wrap_tools_for_role(
            "fixer", by_name, {"write_regression_test"}, [], {}, state, None, 0, 20, fix_activity,
        )
        fix_wrt = next(t for t in fix_wrapped if t.name == "write_regression_test")
        fix_wrt.invoke({"path": "tests/test_regression_b.rs", "content": "#[test] fn b() { assert_eq!(1, 1); }\n"})
        fix_out2 = fix_wrt.invoke({"path": "tests/test_regression_b.rs", "content": "#[test] fn b() { assert_eq!(1, 2); }\n"})
        assert "stop rewriting temporary tests" in fix_out2
    finally:
        state.close()


def test_run_role_agent_strips_system_messages_from_history():
    from types import SimpleNamespace
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    ma = _load("multi_agent")
    seen_invokes: list[list] = []
    call_idx = {"n": 0}
    holder: dict = {}

    class FakeAgent:
        def invoke(self, payload, config=None):
            msgs = list(payload["messages"])
            seen_invokes.append(msgs)
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                return {
                    "messages": [
                        SystemMessage(content="sys-from-run1"),
                        {"role": "system", "content": "dict-sys-1"},
                        *msgs,
                        AIMessage(content="thinking step 1"),
                        ToolMessage(content="tool output", tool_call_id="c1", name="read_file"),
                    ]
                }
            holder["payload"] = {"action": "done"}
            return {
                "messages": [
                    SystemMessage(content="sys-from-run2"),
                    *msgs,
                    AIMessage(content="final step"),
                ]
            }

    fake_client = SimpleNamespace(_calls_made=0)
    payload, outcome = ma._run_role_agent(
        "fixer",
        "FRESH_SYSTEM_PROMPT",
        "CURRENT_USER_PROMPT",
        [],
        holder,
        model="fake",
        api_key="k",
        base_url=None,
        client=fake_client,
        trace=None,
        compress_fn=lambda m: m,
        create_agent_fn=lambda **kwargs: FakeAgent(),
        chat_model_factory=lambda *a, **kw: None,
        role_callback_cls=None,
        stage_cap=6,
        max_continuations=1,
        continuation_fn=lambda r, s: "continue once",
        history=[
            SystemMessage(content="stale-system-1"),
            {"role": "system", "content": "stale-system-2"},
            HumanMessage(content="prior user"),
            AIMessage(content="prior ai"),
        ],
    )

    assert payload == {"action": "done"}
    assert len(seen_invokes) == 2
    for sent_msgs in seen_invokes:
        assert not any(ma._is_system_message(m) for m in sent_msgs)
    assert [
        (m.get("content") if isinstance(m, dict) else getattr(m, "content", None))
        for m in seen_invokes[0]
    ] == [
        "prior user",
        "prior ai",
        "CURRENT_USER_PROMPT",
    ]
    assert not any(ma._is_system_message(m) for m in holder["history"])


def test_bound_slice_history_drops_orphan_tools_bounds_and_folds_prompts():
    from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

    ma = _load("multi_agent")
    msgs = [
        SystemMessage(content="stale sys"),
        ToolMessage(content="orphan tool 1", tool_call_id="t0", name="read_file"),
        {"role": "tool", "content": "orphan tool 2", "tool_call_id": "t1"},
        {"role": "user", "content": "BIG_SLICE_PROMPT " + ("x" * 900)},
        AIMessage(content="a1"),
        {"role": "user", "content": "follow up 1"},
        AIMessage(content="a2"),
        {"role": "user", "content": "follow up 2"},
        AIMessage(content="a3"),
        {"role": "user", "content": "follow up 3"},
        AIMessage(content="a4"),
        {"role": "user", "content": "follow up 4"},
        AIMessage(content="a5"),
        {"role": "user", "content": "follow up 5"},
        AIMessage(content="a6"),
        ToolMessage(content="tail orphan after slice", tool_call_id="t9", name="read_file"),
        AIMessage(content="a7"),
        {"role": "user", "content": "BIG_LATER_PROMPT " + ("y" * 1500)},
        AIMessage(content="a8"),
        {"role": "user", "content": "latest user " + ("z" * 100)},
    ]
    bounded = ma._bound_slice_history(msgs, max_messages=10)
    assert len(bounded) <= 10
    assert not any(ma._is_system_message(m) for m in bounded)
    first_role = bounded[0].get("role") if isinstance(bounded[0], dict) else getattr(bounded[0], "type", "")
    assert first_role != "tool"
    earlier_folded = [
        m for m in bounded[:-2]
        if isinstance(m, dict) and str(m.get("content", "")).startswith("[earlier prompt omitted (")
    ]
    assert earlier_folded


def test_fast_path_and_qa_reject_reset_fixer_history(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    ma = _load("multi_agent")
    prompts_mod = SimpleNamespace(
        NAVIGATOR_PROMPT="nav",
        SUGGESTER_PROMPT="sug",
        FIXER_PROMPT="fix",
        VERIFIER_PROMPT="ver",
    )
    tools_mod = _load("tools")

    repo = _setup_fake_repo(tmp_path)
    tools, state = tools_mod.make_tools(repo)
    try:
        fixer_histories: list[list | None] = []
        stage_calls = {"nav": 0, "fix": 0, "ver": 0}

        def fake_run_role_agent(role, system_prompt, user_prompt, role_tools, holder, **kwargs):
            if role == "navigator":
                stage_calls["nav"] += 1
                holder["history"] = [
                    SystemMessage(content="nav sys"),
                    HumanMessage(content="nav u1"),
                    AIMessage(content="nav raw exploration"),
                ]
                return {
                    "summary": "bug in add",
                    "candidate_chains": [{
                        "chain_id": "C1",
                        "title": "add subtraction bug",
                        "files": ["src/lib.rs"],
                        "entry_symbol": "add",
                        "confidence": "high",
                    }],
                    "reproduction_status": "reproduced",
                    "needs_architecture_planning": False,
                }, "handoff"
            if role == "fixer":
                stage_calls["fix"] += 1
                fixer_histories.append(kwargs.get("history"))
                (repo / "src" / "lib.rs").write_text(
                    "pub fn add(a: i32, b: i32) -> i32 { a + b }\n", encoding="utf-8"
                )
                holder["history"] = [
                    AIMessage(content=f"stale pre-qa fixer attempt {stage_calls['fix']}"),
                ]
                return {"action": "qa", "summary": "fixed add"}, "handoff"
            if role == "verifier":
                stage_calls["ver"] += 1
                if stage_calls["ver"] == 1:
                    return {
                        "decision": "REJECT",
                        "summary": "Need second check",
                        "missing_requirements": ["verify edge case"],
                        "objections": ["recheck"],
                    }, "handoff"
                return {
                    "decision": "APPROVE",
                    "summary": "looks good",
                    "missing_requirements": [],
                    "objections": [],
                }, "handoff"
            raise AssertionError(f"Unexpected role {role}")

        monkeypatch.setattr(ma, "_run_role_agent", fake_run_role_agent)
        monkeypatch.setattr(ma, "route_after_navigation", lambda bb, st: ("fast", ["single_chain"]))
        monkeypatch.setattr(
            ma,
            "run_deterministic_qa_checks",
            lambda st, contract, **kw: {
                "ok": True,
                "reason": "",
                "selected": [repo / "src" / "lib.rs"],
                "hygiene": {"patch": "diff --git a/src/lib.rs b/src/lib.rs\n", "doctest_shifts": []},
                "missing_contract_apis": [],
                "passed_on_original": False,
            },
        )
        monkeypatch.setattr(state, "build_patch", lambda selected=None: "diff --git a/src/lib.rs b/src/lib.rs\n")

        patch = ma.run_graph_agent(
            repo,
            "Fix add in src/lib.rs",
            "fake-model",
            "fake-key",
            tools=tools,
            state=state,
            client=SimpleNamespace(_calls_made=0, _max_calls=40),
            max_api_calls=40,
            compress_fn=None,
            create_agent_fn=lambda **kw: None,
            chat_model_factory=lambda *a, **kw: None,
            prompts_mod=prompts_mod,
        )

        assert patch
        assert stage_calls == {"nav": 1, "fix": 2, "ver": 2}
        assert fixer_histories == [None, None]
    finally:
        state.close()


def test_p0_p1_routing_compile_fail_gate_and_fallback_preserve(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = tmp_path / "cli_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "cli_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "args.rs").write_text("pub struct Args { pub flag: bool }\n", encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub mod args;\npub fn run(_a: args::Args) {}\n", encoding="utf-8")
    _, state = tools_mod.make_tools(repo, post_strip_check=False)
    try:
        # 1. Single-file CLI option in multi-file repo stays fast; multi-file CLI routes to planned
        bb_cli = {
            "issue_contract": ma.extract_issue_contract("Add `--overwrite` flag to `Args`"),
            "localization": {
                "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/args.rs", "symbol": "Args"}]}],
                "needs_architecture_planning": False,
            },
        }
        rt_cli_single, _ = ma.route_after_navigation(bb_cli, state)
        assert rt_cli_single == "fast"
        bb_cli_multi = {
            "issue_contract": ma.extract_issue_contract("Wire `--overwrite` flag across `src/args.rs` and `src/lib.rs`"),
            "localization": {
                "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/args.rs", "symbol": "Args"}]}],
                "needs_architecture_planning": False,
            },
        }
        rt_cli_multi, cli_reasons = ma.route_after_navigation(bb_cli_multi, state)
        assert rt_cli_multi == "planned"
        assert any("CLI/additive" in r for r in cli_reasons)

        # 2. submit_qa_decision blocks APPROVE when active regression fails to compile
        state.regression_tests.add(Path("tests/test_regression_macro.rs"))
        (state.root / "tests").mkdir(exist_ok=True)
        (state.root / "tests" / "test_regression_macro.rs").write_text("#[test] fn t() {}\n", encoding="utf-8")
        state._compile_failed_regressions.add(("Cargo.toml", "test_regression_macro"))
        tlist, _ = ma._make_handoff_tools("verifier", state, {"_last_det_qa": {}}, {})
        dec = tlist[0].invoke({"decision": "APPROVE", "summary": "looks good"})
        assert "Error: cannot APPROVE while temporary regression test(s) fail to compile" in dec

        # 3. _try_degraded_patch_fallback preserves substantive production diff even if hygiene conflict remains
        (state.root / "src" / "lib.rs").write_text(
            "pub mod args;\npub fn run(_a: args::Args) { dbg!(1); }\n", encoding="utf-8"
        )
        state.originals.setdefault(
            Path("src/lib.rs"),
            (b"pub mod args;\npub fn run(_a: args::Args) {}\n", 0o644, 0),
        )
        patch = ma._try_degraded_patch_fallback(
            state, issue_contract=ma.extract_issue_contract("Fix `run`"), blackboard={}
        )
        assert "dbg!(1)" in patch
    finally:
        state.close()


def test_ckg_impact_consumers_preloaded_and_budget_reaches_fixer(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = tmp_path / "enum_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "enum_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "token.rs").write_text("pub enum Tok {\n    Int,\n    Str,\n}\n", encoding="utf-8")
    (repo / "src" / "eval.rs").write_text(
        "use crate::token::Tok;\n"
        "pub fn eval(t: Tok) -> i32 {\n"
        "    match t {\n"
        "        Tok::Int => 1,\n"
        "        _ => 0,\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "lib.rs").write_text("pub mod token;\npub mod eval;\n", encoding="utf-8")

    _, state = tools_mod.make_tools(repo, post_strip_check=False)
    try:
        bb = {
            "issue_contract": ma.extract_issue_contract("Fix `Tok` handling"),
            "localization": {
                "summary": "Tok enum definition",
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [{"path": "src/token.rs", "symbol": "Tok", "role": "root_candidate", "line": 1}],
                }],
            },
            "shared_ckg_notes": {"Tok": "enum Tok { Int, Str }"},
        }
        ma.route_after_navigation(bb, state)
        assert "src/eval.rs" in bb.get("ckg_impact_consumers", [])
        assert any(k.startswith("src/eval.rs:") for k in bb.get("shared_read_excerpts", {}))

        shared_ctx = ma._build_shared_context(state.root, bb, bb["localization"]["candidate_chains"], max_chars=3000)
        assert "src/eval.rs" in shared_ctx and "match t" in shared_ctx
        card = ma.build_handoff_card(bb["issue_contract"], bb)
        assert "consumers=src/eval.rs" in card
    finally:
        state.close()


def test_fixer_breaks_on_consecutive_no_handoff_and_blocks_unverified_qa_and_eof_append(monkeypatch, tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = _setup_fake_repo(tmp_path)
    # Expand src/lib.rs to >=5 lines without #[cfg(test)] to exercise EOF-append guard
    (repo / "src" / "lib.rs").write_text(
        "pub fn bug() -> i32 { 0 }\n"
        "pub fn h1() -> i32 { 1 }\n"
        "pub fn h2() -> i32 { 2 }\n"
        "pub fn h3() -> i32 { 3 }\n"
        "pub fn h4() -> i32 { 4 }\n",
        encoding="utf-8",
    )
    tlist, state = tools_mod.make_tools(repo, post_strip_check=False)
    tmap = {t.name: t for t in tlist}
    try:
        # 1. EOF append is blocked upfront
        eof_res = tmap["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "pub fn h4() -> i32 { 4 }",
            "new_text": "pub fn h4() -> i32 { 4 }\npub fn extra() -> i32 { 5 }",
        })
        assert "Error" in eof_res and "EOF-Append Conflict Warning" in eof_res

        # 2. submit_qa_decision blocks APPROVE on unverified patch without passing probe
        state.require_reproduction = True
        activity = {"probe_results": []}
        ver_tools, _ = ma._make_handoff_tools("verifier", state, {"_last_det_qa": {"reproduction": "unverified"}}, activity)
        blocked = ver_tools[0].invoke({"decision": "APPROVE", "summary": "looks good"})
        assert "Error: cannot APPROVE an unverified or unreproduced patch" in blocked
        activity["probe_results"].append({"status": "passed", "tests_passed": 1})
        allowed = ver_tools[0].invoke({"decision": "APPROVE", "summary": "verified by probe"})
        assert allowed == "QA decision recorded: APPROVE"

        # 3. _run_scheduled_fixer escalates after 2 consecutive no_handoff slices even if revision advances
        calls = {"n": 0}
        def fake_run_role(*a, **kw):
            calls["n"] += 1
            state._revision += 1
            return None, "no_handoff"

        monkeypatch.setattr(ma, "_run_role_agent", fake_run_role)
        coord = ma._repair_units.RepairUnitCoordinator(state, tmap, {"repair_plan": {"ordered_edits": [{"file": "src/lib.rs", "symbol": "bug", "description": "fix"}]}})
        coord.configure({"ordered_edits": [{"file": "src/lib.rs", "symbol": "bug", "description": "fix"}]}, ["src/lib.rs"])
        client = SimpleNamespace(calls_made=0, remaining_calls=50)
        payload, outcome = ma._run_scheduled_fixer(
            "sys", "usr", [], {"done": False, "payload": None},
            coordinator=coord, allow_escalate=True, model="m", api_key="k", base_url=None,
            client=client, trace=None, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda **k: None,
            role_callback_cls=None, stage_cap=20, reserve_floor=0,
        )
        assert calls["n"] == 2
        assert outcome == "unit_blocked" and payload["action"] == "escalate"
    finally:
        state.close()


def test_related_existing_tests_and_verifier_probe_cap(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = _setup_fake_repo(tmp_path)
    (repo / "tests").mkdir(exist_ok=True)
    (repo / "tests" / "cc_env.rs").write_text(
        "#[test]\nfn clang_android() {\n    let _ = bug();\n}\n\n"
        "#[test]\nfn unrelated() {\n    assert_eq!(1, 1);\n}\n",
        encoding="utf-8",
    )
    tlist, state = tools_mod.make_tools(repo, post_strip_check=False)
    tmap = {t.name: t for t in tlist}
    try:
        patch = "diff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-pub fn bug() -> i32 { 0 }\n+pub fn bug() -> i32 { 1 }\n"
        related = ma._find_related_existing_tests(state, patch)
        assert related == ["tests/cc_env.rs::clang_android"]

        # Verify probe cap (6) and pacing notice (>=4) in verifier tool wrapper
        calls = {"n": 0}
        def fake_probe(**kw):
            calls["n"] += 1
            return '{"status": "passed", "tests_passed": 1}'

        probe_tool = next(t for t in tlist if t.name == "verifier_probe")
        fake_tool = ma._clone_tool_with_func(probe_tool, fake_probe)
        activity = {}
        wrapped_list = ma._wrap_tools_for_role(
            "verifier", {"verifier_probe": fake_tool}, ["verifier_probe"],
            [], {"done": False}, state, SimpleNamespace(calls_made=0), 0, 12, activity,
        )
        vp = next(t for t in wrapped_list if t.name == "verifier_probe")
        for i in range(6):
            res = vp.invoke({"probe_type": "assertion", "code": "assert!(true);"})
            if i >= 3:
                assert "Verifier pacing notice" in res
        capped = vp.invoke({"probe_type": "assertion", "code": "assert!(true);"})
        assert "Verifier probe cap (6) reached" in capped
        assert calls["n"] == 6
    finally:
        state.close()


def test_p0_p1_routing_scoping_and_signal_filters(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # Diff headers, toolchain flags, and -Wl linker flags must not trigger CLI planning
    noisy_issue = (
        "Bug in `bytes`:\n```diff\ndiff --git a/examples/rrr.rs b/examples/rrr.rs\n```\n"
        "Run `cargo run --example rrr` or `rustc --explain E0277 --verbose` with `-Wl,--as-needed`."
    )
    noisy_contract = ma.extract_issue_contract(noisy_issue)
    assert noisy_contract["signals"]["mentions_cli_or_additive_flag"] is False
    assert ma.extract_issue_contract("Add `--overwrite` flag to `Args`")["signals"]["mentions_cli_or_additive_flag"] is True

    # Localized bug inside a single file stays fast even with external consumers or trait/macro keywords;
    # multi-target trait/macro issues still route to planned.
    repo = tmp_path / "scoped_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "scoped_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "target.rs").write_text(
        "pub fn popular() -> i32 { 1 }\n\n"
        "pub fn localized_leaf(x: i32) -> i32 {\n    x + 1\n}\n\n"
        "pub trait RoundExt {\n    fn round_it(self) -> Self;\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "c1.rs").write_text("pub fn u1() -> i32 { crate::target::popular() }\n", encoding="utf-8")
    (repo / "src" / "c2.rs").write_text("pub fn u2() -> i32 { crate::target::popular() }\n", encoding="utf-8")
    (repo / "src" / "lib.rs").write_text("pub mod target;\npub mod c1;\npub mod c2;\n", encoding="utf-8")

    _, state = tools_mod.make_tools(repo, post_strip_check=False)
    try:
        bb_leaf = {
            "issue_contract": ma.extract_issue_contract("Fix off-by-one in `localized_leaf`"),
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [{"path": "src/target.rs", "symbol": "localized_leaf", "line_start": 3, "line_end": 5, "role": "root_candidate"}],
                }],
                "needs_architecture_planning": False,
            },
        }
        rt_leaf, _ = ma.route_after_navigation(bb_leaf, state)
        assert rt_leaf == "fast"

        bb_trait = {
            "issue_contract": ma.extract_issue_contract("Fix `RoundExt` behavior"),
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [{"path": "src/target.rs", "symbol": "RoundExt", "line_start": 7, "line_end": 9, "role": "root_candidate"}],
                }],
                "needs_architecture_planning": False,
            },
        }
        rt_trait, _ = ma.route_after_navigation(bb_trait, state)
        assert rt_trait == "fast"

        bb_macro = {
            "issue_contract": ma.extract_issue_contract("Fix `select!` macro recursion with 64 branches"),
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [{"path": "src/target.rs", "symbol": "localized_leaf", "line_start": 3, "line_end": 5, "role": "root_candidate"}],
                }],
                "needs_architecture_planning": False,
            },
        }
        rt_macro, _ = ma.route_after_navigation(bb_macro, state)
        assert rt_macro == "fast"

        bb_multi_trait = {
            "issue_contract": ma.extract_issue_contract("Fix `RoundExt` trait and `select!` macro across modules"),
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [
                        {"path": "src/target.rs", "symbol": "RoundExt", "line_start": 7, "line_end": 9, "role": "root_candidate"},
                        {"path": "src/c1.rs", "symbol": "u1", "role": "root_candidate"},
                    ],
                }],
                "needs_architecture_planning": False,
            },
        }
        rt_multi_trait, multi_trait_reasons = ma.route_after_navigation(bb_multi_trait, state)
        assert rt_multi_trait == "planned"
        assert any("trait" in r for r in multi_trait_reasons)
        assert any("macro" in r for r in multi_trait_reasons)
    finally:
        state.close()


def test_p0_p2_dynamic_routing_guards_and_qa_escalation(monkeypatch, tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. Read-only browse stall routes to architect, not navigator; repeat unchanged relocalize is blocked
    assert ma._classify_failure_route(
        "Fixer read-only exploration stalled (16 consecutive browse calls without edits or Cargo checks); synthesize a concrete minimal edit step"
    ) == "architect"
    ctx_stub = SimpleNamespace(blackboard={"relocalize_count": 1, "last_relocalize_unchanged": True})
    assert ma._resolve_escalation_target(ctx_stub, "navigator") == ("architect", "suggester")

    bb_reloc: dict = {"relocalize_count": 0, "suggester_relocalize_count": 0, "last_relocalize_unchanged": False}
    sug_tools, holder = ma._make_handoff_tools("suggester", SimpleNamespace(), bb_reloc, {})
    reloc_tool = next(t for t in sug_tools if t.name == "request_relocalization")
    assert reloc_tool.invoke({"reason": "first try"}) == "Relocalization requested."
    assert holder["done"] is True
    holder.update(done=False, payload=None)
    second = reloc_tool.invoke({"reason": "repeat loop"})
    assert "Error: relocalization was already attempted" in second
    assert holder["done"] is False

    # 2. _should_escalate_qa_to_architect triggers on rephrased overlapping concerns & unchanged patches
    qa_hist = [
        {"decision": "REJECT", "missing_requirements": ["normalization macro missing arm"], "objections": ["tokio-macros output enum panic at 64 branches"]},
        {"decision": "REJECT", "missing_requirements": ["macro normalization still unhandled"], "objections": ["tokio-macros panics when generating output enum for 64 branches"]},
    ]
    esc_overlap, _ = ma._should_escalate_qa_to_architect({"passed_on_original": False}, qa_hist, 1)
    assert esc_overlap is True
    esc_unchanged, _ = ma._should_escalate_qa_to_architect(
        {"passed_on_original": False},
        [{"decision": "REJECT", "missing_requirements": ["a"], "objections": ["b"]}],
        1,
        unchanged_patch=True,
    )
    assert esc_unchanged is True

    # 3. End-to-end: pruned replan checks before recording escalation and prevents second prune loop
    repo = _setup_fake_repo(tmp_path)
    tools, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        prompts_mod = SimpleNamespace(
            NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver",
        )
        counts = {"nav": 0, "sug": 0, "fix": 0}
        fixer_allow_esc: list[bool] = []

        orig_scheduled = ma._run_scheduled_fixer
        def spy_scheduled(*a, **kw):
            fixer_allow_esc.append(bool(kw.get("allow_escalate")))
            return orig_scheduled(*a, **kw)
        monkeypatch.setattr(ma, "_run_scheduled_fixer", spy_scheduled)

        def fake_run_role_agent(role, system_prompt, user_prompt, role_tools, holder, **kwargs):
            if role == "navigator":
                counts["nav"] += 1
                return {
                    "summary": "bug in lib",
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
                    "reproduction_status": "reproduced",
                    "needs_architecture_planning": True,
                }, "handoff"
            if role == "suggester":
                counts["sug"] += 1
                return {
                    "action": "plan",
                    "selected_chain_id": "C1",
                    "arbitration_rationale": "edit bug",
                    "ordered_edits": [{"file": "src/lib.rs", "symbol": "bug", "action": "modify", "description": "return 1"}],
                }, "handoff"
            if role == "fixer":
                counts["fix"] += 1
                if counts["fix"] in (1, 2):
                    (repo / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 42 }\n", encoding="utf-8")
                    state._selected_paths = [Path("src/lib.rs")]
                    state._revision += 1
                    return {"action": "escalate", "reason": "compiler mismatch"}, "escalate"
                (repo / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
                state._revision += 1
                return {"action": "qa", "summary": "fixed directly"}, "handoff"
            if role == "verifier":
                return {"decision": "APPROVE", "summary": "ok"}, "handoff"
            raise AssertionError(role)

        monkeypatch.setattr(ma, "_run_role_agent", fake_run_role_agent)
        monkeypatch.setattr(ma, "_extract_selected_source_paths", lambda st: [Path("src/lib.rs")])
        det_calls = {"n": 0}
        def fake_det_qa(st, contract, **kw):
            det_calls["n"] += 1
            if det_calls["n"] == 1:
                return {"ok": False, "reason": "missing cargo_test", "selected": [Path("src/lib.rs")], "hygiene": {}, "missing_contract_apis": [], "passed_on_original": False}
            return {"ok": True, "reason": "", "selected": [Path("src/lib.rs")], "hygiene": {"patch": "diff --git a/src/lib.rs b/src/lib.rs\n", "doctest_shifts": []}, "missing_contract_apis": [], "passed_on_original": False}
        monkeypatch.setattr(ma, "run_deterministic_qa_checks", fake_det_qa)
        monkeypatch.setattr(state, "build_patch", lambda selected=None: "diff --git a/src/lib.rs b/src/lib.rs\n")

        trace_path = tmp_path / "prune_trace.jsonl"
        patch = ma.run_graph_agent(
            repo, "Fix `bug`", "m", "k",
            tools=tools, state=state, client=SimpleNamespace(_calls_made=0, _max_calls=80),
            trace=_load("agent").TraceRecorder(trace_path), max_api_calls=80,
            compress_fn=lambda m: m, create_agent_fn=lambda **k: None,
            chat_model_factory=lambda *a, **kw: None, prompts_mod=prompts_mod,
        )
        assert patch
        # Initial plan (1) + 1 replan (2); 2nd escalation is pruned before invoking suggester a 3rd time
        assert counts == {"nav": 1, "sug": 2, "fix": 3}
        assert fixer_allow_esc == [True, True, False]
        events = [json.loads(l) for l in trace_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        pruned_events = [e for e in events if e.get("event") == "graph_edge_pruned"]
        esc_events = [e for e in events if e.get("event") == "escalation"]
        assert len(pruned_events) == 1
        assert len(esc_events) == 1
    finally:
        state.close()


def test_p0_p1_env_blocker_qa_unlock_and_clean_bypass_and_nonempty_localization(monkeypatch, tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = _setup_fake_repo(tmp_path)
    tools, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        # 1. Trait/lifetime wording in issue alone stays fast when localized node is a plain fn in 1 file
        bb_trait_text = {
            "issue_contract": ma.extract_issue_contract("Fix `bug` returning wrong lifetime `'a` on `Trait`"),
            "localization": {
                "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
                "needs_architecture_planning": False,
            },
        }
        rt_fast, _ = ma.route_after_navigation(bb_trait_text, state)
        assert rt_fast == "fast"

        # 2. Empty candidate_chains rejected when stage budget remains
        nav_tools, _ = ma._make_handoff_tools("navigator", state, {"issue_contract": {}}, {"calls_remaining_in_stage": 5})
        err_empty = nav_tools[0].invoke({"summary": "already satisfied", "candidate_chains": []})
        assert "candidate_chains cannot be empty" in err_empty

        # 3. QA APPROVE succeeds when locked test failed only due to Cargo lockfile blocker
        state.regression_tests.add(Path("tests/test_regression_lock.rs"))
        (state.root / "tests").mkdir(exist_ok=True)
        (state.root / "tests" / "test_regression_lock.rs").write_text("#[test] fn t() {}\n", encoding="utf-8")
        state._locked_regressions[("Cargo.toml", "test_regression_lock")] = {
            "path": "tests/test_regression_lock.rs", "name": "test_regression_lock", "sha256": "abc",
        }
        state._reproduction_notes[(Path("Cargo.toml"), "test_regression_lock")] = "environment/lockfile blocker: lock file version 4"
        ver_tools, _ = ma._make_handoff_tools("verifier", state, {"_last_det_qa": {}}, {})
        ok_dec = ver_tools[0].invoke({"decision": "APPROVE", "summary": "verified by inspection"})
        assert "QA decision recorded: APPROVE" in ok_dec
        state._locked_regressions.clear()

        # 4. Clean deterministic QA bypasses verifier LLM when paired_red_green + smoke pass
        prompts_mod = SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver")
        roles_seen = []

        def fake_run_role(role, *a, **kw):
            roles_seen.append(role)
            if role == "navigator":
                return {
                    "summary": "bug in lib",
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
                    "reproduction_status": "runtime_failure",
                    "needs_architecture_planning": False,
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
                "hygiene": {"patch": "diff --git a/src/lib.rs b/src/lib.rs\n", "doctest_shifts": []},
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
        assert "diff --git a/src/lib.rs b/src/lib.rs" in patch
        assert roles_seen == ["navigator", "fixer"]
    finally:
        state.close()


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

        # 4. submit_for_qa nudges once when recommended_targets exist and none ran
        state.originals[Path("src/lib.rs")] = (b"pub fn bug() -> i32 { 0 }\n", 0o644, 0)
        (state.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
        fix_tools, holder = ma._make_handoff_tools("fixer", state, {
            "reduced_tests": {"recommended_targets": ["test_cli"]},
        }, {})
        sqa = next(t for t in fix_tools if t.name == "submit_for_qa")
        nudge = sqa.invoke({"summary": "fixed"})
        assert "recommended_targets" in nudge and not holder["done"]
        sqa.invoke({"summary": "fixed"})
        assert holder["done"]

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
        assert roles_seen == ["navigator", "suggester", "fixer"]
    finally:
        state.close()


def test_single_test_no_red_lock_and_no_unreproduced_block(monkeypatch, tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    agent_src = Path(__file__).with_name("agent.py").read_text(encoding="utf-8")
    assert 'action="store_true", default=False' in agent_src

    repo = _setup_fake_repo(tmp_path)
    tools, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        # 1. submit_localization_bundle does NOT block when temporary regression test passed on original code
        state.regression_tests.add(Path("tests/test_regression_orig.rs"))
        (state.root / "tests").mkdir(exist_ok=True)
        (state.root / "tests" / "test_regression_orig.rs").write_text("#[test] fn t() {}\n", encoding="utf-8")
        state._passed_regressions.add((Path("Cargo.toml"), "test_regression_orig"))
        nav_tools, holder = ma._make_handoff_tools("navigator", state, {"issue_contract": {}}, {"calls_remaining_in_stage": 5})
        ok_nav = nav_tools[0].invoke({
            "summary": "bug in lib",
            "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "symbol": "bug"}]}],
        })
        assert "LocalizationBundle recorded" in ok_nav and holder["done"]

        # 2. deterministic_qa_node does NOT bounce on passed_on_original and bypasses verifier when verified + smoke pass
        prompts_mod = SimpleNamespace(NAVIGATOR_PROMPT="nav", SUGGESTER_PROMPT="sug", FIXER_PROMPT="fix", VERIFIER_PROMPT="ver")
        roles_seen = []

        def fake_run_role(role, *a, **kw):
            roles_seen.append(role)
            if role == "navigator":
                return {
                    "summary": "bug in lib",
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "h", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "role": "root_candidate"}]}],
                    "reproduction_status": "not_reproduced",
                    "needs_architecture_planning": False,
                }, "handoff"
            if role == "fixer":
                return {"action": "qa", "summary": "fixed"}, "handoff"
            raise AssertionError(f"unexpected role {role}")

        monkeypatch.setattr(ma, "_run_role_agent", fake_run_role)
        monkeypatch.setattr(ma, "_extract_selected_source_paths", lambda st: [Path("src/lib.rs")])
        monkeypatch.setattr(state, "verified", lambda: True)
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
                "reproduction": "unverified",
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


def test_budget_rebalance_parallel_read_turns_and_contract_extraction(monkeypatch, tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. Stage budgets give Fixer majority share at API_LIMIT=200 and None
    b200 = ma.allocate_stage_budgets(200)
    assert b200["fixer_attempt_cap"] == 70
    assert b200["navigator_cap"] == 20
    assert b200["suggester_cap"] == 8
    assert b200["verifier_cap"] == 8
    assert b200["fixer_attempt_cap"] > b200["navigator_cap"]

    b_none = ma.allocate_stage_budgets(None)
    assert b_none["fixer_attempt_cap"] == 65 and b_none["navigator_cap"] == 20

    # 2. Issue contract improvements: plural lifetimes, backticked lifetime, title CamelCase, log filter
    issue = (
        "Remove unneeded lifetimes from AssetServer::load\n"
        "Also remove `'a` lifetime, copy existing tests, ignore:\n"
        "DEBUG|grep_regex|crates/core/args.rs:527: noisy log line\n"
        "Real target is in `crates/asset/src/server.rs`."
    )
    c = ma.extract_issue_contract(issue)
    assert c["signals"]["mentions_trait_or_lifetime"] is True
    assert c["signals"]["mentions_test_change"] is True
    assert "AssetServer" in c["requested_symbols"]
    assert "crates/asset/src/server.rs" in c["referenced_files"]
    assert "crates/core/args.rs" not in c["referenced_files"]

    # 3. Parallel read_lines across 3 API turns must NOT auto-escalate; 7 distinct read-only turns DO
    repo = _setup_fake_repo(tmp_path)
    (repo / "src" / "lib.rs").write_text(
        "\n".join(f"pub fn f{i}() -> i32 {{ {i} }}" for i in range(1, 35)) + "\n",
        encoding="utf-8",
    )
    tlist, state = tools_mod.make_tools(repo, post_strip_check=False)
    try:
        tmap = {t.name: t for t in tlist}
        fake_client = SimpleNamespace(calls_made=1)
        activity = {"files_read": [], "symbols_queried": []}
        wrapped = ma._wrap_tools_for_role(
            "fixer", tmap, {"read_lines", "edit_file"}, [], {"done": False},
            state, fake_client, 1, 50, activity, auto_escalate_on_stuck=True, blackboard={},
        )
        wmap = {t.name: t for t in wrapped}
        # 3 API turns * 4 unique non-overlapping read_lines = 12 read calls, only 3 read-only turns
        line_cursor = 1
        for turn in range(1, 4):
            fake_client.calls_made = turn
            for _ in range(4):
                out = wmap["read_lines"].invoke({"path": "src/lib.rs", "start_line": line_cursor, "end_line": line_cursor + 1})
                assert "Pacing warning" not in out
                line_cursor += 2
        assert activity["read_only_turns"] == 3
        assert activity["read_only_streak"] == 12

        # Turns 4..6 pass (turn 5 triggers pacing warning), turn 7 triggers _AutoEscalate
        for turn in range(4, 7):
            fake_client.calls_made = turn
            out = wmap["read_lines"].invoke({"path": "src/lib.rs", "start_line": turn * 3, "end_line": turn * 3})
            if turn >= 5:
                assert "Pacing warning" in out
        fake_client.calls_made = 7
        with pytest.raises(ma._AutoEscalate) as exc_info:
            wmap["read_lines"].invoke({"path": "src/lib.rs", "start_line": 30, "end_line": 31})
        assert exc_info.value.detail["read_only_turns"] == 7
        assert ma._classify_failure_route(exc_info.value.reason) == "architect"
    finally:
        state.close()


def test_deterministic_qa_skips_unrelated_doctest_and_scoped_impact_surface(monkeypatch, tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    repo = tmp_path / "doc_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "doc_demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "/// ```\n/// let x = 1;\n/// ```\n"
        "pub fn bug() -> i32 { 0 }\n"
        "pub fn unrelated() -> i32 { 2 }\n",
        encoding="utf-8",
    )
    (repo / "src" / "caller.rs").write_text("pub fn use_unrel() -> i32 { crate::unrelated() }\n", encoding="utf-8")
    _, state = tools_mod.make_tools(repo, post_strip_check=False, require_reproduction=False)
    try:
        # 1. Scoped impact surface from localization chains excludes callers of untouched unrelated()
        chains = [{"chain_id": "C1", "nodes": [{"path": "src/lib.rs", "symbol": "bug", "line": 4, "role": "root_candidate"}]}]
        imp = ma._build_impact_prompt_block(state, [Path("src/lib.rs")], chains=chains)
        assert "use_unrel" not in imp

        # 2. run_deterministic_qa_checks skips `cargo test --doc` on line-neutral code-only edit
        state.originals[Path("src/lib.rs")] = ((state.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
        (state.root / "src" / "lib.rs").write_text(
            "/// ```\n/// let x = 1;\n/// ```\n"
            "pub fn bug() -> i32 { 1 }\n"
            "pub fn unrelated() -> i32 { 2 }\n",
            encoding="utf-8",
        )
        state._selected_paths = [Path("src/lib.rs")]
        state.pass_test(state.start_test(), manifest_path="Cargo.toml", lib=True)
        import subprocess
        doc_cmds = []
        orig_run = subprocess.run
        def spy_run(cmd, *a, **kw):
            if isinstance(cmd, list) and "--doc" in cmd:
                doc_cmds.append(cmd)
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return orig_run(cmd, *a, **kw)
        monkeypatch.setattr(subprocess, "run", spy_run)
        monkeypatch.setattr(state, "run_existing_test_smoke", lambda *a, **kw: [])
        res = ma.run_deterministic_qa_checks(state, ma.extract_issue_contract("Fix `bug`"), run_doctest_on_shift=True)
        assert res["ok"] is True
        assert res["doctest_status"] == "not_run"
        assert doc_cmds == []
    finally:
        state.close()


def test_horizontal_routing_granularity_and_scope_inventory(tmp_path):
    ma = _load("multi_agent")
    tools_mod = _load("tools")

    # 1. Existing CLI usage in bug prose must not trip mentions_cli_or_additive_flag
    rg_contract = ma.extract_issue_contract("Adding --replace to a --multiline search can expand what content is matched")
    assert rg_contract["signals"]["mentions_cli_or_additive_flag"] is False
    assert ma.extract_issue_contract("Add `--overwrite` flag to `Args`")["signals"]["mentions_cli_or_additive_flag"] is True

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
        assert route_bin == "planned"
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
        assert bb_lt["issue_contract"]["signals"]["mentions_lifetime_cleanup"] is True
        route_lt, lt_reasons = ma.route_after_navigation(bb_lt, st_lt)
        assert route_lt == "planned"
        assert any("lifetime" in r for r in lt_reasons)
        assert bb_lt.get("scope_audit_mode") == "lifetime"
        assert "src/loader.rs" in (bb_lt.get("horizontal_scope_text") or "")
        assert "AssetLoader" in (bb_lt.get("horizontal_scope_text") or "")
    finally:
        st_lt.close()
