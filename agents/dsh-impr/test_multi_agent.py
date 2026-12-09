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
        states.append(s)
        return t, s

    monkeypatch.setattr(agent_mod, "make_tools", cap_make_tools)
    monkeypatch.setattr(agent_mod, "ChatOpenAI", Mock())

    def fake_create_agent(model, tools, system_prompt):
        tmap = {t.name: t for t in tools}
        if "**Navigator** agent" in system_prompt:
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
                tmap["submit_localization_bundle"].invoke({
                    "summary": "bug in src/lib.rs",
                    "candidate_chains": [{"chain_id": "C1", "hypothesis": "wrong return", "nodes": [{"path": "src/lib.rs", "symbol": "bug"}]}],
                })
            elif role == "fixer":
                assert "generate_patch" not in tmap
                tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn bug() -> i32 { 0 }", "new_text": "pub fn bug() -> i32 { 1 }"})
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
        states.append(s)
        return t, s

    monkeypatch.setattr(agent_mod, "make_tools", cap_make_tools)
    monkeypatch.setattr(agent_mod, "ChatOpenAI", Mock())

    fixer_runs = {"n": 0}
    verifier_runs = {"n": 0}

    def fake_create_agent(model, tools, system_prompt):
        tmap = {t.name: t for t in tools}
        if "**Navigator** agent" in system_prompt:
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
                tmap["submit_localization_bundle"].invoke({
                    "summary": "need new method",
                    "candidate_chains": [
                        {"chain_id": "C1", "hypothesis": "h1", "nodes": [{"path": "src/lib.rs", "symbol": "bug"}]},
                            {"chain_id": "C2", "hypothesis": "h2", "nodes": [{"path": "src/other.rs", "symbol": "bug"}]},
                    ],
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
                    tmap["submit_for_qa"].invoke({"summary": "added opt variant"})
                else:
                    # Attempt 3 fixes QA objection
                    assert "plan_conflicts" in inputs["messages"][-1]["content"]
                    assert "forbidden_edits" in inputs["messages"][-1]["content"]
                    tmap["edit_file"].invoke({"path": "src/lib.rs", "old_text": "pub fn timestamp_micros_opt() -> i32 { 1 }", "new_text": "pub fn timestamp_micros() -> i32 { 1 }"})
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
    t_nockg, st_nockg = tools_mod.make_tools(repo, post_strip_check=False, enable_ckg=False)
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
    t_full, st_full = tools_mod.make_tools(repo, post_strip_check=False, enable_ckg=True)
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


def test_ablation_topologies_single_pass_routing_and_advisory_qa(monkeypatch, tmp_path):
    agent_mod = _load("agent")
    ma = agent_mod._multi_agent
    prompts_mod = agent_mod._prompts
    tools_mod = agent_mod.load_locate_module("tools.py")
    contracts_mod = agent_mod.load_locate_module("orchestration/contracts_and_routing.py")
    entry_mod = agent_mod.load_locate_module("orchestration/entry_routing.py")
    cfg_mod = agent_mod.load_locate_module("config.py")
    qa_mod = agent_mod.load_locate_module("orchestration/qa_checks.py")

    # 1. Single-pass route_after_navigation during _init_direct_fixer_state
    repo1 = tmp_path / "r_single_pass"
    (repo1 / "src").mkdir(parents=True)
    (repo1 / "Cargo.toml").write_text('[package]\nname = "sp"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo1 / "src" / "a.rs").write_text("pub fn helper() -> i32 { 1 }\n", encoding="utf-8")
    (repo1 / "src" / "b.rs").write_text("pub fn caller() -> i32 { crate::a::helper() }\n", encoding="utf-8")
    (repo1 / "src" / "lib.rs").write_text("pub mod a;\npub mod b;\n", encoding="utf-8")
    tl1, st1 = tools_mod.make_tools(repo1, post_strip_check=False)
    try:
        route_calls = [0]
        orig_route = contracts_mod.route_after_navigation

        def counting_route(*a, **kw):
            route_calls[0] += 1
            return orig_route(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(contracts_mod, "route_after_navigation", counting_route)
            ctx1 = entry_mod._init_orchestration_ctx(
                repo1, "Fix helper in src/a.rs", "m", "k", None,
                tools=tl1, state=st1, client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=80),
                trace=None, max_api_calls=80, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=prompts_mod, role_callback_cls=None,
                skip_initial_navigator=True,
                ablation=cfg_mod.AblationConfig(topology="adaptive"),
            )
            entry_mod._init_direct_fixer_state(ctx1)
        assert route_calls[0] == 1
        assert "src/b.rs" in (ctx1.blackboard.get("ckg_impact_consumers") or [])
    finally:
        st1.close()

    # 2. topology="single" uses full budget, fixer + rust_check tools, skips navigator/suggester/verifier
    repo2 = tmp_path / "r_single_topo"
    (repo2 / "src").mkdir(parents=True)
    (repo2 / "Cargo.toml").write_text('[package]\nname = "s1"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo2 / "src" / "lib.rs").write_text("pub fn compute_alpha() -> i32 { 1 }\npub fn other_beta() -> i32 { 0 }\n", encoding="utf-8")
    tl2, st2 = tools_mod.make_tools(repo2, post_strip_check=False)
    try:
        seen_roles = []
        seen_fix_tools = []
        seen_prompts = []
        t2 = {t.name: t for t in tl2}

        def fake_fixer_single(system_prompt, prompt, tools, holder, **kw):
            seen_roles.append("fixer")
            seen_fix_tools.extend(t.name for t in tools)
            seen_prompts.append((system_prompt, prompt))
            t2["edit_file"].invoke({"path": "src/lib.rs", "old_text": "{ 1 }", "new_text": "{ 2 }"})
            return {"action": "qa", "summary": "fixed"}, "handoff"

        with monkeypatch.context() as mp:
            mp.setattr(ma, "_run_scheduled_fixer", fake_fixer_single)
            mp.setattr(st2, "run_post_strip_check", lambda *a, **kw: {"status": "passed", "warnings": []})
            mp.setattr(st2, "run_existing_test_smoke", lambda *a, **kw: [{"target": "lib", "status": "passed"}])
            out_single = ma.run_graph_agent(
                repo2, "Fix compute_alpha in src/lib.rs", "m", "k",
                tools=tl2, state=st2, client=SimpleNamespace(_calls_made=0, _max_calls=90, remaining_calls=90),
                max_api_calls=90, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=prompts_mod,
                skip_initial_navigator=True,
                ablation=cfg_mod.AblationConfig(topology="single"),
            )
        assert "pub fn compute_alpha() -> i32 { 2 }" in out_single
        assert seen_roles == ["fixer"]
        assert {"cargo_check", "rust_error_explain", "cargo_workspace", "inspect_rust_neighborhood"} <= set(seen_fix_tools)
        sys_p_single, user_p_single = seen_prompts[0]
        assert sys_p_single == prompts_mod.SINGLE_AGENT_PROMPT
        assert "escalate_for_replan" not in sys_p_single and "escalate_for_replan" not in user_p_single
        assert "Repair Handoff Card" not in user_p_single
        assert "Unverified Static Candidates" in user_p_single
    finally:
        st2.close()

    # 3. topology="fixed" forces navigator -> suggester even for simple single-file fast fix
    repo3 = tmp_path / "r_fixed_topo"
    (repo3 / "src").mkdir(parents=True)
    (repo3 / "Cargo.toml").write_text('[package]\nname = "fx"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo3 / "src" / "lib.rs").write_text("pub fn v() -> i32 { 1 }\n", encoding="utf-8")
    tl3, st3 = tools_mod.make_tools(repo3, post_strip_check=False)
    try:
        roles_fx = []
        t3 = {t.name: t for t in tl3}

        def fake_role_fx(role, *a, **kw):
            roles_fx.append(role)
            if role == "navigator":
                return {
                    "action": "handoff",
                    "summary": "loc",
                    "candidate_chains": [{
                        "chain_id": "C1",
                        "hypothesis": "h",
                        "nodes": [{"path": "src/lib.rs", "symbol": "v", "kind": "fn", "role": "root_candidate"}],
                    }],
                    "requested_apis": [],
                    "new_public_apis": [],
                    "task_kind": "bug_fix",
                    "needs_architecture_planning": False,
                }, "handoff"
            if role == "suggester":
                return {
                    "action": "plan",
                    "selected_chain_id": "C1",
                    "arbitration_rationale": "plan",
                    "ordered_edits": [{"file": "src/lib.rs", "action": "modify", "description": "change 1 to 2"}],
                }, "handoff"
            return {"decision": "APPROVE", "summary": "ok"}, "handoff"

        def fake_fix_fx(system_prompt, prompt, tools, holder, **kw):
            roles_fx.append("fixer")
            t3["edit_file"].invoke({"path": "src/lib.rs", "old_text": "1", "new_text": "2"})
            return {"action": "qa", "summary": "done"}, "handoff"

        with monkeypatch.context() as mp:
            mp.setattr(ma, "_run_role_agent", fake_role_fx)
            mp.setattr(ma, "_run_scheduled_fixer", fake_fix_fx)
            mp.setattr(st3, "run_post_strip_check", lambda *a, **kw: {"status": "passed", "warnings": []})
            mp.setattr(st3, "run_existing_test_smoke", lambda *a, **kw: [{"target": "lib", "status": "passed"}])
            out_fx = ma.run_graph_agent(
                repo3, "Fix v in src/lib.rs", "m", "k",
                tools=tl3, state=st3, client=SimpleNamespace(_calls_made=0, _max_calls=90, remaining_calls=90),
                max_api_calls=90, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=prompts_mod,
                skip_initial_navigator=False,
                ablation=cfg_mod.AblationConfig(topology="fixed", verifier_probe_enabled=False),
            )
        assert "pub fn v() -> i32 { 2 }" in out_fx
        assert roles_fx[:3] == ["navigator", "suggester", "fixer"]
    finally:
        st3.close()

    # 4. uncompiled_field_errors and mod_test_import_gaps are advisory warnings, not blocking rejections
    repo4 = tmp_path / "r_advisory_qa"
    (repo4 / "src").mkdir(parents=True)
    (repo4 / "Cargo.toml").write_text('[package]\nname = "adv"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo4 / "src" / "lib.rs").write_text(
        "pub struct Foo { pub x: i32 }\npub fn build() -> Foo { Foo { x: 1 } }\n#[cfg(test)]\nmod tests { use super::*; #[test] fn t() { assert_eq!(build().x, 1); } }\n",
        encoding="utf-8",
    )
    tl4, st4 = tools_mod.make_tools(repo4, post_strip_check=True)
    try:
        {t.name: t for t in tl4}["edit_file"].invoke({
            "path": "src/lib.rs",
            "old_text": "pub fn build() -> Foo { Foo { x: 1 } }",
            "new_text": "pub fn build() -> Foo { Foo { x: 2 } }",
        })
        with monkeypatch.context() as mp:
            mp.setattr(st4, "run_post_strip_check", lambda *a, **kw: {"status": "failed", "warnings": ["compile failed"]})
            mp.setattr(st4, "run_existing_test_smoke", lambda *a, **kw: [{"target": "lib", "status": "passed"}])
            det = qa_mod.run_deterministic_qa_checks(st4, {}, blackboard={})
        assert det["ok"] is True
        assert any("compile failed" in w for w in det["submission_gate_warnings"])
    finally:
        st4.close()


def test_p0_p1_routing_calibration_env_stall_and_wrapper_detection(tmp_path, monkeypatch):
    """Verify P0+P1 routing fixes: sibling filtering, trait-body vs marker-bound fanout, multi-file planned, no step-0 suggester, persistent total retry counter, env-probe stall stop, and *_with_* wrapper audit."""
    agent_mod = _load("agent")
    ma = _load("multi_agent")
    tools_mod = _load("tools")
    contracts_mod = agent_mod.load_locate_module("orchestration/contracts_and_routing.py")
    entry_mod = agent_mod.load_locate_module("orchestration/entry_routing.py")
    bb_views = agent_mod.load_locate_module("orchestration/blackboard_views.py")
    audits_mod = agent_mod.load_locate_module("orchestration/qa/static_audits.py")

    # 1. Generic traits (Debug/Clone) and bare 'implementations' do not inflate siblings;
    #    default-body trait fn (Buf::get_int) stays fast while marker trait bounds (Pod) & 3+ files route planned.
    repo = tmp_path / "p0_routing"
    (repo / "src" / "rules").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "p0_routing"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "lib.rs").write_text(
        "pub mod rules;\npub mod buf;\npub mod pod;\npub mod c1;\npub mod c2;\npub mod c3;\n",
        encoding="utf-8",
    )
    (repo / "src" / "rules" / "mod.rs").write_text("pub mod r0;\npub mod r1;\npub mod r2;\n", encoding="utf-8")
    for idx in range(3):
        (repo / "src" / "rules" / f"r{idx}.rs").write_text(
            f"#[derive(Debug, Clone)]\npub struct Rule{idx};\n", encoding="utf-8"
        )
    (repo / "src" / "buf.rs").write_text(
        "pub trait Buf {\n"
        "    fn remaining(&self) -> usize;\n"
        "    fn get_int(&mut self, n: usize) -> i64 {\n"
        "        let _ = n;\n"
        "        0\n"
        "    }\n"
        "}\n"
        "pub struct S1;\nimpl Buf for S1 { fn remaining(&self) -> usize { 0 } }\n",
        encoding="utf-8",
    )
    (repo / "src" / "pod.rs").write_text("pub unsafe trait Pod: Copy {}\n", encoding="utf-8")
    for idx in (1, 2, 3):
        (repo / "src" / f"c{idx}.rs").write_text(
            f"use crate::buf::Buf;\nuse crate::pod::Pod;\n"
            f"pub struct Holder{idx};\n"
            f"impl Buf for Holder{idx} {{ fn remaining(&self) -> usize {{ {idx} }} }}\n"
            f"pub fn use_pod_{idx}<T: Pod>(_v: T) {{}}\n",
            encoding="utf-8",
        )
    tl, st = tools_mod.make_tools(repo, post_strip_check=False, enable_ckg=True)
    try:
        # 1a. Generic Debug/Clone + bare 'implementations' -> no sibling sweep
        sibs = contracts_mod._collect_horizontal_sibling_candidates(
            st.ckg, {"src/rules/r0.rs"}, [], "Bug across existing implementations of rule"
        )
        assert sibs == []

        # 1b. Issue mentioning Buf::get_int localized to get_int (has_body=True) -> fast
        bb_buf = {
            "ckg_enabled": True,
            "issue_text": "Fix `Buf::get_int` sign extension across implementations",
            "issue_contract": {"requested_symbols": ["Buf::get_int"], "referenced_files": []},
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [{"path": "src/buf.rs", "symbol": "Buf::get_int", "line_start": 3, "line_end": 6, "role": "root_candidate"}],
                }],
            },
        }
        route_buf, reasons_buf = contracts_mod.route_after_navigation(bb_buf, st, preload_excerpts=False)
        assert route_buf == "fast", reasons_buf

        # 1c. Marker trait Pod localized -> generic bound consumers c1/c2/c3 trigger planned
        bb_pod = {
            "ckg_enabled": True,
            "issue_text": "Support `Pod` safely",
            "issue_contract": {"requested_symbols": ["Pod"], "referenced_files": []},
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [{"path": "src/pod.rs", "symbol": "Pod", "role": "root_candidate"}],
                }],
            },
        }
        route_pod, reasons_pod = contracts_mod.route_after_navigation(bb_pod, st, preload_excerpts=False)
        assert route_pod == "planned" and any("wide-fanout trait contract" in r for r in reasons_pod), reasons_pod

        # 1d. 3 core files stay fast; 5+ core files -> planned even without trait coupling
        bb_multi = {
            "ckg_enabled": True,
            "issue_text": "Fix behavior",
            "issue_contract": {"requested_symbols": [], "referenced_files": []},
            "localization": {
                "candidate_chains": [{
                    "chain_id": "C1",
                    "nodes": [
                        {"path": "src/c1.rs", "role": "root_candidate"},
                        {"path": "src/c2.rs", "role": "root_candidate"},
                        {"path": "src/c3.rs", "role": "root_candidate"},
                    ],
                }],
                "unresolved_chain_ids": ["C1", "C2"],
            },
        }
        route_multi, reasons_multi = contracts_mod.route_after_navigation(bb_multi, st, preload_excerpts=False)
        assert route_multi == "fast", reasons_multi
        bb_multi["localization"]["candidate_chains"][0]["nodes"].extend([
            {"path": "src/c4.rs", "role": "root_candidate"},
            {"path": "src/c5.rs", "role": "root_candidate"},
        ])
        route_multi5, reasons_multi5 = contracts_mod.route_after_navigation(bb_multi, st, preload_excerpts=False)
        assert route_multi5 == "planned" and any("multi-file localized root cause" in r for r in reasons_multi5)

        # 1e. Step-0 entry never jumps straight to suggester when planned; strong single-file + panic enters fixer
        ctx_entry = SimpleNamespace(
            state=st,
            issue="Panic in `use_pod_1` when called",
            issue_contract={"requested_symbols": ["use_pod_1"], "referenced_files": []},
            blackboard={"ckg_enabled": True, "reduced_tests": {"direct_count": 1, "impact_count": 1}},
            ckg_enabled=True,
        )
        ent_planned, _ = entry_mod._select_initial_entry_node(
            ctx_entry, [{"exact_name_match": True, "top_margin": 3.0, "rrf_score": 0.03}], [],
            precomputed_route=("planned", ["multi-file"]),
        )
        assert ent_planned == "navigator"
        ent_fast, _ = entry_mod._select_initial_entry_node(
            ctx_entry, [{"exact_name_match": True, "top_margin": 3.0, "rrf_score": 0.03}],
            [{"chain_id": "C1", "nodes": [{"path": "src/c1.rs"}]}],
            precomputed_route=("fast", ["localized repair within fast-path thresholds"]),
        )
        assert ent_fast == "fixer"
    finally:
        st.close()

    # 2. _det_qa_total_retries persists across reset_det_qa_round_counters;
    #    _resolve_escalation_target caps relocalize at 1; _classify_failure_route routes breaking-API issues to architect;
    #    _diff_adds_public_api ignores private helper delegation while catching new pub fn.
    assert "_det_qa_total_retries" not in bb_views.DET_QA_ROUND_COUNTER_KEYS
    bb_cnt = {"_det_qa_total_retries": 2, "_det_qa_round_retries": 2}
    bb_views.reset_det_qa_round_counters(bb_cnt)
    assert bb_cnt["_det_qa_total_retries"] == 2 and bb_cnt["_det_qa_round_retries"] == 0

    ctx_esc = SimpleNamespace(blackboard={"relocalize_count": 1, "last_relocalize_unchanged": False, "replan_count": 0}, candidate_policy=None, state=None)
    assert ma._ctx._resolve_escalation_target(ctx_esc, "navigator") == ("architect", "suggester")
    assert ma._ctx._classify_failure_route("unrequested breaking change in public API", {}, prefer_navigator_on_stall=True) == "architect"

    helper_diff = (
        "diff --git a/src/lib.rs b/src/lib.rs\n"
        "--- a/src/lib.rs\n"
        "+++ b/src/lib.rs\n"
        "@@ -1,3 +1,6 @@\n"
        "-fn parse_section(x: u32) -> u32 {\n"
        "+fn parse_section(x: u32) -> u32 {\n"
        "+    parse_section_with_size(x, 0)\n"
        "+}\n"
        "+fn parse_section_with_size(x: u32, _sz: u64) -> u32 {\n"
        "     x\n"
        " }\n"
    )
    assert audits_mod._diff_adds_public_api(helper_diff) is False
    pub_diff = helper_diff + "+pub fn exposed_api() -> u32 { 1 }\n"
    assert audits_mod._diff_adds_public_api(pub_diff) is True

    # 3. Environment-blocked probe on round 0 converges immediately without multi-round DetQA<->Verifier loop
    repo_env = tmp_path / "env_stall"
    repo_env.mkdir()
    r_env = _setup_fake_repo(repo_env)
    tl_env, st_env = tools_mod.make_tools(r_env, post_strip_check=False)
    try:
        prompts_mod = SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v")
        roles_env = []

        def fake_role_env(role, sys_p, up, role_tools, holder, *a, **kw):
            roles_env.append(role)
            tmap_e = {t.name: t for t in role_tools}
            if role == "navigator":
                return {
                    "summary": "in lib",
                    "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/lib.rs", "role": "root_candidate"}]}],
                }, "handoff"
            if role == "fixer":
                st_env.originals[Path("src/lib.rs")] = ((st_env.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
                (st_env.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 1 }\n", encoding="utf-8")
                return {"action": "qa", "summary": "fixed"}, "handoff"
            if role == "verifier":
                tmap_e["verifier_probe"].invoke({"probe_type": "assertion", "assertion_code": "#[test] fn p() {}"})
                return {
                    "decision": "REJECT",
                    "summary": "probe failed due to read-only cache",
                    "missing_requirements": ["compile and run targeted probe"],
                    "objections": ["unverified probe"],
                }, "handoff"
            raise AssertionError(f"unexpected role {role}")

        orig_probe_tool = next(t for t in tl_env if t.name == "verifier_probe")
        with monkeypatch.context() as mp:
            mp.setattr(orig_probe_tool, "func", lambda **pkw: json.dumps({
                "probe_type": "assertion",
                "status": "failed",
                "tests_failed": 0,
                "output_tail": "error: Read-only file system (os error 30)",
            }))
            mp.setattr(ma, "_run_role_agent", fake_role_env)
            mp.setattr(ma, "run_deterministic_qa_checks", lambda _s, _c, **kw: {
                "ok": True, "reason": "", "selected": [Path("src/lib.rs")],
                "hygiene": {"patch": st_env.build_patch([Path("src/lib.rs")])},
                "missing_contract_apis": [], "existing_test_failures": [],
                "added_inline_tests": [], "modified_inline_tests": [],
                "post_strip_status": "passed",
                "existing_test_smoke": [], "untested_integration_targets": [],
                "sibling_pattern_matches": [], "mod_test_import_gaps": [],
            })
            out_env = ma.run_graph_agent(
                r_env, "Fix bug", "m", "k",
                tools=tl_env, state=st_env, client=SimpleNamespace(_calls_made=0, _max_calls=80, remaining_calls=60),
                max_api_calls=80, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None, prompts_mod=prompts_mod,
            )
        assert "pub fn bug() -> i32 { 1 }" in out_env
        assert roles_env == ["navigator", "fixer", "verifier"]
    finally:
        st_env.close()


def test_verifier_probe_circuit_breaker_dispute_and_testability(tmp_path, monkeypatch):
    """Verify probe compile-defect circuit breaker, vacuous_pass gate, symmetric probe_dispute convergence, and external_assertion_exempt."""
    agent_mod = _load("agent")
    tools_mod = _load("tools")
    role_mod = agent_mod.load_locate_module("orchestration/role_tools_and_llm.py")
    det_node = agent_mod.load_locate_module("orchestration/nodes/det_qa_node.py")
    ver_node = agent_mod.load_locate_module("orchestration/nodes/verifier_node.py")
    pt_mod = agent_mod.load_locate_module("orchestration/prompts_and_telemetry.py")
    validators_mod = agent_mod.load_locate_module("orchestration/handoff_validators.py")

    repo = tmp_path / "sym_arb"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "sym_arb"\nversion = "0.1.0"\n', encoding="utf-8")
    orig_src = (
        "pub(crate) fn hidden_step(x: i32) -> i32 {\n    x + 1\n}\n\n"
        "pub fn public_api(x: i32) -> i32 {\n    hidden_step(x)\n}\n"
    )
    (repo / "src" / "lib.rs").write_text(orig_src, encoding="utf-8")
    tl, st = tools_mod.make_tools(repo, post_strip_check=False, enable_ckg=True)
    try:
        tools_by_name = {t.name: t for t in tl}
        # 1. Testability-aware exemption: pub(crate)-only edit -> exempt; pub edit -> not exempt
        st.originals[Path("src/lib.rs")] = (orig_src.encode("utf-8"), 0o644, 0)
        (st.root / "src" / "lib.rs").write_text(orig_src.replace("x + 1", "x + 2"), encoding="utf-8")
        ctx_ckg = SimpleNamespace(state=st, ckg_enabled=True)
        ex_priv, reason_priv = det_node._assess_external_assertion_exempt(ctx_ckg, {"src/lib.rs"}, False)
        assert ex_priv is True and reason_priv == "modified_items_not_externally_pub"

        (st.root / "src" / "lib.rs").write_text(orig_src.replace("hidden_step(x)", "hidden_step(x) + 1"), encoding="utf-8")
        ex_pub, _ = det_node._assess_external_assertion_exempt(ctx_ckg, {"src/lib.rs"}, False)
        assert ex_pub is False

        ex_pm, reason_pm = det_node._assess_external_assertion_exempt(ctx_ckg, {"src/lib.rs"}, True)
        assert ex_pm is True and reason_pm == "proc_macro_crate"

        # 2. Probe compile-defect circuit breaker trips after 2 compile failures; cannot REJECT solely on compile defects
        probe_calls = {"n": 0}
        orig_probe = tools_by_name["verifier_probe"]
        ver_act = {"files_read": [], "symbols_queried": []}
        bb = {
            "issue_contract": {},
            "verifier_probe_enabled": True,
            "_last_det_qa": {
                "ok": True,
                "selected": [Path("src/lib.rs")],
                "missing_contract_apis": [],
                "existing_test_failures": [],
                "existing_test_smoke": [{"target": "lib", "status": "passed"}],
                "executed_test_targets": [],
                "added_inline_tests": [],
                "modified_inline_tests": [],
                "sibling_pattern_matches": [],
            },
        }
        ver_handoff, ver_holder = role_mod._make_handoff_tools("verifier", st, bb, ver_act)
        client = SimpleNamespace(_calls_made=0, _max_calls=50, remaining_calls=40)
        with monkeypatch.context() as mp:
            def fake_compile_defect(**_kw):
                probe_calls["n"] += 1
                return json.dumps({
                    "probe_type": "assertion",
                    "status": "failed",
                    "tests_passed": 0,
                    "tests_failed": 0,
                    "probe_compile_defect": True,
                    "differential_quadrant": "probe_compile_defect",
                })
            mp.setattr(orig_probe, "func", fake_compile_defect)
            wrapped_ver = {
                t.name: t
                for t in role_mod._wrap_tools_for_role(
                    "verifier", tools_by_name, ["read_file", "verifier_probe"],
                    ver_handoff, ver_holder, st, client, 0, 6, ver_act, blackboard=bb,
                )
            }
            out1 = wrapped_ver["verifier_probe"].invoke({"probe_type": "assertion", "assertion_code": "bad1"})
            out2 = wrapped_ver["verifier_probe"].invoke({"probe_type": "assertion", "assertion_code": "bad2"})
            out3 = wrapped_ver["verifier_probe"].invoke({"probe_type": "assertion", "assertion_code": "bad3"})
            assert probe_calls["n"] == 2
            assert "1/2 compile failures" in out1 and "circuit breaker tripped" in out2
            assert json.loads(out3)["status"] == "circuit_open"

            rej_msg = wrapped_ver["submit_qa_decision"].invoke({
                "decision": "REJECT",
                "summary": "probe failed to compile",
                "objections": ["probe compile error"],
            })
            assert "probe compile/visibility defect" in rej_msg and not ver_holder["done"]

            app_msg = wrapped_ver["submit_qa_decision"].invoke({
                "decision": "APPROVE",
                "summary": "production patch compiles and existing tests pass",
            })
            assert "APPROVE" in app_msg and ver_holder["done"]

        # 3. vacuous_pass assertion probe cannot clear missing_contract_apis on APPROVE
        vac_act = {
            "files_read": [], "symbols_queried": [],
            "probe_results": [{
                "probe_type": "assertion", "status": "passed", "tests_passed": 1, "tests_failed": 0,
                "baseline_status": "passed_on_baseline", "differential_quadrant": "vacuous_pass",
            }],
        }
        vac_bb = {
            "issue_contract": {},
            "verifier_probe_enabled": True,
            "_last_det_qa": {"ok": True, "selected": [Path("src/lib.rs")], "missing_contract_apis": ["new_api"]},
        }
        vac_svc = validators_mod.VerifierHandoffService(st, vac_bb, vac_act, {"done": False, "payload": None})
        vac_err = vac_svc._validate_approve()
        assert vac_err is not None and "new_api" in vac_err

        # 4. Symmetric probe_dispute: Fixer submits dispute -> Verifier sees it -> single-round convergence for dual_fail, NOT for induced_regression
        fix_holder = {"done": False, "payload": None}
        fix_bb = {"issue_contract": {}, "qa_history": []}
        fix_svc = validators_mod.FixerHandoffService(
            st, fix_bb, {"files_read": []}, fix_holder, allow_escalate=False, coordinator=None,
        )
        fix_svc.submit_for_qa("Patch matches issue contract.", probe_dispute="Probe asserted 99 but issue asks for x+2.")
        assert "Probe asserted 99" in fix_bb["probe_dispute"]

        det_ok = {
            "ok": True, "selected": [Path("src/lib.rs")],
            "hygiene": {"patch": st.build_patch([Path("src/lib.rs")])},
            "missing_contract_apis": [], "existing_test_failures": [],
            "added_inline_tests": [], "modified_inline_tests": [],
            "existing_test_smoke": [{"target": "lib", "status": "passed"}],
            "executed_test_targets": [], "external_assertion_exempt": True,
            "external_assertion_exempt_reason": "modified_items_not_externally_pub",
        }
        v_prompt = pt_mod._build_verifier_prompt("Fix bug", {}, det_ok, st, fix_bb)
        assert "Fixer Probe Dispute" in v_prompt and "EXEMPT (modified_items_not_externally_pub" in v_prompt
        fb_txt = pt_mod._format_qa_repair_feedback(
            {"objections": ["probe failed"]},
            round_number=1,
            probe_evidence={"differential_quadrant": "dual_fail", "assertion_code": "assert_eq!(1, 99);", "stdout_tail": "left: 1, right: 99"},
        )
        assert "assert_eq!(1, 99);" in fb_txt and "probe_dispute" in fb_txt

        # Converge on disputed dual_fail with unchanged patch on qa_rounds >= 1
        cur_sig = pt_mod._repair_progress_signature(st)
        fake_trans = lambda _s, _f, to_node, rel, msg, **_kw: (to_node, rel, msg)
        ver_ctx_df = SimpleNamespace(
            state=st, issue="Fix", issue_contract={}, client=client,
            budgets={"verifier_cap": 6, "verifier_reserve": 3},
            blackboard={
                "qa_history": [], "_last_qa_reject_sig": cur_sig,
                "probe_dispute": "Probe asserted wrong constant",
                "_last_ver_probe_failed": True, "_last_ver_probe_regression": False,
            },
            qa_rounds=1, max_qa_rounds=2, escalations_used=0, qa_escalations_used=0,
            qa_escalation_sigs=set(), max_qa_escalations=2,
            cross_role_bounces=0, max_cross_role_bounces=2, trace=None, unit_coordinator=None,
            last_qa_feedback="", fix_session_history=None,
        )
        with monkeypatch.context() as mp:
            mp.setattr(ver_node, "_exec_verifier_step", lambda *_a, **_kw: (
                "REJECT", {"decision": "REJECT", "summary": "still fails probe", "objections": ["probe failed"]}, "completed",
            ))
            res_df = ver_node.run_verifier_node(ver_ctx_df, fake_trans, {"det_qa": det_ok}, "END")
        assert res_df[:2] == ("END", "verifier_converged") and "symmetric probe dispute" in res_df[2]

        # Must NOT converge when probe detected an induced_regression (Base=Pass, Patched=Fail)
        ver_ctx_reg = SimpleNamespace(**{
            **vars(ver_ctx_df),
            "blackboard": {
                "qa_history": [], "_last_qa_reject_sig": cur_sig,
                "probe_dispute": "Trying to dispute regression",
                "_last_ver_probe_failed": True, "_last_ver_probe_regression": True,
            },
            "qa_escalation_sigs": set(),
            "qa_rounds": 1,
        })
        with monkeypatch.context() as mp:
            mp.setattr(ver_node, "_exec_verifier_step", lambda *_a, **_kw: (
                "REJECT", {"decision": "REJECT", "summary": "induced regression", "objections": ["regression"]}, "completed",
            ))
            res_reg = ver_node.run_verifier_node(ver_ctx_reg, fake_trans, {"det_qa": det_ok}, "END")
        assert res_reg[1] != "verifier_converged"
    finally:
        st.close()


def test_p0_p2_wrapup_compression_fallback_contracts_fast_routing_and_role_notices(tmp_path, monkeypatch):
    """Verify P0-P2 fixes: un-truncated guarded history, regression fallback lock, wrapup zero-deadlock, issue contract signals, Fast-Path CKG+cap, single-retrieval Navigator fallback, and role-aware budget notices."""
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    agent_mod = _load("agent")
    ma = agent_mod._multi_agent
    tools_mod = _load("tools")
    contracts_mod = agent_mod.load_locate_module("orchestration/contracts_and_routing.py")
    entry_mod = agent_mod.load_locate_module("orchestration/entry_routing.py")
    role_mod = agent_mod.load_locate_module("orchestration/role_tools_and_llm.py")
    nav_node = agent_mod.load_locate_module("orchestration/nodes/navigator_node.py")
    fix_node = agent_mod.load_locate_module("orchestration/nodes/fixer_node.py")
    validators_mod = agent_mod.load_locate_module("orchestration/handoff_validators.py")

    # P0-1: _make_guarded_llm delegates directly to compress_fn without 900-char len-6 sliding truncation
    seen_msgs = []

    class DummyModel:
        def bind_tools(self, _tools):
            return RunnableLambda(lambda msgs: seen_msgs.append(msgs) or AIMessage(content="ok"))

    long_read = "1: fn keep_me() {}\n" + ("2: let mid = 123;\n" * 80) + "99: fn end_me() {}"
    msgs = [{"role": "user", "content": "issue"}]
    for step in range(5):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"tc{step}", "name": "read_file", "args": {"path": "src/lib.rs"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"tc{step}", "name": "read_file", "content": long_read if step == 0 else "short"})
    guarded = role_mod._make_guarded_llm(
        lambda **_kw: DummyModel(), "m", "k", None,
        SimpleNamespace(_calls_made=0, _max_calls=50, remaining_calls=50),
        lambda m: m, "fixer", 0, 20, 3,
    )
    guarded.bind_tools([]).invoke(msgs)
    assert seen_msgs and seen_msgs[0][2]["content"] == long_read

    # P0-2: run_agent must NOT resurrect a patch via _relaxed_source_patch when fallback blocked regression
    (tmp_path / "fb_block").mkdir()
    repo_fb = _setup_fake_repo(tmp_path / "fb_block")
    orig_make_tools = agent_mod.make_tools
    with monkeypatch.context() as mp:
        def _cap_tools(r, *a, **kw):
            t, s = orig_make_tools(r, *a, **kw)
            s.post_strip_check = False
            s.originals[Path("src/lib.rs")] = ((s.root / "src" / "lib.rs").read_bytes(), 0o644, 0)
            (s.root / "src" / "lib.rs").write_text("pub fn bug() -> i32 { 42 }\n", encoding="utf-8")
            s._fallback_blocked_regression = True
            return t, s

        mp.setattr(agent_mod, "make_tools", _cap_tools)
        mp.setattr(ma, "run_graph_agent", lambda *a, **kw: "")
        with pytest.raises(RuntimeError, match="non-empty patch"):
            agent_mod.run_agent(repo_fb, "Fix bug", "m", "k", max_api_calls=20)

    # P0-3: _run_role_agent sets in_wrapup=True and calls_remaining_in_stage=0 during handoff_only wrap-up
    (tmp_path / "wrapup").mkdir()
    repo_wu = _setup_fake_repo(tmp_path / "wrapup")
    (repo_wu / "src" / "other.rs").write_text("pub fn helper() {}\n", encoding="utf-8")
    (repo_wu / "tests").mkdir()
    (repo_wu / "tests" / "integ.rs").write_text("#[test] fn it() {}\n", encoding="utf-8")
    tl_wu, st_wu = tools_mod.make_tools(repo_wu, post_strip_check=False, enable_ckg=True)
    try:
        t_wu = {t.name: t for t in tl_wu}
        sug_act = {"files_read": [], "symbols_queried": []}
        sug_bb = {
            "scope_audit_mode": "cross_binary",
            "horizontal_scope_text": "- src/other.rs: helper\n",
            "localization": {"candidate_chains": []},
        }
        sug_ho, sug_holder = role_mod._make_handoff_tools("suggester", st_wu, sug_bb, sug_act)
        sug_tools = role_mod._wrap_tools_for_role(
            "suggester", t_wu, ["read_file"], sug_ho, sug_holder,
            st_wu, SimpleNamespace(_calls_made=0, _max_calls=20, remaining_calls=15),
            0, 2, sug_act, blackboard=sug_bb,
        )
        sug_calls = []

        def fake_create_wrapup(model, tools, system_prompt):
            tmap = {t.name: t for t in tools}

            def invoke(inputs, config):
                sug_calls.append(sorted(tmap))
                if "read_file" in tmap:
                    # Simulate hitting budget without submitting plan
                    raise ma._StageBudgetReached("suggester", 2, 2)
                # In wrap_agent (only handoff tools), submit_repair_plan must succeed even with unread cross_binary candidate
                res = tmap["submit_repair_plan"].invoke({
                    "selected_chain_id": "C1",
                    "arbitration_rationale": "edit lib.rs",
                    "ordered_edits": [{"file": "src/lib.rs", "symbol": "bug", "description": "fix"}],
                })
                assert "RepairPlan recorded" in res
                return {"messages": inputs["messages"]}

            return SimpleNamespace(invoke=invoke)

        payload_wu, outcome_wu = role_mod._run_role_agent(
            "suggester", "sys", "plan", sug_tools, sug_holder,
            model="m", api_key="k", base_url=None,
            client=SimpleNamespace(_calls_made=0, _max_calls=20, remaining_calls=15),
            trace=None, compress_fn=lambda m: m, create_agent_fn=fake_create_wrapup,
            chat_model_factory=lambda *a, **kw: DummyModel(), role_callback_cls=None,
            stage_cap=2, reserve_floor=0, handoff_only_tools=sug_ho, activity=sug_act,
        )
        assert outcome_wu == "completed" and payload_wu["action"] == "plan"
        assert sug_act["in_wrapup"] is False
        assert sug_calls == [["read_file", "request_relocalization", "submit_repair_plan"], ["request_relocalization", "submit_repair_plan"]]

        # Verifier _validate_approve also unblocks when in_wrapup=True despite high_signal_untested
        ver_act = {"files_read": [], "symbols_queried": [], "in_wrapup": True, "calls_remaining_in_stage": 0}
        ver_bb = {
            "verifier_probe_enabled": True,
            "reduced_tests": {"recommended_targets": [{"lib": False, "test_target": "integ"}]},
            "_last_det_qa": {
                "ok": True,
                "selected": [Path("src/lib.rs")],
                "missing_contract_apis": [],
                "existing_test_smoke": [],
                "untested_integration_targets": ["Cargo.toml:integ"],
                "related_existing_tests": [],
            },
        }
        ver_svc = validators_mod.VerifierHandoffService(st_wu, ver_bb, ver_act, {"done": False, "payload": None})
        assert ver_svc._validate_approve() is None

        # P2-1: Read-only roles never get edit_file / generate_patch warnings from BudgetNoticeDecorator
        st_wu._read_only_calls = 20
        client_mid = SimpleNamespace(_calls_made=10, max_calls=100, _max_calls=100, remaining_calls=50)
        st_wu.set_budget(client_mid)
        st_wu._budget_warning_threshold = 10
        nav_act = {"files_read": [], "symbols_queried": [], "read_excerpts": {}, "ckg_notes": {}, "files_inspected": []}
        nav_ho, nav_holder = role_mod._make_handoff_tools("navigator", st_wu, {"issue_contract": {}}, nav_act)
        nav_wrapped = {
            t.name: t for t in role_mod._wrap_tools_for_role(
                "navigator", t_wu, ["search_code"], nav_ho, nav_holder,
                st_wu, client_mid, 0, 50, nav_act, cosil_enabled=False,
            )
        }
        nav_mid_out = nav_wrapped["search_code"].invoke({"query": "bug"})
        assert "edit_file" not in nav_mid_out and "generate_patch" not in nav_mid_out and "Exploration notice" not in nav_mid_out

        client_low = SimpleNamespace(_calls_made=14, max_calls=20, _max_calls=20, remaining_calls=6)
        st_wu.set_budget(client_low)
        nav_wrapped_low = {
            t.name: t for t in role_mod._wrap_tools_for_role(
                "navigator", t_wu, ["search_code"], nav_ho, nav_holder,
                st_wu, client_low, 0, 10, nav_act, cosil_enabled=False,
            )
        }
        nav_out = nav_wrapped_low["search_code"].invoke({"query": "bug"})
        assert "edit_file" not in nav_out and "generate_patch" not in nav_out
        assert "submit_localization_bundle" in nav_out
    finally:
        st_wu.close()

    # P1-1: extract_issue_contract populates explicit signals without false-positiving on existing test issue wording
    ic_new = contracts_mod.extract_issue_contract(
        "Add public method `Client::try_connect` and `pub fn reset_pool()`.\n"
        "Also remove unnecessary `'a` lifetime on trait `Reader` and support `--json` CLI flag.\n\n"
        "Expected Result:\nReturns Ok(()) when pool resets."
    )
    assert "Client::try_connect" in ic_new["new_api_candidates"] and "reset_pool" in ic_new["new_api_candidates"]
    assert ic_new["signals"]["mentions_new_api"] is True
    assert ic_new["signals"]["mentions_trait_or_lifetime"] is True
    assert ic_new["signals"]["mentions_lifetime_cleanup"] is True
    assert ic_new["signals"]["mentions_cli_or_additive_flag"] is True
    assert "Returns Ok(())" in ic_new["expected_result_excerpt"]

    ic_compat = contracts_mod.extract_issue_contract("Add `timestamp_micros` method to `Utc`.")
    assert ic_compat["new_api_candidates"] == []

    # P1-2 & P1-3: Fast-Path Fixer gets inspect_rust_neighborhood + <=45 cap; blind >=8-file repo skips route_after_navigation,
    # recalibrates budgets, and Navigator reuses initial_retrieval_block once.
    repo_blind = tmp_path / "blind8"
    (repo_blind / "src").mkdir(parents=True)
    (repo_blind / "Cargo.toml").write_text('[package]\nname = "blind8"\nversion = "0.1.0"\n', encoding="utf-8")
    mods = []
    for idx in range(9):
        mods.append(f"pub mod m{idx};")
        (repo_blind / "src" / f"m{idx}.rs").write_text(f"pub fn fn_{idx}(x: i32) -> i32 {{ x + {idx} }}\n", encoding="utf-8")
    (repo_blind / "src" / "lib.rs").write_text("\n".join(mods) + "\n", encoding="utf-8")
    tl_b, st_b = tools_mod.make_tools(repo_blind, post_strip_check=False, enable_ckg=True)
    try:
        route_calls = [0]
        retrieval_calls = [0]
        orig_route = contracts_mod.route_after_navigation
        orig_ret = entry_mod._build_initial_retrieval_block
        ctx_b = entry_mod._init_orchestration_ctx(
            repo_blind, "Unexpected overflow during state transition", "m", "k", None,
            tools=tl_b, state=st_b, client=SimpleNamespace(_calls_made=0, _max_calls=150, remaining_calls=150),
            trace=None, max_api_calls=150, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
            role_callback_cls=None, skip_initial_navigator=True,
        )
        with monkeypatch.context() as mp:
            mp.setattr(contracts_mod, "route_after_navigation", lambda *a, **kw: (route_calls.__setitem__(0, route_calls[0] + 1), orig_route(*a, **kw))[1])
            mp.setattr(entry_mod, "_build_initial_retrieval_block", lambda c: (retrieval_calls.__setitem__(0, retrieval_calls[0] + 1), orig_ret(c))[1])
            entry_res = entry_mod._init_direct_fixer_state(ctx_b)
            assert entry_res == "navigator"
            assert route_calls[0] == 0
            assert ctx_b.budgets["fixer_attempt_cap"] == 45  # recalibrated from 55% (82) to 30% (45)

            seen_nav_prompt = []
            mp.setattr(role_mod, "_run_role_agent", lambda role, sys_p, up, *a, **kw: (seen_nav_prompt.append(up), ({"summary": "loc", "candidate_chains": [{"chain_id": "C1", "nodes": [{"path": "src/m0.rs", "symbol": "fn_0", "role": "root_candidate"}]}]}, "completed"))[1])
            nav_node._exec_navigator_initial(ctx_b)
            assert retrieval_calls[0] == 1  # reused initial_retrieval_block without recomputing

        # Fast-Path Fixer tools & stage_cap check
        ctx_fast = entry_mod._init_orchestration_ctx(
            repo_blind, "Fix `fn_0` in src/m0.rs", "m", "k", None,
            tools=tl_b, state=st_b, client=SimpleNamespace(_calls_made=0, _max_calls=150, remaining_calls=150),
            trace=None, max_api_calls=150, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
            role_callback_cls=None, skip_initial_navigator=True,
        )
        assert entry_mod._init_direct_fixer_state(ctx_fast) == "fixer"
        assert "inspect_rust_neighborhood" in entry_mod.fixer_allowed_tools(ctx_fast)
        seen_fix_cap = []
        with monkeypatch.context() as mp:
            mp.setattr(role_mod, "_run_scheduled_fixer", lambda *a, **kw: (seen_fix_cap.append(kw["stage_cap"]), ({"action": "qa", "summary": "ok"}, "completed"))[1])
            fix_node._exec_fixer_step(ctx_fast, attempt=1)
        assert seen_fix_cap == [45]

        # Ablation 1: topology="single" never bounces back on det_qa_soft_nudge, det_qa_missing_apis, or det_qa_retry
        det_node = agent_mod.load_locate_module("orchestration/nodes/det_qa_node.py")
        qa_mod = agent_mod.load_locate_module("orchestration/qa_checks.py")
        cfg_mod = agent_mod.load_locate_module("config.py")
        assert not hasattr(cfg_mod.AblationConfig(), "verifier_enabled")
        (tmp_path / "single_clean").mkdir()
        repo_sc = _setup_fake_repo(tmp_path / "single_clean")
        tl_sc, st_sc = tools_mod.make_tools(repo_sc, post_strip_check=False, enable_ckg=True)
        try:
            {t.name: t for t in tl_sc}["edit_file"].invoke({
                "path": "src/lib.rs", "old_text": "{ 0 }", "new_text": "{ 2 }",
            })
            ctx_sc = entry_mod._init_orchestration_ctx(
                repo_sc, "Add `pub fn missing_api()`", "m", "k", None,
                tools=tl_sc, state=st_sc, client=SimpleNamespace(_calls_made=0, _max_calls=90, remaining_calls=90),
                trace=None, max_api_calls=90, compress_fn=lambda m: m,
                create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
                prompts_mod=SimpleNamespace(FIXER_PROMPT="f", SINGLE_AGENT_PROMPT="s"),
                role_callback_cls=None, ablation=cfg_mod.AblationConfig(topology="single"),
            )
            fake_tr = lambda _s, _f, to_node, rel, msg, **kw: (to_node, rel, msg, kw)
            with monkeypatch.context() as mp:
                mp.setattr(det_node, "_exec_det_qa_step", lambda *a, **kw: {
                    "ok": True,
                    "selected": [Path("src/lib.rs")],
                    "hygiene": {"patch": st_sc.build_patch([Path("src/lib.rs")])},
                    "missing_contract_apis": ["missing_api"],
                    "sibling_pattern_matches": [{"path": "src/lib.rs", "line": 1, "enclosing_fn": "bug", "pattern": "x", "same_enclosing_fn": True}],
                    "existing_test_smoke": [],
                    "executed_test_targets": [],
                })
                res_sc = det_node.run_deterministic_qa_node(ctx_sc, fake_tr, {}, "END")
                assert res_sc[:2] == ("END", "single_direct_submit")

                mp.setattr(det_node, "_exec_det_qa_step", lambda *a, **kw: {
                    "ok": False,
                    "reason": "smoke check failed",
                    "selected": [Path("src/lib.rs")],
                    "hygiene": {"patch": st_sc.build_patch([Path("src/lib.rs")])},
                    "existing_test_smoke": [],
                    "executed_test_targets": [],
                })
                mp.setattr(qa_mod, "_try_degraded_patch_fallback", lambda *a, **kw: "diff --git a/src/lib.rs b/src/lib.rs\n")
                res_sc_fail = det_node.run_deterministic_qa_node(ctx_sc, fake_tr, {}, "END")
                assert res_sc_fail[:2] == ("END", "single_fallback_submit")
        finally:
            st_sc.close()

        # Ablation 2: candidate_comparison_enabled=False removes comparison tools and keeps mechanism A only;
        # when enabled and a comparison is pending, submit_repair_plan enforces calling compare_repair_candidates.
        ctx_no_cc = entry_mod._init_orchestration_ctx(
            repo_blind, "Fix `fn_0` in src/m0.rs", "m", "k", None,
            tools=tl_b, state=st_b, client=SimpleNamespace(_calls_made=0, _max_calls=150, remaining_calls=150),
            trace=None, max_api_calls=150, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
            role_callback_cls=None, skip_initial_navigator=True,
            ablation=cfg_mod.AblationConfig(candidate_comparison_enabled=False),
        )
        assert entry_mod._init_direct_fixer_state(ctx_no_cc) == "fixer"
        assert ctx_no_cc.candidate_policy is None
        sug_ho_nocc, sug_holder_nocc = role_mod._make_handoff_tools(
            "suggester", st_b, ctx_no_cc.blackboard, {"files_read": ["src/m0.rs"], "symbols_queried": [], "calls_remaining_in_stage": 5, "candidate_policy": None}
        )
        assert all(t.name not in ("request_candidate_comparison", "compare_repair_candidates") for t in sug_ho_nocc)
        sug_tmap_nocc = {t.name: t for t in sug_ho_nocc}
        err_b = sug_tmap_nocc["submit_repair_plan"].invoke({
            "selected_chain_id": "C1", "arbitration_rationale": "x",
            "ordered_edits": [{"file": "src/m0.rs", "symbol": "fn_0", "description": "fix"}],
            "candidate_id": "B",
        })
        assert "disabled" in err_b
        ok_a = sug_tmap_nocc["submit_repair_plan"].invoke({
            "selected_chain_id": "C1", "arbitration_rationale": "x",
            "ordered_edits": [{"file": "src/m0.rs", "symbol": "fn_0", "description": "fix"}],
        })
        assert "RepairPlan recorded" in ok_a and sug_holder_nocc["payload"]["candidate_id"] == "A"

        cand_mod = agent_mod.load_locate_module("repair_candidates.py")
        cc_bb = {"issue_contract": {}, "localization": {"candidate_chains": [
            {"chain_id": "C1", "hypothesis": "h1", "nodes": [{"path": "src/m0.rs"}]},
            {"chain_id": "C2", "hypothesis": "h2", "nodes": [{"path": "src/m1.rs"}]},
        ]}}
        cand_pol = cand_mod.CandidatePolicy(cc_bb, st_b)
        assert cand_pol.ambiguity(["C1", "C2"], "need A vs B comparison") is None
        sug_ho_cc, _ = role_mod._make_handoff_tools(
            "suggester", st_b, cc_bb, {"files_read": ["src/m0.rs"], "symbols_queried": [], "calls_remaining_in_stage": 5, "candidate_policy": cand_pol}
        )
        sug_tmap_cc = {t.name: t for t in sug_ho_cc}
        assert "compare_repair_candidates" in sug_tmap_cc
        gate_msg = sug_tmap_cc["submit_repair_plan"].invoke({
            "selected_chain_id": "C1", "arbitration_rationale": "skip cmp",
            "ordered_edits": [{"file": "src/m0.rs", "symbol": "fn_0", "description": "fix"}],
        })
        assert "candidate comparison is required" in gate_msg.lower()
    finally:
        st_b.close()


def test_verifier_slimming_low_risk_skip_and_config_only_guard(monkeypatch, tmp_path):
    agent_mod = _load("agent")
    tools_mod = _load("tools")
    pt_mod = agent_mod.load_locate_module("orchestration/prompts_and_telemetry.py")
    det_node = agent_mod.load_locate_module("orchestration/nodes/det_qa_node.py")
    qa_mod = agent_mod.load_locate_module("orchestration/qa_checks.py")
    ver_node = agent_mod.load_locate_module("orchestration/nodes/verifier_node.py")
    validators_mod = agent_mod.load_locate_module("orchestration/handoff_validators.py")
    entry_mod = agent_mod.load_locate_module("orchestration/entry_routing.py")
    cfg_mod = agent_mod.load_locate_module("config.py")
    route_mod = agent_mod.load_locate_module("orchestration/contracts_and_routing.py")

    assert route_mod.allocate_stage_budgets(150, skip_initial_navigator=False)["verifier_cap"] <= 4
    assert route_mod.allocate_stage_budgets(None, skip_initial_navigator=False)["verifier_cap"] <= 4

    (tmp_path / "ver_opt").mkdir()
    repo = _setup_fake_repo(tmp_path / "ver_opt")
    tl, st = tools_mod.make_tools(repo, post_strip_check=False, enable_ckg=True)
    try:
        {t.name: t for t in tl}["edit_file"].invoke({
            "path": "src/lib.rs", "old_text": "{ 0 }", "new_text": "{ 1 }",
        })
        # 1. _build_verifier_prompt omits None noise and stays <= 16000 chars even with giant telemetry/diff
        huge_det = {
            "ok": True,
            "post_strip_status": "passed",
            "selected": [Path("src/lib.rs")],
            "hygiene": {"patch": "diff --git a/src/lib.rs b/src/lib.rs\n" + ("+ // pad\n" * 4000)},
            "existing_test_smoke": [{"target": f"t_{i}", "status": "passed", "output_tail": "x" * 2000} for i in range(60)],
            "executed_test_targets": [{"target": f"lib_{i}", "status": "passed", "passed": 5, "failed": 0} for i in range(60)],
            "untested_integration_targets": [f"crate:it_{i}" for i in range(200)],
            "related_existing_tests": [f"tests/it_{i}.rs::case_{i}" for i in range(200)],
        }
        v_prompt = pt_mod._build_verifier_prompt("Fix bug()\n" + ("detail\n" * 1000), {}, huge_det, st, {"ckg_enabled": False})
        assert len(v_prompt) <= 16000
        assert "None observed" not in v_prompt
        assert "Inline #[cfg(test)]/#[test] Blocks Added" not in v_prompt
        assert "Untouched Candidate & Sibling Checklist" not in v_prompt

        # 2. entry_routing tightens qa rounds and escalations to 1
        ctx = entry_mod._init_orchestration_ctx(
            repo, "Fix `bug()` behavior", "m", "k", None,
            tools=tl, state=st, client=SimpleNamespace(_calls_made=0, _max_calls=150, remaining_calls=150),
            trace=None, max_api_calls=150, compress_fn=lambda m: m,
            create_agent_fn=lambda **k: None, chat_model_factory=lambda *a, **kw: None,
            prompts_mod=SimpleNamespace(NAVIGATOR_PROMPT="n", SUGGESTER_PROMPT="s", FIXER_PROMPT="f", VERIFIER_PROMPT="v"),
            role_callback_cls=None, ablation=cfg_mod.AblationConfig(topology="adaptive"),
        )
        assert ctx.max_qa_rounds == 1 and ctx.max_qa_escalations == 1

        # 3. det_qa_node skips LLM Verifier only when verified passing tests + post_strip passed + .rs + zero risk warnings
        fake_tr = lambda _s, _f, to_node, rel, msg, **kw: (to_node, rel, msg, kw)
        clean_det = {
            "ok": True,
            "post_strip_status": "passed",
            "selected": [Path("src/lib.rs")],
            "hygiene": {"patch": st.build_patch([Path("src/lib.rs")])},
            "existing_test_smoke": [],
            "executed_test_targets": [{"target": "lib", "status": "passed", "executed": 3}],
            "existing_test_failures": [],
            "missing_contract_apis": [],
            "added_inline_tests": [],
            "modified_inline_tests": [],
            "sibling_pattern_matches": [],
            "untouched_referenced_files": [],
            "wrapper_workarounds": [],
            "dropped_nav_companions": [],
        }
        with monkeypatch.context() as mp:
            mp.setattr(det_node, "_exec_det_qa_step", lambda *a, **kw: dict(clean_det))
            res_skip = det_node.run_deterministic_qa_node(ctx, fake_tr, {}, "END")
            assert res_skip[:2] == ("END", "det_qa_verified")

            # Cargo.toml-only edit must NOT skip Verifier
            mp.setattr(det_node, "_exec_det_qa_step", lambda *a, **kw: {**clean_det, "selected": [Path("Cargo.toml")]})
            res_cfg = det_node.run_deterministic_qa_node(ctx, fake_tr, {}, "END")
            assert res_cfg[:2] == ("verifier", "audit")

            # Adding a new public API or unverified tests must NOT skip Verifier
            pub_patch = clean_det["hygiene"]["patch"] + "+pub fn new_api() -> i32 { 1 }\n"
            mp.setattr(det_node, "_exec_det_qa_step", lambda *a, **kw: {**clean_det, "hygiene": {"patch": pub_patch}})
            res_pub = det_node.run_deterministic_qa_node(ctx, fake_tr, {}, "END")
            assert res_pub[:2] == ("verifier", "audit")

            mp.setattr(det_node, "_exec_det_qa_step", lambda *a, **kw: {**clean_det, "executed_test_targets": []})
            res_notest = det_node.run_deterministic_qa_node(ctx, fake_tr, {}, "END")
            assert res_notest[:2] == ("verifier", "audit")

            # Sibling pattern in the same function triggers one-time det_qa_soft_nudge, then blocks low_risk_skip
            same_fn_hit = [{"path": "src/lib.rs", "line": 2, "enclosing_fn": "bug", "pattern": "writeln!", "same_enclosing_fn": True}]
            mp.setattr(det_node, "_exec_det_qa_step", lambda *a, **kw: {**clean_det, "sibling_pattern_matches": same_fn_hit})
            res_nudge = det_node.run_deterministic_qa_node(ctx, fake_tr, {}, "END")
            assert res_nudge[:2] == ("fixer", "det_qa_soft_nudge")
            res_after_nudge = det_node.run_deterministic_qa_node(ctx, fake_tr, {}, "END")
            assert res_after_nudge[:2] == ("verifier", "audit")
            ctx.blackboard.pop("_det_qa_sibling_nudge_sent", None)

            other_fn_hit = [{"path": "src/lib.rs", "line": 2, "enclosing_fn": "other", "pattern": "writeln!", "same_enclosing_fn": False}]
            mp.setattr(det_node, "_exec_det_qa_step", lambda *a, **kw: {**clean_det, "sibling_pattern_matches": other_fn_hit})
            res_other_fn = det_node.run_deterministic_qa_node(ctx, fake_tr, {}, "END")
            assert res_other_fn[:2] == ("verifier", "audit")

        # 3b. Pre-existing baseline smoke failures with no new failures do not pollute existing_test_failures
        with monkeypatch.context() as mp:
            mp.setattr(st, "run_existing_test_smoke", lambda _sel: [
                {"target": "lib", "status": "failed", "classification": "code", "baseline_status": "failed", "new_failed_tests": []},
            ])
            qa_base = qa_mod.run_deterministic_qa_checks(st, {}, blackboard={})
            assert qa_base["ok"] is True
            assert qa_base["existing_test_failures"] == []

            mp.setattr(st, "run_existing_test_smoke", lambda _sel: [
                {"target": "lib", "status": "failed", "classification": "snapshot_diff", "baseline_status": "failed", "new_failed_tests": ["new_reg"]},
            ])
            qa_new = qa_mod.run_deterministic_qa_checks(st, {}, blackboard={})
            assert qa_new["ok"] is True
            assert len(qa_new["existing_test_failures"]) == 1

            mp.setattr(st, "run_existing_test_smoke", lambda _sel: [])
            mp.setattr(st, "_existing_test_failures", [
                {"target": "lib", "status": "failed", "baseline_status": "failed", "new_failed_tests": []},
            ])
            qa_logged_base = qa_mod.run_deterministic_qa_checks(st, {}, blackboard={})
            assert qa_logged_base["existing_test_failures"] == []

            mp.setattr(st, "_existing_test_failures", [
                {"target": "lib", "status": "failed", "baseline_status": "failed", "new_failed_tests": ["new_reg"]},
            ])
            qa_logged_new = qa_mod.run_deterministic_qa_checks(st, {}, blackboard={})
            assert len(qa_logged_new["existing_test_failures"]) == 1

        # 4. _validate_approve rejects Cargo.toml-only approval for code issues
        holder = {"done": False, "payload": None}
        bb_cfg = {
            "issue_contract": {"referenced_files": ["src/lib.rs"]},
            "_last_det_qa": {"documentation_only": False, "selected": [Path("Cargo.toml")]},
        }
        svc_cfg = validators_mod.VerifierHandoffService(
            st, bb_cfg, {"files_read": ["Cargo.toml"], "probe_results": [], "calls_remaining_in_stage": 3}, holder,
        )
        msg_cfg = svc_cfg.submit_qa_decision("APPROVE", "tweaked manifest")
        assert "config/manifest files" in msg_cfg and not holder["done"]

        # 5. Repeated vacuous_pass rejection with clean det_qa converges on qa_rounds >= 1
        ver_ctx_vac = SimpleNamespace(
            state=st, issue="Fix bug", issue_contract={},
            client=SimpleNamespace(_calls_made=0, _max_calls=150, remaining_calls=40),
            budgets={"verifier_cap": 4, "verifier_reserve": 3},
            blackboard={"qa_history": [], "_prev_ver_probe_vacuous_only": True},
            qa_rounds=1, max_qa_rounds=1, escalations_used=0, qa_escalations_used=0,
            qa_escalation_sigs=set(), max_qa_escalations=1,
            cross_role_bounces=0, max_cross_role_bounces=2, trace=None, unit_coordinator=None,
            last_qa_feedback="", fix_session_history=None,
        )
        with monkeypatch.context() as mp:
            mp.setattr(ver_node, "_exec_verifier_step", lambda *_a, **_kw: (
                "REJECT", {"decision": "REJECT", "summary": "unclear edge case", "objections": ["speculative concern"]}, "completed",
            ))
            res_vac = ver_node.run_verifier_node(ver_ctx_vac, fake_tr, {"det_qa": clean_det}, "END")
        assert res_vac[:2] == ("END", "verifier_converged")
    finally:
        st.close()


def test_unreferenced_scratch_rejection_fallback_and_per_file_cache(tmp_path):
    """Verify generic unreferenced scratch rejection, non-crashing fallback, per-file read cache, and unit deadlock recovery."""
    agent_mod = _load("agent")
    tools_mod = _load("tools")
    audits_mod = agent_mod.load_locate_module("orchestration/qa/static_audits.py")
    fallback_node = agent_mod.load_locate_module("orchestration/nodes/fallback_node.py")
    validators_mod = agent_mod.load_locate_module("orchestration/handoff_validators.py")
    role_mod = agent_mod.load_locate_module("orchestration/role_tools_and_llm.py")
    repair_units_mod = agent_mod.load_locate_module("repair_units.py")

    # 1. Arbitrary unreferenced non-.rs fixture (e.g. .zsh) flagged as scratch and rejected if alone; fallback returns "".
    repo = tmp_path / "scratch_and_cache"
    (repo / "src").mkdir(parents=True)
    (repo / "Cargo.toml").write_text('[package]\nname = "sc"\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "src" / "a.rs").write_text("pub fn fa() -> i32 {\n    1\n}\n", encoding="utf-8")
    (repo / "src" / "b.rs").write_text("pub fn fb() -> i32 {\n    2\n}\n", encoding="utf-8")
    tl, st = tools_mod.make_tools(repo, post_strip_check=False)
    tmap = {t.name: t for t in tl}
    try:
        tmap["write_file"].invoke({"path": "repro_fixture/patternfuncs.zsh", "content": "echo hi\n"})
        hygiene = st.diff_hygiene_report()
        assert "repro_fixture/patternfuncs.zsh" in hygiene["scratch_files"]
        findings = audits_mod._detect_non_substantive_patch(hygiene["patch"], issue_contract={}, state=st)
        assert findings and "Unreferenced new scratch" in findings[0]

        ctx_fb = SimpleNamespace(state=st, trace=None, issue_contract={}, blackboard={})
        fb_tr = fallback_node.run_fallback_node(ctx_fb, lambda *a, **kw: kw.get("update", {}), {}, "END")
        assert fb_tr.get("final_patch") == ""
        tmap["revert_file"].invoke({"path": "repro_fixture/patternfuncs.zsh"})

        # 2. Editing src/a.rs only invalidates src/a.rs's read cache while keeping src/b.rs cached.
        fix_act = {
            "files_read": [],
            "files_inspected": [],
            "symbols_queried": [],
            "commands_run": [],
            "ckg_notes": {},
        }
        wrapped = {
            t.name: t for t in role_mod._wrap_tools_for_role(
                "fixer", tmap, ["read_file", "edit_file"], [], {"done": False},
                st, SimpleNamespace(_calls_made=0, _max_calls=50, remaining_calls=50),
                0, 20, fix_act, blackboard={},
            )
        }
        rd_a = wrapped["read_file"]
        ed_a = wrapped["edit_file"]
        assert "1" in rd_a.invoke({"path": "src/a.rs", "start_line": 1, "end_line": 3})
        assert "2" in rd_a.invoke({"path": "src/b.rs", "start_line": 1, "end_line": 3})
        assert "Duplicate call skipped" in rd_a.invoke({"path": "src/b.rs", "start_line": 1, "end_line": 3})
        ed_a.invoke({"path": "src/a.rs", "old_text": "    1\n", "new_text": "    10\n"})
        assert "Duplicate call skipped" in rd_a.invoke({"path": "src/b.rs", "start_line": 1, "end_line": 3})
        assert "10" in rd_a.invoke({"path": "src/a.rs", "start_line": 1, "end_line": 3})

        # 3. Cross-unit shared file edit invalidating unit 1 does not deadlock submit_for_qa.
        coord_tools = dict(tmap)
        coord_tools["cargo_check"] = SimpleNamespace(invoke=lambda _args: json.dumps({"exit_code": 0, "diagnostics": []}))
        coord = repair_units_mod.RepairUnitCoordinator(st, coord_tools, {})
        coord.configure({
            "ordered_edits": [
                {"file": "src/a.rs", "description": "fix a"},
                {"file": "src/b.rs", "description": "fix b"},
            ],
            "repair_units": [
                {"unit_id": "u1", "description": "Unit 1", "edit_indices": [0], "depends_on": []},
                {"unit_id": "u2", "description": "Unit 2", "edit_indices": [1], "depends_on": ["u1"]},
            ],
        }, [])
        assert coord.select()["unit_id"] == "u1"
        assert coord.verify(complete=True, summary="done u1")[0] is True
        assert coord.select()["unit_id"] == "u2"
        assert coord.before_tool("edit_file", {"path": "src/a.rs"}) is None
        tmap["edit_file"].invoke({"path": "src/b.rs", "old_text": "    2\n", "new_text": "    20\n"})
        assert coord.verify(complete=True, summary="done u2")[0] is True
        holder = {"done": False, "payload": None}
        svc = validators_mod.FixerHandoffService(
            st, {}, {"calls_remaining_in_stage": 10}, holder, allow_escalate=True, coordinator=coord,
        )
        res_sub = svc.submit_for_qa("fixed both units cleanly")
        assert holder["done"] is True and coord.all_done() is True, res_sub
    finally:
        st.close()
