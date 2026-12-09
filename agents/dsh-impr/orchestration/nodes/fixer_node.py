"""Fixer graph node: repair execution, rescue pass, and escalation recording."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any


def _load_locate_module(rel_path: str) -> Any:
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[2] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)


_hooks = _load_locate_module("orchestration/facade_hooks.py")
_call_hook = _hooks.call_hook
_common = _load_locate_module("orchestration/common.py")
_bb_views = _load_locate_module("orchestration/blackboard_views.py")
_prompt_builder = _load_locate_module("orchestration/prompt_builder.py")
_entry = _load_locate_module("orchestration/entry_routing.py")
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_qa = _load_locate_module("orchestration/qa_checks.py")
_role = _load_locate_module("orchestration/role_tools_and_llm.py")
_pt = _load_locate_module("orchestration/prompts_and_telemetry.py")
_tools_helpers = _load_locate_module("tools.py")


def _reset_det_qa_round_counters(ctx: SimpleNamespace) -> None:
    """Reset per-round deterministic QA retry counters on replan/relocalize or Verifier rejection."""
    _bb_views.reset_det_qa_round_counters(ctx.blackboard)


def _record_escalation(
    ctx: SimpleNamespace,
    *,
    from_role: str,
    to_role: str,
    failure_route: str,
    reason: str,
    handoff_stage: str | None = None,
    handoff_to_role: str | None = None,
    handoff_extra: dict[str, Any] | None = None,
) -> None:
    ctx.escalations_used += 1
    ctx.cross_role_bounces = int(getattr(ctx, "cross_role_bounces", 0) or 0) + 1
    ctx.blackboard["last_failure_route"] = failure_route
    ctx.blackboard["escalations"].append({
        "attempt": ctx.escalations_used,
        "reason": reason,
        "repair_units": ctx.unit_coordinator.status(),
        "failure_route": failure_route,
        "failed_plan": ctx.blackboard.get("repair_plan"),
        "stuck_status": ctx.state.stuck_status(),
        "existing_test_failures": list(getattr(ctx.state, "_existing_test_failures", [])),
    })
    _ctx._append_cognitive_entry(
        ctx,
        source=from_role,
        actual=reason,
        falsified=str((ctx.blackboard.get("repair_plan") or {}).get("selected_chain_id") or ""),
    )
    if ctx.trace:
        ctx.trace.record(
            "escalation",
            from_role=from_role,
            to_role=to_role,
            reason=reason,
            attempt=ctx.escalations_used,
            failure_route=failure_route,
        )
        if handoff_stage:
            _pt._record_handoff_snapshot(
                ctx.trace,
                stage=handoff_stage,
                from_role=from_role,
                to_role=handoff_to_role or to_role,
                attempt=ctx.escalations_used + ctx.qa_rounds,
                features=_pt._build_fixer_handoff_features(ctx.state, ctx.blackboard, det_qa=None),
                extra=handoff_extra or {},
            )
    ctx.state.reset_stuck_counters()
    _reset_det_qa_round_counters(ctx)
    ctx.fix_session_history = None


def _exec_fixer_step(ctx: SimpleNamespace, *, attempt: int) -> dict[str, Any]:
    rem_for_fixer = _common.client_remaining_calls(ctx.client)
    in_rescue_pass = bool(
        rem_for_fixer is not None
        and rem_for_fixer <= ctx.budgets["verifier_reserve"]
        and not ctx.rescue_attempted
        and rem_for_fixer >= 2
        and _common.call_extract_selected(ctx.state)
    )
    if in_rescue_pass:
        ctx.rescue_attempted = True
        fixer_cap_now = max(1, rem_for_fixer - 1)
        fixer_reserve_now = 0
        fixer_continuations = 0
        allow_escalate_now = False
    else:
        fixer_cap_now = ctx.budgets["fixer_attempt_cap"]
        fixer_reserve_now = ctx.budgets["verifier_reserve"]
        fixer_continuations = 2
        replan_exhausted = _ctx._architect_replan_exhausted(ctx, max_replans=1) and (
            int(ctx.blackboard.get("relocalize_count") or 0) >= 1
        )
        allow_escalate_now = (
            (ctx.escalations_used < ctx.max_escalations)
            and _entry._can_cross_role_bounce(ctx)
            and not ctx.blackboard.get("environment_blocker")
            and not ctx.blackboard.get("replan_pruned")
            and not replan_exhausted
        )
        is_single_topo = getattr(ctx, "topology_mode", "adaptive") == "single"
        if rem_for_fixer is not None:
            if not allow_escalate_now:
                fixer_cap_now = max(fixer_cap_now, rem_for_fixer - fixer_reserve_now)
            elif not is_single_topo and ctx.blackboard.get("_direct_fixer_entry") and not ctx.blackboard.get("repair_plan"):
                fast_try_cap = max(16, min(45, int((ctx.max_api_calls or 150) * 0.35)))
                fixer_cap_now = min(
                    fixer_cap_now,
                    fast_try_cap,
                    max(12, rem_for_fixer - fixer_reserve_now - 25),
                )

    chains_for_fix = _bb_views.get_candidate_chains(ctx.blackboard)
    unit_paths = [
        e["file"]
        for e in _qa._synthesize_ordered_edits_from_chains(chains_for_fix)
        if e.get("file")
    ]
    for cp in ctx.blackboard.get("ckg_impact_consumers") or []:
        if cp and cp not in unit_paths:
            unit_paths.append(cp)
    if ctx.escalations_used:
        ctx.state.reset_stuck_counters()
    if getattr(ctx, "repair_units_enabled", True) and ctx.blackboard.get("repair_plan"):
        ctx.unit_coordinator.configure(ctx.blackboard.get("repair_plan"), unit_paths)
        ctx.unit_coordinator.select()
    else:
        ctx.unit_coordinator.configure(None, [])
    fix_activity: dict[str, Any] = {
        "files_read": [],
        "symbols_queried": [],
        "unit_coordinator": ctx.unit_coordinator,
        "candidate_policy": None,
    }
    fix_handoff, fix_holder = _call_hook(
        "_make_handoff_tools",
        _role._make_handoff_tools,
        "fixer", ctx.state, ctx.blackboard, fix_activity, allow_escalate=allow_escalate_now,
    )
    fix_tools = _role._wrap_tools_for_role(
        "fixer", ctx.tools_by_name, _entry.fixer_allowed_tools(ctx), fix_handoff, fix_holder,
        ctx.state, ctx.client, _common.client_calls_made(ctx.client), fixer_cap_now, fix_activity,
        auto_escalate_on_stuck=allow_escalate_now,
        blackboard=ctx.blackboard,
        trace=ctx.trace,
    )
    selected_for_diff = _common.call_extract_selected(ctx.state)
    cur_diff_txt = ""
    if selected_for_diff and (ctx.last_qa_feedback or ctx.blackboard.get("escalations")):
        raw_cur_diff = ctx.state.build_patch(selected_for_diff)
        if raw_cur_diff:
            cur_diff_txt = f"Current Candidate Unified Diff (latest edits):\n{raw_cur_diff[:4500]}\n\n"
    shared_fix_max_chars = 2500 if (ctx.last_qa_feedback and cur_diff_txt) else 10000
    shared_fix_ctx = _ctx._build_shared_context(
        ctx.state.root,
        ctx.blackboard,
        chains_for_fix,
        max_chars=shared_fix_max_chars,
        ckg=_entry._active_ckg(ctx),
    )
    for vr_path, vr_start, vr_end in ((ctx.blackboard.get("slice_stats") or {}).get("verbatim_ranges") or ()):
        vr_rev = ctx.state.file_revision(vr_path) if hasattr(ctx.state, "file_revision") else getattr(ctx.state, "_revision", 0)
        _ctx._record_read_range(fix_activity, vr_path, vr_start, vr_end, vr_rev, 0)
    impact_paths = _common.call_extract_selected(ctx.state)
    if not impact_paths:
        impact_paths = list(dict.fromkeys(
            Path(n["path"])
            for ch in chains_for_fix
            for n in (ch.get("nodes") or [])
            if n.get("path") and not _common.is_non_prod_path(n["path"])
        ))[:4]
    impact_fix_txt = _pt._build_impact_prompt_block(
        ctx.state, impact_paths, chains=chains_for_fix, ckg_enabled=getattr(ctx, "ckg_enabled", True),
    )[:1800]
    if impact_fix_txt and not impact_fix_txt.endswith("\n\n"):
        impact_fix_txt = impact_fix_txt.rstrip() + "\n\n"
    failure_route = str(ctx.blackboard.get("last_failure_route") or "")
    is_single_topo = getattr(ctx, "topology_mode", "adaptive") == "single"
    handoff_card = (
        ""
        if is_single_topo
        else _ctx.build_handoff_card(
            ctx.issue_contract,
            ctx.blackboard,
            qa_feedback=ctx.last_qa_feedback,
            failure_route=failure_route,
            active_unit=ctx.unit_coordinator._unit(ctx.unit_coordinator.active) if ctx.unit_coordinator.active else None,
        )
    )
    downstream_note = (
        f"Workspace Dependents (verify post-strip compilation): {ctx.blackboard['downstream_dependents']}\n\n"
        if ctx.blackboard.get("downstream_dependents")
        else ""
    )
    qa_block = f"PREVIOUS QA OBJECTIONS (MUST FIX):\n{ctx.last_qa_feedback}\n\n" if ctx.last_qa_feedback else ""
    sibling_fix = (ctx.blackboard.get("sibling_contracts_text") or "").strip()[:1000]
    sibling_fix_block = f"{sibling_fix}\n\n" if sibling_fix else ""
    h_scope_fix = (ctx.blackboard.get("horizontal_scope_text") or "").strip()[:1000] if ctx.blackboard.get("scope_audit_mode") else ""
    h_scope_fix_block = f"Horizontal Scope Inventory (trait + workspace impls):\n{h_scope_fix}\n\n" if h_scope_fix else ""
    rt_fix_txt = _ctx._format_reduced_tests_block(ctx.blackboard, limit=3)
    rt_fix_block = f"{rt_fix_txt}\n\n" if rt_fix_txt else ""
    ledger_fix = _ctx._format_cognitive_ledger(ctx.blackboard, max_entries=3) if (ctx.blackboard.get("escalations") or ctx.last_qa_feedback) else ""
    ledger_fix_block = f"{ledger_fix[:700]}\n\n" if ledger_fix else ""
    last_test_failure = ctx.state.stuck_status().get("last_test_failure") or {}
    observed_failures = list(getattr(ctx.state, "_existing_test_failures", []) or [])
    failure_evidence = (
        "Observed Cargo test failure evidence (check observed_revision; a later edit may have changed it):\n"
        + json.dumps({"current_revision": getattr(ctx.state, "_revision", None),
                      "last_failure": last_test_failure,
                      "existing_test_failures": observed_failures}, ensure_ascii=False, indent=2)
        + "\n\n"
    ) if last_test_failure or observed_failures else ""
    reloc_only_left = allow_escalate_now and _ctx._architect_replan_exhausted(ctx, max_replans=1) and int(ctx.blackboard.get("relocalize_count") or 0) == 0
    esc_note = (
        "Resolve remaining compiler or test issues directly using the available Rust tools, then call submit_for_qa(summary=...)."
        if is_single_topo
        else (
            "Architect replanning is exhausted; if the localized file/module itself is wrong, call escalate_for_replan WITHOUT restoring pre_fix to trigger direct Navigator relocalization."
            if reloc_only_left
            else (
                "If stuck, call escalate_for_replan WITHOUT restoring pre_fix; Coordinator preserves verified unrelated units; follow the handoff card's failure_route."
                if allow_escalate_now
                else "Final repair phase (escalation limit reached): resolve remaining test/edit issues directly and call submit_for_qa."
            )
        )
    )
    init_retrieval = (
        str(ctx.blackboard.get("initial_retrieval_block") or "")
        if attempt == 1 and not ctx.fix_session_history
        else ""
    )
    repair_instruction = (
        "First locate the root cause using the hints and targeted reads, implement the fix with minimal edits, "
        f"verify with edit_file(..., check=True) / cargo_check(tests=False) and relevant existing cargo_test targets, and call submit_for_qa(summary=...). {esc_note}"
        if init_retrieval
        else (
            "Implement the fix with minimal edits, verify with cargo_check / relevant existing cargo_test targets, "
            f"and call submit_for_qa(summary=...). {esc_note}"
        )
    )
    ws_summary = (
        str(ctx.blackboard.get("workspace_summary") or "")
        if attempt == 1 and not ctx.fix_session_history
        else ""
    )

    pb = _prompt_builder.PromptSectionBuilder()
    pb.add_measured("issue_chars", ctx.issue or "", prefix="Issue:\n", suffix="\n\n")
    pb.add_raw(ws_summary)
    pb.add_raw(init_retrieval)
    if handoff_card:
        pb.add_measured("handoff_card_chars", handoff_card, prefix="Repair Handoff Card (compact; use targeted reads for missing details):\n", suffix="\n\n")
    pb.add_measured("shared_ctx_chars", shared_fix_ctx, prefix="Targeted Source Excerpts:\n", suffix="\n\n")
    pb.add_measured_block("impact_chars", impact_fix_txt)
    pb.add_raw(sibling_fix_block)
    pb.add_raw(h_scope_fix_block)
    pb.add_raw(rt_fix_block)
    pb.add_measured_block("cur_diff_chars", cur_diff_txt)
    pb.add_measured_block("downstream_chars", downstream_note)
    pb.add_raw(ledger_fix_block)
    pb.add_measured_block("qa_feedback_chars", qa_block)
    pb.add_measured_block("test_failure_evidence_chars", failure_evidence)
    pb.add_raw(repair_instruction)
    fix_prompt = pb.build()
    fix_prompt_breakdown = pb.char_breakdown(
        "issue_chars", "handoff_card_chars", "shared_ctx_chars",
        "impact_chars", "cur_diff_chars", "downstream_chars", "qa_feedback_chars",
        "test_failure_evidence_chars",
    )

    ctx.state._submit_hint_override = _pt._fixer_budget_hint
    single_sys_prompt = getattr(ctx.prompts_mod, "SINGLE_AGENT_PROMPT", ctx.prompts_mod.FIXER_PROMPT) if is_single_topo else ctx.prompts_mod.FIXER_PROMPT
    fix_payload, fix_outcome = _call_hook(
        "_run_scheduled_fixer",
        _role._run_scheduled_fixer,
        single_sys_prompt, fix_prompt, fix_tools, fix_holder,
        coordinator=ctx.unit_coordinator, allow_escalate=allow_escalate_now,
        activity=fix_activity,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=fixer_cap_now, reserve_floor=fixer_reserve_now,
        history=ctx.fix_session_history,
        attempt=attempt, max_continuations=fixer_continuations,
        continuation_fn=lambda r, s: (
            "Production edits detected — finish verification (cargo_check/cargo_test) and call submit_for_qa(summary=...) now!"
            if _common.call_extract_selected(ctx.state)
            else "Continue locating and applying the minimal production fix, verify with cargo_check/cargo_test, then call submit_for_qa(summary=...)."
        ),
    )
    ctx.fix_session_history = fix_holder.get("history") or ctx.fix_session_history
    ctx.state._submit_hint_override = None
    _ctx._merge_activity_into_blackboard(ctx.blackboard, fix_activity)
    return {
        "fix_payload": fix_payload,
        "fix_outcome": fix_outcome,
        "in_rescue_pass": in_rescue_pass,
        "fix_prompt_breakdown": fix_prompt_breakdown,
    }


def run_fixer_node(ctx: SimpleNamespace, transition_fn: Any, state_in: dict[str, Any]) -> Any:
    rem = _common.client_remaining_calls(ctx.client)
    if rem is not None and rem <= 0:
        return transition_fn(state_in, "fixer", "fallback", "budget_exhausted", "Model API call limit reached")
    fix_res = _call_hook("_exec_fixer_step", _exec_fixer_step, ctx, attempt=ctx.escalations_used + ctx.qa_rounds + 1)
    fix_payload = fix_res["fix_payload"]
    fix_outcome = fix_res["fix_outcome"]
    if fix_payload and fix_payload.get("action") == "escalate" and ctx.escalations_used < ctx.max_escalations and _entry._can_cross_role_bounce(ctx):
        reason = str(fix_payload.get("reason", "stuck"))
        if _tools_helpers.is_env_dependency_blocker(reason):
            ctx.blackboard["environment_blocker"] = True
        stuck = ctx.state.stuck_status()
        prefer_nav_stall = bool(
            ctx.blackboard.get("_direct_fixer_entry")
            and not ctx.blackboard.get("repair_plan")
            and int(ctx.blackboard.get("relocalize_count") or 0) == 0
        )
        failure_route, to_role = _ctx._resolve_escalation_target(
            ctx, _ctx._classify_failure_route(reason, stuck, prefer_navigator_on_stall=prefer_nav_stall)
        )
        if to_role == "suggester":
            prune, prune_reason = _ctx._should_prune_suggester_replan(ctx, max_replans=1)
            if prune:
                ctx.blackboard["pruned_replans"] = int(ctx.blackboard.get("pruned_replans") or 0) + 1
                ctx.blackboard["replan_pruned"] = True
                if ctx.trace:
                    ctx.trace.record("graph_edge_pruned", from_role="fixer", to_role="suggester", reason=prune_reason)
                has_edits_now = bool(_common.call_extract_selected(ctx.state))
                rem_now = _common.client_remaining_calls(ctx.client)
                if not has_edits_now and (rem_now is None or rem_now > 2):
                    force_msg = (
                        f"{prune_reason}. Escalation is now disabled and NO source edits exist yet. "
                        "Implement the minimal working fix directly in the workspace (if a generated file refers "
                        "to a generator/codegen crate, inspect or update the generator and generated module directly) "
                        "and verify with cargo check/test."
                    )
                    ctx.last_qa_feedback = force_msg
                    ctx.fix_session_history = None
                    return transition_fn(
                        state_in, "fixer", "fixer", "prune_force_fix", prune_reason,
                        update={
                            "fix_payload": fix_payload,
                            "fix_outcome": fix_outcome,
                            "in_rescue_pass": fix_res["in_rescue_pass"],
                            "fix_prompt_breakdown": fix_res["fix_prompt_breakdown"],
                            "last_qa_feedback": force_msg,
                        },
                    )
                dest = "deterministic_qa" if has_edits_now else "fallback"
                return transition_fn(
                    state_in, "fixer", dest, "prune_no_progress", prune_reason,
                    update={
                        "fix_payload": fix_payload,
                        "fix_outcome": fix_outcome,
                        "in_rescue_pass": fix_res["in_rescue_pass"],
                        "fix_prompt_breakdown": fix_res["fix_prompt_breakdown"],
                        "error_message": prune_reason,
                    },
                )
        _call_hook(
            "_record_escalation",
            _record_escalation,
            ctx,
            from_role="fixer",
            to_role=to_role,
            failure_route=failure_route,
            reason=reason,
            handoff_stage="fixer_handoff",
            handoff_extra={
                "action": "escalate",
                "outcome": fix_outcome,
                "escalate_reason": reason[:240],
                "failure_route": failure_route,
                "in_rescue_pass": fix_res["in_rescue_pass"],
                "fix_prompt_breakdown": fix_res["fix_prompt_breakdown"],
            },
        )
        ctx.last_qa_feedback = ""
        if to_role == "navigator":
            return transition_fn(
                state_in, "fixer", "navigator", "relocalize_direct", reason,
                update={"relocalize_reason": reason, "last_qa_feedback": ""},
            )
        ctx.route = "planned"
        return transition_fn(
            state_in, "fixer", "suggester", "replan", reason,
            update={"route": "planned", "last_qa_feedback": ""},
        )
    return transition_fn(
        state_in, "fixer", "deterministic_qa", (fix_payload or {}).get("action", "qa"), fix_outcome,
        update={
            "fix_payload": fix_payload,
            "fix_outcome": fix_outcome,
            "in_rescue_pass": fix_res["in_rescue_pass"],
            "fix_prompt_breakdown": fix_res["fix_prompt_breakdown"],
        },
    )
