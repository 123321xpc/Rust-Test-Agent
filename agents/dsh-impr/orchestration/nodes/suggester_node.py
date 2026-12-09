"""Suggester (Architect) graph node: repair planning and relocalization request."""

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


def _exec_suggester_step(
    ctx: SimpleNamespace, *, attempt: int, previous_role: str = "",
) -> tuple[str, dict[str, Any] | None, str, dict[str, int]]:
    sug_activity: dict[str, Any] = {"files_read": [], "symbols_queried": [], "candidate_policy": ctx.candidate_policy}
    sug_handoff, sug_holder = _call_hook(
        "_make_handoff_tools", _role._make_handoff_tools, "suggester", ctx.state, ctx.blackboard, sug_activity
    )
    can_relocalize = (
        previous_role != "navigator"
        and ctx.escalations_used < ctx.max_escalations
        and _entry._can_cross_role_bounce(ctx)
        and int(ctx.blackboard.get("suggester_relocalize_count") or 0) < 1
        and not (
            int(ctx.blackboard.get("relocalize_count") or 0) >= 1
            and ctx.blackboard.get("last_relocalize_unchanged")
        )
    )
    if not can_relocalize:
        sug_handoff = [t for t in sug_handoff if getattr(t, "name", "") != "request_relocalization"]
    sug_tools = _role._wrap_tools_for_role(
        "suggester", ctx.tools_by_name, _entry.suggester_allowed_tools(ctx), sug_handoff, sug_holder,
        ctx.state, ctx.client, _common.client_calls_made(ctx.client), ctx.budgets["suggester_cap"], sug_activity,
        blackboard=ctx.blackboard,
        trace=ctx.trace,
    )
    chains_for_ctx = _bb_views.get_candidate_chains(ctx.blackboard)
    shared_ctx = _ctx._build_shared_context(
        ctx.state.root,
        ctx.blackboard,
        chains_for_ctx,
        max_chars=10000,
        ckg=_entry._active_ckg(ctx),
    )
    sibling_txt = (ctx.blackboard.get("sibling_contracts_text") or "").strip()
    sibling_block = f"{sibling_txt}\n\n" if sibling_txt else ""
    h_scope_txt = (ctx.blackboard.get("horizontal_scope_text") or "").strip()
    lt_evidence_now = _ctx._lifetime_counterevidence_files(ctx.state, ctx.blackboard)
    lt_evidence_note = (
        f"Observed lifetime compiler counterevidence (exempt if its isolated unit hit E0491/E0195/E0106): {json.dumps(lt_evidence_now, ensure_ascii=False)}\n"
        if lt_evidence_now else ""
    )
    scope_guidance = ""
    if h_scope_txt and ctx.blackboard.get("scope_audit_mode") in ("lifetime", "cross_binary"):
        scope_guidance = (
            "Backward-Compatible Evolution First: preserve existing public signatures, struct fields, and trait "
            "contracts unless the issue explicitly asks to break them; prefer additive helpers or defaults.\n"
            "Scope Rule (Trait & Sibling Consistency): Inspect flagged sibling traits/modules in the inventory "
            "so an issue anchor does not hide related declarations. Keep any modified `trait` declaration together "
            "with its direct workspace `impl` files in the same `repair_unit` when signatures change together.\n"
        )
    h_scope_block = (
        f"Horizontal Scope Inventory (check all sibling traits/public APIs or shared library modules):\n{scope_guidance}{h_scope_txt}\n{lt_evidence_note}\n"
        if h_scope_txt else (f"{lt_evidence_note}\n" if lt_evidence_note else "")
    )
    ledger_txt = _ctx._format_cognitive_ledger(ctx.blackboard)
    escalation_ctx = ""
    if ctx.blackboard["escalations"] or ledger_txt:
        latest_esc_obj = dict(ctx.blackboard["escalations"][-1]) if ctx.blackboard["escalations"] else {}
        if previous_role == "navigator" and latest_esc_obj:
            latest_esc_obj["failure_route"] = "resolved_by_navigator_relocalization"
        latest_esc = (
            "\nLatest Escalation Detail:\n"
            + json.dumps(latest_esc_obj, ensure_ascii=False, indent=2)
            if latest_esc_obj else ""
        )
        route_guidance = (
            "Navigator just updated LocalizationBundle above; build a concrete plan via submit_repair_plan (request_relocalization is disabled)."
            if not can_relocalize
            else "Otherwise, if failure_route is navigator, call request_relocalization and re-map the fault before planning; if failure_route is architect, revise the trait/type/API plan."
        )
        esc_blob = (str(latest_esc_obj.get("reason") or "") + "\n" + ledger_txt).lower()
        inline_guard_note = (
            "\nCRITICAL (Backward Compatibility & Isolation): Prefer backward-compatible public API extensions "
            "without breaking external callers; when changing private/internal state or an explicitly requested "
            "contract field, extend the struct/function in-place cleanly."
            if any(k in esc_blob for k in ("breaking", "public api", "test isolation", "compatibility", "isolation guardrail"))
            else ""
        )
        cand_guidance = (
            "If a candidate comparison is pending, compare brief mechanisms first; keep the current mechanism unless contract/execution evidence warrants another. "
            if ctx.candidate_policy is not None
            else ""
        )
        escalation_ctx = (
            "\n\nPREVIOUS ATTEMPT FAILED & ESCALATED:\n"
            + (f"{ledger_txt}\n" if ledger_txt else "")
            + latest_esc
            + "\nDistinguish wrong implementation/test oracle/environment from evidence refuting the mechanism. "
            + cand_guidance
            + route_guidance
            + inline_guard_note
        )
    qa_feedback_ctx = (
        f"\n\nVERIFIER QA REJECTION FEEDBACK TO RESOLVE:\n{ctx.last_qa_feedback}"
        if getattr(ctx, "last_qa_feedback", "")
        else ""
    )
    sug_loc_json = json.dumps(ctx.blackboard["localization"], ensure_ascii=False, indent=2)
    ws_summary = str(ctx.blackboard.get("workspace_summary") or "")

    pb = _prompt_builder.PromptSectionBuilder()
    pb.add_measured("issue_chars", ctx.issue or "", prefix="Issue:\n", suffix="\n\n")
    pb.add_raw(ws_summary)
    pb.add_measured("localization_chars", sug_loc_json, prefix="LocalizationBundle:\n", suffix="\n\n")
    pb.add_raw(sibling_block)
    pb.add_raw(h_scope_block)
    pb.add_measured("shared_ctx_chars", shared_ctx, prefix="Pre-loaded Source Excerpts & CKG Context:\n")
    pb.add_measured_block("escalation_chars", escalation_ctx)
    unit_instr = (
        " Provide repair_units with edit_indices, prerequisites, and targeted verification. "
        "Retain stable IDs and definitions of already verified units unless evidence requires changing them.\n"
        + json.dumps(ctx.blackboard.get("repair_units", {}), ensure_ascii=False)
        if getattr(ctx, "repair_units_enabled", True)
        else "\n"
    )
    cand_prompt = ctx.candidate_policy.prompt() if ctx.candidate_policy is not None else ""
    pb.add_raw(
        f"{qa_feedback_ctx}\n\n"
        "Use the pre-loaded excerpts first (at most 1-3 extra read/search calls if needed), verify Rust contracts & Expected Result, and call submit_repair_plan."
        + unit_instr
        + cand_prompt
    )
    sug_prompt = pb.build()
    sug_prompt_breakdown = pb.char_breakdown(
        "issue_chars", "localization_chars", "shared_ctx_chars", "escalation_chars"
    )

    ctx.state._submit_hint_override = "Call submit_repair_plan(...) now."
    sug_payload, sug_outcome = _call_hook(
        "_run_role_agent",
        _role._run_role_agent,
        "suggester", ctx.prompts_mod.SUGGESTER_PROMPT, sug_prompt, sug_tools, sug_holder,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=ctx.budgets["suggester_cap"], reserve_floor=ctx.budgets["verifier_reserve"],
        attempt=attempt, max_continuations=1,
        continuation_fn=lambda r, s: "Call submit_repair_plan(...) immediately with your best plan.",
        handoff_only_tools=sug_handoff,
        wrapup_prompt=(
            "Planning exploration complete. Call submit_repair_plan(...) IMMEDIATELY with concrete file/symbol/line edits."
            if not can_relocalize
            else "Planning exploration complete. Call submit_repair_plan(...) (or request_relocalization if chains are wrong) IMMEDIATELY with concrete file/symbol/line edits."
        ),
        activity=sug_activity,
    )
    ctx.state._submit_hint_override = None
    _ctx._merge_activity_into_blackboard(ctx.blackboard, sug_activity)

    if sug_payload and sug_payload.get("action") == "relocalize" and ctx.escalations_used < ctx.max_escalations and _entry._can_cross_role_bounce(ctx):
        ctx.escalations_used += 1
        ctx.cross_role_bounces = int(getattr(ctx, "cross_role_bounces", 0) or 0) + 1
        _ctx._append_cognitive_entry(
            ctx,
            source="suggester",
            actual=str(sug_payload.get("reason", "")),
            falsified=str((ctx.blackboard.get("repair_plan") or {}).get("selected_chain_id") or ""),
        )
        if ctx.trace:
            ctx.trace.record("escalation", from_role="suggester", to_role="navigator", reason=sug_payload.get("reason", ""))
            _pt._record_handoff_snapshot(
                ctx.trace,
                stage="suggester_handoff",
                from_role="suggester",
                to_role="navigator",
                attempt=ctx.escalations_used,
                features=_pt._build_repair_plan_features(ctx.blackboard.get("repair_plan"), ctx.blackboard["escalations"]),
                extra={
                    "action": "relocalize",
                    "outcome": sug_outcome,
                    "relocalize_reason": str(sug_payload.get("reason", ""))[:240],
                    "sug_prompt_breakdown": sug_prompt_breakdown,
                },
            )
        return "relocalize", sug_payload, sug_outcome, sug_prompt_breakdown

    if sug_payload and sug_payload.get("action") == "plan":
        ctx.blackboard["repair_plan"] = sug_payload
        ctx.fix_session_history = None
    else:
        prior_plan = (
            None
            if previous_role == "navigator" or ctx.candidate_policy is None
            else ctx.candidate_policy.fallback_plan(ctx.blackboard.get("repair_plan"))
        )
        synth_edits = _qa._synthesize_ordered_edits_from_chains(chains_for_ctx)
        ctx.blackboard["repair_plan"] = prior_plan or {
            "action": "plan",
            "selected_chain_id": (chains_for_ctx[0].get("chain_id", "C1") if chains_for_ctx else "C1"),
            "arbitration_rationale": (
                "Architect budget ended before submitting a plan; start directly from these candidate chain files/symbols "
                "and apply minimal edits within 3-5 steps instead of re-reading the repository."
            ),
            "ordered_edits": synth_edits,
            "rust_invariants": ["Keep edits minimal and preserve unrelated doctest line counts."],
            "api_checklist": (
                (ctx.blackboard.get("localization") or {}).get("new_public_apis")
                or ctx.issue_contract.get("new_api_candidates", [])
            ),
            "_synthesized": True,
        }
        ctx.fix_session_history = None
    plan_now = ctx.blackboard.get("repair_plan") or {}
    if attempt > 1 or ctx.blackboard.get("escalations"):
        ctx.blackboard["replan_count"] = int(ctx.blackboard.get("replan_count") or 0) + 1
        ctx.blackboard["last_replan_score"] = _ctx._compute_milestone_state(ctx.state)["progress_score"]
    ctx.blackboard["last_plan_expectation"] = _common.compact_text(
        plan_now.get("arbitration_rationale") or ", ".join(str(e.get("description") or "") for e in (plan_now.get("ordered_edits") or [])[:3]),
        180,
    )
    _ctx._update_milestones_and_kpi(ctx, "suggester")
    if ctx.trace:
        plan_now = ctx.blackboard.get("repair_plan") or {}
        _pt._record_handoff_snapshot(
            ctx.trace,
            stage="suggester_handoff",
            from_role="suggester",
            to_role="fixer",
            attempt=attempt,
            features=_pt._build_repair_plan_features(ctx.blackboard.get("repair_plan"), ctx.blackboard["escalations"]),
            extra={
                "action": "synthesized_fallback" if plan_now.get("_synthesized") else (sug_payload or {}).get("action", "plan"),
                "outcome": sug_outcome,
                "synthesized": bool(plan_now.get("_synthesized")),
                "sug_prompt_breakdown": sug_prompt_breakdown,
            },
        )
    return "plan_ready", sug_payload, sug_outcome, sug_prompt_breakdown


def run_suggester_node(ctx: SimpleNamespace, transition_fn: Any, state_in: dict[str, Any]) -> Any:
    rem = _common.client_remaining_calls(ctx.client)
    if rem is not None and rem <= 0:
        return transition_fn(state_in, "suggester", "fallback", "budget_exhausted", "Model API call limit reached")
    if rem is not None and rem <= ctx.budgets["verifier_reserve"]:
        return transition_fn(state_in, "suggester", "fixer", "reserve_skip_plan", "Remaining budget reserved for verification")
    outcome_kind, sug_payload, _sug_out, _bd = _call_hook(
        "_exec_suggester_step",
        _exec_suggester_step,
        ctx,
        attempt=ctx.escalations_used + 1,
        previous_role=str(state_in.get("previous_role") or ""),
    )
    if outcome_kind == "relocalize":
        reason = str((sug_payload or {}).get("reason", ""))
        return transition_fn(
            state_in, "suggester", "navigator", "relocalize", reason,
            update={"relocalize_reason": reason},
        )
    return transition_fn(
        state_in, "suggester", "fixer", (sug_payload or {}).get("action", "plan"), "RepairPlan ready",
        update={"route": "planned"},
    )
