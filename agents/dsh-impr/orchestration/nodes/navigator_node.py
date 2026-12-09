"""Navigator graph node: initial localization, relocalization, and CoSIL reflective alignment."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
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
_entry = _load_locate_module("orchestration/entry_routing.py")
_contracts = _load_locate_module("orchestration/contracts_and_routing.py")
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_cosil = _load_locate_module("orchestration/cosil.py")
_qa = _load_locate_module("orchestration/qa_checks.py")
_role = _load_locate_module("orchestration/role_tools_and_llm.py")
_pt = _load_locate_module("orchestration/prompts_and_telemetry.py")
_repair_units = _load_locate_module("repair_units.py")
_repair_candidates = _load_locate_module("repair_candidates.py")


def _exec_navigator_initial(ctx: SimpleNamespace) -> tuple[str, list[str], str, bool]:
    nav_handoff, nav_holder = _call_hook(
        "_make_handoff_tools", _role._make_handoff_tools, "navigator", ctx.state, ctx.blackboard, ctx.nav_activity
    )
    nav_tools = _role._wrap_tools_for_role(
        "navigator", ctx.tools_by_name, _entry.navigator_allowed_tools(ctx), nav_handoff, nav_holder,
        ctx.state, ctx.client, _common.client_calls_made(ctx.client), ctx.budgets["navigator_cap"], ctx.nav_activity,
        blackboard=ctx.blackboard,
        trace=ctx.trace,
    )
    if "initial_retrieval_block" in ctx.blackboard:
        nav_retrieval_block = str(ctx.blackboard.get("initial_retrieval_block") or "")
    else:
        nav_retrieval_block, _hits, _seed_mod_files = _entry._build_initial_retrieval_block(ctx)
        ctx.blackboard["initial_retrieval_block"] = nav_retrieval_block
    ws_summary = str(ctx.blackboard.get("workspace_summary") or "")
    nav_prompt = (
        f"Issue:\n{ctx.issue}\n\n"
        f"{ws_summary}"
        f"{nav_retrieval_block}"
        "Locate root cause / candidate fault chains, inspect relevant symbols and callers, "
        "then call submit_localization_bundle."
    )
    ctx.state._submit_hint_override = "Call submit_localization_bundle(...) now to hand off findings."
    _wrapup_builder = (
        lambda b_msgs, w_msg: _call_hook(
            "_build_nav_wrapup_context",
            _cosil._build_nav_wrapup_context,
            ctx.issue, ctx.issue_contract, ctx.state, ctx.nav_activity, ctx.blackboard, b_msgs, w_msg,
        )
    ) if getattr(ctx, "cosil_enabled", True) else None
    nav_payload, nav_outcome = _call_hook(
        "_run_role_agent",
        _role._run_role_agent,
        "navigator", ctx.prompts_mod.NAVIGATOR_PROMPT, nav_prompt, nav_tools, nav_holder,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=ctx.budgets["navigator_cap"], reserve_floor=ctx.budgets["verifier_reserve"],
        max_continuations=1,
        continuation_fn=lambda r, s: "Wrap up exploration and call submit_localization_bundle(...) immediately.",
        handoff_only_tools=nav_handoff,
        wrapup_prompt="Exploration budget reached. Call submit_localization_bundle(...) IMMEDIATELY using the files and test outputs already observed.",
        wrapup_context_builder=_wrapup_builder,
        activity=ctx.nav_activity,
    )
    ctx.state._submit_hint_override = None
    _ctx._merge_activity_into_blackboard(ctx.blackboard, ctx.nav_activity)
    issue_syms = list(ctx.issue_contract.get("requested_symbols", [])) + list(ctx.issue_contract.get("new_api_candidates", []))
    nav_auto_synthesized = nav_payload is None
    ckg_nav = _entry._active_ckg(ctx)
    if nav_payload is None:
        fallback_task_kind = _contracts._apply_task_kind_to_context(
            ctx.blackboard, ctx.state, _contracts._infer_fallback_task_kind(ctx.issue)
        )
        fallback_chains = []
        if ckg_nav is not None:
            try:
                fallback_chains = ckg_nav.build_fault_chains(
                    ctx.issue_contract.get("requested_symbols", []),
                    seed_files=ctx.nav_activity["files_read"][:4],
                    max_chains=3,
                    issue_symbols=issue_syms,
                    excluded_nodes=set(ctx.blackboard.get("locate_falsified_nodes") or ()),
                    issue_text=ctx.issue,
                )
            except Exception as exc:
                _common.record_internal_warning(ctx.trace, "navigator.fallback_fault_chains", exc, blackboard=ctx.blackboard)
                fallback_chains = []
        fallback_paths = {
            n.get("path")
            for ch in fallback_chains
            for n in (ch.get("nodes") or ())
            if isinstance(n, dict) and n.get("path")
        }
        nav_payload = {
            "summary": f"Navigator budget finished. Files inspected: {ctx.nav_activity['files_read'][:6]}.",
            "candidate_chains": _ctx._validate_and_align_chains(fallback_chains, ctx.state, ctx.blackboard),
            "requested_apis": ctx.issue_contract.get("requested_symbols", []),
            "new_public_apis": [],
            "task_kind": fallback_task_kind,
            "needs_architecture_planning": len(fallback_paths) > 2,
            "notes": "Auto-synthesized bundle after stage cap.",
        }
    else:
        if len(nav_payload.get("candidate_chains", [])) <= 1 and ckg_nav is not None and nav_payload.get("needs_architecture_planning"):
            try:
                seeds = list(ctx.issue_contract.get("requested_symbols", [])) + ctx.nav_activity["symbols_queried"][:3]
                extra = ckg_nav.build_fault_chains(
                    seeds,
                    seed_files=ctx.nav_activity["files_read"][:3],
                    max_chains=3,
                    issue_symbols=issue_syms,
                    issue_text=ctx.issue,
                )
                if len(extra) > len(nav_payload.get("candidate_chains", [])):
                    nav_payload.setdefault("ckg_suggested_chains", extra)
            except Exception as exc:
                _common.record_internal_warning(ctx.trace, "navigator.augment_fault_chains", exc, blackboard=ctx.blackboard)
    ctx.blackboard["localization"] = nav_payload
    route, route_reasons = _contracts.route_after_navigation(ctx.blackboard, ctx.state)
    suggester_locked = route == "planned" and not nav_auto_synthesized
    aligned_payload = _cosil._run_nav_reflective_alignment(
        ctx, nav_handoff, nav_holder, nav_payload,
        nav_auto_synthesized=nav_auto_synthesized,
        nav_outcome=nav_outcome,
        suggester_locked=suggester_locked,
    )
    if aligned_payload is not nav_payload:
        nav_payload = aligned_payload
        ctx.blackboard["localization"] = nav_payload
        route, route_reasons = _contracts.route_after_navigation(ctx.blackboard, ctx.state)
    if getattr(ctx, "topology_mode", "adaptive") == "fixed" and route != "planned":
        route = "planned"
        route_reasons = list(route_reasons or []) + ["topology_fixed"]
    _ctx._refresh_sibling_contracts(ctx)
    _ctx._update_milestones_and_kpi(ctx, "navigator")

    ctx.state.save_checkpoint("pre_fix")
    ctx.route = route
    ctx.fix_session_history = None
    if ctx.trace:
        rt = ctx.blackboard.get("reduced_tests") or {}
        ctx.trace.record(
            "slice_computed",
            reduced_direct=rt.get("direct_count", 0),
            reduced_impact=rt.get("impact_count", 0),
            recommended_targets=len(rt.get("recommended_targets") or ()),
        )

    ctx.candidate_policy = (
        _repair_candidates.CandidatePolicy(ctx.blackboard, ctx.state, ctx.trace)
        if getattr(ctx, "candidate_comparison_enabled", True)
        else None
    )
    if ctx.candidate_policy is not None and nav_payload.get("unresolved_chain_ids"):
        ctx.candidate_policy.ambiguity(nav_payload["unresolved_chain_ids"], nav_payload.get("ambiguity_reason", ""))
    ctx.unit_coordinator = _repair_units.RepairUnitCoordinator(
        ctx.state, ctx.tools_by_name, ctx.blackboard, ctx.trace, candidate_policy=ctx.candidate_policy,
    )

    if ctx.trace:
        ctx.trace.record("adaptive_route", route=route, reasons=route_reasons)
        _pt._record_handoff_snapshot(
            ctx.trace,
            stage="navigator_handoff",
            from_role="navigator",
            to_role=("suggester" if route == "planned" else "fixer"),
            attempt=1,
            features=_pt._build_localization_features(
                ctx.blackboard,
                ctx.state,
            ),
            extra={
                "outcome": nav_outcome,
                "auto_synthesized": nav_auto_synthesized,
                "route": route,
                "route_reasons": route_reasons,
                "files_read_count": len(ctx.nav_activity.get("files_read", [])),
                "symbols_queried_count": len(ctx.nav_activity.get("symbols_queried", [])),
            },
        )
    return route, route_reasons, nav_outcome, nav_auto_synthesized


def _exec_navigator_relocalize(
    ctx: SimpleNamespace,
    reason: str,
    *,
    attempt: int,
    allow_fast_return: bool = False,
) -> tuple[str, list[str], str, Any]:
    if getattr(ctx, "cosil_enabled", True):
        _cosil._record_falsified_chains(ctx.blackboard)
    nav_handoff2, nav_holder2 = _call_hook(
        "_make_handoff_tools", _role._make_handoff_tools, "navigator", ctx.state, ctx.blackboard, ctx.nav_activity
    )
    nav_tools2 = _role._wrap_tools_for_role(
        "navigator", ctx.tools_by_name, _entry.navigator_allowed_tools(ctx), nav_handoff2, nav_holder2,
        ctx.state, ctx.client, _common.client_calls_made(ctx.client), max(4, ctx.budgets["navigator_cap"] // 2), ctx.nav_activity,
        blackboard=ctx.blackboard,
        trace=ctx.trace,
    )
    reloc_hints: list[str] = []
    if getattr(ctx, "cosil_enabled", True):
        falsified = list((ctx.blackboard.get("locate_falsified_nodes") or ())[:8])
        rem_visible = [
            v for v in (ctx.blackboard.get("locate_visible_nodes") or ())
            if v not in set(falsified)
        ][:8]
        ctx.nav_activity["visible_nodes"] = list(rem_visible)
        if falsified:
            reloc_hints.append(f"Prior falsified hypotheses/nodes (do NOT repeat): {', '.join(falsified)}")
        if rem_visible:
            reloc_hints.append(f"Remaining unexplored Graph Frontier (visible_nodes): {', '.join(rem_visible)}")
    reloc_hint_block = ("\n" + "\n".join(reloc_hints) + "\n") if reloc_hints else ""
    reloc_prompt = (
        f"Issue:\n{ctx.issue}\n\nPrevious localization was insufficient: {reason}.{reloc_hint_block}\n"
        "Search unexplored module/trait neighbors for the true implementation and call submit_localization_bundle."
    )
    _wrapup_builder2 = (
        lambda b_msgs, w_msg: _call_hook(
            "_build_nav_wrapup_context",
            _cosil._build_nav_wrapup_context,
            ctx.issue, ctx.issue_contract, ctx.state, ctx.nav_activity, ctx.blackboard, b_msgs, w_msg,
        )
    ) if getattr(ctx, "cosil_enabled", True) else None
    new_nav, reloc_nav_outcome = _call_hook(
        "_run_role_agent",
        _role._run_role_agent,
        "navigator", ctx.prompts_mod.NAVIGATOR_PROMPT, reloc_prompt, nav_tools2, nav_holder2,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=max(4, ctx.budgets["navigator_cap"] // 2), reserve_floor=ctx.budgets["verifier_reserve"],
        attempt=attempt, max_continuations=1,
        handoff_only_tools=nav_handoff2,
        wrapup_prompt="Relocalization budget reached. Call submit_localization_bundle(...) IMMEDIATELY.",
        wrapup_context_builder=_wrapup_builder2,
        activity=ctx.nav_activity,
    )
    prev_loc_sig = _contracts._localization_signature(ctx.blackboard.get("localization"))
    _ctx._merge_activity_into_blackboard(ctx.blackboard, ctx.nav_activity)
    if new_nav:
        ctx.blackboard["localization"] = new_nav
    else:
        falsified_set = {
            _common.normalize_rel_path(str(x).split(":", 1)[0])
            for x in (ctx.blackboard.get("locate_falsified_nodes") or ())
        }
        reloc_files = [
            _common.normalize_rel_path(f)
            for f in (ctx.nav_activity.get("files_read") or ())
            if f and not _common.is_non_prod_path(str(f)) and _common.normalize_rel_path(f) not in falsified_set
        ]
        if not reloc_files:
            reloc_files = [
                _common.normalize_rel_path(f)
                for f in (ctx.issue_contract.get("referenced_files") or ())
                if f and not _common.is_non_prod_path(str(f)) and _common.normalize_rel_path(f) not in falsified_set
            ]
        ckg_reloc = _entry._active_ckg(ctx)
        synth_chains: list[dict[str, Any]] = []
        if ckg_reloc is not None:
            seeds = list(ctx.nav_activity.get("symbols_queried") or ()) + list(
                ctx.issue_contract.get("requested_symbols") or ()
            )
            try:
                synth_chains = ckg_reloc.build_fault_chains(
                    seeds,
                    seed_files=reloc_files[:4],
                    max_chains=3,
                    issue_symbols=ctx.issue_contract.get("requested_symbols"),
                    excluded_nodes=set(ctx.blackboard.get("locate_falsified_nodes") or ()),
                    issue_text=ctx.issue,
                )
            except Exception as exc:
                _common.record_internal_warning(ctx.trace, "navigator.relocalize_fault_chains", exc, blackboard=ctx.blackboard)
                synth_chains = []
        if not synth_chains and reloc_files:
            synth_chains = [{
                "chain_id": "C1",
                "hypothesis": "Synthesized from Navigator relocalization reads after cap reached.",
                "nodes": [
                    {
                        "path": p,
                        "symbol": str((ctx.issue_contract.get("requested_symbols") or ["crate_root"])[0]).split("::")[-1],
                        "kind": "fn",
                        "role": "root_candidate",
                    }
                    for p in reloc_files[:3]
                ],
            }]
        if synth_chains:
            prev_loc = ctx.blackboard.get("localization") or {}
            ctx.blackboard["localization"] = {
                "summary": "Synthesized relocalized fault chain(s) from Navigator exploration.",
                "candidate_chains": _ctx._validate_and_align_chains(synth_chains[:3], ctx.state, ctx.blackboard),
                "requested_apis": prev_loc.get("requested_apis") or ctx.issue_contract.get("requested_symbols", []),
                "new_public_apis": prev_loc.get("new_public_apis") or ctx.issue_contract.get("new_api_candidates", []),
                "task_kind": prev_loc.get("task_kind") or _contracts._infer_fallback_task_kind(ctx.issue),
                "needs_architecture_planning": True,
                "notes": f"Auto-synthesized relocalization after {reloc_nav_outcome}.",
                "unresolved_chain_ids": [],
                "ambiguity_reason": "",
            }
    new_loc_sig = _contracts._localization_signature(ctx.blackboard.get("localization"))
    ctx.blackboard["relocalize_count"] = int(ctx.blackboard.get("relocalize_count") or 0) + 1
    ctx.blackboard["last_relocalize_unchanged"] = (new_loc_sig == prev_loc_sig)
    reloc_route, reloc_reasons = _contracts.route_after_navigation(ctx.blackboard, ctx.state)
    to_role = (
        "fixer"
        if (
            getattr(ctx, "topology_mode", "adaptive") != "fixed"
            and allow_fast_return
            and reloc_route == "fast"
            and ctx.blackboard.get("repair_plan") is None
            and int(ctx.blackboard.get("relocalize_count") or 0) <= 1
            and not ctx.blackboard.get("last_relocalize_unchanged")
        )
        else "suggester"
    )
    _ctx._refresh_sibling_contracts(ctx)
    _ctx._update_milestones_and_kpi(ctx, "navigator")
    if ctx.trace:
        _pt._record_handoff_snapshot(
            ctx.trace,
            stage="navigator_handoff",
            from_role="navigator",
            to_role=to_role,
            attempt=attempt,
            features=_pt._build_localization_features(
                ctx.blackboard,
                ctx.state,
            ),
            extra={
                "outcome": reloc_nav_outcome,
                "auto_synthesized": new_nav is None,
                "relocalized": True,
                "route": reloc_route,
                "route_reasons": reloc_reasons,
                "files_read_count": len(ctx.nav_activity.get("files_read", [])),
                "symbols_queried_count": len(ctx.nav_activity.get("symbols_queried", [])),
            },
        )
    if ctx.candidate_policy is not None:
        ctx.candidate_policy.relocalized()
    return to_role, reloc_reasons, reloc_nav_outcome, new_nav


def run_navigator_node(ctx: SimpleNamespace, transition_fn: Any, state_in: dict[str, Any]) -> Any:
    rem = _common.client_remaining_calls(ctx.client)
    if rem is not None and rem <= 0:
        return transition_fn(state_in, "navigator", "fallback", "budget_exhausted", "Model API call limit reached")
    reloc_reason = (state_in.get("relocalize_reason") or "").strip()
    if not reloc_reason and ctx.blackboard.get("localization") is None:
        route, reasons, _outcome, _auto = _call_hook("_exec_navigator_initial", _exec_navigator_initial, ctx)
        if getattr(ctx, "topology_mode", "adaptive") == "fixed" and route != "planned":
            route = "planned"
            reasons = list(reasons or []) + ["topology_fixed"]
        to_role = "suggester" if route == "planned" else "fixer"
        ctx.route = route
        return transition_fn(
            state_in, "navigator", to_role, f"handoff_{route}", "; ".join(reasons),
            update={"route": route, "relocalize_reason": ""},
        )
    to_role, reasons, _outcome, _new_nav = _call_hook(
        "_exec_navigator_relocalize",
        _exec_navigator_relocalize,
        ctx,
        reloc_reason or "Relocalization requested",
        attempt=ctx.escalations_used + 1,
        allow_fast_return=not bool(ctx.blackboard.get("qa_history")),
    )
    next_route = "planned" if to_role == "suggester" else "fast"
    ctx.route = next_route
    relation = "relocalized_to_plan" if to_role == "suggester" else "relocalized_fast"
    return transition_fn(
        state_in, "navigator", to_role, relation, "; ".join(reasons),
        update={"route": next_route, "relocalize_reason": ""},
    )
