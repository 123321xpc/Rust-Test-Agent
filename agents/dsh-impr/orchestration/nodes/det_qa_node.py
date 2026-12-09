"""Deterministic QA graph node: verification gate, retry routing, and soft nudges."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import re
import sys
import time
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
_CFG = _common.ORCHESTRATION_CFG
_bb_views = _load_locate_module("orchestration/blackboard_views.py")
_entry = _load_locate_module("orchestration/entry_routing.py")
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_qa = _load_locate_module("orchestration/qa_checks.py")
_role = _load_locate_module("orchestration/role_tools_and_llm.py")
_pt = _load_locate_module("orchestration/prompts_and_telemetry.py")
_fixer_node = _load_locate_module("orchestration/nodes/fixer_node.py")
_tools_helpers = _load_locate_module("tools.py")


def _exec_det_qa_step(
    ctx: SimpleNamespace,
    *,
    fix_payload: dict[str, Any] | None,
    fix_outcome: str,
    in_rescue_pass: bool,
    fix_prompt_breakdown: dict[str, Any],
    attempt: int,
) -> dict[str, Any]:
    det_qa = _call_hook(
        "run_deterministic_qa_checks",
        _qa.run_deterministic_qa_checks,
        ctx.state, ctx.issue_contract,
        repair_plan=ctx.blackboard.get("repair_plan"),
        blackboard=ctx.blackboard,
    )
    if det_qa.get("selected") and hasattr(ctx.state, "select_reduced_tests"):
        post_rt = ctx.state.select_reduced_tests(det_qa["selected"], max_hops=1)
        _bb_views.update_reduced_tests_snapshot(ctx.blackboard, post_rt)
    _ctx._update_milestones_and_kpi(ctx, "fixer", det_qa=det_qa)

    if ctx.trace:
        _pt._record_handoff_snapshot(
            ctx.trace,
            stage="fixer_handoff",
            from_role="fixer",
            to_role="qa",
            attempt=attempt,
            features=_pt._build_fixer_handoff_features(ctx.state, ctx.blackboard, det_qa=det_qa),
            extra={
                "action": (fix_payload or {}).get("action", "incomplete"),
                "outcome": fix_outcome,
                "in_rescue_pass": in_rescue_pass,
                "fix_prompt_breakdown": fix_prompt_breakdown,
            },
        )
    return det_qa


def _handle_low_budget_det_qa_bypass(ctx: SimpleNamespace, det_qa: dict[str, Any]) -> str:
    selected = det_qa["selected"]
    hygiene = det_qa["hygiene"]
    missing_apis = det_qa["missing_contract_apis"]
    ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
    if ctx.trace:
        consistency_pending = bool(ctx.blackboard.get("_qa_repair_pending"))
        if consistency_pending:
            _pt._record_consistency_blocked(
                ctx.trace, ctx.blackboard, ctx.state.patch, ctx.blackboard.get("_last_qa_payload"),
                reason="Verifier rejection was followed by budget exhaustion before a repair could be re-verified.",
                attempt=ctx.qa_rounds + 1,
                decision="REJECT",
            )
            ctx.trace.record("qa_gate", deterministic_ok=True, llm_decision="CONSISTENCY_BLOCKED", missing_apis=missing_apis)
        else:
            ctx.trace.record("qa_gate", deterministic_ok=True, llm_decision="BYPASS_LOW_BUDGET", missing_apis=missing_apis)
        _pt._record_plan_consistency_audit(
            ctx.trace, ctx.blackboard, ctx.state.patch, None,
            attempt=ctx.qa_rounds + 1, outcome="bypassed_low_budget",
        )
        _pt._record_handoff_snapshot(
            ctx.trace,
            stage="verifier_handoff",
            from_role="verifier",
            to_role="submission",
            attempt=ctx.qa_rounds + 1,
            features=_pt._build_verifier_handoff_features(ctx.blackboard.get("_last_qa_payload") if consistency_pending else None),
            extra={
                "decision": "CONSISTENCY_BLOCKED" if consistency_pending else "BYPASS_LOW_BUDGET",
                "outcome": "blocked" if consistency_pending else "bypassed",
                "ver_prompt_chars": 0,
            },
        )
    return ctx.state.patch


def _assess_external_assertion_exempt(
    ctx: SimpleNamespace,
    changed_files_now: set[str],
    touches_proc_macro_crate: bool,
) -> tuple[bool, str]:
    """Return (exempt, reason) when modified code cannot be directly imported by external tests/ probes."""
    if touches_proc_macro_crate:
        return True, "proc_macro_crate"
    ckg = _entry._active_ckg(ctx)
    root = getattr(ctx.state, "root", None)
    rs_files = sorted(p for p in changed_files_now if p.endswith(".rs"))
    if ckg is None or root is None or not rs_files:
        return False, ""
    changed_by_file = _pt._changed_lines_by_file(ctx.state, rs_files)
    if not changed_by_file:
        return False, ""
    root_res = Path(root).resolve()
    matched_items = 0
    for rel, lines in changed_by_file.items():
        if not lines:
            continue
        try:
            parsed = ckg.get_parsed_file((root_res / rel).resolve())
        except Exception:
            parsed = None
        if parsed is None:
            return False, ""
        line_set = set(lines)
        for item in getattr(parsed, "items", ()) or ():
            if item.get("is_test"):
                continue
            kind = str(item.get("kind") or "")
            if kind not in ("fn", "struct", "enum", "trait", "type", "const", "static", "macro"):
                continue
            s_ln = int(item.get("line") or 0)
            e_ln = int(item.get("end_line") or s_ln)
            if s_ln <= 0 or not any(s_ln <= ln <= e_ln for ln in line_set):
                continue
            matched_items += 1
            vis = str(item.get("vis") or "").strip()
            enc = str(item.get("enclosing") or "").strip()
            is_trait_impl_fn = kind == "fn" and enc.startswith("impl") and " for " in enc
            if vis == "pub" or is_trait_impl_fn or (kind == "macro" and item.get("is_macro_export")):
                return False, ""
    if matched_items > 0:
        return True, "modified_items_not_externally_pub"
    return False, ""


def run_deterministic_qa_node(ctx: SimpleNamespace, transition_fn: Any, state_in: dict[str, Any], end_node: Any) -> Any:
    fix_payload = state_in.get("fix_payload")
    fix_outcome = state_in.get("fix_outcome", "")
    in_rescue_pass = bool(state_in.get("in_rescue_pass"))
    fix_prompt_breakdown = state_in.get("fix_prompt_breakdown") or {}
    rem_pre = _common.client_remaining_calls(ctx.client)
    ctx.blackboard["_in_rescue_or_low_budget_qa"] = bool(
        in_rescue_pass
        or fix_outcome in ("reserve_reached", "stage_cap_reached")
        or (rem_pre is not None and rem_pre <= ctx.budgets["verifier_reserve"] + 2)
    )
    try:
        det_qa = _call_hook(
            "_exec_det_qa_step",
            _exec_det_qa_step,
            ctx,
            fix_payload=fix_payload,
            fix_outcome=fix_outcome,
            in_rescue_pass=in_rescue_pass,
            fix_prompt_breakdown=fix_prompt_breakdown,
            attempt=ctx.escalations_used + ctx.qa_rounds + 1,
        )
    finally:
        ctx.blackboard.pop("_in_rescue_or_low_budget_qa", None)
    ctx.blackboard["last_det_qa"] = det_qa
    if ctx.trace and det_qa.get("breaking_contract_isolation_proof"):
        ctx.trace.record(
            "breaking_contract_isolation_proof",
            **det_qa["breaking_contract_isolation_proof"],
        )
    rem = _common.client_remaining_calls(ctx.client)
    is_single_topo = getattr(ctx, "topology_mode", "adaptive") == "single"
    if not det_qa["ok"]:
        if is_single_topo:
            fallback = _qa._try_degraded_patch_fallback(
                ctx.state,
                trace=ctx.trace,
                allow_unverified_compiling=True,
                issue_contract=ctx.issue_contract,
                blackboard=ctx.blackboard,
            )
            if fallback:
                if ctx.trace:
                    ctx.trace.record("degraded_patch_fallback", patch=fallback, stage="single_deterministic_qa_fallback")
                return transition_fn(
                    state_in, "deterministic_qa", end_node, "single_fallback_submit", det_qa.get("reason", ""),
                    update={"final_patch": fallback, "det_qa": det_qa},
                )
            return transition_fn(
                state_in, "deterministic_qa", "fallback", "single_det_qa_failed", det_qa.get("reason", ""),
                update={"error_message": f"Single-agent failed deterministic QA verification: {det_qa['reason']}"},
            )
        if (rem is not None and rem <= 1) or fix_outcome in ("reserve_reached", "stage_cap_reached") or in_rescue_pass:
            fallback = _qa._try_degraded_patch_fallback(
                ctx.state,
                trace=ctx.trace,
                allow_unverified_compiling=True,
                issue_contract=ctx.issue_contract,
                blackboard=ctx.blackboard,
            )
            if fallback:
                if rem is not None and rem >= 3 and not in_rescue_pass:
                    det_qa = _call_hook(
                        "run_deterministic_qa_checks",
                        _qa.run_deterministic_qa_checks,
                        ctx.state, ctx.issue_contract,
                        repair_plan=ctx.blackboard.get("repair_plan"),
                        blackboard=ctx.blackboard,
                    )
                if not det_qa["ok"] or rem is None or rem <= 2 or in_rescue_pass:
                    if ctx.trace:
                        ctx.trace.record("degraded_patch_fallback", patch=fallback, stage="deterministic_qa_fallback")
                    return transition_fn(
                        state_in, "deterministic_qa", end_node, "compiling_snapshot_fallback", det_qa.get("reason", ""),
                        update={"final_patch": fallback, "det_qa": det_qa},
                    )

    if not det_qa["ok"]:
        if fix_outcome == "reserve_reached" or (rem is not None and rem <= ctx.budgets["verifier_reserve"]):
            if not ctx.rescue_attempted and (rem is None or rem >= 2) and _common.call_extract_selected(ctx.state):
                msg = (
                    f"LOW BUDGET RESCUE ({rem} API calls remaining): Deterministic QA failed with: {det_qa['reason']}. "
                    "Fix ONLY this verification blocker (e.g., run the missing cargo_check / cargo_test or resolve the compiler error) "
                    "and call submit_for_qa immediately."
                )
                ctx.last_qa_feedback = msg
                ctx.fix_session_history = None
                if ctx.trace:
                    ctx.trace.record("qa_gate", deterministic_ok=False, reason=det_qa["reason"], qa_round=ctx.qa_rounds + 1, rescue=True)
                return transition_fn(
                    state_in, "deterministic_qa", "fixer", "rescue_fix", det_qa["reason"],
                    update={"last_qa_feedback": msg},
                )
            return transition_fn(
                state_in, "deterministic_qa", "fallback", "reserve_exhausted", det_qa["reason"],
                update={"error_message": f"Agent failed deterministic QA verification: {det_qa['reason']}"},
            )

        stuck_now = ctx.state.stuck_status()
        if _tools_helpers.is_env_dependency_blocker(det_qa.get("reason", "")):
            ctx.blackboard["environment_blocker"] = True
        reason_txt = str(det_qa.get("reason") or "")
        is_post_strip_compile_fail = reason_txt.startswith("Post-strip check failed:")
        compile_retries_now = int(ctx.blackboard.get("_det_qa_compile_retries") or 0)
        is_non_substantive_fail = reason_txt.startswith("Submission gate failed:") and (
            "only comments/blank lines" in reason_txt
            or "No substantive production-code changes" in reason_txt
        )
        non_sub_retries_now = int(ctx.blackboard.get("_det_qa_non_sub_retries") or 0)
        should_escalate = (
            not ctx.blackboard.get("environment_blocker")
            and not ctx.blackboard.get("replan_pruned")
            and ctx.escalations_used < ctx.max_escalations
            and _entry._can_cross_role_bounce(ctx)
            and (rem is None or rem > ctx.budgets["verifier_reserve"] + 6)
            and (
                fix_outcome == "stage_cap_reached"
                or stuck_now.get("compile_repeats", 0) >= 2
                or stuck_now.get("test_repeats", 0) >= 2
                or stuck_now.get("oscillation_hits", 0) >= 2
                or stuck_now.get("compile_divergence_streak", 0) >= 3
                or (is_non_substantive_fail and non_sub_retries_now >= 1)
            )
        )
        if should_escalate:
            prefer_nav_stall = bool(
                ctx.blackboard.get("_direct_fixer_entry")
                and not ctx.blackboard.get("repair_plan")
                and int(ctx.blackboard.get("relocalize_count") or 0) == 0
            )
            allow_non_sub_replan = (
                is_non_substantive_fail
                and non_sub_retries_now >= 1
                and not ctx.blackboard.get("_non_sub_replan_used")
            )
            raw_route = (
                "suggester"
                if allow_non_sub_replan
                else _ctx._classify_failure_route(det_qa.get("reason", ""), stuck_now, prefer_navigator_on_stall=prefer_nav_stall)
            )
            failure_route, to_role = _ctx._resolve_escalation_target(ctx, raw_route)
            if allow_non_sub_replan:
                to_role = "suggester"
            reason = f"Fixer ended without passing verification ({fix_outcome}): {det_qa['reason']}"
            pruned_edge = False
            if to_role == "suggester":
                replan_cap = max(1, int(ctx.blackboard.get("replan_count") or 0) + 1) if allow_non_sub_replan else 1
                prune, prune_reason = _ctx._should_prune_suggester_replan(ctx, max_replans=replan_cap)
                if prune:
                    ctx.blackboard["pruned_replans"] = int(ctx.blackboard.get("pruned_replans") or 0) + 1
                    ctx.blackboard["replan_pruned"] = True
                    if ctx.trace:
                        ctx.trace.record("graph_edge_pruned", from_role="deterministic_qa", to_role="suggester", reason=prune_reason)
                    pruned_edge = True
                elif allow_non_sub_replan:
                    ctx.blackboard["_non_sub_replan_used"] = True
                    ctx.blackboard["_det_qa_non_sub_retries"] = 0
                    _ctx._append_cognitive_entry(
                        ctx,
                        source="deterministic_qa",
                        actual=reason_txt,
                        falsified="previous edit reverted leaving only comments/blank lines; pick a local method-level fix without invasive struct changes",
                    )
            if not pruned_edge:
                _call_hook(
                    "_record_escalation",
                    _fixer_node._record_escalation,
                    ctx,
                    from_role="fixer",
                    to_role=to_role,
                    failure_route=failure_route,
                    reason=reason,
                )
                ctx.last_qa_feedback = ""
                if to_role == "navigator":
                    return transition_fn(
                        state_in, "deterministic_qa", "navigator", "escalate_relocalize", det_qa["reason"],
                        update={"relocalize_reason": reason, "last_qa_feedback": ""},
                    )
                ctx.route = "planned"
                return transition_fn(
                    state_in, "deterministic_qa", "suggester", "escalate_replan", det_qa["reason"],
                    update={"route": "planned", "last_qa_feedback": ""},
                )

        is_no_prod_edits = reason_txt == "No production source changes were made." and fix_outcome == "no_handoff"
        no_edit_retries_now = int(ctx.blackboard.get("_det_qa_no_edit_retries") or 0)
        round_retries_now = int(ctx.blackboard.get("_det_qa_round_retries") or 0)
        det_qa_total_now = int(ctx.blackboard.get("_det_qa_total_retries") or 0)
        det_qa_round_cap = _CFG.det_qa_round_cap
        det_qa_total_cap = _CFG.det_qa_total_cap
        patch_sha_now = ""
        if hasattr(ctx.state, "build_patch"):
            patch_txt_now = ctx.state.build_patch(_common.call_extract_selected(ctx.state)) or ""
            patch_sha_now = hashlib.sha256(patch_txt_now.encode("utf-8", errors="replace")).hexdigest()[:16]
        cur_fail_sig = (reason_txt, patch_sha_now)
        same_fail_as_last = bool(reason_txt and ctx.blackboard.get("_det_qa_last_fail_sig") == cur_fail_sig)
        ctx.blackboard["_det_qa_last_fail_sig"] = cur_fail_sig
        can_det_qa_retry = (
            not same_fail_as_last
            and round_retries_now < det_qa_round_cap
            and det_qa_total_now < det_qa_total_cap
            and (
                no_edit_retries_now < 1
                if is_no_prod_edits
                else (
                    non_sub_retries_now < 1
                    if is_non_substantive_fail
                    else (compile_retries_now < 1 if is_post_strip_compile_fail else True)
                )
            )
            and (rem is None or rem > ctx.budgets["verifier_reserve"] + 2)
        )
        if can_det_qa_retry:
            ctx.blackboard["_det_qa_round_retries"] = round_retries_now + 1
            ctx.blackboard["_det_qa_total_retries"] = det_qa_total_now + 1
            if is_no_prod_edits:
                ctx.blackboard["_det_qa_no_edit_retries"] = no_edit_retries_now + 1
            elif is_non_substantive_fail:
                ctx.blackboard["_det_qa_non_sub_retries"] = non_sub_retries_now + 1
            elif is_post_strip_compile_fail:
                ctx.blackboard["_det_qa_compile_retries"] = compile_retries_now + 1
            prefix = (
                "Architect replan was pruned (no further escalation); resolve this directly: "
                if ctx.blackboard.get("replan_pruned")
                else ""
            )
            msg = f"{prefix}Deterministic QA gate failed: {det_qa['reason']}"
            if is_non_substantive_fail:
                msg += (
                    " (Your working copy contains ONLY comments/blank lines after reverting earlier edits. "
                    "Do NOT leave dangling comments or retry the reverted struct-layout edit; inspect the target methods "
                    "directly and apply a local code fix using existing helpers/methods, or revert cleanly and call request_replan.)"
                )
            ctx.last_qa_feedback = msg
            ctx.fix_session_history = (
                None
                if (is_no_prod_edits or is_non_substantive_fail)
                else (
                    _role._bound_slice_history(ctx.fix_session_history, max_messages=80)
                    if ctx.fix_session_history
                    else None
                )
            )
            if ctx.trace:
                ctx.trace.record("qa_gate", deterministic_ok=False, reason=det_qa["reason"], qa_round=ctx.qa_rounds)
            return transition_fn(
                state_in, "deterministic_qa", "fixer", "det_qa_retry", det_qa["reason"],
                update={"last_qa_feedback": msg},
            )
        if (
            ctx.blackboard.get("_direct_fixer_entry")
            and getattr(ctx, "topology_mode", "adaptive") != "single"
            and not ctx.blackboard.get("repair_plan")
            and int(ctx.blackboard.get("relocalize_count") or 0) == 0
            and not ctx.blackboard.get("environment_blocker")
            and ctx.escalations_used < ctx.max_escalations
            and _entry._can_cross_role_bounce(ctx)
            and (rem is None or rem > ctx.budgets["verifier_reserve"] + 20)
        ):
            reason = f"Direct Fixer entry exhausted deterministic QA without passing verification: {det_qa['reason']}"
            _call_hook(
                "_record_escalation",
                _fixer_node._record_escalation,
                ctx,
                from_role="fixer",
                to_role="navigator",
                failure_route="navigator",
                reason=reason,
            )
            ctx.last_qa_feedback = ""
            return transition_fn(
                state_in, "deterministic_qa", "navigator", "escalate_relocalize", det_qa["reason"],
                update={"relocalize_reason": reason, "last_qa_feedback": ""},
            )
        return transition_fn(
            state_in, "deterministic_qa", "fallback", "det_qa_exhausted", det_qa["reason"],
            update={"error_message": f"Agent failed deterministic QA verification: {det_qa['reason']}"},
        )

    ctx.blackboard.pop("_det_qa_last_fail_sig", None)
    rem = _common.client_remaining_calls(ctx.client)
    if rem is not None and rem <= 2:
        patch = _call_hook("_handle_low_budget_det_qa_bypass", _handle_low_budget_det_qa_bypass, ctx, det_qa)
        return transition_fn(
            state_in, "deterministic_qa", end_node, "low_budget_bypass", "Remaining API calls <= 2",
            update={"final_patch": patch, "det_qa": det_qa},
        )

    current_rev = getattr(ctx.state, "_revision", None)
    smoke_passed = sum(1 for item in (det_qa.get("existing_test_smoke") or []) if item.get("status") == "passed")
    exec_targets_now = [
        item for item in (det_qa.get("executed_test_targets") or [])
        if current_rev is None or item.get("observed_revision") in (None, current_rev)
    ]
    exec_passed = sum(
        1 for item in exec_targets_now
        if item.get("status") == "passed"
        and (int(item.get("executed") or 0) > 0 or item.get("target") == "doc" or "executed" not in item)
    )
    exec_failed = any(item.get("status") == "failed" for item in exec_targets_now)
    blocking_smoke = any(
        isinstance(s, dict) and s.get("status") == "failed" and _qa._classify_smoke_failure(s) in ("code", "snapshot_diff")
        for s in (det_qa.get("existing_test_smoke") or [])
    )
    if is_single_topo:
        selected = det_qa["selected"]
        hygiene = det_qa["hygiene"]
        ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
        _ctx._update_milestones_and_kpi(ctx, "deterministic_qa", det_qa=det_qa, ver_payload={"decision": "APPROVE"})
        if ctx.trace:
            ctx.trace.record(
                "qa_gate",
                deterministic_ok=True,
                llm_decision="SINGLE_DIRECT_APPROVE",
                missing_apis=[],
                smoke_passed=smoke_passed,
            )
        return transition_fn(
            state_in,
            "deterministic_qa",
            end_node,
            "single_direct_submit",
            "Single-agent topology finished without multi-round QA loop",
            update={"final_patch": ctx.state.patch, "det_qa": det_qa},
        )
    patch_now = (det_qa.get("hygiene") or {}).get("patch") or ""
    changed_files_now = set(_qa._patch_file_changes(patch_now)) if patch_now else set()
    dropped_unhandled_companions = [
        p for p in (ctx.blackboard.get("dropped_nav_companions") or [])
        if p not in changed_files_now
    ]
    if dropped_unhandled_companions:
        det_qa["dropped_nav_companions"] = dropped_unhandled_companions

    ws_summary_low = str(ctx.blackboard.get("workspace_summary") or "").lower()
    pm_manifests: list[str] = []
    root_pm = Path(ctx.state.root).resolve() if getattr(ctx.state, "root", None) is not None else None
    if root_pm is not None and hasattr(ctx.state, "_scan_package_manifests"):
        try:
            for _pname, _mpath in (ctx.state._scan_package_manifests() or {}).items():
                try:
                    if re.search(r"(?m)^\s*proc[-_]macro\s*=\s*true\b", _mpath.read_text(encoding="utf-8", errors="replace")[:4000]):
                        rel_pm = _mpath.resolve().relative_to(root_pm).as_posix() if _mpath.resolve().is_relative_to(root_pm) else _mpath.name
                        pm_manifests.append(rel_pm)
                except OSError:
                    pass
        except Exception:
            pm_manifests = []
    has_proc_macro_crate = bool(pm_manifests) or ("proc-macro" in ws_summary_low)
    touches_proc_macro_crate = False
    if has_proc_macro_crate and root_pm is not None:
        pm_dirs = {(root_pm / p).parent.resolve() for p in pm_manifests}
        for mf_pm in _common.find_cargo_manifests_for_paths(root_pm, changed_files_now):
            if mf_pm.parent.resolve() in pm_dirs:
                touches_proc_macro_crate = True
                break
            try:
                if re.search(r"(?m)^\s*proc[-_]macro\s*=\s*true\b", mf_pm.read_text(encoding="utf-8", errors="replace")[:4000]):
                    touches_proc_macro_crate = True
                    break
            except OSError:
                pass
    unverified_proc_macro_producer = bool(
        has_proc_macro_crate
        and not touches_proc_macro_crate
        and bool(re.search(r"#\[|\b(?:proc[-_ ]?macro|macro|attribute)\b", str(ctx.issue or ""), re.I))
    )
    det_qa["proc_macro_crates"] = sorted(pm_manifests)
    det_qa["unverified_proc_macro_producer"] = unverified_proc_macro_producer
    ext_exempt, ext_exempt_reason = _assess_external_assertion_exempt(ctx, changed_files_now, touches_proc_macro_crate)
    det_qa["external_assertion_exempt"] = ext_exempt
    det_qa["external_assertion_exempt_reason"] = ext_exempt_reason

    missing_apis_det = list(det_qa.get("missing_contract_apis") or [])
    det_qa_api_now = int(ctx.blackboard.get("_det_qa_api_retries") or 0)
    if (
        missing_apis_det
        and det_qa_api_now < 2
        and (rem is None or rem > ctx.budgets["verifier_reserve"] + 2)
    ):
        ctx.blackboard["_det_qa_api_retries"] = det_qa_api_now + 1
        msg = (
            "Deterministic QA found missing/unexported public API(s): "
            + ", ".join(missing_apis_det)
            + ". Implement and publicly export all of them in-place, run cargo_test, and call submit_for_qa."
        )
        ctx.last_qa_feedback = msg
        ctx.fix_session_history = (
            _role._bound_slice_history(ctx.fix_session_history, max_messages=80)
            if ctx.fix_session_history
            else None
        )
        if ctx.trace:
            ctx.trace.record("qa_gate", deterministic_ok=False, reason=msg, qa_round=ctx.qa_rounds)
        return transition_fn(
            state_in, "deterministic_qa", "fixer", "det_qa_missing_apis", msg,
            update={"last_qa_feedback": msg, "det_qa": det_qa},
        )

    start_mono = getattr(ctx, "run_start_monotonic", None)
    elapsed_mono = (time.monotonic() - start_mono) if isinstance(start_mono, (int, float)) else 0.0
    wall_clock_bypass = (
        elapsed_mono >= _CFG.verifier_skip_wall_clock_sec
        and bool(det_qa.get("ok"))
        and not det_qa.get("existing_test_failures")
        and not det_qa.get("missing_contract_apis")
    )
    if wall_clock_bypass:
        selected = det_qa["selected"]
        hygiene = det_qa["hygiene"]
        ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
        reason_str = f"Wall-clock budget ({elapsed_mono:.0f}s >= {_CFG.verifier_skip_wall_clock_sec}s) reached with passing deterministic QA."
        _ctx._update_milestones_and_kpi(ctx, "deterministic_qa", det_qa=det_qa, ver_payload={"decision": "APPROVE"})
        if ctx.trace:
            ctx.trace.record(
                "qa_gate",
                deterministic_ok=True,
                llm_decision="BYPASS_WALL_CLOCK",
                missing_apis=[],
                smoke_passed=smoke_passed,
                executed_passed=exec_passed,
            )
        return transition_fn(
            state_in,
            "deterministic_qa",
            end_node,
            "wall_clock_bypass",
            reason_str,
            update={"final_patch": ctx.state.patch, "det_qa": det_qa},
        )

    same_fn_siblings = [
        m for m in (det_qa.get("sibling_pattern_matches") or [])
        if isinstance(m, dict) and m.get("same_enclosing_fn")
    ]
    if (
        same_fn_siblings
        and not ctx.blackboard.get("_det_qa_sibling_nudge_sent")
        and int(ctx.qa_rounds or 0) == 0
        and (rem is None or rem > ctx.budgets["verifier_reserve"] + 2)
    ):
        ctx.blackboard["_det_qa_sibling_nudge_sent"] = True
        preview = ", ".join(
            f"{m.get('path')}:{m.get('line')}"
            + (f" ({m.get('enclosing_fn')}: {str(m.get('pattern') or '')[:80]})" if m.get("enclosing_fn") else "")
            for m in same_fn_siblings[:4]
        )
        msg = (
            "Deterministic QA review check (one-time): Check matching pattern(s) inside the same function: "
            f"{preview}. Inspect whether those sibling branches need the same fix, and call submit_for_qa."
        )
        ctx.last_qa_feedback = msg
        ctx.fix_session_history = (
            _role._bound_slice_history(ctx.fix_session_history, max_messages=80)
            if ctx.fix_session_history
            else None
        )
        if ctx.trace:
            ctx.trace.record("qa_gate", deterministic_ok=False, reason=msg, qa_round=ctx.qa_rounds)
        return transition_fn(
            state_in, "deterministic_qa", "fixer", "det_qa_soft_nudge", msg,
            update={"last_qa_feedback": msg, "det_qa": det_qa},
        )

    selected_skip = det_qa.get("selected") or []
    has_rs_prod_edit = bool(det_qa.get("documentation_only")) or any(str(p).endswith(".rs") for p in selected_skip)
    untested_now = [str(x).strip() for x in (det_qa.get("untested_integration_targets") or []) if str(x).strip()]
    rel_stems = {Path(str(rt).split("::", 1)[0]).stem for rt in (det_qa.get("related_existing_tests") or []) if "::" in str(rt)}
    rec_names = {
        str(r.get("test_target") or "").strip()
        for r in ((ctx.blackboard.get("reduced_tests") or {}).get("recommended_targets") or [])
        if isinstance(r, dict) and not r.get("lib") and r.get("test_target")
    }
    high_sig_untested = [
        ut for ut in untested_now
        if (ut.rsplit(":", 1)[-1] in rel_stems) or (ut.rsplit(":", 1)[-1] in rec_names)
    ]
    unconfirmed_smoke = any(
        "BASELINE_UNCONFIRMED" in str(lbl) for lbl in (det_qa.get("existing_test_smoke_labels") or [])
    )
    adds_public_api = (
        _qa._diff_adds_public_api(patch_now)
        or bool(((ctx.blackboard.get("issue_contract") or {}).get("signals") or {}).get("mentions_new_api"))
    )
    low_risk_skip = (
        bool(det_qa.get("ok"))
        and det_qa.get("post_strip_status") == "passed"
        and has_rs_prod_edit
        and (exec_passed > 0 or (smoke_passed > 0 and not exec_failed))
        and not exec_failed
        and not blocking_smoke
        and not unconfirmed_smoke
        and not high_sig_untested
        and not det_qa.get("existing_test_failures")
        and not det_qa.get("missing_contract_apis")
        and not det_qa.get("sibling_pattern_matches")
        and not det_qa.get("added_inline_tests")
        and not det_qa.get("modified_inline_tests")
        and not det_qa.get("unverified_proc_macro_producer")
        and not (det_qa.get("breaking_contract_isolation_proof") or {}).get("allowed")
        and not adds_public_api
        and not (ctx.blackboard.get("last_verifier_probe"))
        and int(ctx.qa_rounds or 0) == 0
    )
    if low_risk_skip:
        selected = det_qa["selected"]
        hygiene = det_qa["hygiene"]
        ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
        reason_str = "Low-risk patch verified by deterministic QA and passing runtime tests; skipped LLM Verifier."
        _ctx._update_milestones_and_kpi(ctx, "deterministic_qa", det_qa=det_qa, ver_payload={"decision": "APPROVE"})
        if ctx.trace:
            ctx.trace.record(
                "qa_gate",
                deterministic_ok=True,
                llm_decision="DET_QA_VERIFIED_SKIP_VERIFIER",
                missing_apis=[],
                smoke_passed=smoke_passed,
                executed_passed=exec_passed,
            )
        return transition_fn(
            state_in,
            "deterministic_qa",
            end_node,
            "det_qa_verified",
            reason_str,
            update={"final_patch": ctx.state.patch, "det_qa": det_qa},
        )

    return transition_fn(
        state_in, "deterministic_qa", "verifier", "audit", "Deterministic checks passed",
        update={"det_qa": det_qa},
    )
