"""Verifier graph node: adversarial LLM audit, convergence, stall/escalation checks."""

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
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_qa = _load_locate_module("orchestration/qa_checks.py")
_role = _load_locate_module("orchestration/role_tools_and_llm.py")
_pt = _load_locate_module("orchestration/prompts_and_telemetry.py")
_validators = _load_locate_module("orchestration/handoff_validators.py")
_fixer_node = _load_locate_module("orchestration/nodes/fixer_node.py")
_tools_helpers = _load_locate_module("tools.py")


def _exec_verifier_step(ctx: SimpleNamespace, det_qa: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    selected = det_qa["selected"]
    hygiene = det_qa["hygiene"]
    ver_activity: dict[str, Any] = {"files_read": [], "symbols_queried": []}
    ctx.blackboard["_last_det_qa"] = det_qa
    ver_handoff, ver_holder = _call_hook(
        "_make_handoff_tools", _role._make_handoff_tools, "verifier", ctx.state, ctx.blackboard, ver_activity
    )
    allowed_ver_tools = [
        t for t in _pt._VERIFIER_TOOLS
        if getattr(ctx, "verifier_probe_enabled", True) or t != "verifier_probe"
    ]
    ver_tools = _role._wrap_tools_for_role(
        "verifier", ctx.tools_by_name, allowed_ver_tools,
        ver_handoff, ver_holder, ctx.state, ctx.client, _common.client_calls_made(ctx.client),
        ctx.budgets["verifier_cap"], ver_activity,
        blackboard=ctx.blackboard,
        trace=ctx.trace,
    )
    verifier_patch = hygiene.get("patch") or ctx.state.build_patch(selected)
    ver_prompt = _call_hook(
        "_build_verifier_prompt",
        _pt._build_verifier_prompt,
        ctx.issue, ctx.issue_contract, det_qa, ctx.state, ctx.blackboard,
    )
    if getattr(ctx, "state", None) is not None:
        ctx.state._submit_hint_override = "Call submit_qa_decision('APPROVE' or 'REJECT', ...) now."
    try:
        ver_payload, ver_outcome = _call_hook(
            "_run_role_agent",
            _role._run_role_agent,
            "verifier", ctx.prompts_mod.VERIFIER_PROMPT, ver_prompt, ver_tools, ver_holder,
            model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
            compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
            chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
            stage_cap=ctx.budgets["verifier_cap"], reserve_floor=0,
            attempt=ctx.qa_rounds + 1, max_continuations=1,
            continuation_fn=lambda r, s: "Call submit_qa_decision('APPROVE' or 'REJECT', ...) promptly with your decision and concise evidence.",
            handoff_only_tools=ver_handoff,
            wrapup_prompt="Verification cap reached. Call submit_qa_decision('APPROVE' or 'REJECT', ...) IMMEDIATELY with concise evidence.",
            activity=ver_activity,
        )
    except Exception as exc:
        if not _role._is_cybersecurity_400_error(exc):
            raise
        ver_payload, ver_outcome = None, "gateway_400_blocked"
        if ctx.trace:
            ctx.trace.record("verifier_gateway_400", error=str(exc)[:240])
    finally:
        if getattr(ctx, "state", None) is not None:
            ctx.state._submit_hint_override = None
    probes = ver_activity.get("probe_results") or []
    runtime_failed_probes = [
        p for p in probes
        if _validators.VerifierHandoffService._is_probe_runtime_failure(p)
    ]
    any_probe_failed = bool(runtime_failed_probes)
    any_probe_regression = any(
        p.get("differential_quadrant") == "induced_regression"
        or p.get("probe_type") in ("existing_test", "snapshot")
        for p in runtime_failed_probes
    )
    assertion_probes = [p for p in probes if isinstance(p, dict) and p.get("probe_type") == "assertion"]
    compile_defect_only = (
        bool(assertion_probes)
        and all(_validators.VerifierHandoffService._is_probe_compile_defect(p) for p in assertion_probes)
        and not any_probe_failed
    )
    any_probe_env_blocked = any(
        _tools_helpers.is_env_dependency_blocker(
            f"{p.get('output_tail') or ''} {p.get('error') or ''} {p.get('baseline_note') or ''}"
        )
        for p in probes
        if isinstance(p, dict)
    )
    vacuous_pass_only = (
        bool(assertion_probes)
        and not any_probe_failed
        and all(p.get("differential_quadrant") == "vacuous_pass" for p in assertion_probes)
    )
    prev_vacuous_only = bool(ctx.blackboard.get("_last_ver_probe_vacuous_only"))
    ctx.blackboard["_last_ver_probe_failed"] = any_probe_failed
    ctx.blackboard["_last_ver_probe_regression"] = any_probe_regression
    ctx.blackboard["_last_ver_probe_compile_defect_only"] = compile_defect_only
    ctx.blackboard["_last_ver_probe_env_blocked"] = any_probe_env_blocked and not any_probe_failed
    ctx.blackboard["_prev_ver_probe_vacuous_only"] = prev_vacuous_only
    ctx.blackboard["_last_ver_probe_vacuous_only"] = vacuous_pass_only
    failed_assertions = [p for p in runtime_failed_probes if p.get("probe_type") == "assertion"]
    if failed_assertions:
        last_fa = failed_assertions[-1]
        ctx.blackboard["last_verifier_probe"] = {
            "differential_quadrant": str(last_fa.get("differential_quadrant") or "uncompared"),
            "baseline_status": str(last_fa.get("baseline_status") or ""),
            "failed_tests": list(last_fa.get("failed_tests") or [])[:5],
            "assertion_code": str(last_fa.get("assertion_code") or "")[:1200],
            "stdout_tail": str(last_fa.get("stdout_tail") or "")[-1000:],
            "baseline_note": str(last_fa.get("baseline_note") or ""),
        }
    else:
        ctx.blackboard.pop("last_verifier_probe", None)
    if any_probe_env_blocked and not any_probe_failed:
        ctx.blackboard["environment_blocker"] = True
    det_qa_clean = bool(
        det_qa.get("ok")
        and not det_qa.get("existing_test_failures")
        and not det_qa.get("missing_contract_apis")
        and not any_probe_failed
    )
    if not ver_payload:
        blocked = ver_activity.get("_last_blocked_approve") or {}
        if blocked:
            b_reason = str(blocked.get("reason") or "APPROVE was blocked by deterministic QA gate.")
            ver_payload = {
                "decision": "REJECT",
                "summary": b_reason[:400],
                "missing_requirements": list(blocked.get("missing") or []),
                "objections": [b_reason[:400]],
                "plan_consistency": "not_checked",
                "plan_conflicts": [],
            }
        elif det_qa_clean:
            ver_payload = {
                "decision": "APPROVE",
                "summary": "Deterministic QA checks passed with no failing tests or probes before Verifier stage budget ended.",
                "missing_requirements": [],
                "objections": [],
                "plan_consistency": "consistent",
                "plan_conflicts": [],
            }
        else:
            ver_payload = {
                "decision": "REJECT",
                "summary": "Verifier did not return a structured QA decision before its stage budget ended.",
                "missing_requirements": [],
                "objections": ["No structured Verifier decision was returned; the patch requires another audit before submission."],
                "plan_consistency": "not_checked",
                "plan_conflicts": [],
            }
    decision = str(ver_payload.get("decision", "REJECT")).strip().upper()
    if decision not in ("APPROVE", "REJECT"):
        decision = "REJECT"
        ver_payload["decision"] = decision
    if ver_payload:
        ctx.blackboard["qa_history"].append(dict(ver_payload))
    if ctx.trace:
        ctx.trace.record(
            "qa_gate", deterministic_ok=True, llm_decision=decision, payload=ver_payload,
            qa_round=ctx.qa_rounds + 1,
        )
        _pt._record_plan_consistency_audit(
            ctx.trace, ctx.blackboard, verifier_patch, ver_payload,
            attempt=ctx.qa_rounds + 1, outcome=ver_outcome,
        )
        _pt._record_handoff_snapshot(
            ctx.trace,
            stage="verifier_handoff",
            from_role="verifier",
            to_role=("submission" if decision == "APPROVE" else "fixer"),
            attempt=ctx.qa_rounds + 1,
            features=_pt._build_verifier_handoff_features(ver_payload),
            extra={
                "decision": decision,
                "outcome": ver_outcome,
                "ver_prompt_chars": len(ver_prompt),
            },
        )
    return decision, ver_payload, ver_outcome


def _extract_out_of_plan_reqs(
    ver_payload: dict[str, Any] | None,
    planned_scope: set[str],
    root_for_scope: Path | str | None,
) -> list[str]:
    """Extract production .rs/.toml out-of-plan file requirements cited by Verifier."""
    out_of_plan_reqs: list[str] = []
    if not root_for_scope:
        return out_of_plan_reqs
    payload = ver_payload or {}
    for req_txt in list(payload.get("missing_requirements") or []) + list(payload.get("objections") or []):
        req_s = str(req_txt)
        for cand in re.findall(r"([A-Za-z0-9_./-]+\.(?:rs|toml))(?!::)", req_s):
            norm = _common.normalize_rel_path(cand)
            if norm == "Cargo.toml" or norm.endswith("/Cargo.toml"):
                if not planned_scope or "manifest_path" in req_s:
                    continue
                if not re.search(
                    r"\b(?:features?|dep(?:endenc(?:y|ies))?|version|edition|package|workspace|crate-type|lints|enable|expose|declare|add|update|edit|modify)\b",
                    req_s,
                    re.I,
                ):
                    continue
            if not _common.is_non_prod_path(norm) and (Path(root_for_scope) / norm).is_file():
                if (not planned_scope or norm not in planned_scope) and norm not in out_of_plan_reqs:
                    out_of_plan_reqs.append(norm)
    return out_of_plan_reqs


def run_verifier_node(ctx: SimpleNamespace, transition_fn: Any, state_in: dict[str, Any], end_node: Any) -> Any:
    det_qa = state_in.get("det_qa") or {}
    selected = det_qa["selected"]
    hygiene = det_qa["hygiene"]
    decision, ver_payload, _ver_outcome = _call_hook("_exec_verifier_step", _exec_verifier_step, ctx, det_qa)
    _ctx._update_milestones_and_kpi(ctx, "verifier", det_qa=det_qa, ver_payload=ver_payload)

    if decision == "APPROVE":
        ctx.blackboard["_qa_repair_pending"] = False
        ctx.blackboard.pop("_last_qa_payload", None)
        ctx.blackboard.pop("last_verifier_probe", None)
        ctx.blackboard.pop("probe_dispute", None)
        ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
        return transition_fn(
            state_in, "verifier", end_node, "approve", ver_payload.get("summary", ""),
            update={"final_patch": ctx.state.patch},
        )

    ctx.blackboard["_qa_repair_pending"] = True
    ctx.blackboard["_last_qa_payload"] = dict(ver_payload)
    _ctx._reconcile_plan_with_qa_rejection(ctx.blackboard, ver_payload)
    _ctx._append_cognitive_entry(
        ctx,
        source="verifier",
        actual="; ".join(
            [str(x) for x in (ver_payload.get("missing_requirements") or [])]
            + [str(x) for x in (ver_payload.get("objections") or [])]
        ) or str(ver_payload.get("summary") or "REJECT"),
    )
    repair_feedback = _pt._format_qa_repair_feedback(
        ver_payload,
        round_number=ctx.qa_rounds + 1,
        probe_evidence=ctx.blackboard.get("last_verifier_probe"),
    )
    if det_qa.get("missing_contract_apis"):
        repair_feedback = (
            "MISSING PUBLIC API(S) (MUST IMPLEMENT): "
            + ", ".join(str(x) for x in det_qa["missing_contract_apis"])
            + "\n"
            + repair_feedback
        )
    rem_after_qa = _common.client_remaining_calls(ctx.client)
    cur_sig = _pt._repair_progress_signature(ctx.state)
    prev_qa_sig = ctx.blackboard.get("_last_qa_reject_sig")
    ctx.blackboard["_last_qa_reject_sig"] = cur_sig
    probe_only_reqs_empty = not [
        req for req in (ver_payload.get("missing_requirements") or [])
        if not any(tok in str(req).lower() for tok in ("probe", "cargo", "cache", "offline", "unverified", "compile"))
    ]
    env_or_compile_defect_probe_only = (
        (
            bool(ctx.blackboard.get("environment_blocker"))
            or bool(ctx.blackboard.get("_last_ver_probe_env_blocked"))
            or bool(ctx.blackboard.get("_last_ver_probe_compile_defect_only"))
        )
        and bool(det_qa.get("ok"))
        and not det_qa.get("existing_test_failures")
        and not det_qa.get("missing_contract_apis")
        and not det_qa.get("added_inline_tests")
        and not det_qa.get("modified_inline_tests")
        and not bool(ctx.blackboard.get("_last_ver_probe_failed"))
        and probe_only_reqs_empty
    )
    if env_or_compile_defect_probe_only:
        ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
        stall_msg = (
            "QA halted on probe compile-defect-only rejection."
            if ctx.blackboard.get("_last_ver_probe_compile_defect_only")
            else "QA halted on environment-blocked probe rejection."
        )
        _pt._record_consistency_blocked(
            ctx.trace, ctx.blackboard, ctx.state.patch, ver_payload,
            reason=stall_msg,
            attempt=ctx.qa_rounds + 1,
        )
        return transition_fn(
            state_in, "verifier", end_node, "qa_stall_stop", stall_msg,
            update={"final_patch": ctx.state.patch},
        )
    escalate_qa, esc_reason = _pt._should_escalate_qa_to_architect(
        det_qa,
        ctx.blackboard["qa_history"],
        ctx.qa_rounds,
        unchanged_patch=(prev_qa_sig is not None and cur_sig == prev_qa_sig),
    )
    root_for_scope = getattr(ctx.state, "root", None)
    planned_scope = {
        _common.normalize_rel_path(p)
        for p in (getattr(getattr(ctx, "unit_coordinator", None), "planned_scope", None) or ())
        if p
    }
    out_of_plan_reqs = _call_hook(
        "_extract_out_of_plan_reqs", _extract_out_of_plan_reqs, ver_payload, planned_scope, root_for_scope
    )
    if out_of_plan_reqs:
        merged_comp = list(ctx.blackboard.get("additive_companion_checklist") or [])
        for req_p in out_of_plan_reqs:
            if req_p not in merged_comp:
                merged_comp.append(req_p)
        ctx.blackboard["additive_companion_checklist"] = merged_comp[:10]
        coord_obj = getattr(ctx, "unit_coordinator", None)
        if coord_obj is not None and isinstance(getattr(coord_obj, "planned_scope", None), set):
            coord_obj.planned_scope.update(out_of_plan_reqs)
    has_blocking_smoke = any(
        isinstance(s, dict) and _qa._classify_smoke_failure(s) in ("code", "snapshot_diff")
        for s in (det_qa.get("existing_test_smoke") or [])
    )
    disputed_non_regression_probe = bool(
        ctx.blackboard.get("probe_dispute")
        and bool(ctx.blackboard.get("_last_ver_probe_failed"))
        and not bool(ctx.blackboard.get("_last_ver_probe_regression"))
    )
    det_qa_converge_clean = (
        bool(det_qa.get("ok"))
        and not det_qa.get("existing_test_failures")
        and not det_qa.get("missing_contract_apis")
        and not det_qa.get("added_inline_tests")
        and not det_qa.get("modified_inline_tests")
        and not has_blocking_smoke
        and not out_of_plan_reqs
        and (not bool(ctx.blackboard.get("_last_ver_probe_failed")) or disputed_non_regression_probe)
    )
    unchanged_qa_patch = prev_qa_sig is not None and cur_sig == prev_qa_sig
    concern_blob = " ".join(
        str(x) for x in (ver_payload.get("missing_requirements") or []) + (ver_payload.get("objections") or [])
    )
    cited_line_defect = bool(re.search(r"(?:[A-Za-z0-9_./-]+\.rs(?::\d+|#L\d+)|line\s+\d+)", concern_blob))
    vacuous_repeat_converge = bool(
        (ctx.blackboard.get("_last_ver_probe_vacuous_only") or ctx.blackboard.get("_prev_ver_probe_vacuous_only"))
        and not ctx.blackboard.get("_last_ver_probe_failed")
        and not cited_line_defect
    )
    if (
        ctx.qa_rounds >= 1
        and det_qa_converge_clean
        and (unchanged_qa_patch or vacuous_repeat_converge or (ctx.qa_rounds >= 2 and escalate_qa))
    ):
        ctx.blackboard["_qa_repair_pending"] = False
        ctx.blackboard.pop("_last_qa_payload", None)
        ctx.blackboard.pop("last_verifier_probe", None)
        ctx.blackboard.pop("probe_dispute", None)
        ctx.blackboard.pop("_prev_ver_probe_vacuous_only", None)
        ctx.blackboard.pop("_last_ver_probe_vacuous_only", None)
        ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
        conv_reason = (
            "Verifier converged after single-round symmetric probe dispute arbitration: patch passed deterministic QA and existing tests with no induced regression."
            if disputed_non_regression_probe
            else (
                "Verifier converged after vacuous assertion probe without new source-cited defects: deterministic QA and existing tests passed."
                if vacuous_repeat_converge and not unchanged_qa_patch
                else (
                    "Verifier converged: production patch remained unchanged and cleanly verified across QA audit."
                    if unchanged_qa_patch
                    else f"Verifier converged after repeated speculative rejection ({esc_reason})."
                )
            )
        )
        if ctx.trace:
            ctx.trace.record("qa_convergence_approve", qa_round=ctx.qa_rounds + 1, reason=conv_reason)
        _ctx._update_milestones_and_kpi(ctx, "verifier", det_qa=det_qa, ver_payload={"decision": "APPROVE", "summary": conv_reason})
        return transition_fn(
            state_in, "verifier", end_node, "verifier_converged", conv_reason,
            update={"final_patch": ctx.state.patch},
        )
    if escalate_qa and cur_sig in ctx.qa_escalation_sigs:
        ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
        _pt._record_consistency_blocked(
            ctx.trace, ctx.blackboard, ctx.state.patch, ver_payload,
            reason=f"QA escalation halted after zero progress since previous escalation: {esc_reason}",
            attempt=ctx.qa_rounds + 1,
        )
        return transition_fn(
            state_in, "verifier", end_node, "qa_stall_stop", esc_reason,
            update={"final_patch": ctx.state.patch},
        )
    max_qa_esc = max(1, int(getattr(ctx, "max_qa_escalations", 1) or 1))
    if (
        escalate_qa
        and cur_sig not in ctx.qa_escalation_sigs
        and ctx.qa_escalations_used < max_qa_esc
        and _entry._can_cross_role_bounce(ctx)
        and (rem_after_qa is None or rem_after_qa > ctx.budgets["verifier_reserve"] + 2)
    ):
        _ctx._reconcile_plan_with_qa_rejection(ctx.blackboard, ver_payload)
        selected_set_qa = {p.as_posix() for p in selected}
        root_qa = getattr(ctx.state, "root", None)
        cited_untouched = [
            _common.normalize_rel_path(f)
            for f in re.findall(r"[A-Za-z0-9_./-]+\.rs\b", repair_feedback)
            if _common.normalize_rel_path(f) not in selected_set_qa
            and root_qa is not None
            and (Path(root_qa) / _common.normalize_rel_path(f)).is_file()
            and not _common.is_non_prod_path(_common.normalize_rel_path(f))
        ]
        raw_qa_route = _ctx._classify_failure_route(
            f"{esc_reason}\n{repair_feedback}",
            ctx.state.stuck_status(),
            prefer_navigator_on_stall=bool(cited_untouched and not ctx.blackboard.get("repair_plan")),
        )
        if cited_untouched and int(ctx.blackboard.get("relocalize_count") or 0) == 0 and raw_qa_route != "navigator":
            loc_paths_qa = {
                _common.normalize_rel_path(n.get("path"))
                for ch in ((ctx.blackboard.get("localization") or {}).get("candidate_chains") or ())
                for n in (ch.get("nodes") or ())
                if isinstance(n, dict) and n.get("path")
            } | set(planned_scope) | {
                _common.normalize_rel_path(p)
                for p in (ctx.blackboard.get("additive_companion_checklist") or ())
                if isinstance(p, str) and p.strip()
            }
            if any(cf not in loc_paths_qa for cf in cited_untouched):
                raw_qa_route = "navigator"
        failure_route, to_role = _ctx._resolve_escalation_target(ctx, raw_qa_route)
        prune_qa, _ = _ctx._should_prune_suggester_replan(ctx, max_replans=1) if to_role == "suggester" else (False, "")
        if not prune_qa:
            ctx.qa_escalations_used += 1
            ctx.qa_escalation_sigs.add(cur_sig)
            ctx.qa_rounds += 1
            _call_hook(
                "_record_escalation",
                _fixer_node._record_escalation,
                ctx,
                from_role="verifier",
                to_role=to_role,
                failure_route=failure_route,
                reason=esc_reason,
                handoff_stage="verifier_handoff",
                handoff_extra={
                    "decision": "REJECT",
                    "escalated_to": to_role,
                    "qa_round": ctx.qa_rounds,
                },
            )
            ctx.last_qa_feedback = (
                repair_feedback
                + (
                    "\nOut-of-plan file(s) cited by Verifier (include in updated RepairPlan): "
                    + ", ".join(out_of_plan_reqs[:4])
                    if out_of_plan_reqs and to_role == "suggester"
                    else ""
                )
            )
            ctx.fix_session_history = None
            if to_role == "navigator":
                return transition_fn(
                    state_in,
                    "verifier",
                    "navigator",
                    "qa_escalate_relocalize",
                    esc_reason,
                    update={"relocalize_reason": f"{esc_reason}\n{repair_feedback[:400]}", "last_qa_feedback": ctx.last_qa_feedback},
                )
            ctx.route = "planned"
            return transition_fn(
                state_in,
                "verifier",
                "suggester",
                "qa_escalate_replan",
                esc_reason,
                update={"route": "planned", "last_qa_feedback": ctx.last_qa_feedback},
            )
    max_qa_cfg = max(1, int(getattr(ctx, "max_qa_rounds", 1) or 1))
    effective_max_qa = max_qa_cfg if (rem_after_qa is None or rem_after_qa > 20) else 1
    if ctx.qa_rounds >= effective_max_qa or (rem_after_qa is not None and rem_after_qa <= 4):
        if not det_qa.get("ok") or det_qa.get("existing_test_failures"):
            best_clean = _qa._try_degraded_patch_fallback(
                ctx.state, trace=ctx.trace, allow_unverified_compiling=True,
                issue_contract=ctx.issue_contract, blackboard=ctx.blackboard,
            )
            ctx.state.patch = best_clean or hygiene["patch"] or ctx.state.build_patch(selected)
        else:
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
        _pt._record_consistency_blocked(
            ctx.trace, ctx.blackboard, ctx.state.patch, ver_payload,
            reason=(
                "Verifier rejected the patch but no repair cycle remained "
                f"(qa_rounds={ctx.qa_rounds}, cross_role_bounces={getattr(ctx, 'cross_role_bounces', 0)}, remaining_calls={rem_after_qa})."
            ),
            attempt=ctx.qa_rounds + 1,
        )
        return transition_fn(
            state_in, "verifier", end_node, "qa_budget_end", "QA rounds exhausted",
            update={"final_patch": ctx.state.patch},
        )

    if out_of_plan_reqs:
        repair_feedback += (
            "\nAuthorized out-of-plan scope expansion (edit directly in Fixer without escalating): "
            + ", ".join(out_of_plan_reqs[:4])
        )
    ctx.qa_rounds += 1
    _fixer_node._reset_det_qa_round_counters(ctx)
    ctx.last_qa_feedback = repair_feedback
    if ctx.trace:
        ctx.trace.record(
            "qa_repair_cycle",
            outcome="scheduled",
            qa_round=ctx.qa_rounds,
            plan_consistency=ver_payload.get("plan_consistency", "not_checked"),
            plan_conflicts=list(ver_payload.get("plan_conflicts") or []),
            feedback=_pt._feature_meta(repair_feedback),
        )
    ctx.fix_session_history = (
        _role._bound_slice_history(ctx.fix_session_history, max_messages=80)
        if ctx.fix_session_history
        else None
    )
    return transition_fn(
        state_in, "verifier", "fixer", "qa_reject_fix", ver_payload.get("summary", ""),
        update={"last_qa_feedback": repair_feedback},
    )
