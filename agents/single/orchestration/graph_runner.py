"""Blackboard-free single-agent + deterministic QA + Verifier orchestration."""

from __future__ import annotations

import hashlib
import json
import operator
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

import importlib.util
import sys


def _load_locate_module(rel_path: str):
    loader = sys.modules.get("_single_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[1] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_single_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_single_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)


_hooks = _load_locate_module("orchestration/facade_hooks.py")
_call_hook = _hooks.call_hook
_contracts = _load_locate_module("orchestration/contracts_and_routing.py")
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_qa = _load_locate_module("orchestration/qa_checks.py")
_role = _load_locate_module("orchestration/role_tools_and_llm.py")
_pt = _load_locate_module("orchestration/prompts_and_telemetry.py")
_tools_helpers = _load_locate_module("tools.py")
_is_env_dependency_blocker = _tools_helpers.is_env_dependency_blocker

extract_issue_contract = _contracts.extract_issue_contract
allocate_stage_budgets = _contracts.allocate_stage_budgets
_client_calls_made = _contracts._client_calls_made
_client_remaining_calls = _contracts._client_remaining_calls
_is_non_prod_path = _contracts._is_non_prod_path
_collect_horizontal_trait_scope = _contracts._collect_horizontal_trait_scope
_collect_same_dir_sibling_summary = _ctx._collect_same_dir_sibling_summary
_MILESTONE_KEYS = _ctx._MILESTONE_KEYS
_compute_milestone_state = _ctx._compute_milestone_state

_prune_unreproduced_regression_targets = _qa._prune_unreproduced_regression_targets
_detect_untouched_paired_methods = _qa._detect_untouched_paired_methods
_patch_touches_macro_rules = _qa._patch_touches_macro_rules
_classify_smoke_failure = _qa._classify_smoke_failure
_activity_inspected_paths = _qa._activity_inspected_paths
_clean_and_audit_fallback_patch = _qa._clean_and_audit_fallback_patch
_detect_comment_only_doctest_shifts = _qa._detect_comment_only_doctest_shifts
_prune_secondary_unverified_regression_targets = _qa._prune_secondary_unverified_regression_targets
_try_degraded_patch_fallback = _qa._try_degraded_patch_fallback
_wrap_tools_for_role = _role._wrap_tools_for_role
_is_cybersecurity_400_error = _role._is_cybersecurity_400_error
_feature_meta = _pt._feature_meta
_record_handoff_snapshot = _pt._record_handoff_snapshot
_build_issue_contract_features = _pt._build_issue_contract_features
_build_verifier_handoff_features = _pt._build_verifier_handoff_features
_format_qa_repair_feedback = _pt._format_qa_repair_feedback
_fixer_budget_hint = _pt._fixer_budget_hint
_repair_progress_signature = _pt._repair_progress_signature
_VERIFIER_TOOLS = _pt._VERIFIER_TOOLS
_build_verifier_prompt = _pt._build_verifier_prompt
_should_escalate_qa_to_architect = _pt._should_escalate_qa_to_architect


def _extract_selected_source_paths(*args: Any, **kwargs: Any):
    return _call_hook("_extract_selected_source_paths", _qa._extract_selected_source_paths, *args, **kwargs)


def _make_handoff_tools(*args: Any, **kwargs: Any):
    return _call_hook("_make_handoff_tools", _role._make_handoff_tools, *args, **kwargs)


def _run_role_agent(*args: Any, **kwargs: Any):
    return _call_hook("_run_role_agent", _role._run_role_agent, *args, **kwargs)


def run_deterministic_qa_checks(*args: Any, **kwargs: Any):
    return _call_hook("run_deterministic_qa_checks", _qa.run_deterministic_qa_checks, *args, **kwargs)


_SOLVER_ALLOWED = [
    "read_file", "search_code", "rust_symbols",
    "edit_file", "write_file", "write_regression_test",
    "revert_file", "checkpoint", "rust_error_explain", "cargo_test",
]

AGENT_GRAPH_EDGES: dict[str, tuple[str, ...]] = {
    "solver": ("deterministic_qa", "fallback"),
    "deterministic_qa": ("verifier", "solver", "fallback", "__end__"),
    "verifier": ("solver", "__end__"),
    "fallback": ("__end__",),
}


class RepairGraphState(TypedDict):
    """LangGraph state governing single-solver + Verifier execution."""

    current_role: str
    previous_role: str
    edge_relation: str
    edge_reason: str
    route: str
    last_qa_feedback: str
    fix_payload: dict[str, Any] | None
    fix_outcome: str
    in_rescue_pass: bool
    det_qa: dict[str, Any] | None
    final_patch: str
    error_message: str
    transition_history: Annotated[list[dict[str, Any]], operator.add]


def _extract_preferred_crates(ckg_obj: Any, issue_text: str, seed_files: list[str]) -> set[str]:
    """Identify workspace crates explicitly named in the issue text or seed files."""
    if ckg_obj is None:
        return set()
    if getattr(ckg_obj, "_pkg_roots", None) is None and hasattr(ckg_obj, "_refresh_package_roots"):
        try:
            ckg_obj._refresh_package_roots()
        except Exception:
            return set()
    pkg_roots = getattr(ckg_obj, "_pkg_roots", None) or ()
    if len(pkg_roots) <= 1:
        return set()
    preferred: set[str] = set()
    text = issue_text or ""
    for pkg_dir, crate_ident in pkg_roots:
        if not crate_ident or crate_ident == "crate":
            continue
        kebab = crate_ident.replace("_", "-")
        if len(crate_ident) >= 4 and (
            re.search(rf"(?<![A-Za-z0-9_-])(?:{re.escape(kebab)}|{re.escape(crate_ident)})(?![A-Za-z0-9_-])", text, re.I)
            or (len(pkg_dir.name) >= 4 and re.search(rf'''(?:^|[/\s`'"]){re.escape(pkg_dir.name)}(?:[/\s`'"]|$)''', text, re.I))
        ):
            preferred.add(crate_ident)
    if seed_files and hasattr(ckg_obj, "crate_for_path"):
        for sf in seed_files:
            try:
                cr = ckg_obj.crate_for_path(sf)
            except Exception:
                cr = ""
            if cr and cr != "crate":
                preferred.add(cr)
    return preferred


def _build_workspace_summary(state: Any, *, issue: str = "", max_items: int = 12, max_chars: int = 900) -> str:
    """Build a compact static summary of workspace crates and manifests without an LLM tool call."""
    if state is None or not hasattr(state, "_scan_package_manifests"):
        return ""
    try:
        pkgs = state._scan_package_manifests() or {}
    except Exception:
        return ""
    if not pkgs:
        return ""
    root = Path(getattr(state, "root", ".")).resolve()
    issue_low = (issue or "").lower()

    def _pkg_rank(item: tuple[str, Path]) -> tuple[int, int, str]:
        name, mpath = item
        kebab = name.lower()
        ident = kebab.replace("-", "_")
        mentioned = 0 if (len(kebab) >= 3 and (kebab in issue_low or ident in issue_low)) else 1
        try:
            is_root = 0 if mpath.resolve().parent == root else 1
        except OSError:
            is_root = 1
        return (mentioned, is_root, name)

    lines: list[str] = []
    used = 0
    ordered = sorted(pkgs.items(), key=_pkg_rank)
    for name, mpath in ordered[:max_items]:
        try:
            rel_m = mpath.resolve().relative_to(root).as_posix()
        except Exception:
            rel_m = mpath.name
        m_dir = mpath.parent
        targets: list[str] = []
        feats: list[str] = []
        try:
            txt = mpath.read_text(encoding="utf-8", errors="replace")[:16000]
        except OSError:
            txt = ""
        if "[lib]" in txt or (m_dir / "src" / "lib.rs").is_file():
            targets.append("lib")
        if "[[bin]]" in txt or (m_dir / "src" / "main.rs").is_file():
            targets.append("bin")
        m_feat = re.search(r"(?ms)^\[features\]\s*(.*?)(?:^\[|\Z)", txt)
        if m_feat:
            for fline in m_feat.group(1).splitlines():
                fm = re.match(r"^\s*([A-Za-z0-9_-]+)\s*=", fline)
                if fm:
                    feats.append(fm.group(1))
                    if len(feats) >= 8:
                        break
        feat_txt = f", features=[{', '.join(feats)}]" if feats else ""
        tgt_txt = "/".join(targets) if targets else "pkg"
        entry = f"- {name} (import: {name.replace('-', '_')}, manifest: {rel_m}, {tgt_txt}{feat_txt})"
        if used + len(entry) + 1 > max_chars:
            break
        lines.append(entry)
        used += len(entry) + 1
    if not lines:
        return ""
    if len(ordered) > len(lines):
        lines.append(f"- ... (+{len(ordered) - len(lines)} more crate(s))")
    return "Workspace Packages (use `package`/`manifest_path` in `cargo_test`):\n" + "\n".join(lines) + "\n\n"


def _build_initial_retrieval_block(
    issue: str,
    issue_contract: dict[str, Any],
    state: Any,
) -> tuple[str, dict[str, Any]]:
    """Build deterministic CKG/BM25 retrieval hints without a shared blackboard."""
    retrieval_block = ""
    slice_stats = {"reduced_direct": 0, "reduced_impact": 0, "recommended_targets": 0}
    seed_mod_files: list[str] = list(dict.fromkeys(issue_contract.get("referenced_files") or ()))
    ckg_obj = getattr(state, "ckg", None)
    hits: list[dict[str, Any]] = []
    if ckg_obj is not None and hasattr(ckg_obj, "retrieve_relevant_items"):
        try:
            preferred_crates = _extract_preferred_crates(ckg_obj, issue, seed_mod_files)
            if preferred_crates:
                hits = ckg_obj.retrieve_relevant_items(
                    issue, top_k=5, exclude_tests=True, preferred_crates=preferred_crates,
                ) or []
            else:
                hits = ckg_obj.retrieve_relevant_items(issue, top_k=5, exclude_tests=True) or []
            hint_lines: list[str] = []
            if hits:
                hint_lines.append("CatCoder Initial Retrieval Hints (BM25+RRF over CKG items):")
                for h in hits:
                    enc_tag = f" in {h['enclosing']}" if h.get("enclosing") else ""
                    hint_lines.append(
                        f"- {h['path']}:{h['line']}-{h['end_line']} [{h['kind']}] {h['name']}{enc_tag}: {str(h.get('context') or '')[:120]}"
                    )
            if hasattr(ckg_obj, "extract_type_context"):
                seed_t = list(issue_contract.get("requested_symbols") or ())
                for h in hits:
                    seed_t.extend(h.get("type_refs") or ())
                seed_s = list(issue_contract.get("requested_symbols") or ()) + [h["name"] for h in hits]
                tc_nav = ckg_obj.extract_type_context(
                    seed_t,
                    seed_symbols=seed_s,
                    query_terms=seed_s,
                    exclude_tests=True,
                    max_types=3,
                    max_methods_per_type=6,
                    max_chars=800,
                    allow_1hop_neighbors=True,
                )
                if tc_nav.get("text"):
                    hint_lines.append(tc_nav["text"])
            seed_mod_files = list(dict.fromkeys(
                list(issue_contract.get("referenced_files") or ())
                + [str(h.get("path") or "") for h in hits if h.get("path")]
            ))
            if hasattr(ckg_obj, "build_module_call_subgraph") and seed_mod_files:
                subg = ckg_obj.build_module_call_subgraph(seed_mod_files, max_neighbors=8)
                if subg.get("summary"):
                    hint_lines.append("1-Hop Module Call Subgraph (mod/use):\n" + subg["summary"])
            dir_sib_nav = _collect_same_dir_sibling_summary(state.root, seed_mod_files, ckg=ckg_obj)
            if dir_sib_nav:
                hint_lines.append(dir_sib_nav)
            h_scope_nav = _collect_horizontal_trait_scope(
                ckg_obj, seed_mod_files, issue, contract=issue_contract, max_chars=1200,
            )
            if h_scope_nav.get("active"):
                if h_scope_nav.get("scope_text"):
                    hint_lines.append(h_scope_nav["scope_text"])
                if h_scope_nav.get("impl_summary"):
                    hint_lines.append(h_scope_nav["impl_summary"])
            nav_hint_cap = 3600 if h_scope_nav.get("active") else 2600
            if hint_lines:
                retrieval_block = "\n".join(hint_lines)[:nav_hint_cap] + "\n\n"
            slice_syms = list(dict.fromkeys(
                list(issue_contract.get("requested_symbols") or ())
                + [str(h.get("name") or "") for h in hits if h.get("name")]
            ))
            if hasattr(ckg_obj, "select_tests_for_slice") and (seed_mod_files or slice_syms):
                sel = ckg_obj.select_tests_for_slice(
                    slice_symbols=slice_syms,
                    slice_files=seed_mod_files,
                    max_hops=2,
                    exclude_regression_tests=True,
                ) or {}
                slice_stats = {
                    "reduced_direct": len(sel.get("direct_tests") or ()),
                    "reduced_impact": len(sel.get("impact_tests") or ()),
                    "recommended_targets": len((sel.get("recommended_targets") or ())[:8]),
                }
        except Exception:
            retrieval_block = ""
    return retrieval_block, slice_stats


def _init_orchestration_ctx(
    repo: Path,
    issue: str,
    model: str,
    api_key: str,
    base_url: str | None,
    *,
    tools: list[Any],
    state: Any,
    client: Any,
    trace: Any,
    max_api_calls: int | None,
    compress_fn: Any,
    create_agent_fn: Any,
    chat_model_factory: Any,
    prompts_mod: Any,
    role_callback_cls: Any,
) -> SimpleNamespace:
    tools_by_name = {t.name: t for t in tools}
    budgets = allocate_stage_budgets(max_api_calls, skip_initial_navigator=True)
    issue_contract = extract_issue_contract(issue)
    if state is not None:
        state._allows_test_changes = False
        state._issue_contract = issue_contract
        state._issue_text = issue or ""
        state.save_checkpoint("pre_fix")
    qa_repair_loop_enabled = os.getenv("RUSTBENCH_QA_REPAIR_LOOP", "1").strip().lower() not in (
        "0", "false", "off", "no"
    )
    initial_retrieval_block, slice_stats = _build_initial_retrieval_block(issue, issue_contract, state)
    if trace:
        trace.record(
            "multi_agent_start",
            topology="single_solver_verifier",
            budgets=budgets,
            issue_contract=issue_contract,
            qa_repair_loop_enabled=qa_repair_loop_enabled,
            blackboard_enabled=False,
        )
        _record_handoff_snapshot(
            trace,
            stage="issue_contract",
            from_role="issue",
            to_role="solver",
            attempt=1,
            features=_build_issue_contract_features(issue, issue_contract),
            extra={"budgets": budgets, "blackboard_enabled": False},
        )
        trace.record(
            "slice_computed",
            dynamic_frames=0,
            dynamic_symbols=[],
            **slice_stats,
        )
        trace.record("adaptive_route", route="single", reasons=["single_solver_no_blackboard"])
    return SimpleNamespace(
        repo=repo,
        issue=issue,
        issue_contract=issue_contract,
        model=model,
        api_key=api_key,
        base_url=base_url,
        tools_by_name=tools_by_name,
        state=state,
        client=client,
        trace=trace,
        max_api_calls=max_api_calls,
        budgets=budgets,
        compress_fn=compress_fn,
        create_agent_fn=create_agent_fn,
        chat_model_factory=chat_model_factory,
        prompts_mod=prompts_mod,
        role_callback_cls=role_callback_cls,
        qa_repair_loop_enabled=qa_repair_loop_enabled,
        initial_retrieval_block=initial_retrieval_block,
        workspace_summary=_build_workspace_summary(state, issue=issue),
        max_qa_rounds=min(2, max(1, (max_api_calls or 150) // 35)),
        qa_rounds=0,
        last_qa_feedback="",
        qa_history=[],
        last_det_qa=None,
        last_ver_payload=None,
        last_ver_probe_failed=False,
        last_qa_reject_sig=None,
        qa_repair_pending=False,
        det_qa_soft_nudge_done=False,
        det_qa_red_retries=0,
        det_qa_compile_retries=0,
        det_qa_no_edit_retries=0,
        det_qa_tdd_rejects=0,
        pending_det_qa_nudge=None,
        nudge_resolution_note="",
        rescue_attempted=False,
        solver_history=None,
        milestones={k: False for k in _MILESTONE_KEYS},
        milestone_credits={},
        total_transitions=0,
        zero_delta_handoffs=0,
    )


def _update_single_milestones(
    ctx: SimpleNamespace,
    role: str,
    *,
    det_qa: dict[str, Any] | None = None,
    ver_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cur = _compute_milestone_state(ctx.state, det_qa=det_qa, ver_payload=ver_payload)
    prev = ctx.milestones
    newly = [k for k in _MILESTONE_KEYS if cur["flags"][k] and not prev.get(k)]
    if newly:
        ctx.milestone_credits[role] = int(ctx.milestone_credits.get(role, 0)) + len(newly)
    merged = {
        k: bool(prev.get(k) or cur["flags"][k]) if k == "m1_reproduced" else cur["flags"][k]
        for k in _MILESTONE_KEYS
    }
    ctx.milestones = merged
    cur["flags"] = merged
    cur["achieved"] = sum(1 for k in _MILESTONE_KEYS if merged[k])
    return cur


def _emit_single_coordination_metrics(ctx: SimpleNamespace) -> None:
    if not ctx.trace:
        return
    cur = _update_single_milestones(
        ctx, "solver", det_qa=ctx.last_det_qa, ver_payload=ctx.last_ver_payload,
    )
    t_metrics = ctx.trace.metrics() if hasattr(ctx.trace, "metrics") else {}
    api_calls = int(t_metrics.get("api_calls") or _client_calls_made(ctx.client) or 0)
    total_tokens = int(t_metrics.get("total_tokens") or 0)
    total_m = len(_MILESTONE_KEYS)
    role_kpi = {
        r: round(int(ctx.milestone_credits.get(r, 0)) / total_m, 4)
        for r in ("solver", "verifier")
    }
    tdd_waiver_reason = str(getattr(ctx.state, "_tdd_gate_waived_reason", "") or "").strip()
    ctx.trace.record(
        "coordination_metrics",
        milestones=cur["flags"],
        milestones_achieved=cur["achieved"],
        milestones_total=total_m,
        role_kpi=role_kpi,
        overall_kpi=round(sum(role_kpi.values()) / len(role_kpi), 4),
        downstream_reads=0,
        duplicate_reads=0,
        duplicate_work_rate=0.0,
        total_transitions=ctx.total_transitions,
        zero_delta_handoffs=ctx.zero_delta_handoffs,
        replan_count=0,
        pruned_replans=0,
        tdd_waived=bool(tdd_waiver_reason),
        tdd_waiver_reason=tdd_waiver_reason or None,
        coordination_efficiency_per_call=round(cur["achieved"] / max(1, api_calls), 4),
        coordination_efficiency_per_100k_tokens=round((cur["achieved"] * 100_000) / total_tokens, 4) if total_tokens > 0 else None,
    )


def _exec_solver_step(ctx: SimpleNamespace, *, attempt: int) -> dict[str, Any]:
    rem = _client_remaining_calls(ctx.client)
    in_rescue_pass = bool(
        rem is not None
        and rem <= ctx.budgets["verifier_reserve"]
        and not ctx.rescue_attempted
        and rem >= 2
        and _extract_selected_source_paths(ctx.state)
    )
    if in_rescue_pass:
        ctx.rescue_attempted = True
        solver_cap_now = max(1, rem - 1)
        solver_reserve_now = 0
        solver_continuations = 0
    else:
        solver_cap_now = rem if rem is not None else ctx.budgets["fixer_attempt_cap"]
        solver_reserve_now = ctx.budgets["verifier_reserve"]
        solver_continuations = 2

    solver_activity: dict[str, Any] = {"files_read": [], "symbols_queried": []}
    if getattr(ctx, "pending_det_qa_nudge", None):
        solver_activity["_pending_det_qa_nudge"] = ctx.pending_det_qa_nudge
    solver_handoff, solver_holder = _make_handoff_tools(
        "solver", ctx.state, None, solver_activity, allow_escalate=False, issue_contract_override=ctx.issue_contract,
    )
    extra_solver_tools = solver_handoff

    solver_tools = _wrap_tools_for_role(
        "solver", ctx.tools_by_name, _SOLVER_ALLOWED, extra_solver_tools, solver_holder,
        ctx.state, ctx.client, _client_calls_made(ctx.client), solver_cap_now, solver_activity,
        auto_escalate_on_stuck=False, blackboard=None,
    )
    tdd_waived_reason = str(getattr(ctx.state, "_tdd_gate_waived_reason", "") or "").strip()
    if attempt == 1 and not ctx.solver_history:
        ws_summary = str(getattr(ctx, "workspace_summary", "") or "")
        repro_step = (
            "Temporary regression test gate is waived (" + tdd_waived_reason + "). "
            "Verify your minimal production fix with edit_file(..., check=True) / cargo_test on existing crate targets, "
            "and call submit_for_qa(summary=..., unreproduced_reason=...)."
            if tdd_waived_reason
            else (
                "Explore and locate the root cause using the hints and tools, write ONE minimal failing temporary "
                "regression test via write_regression_test(...) before editing production code, "
                "implement the fix with minimal edits (with edit_file(..., check=True) as needed), "
                "pass the regression test + relevant existing tests, and call submit_for_qa(summary=...)."
            )
        )
        solver_prompt = (
            f"Issue:\n{ctx.issue}\n\n"
            f"{ws_summary}"
            f"{ctx.initial_retrieval_block}"
            f"{repro_step}"
        )
    else:
        waive_note = (
            f"\nTemporary regression test gate is waived ({tdd_waived_reason}); verify with existing cargo_test targets instead."
            if tdd_waived_reason
            else ""
        )
        solver_prompt = (
            f"{ctx.last_qa_feedback}{waive_note}\n\n"
            "Resolve the item(s) above directly in this workspace, verify with edit_file(..., check=True) / "
            "cargo_test (check_only=True for check-only), and call submit_for_qa(summary=...)."
        )

    ctx.state._submit_hint_override = _fixer_budget_hint
    solver_payload, solver_outcome = _run_role_agent(
        "solver", ctx.prompts_mod.SOLVER_PROMPT, solver_prompt, solver_tools, solver_holder,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=solver_cap_now, reserve_floor=solver_reserve_now,
        history=ctx.solver_history, attempt=attempt, max_continuations=solver_continuations,
        continuation_fn=lambda r, s: (
            "Verification passed - call submit_for_qa(summary=...) now!"
            if ctx.state.verified() and _extract_selected_source_paths(ctx.state)
            else f"Continue repair and verification ({ctx.state.missing_verification_steps()}), then call submit_for_qa."
        ),
    )
    ctx.solver_history = solver_holder.get("history") or ctx.solver_history
    if "_pending_det_qa_nudge" in solver_activity and solver_activity["_pending_det_qa_nudge"] is None:
        ctx.pending_det_qa_nudge = None
    if solver_activity.get("nudge_resolution_note"):
        ctx.nudge_resolution_note = str(solver_activity["nudge_resolution_note"])
    ctx.state._submit_hint_override = None
    return {
        "fix_payload": solver_payload,
        "fix_outcome": solver_outcome,
        "in_rescue_pass": in_rescue_pass,
    }


def _exec_det_qa_step(
    ctx: SimpleNamespace,
    *,
    fix_payload: dict[str, Any] | None,
    fix_outcome: str,
    in_rescue_pass: bool,
) -> dict[str, Any]:
    _prune_unreproduced_regression_targets(ctx.state, trace=ctx.trace)
    unreproduced_reason = (fix_payload or {}).get("unreproduced_reason", "")
    det_qa = run_deterministic_qa_checks(
        ctx.state, ctx.issue_contract, run_doctest_on_shift=True,
        unreproduced_reason=unreproduced_reason, repair_plan=None,
        blackboard={"_det_qa_tdd_rejects": getattr(ctx, "det_qa_tdd_rejects", 0)},
    )
    if not det_qa["ok"] and "Pending regression verification" in det_qa.get("reason", ""):
        rem_prune = _client_remaining_calls(ctx.client)
        if in_rescue_pass or fix_outcome in ("reserve_reached", "stage_cap_reached") or (rem_prune is not None and rem_prune <= ctx.budgets["verifier_reserve"] + 2):
            if _prune_secondary_unverified_regression_targets(ctx.state, trace=ctx.trace):
                det_qa = run_deterministic_qa_checks(
                    ctx.state, ctx.issue_contract, run_doctest_on_shift=True,
                    unreproduced_reason=unreproduced_reason, repair_plan=None,
                    blackboard={"_det_qa_tdd_rejects": getattr(ctx, "det_qa_tdd_rejects", 0)},
                )
    if (
        det_qa.get("ok")
        and not det_qa.get("passed_on_original")
        and hasattr(ctx.state, "verified")
        and ctx.state.verified()
        and hasattr(ctx.state, "_capture_snapshot")
    ):
        ctx.state._best_verified_snapshot = ctx.state._capture_snapshot()
    ctx.last_det_qa = det_qa
    _update_single_milestones(ctx, "solver", det_qa=det_qa)
    return det_qa


def _exec_verifier_step(ctx: SimpleNamespace, det_qa: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    selected = det_qa["selected"]
    hygiene = det_qa["hygiene"]
    ver_activity: dict[str, Any] = {"files_read": [], "symbols_queried": []}
    ver_handoff, ver_holder = _make_handoff_tools(
        "verifier", ctx.state, None, ver_activity,
        det_qa_override=det_qa, issue_contract_override=ctx.issue_contract,
    )
    ver_tools = _wrap_tools_for_role(
        "verifier", ctx.tools_by_name, list(_VERIFIER_TOOLS),
        ver_handoff, ver_holder, ctx.state, ctx.client, _client_calls_made(ctx.client),
        ctx.budgets["verifier_cap"], ver_activity, blackboard=None,
    )
    ver_prompt = _build_verifier_prompt(
        ctx.issue, ctx.issue_contract, det_qa, ctx.state, None,
        qa_history=ctx.qa_history,
        nudge_resolution_note=getattr(ctx, "nudge_resolution_note", ""),
    )
    try:
        ver_payload, ver_outcome = _run_role_agent(
            "verifier", ctx.prompts_mod.VERIFIER_PROMPT, ver_prompt, ver_tools, ver_holder,
            model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
            compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
            chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
            stage_cap=ctx.budgets["verifier_cap"], reserve_floor=0,
            attempt=ctx.qa_rounds + 1, max_continuations=1,
            continuation_fn=lambda r, s: "Call submit_qa_decision('APPROVE' or 'REJECT', ...) now.",
            handoff_only_tools=ver_handoff,
            wrapup_prompt="Verification cap reached. Call submit_qa_decision('APPROVE' or 'REJECT', ...) IMMEDIATELY.",
        )
    except Exception as exc:
        if not _is_cybersecurity_400_error(exc):
            raise
        ver_payload, ver_outcome = None, "gateway_400_blocked"
        if ctx.trace:
            ctx.trace.record("verifier_gateway_400", error=str(exc)[:240])

    probes = ver_activity.get("probe_results") or []
    any_probe_failed = any(
        p.get("status") == "failed" and int(p.get("tests_failed") or 0) > 0
        for p in probes
    )
    ctx.last_ver_probe_failed = any_probe_failed
    ver_read_paths = _activity_inspected_paths(ver_activity)
    has_unread_dir_sibs = any(
        str(it.get("sibling") or "").replace("\\", "/").lstrip("./") not in ver_read_paths
        for it in (det_qa.get("sibling_dir_pattern_matches") or ())
        if it.get("sibling")
    )
    det_qa_clean = bool(
        det_qa.get("ok")
        and not det_qa.get("existing_test_failures")
        and not det_qa.get("missing_contract_apis")
        and not det_qa.get("passed_on_original")
        and not any_probe_failed
        and not has_unread_dir_sibs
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
                "plan_consistency": "not_applicable",
                "plan_conflicts": [],
            }
        elif det_qa_clean:
            ver_payload = {
                "decision": "APPROVE",
                "summary": "Deterministic QA checks passed before Verifier stage budget ended.",
                "missing_requirements": [],
                "objections": [],
                "plan_consistency": "not_applicable",
                "plan_conflicts": [],
            }
        else:
            ver_payload = {
                "decision": "REJECT",
                "summary": "Verifier did not return a structured QA decision before stage budget ended.",
                "missing_requirements": [],
                "objections": ["No structured Verifier decision returned; audit required."],
                "plan_consistency": "not_applicable",
                "plan_conflicts": [],
            }
    decision = str(ver_payload.get("decision", "REJECT")).strip().upper()
    if decision not in ("APPROVE", "REJECT"):
        decision = "REJECT"
        ver_payload["decision"] = decision
    ctx.qa_history.append(dict(ver_payload))
    ctx.last_ver_payload = dict(ver_payload)
    if ctx.trace:
        ctx.trace.record(
            "qa_gate", deterministic_ok=True, llm_decision=decision, payload=ver_payload,
            qa_round=ctx.qa_rounds + 1, reproduction=det_qa.get("reproduction"),
            tdd_waived=bool(det_qa.get("tdd_waived")),
            tdd_waiver_reason=det_qa.get("tdd_waiver_reason"),
            unreproduced_reason=det_qa.get("unreproduced_reason"),
        )
        _record_handoff_snapshot(
            ctx.trace,
            stage="verifier_handoff",
            from_role="verifier",
            to_role=("submission" if decision == "APPROVE" else "solver"),
            attempt=ctx.qa_rounds + 1,
            features=_build_verifier_handoff_features(ver_payload),
            extra={"decision": decision, "outcome": ver_outcome, "ver_prompt_chars": len(ver_prompt)},
        )
    return decision, ver_payload, ver_outcome


def _resolve_fallback_patch(ctx: SimpleNamespace, *, error_message: str = "Model API call limit reached") -> str:
    fallback = _clean_and_audit_fallback_patch(
        ctx.state, ctx.issue_contract, ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True), trace=ctx.trace,
    )
    if fallback:
        if ctx.trace:
            ctx.trace.record("auto_submit_verified", patch=fallback, stage="deterministic_qa_last_resort")
        return fallback
    degraded = _try_degraded_patch_fallback(
        ctx.state, trace=ctx.trace, allow_unverified_compiling=True,
        issue_contract=ctx.issue_contract, blackboard=None,
    )
    if degraded:
        return degraded
    if getattr(ctx.state, "_fallback_blocked_regression", False):
        if ctx.trace:
            ctx.trace.record("fallback_rejected_regression", stage="deterministic_qa_last_resort")
        return ""
    raise RuntimeError(error_message)


def run_graph_agent(
    repo: Path,
    issue: str,
    model: str,
    api_key: str,
    base_url: str | None = None,
    *,
    tools: list[Any],
    state: Any,
    client: Any,
    trace: Any = None,
    max_api_calls: int | None = 150,
    compress_fn: Any,
    create_agent_fn: Any,
    chat_model_factory: Any,
    prompts_mod: Any,
    role_callback_cls: Any = None,
    skip_initial_navigator: bool = True,
) -> str:
    """Execute blackboard-free single-agent repair paired with Deterministic QA + Verifier."""
    del skip_initial_navigator
    ctx = _init_orchestration_ctx(
        repo, issue, model, api_key, base_url,
        tools=tools, state=state, client=client, trace=trace, max_api_calls=max_api_calls,
        compress_fn=compress_fn, create_agent_fn=create_agent_fn, chat_model_factory=chat_model_factory,
        prompts_mod=prompts_mod, role_callback_cls=role_callback_cls,
    )
    last_progress_sig: list[Any] = [None]

    def _transition(
        state_in: RepairGraphState,
        from_role: str,
        to_role: str,
        relation: str,
        reason: str = "",
        *,
        update: dict[str, Any] | None = None,
    ) -> Command[Any]:
        step_num = len(state_in.get("transition_history") or []) + 1
        ctx.total_transitions += 1
        if from_role in ("solver", "verifier") and to_role not in (END, "fallback"):
            try:
                sig_now = _repair_progress_signature(ctx.state)
                if last_progress_sig[0] is not None and sig_now == last_progress_sig[0]:
                    ctx.zero_delta_handoffs += 1
                last_progress_sig[0] = sig_now
            except Exception:
                pass
        if ctx.trace:
            ctx.trace.record(
                "graph_transition",
                from_role=from_role,
                to_role=str(to_role),
                relation=relation,
                reason=str(reason or "")[:240],
                step=step_num,
            )
        payload = {
            **(update or {}),
            "previous_role": from_role,
            "current_role": to_role if to_role != END else "submission",
            "edge_relation": relation,
            "edge_reason": str(reason or "")[:240],
            "transition_history": [{"step": step_num, "from": from_role, "to": str(to_role), "relation": relation}],
        }
        return Command(goto=to_role, update=payload)

    def solver_node(state_in: RepairGraphState) -> Command[Literal["deterministic_qa", "fallback"]]:
        rem = _client_remaining_calls(ctx.client)
        if rem is not None and rem <= 0:
            return _transition(state_in, "solver", "fallback", "budget_exhausted", "Model API call limit reached")
        res = _exec_solver_step(ctx, attempt=ctx.qa_rounds + 1)
        return _transition(
            state_in, "solver", "deterministic_qa", (res["fix_payload"] or {}).get("action", "qa"), res["fix_outcome"],
            update={"fix_payload": res["fix_payload"], "fix_outcome": res["fix_outcome"], "in_rescue_pass": res["in_rescue_pass"]},
        )

    def deterministic_qa_node(
        state_in: RepairGraphState,
    ) -> Command[Literal["verifier", "solver", "fallback", "__end__"]]:
        fix_payload = state_in.get("fix_payload")
        fix_outcome = state_in.get("fix_outcome", "")
        in_rescue_pass = bool(state_in.get("in_rescue_pass"))
        det_qa = _exec_det_qa_step(
            ctx, fix_payload=fix_payload, fix_outcome=fix_outcome, in_rescue_pass=in_rescue_pass,
        )
        rem = _client_remaining_calls(ctx.client)
        if not det_qa["ok"]:
            if (rem is not None and rem <= 1) or fix_outcome in ("reserve_reached", "stage_cap_reached") or in_rescue_pass:
                raw_fallback = ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True)
                fallback = _clean_and_audit_fallback_patch(ctx.state, ctx.issue_contract, raw_fallback, trace=ctx.trace)
                if fallback:
                    if rem is not None and rem >= 3 and not in_rescue_pass:
                        det_qa = run_deterministic_qa_checks(
                            ctx.state, ctx.issue_contract, run_doctest_on_shift=False, repair_plan=None,
                            blackboard={"_det_qa_tdd_rejects": getattr(ctx, "det_qa_tdd_rejects", 0)},
                        )
                    if not det_qa["ok"] or rem is None or rem <= 2 or in_rescue_pass:
                        if ctx.trace:
                            ctx.trace.record("auto_submit_verified", patch=fallback, stage="deterministic_qa_fallback")
                        return _transition(
                            state_in, "deterministic_qa", END, "verified_snapshot_fallback", det_qa.get("reason", ""),
                            update={"final_patch": fallback, "det_qa": det_qa},
                        )
            if fix_outcome == "reserve_reached" or (rem is not None and rem <= ctx.budgets["verifier_reserve"]):
                if not ctx.rescue_attempted and (rem is None or rem >= 2) and _extract_selected_source_paths(ctx.state):
                    msg = (
                        f"LOW BUDGET RESCUE ({rem} API calls remaining): Deterministic QA failed with: {det_qa['reason']}. "
                        "Fix ONLY this verification blocker and call submit_for_qa immediately."
                    )
                    ctx.last_qa_feedback = msg
                    if ctx.trace:
                        ctx.trace.record("qa_gate", deterministic_ok=False, reason=det_qa["reason"], qa_round=ctx.qa_rounds + 1, rescue=True)
                    return _transition(state_in, "deterministic_qa", "solver", "rescue_fix", det_qa["reason"], update={"last_qa_feedback": msg})
                return _transition(
                    state_in, "deterministic_qa", "fallback", "reserve_exhausted", det_qa["reason"],
                    update={"error_message": f"Agent failed deterministic QA verification: {det_qa['reason']}"},
                )
            reason_txt = str(det_qa.get("reason") or "")
            is_runtime_red_fail = bool(det_qa.get("runtime_red_targets"))
            is_tdd_authoring_fail = (not is_runtime_red_fail) and (
                "No temporary regression test was created" in reason_txt
                or "Temporary regression test(s) must compile and pass" in reason_txt
                or "Paired Red-phase reproduction was not confirmed" in reason_txt
            )
            tdd_rejects_now = int(getattr(ctx, "det_qa_tdd_rejects", 0) or 0)
            is_post_strip_compile_fail = reason_txt.startswith("Post-strip check failed:")
            is_no_prod_edits = reason_txt == "No production source changes were made." and fix_outcome == "no_handoff"
            max_qa_rounds_now = max(1, int(getattr(ctx, "max_qa_rounds", 2) or 2))
            tdd_retry_cap = 2
            can_retry = (
                (
                    ctx.det_qa_no_edit_retries < 1
                    if is_no_prod_edits
                    else (
                        tdd_rejects_now < tdd_retry_cap
                        if is_tdd_authoring_fail
                        else (
                            (ctx.det_qa_compile_retries < 1 or ctx.qa_rounds < max_qa_rounds_now)
                            if is_post_strip_compile_fail
                            else (
                                (ctx.det_qa_red_retries < 1 or (ctx.det_qa_red_retries < 2 and ctx.qa_rounds < max_qa_rounds_now))
                                if is_runtime_red_fail
                                else ctx.qa_rounds < max_qa_rounds_now
                            )
                        )
                    )
                )
                and (rem is None or rem > ctx.budgets["verifier_reserve"] + 2)
            )
            if can_retry:
                if is_no_prod_edits:
                    ctx.det_qa_no_edit_retries += 1
                    ctx.qa_rounds += 1
                elif is_tdd_authoring_fail:
                    ctx.det_qa_tdd_rejects = tdd_rejects_now + 1
                elif is_post_strip_compile_fail and ctx.det_qa_compile_retries < 1:
                    ctx.det_qa_compile_retries += 1
                elif is_runtime_red_fail:
                    ctx.det_qa_red_retries += 1
                    if ctx.det_qa_red_retries >= 2:
                        ctx.qa_rounds += 1
                else:
                    ctx.qa_rounds += 1
                msg = f"Deterministic QA gate failed: {det_qa['reason']}"
                if is_tdd_authoring_fail:
                    msg += (
                        " (Write ONE minimal temporary regression test and keep it passing via cargo_test—do NOT revert it before "
                        "submit_for_qa. For workspace/binary-only crates, place it in the target member crate or use "
                        "target_src='<crate>/src/...'. Only if temporary test compilation fails 2+ times should you stop and "
                        "verify with cargo_check + existing cargo_test targets.)"
                    )
                ctx.last_qa_feedback = msg
                if ctx.trace:
                    ctx.trace.record("qa_gate", deterministic_ok=False, reason=det_qa["reason"], qa_round=ctx.qa_rounds)
                return _transition(state_in, "deterministic_qa", "solver", "det_qa_retry", det_qa["reason"], update={"last_qa_feedback": msg})
            if (
                is_tdd_authoring_fail
                and _extract_selected_source_paths(ctx.state)
                and (rem is None or rem >= 2)
            ):
                audit_det_qa = run_deterministic_qa_checks(
                    ctx.state,
                    ctx.issue_contract,
                    run_doctest_on_shift=True,
                    unreproduced_reason=(fix_payload or {}).get("unreproduced_reason", ""),
                    repair_plan=None,
                    blackboard={
                        "_det_qa_tdd_rejects": getattr(ctx, "det_qa_tdd_rejects", 0),
                        "_det_qa_exhausted_audit": True,
                    },
                )
                if audit_det_qa.get("ok") and audit_det_qa.get("post_strip_status") != "failed":
                    ctx.last_det_qa = audit_det_qa
                    _update_single_milestones(ctx, "solver", det_qa=audit_det_qa)
                    return _transition(
                        state_in,
                        "deterministic_qa",
                        "verifier",
                        "det_qa_exhausted_audit",
                        "TDD retries exhausted; routing unverified compiling patch to Verifier audit",
                        update={"det_qa": audit_det_qa},
                    )
            return _transition(
                state_in, "deterministic_qa", "fallback", "det_qa_exhausted", det_qa["reason"],
                update={"error_message": f"Agent failed deterministic QA verification: {det_qa['reason']}"},
            )

        if rem is not None and rem <= 2:
            selected = det_qa["selected"]
            hygiene = det_qa["hygiene"]
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            if ctx.trace:
                ctx.trace.record(
                    "qa_gate",
                    deterministic_ok=True,
                    llm_decision="CONSISTENCY_BLOCKED" if ctx.qa_repair_pending else "BYPASS_LOW_BUDGET",
                    missing_apis=det_qa["missing_contract_apis"],
                )
            return _transition(
                state_in, "deterministic_qa", END, "low_budget_bypass", "Remaining API calls <= 2",
                update={"final_patch": ctx.state.patch, "det_qa": det_qa},
            )

        smoke_passed = sum(1 for item in (det_qa.get("existing_test_smoke") or []) if item.get("status") == "passed")
        patch_now = (det_qa.get("hygiene") or {}).get("patch") or ""
        changed_files_now = set(_qa._patch_file_changes(patch_now)) if patch_now else set()
        untouched_paired = [p for p in (det_qa.get("untouched_paired_siblings") or []) if p not in changed_files_now]
        same_fn_siblings = [it for it in (det_qa.get("sibling_pattern_matches") or []) if it.get("same_enclosing_fn")]
        has_snapshot_diff_smoke = any(
            isinstance(s, dict) and _classify_smoke_failure(s) == "snapshot_diff"
            for s in (det_qa.get("existing_test_smoke") or [])
        )
        diff_conflict_risks = list(det_qa.get("diff_conflict_risks") or [])
        dir_siblings = list(det_qa.get("sibling_dir_pattern_matches") or [])
        mod_test_import_gaps = list(det_qa.get("mod_test_import_gaps") or [])
        paired_methods = _detect_untouched_paired_methods(patch_now, ctx.state)
        if (
            not ctx.det_qa_soft_nudge_done
            and not det_qa.get("missing_contract_apis")
            and (rem is None or rem > ctx.budgets["verifier_reserve"] + 2)
        ):
            nudge_parts: list[str] = []
            if paired_methods:
                nudge_parts.append("Check paired sibling method(s) in the same file: " + "; ".join(paired_methods))
            if dir_siblings:
                nudge_parts.append(
                    "Check untouched sibling file(s) in the same module directory: "
                    + "; ".join(f"{it['sibling']}:{it['line']} ({it['pattern']})" for it in dir_siblings[:3])
                )
            if diff_conflict_risks:
                nudge_parts.append("Minimize broad rewrite hunks: " + "; ".join(diff_conflict_risks))
            if same_fn_siblings:
                nudge_parts.append(
                    "Check matching pattern(s) inside the same function: "
                    + "; ".join(f"{it['path']}:{it['line']}" for it in same_fn_siblings[:3])
                )
            if mod_test_import_gaps:
                nudge_parts.append("Add separate top-level `use` imports for: " + "; ".join(mod_test_import_gaps[:3]))
            comment_shifts = list(det_qa.get("comment_doctest_shifts") or [])
            if comment_shifts:
                nudge_parts.append("Preserve blank/doc lines above doctests: " + "; ".join(comment_shifts[:2]))
            if nudge_parts:
                ctx.det_qa_soft_nudge_done = True
                nudge_items: list[dict[str, Any]] = []
                for pm in paired_methods[:4]:
                    m_file = pm.split(":", 1)[0].strip()
                    nudge_items.append({"path": m_file, "line": 1, "label": pm, "tokens": [m_file, pm.split("::")[-1].strip()]})
                for it in dir_siblings[:3]:
                    s_path = str(it.get("sibling") or "")
                    s_line = int(it.get("line") or 1)
                    if s_path:
                        nudge_items.append({"path": s_path, "line": s_line, "label": f"{s_path}:{s_line}", "tokens": [s_path, f":{s_line}", Path(s_path).name]})
                for it in same_fn_siblings[:3]:
                    s_path = str(it.get("path") or "")
                    s_line = int(it.get("line") or 1)
                    s_fn = str(it.get("enclosing_fn") or "")
                    if s_path:
                        toks = [s_path, f":{s_line}", Path(s_path).name]
                        if s_fn:
                            toks.append(s_fn)
                        nudge_items.append({"path": s_path, "line": s_line, "label": f"{s_path}:{s_line}", "tokens": toks})
                if nudge_items:
                    ctx.pending_det_qa_nudge = {
                        "patch_sha256": hashlib.sha256((patch_now or "").encode("utf-8", errors="replace")).hexdigest(),
                        "items": nudge_items,
                    }
                msg = "Deterministic QA review check (one-time): " + " | ".join(nudge_parts)
                ctx.last_qa_feedback = msg
                if ctx.trace:
                    ctx.trace.record("qa_gate", deterministic_ok=False, reason=msg, qa_round=ctx.qa_rounds)
                return _transition(state_in, "deterministic_qa", "solver", "det_qa_soft_nudge", msg, update={"last_qa_feedback": msg, "det_qa": det_qa})

        smoke_items = det_qa.get("existing_test_smoke") or []
        smoke_missing_pass = bool(smoke_items) and smoke_passed == 0
        has_macro_rules_edit = _patch_touches_macro_rules(patch_now, ctx.state)
        pub_decl_pat = r"(?m)^\s*pub(?:\s*\([^)]*\))?\s+(?:async\s+|unsafe\s+|const\s+)?(struct|enum|trait|fn|type|mod)\s+([A-Za-z_]\w*)\b"
        added_prod_lines = "\n".join(ln[1:] for ln in patch_now.splitlines() if ln.startswith("+") and not ln.startswith("+++") and not ln[1:].lstrip().startswith("//")) if patch_now else ""
        removed_prod_lines = "\n".join(ln[1:] for ln in patch_now.splitlines() if ln.startswith("-") and not ln.startswith("---") and not ln[1:].lstrip().startswith("//")) if patch_now else ""
        adds_public_api = bool(
            (ctx.issue_contract.get("signals") or {}).get("mentions_new_api")
            or ctx.issue_contract.get("new_api_candidates")
            or (set(re.findall(pub_decl_pat, added_prod_lines)) - set(re.findall(pub_decl_pat, removed_prod_lines)))
        )
        clean_det_qa_bypass = (
            det_qa.get("reproduction") in ("paired_red_green", "not_applicable_documentation")
            and det_qa.get("post_strip_status") in ("passed", "not_run")
            and not det_qa.get("passed_on_original")
            and not det_qa.get("missing_contract_apis")
            and not det_qa.get("existing_test_failures")
            and not det_qa.get("added_inline_tests")
            and not det_qa.get("modified_inline_tests")
            and not det_qa.get("untested_integration_targets")
            and not det_qa.get("untouched_referenced_files")
            and not untouched_paired
            and not paired_methods
            and not has_macro_rules_edit
            and not smoke_missing_pass
            and not has_snapshot_diff_smoke
            and not same_fn_siblings
            and not dir_siblings
            and not adds_public_api
            and not mod_test_import_gaps
        )
        if clean_det_qa_bypass:
            selected = det_qa["selected"]
            hygiene = det_qa["hygiene"]
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            _update_single_milestones(ctx, "deterministic_qa", det_qa=det_qa, ver_payload={"decision": "APPROVE"})
            if ctx.trace:
                ctx.trace.record(
                    "qa_gate", deterministic_ok=True, llm_decision="BYPASS_DET_QA_CLEAN",
                    missing_apis=[], smoke_passed=smoke_passed,
                )
            return _transition(
                state_in, "deterministic_qa", END, "det_qa_clean_bypass", "Paired Red-Green + smoke tests passed cleanly",
                update={"final_patch": ctx.state.patch, "det_qa": det_qa},
            )

        missing_apis_det = list(det_qa.get("missing_contract_apis") or [])
        if missing_apis_det and ctx.qa_rounds < max(1, int(ctx.max_qa_rounds or 2)) and (rem is None or rem > ctx.budgets["verifier_reserve"] + 2):
            ctx.qa_rounds += 1
            msg = (
                "Deterministic QA found missing/unexported public API(s): "
                + ", ".join(missing_apis_det)
                + ". Implement and publicly export all of them in-place, run cargo_test, and call submit_for_qa."
            )
            ctx.last_qa_feedback = msg
            if ctx.trace:
                ctx.trace.record("qa_gate", deterministic_ok=False, reason=msg, qa_round=ctx.qa_rounds)
            return _transition(state_in, "deterministic_qa", "solver", "det_qa_missing_apis", msg, update={"last_qa_feedback": msg, "det_qa": det_qa})

        return _transition(state_in, "deterministic_qa", "verifier", "audit", "Deterministic checks passed", update={"det_qa": det_qa})

    def verifier_node(state_in: RepairGraphState) -> Command[Literal["solver", "__end__"]]:
        det_qa = state_in.get("det_qa") or {}
        selected = det_qa["selected"]
        hygiene = det_qa["hygiene"]
        decision, ver_payload, _ver_outcome = _exec_verifier_step(ctx, det_qa)
        _update_single_milestones(ctx, "verifier", det_qa=det_qa, ver_payload=ver_payload)

        if decision == "APPROVE":
            ctx.qa_repair_pending = False
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            return _transition(state_in, "verifier", END, "approve", ver_payload.get("summary", ""), update={"final_patch": ctx.state.patch})

        ctx.qa_repair_pending = True
        repair_feedback = _format_qa_repair_feedback(ver_payload, round_number=ctx.qa_rounds + 1)
        if det_qa.get("missing_contract_apis"):
            repair_feedback = (
                "MISSING PUBLIC API(S) (MUST IMPLEMENT): "
                + ", ".join(str(x) for x in det_qa["missing_contract_apis"])
                + "\n"
                + repair_feedback
            )
        rem_after_qa = _client_remaining_calls(ctx.client)
        if not ctx.qa_repair_loop_enabled:
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            if ctx.trace:
                ctx.trace.record(
                    "qa_repair_cycle", outcome="bypassed", reason="RUSTBENCH_QA_REPAIR_LOOP disabled",
                    qa_round=ctx.qa_rounds + 1, patch=_feature_meta(ctx.state.patch),
                )
            return _transition(state_in, "verifier", END, "qa_loop_disabled", "RUSTBENCH_QA_REPAIR_LOOP disabled", update={"final_patch": ctx.state.patch})

        cur_sig = _repair_progress_signature(ctx.state)
        prev_qa_sig = ctx.last_qa_reject_sig
        ctx.last_qa_reject_sig = cur_sig
        unchanged_qa_patch = prev_qa_sig is not None and cur_sig == prev_qa_sig
        repro_val = str(det_qa.get("reproduction") or "")
        active_regs = set(ctx.state.get_regression_targets().keys()) if hasattr(ctx.state, "get_regression_targets") else set()
        compile_failed_regs = getattr(ctx.state, "_compile_failed_regressions", set()) or set()
        has_compile_failed_reg = any((str(k[0]), k[1]) in compile_failed_regs for k in active_regs)
        repro_only_stall = (
            ctx.qa_rounds >= 1
            and unchanged_qa_patch
            and (repro_val in ("unreproduced_original_passed", "unverified") or det_qa.get("passed_on_original"))
            and not det_qa.get("existing_test_failures")
            and not det_qa.get("missing_contract_apis")
            and not has_compile_failed_reg
            and not [
                req for req in (ver_payload.get("missing_requirements") or [])
                if not any(tok in str(req).lower() for tok in ("reproduc", "regression", "oracle", "red-phase", "probe", "unverified"))
            ]
        )
        if repro_only_stall:
            best_raw = ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True)
            best_clean = _clean_and_audit_fallback_patch(ctx.state, ctx.issue_contract, best_raw, trace=ctx.trace) if best_raw else ""
            ctx.state.patch = best_clean or hygiene["patch"] or ctx.state.build_patch(selected)
            return _transition(state_in, "verifier", END, "qa_stall_stop", "Unchanged patch on reproduction-only QA rejection", update={"final_patch": ctx.state.patch})

        has_blocking_smoke = any(
            isinstance(s, dict) and _classify_smoke_failure(s) in ("code", "snapshot_diff")
            for s in (det_qa.get("existing_test_smoke") or [])
        )
        det_qa_converge_clean = (
            bool(det_qa.get("ok"))
            and repro_val in ("paired_red_green", "not_applicable_documentation")
            and not det_qa.get("passed_on_original")
            and not det_qa.get("existing_test_failures")
            and not det_qa.get("missing_contract_apis")
            and not det_qa.get("added_inline_tests")
            and not det_qa.get("modified_inline_tests")
            and not has_blocking_smoke
            and not ctx.last_ver_probe_failed
        )
        if ctx.qa_rounds >= 1 and det_qa_converge_clean and unchanged_qa_patch:
            ctx.qa_repair_pending = False
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            conv_reason = "Verifier converged: patch remained unchanged and cleanly verified across QA audit."
            if ctx.trace:
                ctx.trace.record("qa_convergence_approve", qa_round=ctx.qa_rounds + 1, reason=conv_reason)
            _update_single_milestones(ctx, "verifier", det_qa=det_qa, ver_payload={"decision": "APPROVE", "summary": conv_reason})
            return _transition(state_in, "verifier", END, "verifier_converged", conv_reason, update={"final_patch": ctx.state.patch})

        max_qa_cfg = max(1, int(ctx.max_qa_rounds or 2))
        effective_max_qa = max(max_qa_cfg, 3) if (rem_after_qa is None or rem_after_qa > 20) else 1
        if ctx.qa_rounds >= effective_max_qa or (rem_after_qa is not None and rem_after_qa <= 4):
            if not det_qa.get("ok") or det_qa.get("existing_test_failures") or det_qa.get("passed_on_original"):
                best_raw = ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True)
                best_clean = _clean_and_audit_fallback_patch(ctx.state, ctx.issue_contract, best_raw, trace=ctx.trace) if best_raw else ""
                ctx.state.patch = best_clean or hygiene["patch"] or ctx.state.build_patch(selected)
            else:
                ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            return _transition(state_in, "verifier", END, "qa_budget_end", "QA rounds or budget exhausted", update={"final_patch": ctx.state.patch})

        ctx.qa_rounds += 1
        ctx.last_qa_feedback = repair_feedback
        if ctx.trace:
            ctx.trace.record(
                "qa_repair_cycle", outcome="scheduled", qa_round=ctx.qa_rounds,
                feedback=_feature_meta(repair_feedback),
            )
        return _transition(state_in, "verifier", "solver", "qa_reject_fix", ver_payload.get("summary", ""), update={"last_qa_feedback": repair_feedback})

    def fallback_node(state_in: RepairGraphState) -> Command[Literal["__end__"]]:
        patch = _resolve_fallback_patch(ctx, error_message=state_in.get("error_message") or "Model API call limit reached")
        return _transition(state_in, "fallback", END, "fallback_submit", "Recovered fallback patch", update={"final_patch": patch})

    builder = StateGraph(RepairGraphState)
    builder.add_node("solver", solver_node)
    builder.add_node("deterministic_qa", deterministic_qa_node)
    builder.add_node("verifier", verifier_node)
    builder.add_node("fallback", fallback_node)
    builder.add_edge(START, "solver")
    compiled = builder.compile()

    initial_state: RepairGraphState = {
        "current_role": "solver",
        "previous_role": "issue",
        "edge_relation": "start",
        "edge_reason": "",
        "route": "single",
        "last_qa_feedback": "",
        "fix_payload": None,
        "fix_outcome": "",
        "in_rescue_pass": False,
        "det_qa": None,
        "final_patch": "",
        "error_message": "",
        "transition_history": [],
    }
    try:
        final_state = compiled.invoke(initial_state, config={"recursion_limit": max(64, (max_api_calls or 150) * 2)})
        return str((final_state or {}).get("final_patch") or "")
    except Exception as exc:
        if getattr(exc, "is_api_server_error", False):
            raise
        fallback = _try_degraded_patch_fallback(
            state, trace=trace, allow_unverified_compiling=True,
            issue_contract=ctx.issue_contract, blackboard=None,
        )
        if fallback:
            if trace:
                trace.record("auto_submit_after_error", error=str(exc), error_type=type(exc).__name__)
            return fallback
        raise
    finally:
        _emit_single_coordination_metrics(ctx)
