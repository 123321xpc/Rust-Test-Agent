"""LangGraph state graph orchestration and per-stage execution steps."""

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
from pathlib import Path


def _load_locate_module(rel_path: str):
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[1] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)

_hooks = _load_locate_module("orchestration/facade_hooks.py")
_call_hook = _hooks.call_hook
_contracts = _load_locate_module("orchestration/contracts_and_routing.py")
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_qa = _load_locate_module("orchestration/qa_checks.py")
_role = _load_locate_module("orchestration/role_tools_and_llm.py")
_pt = _load_locate_module("orchestration/prompts_and_telemetry.py")
_repair_units = _load_locate_module("repair_units.py")
_repair_candidates = _load_locate_module("repair_candidates.py")
_rust_slicer = _load_locate_module("rust_slicer.py")
_tools_helpers = _load_locate_module("tools.py")
_is_env_dependency_blocker = _tools_helpers.is_env_dependency_blocker

_StageBudgetReached = _contracts._StageBudgetReached
_StageReserveReached = _contracts._StageReserveReached
_AutoEscalate = _contracts._AutoEscalate
_TRIVIAL_BACKTICKS = _contracts._TRIVIAL_BACKTICKS
_read_overlaps_cached = _contracts._read_overlaps_cached
extract_issue_contract = _contracts.extract_issue_contract
_infer_fallback_task_kind = _contracts._infer_fallback_task_kind
_apply_task_kind_to_context = _contracts._apply_task_kind_to_context
allocate_stage_budgets = _contracts.allocate_stage_budgets
_client_calls_made = _contracts._client_calls_made
_client_remaining_calls = _contracts._client_remaining_calls
_is_non_prod_path = _contracts._is_non_prod_path
_is_shared_lib_path = _contracts._is_shared_lib_path
_localization_signature = _contracts._localization_signature
_extract_trait_name = _contracts._extract_trait_name
_localization_impact_inputs = _contracts._localization_impact_inputs
_PAIRED_SIBLING_SUFFIXES = _contracts._PAIRED_SIBLING_SUFFIXES
_find_paired_sibling_files = _contracts._find_paired_sibling_files
_WIDE_IMPACT_TESTS = _contracts._WIDE_IMPACT_TESTS
_collect_horizontal_trait_scope = _contracts._collect_horizontal_trait_scope
_ENTRYPOINT_WRAPPER_NAMES = _contracts._ENTRYPOINT_WRAPPER_NAMES
_TRIVIAL_ENTRY_SYMBOLS = _contracts._TRIVIAL_ENTRY_SYMBOLS
_filter_core_implementation_files = _contracts._filter_core_implementation_files
route_after_navigation = _contracts.route_after_navigation
_build_snippet_context = _ctx._build_snippet_context
_format_reduced_tests_block = _ctx._format_reduced_tests_block
_priority_paths_from_blackboard = _ctx._priority_paths_from_blackboard
_preload_consumer_excerpts = _ctx._preload_consumer_excerpts
_STDLIB_SUBMOD_TYPE_RE = _ctx._STDLIB_SUBMOD_TYPE_RE
_collect_stdlib_module_sibling_excerpts = _ctx._collect_stdlib_module_sibling_excerpts
_collect_same_dir_sibling_summary = _ctx._collect_same_dir_sibling_summary
_build_shared_context = _ctx._build_shared_context
_compact_handoff_text = _ctx._compact_handoff_text
build_handoff_card = _ctx.build_handoff_card
_classify_failure_route = _ctx._classify_failure_route
_extract_trait_files_from_scope = _ctx._extract_trait_files_from_scope
_extract_suspect_rpitit_trait_files = _ctx._extract_suspect_rpitit_trait_files
_lifetime_counterevidence_files = _ctx._lifetime_counterevidence_files
_resolve_escalation_target = _ctx._resolve_escalation_target
_store_excerpt_with_priority = _ctx._store_excerpt_with_priority
_merge_activity_into_blackboard = _ctx._merge_activity_into_blackboard
_cosil = _load_locate_module("orchestration/cosil.py")
_norm_locate_node = _cosil._norm_locate_node
_record_read_range = _ctx._record_read_range
_find_covering_read = _ctx._find_covering_read
_add_unique_capped = _cosil._add_unique_capped
_apply_nav_discard = _cosil._apply_nav_discard
_score_nav_observation = _cosil._score_nav_observation
_update_nav_frontier = _cosil._update_nav_frontier
_validate_and_align_chains = _ctx._validate_and_align_chains
_record_falsified_chains = _cosil._record_falsified_chains
_extract_last_ai_text = _cosil._extract_last_ai_text
_run_nav_reflective_alignment = _cosil._run_nav_reflective_alignment
_invalidate_cached_path = _ctx._invalidate_cached_path
_MILESTONE_KEYS = _ctx._MILESTONE_KEYS
_compute_milestone_state = _ctx._compute_milestone_state
_update_milestones_and_kpi = _ctx._update_milestones_and_kpi
_architect_replan_exhausted = _ctx._architect_replan_exhausted
_should_prune_suggester_replan = _ctx._should_prune_suggester_replan
_append_cognitive_entry = _ctx._append_cognitive_entry
_format_cognitive_ledger = _ctx._format_cognitive_ledger
_reconcile_plan_with_qa_rejection = _ctx._reconcile_plan_with_qa_rejection
_refresh_sibling_contracts = _ctx._refresh_sibling_contracts
_emit_coordination_metrics = _ctx._emit_coordination_metrics
_prune_unreproduced_regression_targets = _qa._prune_unreproduced_regression_targets
_relaxed_source_patch = _qa._relaxed_source_patch
_normalize_api_symbol = _qa._normalize_api_symbol
_check_missing_contract_apis = _qa._check_missing_contract_apis
_detect_wrapper_workarounds = _qa._detect_wrapper_workarounds
_detect_same_file_sibling_patterns = _qa._detect_same_file_sibling_patterns
_detect_same_dir_sibling_patterns = _qa._detect_same_dir_sibling_patterns
_detect_untouched_paired_methods = _qa._detect_untouched_paired_methods
_patch_touches_macro_rules = _qa._patch_touches_macro_rules
_detect_diff_conflict_risks = _qa._detect_diff_conflict_risks
_detect_added_inline_tests = _qa._detect_added_inline_tests
_detect_modified_inline_tests = _qa._detect_modified_inline_tests
_patch_file_changes = _qa._patch_file_changes
_patch_hunks = _qa._patch_hunks
_is_documentation_path = _qa._is_documentation_path
_is_benchmark_test_path = _qa._is_benchmark_test_path
_rust_line_is_non_substantive = _qa._rust_line_is_non_substantive
_issue_allows_test_or_doc_changes = _qa._issue_allows_test_or_doc_changes
_detect_non_substantive_patch = _qa._detect_non_substantive_patch
_documentation_only_patch = _qa._documentation_only_patch
_unreproduced_qa_allowed = _qa._unreproduced_qa_allowed
_detect_benchmark_test_conflicts = _qa._detect_benchmark_test_conflicts
_classify_smoke_failure = _qa._classify_smoke_failure
_smoke_gate_report = _qa._smoke_gate_report
_activity_inspected_paths = _qa._activity_inspected_paths
_cites_inline_test_line = _qa._cites_inline_test_line
_rejection_only_targets_untouched_inline_tests = _qa._rejection_only_targets_untouched_inline_tests
_submission_gate_report = _qa._submission_gate_report
_plan_conflict_explanation_has_issue_basis = _qa._plan_conflict_explanation_has_issue_basis
_prune_invalid_regression_targets = _qa._prune_invalid_regression_targets
_synthesize_ordered_edits_from_chains = _qa._synthesize_ordered_edits_from_chains
_restore_inline_test_regions = _qa._restore_inline_test_regions
_strip_inline_test_edits_for_fallback = _qa._strip_inline_test_edits_for_fallback
_clean_and_audit_fallback_patch = _qa._clean_and_audit_fallback_patch
_detect_comment_only_doctest_shifts = _qa._detect_comment_only_doctest_shifts
_prune_secondary_unverified_regression_targets = _qa._prune_secondary_unverified_regression_targets
_detect_static_manifest_tests = _qa._detect_static_manifest_tests
_find_untested_integration_targets = _qa._find_untested_integration_targets
_find_related_existing_tests = _qa._find_related_existing_tests
_try_degraded_patch_fallback = _qa._try_degraded_patch_fallback
_detect_uncompiled_struct_field_errors = _qa._detect_uncompiled_struct_field_errors
_collect_regression_test_contents = _role._collect_regression_test_contents
_clone_tool_with_func = _role._clone_tool_with_func
_READ_ONLY_BROWSE_TOOLS = _role._READ_ONLY_BROWSE_TOOLS
_PROGRESS_ACTION_TOOLS = _role._PROGRESS_ACTION_TOOLS
_wrap_tools_for_role = _role._wrap_tools_for_role
_make_guarded_llm = _role._make_guarded_llm
_is_system_message = _role._is_system_message
_strip_system_messages = _role._strip_system_messages
_bound_slice_history = _role._bound_slice_history
_is_cybersecurity_400_error = _role._is_cybersecurity_400_error
_trim_messages_for_gateway_safety = _role._trim_messages_for_gateway_safety
_invoke_agent_with_gateway_retry = _role._invoke_agent_with_gateway_retry
ChainNode = _role.ChainNode
FaultChain = _role.FaultChain
EditStep = _role.EditStep
_feature_sha256 = _pt._feature_sha256
_feature_meta = _pt._feature_meta
_record_handoff_snapshot = _pt._record_handoff_snapshot
_build_issue_contract_features = _pt._build_issue_contract_features
_build_localization_features = _pt._build_localization_features
_build_repair_plan_features = _pt._build_repair_plan_features
_build_fixer_handoff_features = _pt._build_fixer_handoff_features
_build_verifier_handoff_features = _pt._build_verifier_handoff_features
_record_plan_consistency_audit = _pt._record_plan_consistency_audit
_format_qa_repair_feedback = _pt._format_qa_repair_feedback
_record_consistency_blocked = _pt._record_consistency_blocked
_format_repro_status_for_blackboard = _pt._format_repro_status_for_blackboard
_fixer_budget_hint = _pt._fixer_budget_hint
_repair_progress_signature = _pt._repair_progress_signature
_VERIFIER_TOOLS = _pt._VERIFIER_TOOLS
_is_valid_external_unreproduced_reason = _pt._is_valid_external_unreproduced_reason
_changed_lines_by_file = _pt._changed_lines_by_file
_build_impact_prompt_block = _pt._build_impact_prompt_block
_build_red_lock_prompt_block = _pt._build_red_lock_prompt_block
_build_verifier_prompt = _pt._build_verifier_prompt
_QA_STOPWORDS = _pt._QA_STOPWORDS
_qa_concern_tokens = _pt._qa_concern_tokens
_should_escalate_qa_to_architect = _pt._should_escalate_qa_to_architect


def _build_nav_wrapup_context(*args: Any, **kwargs: Any):
    return _call_hook("_build_nav_wrapup_context", _ctx._build_nav_wrapup_context, *args, **kwargs)


def _extract_selected_source_paths(*args: Any, **kwargs: Any):
    return _call_hook("_extract_selected_source_paths", _qa._extract_selected_source_paths, *args, **kwargs)


def _make_handoff_tools(*args: Any, **kwargs: Any):
    return _call_hook("_make_handoff_tools", _role._make_handoff_tools, *args, **kwargs)


def _run_role_agent(*args: Any, **kwargs: Any):
    return _call_hook("_run_role_agent", _role._run_role_agent, *args, **kwargs)


def _run_scheduled_fixer(*args: Any, **kwargs: Any):
    return _call_hook("_run_scheduled_fixer", _role._run_scheduled_fixer, *args, **kwargs)


def run_deterministic_qa_checks(*args: Any, **kwargs: Any):
    return _call_hook("run_deterministic_qa_checks", _qa.run_deterministic_qa_checks, *args, **kwargs)


_NAV_ALLOWED = [
    "read_file", "search_code", "rust_symbols",
    "write_regression_test", "revert_file", "cargo_test",
]
_SUG_ALLOWED = [
    "read_file", "search_code", "rust_symbols",
]
_FIX_ALLOWED = [
    "read_file", "search_code", "rust_symbols",
    "edit_file", "write_file", "write_regression_test",
    "revert_file", "cargo_test",
]

AGENT_GRAPH_EDGES: dict[str, tuple[str, ...]] = {
    "navigator": ("suggester", "fixer", "fallback"),
    "suggester": ("fixer", "navigator", "fallback"),
    "fixer": ("deterministic_qa", "suggester", "navigator", "fixer", "fallback"),
    "deterministic_qa": ("verifier", "fixer", "suggester", "navigator", "fallback", "__end__"),
    "verifier": ("fixer", "suggester", "navigator", "__end__"),
    "fallback": ("__end__",),
}


class RepairGraphState(TypedDict):
    """LangGraph state governing dynamic transitions across repair roles."""

    current_role: str
    previous_role: str
    edge_relation: str
    edge_reason: str
    route: str
    relocalize_reason: str
    last_qa_feedback: str
    fix_payload: dict[str, Any] | None
    fix_outcome: str
    in_rescue_pass: bool
    fix_prompt_breakdown: dict[str, Any]
    det_qa: dict[str, Any] | None
    final_patch: str
    error_message: str
    transition_history: Annotated[list[dict[str, Any]], operator.add]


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
    topology: str = "graph",
    skip_initial_navigator: bool = False,
    ckg_enabled: bool = True,
    cosil_enabled: bool = True,
) -> SimpleNamespace:
    tools_by_name = {t.name: t for t in tools}
    budgets = allocate_stage_budgets(max_api_calls, skip_initial_navigator=skip_initial_navigator)
    issue_contract = extract_issue_contract(issue)
    if state is not None:
        state._allows_test_changes = False
        state._issue_contract = issue_contract
        state._issue_text = issue or ""
    blackboard: dict[str, Any] = {
        "issue_text": issue or "",
        "issue_contract": issue_contract,
        "ckg_enabled": bool(ckg_enabled),
        "cosil_enabled": bool(cosil_enabled),
        "localization": None,
        "repair_plan": None,
        "escalations": [],
        "cognitive_ledger": [],
        "unlocked_regressions": [],
        "qa_history": [],
        "shared_read_excerpts": {},
        "shared_ckg_notes": {},
        "sibling_contracts": {"sibling_impls": [], "test_contracts": []},
        "sibling_contracts_text": "",
        "horizontal_scope_text": "",
        "scope_audit_mode": "",
        "dynamic_observations": {"frames": [], "files": [], "symbols": [], "failed_tests": []},
        "reduced_tests": {},
        "slice_stats": {},
        "milestones": {k: False for k in _MILESTONE_KEYS},
        "milestone_credits": {},
        "milestone_history": [],
        "coord_stats": {"downstream_reads": 0, "duplicate_reads": 0, "total_transitions": 0, "zero_delta_handoffs": 0},
        "replan_count": 0,
        "zero_progress_replans": 0,
        "pruned_replans": 0,
        "replan_pruned": False,
        "relocalize_count": 0,
        "suggester_relocalize_count": 0,
        "last_relocalize_unchanged": False,
        "last_replan_score": None,
        "last_plan_expectation": "",
        "environment_blocker": False,
        "workspace_summary": _build_workspace_summary(state, issue=issue),
    }
    qa_repair_loop_enabled = os.getenv("RUSTBENCH_QA_REPAIR_LOOP", "1").strip().lower() not in (
        "0", "false", "off", "no"
    )
    if trace:
        trace.record(
            "multi_agent_start",
            topology=topology,
            budgets=budgets,
            issue_contract=issue_contract,
            qa_repair_loop_enabled=qa_repair_loop_enabled,
            ckg_enabled=bool(ckg_enabled),
            cosil_enabled=bool(cosil_enabled),
        )
        _record_handoff_snapshot(
            trace,
            stage="issue_contract",
            from_role="issue",
            to_role=("fixer" if skip_initial_navigator else "navigator"),
            attempt=1,
            features=_build_issue_contract_features(issue, issue_contract),
            extra={"budgets": budgets, "topology": topology, "skip_initial_navigator": skip_initial_navigator},
        )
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
        blackboard=blackboard,
        ckg_enabled=bool(ckg_enabled),
        cosil_enabled=bool(cosil_enabled),
        qa_repair_loop_enabled=qa_repair_loop_enabled,
        max_escalations=min(2, max(1, (max_api_calls or 150) // 40)),
        max_qa_rounds=min(2, max(1, (max_api_calls or 150) // 35)),
        max_qa_escalations=min(2, max(1, (max_api_calls or 150) // 35)),
        escalations_used=0,
        qa_escalations_used=0,
        qa_rounds=0,
        qa_escalation_sigs=set(),
        last_qa_feedback="",
        rescue_attempted=False,
        route="planned",
        fix_session_history=None,
        nav_activity={"files_read": [], "symbols_queried": [], "calls_remaining_in_stage": budgets["navigator_cap"], "cosil_enabled": bool(cosil_enabled)},
        candidate_policy=None,
        unit_coordinator=None,
    )


def _active_ckg(ctx: SimpleNamespace) -> Any:
    if not getattr(ctx, "ckg_enabled", True):
        return None
    return getattr(ctx.state, "ckg", None) if getattr(ctx, "state", None) is not None else None


def _count_prod_rs_files(root_dir: Path | None, *, stop_at: int = 8) -> int:
    if root_dir is None or not root_dir.is_dir():
        return 0
    skip_dirs = {".git", "target", ".cargo", "node_modules", "vendor", "tests", "benches", "examples"}
    count = 0
    for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs and not (Path(dirpath) / d).is_symlink()]
        for fn in filenames:
            if not fn.endswith(".rs"):
                continue
            rel = (Path(dirpath) / fn).relative_to(root_dir).as_posix()
            if _is_non_prod_path(rel):
                continue
            count += 1
            if count >= stop_at:
                return count
    return count


def _flush_suggester_unlocks(ctx: SimpleNamespace, sug_activity: dict[str, Any], sug_payload: dict[str, Any] | None) -> list[dict[str, str]]:
    items = list(sug_activity.get("unlocked_regressions") or [])
    if sug_payload and sug_payload.get("action") == "unlock":
        items.append({
            "name": sug_payload.get("unlocked", ""),
            "path": sug_payload.get("path", ""),
            "reason": sug_payload.get("reason", ""),
        })
    added: list[dict[str, str]] = []
    existing = ctx.blackboard.setdefault("unlocked_regressions", [])
    for item in items:
        if item and item not in existing:
            existing.append(item)
            added.append(item)
            if ctx.trace:
                ctx.trace.record(
                    "red_lock_release",
                    name=item.get("name", ""),
                    path=item.get("path", ""),
                    reason=item.get("reason", ""),
                )
    return added


def _extract_preferred_crates(ckg_obj: Any, issue_text: str, seed_files: list[str]) -> set[str]:
    """Identify workspace crates explicitly named in the issue text or seed files."""
    if ckg_obj is None:
        return set()
    if hasattr(ckg_obj, "package_roots"):
        try:
            pkg_roots = ckg_obj.package_roots() or ()
        except Exception:
            return set()
    else:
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
        is_pm = bool(re.search(r"(?m)^\s*proc[-_]macro\s*=\s*true\b", txt))
        if is_pm:
            targets.append("proc-macro")
        elif "[lib]" in txt or (m_dir / "src" / "lib.rs").is_file():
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


_RUNTIME_PANIC_CUE_RE = re.compile(
    r"\b(?:panick(?:ing|ed)|panics?|overflow|underflow|crash(?:es|ed|ing)?|segfault|abort|backtrace|stack\s*trace)\b",
    re.I,
)


def _is_confident_bm25_hit(hit: dict[str, Any] | None) -> bool:
    if not isinstance(hit, dict):
        return False
    if "raw_struct_score" not in hit:
        return float(hit.get("rrf_score") or 0.0) >= 0.015
    if hit.get("exact_name_match"):
        return True
    return (
        float(hit.get("raw_struct_score") or 0.0) >= 4.5
        and float(hit.get("top_margin") or 0.0) >= 1.35
    )


def _build_initial_retrieval_block(ctx: SimpleNamespace) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Build deterministic CKG/BM25 retrieval hints without consuming an LLM call."""
    retrieval_block = ""
    hits: list[dict[str, Any]] = []
    seed_mod_files: list[str] = list(dict.fromkeys(ctx.issue_contract.get("referenced_files") or ()))
    ckg_obj = _active_ckg(ctx)
    if ckg_obj is not None and hasattr(ckg_obj, "retrieve_relevant_items"):
        try:
            preferred_crates = _extract_preferred_crates(ckg_obj, ctx.issue, seed_mod_files)
            if preferred_crates:
                hits = ckg_obj.retrieve_relevant_items(
                    ctx.issue, top_k=5, exclude_tests=True, preferred_crates=preferred_crates,
                ) or []
            else:
                hits = ckg_obj.retrieve_relevant_items(ctx.issue, top_k=5, exclude_tests=True) or []
            confident_hits = [h for h in hits if _is_confident_bm25_hit(h)][:3]
            if not confident_hits and not seed_mod_files:
                return "", hits, seed_mod_files
            hint_lines: list[str] = []
            if confident_hits:
                hint_lines.append("Unverified Static Candidates (verify before editing; use search_code/rust_symbols/read_file if neighbors needed):")
                for h in confident_hits:
                    enc_tag = f" in {h['enclosing']}" if h.get("enclosing") else ""
                    hint_lines.append(
                        f"- {h['path']}:{h['line']}-{h['end_line']} [{h['kind']}] {h['name']}{enc_tag}: {str(h.get('context') or '')[:120]}"
                    )
            if hasattr(ckg_obj, "extract_type_context") and (confident_hits or ctx.issue_contract.get("requested_symbols")):
                seed_t = list(ctx.issue_contract.get("requested_symbols") or ())
                for h in confident_hits:
                    seed_t.extend(h.get("type_refs") or ())
                seed_s = list(ctx.issue_contract.get("requested_symbols") or ()) + [h["name"] for h in confident_hits]
                tc_nav = ckg_obj.extract_type_context(
                    seed_t,
                    seed_symbols=seed_s,
                    query_terms=seed_s,
                    exclude_tests=True,
                    max_types=2,
                    max_methods_per_type=4,
                    max_chars=500,
                    allow_1hop_neighbors=False,
                )
                if tc_nav.get("text"):
                    hint_lines.append(tc_nav["text"])
            seed_mod_files = list(dict.fromkeys(
                list(ctx.issue_contract.get("referenced_files") or ())
                + [str(h.get("path") or "") for h in confident_hits if h.get("path")]
            ))
            if getattr(ctx, "cosil_enabled", True):
                vis_seed = ctx.nav_activity.setdefault("visible_nodes", [])
                for h in confident_hits:
                    if h.get("path") and h.get("name"):
                        _add_unique_capped(vis_seed, f"{h['path']}:{h['name']}", cap=10)
            h_scope_nav = _collect_horizontal_trait_scope(
                ckg_obj, seed_mod_files, ctx.issue, contract=ctx.issue_contract, max_chars=1200,
            )
            if h_scope_nav.get("active"):
                if h_scope_nav.get("scope_text"):
                    hint_lines.append(h_scope_nav["scope_text"])
                if h_scope_nav.get("impl_summary"):
                    hint_lines.append(h_scope_nav["impl_summary"])
                if getattr(ctx, "cosil_enabled", True):
                    vis_seed = ctx.nav_activity.setdefault("visible_nodes", [])
                    for hp in list(h_scope_nav.get("trait_files") or ())[:4] + list(h_scope_nav.get("impl_files") or ())[:4]:
                        _add_unique_capped(vis_seed, hp, cap=12)
            nav_hint_cap = 3600 if h_scope_nav.get("active") else 1000
            if hint_lines:
                retrieval_block = "\n".join(hint_lines)[:nav_hint_cap] + "\n\n"
        except Exception:
            retrieval_block = ""
    return retrieval_block, hits, seed_mod_files


def _has_high_fanout_for_suggester(ctx: SimpleNamespace) -> tuple[bool, list[str]]:
    """Return True only when CKG proves deterministic multi-file/multi-crate contract fanout (>=3 external files or >=2 anchored crates)."""
    ckg_obj = _active_ckg(ctx)
    if ckg_obj is None or not (hasattr(ckg_obj, "iter_parsed_files") or hasattr(ckg_obj, "_all_parsed")):
        return False, []
    bundle = ctx.blackboard.get("localization") or {}
    chains = list(bundle.get("candidate_chains") or ())
    distinct_files: set[str] = set()
    root_files: set[str] = set()
    for ch in chains:
        for node in (ch.get("nodes") or ()):
            p = str(node.get("path") or "").replace("\\", "/").lstrip("./")
            if not p or _is_non_prod_path(p):
                continue
            distinct_files.add(p)
            if (node.get("role") or "").strip().lower() in ("root_candidate", "modify"):
                root_files.add(p)
    effective_files = root_files if root_files else distinct_files
    reasons: list[str] = []
    issue_txt = str(ctx.issue or "")
    req_raw = [str(s).strip().strip("`") for s in (ctx.issue_contract.get("requested_symbols") or ()) if str(s).strip()]
    req_leaves = {s.split("::")[-1].removeprefix("r#") for s in req_raw if s}
    req_roots = {s.split("::")[0].removeprefix("r#") for s in req_raw if "::" in s and s.split("::")[0][:1].isupper()}

    try:
        all_prod = (ckg_obj.iter_parsed_files(exclude_tests=True) if hasattr(ckg_obj, "iter_parsed_files") else ckg_obj._all_parsed(exclude_tests=True)) or []
    except Exception:
        all_prod = []

    changed_lines: dict[str, list[int]] = {}
    contract_hits: dict[str, Any] = {}
    if effective_files:
        try:
            changed_lines, contract_hits = _localization_impact_inputs(ckg_obj, chains, set(effective_files))
        except Exception:
            changed_lines, contract_hits = {}, {}

    # Condition A: Wide-fanout pub trait signature change (>= 3 non-definition production impl files)
    target_traits: set[str] = set(contract_hits.get("trait_contracts") or ())
    trait_def_files: set[str] = set()
    explicit_trait_cue = bool(re.search(r"\b(?:traits?|impls?|implementations?)\b", issue_txt, re.I))
    for pf in all_prod:
        rel_pf = str(pf.rel_path or "").replace("\\", "/").lstrip("./")
        if _is_non_prod_path(rel_pf):
            continue
        for it in getattr(pf, "items", ()) or ():
            if it.get("is_test") or it.get("kind") != "trait" or not str(it.get("vis") or "").startswith("pub"):
                continue
            tname = str(it.get("name") or "").strip()
            if not tname:
                continue
            if (
                tname in target_traits
                or tname in req_leaves
                or tname in req_roots
                or (explicit_trait_cue and len(tname) >= 3 and re.search(rf"\b{re.escape(tname)}\b", issue_txt))
            ):
                target_traits.add(tname)
                trait_def_files.add(rel_pf)
    if target_traits:
        try:
            trait_impls = _contracts._rust_impact._trait_impl_surfaces_many(ckg_obj, sorted(target_traits), limit=32)
            ext_impl_files = {
                str(im.get("path") or "").replace("\\", "/").lstrip("./")
                for im in trait_impls
                if im.get("path")
                and str(im.get("path") or "").replace("\\", "/").lstrip("./") not in trait_def_files
                and not _is_non_prod_path(str(im.get("path")))
                and str(im.get("trait") or "").split("::")[-1].split("<")[0].strip() in target_traits
            }
            if len(ext_impl_files) >= 3:
                reasons.append(
                    f"wide-fanout trait signature ({', '.join(sorted(target_traits)[:3])}) across {len(ext_impl_files)} external impl files"
                )
        except Exception:
            pass

    # Condition B: Pub enum/struct definition edits with multiple external match/literal consumers
    mentions_field_or_variant = bool(
        re.search(
            r"\b(?:struct\s+fields?|enum\s+variants?|add\s+(?:a\s+)?(?:new\s+)?(?:field|variant)|remove\s+(?:the\s+|a\s+)?(?:field|variant)|destructur)\b",
            issue_txt,
            re.I,
        )
    )
    pub_enums = set(contract_hits.get("pub_enums") or ())
    pub_structs = set(contract_hits.get("pub_structs") or ())
    if (pub_enums or pub_structs) and effective_files:
        try:
            type_def_files = {
                str(pf.rel_path or "").replace("\\", "/").lstrip("./")
                for pf in all_prod
                for it in (getattr(pf, "items", ()) or ())
                if not it.get("is_test")
                and it.get("kind") in ("enum", "struct")
                and str(it.get("name") or "") in (pub_enums | pub_structs)
            }
            probe_defs = sorted(type_def_files) if type_def_files else sorted(effective_files)
            surface = _contracts._rust_impact.build_impact_surface(
                ckg_obj, probe_defs, changed_lines=changed_lines or None,
            )
            ext_data_consumers: set[str] = set()
            for c in surface.get("consumers") or ():
                cpath = str(c.get("path") or "").replace("\\", "/").lstrip("./")
                if not cpath or cpath in type_def_files or _is_non_prod_path(cpath):
                    continue
                ckind = c.get("kind")
                prod_sym = c.get("producer_symbol") or ""
                if (ckind == "enum_match" and not c.get("wildcard_match") and prod_sym in pub_enums) or (
                    ckind == "struct_literal" and prod_sym in pub_structs
                ):
                    ext_data_consumers.add(cpath)
            consumer_min = 2 if (type_def_files & set(effective_files)) else 3
            if len(ext_data_consumers) >= consumer_min and (mentions_field_or_variant or len(ext_data_consumers) >= 2):
                reasons.append(
                    f"wide-fanout pub enum/struct contract across {len(ext_data_consumers)} external consumer files"
                )
        except Exception:
            pass

    if ctx.blackboard.get("scope_audit_mode") == "cross_binary":
        reasons.append("cross-binary issue spans shared crate / sibling subcommands")
    sib_group = ctx.blackboard.get("horizontal_sibling_candidates") or ()
    if len(sib_group) >= 4:
        reasons.append(f"wide horizontal sibling sweep ({len(sib_group)} files)")

    # Condition C: Multi-crate anchored root cause (>= 2 distinct workspace crates)
    if hasattr(ckg_obj, "crate_for_path"):
        ref_files = {
            str(f).replace("\\", "/").lstrip("./")
            for f in (ctx.issue_contract.get("referenced_files") or ())
            if f and not _is_non_prod_path(str(f))
        }
        core_files = _filter_core_implementation_files(set(effective_files), chains, ctx.issue_contract) if effective_files else set()
        req_bare_c: set[str] = set()
        req_owned_c: dict[str, set[str]] = {}
        for s_raw in req_raw:
            s_parts = [p.strip().removeprefix("r#") for p in s_raw.split("::") if p.strip()]
            if not s_parts:
                continue
            leaf = s_parts[-1]
            if len(s_parts) >= 2 and s_parts[-2][:1].isupper():
                req_owned_c.setdefault(leaf, set()).add(s_parts[-2])
                req_bare_c.add(s_parts[-2])
            else:
                req_bare_c.add(leaf)
        sym_anchored_files = set()
        for ch in chains:
            for n in (ch.get("nodes") or ()):
                npath = str(n.get("path") or "").replace("\\", "/").lstrip("./")
                if npath not in core_files:
                    continue
                nleaf = str(n.get("symbol") or "").split("::")[-1].removeprefix("r#")
                nenc = str(n.get("enclosing") or "")
                if nleaf in req_bare_c or (
                    nleaf in req_owned_c
                    and any(
                        ow == nenc or nenc.startswith(ow + "<") or ow in re.findall(r"[A-Za-z_]\w*", nenc)
                        for ow in req_owned_c[nleaf]
                    )
                ):
                    sym_anchored_files.add(npath)
        anchored_files = ref_files | sym_anchored_files
        anchored_crates = {
            ckg_obj.crate_for_path(p)
            for p in anchored_files
            if p
        } - {"", "crate"}
        if len(anchored_crates) >= 2:
            reasons.append(f"multi-crate anchored root cause ({', '.join(sorted(anchored_crates)[:3])})")

    # Condition D: Crate-wide lifetime audit flagged [suspect] RPITIT pub trait(s)
    if ctx.blackboard.get("scope_audit_mode") == "lifetime":
        suspect_rpitit = _ctx._extract_suspect_rpitit_trait_files(
            str(ctx.blackboard.get("horizontal_scope_text") or "")
        )
        if suspect_rpitit:
            reasons.append(f"suspect RPITIT lifetime pub trait ({', '.join(suspect_rpitit[:3])})")

    return bool(reasons), reasons


def _select_initial_entry_node(
    ctx: SimpleNamespace,
    hits: list[dict[str, Any]],
    aligned_chains: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """Select initial node ('navigator' when blind, 'suggester' on wide fanout, else 'fixer')."""
    ckg_obj = _active_ckg(ctx)
    if ckg_obj is None or not (hasattr(ckg_obj, "iter_parsed_files") or hasattr(ckg_obj, "_all_parsed")):
        if not getattr(ctx, "ckg_enabled", True):
            root_dir = Path(ctx.state.root).resolve() if getattr(ctx.state, "root", None) else None
            ref_files = [
                f for f in (ctx.issue_contract.get("referenced_files") or ())
                if f and not _is_non_prod_path(str(f))
                and (root_dir is None or (root_dir / str(f).replace("\\", "/").lstrip("./")).is_file())
            ]
            if not ref_files and _count_prod_rs_files(root_dir, stop_at=8) >= 8:
                return "navigator", ["blind_initial_localization"]
        return "fixer", ["direct_fixer_entry"]
    try:
        raw_prod = (ckg_obj.iter_parsed_files(exclude_tests=True) if hasattr(ckg_obj, "iter_parsed_files") else ckg_obj._all_parsed(exclude_tests=True)) or ()
        all_prod = [pf for pf in raw_prod if not _is_non_prod_path(pf.rel_path)]
    except Exception:
        all_prod = []

    root_dir = Path(ctx.state.root).resolve() if getattr(ctx.state, "root", None) else None
    ref_files = [
        f for f in (ctx.issue_contract.get("referenced_files") or ())
        if f and not _is_non_prod_path(str(f))
        and (root_dir is None or (root_dir / str(f).replace("\\", "/").lstrip("./")).is_file())
    ]
    req_raw = [
        str(s).strip().strip("`")
        for s in (ctx.issue_contract.get("requested_symbols") or ())
        if str(s).strip()
    ]
    req_bare_defs = {
        s.split("::")[-1].removeprefix("r#")
        for s in req_raw
        if "::" not in s or not s.split("::")[-2][:1].isupper()
    }
    req_owned_defs: dict[str, set[str]] = {}
    for s_raw in req_raw:
        s_parts = [p.strip().removeprefix("r#") for p in s_raw.split("::") if p.strip()]
        if len(s_parts) >= 2 and s_parts[-2][:1].isupper():
            req_owned_defs.setdefault(s_parts[-1], set()).add(s_parts[-2])
    exact_def_files: set[str] = set()
    if req_raw:
        for pf in all_prod:
            for it in (getattr(pf, "items", ()) or ()):
                if it.get("is_test") or it.get("kind") not in ("fn", "struct", "enum", "trait", "type", "macro"):
                    continue
                iname = str(it.get("name") or "").removeprefix("r#")
                enc = str(it.get("enclosing") or "")
                if iname in req_bare_defs or (
                    iname in req_owned_defs
                    and any(ow == enc or enc.startswith(ow + "<") or ow in re.findall(r"[A-Za-z_]\w*", enc) for ow in req_owned_defs[iname])
                ):
                    exact_def_files.add(pf.rel_path)
    sym_blind = (not req_raw) or (len(exact_def_files) == 0)
    facade_only_defs = bool(exact_def_files) and all(
        Path(p).name in ("lib.rs", "mod.rs", "schema.rs") for p in exact_def_files
    )
    root_cargo = (root_dir / "Cargo.toml") if root_dir is not None else None
    is_proc_macro_root = False
    if root_cargo is not None and root_cargo.is_file():
        try:
            is_proc_macro_root = bool(re.search(r"(?m)^\s*proc[-_]macro\s*=\s*true\b", root_cargo.read_text(encoding="utf-8", errors="replace")[:4000]))
        except OSError:
            is_proc_macro_root = False
    if len(all_prod) < 8:
        if not ref_files and is_proc_macro_root and (sym_blind or facade_only_defs):
            return "navigator", ["proc_macro_facade_needs_navigator"]
    else:
        rt = ctx.blackboard.get("reduced_tests") or {}
        top_rrf = max((float(h.get("rrf_score") or 0.0) for h in (hits or ())), default=0.0)
        low_retrieval_conf = (not aligned_chains) or (int(rt.get("direct_count") or 0) == 0 and top_rrf < 0.015)
        if not ref_files and (sym_blind or (len(exact_def_files) >= 3 and low_retrieval_conf)):
            return "navigator", ["blind_initial_localization"]
        if (
            not ref_files
            and facade_only_defs
            and len(all_prod) >= 12
            and (
                len(req_raw) >= 2
                or (ctx.issue_contract.get("signals") or {}).get("mentions_new_api")
                or "@" in str(ctx.issue or "")
            )
        ):
            return "navigator", ["facade_anchor_needs_navigator"]
        if int(rt.get("direct_count") or 0) > 25 or int(rt.get("impact_count") or 0) > 300:
            return "navigator", ["high_diffusion_initial_slice"]
        if not ref_files and not exact_def_files and hits and not _is_confident_bm25_hit(hits[0]):
            return "navigator", ["low_confidence_bm25_retrieval"]
        if (
            not ref_files
            and _RUNTIME_PANIC_CUE_RE.search(str(ctx.issue or ""))
            and not ((ctx.blackboard.get("dynamic_observations") or {}).get("frames"))
        ):
            return "navigator", ["runtime_panic_requires_reproduction"]

    needs_sug, sug_reasons = _has_high_fanout_for_suggester(ctx)
    if needs_sug:
        return "suggester", sug_reasons

    return "fixer", ["direct_fixer_entry"]


def _init_direct_fixer_state(ctx: SimpleNamespace) -> str:
    """Seed deterministic CKG retrieval/routing state and select the high-precision initial entry node."""
    retrieval_block, hits, seed_mod_files = _build_initial_retrieval_block(ctx)
    ctx.blackboard["initial_retrieval_block"] = retrieval_block
    chains: list[dict[str, Any]] = []
    ckg_obj = _active_ckg(ctx)
    confident_hits = [h for h in (hits or ()) if _is_confident_bm25_hit(h)][:3]
    req_syms = list(ctx.issue_contract.get("requested_symbols") or ())
    if ckg_obj is not None and hasattr(ckg_obj, "build_fault_chains") and (req_syms or seed_mod_files or confident_hits):
        try:
            bm25_names = [str(h.get("name") or "") for h in confident_hits if h.get("name")]
            seed_syms = req_syms if req_syms else bm25_names
            chains = ckg_obj.build_fault_chains(
                seed_syms,
                seed_files=seed_mod_files[:4],
                max_chains=2,
                issue_symbols=req_syms,
                bm25_seeds=bm25_names,
                issue_text=(ctx.issue if (req_syms or seed_mod_files) else ""),
            ) or []
        except Exception:
            chains = []
    direct_kind = _apply_task_kind_to_context(
        ctx.blackboard, ctx.state, _infer_fallback_task_kind(ctx.issue),
    )
    if seed_mod_files:
        vis_read = ctx.nav_activity.setdefault("files_read", [])
        for sf in seed_mod_files[:8]:
            _add_unique_capped(vis_read, sf, cap=12)
        _merge_activity_into_blackboard(ctx.blackboard, ctx.nav_activity)
    aligned_chains = _validate_and_align_chains(chains, ctx.state, ctx.blackboard) if chains else []
    ctx.blackboard["localization"] = {
        "summary": "Direct Fixer entry with deterministic CKG retrieval hints.",
        "candidate_chains": aligned_chains,
        "reproduction_status": "not_reproduced",
        "requested_apis": ctx.issue_contract.get("requested_symbols", []),
        "new_public_apis": [],
        "task_kind": direct_kind,
        "needs_architecture_planning": False,
    }
    ctx.blackboard["_adaptive_entry_enabled"] = True
    _route, _route_reasons = route_after_navigation(ctx.blackboard, ctx.state, preload_excerpts=False)
    _refresh_sibling_contracts(ctx)
    ctx.state.save_checkpoint("pre_fix")
    entry_node, entry_reasons = _select_initial_entry_node(ctx, hits, aligned_chains)
    ctx.fix_session_history = None
    if entry_node == "navigator":
        ctx.blackboard["localization"] = None
        ctx.blackboard["_direct_fixer_entry"] = False
        ctx.blackboard["shared_read_excerpts"] = {}
        ctx.blackboard.pop("ckg_impact_consumers", None)
        ctx.blackboard["sibling_contracts"] = {"sibling_impls": [], "test_contracts": []}
        ctx.blackboard["sibling_contracts_text"] = ""
        ctx.nav_activity["files_read"] = []
        ctx.nav_activity["read_excerpts"] = {}
        ctx.route = "fast"
        return "navigator"
    route_after_navigation(ctx.blackboard, ctx.state, preload_excerpts=True)
    if entry_node == "suggester":
        ctx.blackboard["_direct_fixer_entry"] = False
        ctx.blackboard["localization"]["summary"] = "Deterministic CKG localization with wide-fanout planning."
        ctx.blackboard["localization"]["needs_architecture_planning"] = True
        ctx.route = "planned"
    else:
        ctx.blackboard["_direct_fixer_entry"] = True
        ctx.route = "fast"
    ctx.candidate_policy = _repair_candidates.CandidatePolicy(ctx.blackboard, ctx.state, ctx.trace)
    ctx.unit_coordinator = _repair_units.RepairUnitCoordinator(
        ctx.state, ctx.tools_by_name, ctx.blackboard, ctx.trace, candidate_policy=ctx.candidate_policy,
    )
    if ctx.trace:
        rt = ctx.blackboard.get("reduced_tests") or {}
        ctx.trace.record(
            "slice_computed",
            dynamic_frames=0,
            dynamic_symbols=[],
            reduced_direct=rt.get("direct_count", 0),
            reduced_impact=rt.get("impact_count", 0),
            recommended_targets=len(rt.get("recommended_targets") or ()),
        )
        ctx.trace.record("adaptive_route", route=ctx.route, reasons=entry_reasons)
    return entry_node


def _exec_navigator_initial(ctx: SimpleNamespace) -> tuple[str, list[str], str, bool]:
    nav_handoff, nav_holder = _make_handoff_tools("navigator", ctx.state, ctx.blackboard, ctx.nav_activity)
    nav_tools = _wrap_tools_for_role(
        "navigator", ctx.tools_by_name, _NAV_ALLOWED, nav_handoff, nav_holder,
        ctx.state, ctx.client, _client_calls_made(ctx.client), ctx.budgets["navigator_cap"], ctx.nav_activity,
        blackboard=ctx.blackboard,
    )
    nav_retrieval_block, _hits, _seed_mod_files = _build_initial_retrieval_block(ctx)
    ws_summary = str(ctx.blackboard.get("workspace_summary") or "")
    nav_prompt = (
        f"Issue:\n{ctx.issue}\n\n"
        f"{ws_summary}"
        f"{nav_retrieval_block}"
        "Locate root cause / candidate fault chains, reproduce the issue with write_regression_test(run_now=True), "
        "then call submit_localization_bundle."
    )
    ctx.state._submit_hint_override = "Call submit_localization_bundle(...) now to hand off findings."
    _wrapup_builder = (
        lambda b_msgs, w_msg: _build_nav_wrapup_context(
            ctx.issue, ctx.issue_contract, ctx.state, ctx.nav_activity, ctx.blackboard, b_msgs, w_msg,
        )
    ) if getattr(ctx, "cosil_enabled", True) else None
    nav_payload, nav_outcome = _run_role_agent(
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
    )
    ctx.state._submit_hint_override = None
    _merge_activity_into_blackboard(ctx.blackboard, ctx.nav_activity)
    _prune_unreproduced_regression_targets(ctx.state, trace=ctx.trace)
    if hasattr(ctx.state, "get_regression_targets") and not ctx.state.get_regression_targets():
        if hasattr(ctx.state, "_regression_write_attempts"):
            ctx.state._regression_write_attempts = 0
        if hasattr(ctx.state, "_regression_compile_failures"):
            ctx.state._regression_compile_failures = 0

    repro_status, repro_meta = _format_repro_status_for_blackboard(ctx.state)
    dyn_obs = _rust_slicer.extract_dynamic_observations(ctx.state)
    ctx.blackboard["dynamic_observations"] = dyn_obs
    issue_syms = list(ctx.issue_contract.get("requested_symbols", [])) + list(ctx.issue_contract.get("symbol_hints", []))
    nav_auto_synthesized = nav_payload is None
    ckg_nav = _active_ckg(ctx)
    if nav_payload is None:
        fallback_task_kind = _apply_task_kind_to_context(ctx.blackboard, ctx.state, _infer_fallback_task_kind(ctx.issue))
        fallback_chains = []
        if ckg_nav is not None:
            try:
                fallback_chains = ckg_nav.build_fault_chains(
                    ctx.issue_contract.get("requested_symbols", []),
                    seed_files=ctx.nav_activity["files_read"][:4],
                    max_chains=3,
                    dynamic_hits=dyn_obs.get("frames"),
                    issue_symbols=issue_syms,
                    excluded_nodes=set(ctx.blackboard.get("locate_falsified_nodes") or ()),
                    issue_text=ctx.issue,
                )
            except Exception:
                fallback_chains = []
        fallback_paths = {
            n.get("path")
            for ch in fallback_chains
            for n in (ch.get("nodes") or ())
            if isinstance(n, dict) and n.get("path")
        }
        nav_payload = {
            "summary": f"Navigator budget finished. Files inspected: {ctx.nav_activity['files_read'][:6]}.",
            "candidate_chains": _validate_and_align_chains(fallback_chains, ctx.state, ctx.blackboard),
            "reproduction_status": repro_status,
            "requested_apis": ctx.issue_contract.get("requested_symbols", []),
            "new_public_apis": [],
            "task_kind": fallback_task_kind,
            "needs_architecture_planning": len(fallback_paths) > 2,
            "notes": "Auto-synthesized bundle after stage cap.",
        }
    else:
        if repro_status != "not_reproduced":
            nav_payload["reproduction_status"] = repro_status
        if len(nav_payload.get("candidate_chains", [])) <= 1 and ckg_nav is not None and nav_payload.get("needs_architecture_planning"):
            try:
                seeds = list(ctx.issue_contract.get("requested_symbols", [])) + ctx.nav_activity["symbols_queried"][:3]
                extra = ckg_nav.build_fault_chains(
                    seeds,
                    seed_files=ctx.nav_activity["files_read"][:3],
                    max_chains=3,
                    dynamic_hits=dyn_obs.get("frames"),
                    issue_symbols=issue_syms,
                    issue_text=ctx.issue,
                )
                if len(extra) > len(nav_payload.get("candidate_chains", [])):
                    nav_payload.setdefault("ckg_suggested_chains", extra)
            except Exception:
                pass
    nav_payload["repro_meta"] = repro_meta
    ctx.blackboard["localization"] = nav_payload
    route, route_reasons = route_after_navigation(ctx.blackboard, ctx.state)
    suggester_locked = route == "planned" and not nav_auto_synthesized
    aligned_payload = _run_nav_reflective_alignment(
        ctx, nav_handoff, nav_holder, nav_payload,
        nav_auto_synthesized=nav_auto_synthesized,
        nav_outcome=nav_outcome,
        suggester_locked=suggester_locked,
    )
    if aligned_payload is not nav_payload:
        nav_payload = aligned_payload
        nav_payload["repro_meta"] = repro_meta
        ctx.blackboard["localization"] = nav_payload
        route, route_reasons = route_after_navigation(ctx.blackboard, ctx.state)
    _refresh_sibling_contracts(ctx)
    _update_milestones_and_kpi(ctx, "navigator")

    ctx.state.save_checkpoint("pre_fix")
    ctx.route = route
    ctx.fix_session_history = None
    if ctx.trace:
        rt = ctx.blackboard.get("reduced_tests") or {}
        ctx.trace.record(
            "slice_computed",
            dynamic_frames=len(dyn_obs.get("frames") or ()),
            dynamic_symbols=list((dyn_obs.get("symbols") or ())[:10]),
            reduced_direct=rt.get("direct_count", 0),
            reduced_impact=rt.get("impact_count", 0),
            recommended_targets=len(rt.get("recommended_targets") or ()),
        )

    ctx.candidate_policy = _repair_candidates.CandidatePolicy(ctx.blackboard, ctx.state, ctx.trace)
    if nav_payload.get("unresolved_chain_ids"):
        ctx.candidate_policy.ambiguity(nav_payload["unresolved_chain_ids"], nav_payload.get("ambiguity_reason", ""))
    ctx.unit_coordinator = _repair_units.RepairUnitCoordinator(
        ctx.state, ctx.tools_by_name, ctx.blackboard, ctx.trace, candidate_policy=ctx.candidate_policy,
    )

    if ctx.trace:
        ctx.trace.record("adaptive_route", route=route, reasons=route_reasons)
        _record_handoff_snapshot(
            ctx.trace,
            stage="navigator_handoff",
            from_role="navigator",
            to_role=("suggester" if route == "planned" else "fixer"),
            attempt=1,
            features=_build_localization_features(
                ctx.blackboard,
                ctx.state,
                repro_contents=_collect_regression_test_contents(ctx.state, max_chars=2000),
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
        _record_falsified_chains(ctx.blackboard)
    nav_handoff2, nav_holder2 = _make_handoff_tools("navigator", ctx.state, ctx.blackboard, ctx.nav_activity)
    nav_tools2 = _wrap_tools_for_role(
        "navigator", ctx.tools_by_name, _NAV_ALLOWED, nav_handoff2, nav_holder2,
        ctx.state, ctx.client, _client_calls_made(ctx.client), max(4, ctx.budgets["navigator_cap"] // 2), ctx.nav_activity,
        blackboard=ctx.blackboard,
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
        lambda b_msgs, w_msg: _build_nav_wrapup_context(
            ctx.issue, ctx.issue_contract, ctx.state, ctx.nav_activity, ctx.blackboard, b_msgs, w_msg,
        )
    ) if getattr(ctx, "cosil_enabled", True) else None
    new_nav, reloc_nav_outcome = _run_role_agent(
        "navigator", ctx.prompts_mod.NAVIGATOR_PROMPT, reloc_prompt, nav_tools2, nav_holder2,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=max(4, ctx.budgets["navigator_cap"] // 2), reserve_floor=ctx.budgets["verifier_reserve"],
        attempt=attempt, max_continuations=1,
        handoff_only_tools=nav_handoff2,
        wrapup_prompt="Relocalization budget reached. Call submit_localization_bundle(...) IMMEDIATELY.",
        wrapup_context_builder=_wrapup_builder2,
    )
    prev_loc_sig = _localization_signature(ctx.blackboard.get("localization"))
    _merge_activity_into_blackboard(ctx.blackboard, ctx.nav_activity)
    ctx.blackboard["dynamic_observations"] = _rust_slicer.extract_dynamic_observations(ctx.state)
    if new_nav:
        reloc_status, reloc_meta = _format_repro_status_for_blackboard(ctx.state)
        if reloc_status != "not_reproduced":
            new_nav["reproduction_status"] = reloc_status
        new_nav["repro_meta"] = reloc_meta
        ctx.blackboard["localization"] = new_nav
    else:
        reloc_status, reloc_meta = _format_repro_status_for_blackboard(ctx.state)
        dyn_obs = ctx.blackboard.get("dynamic_observations") or {}
        falsified_set = {
            str(x).split(":", 1)[0].replace("\\", "/").lstrip("./")
            for x in (ctx.blackboard.get("locate_falsified_nodes") or ())
        }
        reloc_files = [
            str(f).replace("\\", "/").lstrip("./")
            for f in (ctx.nav_activity.get("files_read") or ())
            if f and not _is_non_prod_path(str(f)) and str(f).replace("\\", "/").lstrip("./") not in falsified_set
        ]
        if not reloc_files:
            reloc_files = [
                str(f).replace("\\", "/").lstrip("./")
                for f in (ctx.issue_contract.get("referenced_files") or ())
                if f and not _is_non_prod_path(str(f)) and str(f).replace("\\", "/").lstrip("./") not in falsified_set
            ]
        ckg_reloc = _active_ckg(ctx)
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
                    dynamic_hits=dyn_obs.get("frames"),
                    issue_symbols=ctx.issue_contract.get("requested_symbols"),
                    excluded_nodes=set(ctx.blackboard.get("locate_falsified_nodes") or ()),
                    issue_text=ctx.issue,
                )
            except Exception:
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
                "reproduction_status": reloc_status,
                "repro_meta": reloc_meta,
                "requested_apis": prev_loc.get("requested_apis") or ctx.issue_contract.get("requested_symbols", []),
                "new_public_apis": prev_loc.get("new_public_apis") or ctx.issue_contract.get("new_api_candidates", []),
                "task_kind": prev_loc.get("task_kind") or _infer_fallback_task_kind(ctx.issue),
                "needs_architecture_planning": True,
                "notes": f"Auto-synthesized relocalization after {reloc_nav_outcome}.",
                "unresolved_chain_ids": [],
                "ambiguity_reason": "",
            }
    new_loc_sig = _localization_signature(ctx.blackboard.get("localization"))
    ctx.blackboard["relocalize_count"] = int(ctx.blackboard.get("relocalize_count") or 0) + 1
    ctx.blackboard["last_relocalize_unchanged"] = (new_loc_sig == prev_loc_sig)
    reloc_route, reloc_reasons = route_after_navigation(ctx.blackboard, ctx.state)
    if reloc_route == "fast":
        needs_sug, sug_reasons = _has_high_fanout_for_suggester(ctx)
        if needs_sug:
            reloc_route = "planned"
            reloc_reasons = sug_reasons
    to_role = "fixer" if (allow_fast_return and reloc_route == "fast" and ctx.blackboard.get("repair_plan") is None) else "suggester"
    _refresh_sibling_contracts(ctx)
    _update_milestones_and_kpi(ctx, "navigator")
    if ctx.trace:
        _record_handoff_snapshot(
            ctx.trace,
            stage="navigator_handoff",
            from_role="navigator",
            to_role=to_role,
            attempt=attempt,
            features=_build_localization_features(
                ctx.blackboard,
                ctx.state,
                repro_contents=_collect_regression_test_contents(ctx.state, max_chars=2000),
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


def _exec_suggester_step(
    ctx: SimpleNamespace, *, attempt: int, previous_role: str = "",
) -> tuple[str, dict[str, Any] | None, str, dict[str, int]]:
    sug_activity: dict[str, Any] = {"files_read": [], "symbols_queried": [], "candidate_policy": ctx.candidate_policy}
    sug_handoff, sug_holder = _make_handoff_tools("suggester", ctx.state, ctx.blackboard, sug_activity)
    can_relocalize = (
        previous_role != "navigator"
        and ctx.escalations_used < ctx.max_escalations
        and int(ctx.blackboard.get("suggester_relocalize_count") or 0) < 1
        and not (
            int(ctx.blackboard.get("relocalize_count") or 0) >= 1
            and ctx.blackboard.get("last_relocalize_unchanged")
        )
    )
    if not can_relocalize:
        sug_handoff = [t for t in sug_handoff if getattr(t, "name", "") != "request_relocalization"]
    sug_tools = _wrap_tools_for_role(
        "suggester", ctx.tools_by_name, _SUG_ALLOWED, sug_handoff, sug_holder,
        ctx.state, ctx.client, _client_calls_made(ctx.client), ctx.budgets["suggester_cap"], sug_activity,
        blackboard=ctx.blackboard,
    )
    chains_for_ctx = ctx.blackboard["localization"].get("candidate_chains") or ctx.blackboard["localization"].get("ckg_suggested_chains") or []
    shared_ctx = _build_shared_context(
        ctx.state.root,
        ctx.blackboard,
        chains_for_ctx,
        max_chars=10000,
        ckg=_active_ckg(ctx),
    )
    repro_tests_txt = _collect_regression_test_contents(ctx.state, max_chars=2000)
    red_lock_txt = _build_red_lock_prompt_block(ctx.state)
    sibling_txt = (ctx.blackboard.get("sibling_contracts_text") or "").strip()
    sibling_block = f"{sibling_txt}\n\n" if sibling_txt else ""
    h_scope_txt = (ctx.blackboard.get("horizontal_scope_text") or "").strip()
    lt_evidence_now = _lifetime_counterevidence_files(ctx.state, ctx.blackboard)
    lt_evidence_note = (
        f"Observed lifetime compiler counterevidence (exempt if its isolated unit hit E0491/E0195/E0106): {json.dumps(lt_evidence_now, ensure_ascii=False)}\n"
        if lt_evidence_now else ""
    )
    pr_review_note = ""
    if h_scope_txt and (
        ctx.blackboard.get("pr_review_scope_hint")
        or "[suspect]" in h_scope_txt
        or ctx.blackboard.get("scope_audit_mode") == "lifetime"
    ):
        pr_review_note = (
            "Scope Rule (PR review / crate-wide lifetime simplification): A type or file named in an informal PR review "
            "comment is an example anchor, NOT an exclusive boundary. Put each `[suspect]` RPITIT `pub trait` "
            "(`-> impl Trait` / `async fn` without `'lt` in the return type) and its workspace `impl`s into its own "
            "`repair_unit`—do NOT skip them merely because `'a` appears in `&'a` input parameters (sharing `'a` across "
            "inputs on RPITIT over-constrains callers and IS redundant). Preserve `'a` only when concrete compiler "
            "counterevidence, a non-ref generic arg (e.g. `Type<'a, _>`), or an explicit `'a` boxed-future return "
            "(e.g. `-> BoxedFuture<'a, ...>`, `StackFuture<'a, ...>`, `Pin<Box<dyn Future + 'a>>`) requires it.\n"
        )
    h_scope_block = (
        f"Horizontal Scope Inventory (check all sibling traits/public APIs or shared library modules):\n{pr_review_note}{h_scope_txt}\n{lt_evidence_note}\n"
        if h_scope_txt else (f"{lt_evidence_note}\n" if lt_evidence_note else "")
    )
    ledger_txt = _format_cognitive_ledger(ctx.blackboard)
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
        escalation_ctx = (
            "\n\nPREVIOUS ATTEMPT FAILED & ESCALATED:\n"
            + (f"{ledger_txt}\n" if ledger_txt else "")
            + latest_esc
            + "\nDistinguish wrong implementation/test oracle/environment from evidence refuting the mechanism. "
            "If a candidate comparison is pending, compare brief mechanisms first; keep the current mechanism unless contract/execution evidence warrants another. "
            + route_guidance
        )
    qa_feedback_ctx = (
        f"\n\nVERIFIER QA REJECTION FEEDBACK TO RESOLVE:\n{ctx.last_qa_feedback}"
        if getattr(ctx, "last_qa_feedback", "")
        else ""
    )
    sug_loc_json = json.dumps(ctx.blackboard["localization"], ensure_ascii=False, indent=2)
    ws_summary = str(ctx.blackboard.get("workspace_summary") or "")
    sug_prompt = (
        f"Issue:\n{ctx.issue}\n\n"
        f"{ws_summary}"
        f"LocalizationBundle:\n{sug_loc_json}\n\n"
        f"Current Temporary Regression Test(s):\n{repro_tests_txt}\n\n"
        f"{red_lock_txt}"
        f"{sibling_block}"
        f"{h_scope_block}"
        f"Pre-loaded Source Excerpts & CKG Context:\n{shared_ctx}"
        f"{escalation_ctx}"
        f"{qa_feedback_ctx}\n\n"
        "Use the pre-loaded excerpts first (at most 1-3 extra read/search calls if needed), verify Rust contracts & Expected Result, and call submit_repair_plan."
        " Provide repair_units with edit_indices, prerequisites, and targeted verification. "
        "Retain stable IDs and definitions of already verified units unless evidence requires changing them.\n"
        + json.dumps(ctx.blackboard.get("repair_units", {}), ensure_ascii=False)
        + ctx.candidate_policy.prompt()
    )
    sug_prompt_breakdown = {
        "issue_chars": len(ctx.issue or ""),
        "localization_chars": len(sug_loc_json),
        "repro_tests_chars": len(repro_tests_txt),
        "shared_ctx_chars": len(shared_ctx),
        "escalation_chars": len(escalation_ctx),
        "total_chars": len(sug_prompt),
    }
    ctx.state._submit_hint_override = "Call submit_repair_plan(...) now."
    sug_payload, sug_outcome = _run_role_agent(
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
    )
    ctx.state._submit_hint_override = None
    _merge_activity_into_blackboard(ctx.blackboard, sug_activity)
    _flush_suggester_unlocks(ctx, sug_activity, sug_payload)

    if sug_payload and sug_payload.get("action") == "unlock":
        rem_after_unlock = _client_remaining_calls(ctx.client)
        if rem_after_unlock is None or rem_after_unlock > ctx.budgets["verifier_reserve"] + 1:
            sug_holder.update(done=False, payload=None)
            plan_followup = (
                "The Red-phase regression lock has been released. Now call submit_repair_plan(...) "
                "IMMEDIATELY with concrete ordered_edits and the corrected test oracle expectation for Fixer."
            )
            sug_payload2, sug_outcome2 = _run_role_agent(
                "suggester", ctx.prompts_mod.SUGGESTER_PROMPT, plan_followup, sug_tools, sug_holder,
                model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
                compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
                chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
                stage_cap=max(2, ctx.budgets["suggester_cap"] // 2), reserve_floor=ctx.budgets["verifier_reserve"],
                history=sug_holder.get("history"), attempt=attempt, max_continuations=0,
                handoff_only_tools=sug_handoff,
                wrapup_prompt="Call submit_repair_plan(...) IMMEDIATELY after unlocking the regression test.",
            )
            _merge_activity_into_blackboard(ctx.blackboard, sug_activity)
            _flush_suggester_unlocks(ctx, sug_activity, sug_payload2)
            if sug_payload2:
                sug_payload = sug_payload2
                sug_outcome = sug_outcome2

    if sug_payload and sug_payload.get("action") == "relocalize" and ctx.escalations_used < ctx.max_escalations:
        ctx.escalations_used += 1
        _append_cognitive_entry(
            ctx,
            source="suggester",
            actual=str(sug_payload.get("reason", "")),
            falsified=str((ctx.blackboard.get("repair_plan") or {}).get("selected_chain_id") or ""),
        )
        if ctx.trace:
            ctx.trace.record("escalation", from_role="suggester", to_role="navigator", reason=sug_payload.get("reason", ""))
            _record_handoff_snapshot(
                ctx.trace,
                stage="suggester_handoff",
                from_role="suggester",
                to_role="navigator",
                attempt=ctx.escalations_used,
                features=_build_repair_plan_features(ctx.blackboard.get("repair_plan"), ctx.blackboard["escalations"]),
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
    elif sug_payload and sug_payload.get("action") == "unlock":
        pass
    else:
        prior_plan = (
            None
            if previous_role == "navigator"
            else ctx.candidate_policy.fallback_plan(ctx.blackboard.get("repair_plan"))
        )
        synth_edits = _synthesize_ordered_edits_from_chains(chains_for_ctx)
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
        ctx.blackboard["last_replan_score"] = _compute_milestone_state(ctx.state)["progress_score"]
    ctx.blackboard["last_plan_expectation"] = _compact_handoff_text(
        plan_now.get("arbitration_rationale") or ", ".join(str(e.get("description") or "") for e in (plan_now.get("ordered_edits") or [])[:3]),
        180,
    )
    _update_milestones_and_kpi(ctx, "suggester")
    if ctx.trace:
        plan_now = ctx.blackboard.get("repair_plan") or {}
        _record_handoff_snapshot(
            ctx.trace,
            stage="suggester_handoff",
            from_role="suggester",
            to_role="fixer",
            attempt=attempt,
            features=_build_repair_plan_features(ctx.blackboard.get("repair_plan"), ctx.blackboard["escalations"]),
            extra={
                "action": "synthesized_fallback" if plan_now.get("_synthesized") else (sug_payload or {}).get("action", "plan"),
                "outcome": sug_outcome,
                "synthesized": bool(plan_now.get("_synthesized")),
                "sug_prompt_breakdown": sug_prompt_breakdown,
            },
        )
    return "plan_ready", sug_payload, sug_outcome, sug_prompt_breakdown


def _exec_fixer_step(ctx: SimpleNamespace, *, attempt: int) -> dict[str, Any]:
    rem_for_fixer = _client_remaining_calls(ctx.client)
    in_rescue_pass = bool(
        rem_for_fixer is not None
        and rem_for_fixer <= ctx.budgets["verifier_reserve"]
        and not ctx.rescue_attempted
        and rem_for_fixer >= 2
        and _extract_selected_source_paths(ctx.state)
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
        replan_exhausted = _architect_replan_exhausted(ctx, max_replans=1) and (
            int(ctx.blackboard.get("relocalize_count") or 0) >= 1
        )
        allow_escalate_now = (
            (ctx.escalations_used < ctx.max_escalations)
            and not ctx.blackboard.get("environment_blocker")
            and not ctx.blackboard.get("replan_pruned")
            and not replan_exhausted
        )

    unit_paths = [e["file"] for e in _synthesize_ordered_edits_from_chains(
        ctx.blackboard["localization"].get("candidate_chains") or ctx.blackboard["localization"].get("ckg_suggested_chains") or []
    ) if e.get("file")]
    for cp in ctx.blackboard.get("ckg_impact_consumers") or []:
        if cp and cp not in unit_paths:
            unit_paths.append(cp)
    if ctx.escalations_used:
        ctx.state.reset_stuck_counters()
    if ctx.blackboard.get("repair_plan"):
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
    fix_handoff, fix_holder = _make_handoff_tools(
        "fixer", ctx.state, ctx.blackboard, fix_activity, allow_escalate=allow_escalate_now,
    )
    extra_fixer_tools = fix_handoff

    fix_tools = _wrap_tools_for_role(
        "fixer", ctx.tools_by_name, _FIX_ALLOWED, extra_fixer_tools, fix_holder,
        ctx.state, ctx.client, _client_calls_made(ctx.client), fixer_cap_now, fix_activity,
        auto_escalate_on_stuck=allow_escalate_now,
        blackboard=ctx.blackboard,
    )
    selected_for_diff = _extract_selected_source_paths(ctx.state)
    cur_diff_txt = ""
    if selected_for_diff and (ctx.last_qa_feedback or ctx.blackboard.get("escalations")):
        raw_cur_diff = ctx.state.build_patch(selected_for_diff)
        if raw_cur_diff:
            cur_diff_txt = f"Current Candidate Unified Diff (latest edits):\n{raw_cur_diff[:4500]}\n\n"
    chains_for_fix = ctx.blackboard["localization"].get("candidate_chains") or ctx.blackboard["localization"].get("ckg_suggested_chains") or []
    shared_fix_max_chars = 2500 if (ctx.last_qa_feedback and cur_diff_txt) else 5500
    shared_fix_ctx = _build_shared_context(
        ctx.state.root,
        ctx.blackboard,
        chains_for_fix,
        max_chars=shared_fix_max_chars,
        ckg=_active_ckg(ctx),
    )
    rev_now = getattr(ctx.state, "_revision", 0)
    for vr_path, vr_start, vr_end in ((ctx.blackboard.get("slice_stats") or {}).get("verbatim_ranges") or ()):
        _record_read_range(fix_activity, vr_path, vr_start, vr_end, rev_now, 0)
    repro_fix_txt = _collect_regression_test_contents(ctx.state, max_chars=1800)
    impact_paths = _extract_selected_source_paths(ctx.state)
    if not impact_paths:
        impact_paths = list(dict.fromkeys(
            Path(n["path"])
            for ch in chains_for_fix
            for n in (ch.get("nodes") or [])
            if n.get("path") and not _is_non_prod_path(n["path"])
        ))[:4]
    impact_fix_txt = _build_impact_prompt_block(
        ctx.state, impact_paths, chains=chains_for_fix, ckg_enabled=getattr(ctx, "ckg_enabled", True),
    )[:1800]
    if impact_fix_txt and not impact_fix_txt.endswith("\n\n"):
        impact_fix_txt = impact_fix_txt.rstrip() + "\n\n"
    failure_route = str(ctx.blackboard.get("last_failure_route") or "")
    handoff_card = build_handoff_card(
        ctx.issue_contract,
        ctx.blackboard,
        qa_feedback=ctx.last_qa_feedback,
        failure_route=failure_route,
        active_unit=ctx.unit_coordinator._unit(ctx.unit_coordinator.active) if ctx.unit_coordinator.active else None,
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
    rt_fix_txt = _format_reduced_tests_block(ctx.blackboard, limit=3)
    rt_fix_block = f"{rt_fix_txt}\n\n" if rt_fix_txt else ""
    ledger_fix = _format_cognitive_ledger(ctx.blackboard, max_entries=3) if (ctx.blackboard.get("escalations") or ctx.last_qa_feedback) else ""
    ledger_fix_block = f"{ledger_fix[:700]}\n\n" if ledger_fix else ""
    unlocked = ctx.blackboard.get("unlocked_regressions") or []
    unlock_block = ""
    if unlocked:
        lines = [
            "RED-PHASE LOCK RELEASED BY THE ARCHITECT (you may correct these tests):",
        ]
        for item in unlocked[-3:]:
            lines.append(
                f"  * {item.get('name')} ({item.get('path')}): {item.get('reason')}"
            )
        lines.append(
            "Correct the released test with write_regression_test and re-verify the Red->Green pair."
        )
        unlock_block = "\n".join(lines) + "\n\n"
    last_test_failure = ctx.state.stuck_status().get("last_test_failure") or {}
    observed_failures = list(getattr(ctx.state, "_existing_test_failures", []) or [])
    failure_evidence = (
        "Observed Cargo test failure evidence (check observed_revision; a later edit may have changed it):\n"
        + json.dumps({"current_revision": getattr(ctx.state, "_revision", None),
                      "last_failure": last_test_failure,
                      "existing_test_failures": observed_failures}, ensure_ascii=False, indent=2)
        + "\n\n"
    ) if last_test_failure or observed_failures else ""
    reloc_only_left = allow_escalate_now and _architect_replan_exhausted(ctx, max_replans=1) and int(ctx.blackboard.get("relocalize_count") or 0) == 0
    esc_note = (
        "Architect replanning is exhausted; if the localized file/module itself is wrong, call escalate_for_replan WITHOUT restoring pre_fix to trigger direct Navigator relocalization."
        if reloc_only_left
        else (
            "If stuck, call escalate_for_replan WITHOUT restoring pre_fix; Coordinator preserves verified unrelated units; follow the handoff card's failure_route."
            if allow_escalate_now
            else "Final repair phase (escalation limit reached): resolve remaining test/edit issues directly and call submit_for_qa."
        )
    )
    init_retrieval = (
        str(ctx.blackboard.get("initial_retrieval_block") or "")
        if attempt == 1 and not ctx.fix_session_history
        else ""
    )
    tdd_waived_reason = str(getattr(ctx.state, "_tdd_gate_waived_reason", "") or "").strip()
    repro_instruction = (
        "Temporary regression test gate is waived (" + tdd_waived_reason + "). "
        "Verify your minimal production fix with edit_file(..., check=True) or cargo_test(check_only=True) and relevant existing cargo_test targets, "
        f"then call submit_for_qa(summary=..., unreproduced_reason=...). {esc_note}"
        if tdd_waived_reason
        else (
            "First locate the root cause using the hints and targeted reads, write ONE minimal failing temporary regression "
            "test via write_regression_test(run_now=True) to reproduce the issue before editing production code, then "
            "implement the fix with minimal edits, pass the regression test + relevant existing tests, "
            f"and call submit_for_qa(summary=...). {esc_note}"
            if init_retrieval and not repro_fix_txt.strip()
            else (
                "Implement the fix with minimal edits, pass all temporary regression tests + relevant existing tests, "
                f"and call submit_for_qa(summary=...). {esc_note}"
            )
        )
    )
    ws_summary = (
        str(ctx.blackboard.get("workspace_summary") or "")
        if attempt == 1 and not ctx.fix_session_history
        else ""
    )
    fix_prompt = (
        f"Issue:\n{ctx.issue}\n\n"
        f"{ws_summary}"
        f"{init_retrieval}"
        f"Repair Handoff Card (compact; use targeted reads for missing details):\n{handoff_card}\n\n"
        f"Temporary Regression Test(s):\n{repro_fix_txt}\n\n"
        f"Targeted Source Excerpts:\n{shared_fix_ctx}\n\n"
        f"{impact_fix_txt}"
        f"{sibling_fix_block}"
        f"{h_scope_fix_block}"
        f"{rt_fix_block}"
        f"{cur_diff_txt}"
        f"{downstream_note}"
        f"{unlock_block}"
        f"{ledger_fix_block}"
        f"{qa_block}"
        f"{failure_evidence}"
        f"{repro_instruction}"
    )
    fix_prompt_breakdown = {
        "issue_chars": len(ctx.issue or ""),
        "handoff_card_chars": len(handoff_card),
        "repro_tests_chars": len(repro_fix_txt),
        "shared_ctx_chars": len(shared_fix_ctx),
        "impact_chars": len(impact_fix_txt),
        "cur_diff_chars": len(cur_diff_txt),
        "downstream_chars": len(downstream_note),
        "qa_feedback_chars": len(qa_block),
        "test_failure_evidence_chars": len(failure_evidence),
        "total_chars": len(fix_prompt),
    }
    ctx.state._submit_hint_override = _fixer_budget_hint
    fix_payload, fix_outcome = _run_scheduled_fixer(
        ctx.prompts_mod.FIXER_PROMPT, fix_prompt, fix_tools, fix_holder,
        coordinator=ctx.unit_coordinator, allow_escalate=allow_escalate_now,
        activity=fix_activity,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=fixer_cap_now, reserve_floor=fixer_reserve_now,
        history=ctx.fix_session_history,
        attempt=attempt, max_continuations=fixer_continuations,
        continuation_fn=lambda r, s: (
            "Verification passed - call submit_for_qa(summary=...) now!"
            if ctx.state.verified() and _extract_selected_source_paths(ctx.state)
            else f"Continue repair and verification ({ctx.state.missing_verification_steps()}), then call submit_for_qa."
        ),
    )
    ctx.fix_session_history = fix_holder.get("history") or ctx.fix_session_history
    ctx.state._submit_hint_override = None
    _merge_activity_into_blackboard(ctx.blackboard, fix_activity)
    return {
        "fix_payload": fix_payload,
        "fix_outcome": fix_outcome,
        "in_rescue_pass": in_rescue_pass,
        "fix_prompt_breakdown": fix_prompt_breakdown,
    }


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
    _append_cognitive_entry(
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
            _record_handoff_snapshot(
                ctx.trace,
                stage=handoff_stage,
                from_role=from_role,
                to_role=handoff_to_role or to_role,
                attempt=ctx.escalations_used + ctx.qa_rounds,
                features=_build_fixer_handoff_features(ctx.state, ctx.blackboard, det_qa=None),
                extra=handoff_extra or {},
            )
    ctx.blackboard["_det_qa_red_retries"] = 0
    ctx.blackboard["_det_qa_compile_retries"] = 0
    ctx.state.reset_stuck_counters()
    ctx.fix_session_history = None


def _exec_det_qa_step(
    ctx: SimpleNamespace,
    *,
    fix_payload: dict[str, Any] | None,
    fix_outcome: str,
    in_rescue_pass: bool,
    fix_prompt_breakdown: dict[str, Any],
    attempt: int,
) -> dict[str, Any]:
    _prune_unreproduced_regression_targets(ctx.state, trace=ctx.trace)
    unreproduced_reason = (fix_payload or {}).get("unreproduced_reason", "")
    det_qa = run_deterministic_qa_checks(
        ctx.state, ctx.issue_contract, run_doctest_on_shift=True,
        unreproduced_reason=unreproduced_reason,
        repair_plan=ctx.blackboard.get("repair_plan"),
        blackboard=ctx.blackboard,
    )
    if not det_qa["ok"] and "Pending regression verification" in det_qa.get("reason", ""):
        rem_prune = _client_remaining_calls(ctx.client)
        if in_rescue_pass or fix_outcome in ("reserve_reached", "stage_cap_reached") or (rem_prune is not None and rem_prune <= ctx.budgets["verifier_reserve"] + 2):
            if _prune_secondary_unverified_regression_targets(ctx.state, trace=ctx.trace):
                det_qa = run_deterministic_qa_checks(
                    ctx.state, ctx.issue_contract, run_doctest_on_shift=True,
                    unreproduced_reason=unreproduced_reason,
                    repair_plan=ctx.blackboard.get("repair_plan"),
                    blackboard=ctx.blackboard,
                )

    if (
        det_qa.get("ok")
        and not det_qa.get("passed_on_original")
        and hasattr(ctx.state, "verified")
        and ctx.state.verified()
        and hasattr(ctx.state, "_capture_snapshot")
    ):
        ctx.state._best_verified_snapshot = ctx.state._capture_snapshot()
    if det_qa.get("selected") and hasattr(ctx.state, "select_reduced_tests"):
        post_rt = ctx.state.select_reduced_tests(det_qa["selected"], max_hops=1)
        if post_rt:
            ctx.blackboard["reduced_tests"] = {
                "slice_symbols": (post_rt.get("slice_symbols") or [])[:32],
                "direct_count": len(post_rt.get("direct_tests") or []),
                "impact_count": len(post_rt.get("impact_tests") or []),
                "direct_tests": (post_rt.get("direct_tests") or [])[:12],
                "impact_tests": (post_rt.get("impact_tests") or [])[:12],
                "recommended_targets": (post_rt.get("recommended_targets") or [])[:8],
            }
    _update_milestones_and_kpi(ctx, "fixer", det_qa=det_qa)

    if ctx.trace:
        _record_handoff_snapshot(
            ctx.trace,
            stage="fixer_handoff",
            from_role="fixer",
            to_role="qa",
            attempt=attempt,
            features=_build_fixer_handoff_features(ctx.state, ctx.blackboard, det_qa=det_qa),
            extra={
                "action": (fix_payload or {}).get("action", "incomplete"),
                "outcome": fix_outcome,
                "in_rescue_pass": in_rescue_pass,
                "tdd_waived": bool(det_qa.get("tdd_waived")),
                "tdd_waiver_reason": str(det_qa.get("tdd_waiver_reason") or "")[:160],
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
            _record_consistency_blocked(
                ctx.trace, ctx.blackboard, ctx.state.patch, ctx.blackboard.get("_last_qa_payload"),
                reason="Verifier rejection was followed by budget exhaustion before a repair could be re-verified.",
                attempt=ctx.qa_rounds + 1,
                decision="REJECT",
            )
            ctx.trace.record("qa_gate", deterministic_ok=True, llm_decision="CONSISTENCY_BLOCKED", missing_apis=missing_apis)
        else:
            ctx.trace.record("qa_gate", deterministic_ok=True, llm_decision="BYPASS_LOW_BUDGET", missing_apis=missing_apis)
        _record_plan_consistency_audit(
            ctx.trace, ctx.blackboard, ctx.state.patch, None,
            attempt=ctx.qa_rounds + 1, outcome="bypassed_low_budget",
        )
        _record_handoff_snapshot(
            ctx.trace,
            stage="verifier_handoff",
            from_role="verifier",
            to_role="submission",
            attempt=ctx.qa_rounds + 1,
            features=_build_verifier_handoff_features(ctx.blackboard.get("_last_qa_payload") if consistency_pending else None),
            extra={
                "decision": "CONSISTENCY_BLOCKED" if consistency_pending else "BYPASS_LOW_BUDGET",
                "outcome": "blocked" if consistency_pending else "bypassed",
                "ver_prompt_chars": 0,
            },
        )
    return ctx.state.patch


def _exec_verifier_step(ctx: SimpleNamespace, det_qa: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    selected = det_qa["selected"]
    hygiene = det_qa["hygiene"]
    ver_activity: dict[str, Any] = {"files_read": [], "symbols_queried": []}
    ctx.blackboard["_last_det_qa"] = det_qa
    ver_handoff, ver_holder = _make_handoff_tools("verifier", ctx.state, ctx.blackboard, ver_activity)
    ver_tools = _wrap_tools_for_role(
        "verifier", ctx.tools_by_name, list(_VERIFIER_TOOLS),
        ver_handoff, ver_holder, ctx.state, ctx.client, _client_calls_made(ctx.client),
        ctx.budgets["verifier_cap"], ver_activity,
        blackboard=ctx.blackboard,
    )
    verifier_patch = hygiene.get("patch") or ctx.state.build_patch(selected)
    ver_prompt = _build_verifier_prompt(ctx.issue, ctx.issue_contract, det_qa, ctx.state, ctx.blackboard)
    try:
        ver_payload, ver_outcome = _run_role_agent(
            "verifier", ctx.prompts_mod.VERIFIER_PROMPT, ver_prompt, ver_tools, ver_holder,
            model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
            compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
            chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
            stage_cap=ctx.budgets["verifier_cap"], reserve_floor=0,
            attempt=ctx.qa_rounds + 1, max_continuations=1,
            continuation_fn=lambda r, s: "Call submit_qa_decision('APPROVE' or 'REJECT', ...); when reporting plan_consistency='conflict', populate the `explanation` parameter with issue contract and test/compile/runtime/caller evidence.",
            handoff_only_tools=ver_handoff,
            wrapup_prompt="Verification cap reached. Call submit_qa_decision('APPROVE' or 'REJECT', ...) IMMEDIATELY; if plan_consistency='conflict', set `explanation` to cite the issue contract and concrete test/compile/caller evidence.",
        )
    except Exception as exc:
        if not _role._is_cybersecurity_400_error(exc):
            raise
        ver_payload, ver_outcome = None, "gateway_400_blocked"
        if ctx.trace:
            ctx.trace.record("verifier_gateway_400", error=str(exc)[:240])
    smoke_passed_any = any(
        isinstance(item, dict) and item.get("status") == "passed"
        for item in (det_qa.get("existing_test_smoke") or [])
    )
    probes = ver_activity.get("probe_results") or []
    any_probe_failed = any(
        p.get("status") == "failed" and int(p.get("tests_failed") or 0) > 0
        for p in probes
    )
    ctx.blackboard["_last_ver_probe_failed"] = any_probe_failed
    dispute_now = ctx.blackboard.get("scope_dispute") or {}
    suspect_traits_now = [
        str(p).replace("\\", "/").lstrip("./")
        for p in (dispute_now.get("suspect_traits") or ())
        if p
    ]
    if not suspect_traits_now and ctx.blackboard.get("scope_audit_mode") == "lifetime":
        suspect_traits_now = _ctx._extract_suspect_rpitit_trait_files(
            str(ctx.blackboard.get("horizontal_scope_text") or "")
        )
    changed_ver = {p.as_posix() for p in (selected or ())}
    lt_exempt_ver = _lifetime_counterevidence_files(ctx.state, ctx.blackboard)
    has_unresolved_suspect = any(
        p not in changed_ver and p not in lt_exempt_ver for p in suspect_traits_now
    )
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
        and not has_unresolved_suspect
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
            qa_round=ctx.qa_rounds + 1, reproduction=det_qa.get("reproduction"),
            tdd_waived=bool(det_qa.get("tdd_waived")),
            tdd_waiver_reason=det_qa.get("tdd_waiver_reason"),
            unreproduced_reason=det_qa.get("unreproduced_reason"),
        )
        _record_plan_consistency_audit(
            ctx.trace, ctx.blackboard, verifier_patch, ver_payload,
            attempt=ctx.qa_rounds + 1, outcome=ver_outcome,
        )
        _record_handoff_snapshot(
            ctx.trace,
            stage="verifier_handoff",
            from_role="verifier",
            to_role=("submission" if decision == "APPROVE" else "fixer"),
            attempt=ctx.qa_rounds + 1,
            features=_build_verifier_handoff_features(ver_payload),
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
            norm = cand.replace("\\", "/").lstrip("./")
            if norm == "Cargo.toml" or norm.endswith("/Cargo.toml"):
                if not planned_scope or "manifest_path" in req_s:
                    continue
                if not re.search(
                    r"\b(?:features?|dep(?:endenc(?:y|ies))?|version|edition|package|workspace|crate-type|lints|enable|expose|declare|add|update|edit|modify)\b",
                    req_s,
                    re.I,
                ):
                    continue
            if not _is_non_prod_path(norm) and (Path(root_for_scope) / norm).is_file():
                if (not planned_scope or norm not in planned_scope) and norm not in out_of_plan_reqs:
                    out_of_plan_reqs.append(norm)
    return out_of_plan_reqs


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
        issue_contract=ctx.issue_contract, blackboard=ctx.blackboard,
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
    skip_initial_navigator: bool = False,
    ckg_enabled: bool = True,
    cosil_enabled: bool = True,
) -> str:
    """Execute the dynamic Agent Graph G_t=(A, E_t) built on LangGraph StateGraph + Command."""
    ctx = _init_orchestration_ctx(
        repo, issue, model, api_key, base_url,
        tools=tools, state=state, client=client, trace=trace, max_api_calls=max_api_calls,
        compress_fn=compress_fn, create_agent_fn=create_agent_fn, chat_model_factory=chat_model_factory,
        prompts_mod=prompts_mod, role_callback_cls=role_callback_cls, topology="graph",
        skip_initial_navigator=skip_initial_navigator,
        ckg_enabled=ckg_enabled,
        cosil_enabled=cosil_enabled,
    )
    entry_node = "navigator"
    if skip_initial_navigator:
        entry_node = _init_direct_fixer_state(ctx)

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
        cstats = ctx.blackboard.setdefault("coord_stats", {})
        cstats["total_transitions"] = int(cstats.get("total_transitions", 0)) + 1
        if from_role in ("fixer", "verifier") and to_role not in (END, "fallback"):
            try:
                sig_now = _repair_progress_signature(ctx.state)
                if last_progress_sig[0] is not None and sig_now == last_progress_sig[0]:
                    cstats["zero_delta_handoffs"] = int(cstats.get("zero_delta_handoffs", 0)) + 1
                last_progress_sig[0] = sig_now
            except Exception:
                pass
        if ctx.trace:
            ctx.trace.record(
                "graph_transition",
                from_role=from_role,
                to_role=to_role,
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

    def navigator_node(state_in: RepairGraphState) -> Command[Literal["suggester", "fixer", "fallback"]]:
        rem = _client_remaining_calls(ctx.client)
        if rem is not None and rem <= 0:
            return _transition(state_in, "navigator", "fallback", "budget_exhausted", "Model API call limit reached")
        reloc_reason = (state_in.get("relocalize_reason") or "").strip()
        if not reloc_reason and ctx.blackboard.get("localization") is None:
            route, reasons, _outcome, _auto = _exec_navigator_initial(ctx)
            if ctx.blackboard.get("_adaptive_entry_enabled") and route == "fast":
                needs_sug, sug_reasons = _has_high_fanout_for_suggester(ctx)
                if needs_sug:
                    route = "planned"
                    reasons = sug_reasons
            to_role = "suggester" if route == "planned" else "fixer"
            ctx.route = route
            return _transition(
                state_in, "navigator", to_role, f"handoff_{route}", "; ".join(reasons),
                update={"route": route, "relocalize_reason": ""},
            )
        to_role, reasons, _outcome, _new_nav = _exec_navigator_relocalize(
            ctx, reloc_reason or "Relocalization requested",
            attempt=ctx.escalations_used + 1, allow_fast_return=not bool(ctx.blackboard.get("qa_history")),
        )
        next_route = "planned" if to_role == "suggester" else "fast"
        ctx.route = next_route
        relation = "relocalized_to_plan" if to_role == "suggester" else "relocalized_fast"
        return _transition(
            state_in, "navigator", to_role, relation, "; ".join(reasons),
            update={"route": next_route, "relocalize_reason": ""},
        )

    def suggester_node(state_in: RepairGraphState) -> Command[Literal["fixer", "navigator", "fallback"]]:
        rem = _client_remaining_calls(ctx.client)
        if rem is not None and rem <= 0:
            return _transition(state_in, "suggester", "fallback", "budget_exhausted", "Model API call limit reached")
        if rem is not None and rem <= ctx.budgets["verifier_reserve"]:
            return _transition(state_in, "suggester", "fixer", "reserve_skip_plan", "Remaining budget reserved for verification")
        outcome_kind, sug_payload, _sug_out, _bd = _exec_suggester_step(
            ctx, attempt=ctx.escalations_used + 1, previous_role=str(state_in.get("previous_role") or ""),
        )
        if outcome_kind == "relocalize":
            reason = str((sug_payload or {}).get("reason", ""))
            return _transition(
                state_in, "suggester", "navigator", "relocalize", reason,
                update={"relocalize_reason": reason},
            )
        return _transition(
            state_in, "suggester", "fixer", (sug_payload or {}).get("action", "plan"), "RepairPlan ready",
            update={"route": "planned"},
        )

    def fixer_node(state_in: RepairGraphState) -> Command[Literal["deterministic_qa", "suggester", "navigator", "fixer", "fallback"]]:
        rem = _client_remaining_calls(ctx.client)
        if rem is not None and rem <= 0:
            return _transition(state_in, "fixer", "fallback", "budget_exhausted", "Model API call limit reached")
        fix_res = _exec_fixer_step(ctx, attempt=ctx.escalations_used + ctx.qa_rounds + 1)
        fix_payload = fix_res["fix_payload"]
        fix_outcome = fix_res["fix_outcome"]
        if fix_payload and fix_payload.get("action") == "escalate" and ctx.escalations_used < ctx.max_escalations:
            reason = str(fix_payload.get("reason", "stuck"))
            if _is_env_dependency_blocker(reason):
                ctx.blackboard["environment_blocker"] = True
            stuck = ctx.state.stuck_status()
            if fix_payload.get("candidate_comparison"):
                failure_route, to_role = "architect", "suggester"
            else:
                prefer_nav_stall = bool(
                    ctx.blackboard.get("_direct_fixer_entry")
                    and not ctx.blackboard.get("repair_plan")
                    and int(ctx.blackboard.get("relocalize_count") or 0) == 0
                )
                failure_route, to_role = _resolve_escalation_target(
                    ctx, _classify_failure_route(reason, stuck, prefer_navigator_on_stall=prefer_nav_stall)
                )
            if to_role == "suggester" and not fix_payload.get("candidate_comparison"):
                prune, prune_reason = _should_prune_suggester_replan(ctx, max_replans=1)
                if prune:
                    ctx.blackboard["pruned_replans"] = int(ctx.blackboard.get("pruned_replans") or 0) + 1
                    ctx.blackboard["replan_pruned"] = True
                    if ctx.trace:
                        ctx.trace.record("graph_edge_pruned", from_role="fixer", to_role="suggester", reason=prune_reason)
                    has_edits_now = bool(_extract_selected_source_paths(ctx.state))
                    rem_now = _client_remaining_calls(ctx.client)
                    if not has_edits_now and (rem_now is None or rem_now > 2):
                        force_msg = (
                            f"{prune_reason}. Escalation is now disabled and NO source edits exist yet. "
                            "Implement the minimal working fix directly in the workspace (if a generated file refers "
                            "to a generator/codegen crate, inspect or update the generator and generated module directly) "
                            "and verify with cargo check/test."
                        )
                        ctx.last_qa_feedback = force_msg
                        ctx.fix_session_history = None
                        return _transition(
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
                    return _transition(
                        state_in, "fixer", dest, "prune_no_progress", prune_reason,
                        update={
                            "fix_payload": fix_payload,
                            "fix_outcome": fix_outcome,
                            "in_rescue_pass": fix_res["in_rescue_pass"],
                            "fix_prompt_breakdown": fix_res["fix_prompt_breakdown"],
                            "error_message": prune_reason,
                        },
                    )
            _record_escalation(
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
                return _transition(
                    state_in, "fixer", "navigator", "relocalize_direct", reason,
                    update={"relocalize_reason": reason, "last_qa_feedback": ""},
                )
            ctx.route = "planned"
            return _transition(
                state_in, "fixer", "suggester", "replan", reason,
                update={"route": "planned", "last_qa_feedback": ""},
            )
        lock_report = ctx.state.locked_regression_report() if hasattr(ctx.state, "locked_regression_report") else {}
        rem_after_fix = _client_remaining_calls(ctx.client)
        cur_rev = getattr(ctx.state, "_revision", None)
        reg_keys_now = set(ctx.state.get_regression_targets().keys()) if hasattr(ctx.state, "get_regression_targets") else set()
        regs_all_passed = bool(reg_keys_now) and reg_keys_now <= (getattr(ctx.state, "_passed_regressions", set()) or set())
        if (
            not ctx.state.verified()
            and not regs_all_passed
            and lock_report.get("violations")
            and lock_report.get("locked")
            and ctx.blackboard.get("_red_lock_escalated_rev") != cur_rev
            and ctx.escalations_used < ctx.max_escalations
            and (rem_after_fix is None or rem_after_fix > ctx.budgets["verifier_reserve"] + 5)
        ):
            ctx.blackboard["_red_lock_escalated_rev"] = cur_rev
            v_summary = "; ".join(
                f"{v.get('path')}({v.get('action')} x{v.get('count', 1)})"
                for v in (lock_report.get("violations") or [])[:3]
            )
            reason = f"Fixer hit Red-phase lock violation(s) on {v_summary}; inspect locked oracle and release/replan if wrong"
            _record_escalation(
                ctx,
                from_role="fixer",
                to_role="suggester",
                failure_route="architect",
                reason=reason,
                handoff_stage="fixer_handoff",
                handoff_extra={
                    "action": "red_lock_escalate",
                    "outcome": fix_outcome,
                    "escalate_reason": reason[:240],
                    "failure_route": "architect",
                    "in_rescue_pass": fix_res["in_rescue_pass"],
                    "fix_prompt_breakdown": fix_res["fix_prompt_breakdown"],
                },
            )
            ctx.last_qa_feedback = ""
            ctx.route = "planned"
            return _transition(
                state_in, "fixer", "suggester", "replan_red_lock", reason,
                update={"route": "planned", "last_qa_feedback": ""},
            )
        return _transition(
            state_in, "fixer", "deterministic_qa", (fix_payload or {}).get("action", "qa"), fix_outcome,
            update={
                "fix_payload": fix_payload,
                "fix_outcome": fix_outcome,
                "in_rescue_pass": fix_res["in_rescue_pass"],
                "fix_prompt_breakdown": fix_res["fix_prompt_breakdown"],
            },
        )

    def deterministic_qa_node(
        state_in: RepairGraphState,
    ) -> Command[Literal["verifier", "fixer", "suggester", "navigator", "fallback", "__end__"]]:
        fix_payload = state_in.get("fix_payload")
        fix_outcome = state_in.get("fix_outcome", "")
        in_rescue_pass = bool(state_in.get("in_rescue_pass"))
        fix_prompt_breakdown = state_in.get("fix_prompt_breakdown") or {}
        det_qa = _exec_det_qa_step(
            ctx,
            fix_payload=fix_payload,
            fix_outcome=fix_outcome,
            in_rescue_pass=in_rescue_pass,
            fix_prompt_breakdown=fix_prompt_breakdown,
            attempt=ctx.escalations_used + ctx.qa_rounds + 1,
        )
        ctx.blackboard["last_det_qa"] = det_qa
        rem = _client_remaining_calls(ctx.client)
        if not det_qa["ok"]:
            if (rem is not None and rem <= 1) or fix_outcome in ("reserve_reached", "stage_cap_reached") or in_rescue_pass:
                raw_fallback = ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True)
                fallback = _clean_and_audit_fallback_patch(ctx.state, ctx.issue_contract, raw_fallback, trace=ctx.trace)
                if fallback:
                    if rem is not None and rem >= 3 and not in_rescue_pass:
                        det_qa = run_deterministic_qa_checks(
                            ctx.state, ctx.issue_contract, run_doctest_on_shift=False,
                            repair_plan=ctx.blackboard.get("repair_plan"),
                            blackboard=ctx.blackboard,
                        )
                    if not det_qa["ok"] or rem is None or rem <= 2 or in_rescue_pass:
                        if ctx.trace:
                            ctx.trace.record("auto_submit_verified", patch=fallback, stage="deterministic_qa_fallback")
                        return _transition(
                            state_in, "deterministic_qa", END, "verified_snapshot_fallback", det_qa.get("reason", ""),
                            update={"final_patch": fallback, "det_qa": det_qa},
                        )

        if not det_qa["ok"]:
            if fix_outcome == "reserve_reached" or (rem is not None and rem <= ctx.budgets["verifier_reserve"]):
                if not ctx.rescue_attempted and (rem is None or rem >= 2) and _extract_selected_source_paths(ctx.state):
                    msg = (
                        f"LOW BUDGET RESCUE ({rem} API calls remaining): Deterministic QA failed with: {det_qa['reason']}. "
                        "Fix ONLY this verification blocker (e.g., run the missing cargo_test or fix/remove a broken temporary regression test) "
                        "and call submit_for_qa immediately."
                    )
                    ctx.last_qa_feedback = msg
                    ctx.fix_session_history = None
                    if ctx.trace:
                        ctx.trace.record("qa_gate", deterministic_ok=False, reason=det_qa["reason"], qa_round=ctx.qa_rounds + 1, rescue=True)
                    return _transition(
                        state_in, "deterministic_qa", "fixer", "rescue_fix", det_qa["reason"],
                        update={"last_qa_feedback": msg},
                    )
                return _transition(
                    state_in, "deterministic_qa", "fallback", "reserve_exhausted", det_qa["reason"],
                    update={"error_message": f"Agent failed deterministic QA verification: {det_qa['reason']}"},
                )

            stuck_now = ctx.state.stuck_status()
            if _is_env_dependency_blocker(det_qa.get("reason", "")):
                ctx.blackboard["environment_blocker"] = True
            is_runtime_red_fail = bool(det_qa.get("runtime_red_targets"))
            red_retries_now = int(ctx.blackboard.get("_det_qa_red_retries") or 0)
            reason_txt = str(det_qa.get("reason") or "")
            is_tdd_authoring_fail = (not is_runtime_red_fail) and (
                "No temporary regression test was created" in reason_txt
                or "Temporary regression test(s) must compile and pass" in reason_txt
                or "Paired Red-phase reproduction was not confirmed" in reason_txt
            )
            tdd_rejects_now = int(ctx.blackboard.get("_det_qa_tdd_rejects") or 0)
            is_post_strip_compile_fail = reason_txt.startswith("Post-strip check failed:")
            compile_retries_now = int(ctx.blackboard.get("_det_qa_compile_retries") or 0)
            is_non_substantive_fail = reason_txt.startswith("Submission gate failed:") and (
                "only comments/blank lines" in reason_txt
                or "No substantive production-code changes" in reason_txt
            )
            non_sub_retries_now = int(ctx.blackboard.get("_det_qa_non_sub_retries") or 0)
            max_qa_rounds_now = max(1, int(getattr(ctx, "max_qa_rounds", 2) or 2))
            should_escalate = (
                not ctx.state.verified()
                and not is_tdd_authoring_fail
                and not ctx.blackboard.get("environment_blocker")
                and not ctx.blackboard.get("replan_pruned")
                and ctx.escalations_used < ctx.max_escalations
                and (rem is None or rem > ctx.budgets["verifier_reserve"] + 6)
                and (
                    fix_outcome == "stage_cap_reached"
                    or stuck_now.get("compile_repeats", 0) >= 2
                    or stuck_now.get("test_repeats", 0) >= 2
                    or stuck_now.get("oscillation_hits", 0) >= 2
                    or stuck_now.get("compile_divergence_streak", 0) >= 3
                    or (is_runtime_red_fail and red_retries_now >= 1)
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
                    else _classify_failure_route(det_qa.get("reason", ""), stuck_now, prefer_navigator_on_stall=prefer_nav_stall)
                )
                failure_route, to_role = _resolve_escalation_target(ctx, raw_route)
                if allow_non_sub_replan:
                    to_role = "suggester"
                reason = f"Fixer ended without passing verification ({fix_outcome}): {det_qa['reason']}"
                if to_role == "suggester":
                    replan_cap = max(1, int(ctx.blackboard.get("replan_count") or 0) + 1) if allow_non_sub_replan else 1
                    prune, prune_reason = _should_prune_suggester_replan(ctx, max_replans=replan_cap)
                    if prune:
                        ctx.blackboard["pruned_replans"] = int(ctx.blackboard.get("pruned_replans") or 0) + 1
                        ctx.blackboard["replan_pruned"] = True
                        if ctx.trace:
                            ctx.trace.record("graph_edge_pruned", from_role="deterministic_qa", to_role="suggester", reason=prune_reason)
                        return _transition(
                            state_in, "deterministic_qa", "fallback", "prune_no_progress", prune_reason,
                            update={"error_message": f"{prune_reason}: {det_qa['reason']}"},
                        )
                    if allow_non_sub_replan:
                        ctx.blackboard["_non_sub_replan_used"] = True
                        ctx.blackboard["_det_qa_non_sub_retries"] = 0
                        _append_cognitive_entry(
                            ctx,
                            source="deterministic_qa",
                            actual=reason_txt,
                            falsified="previous edit reverted leaving only comments/blank lines; pick a local method-level fix without invasive struct changes",
                        )
                _record_escalation(
                    ctx,
                    from_role="fixer",
                    to_role=to_role,
                    failure_route=failure_route,
                    reason=reason,
                )
                ctx.last_qa_feedback = ""
                if to_role == "navigator":
                    return _transition(
                        state_in, "deterministic_qa", "navigator", "escalate_relocalize", det_qa["reason"],
                        update={"relocalize_reason": reason, "last_qa_feedback": ""},
                    )
                ctx.route = "planned"
                return _transition(
                    state_in, "deterministic_qa", "suggester", "escalate_replan", det_qa["reason"],
                    update={"route": "planned", "last_qa_feedback": ""},
                )

            is_no_prod_edits = reason_txt == "No production source changes were made." and fix_outcome == "no_handoff"
            no_edit_retries_now = int(ctx.blackboard.get("_det_qa_no_edit_retries") or 0)
            tdd_retry_cap = 2
            can_det_qa_retry = (
                (
                    no_edit_retries_now < 1
                    if is_no_prod_edits
                    else (
                        non_sub_retries_now < 1
                        if is_non_substantive_fail
                        else (
                            tdd_rejects_now < tdd_retry_cap
                            if is_tdd_authoring_fail
                            else (
                                (compile_retries_now < 1 or ctx.qa_rounds < max_qa_rounds_now)
                                if is_post_strip_compile_fail
                                else (
                                    (red_retries_now < 1 or (red_retries_now < 2 and ctx.qa_rounds < max_qa_rounds_now))
                                    if is_runtime_red_fail
                                    else ctx.qa_rounds < max_qa_rounds_now
                                )
                            )
                        )
                    )
                )
                and (rem is None or rem > ctx.budgets["verifier_reserve"] + 2)
            )
            if can_det_qa_retry:
                if is_no_prod_edits:
                    ctx.blackboard["_det_qa_no_edit_retries"] = no_edit_retries_now + 1
                    ctx.qa_rounds += 1
                elif is_non_substantive_fail:
                    ctx.blackboard["_det_qa_non_sub_retries"] = non_sub_retries_now + 1
                    ctx.qa_rounds += 1
                elif is_tdd_authoring_fail:
                    ctx.blackboard["_det_qa_tdd_rejects"] = tdd_rejects_now + 1
                elif is_post_strip_compile_fail and compile_retries_now < 1:
                    ctx.blackboard["_det_qa_compile_retries"] = compile_retries_now + 1
                elif is_runtime_red_fail:
                    ctx.blackboard["_det_qa_red_retries"] = red_retries_now + 1
                    if red_retries_now >= 1:
                        ctx.qa_rounds += 1
                else:
                    ctx.qa_rounds += 1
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
                elif is_tdd_authoring_fail:
                    msg += (
                        " (Write ONE minimal temporary regression test and keep it passing via cargo_test—do NOT revert it before "
                        "submit_for_qa. For workspace/binary-only crates, place it in the target member crate or use "
                        "target_src='<crate>/src/...'. Only if temporary test compilation fails 2+ times should you stop and "
                        "verify with edit_file(..., check=True) / cargo_test(check_only=True) + existing cargo_test targets.)"
                    )
                ctx.last_qa_feedback = msg
                ctx.fix_session_history = (
                    None
                    if (is_no_prod_edits or is_non_substantive_fail)
                    else (
                        _bound_slice_history(ctx.fix_session_history, max_messages=10)
                        if ctx.fix_session_history
                        else None
                    )
                )
                if ctx.trace:
                    ctx.trace.record("qa_gate", deterministic_ok=False, reason=det_qa["reason"], qa_round=ctx.qa_rounds)
                return _transition(
                    state_in, "deterministic_qa", "fixer", "det_qa_retry", det_qa["reason"],
                    update={"last_qa_feedback": msg},
                )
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
                    repair_plan=ctx.blackboard.get("repair_plan"),
                    blackboard={**ctx.blackboard, "_det_qa_exhausted_audit": True},
                )
                if audit_det_qa.get("ok") and audit_det_qa.get("post_strip_status") != "failed":
                    _update_milestones_and_kpi(ctx, "fixer", det_qa=audit_det_qa)
                    return _transition(
                        state_in,
                        "deterministic_qa",
                        "verifier",
                        "det_qa_exhausted_audit",
                        "TDD retries exhausted; routing unverified compiling patch to Verifier audit",
                        update={"det_qa": audit_det_qa},
                    )
            if (
                ctx.blackboard.get("_direct_fixer_entry")
                and not ctx.blackboard.get("repair_plan")
                and int(ctx.blackboard.get("relocalize_count") or 0) == 0
                and not ctx.blackboard.get("environment_blocker")
                and ctx.escalations_used < ctx.max_escalations
                and (rem is None or rem > ctx.budgets["verifier_reserve"] + 20)
            ):
                reason = f"Direct Fixer entry exhausted deterministic QA without passing verification: {det_qa['reason']}"
                _record_escalation(
                    ctx,
                    from_role="fixer",
                    to_role="navigator",
                    failure_route="navigator",
                    reason=reason,
                )
                ctx.last_qa_feedback = ""
                return _transition(
                    state_in, "deterministic_qa", "navigator", "escalate_relocalize", det_qa["reason"],
                    update={"relocalize_reason": reason, "last_qa_feedback": ""},
                )
            return _transition(
                state_in, "deterministic_qa", "fallback", "det_qa_exhausted", det_qa["reason"],
                update={"error_message": f"Agent failed deterministic QA verification: {det_qa['reason']}"},
            )

        rem = _client_remaining_calls(ctx.client)
        if rem is not None and rem <= 2:
            patch = _handle_low_budget_det_qa_bypass(ctx, det_qa)
            return _transition(
                state_in, "deterministic_qa", END, "low_budget_bypass", "Remaining API calls <= 2",
                update={"final_patch": patch, "det_qa": det_qa},
            )

        smoke_passed = sum(1 for item in (det_qa.get("existing_test_smoke") or []) if item.get("status") == "passed")
        plan_now = ctx.blackboard.get("repair_plan") or {}
        patch_now = (det_qa.get("hygiene") or {}).get("patch") or ""
        changed_files_now = set(_patch_file_changes(patch_now)) if patch_now else set()
        planned_files_now = {
            str(e.get("file") or "").replace("\\", "/")
            for e in (plan_now.get("ordered_edits") or [])
            if (e.get("action") or "modify").strip().lower() in ("modify", "add")
            and e.get("file")
            and not _is_non_prod_path(str(e.get("file")))
        }
        forbidden_tokens = {
            m.group(0).lstrip("./").replace("\\", "/")
            for entry in (plan_now.get("forbidden_edits") or [])
            for m in re.finditer(r"[A-Za-z0-9_./-]+\.(?:rs|toml|lock)\b", str(entry))
        }
        forbidden_file_touched = any(
            cf not in planned_files_now
            and (cf == tok or cf.endswith("/" + tok) or tok.endswith("/" + cf))
            for cf in changed_files_now
            for tok in forbidden_tokens
        )
        has_plan_conflict_risk = forbidden_file_touched or (
            bool(planned_files_now) and not (planned_files_now <= changed_files_now)
        )
        scope_mode_now = str(ctx.blackboard.get("scope_audit_mode") or "")
        lt_exempt_det = _lifetime_counterevidence_files(ctx.state, ctx.blackboard)
        missing_suspect_now = (
            [
                f for f in _extract_suspect_rpitit_trait_files(str(ctx.blackboard.get("horizontal_scope_text") or ""))
                if f not in changed_files_now and f not in lt_exempt_det
            ]
            if scope_mode_now == "lifetime"
            else []
        )
        scope_audit_required = bool(scope_mode_now) and (
            len(changed_files_now) <= 1
            or (
                scope_mode_now == "cross_binary"
                and not any(_is_shared_lib_path(cf) for cf in changed_files_now)
            )
            or (
                scope_mode_now == "lifetime"
                and bool(missing_suspect_now)
            )
        )
        dropped_unhandled_companions = [
            p for p in (ctx.blackboard.get("dropped_nav_companions") or [])
            if p not in changed_files_now
        ]
        if dropped_unhandled_companions:
            det_qa["dropped_nav_companions"] = dropped_unhandled_companions
        untouched_paired = [
            p for p in (det_qa.get("untouched_paired_siblings") or [])
            if p not in changed_files_now
        ]
        same_fn_siblings = [
            item for item in (det_qa.get("sibling_pattern_matches") or [])
            if item.get("same_enclosing_fn")
        ]
        has_snapshot_diff_smoke = any(
            isinstance(s, dict) and _classify_smoke_failure(s) == "snapshot_diff"
            for s in (det_qa.get("existing_test_smoke") or [])
        )
        has_build_or_nostd_risk = False
        root_dir_chk = getattr(ctx.state, "root", None)
        no_std_fn = getattr(_tools_helpers, "_manifest_declares_no_std", None)
        if root_dir_chk is not None:
            root_p_chk = Path(root_dir_chk).resolve()
            for sel_p in det_qa.get("selected") or ():
                cur_p = (root_p_chk / sel_p).parent
                while cur_p != root_p_chk.parent:
                    mf_p = cur_p / "Cargo.toml"
                    if mf_p.is_file():
                        if (mf_p.parent / "build.rs").is_file() or (callable(no_std_fn) and no_std_fn(mf_p)):
                            has_build_or_nostd_risk = True
                        break
                    cur_p = cur_p.parent
        diff_conflict_risks = list(det_qa.get("diff_conflict_risks") or [])
        dir_siblings = list(det_qa.get("sibling_dir_pattern_matches") or [])
        mod_test_import_gaps = list(det_qa.get("mod_test_import_gaps") or [])
        paired_methods = _detect_untouched_paired_methods(patch_now, ctx.state)
        if paired_methods:
            det_qa["untouched_paired_methods"] = paired_methods
        if (
            not ctx.blackboard.get("_det_qa_soft_nudge_done")
            and not det_qa.get("missing_contract_apis")
            and (rem is None or rem > ctx.budgets["verifier_reserve"] + 2)
        ):
            nudge_parts: list[str] = []
            if paired_methods:
                nudge_parts.append("Check paired sibling method(s) in the same file: " + "; ".join(paired_methods))
            if dir_siblings:
                nudge_parts.append(
                    "Check untouched sibling file(s) in the same module directory for matching error/edge branches: "
                    + "; ".join(f"{it['sibling']}:{it['line']} ({it['pattern']})" for it in dir_siblings[:3])
                )
            if diff_conflict_risks:
                nudge_parts.append(
                    "Minimize broad rewrite hunks to avoid patch conflicts (keep unrelated neighboring lines intact): "
                    + "; ".join(diff_conflict_risks)
                )
            if same_fn_siblings:
                nudge_parts.append(
                    "Check matching pattern(s) inside the same function: "
                    + "; ".join(
                        f"{it['path']}:{it['line']} ({it.get('enclosing_fn') or 'same fn'}: {str(it.get('pattern') or '')[:60]})"
                        for it in same_fn_siblings[:3]
                    )
                )
            if mod_test_import_gaps:
                nudge_parts.append(
                    "Add separate top-level `use` imports for newly added/qualified symbols so inline `#[cfg(test)] mod tests { use super::*; }` can resolve them: "
                    + "; ".join(mod_test_import_gaps[:3])
                )
            comment_doctest_shifts = list(det_qa.get("comment_doctest_shifts") or [])
            if comment_doctest_shifts:
                nudge_parts.append(
                    "Preserve original blank/doc line count above downstream doctests (avoid deleting unrelated blank lines above doctests): "
                    + "; ".join(comment_doctest_shifts[:2])
                )
            if nudge_parts:
                ctx.blackboard["_det_qa_soft_nudge_done"] = True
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
                    ctx.blackboard["_pending_det_qa_nudge"] = {
                        "patch_sha256": hashlib.sha256((patch_now or "").encode("utf-8", errors="replace")).hexdigest(),
                        "items": nudge_items,
                    }
                msg = "Deterministic QA review check (one-time): " + " | ".join(nudge_parts)
                ctx.last_qa_feedback = msg
                ctx.fix_session_history = (
                    _bound_slice_history(ctx.fix_session_history, max_messages=10)
                    if ctx.fix_session_history
                    else None
                )
                if ctx.trace:
                    ctx.trace.record("qa_gate", deterministic_ok=False, reason=msg, qa_round=ctx.qa_rounds)
                return _transition(
                    state_in, "deterministic_qa", "fixer", "det_qa_soft_nudge", msg,
                    update={"last_qa_feedback": msg, "det_qa": det_qa},
                )

        smoke_items = det_qa.get("existing_test_smoke") or []
        smoke_missing_pass = bool(smoke_items) and smoke_passed == 0
        has_macro_rules_edit = _patch_touches_macro_rules(patch_now, ctx.state)
        added_prod_lines = "\n".join(
            ln[1:] for ln in patch_now.splitlines()
            if ln.startswith("+") and not ln.startswith("+++") and not ln[1:].lstrip().startswith("//")
        ) if patch_now else ""
        removed_prod_lines = "\n".join(
            ln[1:] for ln in patch_now.splitlines()
            if ln.startswith("-") and not ln.startswith("---") and not ln[1:].lstrip().startswith("//")
        ) if patch_now else ""
        pub_decl_pat = r"(?m)^\s*pub(?:\s*\([^)]*\))?\s+(?:async\s+|unsafe\s+|const\s+)?(struct|enum|trait|fn|type|mod)\s+([A-Za-z_]\w*)\b"
        added_pub_decls = set(re.findall(pub_decl_pat, added_prod_lines))
        removed_pub_decls = set(re.findall(pub_decl_pat, removed_prod_lines))
        adds_public_api = bool(
            (ctx.issue_contract.get("signals") or {}).get("mentions_new_api")
            or ctx.issue_contract.get("new_api_candidates")
            or (added_pub_decls - removed_pub_decls)
        )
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
            for cf in changed_files_now:
                cur_pm = (root_pm / cf).parent
                while cur_pm != root_pm.parent:
                    mf_pm = cur_pm / "Cargo.toml"
                    if mf_pm.is_file():
                        if cur_pm.resolve() in pm_dirs:
                            touches_proc_macro_crate = True
                        else:
                            try:
                                if re.search(r"(?m)^\s*proc[-_]macro\s*=\s*true\b", mf_pm.read_text(encoding="utf-8", errors="replace")[:4000]):
                                    touches_proc_macro_crate = True
                            except OSError:
                                pass
                        break
                    cur_pm = cur_pm.parent
        unverified_proc_macro_producer = bool(
            has_proc_macro_crate
            and not touches_proc_macro_crate
            and (
                bool(re.search(r"#\[|\b(?:proc[-_ ]?macro|macro|attribute)\b", str(ctx.issue or ""), re.I))
                or any("-macros" in line or "_macros" in line for line in ws_summary_low.splitlines())
                or any("-macros" in p or "_macros" in p for p in pm_manifests)
            )
        )
        det_qa["proc_macro_crates"] = sorted(pm_manifests)
        det_qa["unverified_proc_macro_producer"] = unverified_proc_macro_producer
        clean_det_qa_bypass = (
            (
                det_qa.get("reproduction") == "paired_red_green"
                or det_qa.get("reproduction") == "not_applicable_documentation"
            )
            and det_qa.get("post_strip_status") in ("passed", "not_run")
            and not det_qa.get("passed_on_original")
            and not det_qa.get("missing_contract_apis")
            and not det_qa.get("existing_test_failures")
            and not det_qa.get("added_inline_tests")
            and not det_qa.get("modified_inline_tests")
            and not det_qa.get("untested_integration_targets")
            and not det_qa.get("untouched_referenced_files")
            and not has_plan_conflict_risk
            and not scope_audit_required
            and not dropped_unhandled_companions
            and not untouched_paired
            and not paired_methods
            and not has_macro_rules_edit
            and not unverified_proc_macro_producer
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
            _update_milestones_and_kpi(ctx, "deterministic_qa", det_qa=det_qa, ver_payload={"decision": "APPROVE"})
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
        if (
            missing_apis_det
            and ctx.qa_rounds < max(1, int(getattr(ctx, "max_qa_rounds", 2) or 2))
            and (rem is None or rem > ctx.budgets["verifier_reserve"] + 2)
        ):
            ctx.qa_rounds += 1
            msg = (
                "Deterministic QA found missing/unexported public API(s): "
                + ", ".join(missing_apis_det)
                + ". Implement and publicly export all of them in-place, run cargo_test, and call submit_for_qa."
            )
            ctx.last_qa_feedback = msg
            ctx.fix_session_history = (
                _bound_slice_history(ctx.fix_session_history, max_messages=10)
                if ctx.fix_session_history
                else None
            )
            if ctx.trace:
                ctx.trace.record("qa_gate", deterministic_ok=False, reason=msg, qa_round=ctx.qa_rounds)
            return _transition(
                state_in, "deterministic_qa", "fixer", "det_qa_missing_apis", msg,
                update={"last_qa_feedback": msg, "det_qa": det_qa},
            )

        return _transition(
            state_in, "deterministic_qa", "verifier", "audit", "Deterministic checks passed",
            update={"det_qa": det_qa},
        )

    def verifier_node(state_in: RepairGraphState) -> Command[Literal["fixer", "suggester", "navigator", "__end__"]]:
        det_qa = state_in.get("det_qa") or {}
        selected = det_qa["selected"]
        hygiene = det_qa["hygiene"]
        decision, ver_payload, _ver_outcome = _exec_verifier_step(ctx, det_qa)
        _update_milestones_and_kpi(ctx, "verifier", det_qa=det_qa, ver_payload=ver_payload)

        if decision == "APPROVE":
            ctx.blackboard["_qa_repair_pending"] = False
            ctx.blackboard.pop("_last_qa_payload", None)
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            return _transition(
                state_in, "verifier", END, "approve", ver_payload.get("summary", ""),
                update={"final_patch": ctx.state.patch},
            )

        ctx.blackboard["_qa_repair_pending"] = True
        ctx.blackboard["_last_qa_payload"] = dict(ver_payload)
        _reconcile_plan_with_qa_rejection(ctx.blackboard, ver_payload)
        _append_cognitive_entry(
            ctx,
            source="verifier",
            actual="; ".join(
                [str(x) for x in (ver_payload.get("missing_requirements") or [])]
                + [str(x) for x in (ver_payload.get("objections") or [])]
            ) or str(ver_payload.get("summary") or "REJECT"),
        )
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
                    "qa_repair_cycle",
                    outcome="bypassed",
                    reason="RUSTBENCH_QA_REPAIR_LOOP is disabled for the control arm.",
                    qa_round=ctx.qa_rounds + 1,
                    plan_consistency=ver_payload.get("plan_consistency", "not_checked"),
                    plan_conflicts=list(ver_payload.get("plan_conflicts") or []),
                    patch=_feature_meta(ctx.state.patch),
                )
            return _transition(
                state_in, "verifier", END, "qa_loop_disabled", "RUSTBENCH_QA_REPAIR_LOOP disabled",
                update={"final_patch": ctx.state.patch},
            )
        cur_sig = _repair_progress_signature(ctx.state)
        prev_qa_sig = ctx.blackboard.get("_last_qa_reject_sig")
        ctx.blackboard["_last_qa_reject_sig"] = cur_sig
        active_regs = set(ctx.state.get_regression_targets().keys()) if hasattr(ctx.state, "get_regression_targets") else set()
        compile_failed_regs = getattr(ctx.state, "_compile_failed_regressions", set()) or set()
        has_compile_failed_reg = any((str(k[0]), k[1]) in compile_failed_regs for k in active_regs)
        repro_only_stall = (
            ctx.qa_rounds >= 1
            and prev_qa_sig is not None
            and cur_sig == prev_qa_sig
            and (det_qa.get("reproduction") in ("unreproduced_original_passed", "unverified") or det_qa.get("passed_on_original"))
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
            _record_consistency_blocked(
                ctx.trace, ctx.blackboard, ctx.state.patch, ver_payload,
                reason="QA halted after unchanged patch on reproduction-only rejection.",
                attempt=ctx.qa_rounds + 1,
            )
            return _transition(
                state_in, "verifier", END, "qa_stall_stop", "Unchanged patch on reproduction-only QA rejection",
                update={"final_patch": ctx.state.patch},
            )
        escalate_qa, esc_reason = _should_escalate_qa_to_architect(
            det_qa,
            ctx.blackboard["qa_history"],
            ctx.qa_rounds,
            unchanged_patch=(prev_qa_sig is not None and cur_sig == prev_qa_sig),
        )
        root_for_scope = getattr(ctx.state, "root", None)
        planned_scope = {
            str(p).replace("\\", "/").lstrip("./")
            for p in (getattr(getattr(ctx, "unit_coordinator", None), "planned_scope", None) or ())
            if p
        }
        out_of_plan_reqs = _extract_out_of_plan_reqs(ver_payload, planned_scope, root_for_scope)
        if out_of_plan_reqs:
            merged_comp = list(ctx.blackboard.get("additive_companion_checklist") or [])
            for req_p in out_of_plan_reqs:
                if req_p not in merged_comp:
                    merged_comp.append(req_p)
            ctx.blackboard["additive_companion_checklist"] = merged_comp[:10]
            coord_obj = getattr(ctx, "unit_coordinator", None)
            if coord_obj is not None and isinstance(getattr(coord_obj, "planned_scope", None), set):
                coord_obj.planned_scope.update(out_of_plan_reqs)
            repair_feedback += (
                "\nAuthorized out-of-plan scope expansion (edit directly in Fixer without escalating): "
                + ", ".join(out_of_plan_reqs[:4])
            )
        scope_gap_esc = bool(out_of_plan_reqs) and cur_sig not in ctx.qa_escalation_sigs
        if not escalate_qa and scope_gap_esc:
            esc_reason = f"Verifier identified out-of-plan file(s) {out_of_plan_reqs[:4]} missing from RepairPlan; escalate to Suggester."
        repro_val = str(det_qa.get("reproduction") or "")
        if (
            escalate_qa
            and not scope_gap_esc
            and bool(det_qa.get("ok"))
            and not det_qa.get("passed_on_original")
            and not det_qa.get("existing_test_failures")
            and not det_qa.get("missing_contract_apis")
            and repro_val in ("unverified", "not_reproduced", "unreproduced_original_passed")
        ):
            escalate_qa = False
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
            and not out_of_plan_reqs
            and not bool(ctx.blackboard.get("_last_ver_probe_failed"))
        )
        unchanged_qa_patch = prev_qa_sig is not None and cur_sig == prev_qa_sig
        if (
            ctx.qa_rounds >= 1
            and det_qa_converge_clean
            and (unchanged_qa_patch or (ctx.qa_rounds >= 2 and escalate_qa))
        ):
            ctx.blackboard["_qa_repair_pending"] = False
            ctx.blackboard.pop("_last_qa_payload", None)
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            conv_reason = (
                "Verifier converged: production patch remained unchanged and cleanly verified across QA audit."
                if unchanged_qa_patch
                else f"Verifier converged after repeated speculative rejection ({esc_reason})."
            )
            if ctx.trace:
                ctx.trace.record("qa_convergence_approve", qa_round=ctx.qa_rounds + 1, reason=conv_reason)
            _update_milestones_and_kpi(ctx, "verifier", det_qa=det_qa, ver_payload={"decision": "APPROVE", "summary": conv_reason})
            return _transition(
                state_in, "verifier", END, "verifier_converged", conv_reason,
                update={"final_patch": ctx.state.patch},
            )
        if escalate_qa and cur_sig in ctx.qa_escalation_sigs:
            best_raw = ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True)
            best_clean = _clean_and_audit_fallback_patch(ctx.state, ctx.issue_contract, best_raw, trace=ctx.trace) if best_raw else ""
            ctx.state.patch = best_clean or hygiene["patch"] or ctx.state.build_patch(selected)
            _record_consistency_blocked(
                ctx.trace, ctx.blackboard, ctx.state.patch, ver_payload,
                reason=f"QA escalation halted after zero progress since previous escalation: {esc_reason}",
                attempt=ctx.qa_rounds + 1,
            )
            return _transition(
                state_in, "verifier", END, "qa_stall_stop", esc_reason,
                update={"final_patch": ctx.state.patch},
            )
        max_qa_esc = max(1, int(getattr(ctx, "max_qa_escalations", 1) or 1))
        if (
            escalate_qa
            and cur_sig not in ctx.qa_escalation_sigs
            and ctx.qa_escalations_used < max_qa_esc
            and (rem_after_qa is None or rem_after_qa > ctx.budgets["verifier_reserve"] + 2)
        ):
            _reconcile_plan_with_qa_rejection(ctx.blackboard, ver_payload)
            selected_set_qa = {p.as_posix() for p in selected}
            root_qa = getattr(ctx.state, "root", None)
            cited_untouched = [
                f.replace("\\", "/").lstrip("./")
                for f in re.findall(r"[A-Za-z0-9_./-]+\.rs\b", repair_feedback)
                if f.replace("\\", "/").lstrip("./") not in selected_set_qa
                and root_qa is not None
                and (Path(root_qa) / f.replace("\\", "/").lstrip("./")).is_file()
                and not _is_non_prod_path(f.replace("\\", "/").lstrip("./"))
            ]
            raw_qa_route = _classify_failure_route(
                f"{esc_reason}\n{repair_feedback}",
                ctx.state.stuck_status(),
                prefer_navigator_on_stall=bool(cited_untouched and not ctx.blackboard.get("repair_plan")),
            )
            if cited_untouched and int(ctx.blackboard.get("relocalize_count") or 0) == 0 and raw_qa_route != "navigator":
                loc_paths_qa = {
                    str(n.get("path") or "").replace("\\", "/").lstrip("./")
                    for ch in ((ctx.blackboard.get("localization") or {}).get("candidate_chains") or ())
                    for n in (ch.get("nodes") or ())
                    if isinstance(n, dict) and n.get("path")
                }
                if any(cf not in loc_paths_qa for cf in cited_untouched):
                    raw_qa_route = "navigator"
            failure_route, to_role = _resolve_escalation_target(ctx, raw_qa_route)
            prune_qa, _ = _should_prune_suggester_replan(ctx, max_replans=1) if to_role == "suggester" else (False, "")
            if not prune_qa:
                ctx.qa_escalations_used += 1
                ctx.qa_escalation_sigs.add(cur_sig)
                ctx.qa_rounds += 1
                _record_escalation(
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
                ctx.last_qa_feedback = repair_feedback
                ctx.fix_session_history = None
                if to_role == "navigator":
                    return _transition(
                        state_in,
                        "verifier",
                        "navigator",
                        "qa_escalate_relocalize",
                        esc_reason,
                        update={"relocalize_reason": f"{esc_reason}\n{repair_feedback[:400]}", "last_qa_feedback": repair_feedback},
                    )
                ctx.route = "planned"
                return _transition(
                    state_in,
                    "verifier",
                    "suggester",
                    "qa_escalate_replan",
                    esc_reason,
                    update={"route": "planned", "last_qa_feedback": repair_feedback},
                )
        max_qa_cfg = max(1, int(getattr(ctx, "max_qa_rounds", 2) or 2))
        effective_max_qa = max(max_qa_cfg, 3) if (rem_after_qa is None or rem_after_qa > 20) else 1
        if ctx.qa_rounds >= effective_max_qa or (rem_after_qa is not None and rem_after_qa <= 4):
            if not det_qa.get("ok") or det_qa.get("existing_test_failures") or det_qa.get("passed_on_original"):
                best_raw = ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True)
                best_clean = (
                    _clean_and_audit_fallback_patch(ctx.state, ctx.issue_contract, best_raw, trace=ctx.trace)
                    if best_raw else ""
                )
                ctx.state.patch = best_clean or hygiene["patch"] or ctx.state.build_patch(selected)
            else:
                ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            _record_consistency_blocked(
                ctx.trace, ctx.blackboard, ctx.state.patch, ver_payload,
                reason=(
                    "Verifier rejected the patch but no repair cycle remained "
                    f"(qa_rounds={ctx.qa_rounds}, remaining_calls={rem_after_qa})."
                ),
                attempt=ctx.qa_rounds + 1,
            )
            return _transition(
                state_in, "verifier", END, "qa_budget_end", "QA rounds or budget exhausted",
                update={"final_patch": ctx.state.patch},
            )

        ctx.qa_rounds += 1
        ctx.last_qa_feedback = repair_feedback
        if ctx.trace:
            ctx.trace.record(
                "qa_repair_cycle",
                outcome="scheduled",
                qa_round=ctx.qa_rounds,
                plan_consistency=ver_payload.get("plan_consistency", "not_checked"),
                plan_conflicts=list(ver_payload.get("plan_conflicts") or []),
                feedback=_feature_meta(repair_feedback),
            )
        ctx.fix_session_history = (
            _bound_slice_history(ctx.fix_session_history, max_messages=10)
            if ctx.fix_session_history
            else None
        )
        return _transition(
            state_in, "verifier", "fixer", "qa_reject_fix", ver_payload.get("summary", ""),
            update={"last_qa_feedback": repair_feedback},
        )

    def fallback_node(state_in: RepairGraphState) -> Command[Literal["__end__"]]:
        patch = _resolve_fallback_patch(ctx, error_message=state_in.get("error_message") or "Model API call limit reached")
        return _transition(
            state_in, "fallback", END, "fallback_submit", "Recovered fallback patch",
            update={"final_patch": patch},
        )

    builder = StateGraph(RepairGraphState)
    builder.add_node("navigator", navigator_node)
    builder.add_node("suggester", suggester_node)
    builder.add_node("fixer", fixer_node)
    builder.add_node("deterministic_qa", deterministic_qa_node)
    builder.add_node("verifier", verifier_node)
    builder.add_node("fallback", fallback_node)
    builder.add_edge(START, entry_node)
    compiled = builder.compile()

    initial_state: RepairGraphState = {
        "current_role": entry_node,
        "previous_role": "issue",
        "edge_relation": "start",
        "edge_reason": "",
        "route": ctx.route if skip_initial_navigator else "planned",
        "relocalize_reason": "",
        "last_qa_feedback": "",
        "fix_payload": None,
        "fix_outcome": "",
        "in_rescue_pass": False,
        "fix_prompt_breakdown": {},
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
            issue_contract=ctx.issue_contract, blackboard=ctx.blackboard,
        )
        if fallback:
            if trace:
                trace.record("auto_submit_after_error", error=str(exc), error_type=type(exc).__name__)
            return fallback
        raise
    finally:
        _emit_coordination_metrics(ctx)
