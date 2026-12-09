"""LangGraph state graph orchestration facade and dynamic transition runner."""

from __future__ import annotations

import importlib.util
import operator
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command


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
_common = _load_locate_module("orchestration/common.py")
_contracts = _load_locate_module("orchestration/contracts_and_routing.py")
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_cosil = _load_locate_module("orchestration/cosil.py")
_qa = _load_locate_module("orchestration/qa_checks.py")
_role = _load_locate_module("orchestration/role_tools_and_llm.py")
_pt = _load_locate_module("orchestration/prompts_and_telemetry.py")
_entry = _load_locate_module("orchestration/entry_routing.py")
_nav_node = _load_locate_module("orchestration/nodes/navigator_node.py")
_sug_node = _load_locate_module("orchestration/nodes/suggester_node.py")
_fix_node = _load_locate_module("orchestration/nodes/fixer_node.py")
_det_qa_node = _load_locate_module("orchestration/nodes/det_qa_node.py")
_ver_node = _load_locate_module("orchestration/nodes/verifier_node.py")
_fb_node = _load_locate_module("orchestration/nodes/fallback_node.py")
_repair_units = _load_locate_module("repair_units.py")
_repair_candidates = _load_locate_module("repair_candidates.py")
_rust_slicer = _load_locate_module("rust_slicer.py")
_tools_helpers = _load_locate_module("tools.py")
_is_env_dependency_blocker = _tools_helpers.is_env_dependency_blocker

# Re-export symbols accessed directly on ma._graph or wrapped by multi_agent.py
_StageBudgetReached = _common._StageBudgetReached
_StageReserveReached = _common._StageReserveReached
_AutoEscalate = _common._AutoEscalate
_TRIVIAL_BACKTICKS = _common._TRIVIAL_BACKTICKS
_read_overlaps_cached = _common.read_overlaps_cached
extract_issue_contract = _contracts.extract_issue_contract
_infer_fallback_task_kind = _contracts._infer_fallback_task_kind
_apply_task_kind_to_context = _contracts._apply_task_kind_to_context
allocate_stage_budgets = _contracts.allocate_stage_budgets
_client_calls_made = _common.client_calls_made
_client_remaining_calls = _common.client_remaining_calls
_is_non_prod_path = _common.is_non_prod_path
_is_shared_lib_path = _common.is_shared_lib_path
_localization_signature = _contracts._localization_signature
_extract_trait_name = _contracts._extract_trait_name
_localization_impact_inputs = _contracts._localization_impact_inputs
_collect_horizontal_trait_scope = _contracts._collect_horizontal_trait_scope
_filter_core_implementation_files = _contracts._filter_core_implementation_files
route_after_navigation = _contracts.route_after_navigation

_build_snippet_context = _ctx._build_snippet_context
_format_reduced_tests_block = _ctx._format_reduced_tests_block
_priority_paths_from_blackboard = _ctx._priority_paths_from_blackboard
_preload_consumer_excerpts = _ctx._preload_consumer_excerpts
_collect_same_dir_sibling_summary = _ctx._collect_same_dir_sibling_summary
_build_shared_context = _ctx._build_shared_context
_compact_handoff_text = _ctx._compact_handoff_text
build_handoff_card = _ctx.build_handoff_card
_classify_failure_route = _ctx._classify_failure_route
_extract_trait_files_from_scope = _ctx._extract_trait_files_from_scope
_lifetime_counterevidence_files = _ctx._lifetime_counterevidence_files
_resolve_escalation_target = _ctx._resolve_escalation_target
_store_excerpt_with_priority = _ctx._store_excerpt_with_priority
_merge_activity_into_blackboard = _ctx._merge_activity_into_blackboard
_norm_locate_node = _common.norm_locate_node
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

_relaxed_source_patch = _qa._relaxed_source_patch
_normalize_api_symbol = _qa._normalize_api_symbol
_check_missing_contract_apis = _qa._check_missing_contract_apis
_detect_same_file_sibling_patterns = _qa._detect_same_file_sibling_patterns
_patch_touches_macro_rules = _qa._patch_touches_macro_rules
_detect_added_inline_tests = _qa._detect_added_inline_tests
_detect_modified_inline_tests = _qa._detect_modified_inline_tests
_patch_file_changes = _qa._patch_file_changes
_patch_hunks = _qa._patch_hunks
_is_documentation_path = _qa._is_documentation_path
_is_preexisting_test_path = _qa._is_preexisting_test_path
_rust_line_is_non_substantive = _qa._rust_line_is_non_substantive
_issue_allows_test_or_doc_changes = _qa._issue_allows_test_or_doc_changes
_detect_non_substantive_patch = _qa._detect_non_substantive_patch
_documentation_only_patch = _qa._documentation_only_patch
_detect_preexisting_test_conflicts = _qa._detect_preexisting_test_conflicts
_classify_smoke_failure = _qa._classify_smoke_failure
_smoke_gate_report = _qa._smoke_gate_report
_activity_inspected_paths = _qa._activity_inspected_paths
_cites_inline_test_line = _qa._cites_inline_test_line
_submission_gate_report = _qa._submission_gate_report
_plan_conflict_explanation_has_issue_basis = _qa._plan_conflict_explanation_has_issue_basis
_synthesize_ordered_edits_from_chains = _qa._synthesize_ordered_edits_from_chains
_restore_inline_test_regions = _qa._restore_inline_test_regions
_strip_inline_test_edits_for_fallback = _qa._strip_inline_test_edits_for_fallback
_clean_and_audit_fallback_patch = _qa._clean_and_audit_fallback_patch
_find_untested_integration_targets = _qa._find_untested_integration_targets
_find_related_existing_tests = _qa._find_related_existing_tests
_current_revision_has_code_regression = _qa._current_revision_has_code_regression
_try_degraded_patch_fallback = _qa._try_degraded_patch_fallback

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
_fixer_budget_hint = _pt._fixer_budget_hint
_repair_progress_signature = _pt._repair_progress_signature
_VERIFIER_TOOLS = _pt._VERIFIER_TOOLS
_changed_lines_by_file = _pt._changed_lines_by_file
_build_impact_prompt_block = _pt._build_impact_prompt_block
_build_verifier_prompt = _pt._build_verifier_prompt
_QA_STOPWORDS = _pt._QA_STOPWORDS
_qa_concern_tokens = _pt._qa_concern_tokens
_should_escalate_qa_to_architect = _pt._should_escalate_qa_to_architect

_NAV_ALLOWED = _entry.NAV_ALLOWED
_SUG_ALLOWED = _entry.SUG_ALLOWED
_FIX_ALLOWED = _entry.FIX_ALLOWED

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


_can_cross_role_bounce = _entry._can_cross_role_bounce
_active_ckg = _entry._active_ckg
_count_prod_rs_files = _entry._count_prod_rs_files
_extract_preferred_crates = _entry._extract_preferred_crates
_build_workspace_summary = _entry._build_workspace_summary
_init_orchestration_ctx = _entry._init_orchestration_ctx
_is_confident_bm25_hit = _entry._is_confident_bm25_hit
_build_initial_retrieval_block = _entry._build_initial_retrieval_block
_select_initial_entry_node = _entry._select_initial_entry_node
_init_direct_fixer_state = _entry._init_direct_fixer_state
_reset_det_qa_round_counters = _fix_node._reset_det_qa_round_counters

_exec_navigator_initial = _nav_node._exec_navigator_initial
_exec_navigator_relocalize = _nav_node._exec_navigator_relocalize
_exec_suggester_step = _sug_node._exec_suggester_step
_exec_fixer_step = _fix_node._exec_fixer_step
_record_escalation = _fix_node._record_escalation
_exec_det_qa_step = _det_qa_node._exec_det_qa_step
_handle_low_budget_det_qa_bypass = _det_qa_node._handle_low_budget_det_qa_bypass
_exec_verifier_step = _ver_node._exec_verifier_step
_extract_out_of_plan_reqs = _ver_node._extract_out_of_plan_reqs
_resolve_fallback_patch = _fb_node._resolve_fallback_patch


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
    ablation: Any = None,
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
        ablation=ablation,
        defer_issue_snapshot=True,
    )
    entry_node = "navigator"
    if getattr(ctx, "topology_mode", "adaptive") == "single":
        entry_node = _entry._init_single_fixer_state(ctx)
    elif getattr(ctx, "topology_mode", "adaptive") != "fixed" and skip_initial_navigator:
        entry_node = _init_direct_fixer_state(ctx)
    if ctx.trace:
        _pt._record_handoff_snapshot(
            ctx.trace,
            stage="issue_contract",
            from_role="issue",
            to_role=entry_node,
            attempt=1,
            features=_pt._build_issue_contract_features(issue, ctx.issue_contract),
            extra={
                "budgets": ctx.budgets,
                "topology": "graph",
                "topology_mode": ctx.topology_mode,
                "skip_initial_navigator": skip_initial_navigator,
            },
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
        cstats = ctx.blackboard.setdefault("coord_stats", {})
        cstats["total_transitions"] = int(cstats.get("total_transitions", 0)) + 1
        if from_role in ("fixer", "verifier") and to_role not in (END, "fallback"):
            try:
                sig_now = _repair_progress_signature(ctx.state)
                if last_progress_sig[0] is not None and sig_now == last_progress_sig[0]:
                    cstats["zero_delta_handoffs"] = int(cstats.get("zero_delta_handoffs", 0)) + 1
                last_progress_sig[0] = sig_now
            except Exception as exc:
                _common.record_internal_warning(ctx.trace, "graph.progress_signature", exc, blackboard=ctx.blackboard)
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
        return _nav_node.run_navigator_node(ctx, _transition, state_in)

    def suggester_node(state_in: RepairGraphState) -> Command[Literal["fixer", "navigator", "fallback"]]:
        return _sug_node.run_suggester_node(ctx, _transition, state_in)

    def fixer_node(state_in: RepairGraphState) -> Command[Literal["deterministic_qa", "suggester", "navigator", "fixer", "fallback"]]:
        return _fix_node.run_fixer_node(ctx, _transition, state_in)

    def deterministic_qa_node(
        state_in: RepairGraphState,
    ) -> Command[Literal["verifier", "fixer", "suggester", "navigator", "fallback", "__end__"]]:
        return _det_qa_node.run_deterministic_qa_node(ctx, _transition, state_in, END)

    def verifier_node(state_in: RepairGraphState) -> Command[Literal["fixer", "suggester", "navigator", "__end__"]]:
        return _ver_node.run_verifier_node(ctx, _transition, state_in, END)

    def fallback_node(state_in: RepairGraphState) -> Command[Literal["__end__"]]:
        return _fb_node.run_fallback_node(ctx, _transition, state_in, END)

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
        "route": ctx.route if (skip_initial_navigator or getattr(ctx, "topology_mode", "adaptive") == "single") else "planned",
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


_hooks.register_layer(
    globals(),
    [
        "_build_nav_wrapup_context",
        "_extract_selected_source_paths",
        "_make_handoff_tools",
        "_run_role_agent",
        "_run_scheduled_fixer",
        "run_deterministic_qa_checks",
        "_exec_navigator_initial",
        "_exec_navigator_relocalize",
        "_exec_suggester_step",
        "_exec_fixer_step",
        "_record_escalation",
        "_exec_det_qa_step",
        "_handle_low_budget_det_qa_bypass",
        "_exec_verifier_step",
        "_extract_out_of_plan_reqs",
        "_resolve_fallback_patch",
    ],
)
