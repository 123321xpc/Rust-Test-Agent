"""Handoff Pydantic schemas, role tool wrappers, guarded LLM invocation, and scheduled Fixer loop."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import time
from pathlib import Path
from typing import Annotated, Any, Literal

from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from pydantic import BeforeValidator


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
_CFG = _common.ORCHESTRATION_CFG
_contracts = _load_locate_module("orchestration/contracts_and_routing.py")
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_cosil = _load_locate_module("orchestration/cosil.py")
_qa = _load_locate_module("orchestration/qa_checks.py")
_interceptors = _load_locate_module("orchestration/tool_interceptors.py")
_validators = _load_locate_module("orchestration/handoff_validators.py")
_repair_units = _load_locate_module("repair_units.py")
_repair_candidates = _load_locate_module("repair_candidates.py")
_rust_slicer = _load_locate_module("rust_slicer.py")
_tools_helpers = _load_locate_module("tools.py")
_resolve_llm_timeout = _load_locate_module("agent_trace.py").resolve_llm_timeout

_AutoEscalate = _common._AutoEscalate
_StageBudgetReached = _common._StageBudgetReached
_StageReserveReached = _common._StageReserveReached
_TRIVIAL_BACKTICKS = _common._TRIVIAL_BACKTICKS
_client_calls_made = _common.client_calls_made
_client_remaining_calls = _common.client_remaining_calls
_is_non_prod_path = _common.is_non_prod_path
_is_shared_lib_path = _common.is_shared_lib_path
_read_overlaps_cached = _common.read_overlaps_cached
_norm_locate_node = _common.norm_locate_node

_apply_task_kind_to_context = _contracts._apply_task_kind_to_context
_collect_horizontal_trait_scope = _contracts._collect_horizontal_trait_scope
_apply_nav_discard = _cosil._apply_nav_discard
_update_nav_frontier = _cosil._update_nav_frontier
_extract_trait_files_from_scope = _ctx._extract_trait_files_from_scope
_find_covering_read = _ctx._find_covering_read
_invalidate_cached_path = _ctx._invalidate_cached_path
_lifetime_counterevidence_files = _ctx._lifetime_counterevidence_files
_priority_paths_from_blackboard = _ctx._priority_paths_from_blackboard
_record_read_range = _ctx._record_read_range
_store_excerpt_with_priority = _ctx._store_excerpt_with_priority
_validate_and_align_chains = _ctx._validate_and_align_chains
_activity_inspected_paths = _qa._activity_inspected_paths
_documentation_only_patch = _qa._documentation_only_patch
_extract_selected_source_paths = _qa._extract_selected_source_paths
_normalize_api_symbol = _qa._normalize_api_symbol
_plan_conflict_explanation_has_issue_basis = _qa._plan_conflict_explanation_has_issue_basis
_is_env_dependency_blocker = _tools_helpers.is_env_dependency_blocker

RepairUnitSpec = _repair_units.RepairUnitSpec
RepairCandidate = _repair_candidates.RepairCandidate
ChainNode = _common.ChainNode
FaultChain = _common.FaultChain
EditStep = _common.EditStep
_coerce_json_list = _repair_candidates.coerce_json_list

_clone_tool_with_func = _interceptors.clone_tool_with_func
_attach_discard_arg_schema = _interceptors.attach_discard_arg_schema
_READ_ONLY_BROWSE_TOOLS = _interceptors.READ_ONLY_BROWSE_TOOLS
_PROGRESS_ACTION_TOOLS = _interceptors.PROGRESS_ACTION_TOOLS

_call_extract_selected = _common.call_extract_selected


def _call_run_role_agent(*args: Any, **kwargs: Any):
    return _call_hook("_run_role_agent", _run_role_agent, *args, **kwargs)


def _make_handoff_tools(
    role: str,
    state: Any,
    blackboard: dict[str, Any],
    activity: dict[str, Any],
    *,
    allow_escalate: bool = True,
):
    """Create role-specific structured handoff tools that populate the blackboard cleanly."""
    holder: dict[str, Any] = {"done": False, "payload": None}
    candidates = activity.get("candidate_policy")
    candidate_tools = _validators.build_suggester_candidate_tools(candidates) if role == "suggester" else []

    if role == "navigator":
        nav_svc = _validators.NavigatorHandoffService(state, blackboard, activity, holder)

        @tool
        def submit_localization_bundle(
            summary: str,
            candidate_chains: Annotated[list[FaultChain], BeforeValidator(_coerce_json_list)],
            requested_apis: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
            new_public_apis: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
            task_kind: Literal["code", "docs_only", "test_update"] = "code",
            needs_architecture_planning: bool = False,
            notes: str = "",
            unresolved_chain_ids: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
            ambiguity_reason: str = "",
        ) -> str:
            """Hand off localization findings to Architect or Fixer."""
            return nav_svc.submit_localization_bundle(
                summary=summary,
                candidate_chains=candidate_chains,
                requested_apis=requested_apis,
                new_public_apis=new_public_apis,
                task_kind=task_kind,
                needs_architecture_planning=needs_architecture_planning,
                notes=notes,
                unresolved_chain_ids=unresolved_chain_ids,
                ambiguity_reason=ambiguity_reason,
            )

        return [submit_localization_bundle], holder

    if role == "suggester":
        sug_svc = _validators.SuggesterHandoffService(state, blackboard, activity, holder, candidates)

        @tool
        def submit_repair_plan(
            selected_chain_id: str,
            arbitration_rationale: str,
            ordered_edits: Annotated[list[EditStep], BeforeValidator(_coerce_json_list)],
            rust_invariants: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
            api_checklist: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
            verification_targets: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
            forbidden_edits: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
            repair_units: Annotated[list[RepairUnitSpec] | None, BeforeValidator(_coerce_json_list)] = None,
            candidate_id: str = "",
        ) -> str:
            """Submit the Rust RepairPlan to the Fixer."""
            return sug_svc.submit_repair_plan(
                selected_chain_id=selected_chain_id,
                arbitration_rationale=arbitration_rationale,
                ordered_edits=ordered_edits,
                rust_invariants=rust_invariants,
                api_checklist=api_checklist,
                verification_targets=verification_targets,
                forbidden_edits=forbidden_edits,
                repair_units=repair_units,
                candidate_id=candidate_id,
            )

        @tool
        def request_relocalization(reason: str) -> str:
            """Request Navigator to re-explore if all candidate chains are irrelevant to the issue."""
            return sug_svc.request_relocalization(reason)

        return [submit_repair_plan, request_relocalization] + candidate_tools, holder

    if role == "fixer":
        coordinator = activity.get("unit_coordinator")
        fix_svc = _validators.FixerHandoffService(
            state, blackboard, activity, holder,
            allow_escalate=allow_escalate, coordinator=coordinator,
        )

        @tool
        def complete_repair_unit(summary: str) -> str:
            """Close the current dependency-closed unit for Coordinator's targeted Cargo verification."""
            return fix_svc.complete_repair_unit(summary)

        @tool
        def submit_for_qa(summary: str, probe_dispute: str = "") -> str:
            """Submit verified edits to QA; pass `probe_dispute` only if a prior Verifier assertion probe contradicted the issue contract or source types."""
            return fix_svc.submit_for_qa(summary, probe_dispute=probe_dispute)

        @tool
        def escalate_for_replan(reason: str) -> str:
            """Escalate back to Architect/Suggester when stuck on trait/lifetime/design errors or wrong localization."""
            return fix_svc.escalate_for_replan(reason)

        handoffs = [submit_for_qa]
        if coordinator and len(getattr(coordinator, "units", ()) or ()) > 1:
            handoffs.append(complete_repair_unit)
        if allow_escalate:
            handoffs.append(escalate_for_replan)
        return handoffs, holder

    if role == "verifier":
        ver_svc = _validators.VerifierHandoffService(state, blackboard, activity, holder)

        @tool
        def submit_qa_decision(
            decision: str,
            summary: str,
            missing_requirements: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
            objections: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
            plan_consistency: str = "not_checked",
            plan_conflicts: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
            explanation: str = "",
        ) -> str:
            """Finalize QA audit with 'APPROVE' or 'REJECT' (include `explanation` if `plan_consistency='conflict'`)."""
            return ver_svc.submit_qa_decision(
                decision=decision,
                summary=summary,
                missing_requirements=missing_requirements,
                objections=objections,
                plan_consistency=plan_consistency,
                plan_conflicts=plan_conflicts,
                explanation=explanation,
            )

        return [submit_qa_decision], holder

    return [], holder


def _wrap_tools_for_role(
    role: str,
    tools_by_name: dict[str, Any],
    allowed_names: list[str],
    handoff_tools: list[Any],
    holder: dict[str, Any],
    state: Any,
    client: Any,
    stage_start_calls: int,
    stage_cap: int | None,
    activity: dict[str, Any],
    auto_escalate_on_stuck: bool = False,
    blackboard: dict[str, Any] | None = None,
    cosil_enabled: bool | None = None,
    trace: Any = None,
):
    return _interceptors.wrap_tools_for_role(
        role=role,
        tools_by_name=tools_by_name,
        allowed_names=allowed_names,
        handoff_tools=handoff_tools,
        holder=holder,
        state=state,
        client=client,
        stage_start_calls=stage_start_calls,
        stage_cap=stage_cap,
        activity=activity,
        auto_escalate_on_stuck=auto_escalate_on_stuck,
        blackboard=blackboard,
        cosil_enabled=cosil_enabled,
        trace=trace,
    )


def _make_guarded_llm(
    chat_model_factory: Any,
    model: str,
    api_key: str,
    base_url: str | None,
    client: Any,
    compress_fn: Any,
    role: str,
    start_calls: int,
    stage_cap: int | None,
    reserve_floor: int,
    latest_msgs_ref: dict[str, Any] | None = None,
    handoff_holder: dict[str, Any] | None = None,
):
    llm = chat_model_factory(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=_CFG.llm_temperature,
        timeout=_resolve_llm_timeout(base_url, default_timeout=float(_CFG.llm_timeout_sec)),
        max_retries=_CFG.llm_max_retries,
        http_client=client,
    )
    if hasattr(llm, "bind_tools") and callable(getattr(llm, "bind_tools")):
        orig_bind = llm.bind_tools

        def _guarded_bind(*args, **kwargs):
            bound = orig_bind(*args, **kwargs)

            def _guard_and_compress(msgs):
                if latest_msgs_ref is not None:
                    latest_msgs_ref["msgs"] = msgs
                if role == "fixer" and handoff_holder and handoff_holder.get("done"):
                    raise _repair_units.UnitBoundary("Structured handoff reached")
                used = _client_calls_made(client) - start_calls
                if stage_cap is not None and used >= stage_cap:
                    raise _StageBudgetReached(role, used, stage_cap)
                rem = _client_remaining_calls(client)
                if reserve_floor > 0 and rem is not None and rem <= reserve_floor:
                    raise _StageReserveReached(role, rem, reserve_floor)
                return compress_fn(msgs)

            return RunnableLambda(_guard_and_compress) | bound

        try:
            object.__setattr__(llm, "bind_tools", _guarded_bind)
        except Exception:
            pass
    return llm


def _is_system_message(msg: Any) -> bool:
    return getattr(msg, "type", None) == "system" or (
        isinstance(msg, dict) and msg.get("role") == "system"
    )


def _strip_system_messages(msgs: Any) -> list[Any]:
    if not isinstance(msgs, list):
        return []
    return [m for m in msgs if not _is_system_message(m)]


def _bound_slice_history(msgs: Any, max_messages: int = 80, *, pin_first_user: bool = True) -> list[Any]:
    """Keep a pinned initial contract message plus a bounded, tool-call-aligned tail."""
    cleaned = _strip_system_messages(msgs)
    if not cleaned:
        return []
    first_type = getattr(cleaned[0], "type", None)
    first_role = cleaned[0].get("role") if isinstance(cleaned[0], dict) else None
    has_pinned = pin_first_user and ((first_type == "human") or (first_role == "user"))
    pinned = cleaned[0] if has_pinned else None
    tail = cleaned[1:] if has_pinned else cleaned
    keep_tail = max(1, max_messages - (1 if has_pinned else 0))
    if len(tail) > keep_tail:
        start = len(tail) - keep_tail
        while start < len(tail):
            m = tail[start]
            m_type = getattr(m, "type", None)
            m_role = m.get("role") if isinstance(m, dict) else None
            if m_type == "tool" or m_role == "tool":
                start += 1
                continue
            break
        tail = tail[start:]
    while tail:
        last = tail[-1]
        last_tcs = (last.get("tool_calls") if isinstance(last, dict) else getattr(last, "tool_calls", None)) or []
        last_type = getattr(last, "type", None)
        last_role = last.get("role") if isinstance(last, dict) else None
        if last_tcs and (last_type in ("ai", "assistant") or last_role == "assistant"):
            tail.pop()
            continue
        break
    folded: list[Any] = [pinned] if pinned is not None else []
    cutoff = max(0, len(tail) - 2)
    for idx, m in enumerate(tail):
        m_type = getattr(m, "type", None)
        m_role = m.get("role") if isinstance(m, dict) else None
        is_user = (m_type == "human") or (m_role == "user")
        content = getattr(m, "content", None) if not isinstance(m, dict) else m.get("content")
        if idx < cutoff and is_user and isinstance(content, str) and len(content) > 600:
            head = content.splitlines()[0][:140]
            summary = f"[earlier prompt omitted ({len(content)} chars): {head}]"
            folded.append({**m, "content": summary} if isinstance(m, dict) else {"role": "user", "content": summary})
            continue
        folded.append(m)
    return folded


def _is_cybersecurity_400_error(exc: BaseException) -> bool:
    """Return True when an API exception is an upstream 400 false-positive cybersecurity filter block."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    for _ in range(6):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        msg = str(cur).lower()
        if (
            "cybersecurity risk" in msg
            or "violating our usage policy" in msg
            or ("flagged" in msg and ("safety" in msg or "usage policy" in msg) and "400" in msg)
        ):
            return True
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return False


def _trim_messages_for_gateway_safety(msgs: Any, *, level: int = 0) -> list[Any]:
    """Shrink verbose code payloads across messages while preserving message count and tool_call_id pairing."""
    if not isinstance(msgs, list):
        return []
    tool_cap = 160 if level > 0 else 360
    text_cap = 260 if level > 0 else 520
    keep_tail = 1 if level > 0 else 2
    cutoff = max(0, len(msgs) - keep_tail)
    trimmed: list[Any] = []
    for idx, msg in enumerate(msgs):
        m_type = getattr(msg, "type", None)
        m_role = msg.get("role") if isinstance(msg, dict) else None
        is_tool = (m_type == "tool") or (m_role == "tool")
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
        cap = tool_cap if is_tool else text_cap
        if isinstance(content, str) and len(content) > cap and (is_tool or idx < cutoff):
            head = content[:cap].rsplit("\n", 1)[0] or content[:cap]
            new_content = f"{head}\n[truncated {len(content) - len(head)} chars after API gateway safety filter]"
            if hasattr(msg, "model_copy"):
                trimmed.append(msg.model_copy(update={"content": new_content}))
            elif isinstance(msg, dict):
                trimmed.append({**msg, "content": new_content})
            else:
                trimmed.append(msg)
            continue
        trimmed.append(msg)
    return trimmed


def _invoke_agent_with_gateway_retry(
    agent_obj: Any,
    messages: list[Any],
    config: dict[str, Any],
    *,
    latest_msgs_ref: dict[str, Any] | None = None,
    trace: Any = None,
    role: str = "",
    attempt: int = 1,
    max_safety_retries: int = _CFG.gateway_max_safety_retries,
) -> Any:
    """Invoke agent and retry with compacted payloads when the upstream gateway trips 400 cybersecurity false-positives."""
    cur_msgs = messages
    for retry_idx in range(max_safety_retries + 1):
        try:
            return agent_obj.invoke({"messages": cur_msgs}, config=config)
        except Exception as exc:
            if not _is_cybersecurity_400_error(exc) or retry_idx >= max_safety_retries:
                raise
            base_msgs = (latest_msgs_ref or {}).get("msgs") or cur_msgs
            cur_msgs = _trim_messages_for_gateway_safety(base_msgs, level=retry_idx)
            if trace:
                trace.record(
                    "api_gateway_safety_retry",
                    agent_role=role,
                    attempt=attempt,
                    retry=retry_idx + 1,
                    error=str(exc)[:240],
                )
            time.sleep(_CFG.gateway_retry_sleep_sec)


def _run_role_agent(
    role: str,
    system_prompt: str,
    user_prompt: str,
    role_tools: list[Any],
    holder: dict[str, Any],
    *,
    model: str,
    api_key: str,
    base_url: str | None,
    client: Any,
    trace: Any,
    compress_fn: Any,
    create_agent_fn: Any,
    chat_model_factory: Any,
    role_callback_cls: Any,
    stage_cap: int | None,
    reserve_floor: int = 0,
    attempt: int = 1,
    max_continuations: int = 2,
    continuation_fn: Any = None,
    handoff_only_tools: list[Any] | None = None,
    wrapup_prompt: str | None = None,
    wrapup_context_builder: Any = None,
    history: list[Any] | None = None,
    activity: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Execute one bounded sub-agent role with clean context, forced handoff wrap-up, and shared TraceHTTPClient."""
    start_calls = _client_calls_made(client)
    started_at = time.perf_counter()
    if isinstance(activity, dict):
        activity["in_wrapup"] = False
        if stage_cap is not None:
            activity["calls_remaining_in_stage"] = max(0, int(stage_cap))
    if trace:
        trace.record("stage_start", agent_role=role, attempt=attempt, stage_cap=stage_cap, calls_made_start=start_calls)

    latest_msgs_ref: dict[str, Any] = {"msgs": None}
    explore_cap = (stage_cap - 1) if (handoff_only_tools and stage_cap is not None and stage_cap >= 2) else stage_cap

    llm = _make_guarded_llm(
        chat_model_factory, model, api_key, base_url, client, compress_fn,
        role, start_calls, explore_cap, reserve_floor, latest_msgs_ref=latest_msgs_ref,
        handoff_holder=holder,
    )
    agent = create_agent_fn(model=llm, tools=role_tools, system_prompt=system_prompt)
    config: dict[str, Any] = {"recursion_limit": sys.maxsize}
    if trace:
        cb = role_callback_cls(trace, role=role, attempt=attempt) if role_callback_cls else trace
        config["callbacks"] = [cb]

    messages = (_strip_system_messages(compress_fn(history)) if history else []) + [{"role": "user", "content": user_prompt}]
    outcome = "completed"
    try:
        try:
            for step in range(max_continuations + 1):
                result = _invoke_agent_with_gateway_retry(
                    agent, messages, config,
                    latest_msgs_ref=latest_msgs_ref, trace=trace, role=role, attempt=attempt,
                )
                if isinstance(result, dict) and isinstance(result.get("messages"), list):
                    latest_msgs_ref["msgs"] = result["messages"]
                if holder.get("done"):
                    break
                if step >= max_continuations or not isinstance(result, dict) or not isinstance(result.get("messages"), list):
                    outcome = "no_handoff"
                    break
                cont_msg = continuation_fn(role, step) if continuation_fn else (
                    f"Complete your role ({role}) now by calling your structured handoff tool."
                )
                messages = _strip_system_messages(compress_fn(result["messages"])) + [{"role": "user", "content": cont_msg}]
        except _StageBudgetReached as exc:
            outcome = "stage_cap_reached"
            if trace:
                trace.record("stage_cap", agent_role=role, used=exc.used, cap=exc.cap)
        except _StageReserveReached as exc:
            outcome = "reserve_reached"
            if trace:
                trace.record("stage_reserve", agent_role=role, remaining=exc.remaining, reserve=exc.reserve)
        except _AutoEscalate as exc:
            outcome = "auto_escalate"
            holder["done"] = True
            holder["payload"] = {"action": "escalate", "reason": exc.reason, "detail": exc.detail}
        except _repair_units.UnitBoundary as exc:
            outcome = "unit_boundary"
            if not holder.get("done"):
                holder["payload"] = {"action": "unit_boundary", "reason": str(exc)}

        if (
            not holder.get("done")
            and handoff_only_tools
            and outcome in ("stage_cap_reached", "no_handoff")
        ):
            if isinstance(activity, dict):
                activity["in_wrapup"] = True
                activity["calls_remaining_in_stage"] = 0
            base_wrap_msg = wrapup_prompt or f"Exploration budget reached. Call your structured handoff tool for {role} IMMEDIATELY."
            for wrap_try in range(2):
                rem = _client_remaining_calls(client)
                if rem is not None and (rem <= reserve_floor or (wrap_try > 0 and rem <= reserve_floor + 1)):
                    break
                if wrap_try > 0 and trace:
                    trace.record("wrapup_retry", agent_role=role, attempt=attempt)
                base_msgs = latest_msgs_ref["msgs"] or messages
                wrap_start = _client_calls_made(client)
                wrap_llm = _make_guarded_llm(
                    chat_model_factory, model, api_key, base_url, client, compress_fn,
                    role, wrap_start, 1, reserve_floor, latest_msgs_ref=latest_msgs_ref,
                )
                wrap_agent = create_agent_fn(model=wrap_llm, tools=handoff_only_tools, system_prompt=system_prompt)
                msg_now = (
                    base_wrap_msg
                    if wrap_try == 0
                    else (
                        f"Your previous handoff tool call for {role} was rejected or did not invoke cleanly (see latest tool response above). "
                        "Call the handoff tool NOW with a valid structured decision (if APPROVE was blocked, switch to REJECT citing the blocked reason/files; keep strings concise)."
                    )
                )
                wrap_input = (
                    wrapup_context_builder(base_msgs, msg_now)
                    if callable(wrapup_context_builder)
                    else _strip_system_messages(compress_fn(base_msgs)) + [{"role": "user", "content": msg_now}]
                )
                try:
                    wrap_res = _invoke_agent_with_gateway_retry(
                        wrap_agent, wrap_input, config,
                        latest_msgs_ref=latest_msgs_ref, trace=trace, role=role, attempt=attempt,
                    )
                    if isinstance(wrap_res, dict) and isinstance(wrap_res.get("messages"), list):
                        latest_msgs_ref["msgs"] = wrap_res["messages"]
                except (_StageBudgetReached, _StageReserveReached):
                    pass
                except RuntimeError as exc:
                    if "Model API call limit reached" not in str(exc):
                        raise
                if holder.get("done"):
                    outcome = "completed"
                    break
    finally:
        if isinstance(activity, dict):
            activity["in_wrapup"] = False
        holder["history"] = _strip_system_messages(latest_msgs_ref["msgs"] or messages)
        if trace:
            trace.record(
                "stage_end",
                agent_role=role,
                attempt=attempt,
                outcome=outcome,
                calls_used=_client_calls_made(client) - start_calls,
                elapsed_seconds=round(time.perf_counter() - started_at, 3),
            )

    return holder.get("payload"), outcome


def _run_scheduled_fixer(
    system_prompt,
    user_prompt,
    role_tools,
    holder,
    *,
    coordinator,
    allow_escalate,
    activity: dict[str, Any] | None = None,
    **kwargs,
):
    """Continue the repair conversation across unit checks within one attempt budget."""
    client = kwargs["client"]
    start = _client_calls_made(client)
    total_cap = kwargs.pop("stage_cap")
    history = kwargs.pop("history", None)
    slices = idle_slices = no_handoff_slices = 0
    max_slices = min(total_cap, 12) if total_cap is not None else 12
    feedback = ""
    injected_digests: dict[str, str] = {}
    last_diff_digest = ""
    while True:
        used = max(_client_calls_made(client) - start, slices)
        if total_cap is not None and used >= total_cap:
            return None, "stage_cap_reached"
        unit = coordinator.select()
        if not unit and not coordinator.all_done():
            return {"action": "escalate", "reason": "No dependency-closed repair unit is ready"}, "unit_blocked"
        holder.update(done=False, payload=None)
        remaining_cap = total_cap - used if total_cap is not None else None
        slice_cap = remaining_cap
        current_ctx = ""
        if slices:
            paths = (unit["paths"] if unit else [p.as_posix() for p in coordinator.state.changed_paths()])
            file_blocks: list[str] = []
            for path in paths[:6]:
                p = coordinator.state.root / path
                if p.is_file():
                    raw_txt = p.read_text(encoding="utf-8", errors="replace")
                    dig = hashlib.sha256(raw_txt.encode("utf-8", errors="replace")).hexdigest()[:16]
                    if injected_digests.get(path) != dig:
                        injected_digests[path] = dig
                        file_blocks.append(f"\n{path}:\n{raw_txt[:1800]}\n")
            diff_scope = set(paths) | (unit.get("touched", set()) if unit else set())
            diff_paths = [p for p in coordinator.state.changed_paths() if p.as_posix() in diff_scope]
            diff = coordinator.state.build_patch(diff_paths) if diff_paths else "(No changes in this unit yet)"
            diff_dig = hashlib.sha256(diff.encode("utf-8", errors="replace")).hexdigest()[:16]
            diff_block = ""
            if diff_dig != last_diff_digest:
                last_diff_digest = diff_dig
                diff_block = "\nCurrent unit diff:\n" + diff[:3500]
            if file_blocks or diff_block:
                current_ctx = (
                    ("\nCURRENT modified source excerpts (unchanged files omitted):\n" + "".join(file_blocks)[:5000] if file_blocks else "")
                    + diff_block
                )
            else:
                current_ctx = "\n(Unit files and diff unchanged since previous slice.)"
        policy = getattr(coordinator, "candidate_policy", None)
        base_prompt = (
            f"Continue repair on unit '{unit['unit_id']}'.\n" if unit else "Continue final repair and verification.\n"
        ) if (slices >= 1 and history) else user_prompt
        prompt = base_prompt + coordinator.prompt() + (policy.prompt() if policy else "") + current_ctx + "\nCoordinator feedback:\n" + feedback
        revision_before = coordinator.state._revision
        done_before = sum(u["status"] in {"verified", "completed_unverified"} for u in coordinator.units)
        payload, outcome = _call_run_role_agent(
            "fixer", system_prompt, prompt, role_tools, holder, stage_cap=slice_cap, history=history, activity=activity, **kwargs,
        )
        raw_hist = holder.get("history") or history
        history = _bound_slice_history(raw_hist)
        if activity:
            truncated = len(history) < len(_strip_system_messages(raw_hist))
            if truncated:
                activity.pop("_session_read_ranges", None)
                activity.pop("_session_read_cache", None)
            elif isinstance(activity.get("_session_read_ranges"), list):
                activity["_session_read_ranges"] = [
                    e for e in activity["_session_read_ranges"]
                    if not (isinstance(e, tuple) and len(e) == 5 and e[4] == 0)
                ]
        slices += 1
        action = (payload or {}).get("action")
        no_handoff_slices = (no_handoff_slices + 1) if (outcome == "no_handoff" and not action) else 0
        if action == "qa" and (
            len(getattr(coordinator, "units", ()) or ()) <= 1
            or not coordinator.active
            or coordinator.all_done()
            or not callable(getattr(coordinator, "can_submit", None))
        ):
            return payload, outcome
        if policy:
            policy.repeated_test_failure()
        if action == "escalate" or outcome == "reserve_reached":
            if action == "escalate" and coordinator.active:
                act_u = coordinator._unit(coordinator.active)
                stuck_esc = coordinator.state.stuck_status()
                other_verified = any(u["status"] == "verified" for u in coordinator.units if u["unit_id"] != act_u["unit_id"])
                if act_u["status"] != "verified" and (act_u.get("refuted_by") or (other_verified and stuck_esc.get("last_check_errors"))):
                    coordinator.rollback({act_u["unit_id"]}, reason=(payload or {}).get("reason", "Escalated with unverified unit errors"))
            coordinator.state.reset_stuck_counters()
            return payload, outcome
        if len(getattr(coordinator, "units", ()) or ()) <= 1:
            return payload, outcome
        if coordinator.active:
            active = coordinator._unit(coordinator.active)
            changed = bool(coordinator.delta_paths(active))
            if changed or action in ("unit_complete", "qa"):
                ok, feedback = coordinator.verify(
                    complete=action in ("unit_complete", "qa"),
                    summary=(payload or {}).get("summary", ""),
                )
                if action == "qa" and ok and coordinator.all_done():
                    return payload, outcome
                if policy:
                    policy.repeated_test_failure()
                stuck = coordinator.state.stuck_status()
                if not ok and active.get("refuted_by") and allow_escalate:
                    reason = f"Repair unit '{active['unit_id']}' refuted ({active['refuted_by']}): {feedback[-1200:]}"
                    coordinator.rollback({active["unit_id"]}, reason=reason)
                    return {"action": "escalate", "reason": reason, "detail": stuck}, "unit_blocked"
                if not ok and action != "unit_complete" and allow_escalate and (stuck["compile_repeats"] >= 3 or stuck["test_repeats"] >= 3):
                    other_verified = any(u["status"] == "verified" for u in coordinator.units if u["unit_id"] != active["unit_id"])
                    if stuck["compile_repeats"] >= 3 and other_verified:
                        coordinator.rollback({active["unit_id"]}, reason="Repeated unit compilation failure")
                    return {"action": "escalate", "reason": "Repeated unit verification failure: " + feedback, "detail": stuck}, "unit_blocked"
            else:
                coordinator.steps = coordinator.unchecked_edits = 0
                feedback = "No edits since unit start. Implement current unit from supplied excerpts or escalate with a concrete blocker."
        else:
            feedback = "All units checked. Perform final existing-test verification and call submit_for_qa."
        progressed = (
            coordinator.state._revision != revision_before
            or sum(u["status"] in {"verified", "completed_unverified"} for u in coordinator.units) > done_before
        )
        idle_slices = 0 if progressed else idle_slices + 1
        if no_handoff_slices >= 2:
            reason = "Two consecutive Fixer slices ended without a structured handoff (`no_handoff`). " + feedback[-1200:]
            if allow_escalate:
                return {"action": "escalate", "reason": reason}, "unit_blocked"
            return None, "stage_cap_reached"
        if slices >= max_slices:
            reason = f"Fixer reached {slices} slices without completing QA handoff. " + feedback[-1200:]
            if allow_escalate:
                return {"action": "escalate", "reason": reason}, "unit_blocked"
            return None, "stage_cap_reached"
        if idle_slices >= 2:
            reason = "Two bounded Fixer slices without implementation/verification progress. " + feedback[-1800:]
            if allow_escalate:
                return {"action": "escalate", "reason": reason}, "unit_blocked"
            return None, "stage_cap_reached"
        rem = _client_remaining_calls(client)
        if rem is not None and rem <= kwargs.get("reserve_floor", 0):
            return None, "reserve_reached"


_hooks.register_layer(globals(), ["_make_handoff_tools", "_wrap_tools_for_role", "_run_role_agent", "_run_scheduled_fixer"])
