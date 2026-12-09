"""Middleware pipeline for wrapping role tools with dedup, CoSIL, coordinator, and watchdog policies."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import functools
import importlib.util
import inspect
import json
from pathlib import Path
import re
import sys
import threading
from typing import Any

from pydantic import Field


def _load_locate_module(rel_path: str) -> Any:
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[1] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)


_common = _load_locate_module("orchestration/common.py")
_CFG = _common.ORCHESTRATION_CFG
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_cosil = _load_locate_module("orchestration/cosil.py")
_repair_units = _load_locate_module("repair_units.py")
_tools_helpers = _load_locate_module("tools.py")

READ_ONLY_BROWSE_TOOLS = frozenset({
    "read_file", "read_lines", "search_code", "cargo_workspace",
    "rust_symbols", "inspect_rust_neighborhood", "rust_error_explain",
})
PROGRESS_ACTION_TOOLS = frozenset({
    "edit_file", "write_file", "revert_file",
    "checkpoint", "cargo_check", "cargo_test",
})

_GUARDRAIL_REJECTION_RULES = (
    ("rust_syntax", "Syntax guardrail error"),
    ("compression_placeholder", "history-compression omission placeholder"),
    ("comments_only_overwrite", "comments or blank lines only"),
    ("test_fixture_isolation", "test-fixture isolation"),
    ("cargo_lock_prohibited", "Modifying Cargo.lock is prohibited"),
)


def clone_tool_with_func(t_obj: Any, new_func: Any) -> Any:
    """Create a shallow copy of a LangChain StructuredTool with wrapped func without mutating shared tools."""
    if hasattr(t_obj, "model_copy"):
        return t_obj.model_copy(update={"func": new_func})
    cloned = copy.copy(t_obj)
    cloned.func = new_func
    return cloned


def attach_discard_arg_schema(t_obj: Any) -> Any:
    """Extend a cloned Navigator graph tool with CoSIL's optional `discard_node` parameter."""
    schema = getattr(t_obj, "args_schema", None)
    if schema is None or not hasattr(t_obj, "model_copy"):
        return t_obj
    try:
        from pydantic import create_model
        extended = create_model(
            f"{getattr(schema, '__name__', 'ToolArgs')}WithDiscard",
            __base__=schema,
            discard_node=(str, Field(default="", description="Optional node or path to prune from CoSIL search frontier.")),
        )
        return t_obj.model_copy(update={"args_schema": extended})
    except Exception:
        return t_obj


@dataclass(frozen=True)
class ToolWrapEnv:
    """Shared role configuration for building a middleware pipeline."""

    role: str
    holder: dict[str, Any]
    state: Any
    client: Any
    stage_start_calls: int
    stage_cap: int | None
    activity: dict[str, Any]
    auto_escalate_on_stuck: bool
    blackboard: dict[str, Any] | None
    cosil_flag: bool
    ckg_flag: bool
    trace: Any = None


@dataclass
class ToolInvocationState:
    """Per-call mutable execution context threaded through middleware stages."""

    tool_name: str
    orig_func: Any
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    coordinator: Any
    revision_before: Any
    arguments: dict[str, Any] = field(default_factory=dict)
    seq_now: int = 0
    cache_hit: bool = False
    cache_key: Any = None
    out: Any = None
    early_return: Any = None
    has_early_return: bool = False


class ToolMiddlewarePipeline:
    """Nine-stage policy pipeline wrapping each role tool call cleanly."""

    def __init__(self, env: ToolWrapEnv) -> None:
        self.env = env
        state_lock = getattr(env.state, "_lock", None)
        self._lock = state_lock if state_lock is not None else threading.RLock()

    def _has_workspace_changes(self) -> bool:
        state = self.env.state
        if hasattr(state, "changed_paths"):
            return bool(state.changed_paths())
        return bool(getattr(state, "originals", None))

    def _is_read_only_stalled(self) -> bool:
        activity = self.env.activity
        streak = activity.get("read_only_streak", 0)
        ro_turns = activity.get("read_only_turns", 0)
        return (streak >= 35 or (ro_turns >= 26 and streak >= 30)) and not self._has_workspace_changes()

    def execute(self, tool_name: str, orig_func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        call = ToolInvocationState(
            tool_name=tool_name,
            orig_func=orig_func,
            args=args,
            kwargs=dict(kwargs),
            coordinator=self.env.activity.get("unit_coordinator") if self.env.role == "fixer" else None,
            revision_before=getattr(self.env.state, "_revision", 0),
        )
        with self._lock:
            self._step_before_tool(call)
            if call.has_early_return:
                return call.early_return
            self._step_track_pre_invocation(call)
            self._step_dedup_and_cap_guards(call)
            if call.has_early_return:
                return call.early_return
            if call.cache_hit:
                self._record_coord_stat("tool_cache_hits", 1)
                self._record_trace(
                    "tool_cache_hit",
                    agent_role=self.env.role,
                    tool=call.tool_name,
                    revision=call.revision_before,
                )
        self._step_execute_underlying(call)
        with self._lock:
            self._step_record_coordinator_evidence(call)
            self._step_track_post_invocation(call)
            self._step_check_env_blocker(call)
            self._step_append_pacing_notices(call)
            self._step_enforce_auto_escalation(call)
        return call.out

    def _record_coord_stat(self, key: str, delta: int = 1) -> None:
        blackboard = self.env.blackboard
        if isinstance(blackboard, dict) and delta:
            stats = blackboard.setdefault("coord_stats", {})
            stats[key] = int(stats.get(key) or 0) + delta

    def _record_trace(self, event: str, **data: Any) -> None:
        trace = self.env.trace
        if trace is not None and hasattr(trace, "record"):
            trace.record(event, **data)

    def _step_before_tool(self, call: ToolInvocationState) -> None:
        env = self.env
        if call.coordinator:
            if env.holder.get("done"):
                raise _repair_units.UnitBoundary("Structured unit handoff already submitted")
            call.arguments = inspect.signature(call.orig_func).bind_partial(*call.args, **call.kwargs).arguments
            blocked = call.coordinator.before_tool(call.tool_name, call.arguments)
            if blocked:
                call.early_return = blocked
                call.has_early_return = True
                return
        if env.stage_cap is not None:
            rem_stage = max(0, env.stage_cap - (_common.client_calls_made(env.client) - env.stage_start_calls))
            env.activity["calls_remaining_in_stage"] = rem_stage

    def _step_track_pre_invocation(self, call: ToolInvocationState) -> None:
        env = self.env
        activity = env.activity
        blackboard = env.blackboard
        tname = call.tool_name
        if tname in ("read_lines", "read_file"):
            p = call.kwargs.get("path") or (call.args[0] if call.args else "")
            if p and p not in activity["files_read"]:
                activity["files_read"].append(str(p))
            if p and blackboard is not None and env.role in ("navigator", "suggester", "fixer", "verifier"):
                s_l = call.kwargs.get("start_line")
                e_l = call.kwargs.get("end_line")
                r_key = f"{p}:{s_l}-{e_l}" if (s_l is not None or e_l is not None) else str(p)
                cached_reads = blackboard.get("shared_read_excerpts") or {}
                stats = blackboard.setdefault("coord_stats", {})
                stats["downstream_reads"] = int(stats.get("downstream_reads", 0)) + 1
                if r_key in cached_reads or str(p) in cached_reads or _common.read_overlaps_cached(cached_reads, str(p), s_l, e_l):
                    stats["duplicate_reads"] = int(stats.get("duplicate_reads", 0)) + 1
        elif tname in ("inspect_rust_neighborhood", "rust_symbols"):
            if env.role == "navigator" and env.cosil_flag:
                discard_val = call.kwargs.pop("discard_node", "")
                if discard_val:
                    before_cnt = len(activity.get("pruned_nodes") or ())
                    _cosil._apply_nav_discard(activity, blackboard, str(discard_val))
                    after_cnt = len(activity.get("pruned_nodes") or ())
                    newly_pruned = after_cnt > before_cnt
                    if newly_pruned:
                        self._record_coord_stat("cosil_discards", 1)
                    if str(discard_val).strip():
                        self._record_trace(
                            "cosil_discard",
                            agent_role=env.role,
                            tool=tname,
                            target=str(discard_val).strip(),
                            newly_pruned=newly_pruned,
                            pruned_count=after_cnt,
                        )
            else:
                call.kwargs.pop("discard_node", None)
            if tname == "inspect_rust_neighborhood":
                tgt = call.kwargs.get("target") or (call.args[0] if call.args else "")
                if tgt and tgt not in activity["symbols_queried"]:
                    activity["symbols_queried"].append(str(tgt))
            elif env.role == "navigator":
                sym = call.kwargs.get("name") or (call.args[0] if call.args else "")
                if sym and sym not in activity["symbols_queried"]:
                    activity["symbols_queried"].append(str(sym))

    def _file_rev(self, rel_path: str) -> Any:
        state = self.env.state
        if hasattr(state, "file_revision"):
            return state.file_revision(rel_path)
        return getattr(state, "_revision", 0)

    def _step_dedup_and_cap_guards(self, call: ToolInvocationState) -> None:
        env = self.env
        activity = env.activity
        tname = call.tool_name
        if (
            env.role == "fixer"
            and not env.auto_escalate_on_stuck
            and tname in READ_ONLY_BROWSE_TOOLS
            and self._is_read_only_stalled()
        ):
            call.early_return = (
                "Error: Read-only exploration cap reached without any workspace edit. "
                "Stop browsing and call edit_file/write_file or submit_for_qa now."
            )
            call.has_early_return = True
            return
        session_cache = activity.setdefault("_session_read_cache", {})
        seq_now = activity.get("_session_tool_seq", 0) + 1
        activity["_session_tool_seq"] = seq_now
        call.seq_now = seq_now

        hist_cfg = _common._config_mod.DEFAULT_CONFIG.history
        compaction_window = max(6, int(hist_cfg.keep_recent_steps) - 2)
        if tname in ("read_lines", "read_file", "cargo_workspace", "inspect_rust_neighborhood"):
            cache_rev = call.revision_before
            if tname in ("read_lines", "read_file"):
                raw_target = str(call.kwargs.get("path") or (call.args[0] if call.args else ""))
                cache_rev = self._file_rev(raw_target)
            call.cache_key = (
                cache_rev,
                tname,
                json.dumps({"args": call.args, "kwargs": call.kwargs}, sort_keys=True, default=str),
            )
            prev_entry = session_cache.get(call.cache_key)
            max_age = compaction_window if tname in ("read_lines", "read_file") else 6
            if prev_entry is not None and (seq_now - prev_entry[0]) <= max_age:
                call.cache_hit = True
                call.out = (
                    f"[Duplicate call skipped — identical {tname} output from {seq_now - prev_entry[0]} "
                    f"step(s) ago at revision {cache_rev} is already in your recent messages.]"
                )

        if not call.cache_hit and tname in ("read_lines", "read_file"):
            req_path = _common.norm_locate_node(str(call.kwargs.get("path") or (call.args[0] if call.args else "")))
            req_start = call.kwargs.get("start_line")
            req_end = call.kwargs.get("end_line")
            req_ranges = call.kwargs.get("ranges")
            file_rev = self._file_rev(req_path)

            def _is_active_read(covered_entry: tuple[int, int | None, int, int] | None) -> bool:
                if covered_entry is None:
                    return False
                prev_seq = covered_entry[3]
                return prev_seq == 0 or (seq_now - prev_seq) < compaction_window

            if req_path and isinstance(req_ranges, list) and req_ranges:
                parsed_ranges = []
                for item in req_ranges[:8]:
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        try:
                            parsed_ranges.append((int(item[0]), int(item[1]) if item[1] is not None else None))
                        except (TypeError, ValueError):
                            parsed_ranges = []
                            break
                if parsed_ranges:
                    cover_hits = [
                        _ctx._find_covering_read(activity.get("_session_read_ranges"), req_path, s, e, file_rev)
                        for s, e in parsed_ranges
                    ]
                    if all(_is_active_read(c) for c in cover_hits):
                        call.cache_hit = True
                        call.out = (
                            f"[Duplicate call skipped — all requested ranges {parsed_ranges} of {req_path} "
                            f"are already in your context at revision {file_rev}.]"
                        )
            elif req_path:
                covered = _ctx._find_covering_read(
                    activity.get("_session_read_ranges"), req_path, req_start, req_end, file_rev
                )
                if _is_active_read(covered):
                    prev_start, prev_end, prev_rev, prev_seq = covered
                    call.cache_hit = True
                    if prev_seq == 0:
                        call.out = (
                            f"[Duplicate call skipped — {req_path} range "
                            f"[{req_start if req_start is not None else 1}, {req_end if req_end is not None else 'end'}] "
                            f"is already provided verbatim as [{prev_start}, {prev_end}] at revision {prev_rev} "
                            "in your Targeted Source Excerpts above. Edit or reason directly from those lines instead of re-reading.]"
                        )
                    else:
                        call.out = (
                            f"[Duplicate call skipped — {req_path} range "
                            f"[{req_start if req_start is not None else 1}, {req_end if req_end is not None else 'end'}] "
                            f"was already read {seq_now - prev_seq} step(s) ago as "
                            f"[{prev_start}, {prev_end}] at revision {prev_rev}. "
                            "Use the content already in your context instead of re-reading it.]"
                        )

        if env.role == "verifier" and tname == "verifier_probe":
            probe_hist = activity.get("probe_results") or []
            if len(probe_hist) >= _CFG.verifier_probe_hard_cap:
                call.early_return = json.dumps({
                    "status": "skipped",
                    "error": f"Verifier probe cap ({_CFG.verifier_probe_hard_cap}) reached for this QA round; call submit_qa_decision now using gathered evidence.",
                })
                call.has_early_return = True
                return
            req_probe_type = str(call.kwargs.get("probe_type") or (call.args[0] if call.args else "")).strip().lower()
            compile_defects = sum(
                1 for p in probe_hist
                if isinstance(p, dict)
                and p.get("probe_type") == "assertion"
                and (p.get("probe_compile_defect") or p.get("differential_quadrant") == "probe_compile_defect")
            )
            if req_probe_type == "assertion" and compile_defects >= 2:
                circuit_obj = {
                    "probe_type": "assertion",
                    "status": "circuit_open",
                    "probe_compile_defect": True,
                    "differential_quadrant": "probe_compile_defect",
                    "note": (
                        "Assertion probe circuit breaker tripped after 2 compile/visibility failures; "
                        "do not reject solely on an uncompilable probe. Audit via existing_test or static contract and call submit_qa_decision."
                    ),
                }
                activity.setdefault("probe_results", []).append(circuit_obj)
                call.early_return = json.dumps(circuit_obj, ensure_ascii=False)
                call.has_early_return = True
                return

    def _step_execute_underlying(self, call: ToolInvocationState) -> None:
        if call.cache_hit:
            return
        env = self.env
        state = env.state
        prev_role = getattr(state, "_active_role", None) if state is not None else None
        if state is not None:
            state._active_role = env.role
        try:
            out = call.orig_func(*call.args, **call.kwargs)
        finally:
            if state is not None:
                state._active_role = prev_role

        if call.tool_name in ("edit_file", "write_file") and isinstance(out, str) and out.startswith(("Error writing ", "Error editing ")):
            for kind, needle in _GUARDRAIL_REJECTION_RULES:
                if needle in out:
                    self._record_coord_stat("guardrail_rejections", 1)
                    self._record_trace(
                        "tool_guardrail_rejected",
                        agent_role=env.role,
                        tool=call.tool_name,
                        kind=kind,
                        path=str(call.kwargs.get("path") or (call.args[0] if call.args else "")),
                    )
                    break
        if call.cache_key is not None and isinstance(out, str) and not out.startswith("Error") and '"error"' not in out[:60]:
            env.activity.setdefault("_session_read_cache", {})[call.cache_key] = (call.seq_now, True)
        call.out = out

    def _step_record_coordinator_evidence(self, call: ToolInvocationState) -> None:
        if not call.coordinator:
            return
        evidence_id = call.coordinator.observe(call.tool_name, call.arguments, call.out, call.revision_before)
        if evidence_id and isinstance(call.out, str):
            if call.tool_name in ("cargo_check", "cargo_test"):
                result = json.loads(call.out)
                result["candidate_evidence_id"] = evidence_id
                call.out = json.dumps(result, ensure_ascii=False)
            else:
                call.out += f"\n[Coordinator execution evidence: {evidence_id}, revision={self.env.state._revision}]"

    def _step_track_post_invocation(self, call: ToolInvocationState) -> None:
        out = call.out
        if not isinstance(out, str):
            return
        env = self.env
        activity = env.activity
        blackboard = env.blackboard
        state = env.state
        tname = call.tool_name

        if tname in ("read_lines", "read_file"):
            p = str(call.kwargs.get("path") or (call.args[0] if call.args else ""))
            req_ranges = call.kwargs.get("ranges")
            if not call.cache_hit and p and not out.startswith("Error"):
                if tname == "read_file" and hasattr(state, "_lock"):
                    with state._lock:
                        state._read_only_calls += 1
                file_rev = self._file_rev(p)
                if isinstance(req_ranges, list) and req_ranges:
                    for item in req_ranges[:8]:
                        if isinstance(item, (list, tuple)) and len(item) == 2:
                            _ctx._record_read_range(activity, p, item[0], item[1], file_rev, call.seq_now)
                elif tname == "read_file" and call.kwargs.get("start_line") is None and call.kwargs.get("end_line") is None and "displaying lines 1-120 and " in out:
                    _ctx._record_read_range(activity, p, 1, 120, file_rev, call.seq_now)
                else:
                    _ctx._record_read_range(
                        activity, p, call.kwargs.get("start_line"), call.kwargs.get("end_line"),
                        file_rev, call.seq_now,
                    )
            is_file_read = bool(
                not call.cache_hit
                and p
                and not out.startswith(("Error", "[Duplicate call skipped"))
                and out != "(empty directory)"
                and (
                    "1: " in out[:40]
                    or "[File: " in out[:20]
                    or (":" in out[:12] and "\n" in out)
                    or (getattr(state, "root", None) is not None and (Path(state.root) / p).is_file())
                )
            )
            if is_file_read and not call.cache_hit and not p.startswith("tests/") and "/tests/" not in p:
                activity.setdefault("_genuine_ro_files", set()).add(p)
                keep_shared = True
                nav_hint = ""
                if env.role == "navigator":
                    graph_provider = getattr(state, "ckg", None) if env.ckg_flag else None
                    keep_shared, nav_hint = _cosil.observe_navigation_tool(
                        tname, call.args, call.kwargs, out,
                        activity=activity, blackboard=blackboard, state=state,
                        cache_hit=call.cache_hit, graph_provider=graph_provider, cosil_enabled=env.cosil_flag,
                    )
                if keep_shared:
                    s_l = call.kwargs.get("start_line")
                    e_l = call.kwargs.get("end_line")
                    if isinstance(req_ranges, list) and req_ranges and isinstance(req_ranges[0], (list, tuple)) and len(req_ranges[0]) == 2:
                        key = f"{p}:{req_ranges[0][0]}-{req_ranges[-1][1]}"
                    elif s_l is not None or e_l is not None:
                        key = f"{p}:{s_l}-{e_l}"
                    else:
                        key = p
                    _ctx._store_excerpt_with_priority(
                        activity["read_excerpts"],
                        key,
                        out[:4800],
                        limit=10,
                        priority_paths=_ctx._priority_paths_from_blackboard(blackboard),
                    )
                if nav_hint:
                    call.out = out + nav_hint
        elif tname in ("rust_symbols", "search_code") and env.role == "navigator":
            if not call.cache_hit and not out.startswith("Error"):
                graph_provider = getattr(state, "ckg", None) if env.ckg_flag else None
                _, nav_hint = _cosil.observe_navigation_tool(
                    tname, call.args, call.kwargs, out,
                    activity=activity, blackboard=blackboard, state=state,
                    cache_hit=call.cache_hit, graph_provider=graph_provider, cosil_enabled=env.cosil_flag,
                )
                if nav_hint:
                    call.out = out + nav_hint
        elif tname == "inspect_rust_neighborhood":
            tgt = str(call.kwargs.get("target") or (call.args[0] if call.args else ""))
            if not call.cache_hit and tgt and '"error"' not in out[:60]:
                rs_cand = tgt.split(":", 1)[0].strip() if ".rs:" in tgt else tgt.strip()
                if rs_cand.endswith(".rs") and rs_cand not in activity["files_inspected"]:
                    activity["files_inspected"].append(rs_cand)
                keep_shared = True
                nav_hint = ""
                if env.role == "navigator":
                    graph_provider = getattr(state, "ckg", None) if env.ckg_flag else None
                    keep_shared, nav_hint = _cosil.observe_navigation_tool(
                        tname, call.args, call.kwargs, out,
                        activity=activity, blackboard=blackboard, state=state,
                        cache_hit=call.cache_hit, graph_provider=graph_provider, cosil_enabled=env.cosil_flag,
                    )
                if keep_shared:
                    note_txt = ""
                    if out.lstrip().startswith("{"):
                        try:
                            parsed_nb = json.loads(out)
                            if isinstance(parsed_nb, dict):
                                nb_mod = _load_locate_module("ckg/neighborhood_queries.py")
                                note_txt = nb_mod.summarize_ckg_note(parsed_nb, max_chars=900)
                        except Exception:
                            note_txt = ""
                    activity["ckg_notes"][tgt] = note_txt or out[:900]
                if nav_hint:
                    call.out = out + nav_hint
        elif tname in ("edit_file", "write_file", "revert_file"):
            raw_path = str(call.kwargs.get("path") or (call.args[0] if call.args else ""))
            mutated_paths = _repair_units.RepairUnitCoordinator._mutation_paths({
                "path": raw_path,
                "edits": call.kwargs.get("edits"),
            })
            if not mutated_paths and raw_path:
                mutated_paths = [raw_path]
            for mp in mutated_paths:
                if blackboard is not None:
                    _ctx._invalidate_cached_path(blackboard, activity, mp)
                _ctx._invalidate_session_read_state(activity, mp)
        elif env.role == "verifier" and tname == "verifier_probe" and out.lstrip().startswith("{"):
            probe_obj = None
            try:
                parsed_obj = json.loads(out)
                if isinstance(parsed_obj, dict):
                    probe_obj = parsed_obj
                    activity.setdefault("probe_results", []).append(probe_obj)
            except Exception:
                pass
            probe_hist = activity.get("probe_results") or []
            if (
                isinstance(probe_obj, dict)
                and probe_obj.get("probe_type") == "assertion"
                and (probe_obj.get("probe_compile_defect") or probe_obj.get("differential_quadrant") == "probe_compile_defect")
            ):
                compile_defects = sum(
                    1 for p in probe_hist
                    if isinstance(p, dict)
                    and p.get("probe_type") == "assertion"
                    and (p.get("probe_compile_defect") or p.get("differential_quadrant") == "probe_compile_defect")
                )
                if compile_defects >= 2:
                    call.out = out + (
                        "\n[Probe circuit breaker tripped (2/2 compile failures): stop writing external assertion probes; "
                        "audit via existing_test or static contract and do NOT reject solely on probe compile defects.]"
                    )
                else:
                    call.out = out + (
                        "\n[Probe self-fault notice (1/2 compile failures): fix imports/types once if testing a public API, "
                        "or fall back to existing_test/static contract audit; a 2nd compile failure trips the circuit breaker.]"
                    )
            elif len(probe_hist) >= _CFG.verifier_probe_warn_at:
                call.out = out + (
                    "\n[Verifier pacing notice: 4+ verifier_probe runs completed; consolidate any remaining "
                    "assertions into at most 1 final probe or call submit_qa_decision now.]"
                )

    def _step_check_env_blocker(self, call: ToolInvocationState) -> None:
        out = call.out
        if not (isinstance(out, str) and call.tool_name in ("cargo_check", "cargo_test", "edit_file", "write_file", "verifier_probe") and _tools_helpers.is_env_dependency_blocker(out)):
            return
        env = self.env
        hits = env.activity.get("env_blocker_hits", 0) + 1
        env.activity["env_blocker_hits"] = hits
        if env.blackboard is not None:
            env.blackboard["environment_blocker"] = True
        if hits >= 2:
            call.out = out + (
                "\n[Environment Blocker Hint: Offline Cargo registry lacks this dependency version and Cargo.lock is read-only. "
                "Do not keep toggling unavailable versions; revert unavailable Cargo.toml bumps and check Cargo.lock for an already-locked crate/version or code-level fix.]"
            )
        if env.auto_escalate_on_stuck and hits >= 3:
            raise _common._AutoEscalate(
                "Repeated offline Cargo dependency/lockfile environment blocker (>=3 attempts)",
                {"env_blocker_hits": hits, "last_output": call.out[-400:]},
            )

    def _step_append_pacing_notices(self, call: ToolInvocationState) -> None:
        out = call.out
        if not isinstance(out, str):
            return
        env = self.env
        activity = env.activity
        state = env.state
        tname = call.tool_name

        if env.role == "navigator":
            call.out = out
            return

        if env.role != "fixer":
            return

        if tname in READ_ONLY_BROWSE_TOOLS:
            activity["read_only_streak"] = activity.get("read_only_streak", 0) + 1
            cur_api_call = _common.client_calls_made(env.client)
            if cur_api_call > 0:
                if activity.get("_last_read_only_api_call") != cur_api_call:
                    activity["_last_read_only_api_call"] = cur_api_call
                    activity["read_only_turns"] = activity.get("read_only_turns", 0) + 1
            else:
                activity["read_only_turns"] = (activity["read_only_streak"] + 1) // 2
        elif tname in PROGRESS_ACTION_TOOLS:
            activity["read_only_streak"] = 0
            activity["read_only_turns"] = 0
            activity["_last_read_only_api_call"] = None

        if tname in ("edit_file", "write_file") and not out.startswith("Error"):
            if not call.coordinator:
                if tname == "edit_file" and call.kwargs.get("check") and "[cargo_check (" in out:
                    activity["edits_since_check"] = 0
                else:
                    activity["edits_since_check"] = activity.get("edits_since_check", 0) + 1
                if activity["edits_since_check"] >= 4:
                    out += (
                        "\n[Pacing notice: 4+ source edits made without running a check or test. "
                        "Pass edit_file(..., check=True) or run cargo_test now to catch compiler/test errors early.]"
                    )
        elif tname in ("cargo_check", "cargo_test"):
            if not call.coordinator:
                activity["edits_since_check"] = 0

        streak = activity.get("read_only_streak", 0)
        ro_turns = activity.get("read_only_turns", 0)
        blackboard = env.blackboard or {}
        no_plan = not blackboard.get("repair_plan")
        direct_initial = bool(
            blackboard.get("_direct_fixer_entry")
            and no_plan
            and not blackboard.get("escalations")
            and not blackboard.get("qa_history")
        )
        warn_turns = 10 if direct_initial else (7 if no_plan else 6)
        warn_streak = 24 if direct_initial else 18
        if tname in READ_ONLY_BROWSE_TOOLS:
            if ro_turns >= 14 or streak >= 28:
                out += (
                    f"\n[ACTION REQUIRED: {ro_turns} consecutive read-only turns ({streak} browse calls) with no edits or Cargo checks. "
                    "Stop exploring and immediately apply a concrete edit via edit_file(..., check=True) or run cargo_test.]"
                )
            elif ro_turns >= warn_turns or streak >= warn_streak:
                out += (
                    f"\n[Pacing warning: {ro_turns} consecutive read-only turn(s) ({streak} browse calls) without edits or Cargo checks. "
                    "Apply a concrete edit (with check=True), run cargo_test, or submit now.]"
                )
        call.out = out

    def _step_enforce_auto_escalation(self, call: ToolInvocationState) -> None:
        env = self.env
        if not env.auto_escalate_on_stuck:
            return
        state = env.state
        tname = call.tool_name
        if env.role == "fixer" and tname in READ_ONLY_BROWSE_TOOLS and self._is_read_only_stalled():
            ro_turns = env.activity.get("read_only_turns", 0)
            streak = env.activity.get("read_only_streak", 0)
            raise _common._AutoEscalate(
                f"Fixer stalled read-only ({ro_turns} turns, {streak} browse calls) with no workspace edits",
                {"read_only_turns": ro_turns, "read_only_streak": streak},
            )

        if tname in ("cargo_check", "cargo_test") or (
            tname == "edit_file" and call.kwargs.get("check") and isinstance(call.out, str) and "[cargo_check (" in call.out
        ):
            stuck = state.stuck_status()
            if stuck.get("compile_repeats", 0) >= 3 or stuck.get("test_repeats", 0) >= 3:
                raise _common._AutoEscalate(
                    f"Repeated identical {'compiler' if stuck.get('compile_repeats', 0) >= 3 else 'test'} failure (>=3 revisions)",
                    stuck,
                )
            if stuck.get("oscillation_hits", 0) >= 2:
                raise _common._AutoEscalate(
                    f"Watchdog detected repeated A<->B patch oscillation ({stuck['oscillation_hits']} cycles)",
                    stuck,
                )
            if stuck.get("compile_divergence_streak", 0) >= 3:
                raise _common._AutoEscalate(
                    f"Watchdog detected compiler error divergence across {stuck['compile_divergence_streak'] + 1} consecutive revisions",
                    stuck,
                )


def wrap_tools_for_role(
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
) -> list[Any]:
    """Bind role-allowed tools with the 9-stage interception middleware pipeline."""
    activity.setdefault("read_excerpts", {})
    activity.setdefault("ckg_notes", {})
    activity.setdefault("files_inspected", [])
    if cosil_enabled is not None:
        cosil_flag = bool(cosil_enabled)
    elif isinstance(blackboard, dict) and "cosil_enabled" in blackboard:
        cosil_flag = bool(blackboard["cosil_enabled"])
    else:
        cosil_flag = bool(activity.get("cosil_enabled", True))
    ckg_flag = True if not isinstance(blackboard, dict) else bool(blackboard.get("ckg_enabled", True))

    env = ToolWrapEnv(
        role=role,
        holder=holder,
        state=state,
        client=client,
        stage_start_calls=stage_start_calls,
        stage_cap=stage_cap,
        activity=activity,
        auto_escalate_on_stuck=auto_escalate_on_stuck,
        blackboard=blackboard,
        cosil_flag=cosil_flag,
        ckg_flag=ckg_flag,
        trace=trace,
    )
    pipeline = ToolMiddlewarePipeline(env)
    selected: list[Any] = []
    for name in allowed_names:
        t_obj = tools_by_name.get(name)
        if t_obj is None:
            continue
        orig_func = t_obj.func

        @functools.wraps(orig_func)
        def _wrapped(*args, __fn=orig_func, __tname=name, **kwargs):
            return pipeline.execute(__tname, __fn, args, kwargs)

        cloned = clone_tool_with_func(t_obj, _wrapped)
        if role == "navigator" and name in ("inspect_rust_neighborhood", "rust_symbols") and cosil_flag:
            cloned = attach_discard_arg_schema(cloned)
        selected.append(cloned)

    selected.extend(handoff_tools)
    return selected
