"""Telemetry handoff snapshots, QA feedback formatting, and Fixer/Verifier prompt builders."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import Any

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
_is_non_prod_path = _contracts._is_non_prod_path
_localization_impact_inputs = _contracts._localization_impact_inputs
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_format_reduced_tests_block = _ctx._format_reduced_tests_block
_qa = _load_locate_module("orchestration/qa_checks.py")
_documentation_only_patch = _qa._documentation_only_patch
_extract_selected_source_paths = _qa._extract_selected_source_paths
_role = _load_locate_module("orchestration/role_tools_and_llm.py")
_collect_regression_test_contents = _role._collect_regression_test_contents
_rust_impact = _load_locate_module("rust_impact.py")
_tools_helpers = _load_locate_module("tools.py")
_macro_invocation_callers = _tools_helpers._macro_invocation_callers
_is_env_dependency_blocker = _tools_helpers.is_env_dependency_blocker


def _call_extract_selected(state: Any) -> list[Path]:
    return _call_hook("_extract_selected_source_paths", _extract_selected_source_paths, state)


def _feature_sha256(value: Any) -> tuple[bool, str | None, int]:
    if value is None:
        return False, None, 0
    if isinstance(value, str):
        present = bool(value.strip())
        raw = value
    elif isinstance(value, bool):
        present = True
        raw = "true" if value else "false"
    elif isinstance(value, (int, float)):
        present = True
        raw = str(value)
    else:
        present = bool(value)
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16] if present else None
    return present, digest, len(raw)


def _feature_meta(
    value: Any,
    *,
    consumers: list[str] | None = None,
    prompt_char_len: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    present, digest, char_len = _feature_sha256(value)
    meta: dict[str, Any] = {
        "present": present,
        "sha256": digest,
        "char_len": char_len,
    }
    if isinstance(value, (list, dict)):
        meta["count"] = len(value)
    if consumers is not None:
        meta["consumers"] = list(consumers)
    if prompt_char_len is not None:
        meta["prompt_char_len"] = int(prompt_char_len)
    if extra:
        meta.update(extra)
    return meta


def _record_handoff_snapshot(
    trace: Any,
    *,
    stage: str,
    from_role: str,
    to_role: str,
    attempt: int,
    features: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    if not trace:
        return
    payload: dict[str, Any] = {
        "stage": stage,
        "from_role": from_role,
        "to_role": to_role,
        "attempt": int(attempt),
        "features": features,
    }
    if extra:
        payload.update(extra)
    trace.record("handoff_feature_snapshot", **payload)


def _build_issue_contract_features(issue: str, issue_contract: dict[str, Any]) -> dict[str, Any]:
    req_syms = list(issue_contract.get("requested_symbols") or [])
    ref_files = list(issue_contract.get("referenced_files") or [])
    return {
        "issue_text": _feature_meta(issue or "", consumers=["navigator", "suggester", "fixer", "verifier"], prompt_char_len=len(issue or "")),
        "requested_symbols": _feature_meta(req_syms, consumers=["navigator", "suggester", "fixer", "verifier"], extra={"items": req_syms[:20]}),
        "referenced_files": _feature_meta(ref_files, consumers=["navigator", "suggester", "fixer", "verifier"], extra={"items": ref_files[:10]}),
    }


def _build_localization_features(
    blackboard: dict[str, Any],
    state: Any,
    *,
    repro_contents: str = "",
) -> dict[str, Any]:
    loc = blackboard.get("localization") or {}
    chains = list(loc.get("candidate_chains") or [])
    distinct_files: list[str] = []
    root_candidates: list[dict[str, str]] = []
    node_count = 0
    for ch in chains:
        for node in ch.get("nodes") or []:
            node_count += 1
            p = str(node.get("path") or "")
            if p and p not in distinct_files:
                distinct_files.append(p)
            nrole = str(node.get("role") or "").strip().lower()
            if nrole in ("root_candidate", "modify"):
                root_candidates.append({"path": p, "symbol": str(node.get("symbol") or ""), "vis": str(node.get("vis") or "unknown")})
    repro_meta = loc.get("repro_meta") or {}
    repro_targets = list(repro_meta.get("targets") or [])
    shared_reads = blackboard.get("shared_read_excerpts") or {}
    shared_ckg = blackboard.get("shared_ckg_notes") or {}
    downstream = list(blackboard.get("downstream_dependents") or [])
    req_apis = list(loc.get("requested_apis") or [])
    repro_status = str(loc.get("reproduction_status") or "not_reproduced")
    return {
        "localization_summary": _feature_meta(loc.get("summary") or "", consumers=["suggester", "fixer"]),
        "candidate_chains": _feature_meta(
            chains,
            consumers=["router", "suggester", "fixer"],
            extra={
                "chain_count": len(chains),
                "node_count": node_count,
                "distinct_files": distinct_files[:15],
                "root_candidates": root_candidates[:10],
                "ckg_suggested_count": len(loc.get("ckg_suggested_chains") or []),
            },
        ),
        "requested_apis": _feature_meta(req_apis, consumers=["suggester", "fixer"], extra={"items": req_apis[:20]}),
        "needs_architecture_planning": _feature_meta(
            bool(loc.get("needs_architecture_planning")),
            consumers=["router"],
            extra={"value": bool(loc.get("needs_architecture_planning"))},
        ),
        "reproduction_status": _feature_meta(
            repro_status,
            consumers=["router", "suggester", "fixer"],
            extra={
                "status": repro_status,
                "target_count": len(repro_targets),
                "red_verified_count": sum(1 for t in repro_targets if t.get("red_verified")),
                "clean_red_count": sum(1 for t in repro_targets if t.get("clean_red")),
                "in_module_count": sum(1 for t in repro_targets if t.get("is_in_module")),
            },
        ),
        "repro_test_contents": _feature_meta(repro_contents, consumers=["suggester", "fixer", "verifier"]),
        "shared_read_excerpts": _feature_meta(
            shared_reads,
            consumers=["suggester", "fixer"],
            extra={"keys": list(shared_reads.keys())[:14]},
        ),
        "shared_ckg_notes": _feature_meta(
            shared_ckg,
            consumers=["suggester", "fixer"],
            extra={"targets": list(shared_ckg.keys())[:8]},
        ),
        "downstream_dependents": _feature_meta(downstream, consumers=["fixer", "verifier"], extra={"items": downstream[:15]}),
        "navigator_notes": _feature_meta(loc.get("notes") or "", consumers=["suggester", "fixer"]),
        "env_blocker": _feature_meta(
            bool(blackboard.get("environment_blocker", False)),
            consumers=["router", "suggester", "fixer"],
            extra={"value": bool(blackboard.get("environment_blocker", False))},
        ),
    }


def _build_repair_plan_features(plan: dict[str, Any] | None, escalations: list[dict[str, Any]]) -> dict[str, Any]:
    plan = plan or {}
    edits = list(plan.get("ordered_edits") or [])
    invariants = list(plan.get("rust_invariants") or [])
    api_checklist = list(plan.get("api_checklist") or [])
    ver_targets = list(plan.get("verification_targets") or [])
    forbidden = list(plan.get("forbidden_edits") or [])
    return {
        "selected_chain_id": _feature_meta(plan.get("selected_chain_id") or "", consumers=["fixer"], extra={"value": plan.get("selected_chain_id") or ""}),
        "arbitration_rationale": _feature_meta(plan.get("arbitration_rationale") or "", consumers=["fixer"]),
        "ordered_edits": _feature_meta(
            edits,
            consumers=["fixer"],
            extra={
                "files": [str(e.get("file") or "") for e in edits[:10]],
                "symbols": [str(e.get("symbol") or "") for e in edits[:10]],
                "actions": [str(e.get("action") or "") for e in edits[:10]],
            },
        ),
        "rust_invariants": _feature_meta(invariants, consumers=["fixer"]),
        "api_checklist": _feature_meta(api_checklist, consumers=["fixer"], extra={"items": api_checklist[:15]}),
        "verification_targets": _feature_meta(ver_targets, consumers=["fixer"], extra={"items": ver_targets[:15]}),
        "forbidden_edits": _feature_meta(forbidden, consumers=["fixer"]),
        "escalation_history": _feature_meta(escalations, consumers=["suggester", "fixer"]),
    }


def _build_fixer_handoff_features(
    state: Any,
    blackboard: dict[str, Any],
    *,
    det_qa: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        selected = _call_extract_selected(state) if hasattr(state, "changed_paths") else []
    except Exception:
        selected = []
    selected_strs = [p.as_posix() for p in selected]
    stuck = state.stuck_status() if hasattr(state, "stuck_status") else {}
    verified_flag = bool(state.verified()) if hasattr(state, "verified") else False
    repro_clean_flag = bool(state.reproduced_cleanly()) if hasattr(state, "reproduced_cleanly") else False
    missing_steps = state.missing_verification_steps() if hasattr(state, "missing_verification_steps") else ""
    passed_regs = sorted(f"{k[0].as_posix()}::{k[1]}" for k in (getattr(state, "_passed_regressions", set()) or set()))
    exec_targets = list(getattr(state, "_executed_test_targets", []) or [])
    err_codes = [
        e.get("code")
        for e in (stuck.get("last_check_errors") or [])
        if isinstance(e, dict) and e.get("code")
    ]
    failed_tests = list((stuck.get("last_test_failure") or {}).get("failed_tests") or [])
    patch_bytes = 0
    if det_qa and isinstance(det_qa.get("hygiene"), dict):
        patch_bytes = len((det_qa["hygiene"].get("patch") or "").encode("utf-8"))

    features: dict[str, Any] = {
        "changed_files": _feature_meta(
            selected_strs,
            consumers=["qa", "verifier"],
            extra={"paths": selected_strs[:20], "patch_bytes": patch_bytes},
        ),
        "regression_verification": _feature_meta(
            {
                "verified": verified_flag,
                "reproduced_cleanly": repro_clean_flag,
                "passed_regressions": passed_regs,
                "executed_targets_count": len(exec_targets),
                "missing": missing_steps,
            },
            consumers=["qa", "verifier"],
            extra={
                "verified": verified_flag,
                "reproduced_cleanly": repro_clean_flag,
                "passed_count": len(passed_regs),
                "executed_targets_count": len(exec_targets),
            },
        ),
        "stuck_status": _feature_meta(
            stuck,
            consumers=["router", "suggester"],
            extra={
                "compile_repeats": int(stuck.get("compile_repeats", 0) or 0),
                "test_repeats": int(stuck.get("test_repeats", 0) or 0),
                "error_codes": err_codes[:5],
                "failed_tests": failed_tests[:5],
            },
        ),
        "env_blocker": _feature_meta(
            bool(blackboard.get("environment_blocker", False)),
            consumers=["router", "suggester"],
            extra={"value": bool(blackboard.get("environment_blocker", False))},
        ),
    }

    if det_qa is not None:
        hygiene = det_qa.get("hygiene") or {}
        det_summary = {
            "ok": bool(det_qa.get("ok")),
            "reason": str(det_qa.get("reason") or "")[:240],
            "missing_contract_apis": list(det_qa.get("missing_contract_apis") or [])[:10],
            "added_inline_tests_count": len(det_qa.get("added_inline_tests") or []),
            "modified_inline_tests_count": len(det_qa.get("modified_inline_tests") or []),
            "doctest_shifts": list(hygiene.get("doctest_shifts") or [])[:8],
            "doctest_status": str(det_qa.get("doctest_status") or "not_run")[:120],
            "existing_test_failures_count": len(det_qa.get("existing_test_failures") or []),
            "untouched_referenced_files": list(det_qa.get("untouched_referenced_files") or [])[:8],
            "static_manifest_tests": list(det_qa.get("static_manifest_tests") or [])[:6],
            "untested_integration_targets_count": len(det_qa.get("untested_integration_targets") or []),
            "added_dbg_lines_count": len(hygiene.get("added_dbg_lines") or []),
            "scratch_files_count": len(hygiene.get("scratch_files") or []),
        }
        features["deterministic_qa"] = _feature_meta(det_summary, consumers=["verifier", "fixer"], extra=det_summary)
    return features


def _build_verifier_handoff_features(ver_payload: dict[str, Any] | None) -> dict[str, Any]:
    ver_payload = ver_payload or {}
    missing = list(ver_payload.get("missing_requirements") or [])
    objections = list(ver_payload.get("objections") or [])
    conflicts = list(ver_payload.get("plan_conflicts") or [])
    return {
        "qa_summary": _feature_meta(ver_payload.get("summary") or "", consumers=["fixer", "submission"]),
        "missing_requirements": _feature_meta(missing, consumers=["fixer"], extra={"items": missing[:10]}),
        "objections": _feature_meta(objections, consumers=["fixer"], extra={"items": [str(x)[:160] for x in objections[:8]]}),
        "plan_consistency": _feature_meta(ver_payload.get("plan_consistency") or "not_checked", consumers=["fixer", "submission"],
                                          extra={"value": ver_payload.get("plan_consistency") or "not_checked"}),
        "plan_conflicts": _feature_meta(conflicts, consumers=["fixer"], extra={"items": conflicts[:10]}),
    }


def _record_plan_consistency_audit(trace: Any, blackboard: dict[str, Any], patch: str,
                                   payload: dict[str, Any] | None, *, attempt: int, outcome: str) -> None:
    if not trace:
        return
    payload = payload or {}
    trace.record(
        "plan_consistency_audit", attempt=attempt, outcome=outcome,
        status=payload.get("plan_consistency") or "not_checked",
        conflicts=list(payload.get("plan_conflicts") or []),
        plan=_feature_meta(blackboard.get("repair_plan")), patch=_feature_meta(patch),
    )


def _format_qa_repair_feedback(payload: dict[str, Any] | None, *, round_number: int) -> str:
    """Turn a Verifier rejection into an explicit, actionable Fixer checklist."""
    payload = payload or {}
    objections = [str(item) for item in (payload.get("objections") or [])]
    missing = [str(item) for item in (payload.get("missing_requirements") or [])]
    conflicts = [str(item) for item in (payload.get("plan_conflicts") or [])]
    lines = [
        f"Verifier rejected the candidate patch on QA round {round_number}.",
        "Do not resubmit the same diff. Inspect the current diff, repair every applicable item below, rerun the affected verification, and submit only after the repair is reflected in the diff.",
    ]
    if objections:
        lines.append("objections (actionable):")
        lines.extend(f"- {item}" for item in objections)
    if missing:
        lines.append("missing_requirements:")
        lines.extend(f"- {item}" for item in missing)
    if conflicts:
        lines.append("plan_conflicts (informational; reconcile only if they expose an issue-contract or verification defect):")
        lines.extend(f"- {item}" for item in conflicts)
    if not objections and not missing and not conflicts:
        lines.append("The Verifier returned no structured details; inspect the complete QA summary and re-audit the candidate diff before resubmitting.")
    lines.append("If a plan item is wrong, update the implementation decision in your summary and keep the patch aligned with the issue contract and visible tests.")
    return "\n".join(lines)


def _record_consistency_blocked(trace: Any, blackboard: dict[str, Any], patch: str,
                                payload: dict[str, Any] | None, *, reason: str, attempt: int,
                                decision: str | None = None) -> None:
    """Record that a patch was emitted without a completed Verifier repair cycle."""
    payload = payload or {}
    blackboard["consistency_blocked"] = True
    blackboard["consistency_block_reason"] = reason
    if trace:
        trace.record(
            "consistency_blocked",
            reason=reason,
            attempt=attempt,
            decision=decision or payload.get("decision", "REJECT"),
            plan_consistency=payload.get("plan_consistency", "not_checked"),
            conflicts=list(payload.get("plan_conflicts") or []),
            objections=list(payload.get("objections") or []),
            missing_requirements=list(payload.get("missing_requirements") or []),
            patch=_feature_meta(patch),
        )








def _format_repro_status_for_blackboard(state: Any) -> tuple[str, dict[str, Any]]:
    targets = state.get_regression_targets()
    if not targets:
        return "not_reproduced", {"targets": []}
    target_summaries = []
    status = "not_reproduced"
    for key, info in targets.items():
        rep = state._reproduced_regressions.get(key, {})
        if rep.get("runtime_failure"):
            status = "runtime_failure"
        elif rep.get("compile_reproduction") and status == "not_reproduced":
            status = "compile_reproduction"
        target_summaries.append({
            "manifest": key[0].as_posix(),
            "name": key[1],
            "is_in_module": info.get("is_in_module", False),
            "path": info["path"].as_posix(),
            "red_verified": bool(rep.get("runtime_failure") or rep.get("compile_reproduction")),
            "clean_red": bool(rep.get("clean_red", False)),
            "failures": rep.get("failures", [])[:5],
        })
    return status, {"targets": target_summaries}


def _fixer_budget_hint(st: Any, remaining: int) -> str:
    source_changes = _call_extract_selected(st)
    if st.verified() and source_changes:
        return "Verification passed -> call submit_for_qa(summary=...) immediately."
    missing = st.missing_verification_steps() if hasattr(st, "missing_verification_steps") else ""
    if not source_changes:
        return "No production edits made yet. Apply the minimal fix and run required tests before budget runs out."
    return f"Verification still pending ({missing}). Run the pending cargo_test check and call submit_for_qa(summary=...)."


def _repair_progress_signature(state: Any) -> tuple:
    changes = []
    for path in sorted(_call_extract_selected(state)):
        file_path = state.root / path
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest() if file_path.is_file() else None
        changes.append((path.as_posix(), digest))
    targets = []
    for key in sorted(state.get_regression_targets()):
        target_hash = state._target_sha256(key)
        reproduced = state._reproduced_regressions.get(key) or {}
        targets.append((str(key[0]), key[1], target_hash, key in state._passed_regressions,
                        bool(reproduced.get("clean_red"))))
    return (tuple(changes), tuple(targets), state.missing_verification_steps())


_VERIFIER_TOOLS = (
    "read_file", "search_code", "rust_symbols", "verifier_probe",
)


def _is_valid_external_unreproduced_reason(
    reason: str,
    issue_contract: dict[str, Any] | None = None,
    *,
    state: Any = None,
    blackboard: dict[str, Any] | None = None,
    issue_text: str = "",
) -> bool:
    """Allow skipping Red reproduction only when external constraints match actual runtime/issue evidence."""
    text = (reason or "").strip()
    if len(text) < 20:
        return False
    signals = (issue_contract or {}).get("signals") or {}
    if signals.get("requests_documentation_change"):
        return True
    low = text.lower()
    if state is None and blackboard is None and not issue_text:
        external_markers = (
            "documentation", "doc-only", "rustdoc", "readme", "changelog",
            "windows", "macos", "darwin", "freebsd", "aarch64", "cross-compil",
            "target triple", "platform-specific", "os-specific",
            "network", "offline", "github", "download", "internet", "proxy", "remote",
            "tty", "interactive", "terminal", "gui", "display",
        )
        return any(marker in low for marker in external_markers)

    issue_low = (issue_text or "").lower()
    diff_low = ""
    if state is not None and hasattr(state, "build_patch") and hasattr(state, "changed_paths"):
        try:
            sel = _call_extract_selected(state)
            if sel:
                diff_low = (state.build_patch(sel) or "").lower()
        except Exception:
            diff_low = ""
    evidence_low = issue_low + "\n" + diff_low

    if any(m in low for m in ("documentation", "doc-only", "rustdoc", "readme", "changelog")):
        if signals.get("mentions_documentation") or (state is not None and _documentation_only_patch(state, issue_contract or {})):
            return True

    if any(m in low for m in ("network", "offline", "github", "download", "internet", "proxy", "remote")):
        if (blackboard or {}).get("environment_blocker"):
            return True
        if state is not None:
            env_texts = [
                json.dumps(getattr(state, "_existing_test_failures", []) or [], ensure_ascii=False),
                json.dumps((state.stuck_status() or {}).get("last_test_failure") or {}, ensure_ascii=False) if hasattr(state, "stuck_status") else "",
                json.dumps(list((getattr(state, "_reproduction_notes", {}) or {}).values()), ensure_ascii=False),
            ]
            combined = "\n".join(env_texts).lower()
            if _is_env_dependency_blocker(combined) or any(t in combined for t in ("network", "could not resolve", "connection refused", "timed out")):
                return True
        if any(t in issue_low for t in ("network", "offline", "http", "https", "github", "download", "registry")):
            return True

    platform_markers = ("windows", "macos", "darwin", "freebsd", "aarch64", "cross-compil", "target triple", "platform-specific", "os-specific")
    matched_plat = [m for m in platform_markers if m in low]
    if matched_plat and (any(m in evidence_low for m in matched_plat) or "target_os" in evidence_low or "target_arch" in evidence_low or "cfg(" in diff_low):
        return True

    interactive_markers = ("tty", "interactive", "terminal", "gui", "display")
    matched_ui = [m for m in interactive_markers if m in low]
    if matched_ui and any(t in evidence_low for t in (*interactive_markers, "isatty", "termios", "crossterm", "ratatui", "stdin")):
        return True

    allocator_markers = (
        "allocator", "system allocator", "jemalloc", "miri", "layout mismatch",
        "dealloc", "undefined behavior", "ub ",
    )
    if any(m in low for m in allocator_markers) and any(
        t in evidence_low for t in ("alloc", "layout", "dealloc", "vec", "unsafe", "vtable", "rebuild_vec", "capacity")
    ):
        return True

    refactor_markers = ("lifetime", "elision", "rpitit", "trait signature", "signature cleanup")
    if any(m in low for m in refactor_markers) and (
        (blackboard or {}).get("scope_audit_mode") == "lifetime"
        or any(t in evidence_low for t in ("lifetime", "rpitit", "impl future", "impl trait", "<'"))
    ):
        return True

    return False


def _changed_lines_by_file(state: Any, rels: list[str]) -> dict[str, list[int]]:
    """Map each changed Rust file to the 1-based line numbers that differ from the original."""
    originals = getattr(state, "originals", None)
    root = getattr(state, "root", None)
    if not isinstance(originals, dict) or root is None:
        return {}
    out: dict[str, list[int]] = {}
    for rel in rels:
        if not rel.endswith(".rs"):
            continue
        entry = originals.get(rel)
        if not entry or entry[0] is None:
            continue
        try:
            old_text = entry[0].decode("utf-8", errors="replace")
            new_text = (Path(root) / rel).read_text(encoding="utf-8", errors="replace")
        except (OSError, UnicodeError):
            continue
        old_lines = old_text.splitlines()
        new_lines = new_text.splitlines()
        changed: list[int] = []
        matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
        for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            changed.extend(range(j1 + 1, j2 + 1))
        if changed:
            out[rel] = changed
    return out


def _build_impact_prompt_block(
    state: Any,
    selected: list[Path] | None = None,
    *,
    chains: list[dict[str, Any]] | None = None,
    ckg_enabled: bool = True,
) -> str:
    """Build the CKG-derived producer->consumer impact surface for the current patch."""
    paths = selected if selected is not None else _call_extract_selected(state)
    rels = [p.as_posix() for p in paths] if paths else []
    if not rels:
        try:
            rels = [p.as_posix() for p in state.changed_paths()]
        except Exception:
            rels = []
    changed_by_file = _changed_lines_by_file(state, rels)
    ckg = getattr(state, "ckg", None) if ckg_enabled else None
    impact_lines = changed_by_file
    if not impact_lines and chains and ckg is not None and rels:
        try:
            impact_lines, _ = _localization_impact_inputs(ckg, chains, set(rels))
        except Exception:
            impact_lines = {}
    macro_notes: list[str] = []
    root = getattr(state, "root", None)
    if root is not None:
        for rel, ln_nums in changed_by_file.items():
            if not rel.endswith(".rs"):
                continue
            fpath = Path(root) / rel
            if not fpath.is_file():
                continue
            try:
                txt = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for m_name, callers in _macro_invocation_callers(txt, ln_nums, root=Path(root), rel_path=rel, ckg=ckg):
                macro_notes.append(
                    f"- {rel} modified `macro_rules! {m_name}` -> verify ALL caller variants: {', '.join(callers[:10])}"
                )
    ckg_text = ""
    if ckg is not None:
        try:
            surface = _rust_impact.build_impact_surface(
                ckg, rels, changed_lines=impact_lines or None
            )
            ckg_text = _rust_impact.format_impact_surface(surface)
        except Exception:
            ckg_text = ""
    parts: list[str] = []
    if macro_notes:
        parts.append(
            "Modified Macro Callers (verify EVERY caller variant, e.g. signed/unsigned, le/be):\n"
            + "\n".join(macro_notes)
        )
    if ckg_text:
        parts.append(
            "CKG Impact Surface (auto-derived; verify these consumers before approving):\n"
            + ckg_text
        )
    out = ("\n\n".join(parts) + "\n\n") if parts else ""
    return out[:1800] if len(out) > 1800 else out


def _build_red_lock_prompt_block(state: Any) -> str:
    """Report the Red-phase test lock status so the Verifier knows the oracle is immutable."""
    reporter = getattr(state, "locked_regression_report", None)
    if not callable(reporter):
        return ""
    try:
        report = reporter()
    except Exception:
        return ""
    if not report.get("locked"):
        return ""
    lines = [
        "Locked Red-phase Regression Test(s) (immutable contract oracle; the Fixer cannot rewrite them):",
    ]
    for entry in report.get("locked", []):
        lines.append(
            f"  * {entry.get('path')} :: {entry.get('name')} (sha256={str(entry.get('locked_sha256'))[:12]}, status={entry.get('status')})"
        )
    if report.get("tampered"):
        lines.append(
            "WARNING: a locked regression test was modified or removed after it was confirmed Red. "
            "Treat the current test as an unreliable oracle and REJECT with the concrete tampering evidence."
        )
    for violation in report.get("violations", []) or []:
        lines.append(
            f"  * lock violation: {violation.get('action')} on {violation.get('path')} "
            f"(x{violation.get('count', 1)}) {violation.get('detail', '')}".rstrip()
        )
    unlocked = getattr(state, "_unlocked_regressions", None) or {}
    for meta in unlocked.values():
        lines.append(
            f"  * lock RELEASED by the Architect on {meta.get('path')} :: {meta.get('name')} "
            f"- reason: {meta.get('reason', '')}"
        )
        lines.append(
            "    The Architect confirmed this oracle was factually wrong; judge the replacement test on its own merits."
        )
    return "\n".join(lines) + "\n\n"


def _build_verifier_prompt(
    issue: str,
    issue_contract: dict[str, Any],
    det_qa: dict[str, Any],
    state: Any,
    blackboard: dict[str, Any],
) -> str:
    """Build a unified, evidence-rich QA prompt shared by continuous and staged repair modes."""
    selected = det_qa["selected"]
    hygiene = det_qa["hygiene"]
    missing_apis = det_qa.get("missing_contract_apis") or []
    existing_failures = det_qa.get("existing_test_failures") or []
    latest_test_failure = (state.stuck_status() or {}).get("last_test_failure") or {}
    added_inline_tests = det_qa.get("added_inline_tests") or []
    repro_contents = _collect_regression_test_contents(state, max_chars=1500)
    verifier_plan = blackboard.get("repair_plan")
    qa_history = blackboard.get("qa_history") or []
    raw_patch = hygiene.get("patch") or state.build_patch(selected) or ""
    patch_cap = 12000 if len(selected) >= 4 else 6000
    verifier_patch = raw_patch[:patch_cap]
    diff_header_tag = "complete"
    if len(raw_patch) > patch_cap:
        unshown = [
            p.as_posix() for p in selected
            if f"diff --git a/{p.as_posix()} " not in verifier_patch
        ]
        hint_files = f" (unshown files: {unshown})" if unshown else ""
        verifier_patch += (
            f"\n... [diff truncated at {patch_cap}/{len(raw_patch)} chars{hint_files}; "
            "inspect remaining hunks with read_file(path, start_line=..., end_line=...) — do NOT REJECT solely due to diff truncation]"
        )
        diff_header_tag = f"truncated at {patch_cap}/{len(raw_patch)} chars"
    passed_orig_banner = (
        " [CRITICAL: temporary regression test PASSED on the unpatched original checkout]"
        if det_qa.get("passed_on_original") else ""
    )
    qa_hist_block = (
        f"Previous Verifier Decisions (most recent 2):\n{json.dumps(qa_history[-2:], ensure_ascii=False, indent=2)}\n\n"
        if qa_history else ""
    )
    impact_block = _build_impact_prompt_block(
        state, selected, ckg_enabled=bool(blackboard.get("ckg_enabled", True)),
    )[:1200]
    red_lock_block = _build_red_lock_prompt_block(state)
    sibling_block = (blackboard.get("sibling_contracts_text") or "").strip()[:800]
    sibling_section = f"{sibling_block}\n\n" if sibling_block else ""
    h_scope = (blackboard.get("horizontal_scope_text") or "").strip()[:1000]
    h_scope_section = f"Horizontal Scope Inventory:\n{h_scope}\n\n" if h_scope else ""
    dispute = blackboard.get("scope_dispute") or {}
    suspect_list = list(dispute.get("suspect_traits") or [])
    if not suspect_list and blackboard.get("scope_audit_mode") == "lifetime":
        suspect_list = _ctx._extract_suspect_rpitit_trait_files(
            str(blackboard.get("horizontal_scope_text") or "")
        )
    suspect_note = (
        f" Flagged [suspect] RPITIT pub trait file(s): {suspect_list}. Note: `-> impl Trait` / `async fn` implicitly "
        "captures elided input lifetimes, so shared `'a` on `&'a self`/params over-constrains callers (do NOT accept "
        "claims that `'a` is needed to bind opaque future borrows); unless concrete compiler counterevidence, a non-ref "
        "generic param (e.g. `Type<'a, _>`), or an explicit `'a` boxed-future return (e.g. `-> BoxedFuture<'a, ...>`, "
        "`StackFuture<'a, ...>`, `dyn Future + 'a`) makes elision illegal, REJECT and name those trait files in "
        "missing_requirements. Conversely, do NOT demand eliding `'a` on object-safe traits whose return type explicitly carries `'a`."
        if suspect_list else ""
    )
    if dispute:
        scope_dispute_section = (
            f"Unresolved Scope Dispute ({dispute.get('mode')}): the plan kept only {dispute.get('plan_files')} although the "
            f"inventory flagged {dispute.get('flagged')}.{suspect_note} Before APPROVE, read those files and confirm none declares a "
            "trait/public signature or shared helper this change must also update; otherwise REJECT and name the files "
            "in missing_requirements. A patch that only works around the symptom in one file is not a fix.\n\n"
        )
    elif suspect_list:
        scope_dispute_section = (
            f"Unresolved Lifetime Trait Scope: no repair plan covered flagged [suspect] RPITIT pub trait file(s) {suspect_list}."
            f"{suspect_note} Before APPROVE, read those files and verify whether they should also be simplified.\n\n"
        )
    else:
        scope_dispute_section = ""
    reduced_tests_block = _format_reduced_tests_block(blackboard, limit=3)
    reduced_tests_inline = (
        f"- {reduced_tests_block}\n" if reduced_tests_block else ""
    )
    selected_set = {
        p.as_posix() if hasattr(p, "as_posix") else str(p).replace("\\", "/").lstrip("./")
        for p in selected
    }
    raw_untouched: list[Any] = []
    for ch in ((blackboard.get("localization") or {}).get("candidate_chains") or []):
        for node in (ch.get("nodes") or []):
            if str(node.get("role") or "").strip().lower() in ("root_candidate", "modify") and node.get("path"):
                raw_untouched.append(node.get("path"))
    raw_untouched.extend(blackboard.get("horizontal_sibling_candidates") or [])
    raw_untouched.extend(blackboard.get("additive_companion_checklist") or [])
    raw_untouched.extend(blackboard.get("dropped_nav_companions") or [])
    for it in (det_qa.get("sibling_dir_pattern_matches") or []):
        if isinstance(it, dict) and it.get("sibling"):
            raw_untouched.append(it["sibling"])
    for edit in ((verifier_plan or {}).get("ordered_edits") or []):
        if (edit.get("action") or "modify").strip().lower() in ("modify", "add") and edit.get("file"):
            raw_untouched.append(edit.get("file"))
    untouched_candidates: list[str] = []
    for cand in raw_untouched:
        norm_c = str(cand or "").replace("\\", "/").lstrip("./")
        if norm_c and not _is_non_prod_path(norm_c) and norm_c not in selected_set and norm_c not in untouched_candidates:
            untouched_candidates.append(norm_c)
    if verifier_plan:
        plan_summary_obj = {
            "advisory_rationale": verifier_plan.get("arbitration_rationale") or "",
            "api_checklist": verifier_plan.get("api_checklist") or [],
            "forbidden_edits": verifier_plan.get("forbidden_edits") or [],
        }
        plan_anchor_block = (
            f"Advisory Plan Constraints (do NOT excuse omitted sibling/contract files based on plan scope):\n"
            f"{json.dumps(plan_summary_obj, ensure_ascii=False)}\n"
        )
    else:
        plan_anchor_block = "Advisory Plan Constraints: No Architect plan (fast path).\n"
    untouched_checklist_block = (
        f"Untouched Candidate & Sibling Checklist (verify against Issue Contract; REJECT and list in missing_requirements if any requires updates or pub use re-export): "
        f"{untouched_candidates[:10] if untouched_candidates else 'None'}\n\n"
    )
    sibling_hits_present = bool(
        (det_qa.get("sibling_pattern_matches") or []) or (det_qa.get("sibling_dir_pattern_matches") or [])
    )
    nudge_note_val = blackboard.get("nudge_resolution_note") or ""
    nudge_note_line = (
        f"- Unverified Fixer Excuse (diff UNCHANGED after sibling warning; inspect flagged line(s) independently and REJECT unless proven inapplicable): {nudge_note_val}\n"
        if (nudge_note_val and sibling_hits_present)
        else f"- Fixer Sibling-Pattern Explanation: {nudge_note_val or 'None'}\n"
    )
    proc_macro_note = (
        f"- Proc-Macro Producer vs Consumer Warning: diff does not modify workspace proc-macro crate(s) "
        f"{det_qa.get('proc_macro_crates') or []}; verify the bug is not an invalid generated string/expansion in the proc-macro crate rather than a consumer parser workaround.\n"
        if det_qa.get("unverified_proc_macro_producer")
        else ""
    )
    return (
        f"Issue:\n{issue}\n\n"
        f"Deterministic Checks:\n"
        f"- Reproduction evidence: {det_qa.get('reproduction')}{passed_orig_banner}; "
        f"passed_on_original={bool(det_qa.get('passed_on_original'))}; "
        f"tdd_waived={bool(det_qa.get('tdd_waived'))} ({det_qa.get('tdd_waiver_reason') or 'none'}); "
        f"reason: {det_qa.get('unreproduced_reason') or '(none)'}\n"
        f"- Post-strip cargo check (--tests + workspace dependents): {det_qa.get('post_strip_status', 'not_run')}\n"
        f"- Observed Existing Repository Test Failures (check observed_revision): {json.dumps(existing_failures, ensure_ascii=False) if existing_failures else 'None observed'}\n"
        f"- Existing Test Smoke Results (timeouts and no-tests are not passes): {json.dumps(det_qa.get('existing_test_smoke') or [], ensure_ascii=False)}\n"
        f"- Smoke Baseline Labels (BASELINE_UNCONFIRMED_NOT_PREEXISTING means the unpatched baseline failed the same "
        f"tests with the same output: the failure is UNCONFIRMED, not proven pre-existing, and cannot clear your "
        f"decision on its own): {json.dumps(det_qa.get('existing_test_smoke_labels') or [], ensure_ascii=False)}\n"
        f"- Submission Gate Warnings (non-blocking, not test passes): {json.dumps(det_qa.get('submission_gate_warnings') or [], ensure_ascii=False)}\n"
        f"- Last Observed Cargo Test Failure (observed_revision may precede current revision {getattr(state, '_revision', None)}): {json.dumps(latest_test_failure, ensure_ascii=False) if latest_test_failure else 'None observed'}\n"
        f"- Non-Regression Tests Executed After Last Edit: {json.dumps(det_qa.get('executed_test_targets') or [], ensure_ascii=False) or 'None'}\n"
        f"- Untouched Integration Test Targets in Modified Crates: {det_qa.get('untested_integration_targets') or 'None'}\n"
        f"- Existing Tests Referencing Modified Symbols (prefer verifier_probe(probe_type='existing_test', ...) over custom assertions): {det_qa.get('related_existing_tests') or 'None'}\n"
        f"{reduced_tests_inline}"
        f"- Issue-Referenced Source Files Untouched by Diff: {det_qa.get('untouched_referenced_files') or 'None'}\n"
        f"{proc_macro_note}"
        f"- Static Cargo.toml-Only Regression Test Warning: {det_qa.get('static_manifest_tests') or 'None'}\n"
        f"- Inline #[cfg(test)]/#[test] Blocks Added to Source Diff: {added_inline_tests or 'None'}\n"
        f"- Pre-existing Inline mod tests Modified in Source Diff: {det_qa.get('modified_inline_tests') or 'None'} "
        f"(note: framework-managed `// __TEST_REGRESSION_START..END` or `mod __test_regression_*` blocks are auto-stripped before final submission; never REJECT solely for them)\n"
        f"- Missing Requested APIs Heuristic: {missing_apis or 'None detected'}\n"
        f"- Wrapper / Ad-hoc Adapter Warnings: {det_qa.get('wrapper_workarounds') or 'None'}\n"
        f"- Same-File / Same-Dir Sibling Pattern Warnings: {((det_qa.get('sibling_pattern_matches') or []) + (det_qa.get('sibling_dir_pattern_matches') or [])) or 'None'}\n"
        f"{nudge_note_line}"
        f"- In-File Test Scope / Top-Level Import Gaps (inline `#[cfg(test)] mod tests {{ use super::*; }}` needs top-level `use` for these symbols): {det_qa.get('mod_test_import_gaps') or 'None'}\n"
        f"- Dropped Companion Files / Untouched Paired Siblings: {(det_qa.get('dropped_nav_companions') or []) + (det_qa.get('untouched_paired_siblings') or []) + (det_qa.get('untouched_paired_methods') or []) or 'None'}\n"
        f"- Diff Conflict / Bloat Risks: {(det_qa.get('diff_conflict_risks') or []) + (det_qa.get('diff_conflict_warnings') or []) or 'None'}\n"
        f"- Doctest Line-Shift Info (informational only; do NOT reject solely for shifted doc lines): {hygiene.get('doctest_shifts') or 'None'}\n"
        f"- Doc-test Check Status: {det_qa.get('doctest_status')}\n\n"
        f"Temporary Regression Test(s):\n{repro_contents}\n\n"
        f"{red_lock_block}"
        f"{sibling_section}"
        f"{h_scope_section}"
        f"{scope_dispute_section}"
        f"{impact_block}"
        f"{qa_hist_block}"
        f"{plan_anchor_block}"
        f"{untouched_checklist_block}"
        f"Candidate Unified Diff ({diff_header_tag}):\n{verifier_patch}\n\n"
        "Check explicit forbidden_edits violations, missing issue-contract targets, and whether any file in Untouched Candidate & Sibling Checklist needs updates or crate-root pub use re-export. "
        "If reporting plan_consistency='conflict', include an explanation grounded in the issue contract plus concrete "
        "test, caller, API, compile, or runtime evidence. "
        "If the issue contract is satisfied and deterministic/probe tests pass, APPROVE even if the implementation "
        "deviates from the advisory RepairPlan (set plan_consistency='conflict' with explanation rather than REJECT). "
        "Audit the issue and tests (using search_code/read_file as needed to check sibling impls and consumer match arms), then call submit_qa_decision."
    )


_QA_STOPWORDS = frozenset({
    "that", "this", "with", "from", "have", "were", "been", "only", "does",
    "should", "must", "need", "needs", "issue", "when", "where", "which",
    "test", "tests", "code", "patch", "diff", "current", "still", "also",
    "regression", "existing", "check", "checks", "reported", "evidence",
})


def _qa_concern_tokens(payload: dict[str, Any]) -> set[str]:
    parts = [str(x) for x in (payload.get("missing_requirements") or [])] + [
        str(x) for x in (payload.get("objections") or [])
    ]
    blob = " ".join(parts).lower()
    return {
        tok for tok in re.findall(r"[a-z_][a-z0-9_]{3,}", blob)
        if tok not in _QA_STOPWORDS
    }


def _should_escalate_qa_to_architect(
    det_qa: dict[str, Any],
    qa_history: list[dict[str, Any]],
    qa_rounds_completed: int,
    *,
    unchanged_patch: bool = False,
) -> tuple[bool, str]:
    """Escalate stalled Fixer<->Verifier loops to Architect when contract/scope disputes repeat."""
    if qa_rounds_completed < 1 or not qa_history:
        return False, ""
    latest = qa_history[-1]
    if latest.get("decision") != "REJECT":
        return False, ""
    if det_qa.get("passed_on_original"):
        return True, "QA rejected while temporary regression test still passes on the original code."
    if unchanged_patch:
        return True, "QA rejected twice with an unchanged patch; escalate for architectural or oracle review."
    if len(qa_history) >= 2 and qa_history[-2].get("decision") == "REJECT":
        prev = qa_history[-2]
        prev_reqs = {str(x).strip().lower() for x in (prev.get("missing_requirements") or []) if str(x).strip()}
        curr_reqs = {str(x).strip().lower() for x in (latest.get("missing_requirements") or []) if str(x).strip()}
        if prev_reqs & curr_reqs:
            return True, "Repeated QA rejection on the same missing requirement(s): " + "; ".join(sorted(prev_reqs & curr_reqs))[:300]
        prev_objs = {str(x).strip().lower()[:100] for x in (prev.get("objections") or []) if str(x).strip()}
        curr_objs = {str(x).strip().lower()[:100] for x in (latest.get("objections") or []) if str(x).strip()}
        if prev_objs & curr_objs:
            return True, "Repeated QA rejection on the same objection(s): " + "; ".join(sorted(prev_objs & curr_objs))[:300]
        prev_toks = _qa_concern_tokens(prev)
        curr_toks = _qa_concern_tokens(latest)
        shared_toks = prev_toks & curr_toks
        min_len = min(len(prev_toks), len(curr_toks))
        if min_len >= 3 and len(shared_toks) >= 3 and (len(shared_toks) / min_len) >= 0.4:
            return True, "Repeated QA rejection on overlapping concerns: " + ", ".join(sorted(shared_toks)[:6])
    return False, ""
