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
_common = _load_locate_module("orchestration/common.py")
_contracts = _load_locate_module("orchestration/contracts_and_routing.py")
_is_non_prod_path = _common.is_non_prod_path
_localization_impact_inputs = _contracts._localization_impact_inputs
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_format_reduced_tests_block = _ctx._format_reduced_tests_block
_qa = _load_locate_module("orchestration/qa_checks.py")
_documentation_only_patch = _qa._documentation_only_patch
_extract_selected_source_paths = _qa._extract_selected_source_paths
_role = _load_locate_module("orchestration/role_tools_and_llm.py")
_rust_impact = _load_locate_module("rust_impact.py")
_tools_helpers = _load_locate_module("tools.py")
_macro_invocation_callers = _tools_helpers._macro_invocation_callers
_is_env_dependency_blocker = _tools_helpers.is_env_dependency_blocker


_call_extract_selected = _common.call_extract_selected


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
    shared_reads = blackboard.get("shared_read_excerpts") or {}
    shared_ckg = blackboard.get("shared_ckg_notes") or {}
    downstream = list(blackboard.get("downstream_dependents") or [])
    req_apis = list(loc.get("requested_apis") or [])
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
            extra={"paths": selected_strs[:20], "patch_bytes": patch_bytes, "executed_targets_count": len(exec_targets)},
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
            "existing_test_failures_count": len(det_qa.get("existing_test_failures") or []),
            "untouched_referenced_files": list(det_qa.get("untouched_referenced_files") or [])[:8],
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


def _format_qa_repair_feedback(
    payload: dict[str, Any] | None,
    *,
    round_number: int,
    probe_evidence: dict[str, Any] | None = None,
) -> str:
    """Turn a Verifier rejection into an explicit, actionable Fixer checklist."""
    payload = payload or {}
    objections = [str(item) for item in (payload.get("objections") or [])]
    missing = [str(item) for item in (payload.get("missing_requirements") or [])]
    conflicts = [str(item) for item in (payload.get("plan_conflicts") or [])]
    lines = [
        f"Verifier rejected the candidate patch on QA round {round_number}.",
        "Inspect the current diff, repair every applicable item below, rerun verification, and resubmit.",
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
    if isinstance(probe_evidence, dict) and probe_evidence:
        quad = str(probe_evidence.get("differential_quadrant") or "uncompared")
        lines.append(f"Failing Verifier Assertion Probe (quadrant={quad}):")
        if probe_evidence.get("baseline_note"):
            lines.append(f"- baseline: {probe_evidence['baseline_note']}")
        if probe_evidence.get("assertion_code"):
            lines.append(f"- probe_code:\n{str(probe_evidence['assertion_code'])[:1000]}")
        if probe_evidence.get("stdout_tail"):
            lines.append(f"- probe_output_tail:\n{str(probe_evidence['stdout_tail'])[-600:]}")
        if quad != "induced_regression":
            lines.append(
                "If this probe reveals a real bug, fix the production code. If the probe itself contradicts the issue "
                "contract or source types, keep the valid fix and pass concrete issue/source evidence in submit_for_qa(summary=..., probe_dispute=...)."
            )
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








def _fixer_budget_hint(st: Any, remaining: int) -> str:
    source_changes = _call_extract_selected(st)
    if not source_changes:
        return "No production edits made yet. Apply the minimal fix and run required tests before budget runs out."
    return "Run remaining cargo_test checks if needed and call submit_for_qa(summary=...) before budget runs out."


def _repair_progress_signature(state: Any) -> tuple:
    changes = []
    for path in sorted(_call_extract_selected(state)):
        file_path = state.root / path
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest() if file_path.is_file() else None
        changes.append((path.as_posix(), digest))
    executed = tuple(
        (str(x.get("manifest") or ""), str(x.get("target") or ""), str(x.get("status") or ""))
        for x in (getattr(state, "_executed_test_targets", ()) or ())
        if isinstance(x, dict)
    )
    return (tuple(changes), executed)


_VERIFIER_TOOLS = (
    "read_file", "search_code", "rust_symbols", "verifier_probe",
)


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
        entry = originals.get(Path(rel)) or originals.get(rel)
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


def _cap_list_preview(items: Any, limit: int = 8, item_chars: int = 120) -> str:
    """Format a bounded list summary so massive target inventories cannot bloat prompts."""
    if not items:
        return ""
    seq = list(items) if isinstance(items, (list, tuple, set)) else [items]
    preview = [str(x)[:item_chars] for x in seq[:limit]]
    extra = f" (+{len(seq) - limit} more)" if len(seq) > limit else ""
    return json.dumps(preview, ensure_ascii=False) + extra


def _compact_smoke_summary(items: Any, limit: int = 8) -> str:
    """Summarize smoke test items without unbounded stdout blobs."""
    if not items or not isinstance(items, list):
        return ""
    compact: list[dict[str, Any]] = []
    for item in items[:limit]:
        if isinstance(item, dict):
            entry: dict[str, Any] = {
                k: item[k]
                for k in ("target", "manifest", "status", "passed", "failed")
                if k in item and item[k] is not None
            }
            if str(item.get("status") or "").lower() not in ("passed", "ok") and item.get("output_tail"):
                entry["tail"] = str(item.get("output_tail"))[-240:]
            compact.append(entry)
        else:
            compact.append({"item": str(item)[:140]})
    extra = f" (+{len(items) - limit} more)" if len(items) > limit else ""
    return json.dumps(compact, ensure_ascii=False) + extra


def _compact_executed_targets(items: Any, limit: int = 8) -> str:
    """Summarize post-edit cargo test targets concisely."""
    if not items or not isinstance(items, list):
        return ""
    parts: list[str] = []
    for x in items[:limit]:
        if isinstance(x, dict):
            lbl = x.get("target") or x.get("manifest") or "test"
            st = x.get("status") or "?"
            parts.append(f"{lbl}:{st}(+{x.get('passed', 0)}/-{x.get('failed', 0)})")
        else:
            parts.append(str(x)[:100])
    extra = f" (+{len(items) - limit} more)" if len(items) > limit else ""
    return json.dumps(parts, ensure_ascii=False) + extra


def _build_verifier_prompt(
    issue: str,
    issue_contract: dict[str, Any],
    det_qa: dict[str, Any],
    state: Any,
    blackboard: dict[str, Any],
) -> str:
    """Build a bounded, signal-focused QA prompt under a hard 16k char budget."""
    selected = det_qa["selected"]
    hygiene = det_qa["hygiene"]
    missing_apis = det_qa.get("missing_contract_apis") or []
    existing_failures = det_qa.get("existing_test_failures") or []
    latest_test_failure = (state.stuck_status() or {}).get("last_test_failure") or {}
    added_inline_tests = det_qa.get("added_inline_tests") or []
    modified_inline_tests = det_qa.get("modified_inline_tests") or []
    verifier_plan = blackboard.get("repair_plan")
    qa_history = blackboard.get("qa_history") or []

    issue_text = str(issue or "")
    if len(issue_text) > 4500:
        issue_text = issue_text[:4500] + "\n... [issue truncated for Verifier budget]"

    raw_patch = hygiene.get("patch") or state.build_patch(selected) or ""
    patch_cap = 9000 if len(selected) >= 4 else 6000

    def _format_patch(cap: int) -> tuple[str, str]:
        if len(raw_patch) <= cap:
            return raw_patch, "complete"
        snip = raw_patch[:cap]
        unshown = [
            p.as_posix() for p in selected
            if f"diff --git a/{p.as_posix()} " not in snip
        ]
        hint_files = f" (unshown files: {unshown[:8]})" if unshown else ""
        snip += (
            f"\n... [diff truncated at {cap}/{len(raw_patch)} chars{hint_files}; "
            "inspect remaining hunks with read_file — do NOT REJECT solely due to truncation]"
        )
        return snip, f"truncated at {cap}/{len(raw_patch)} chars"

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
    for edit in ((verifier_plan or {}).get("ordered_edits") or []):
        if (edit.get("action") or "modify").strip().lower() in ("modify", "add") and edit.get("file"):
            raw_untouched.append(edit.get("file"))
    untouched_candidates: list[str] = []
    for cand in raw_untouched:
        norm_c = str(cand or "").replace("\\", "/").lstrip("./")
        if norm_c and not _is_non_prod_path(norm_c) and norm_c not in selected_set and norm_c not in untouched_candidates:
            untouched_candidates.append(norm_c)

    det_lines: list[str] = [
        f"- Post-strip cargo check: {det_qa.get('post_strip_status', 'not_run')}"
    ]
    if existing_failures:
        det_lines.append(
            f"- Observed Existing Repository Test Failures: {json.dumps(existing_failures[:5], ensure_ascii=False)[:600]}"
        )
    smoke_txt = _compact_smoke_summary(det_qa.get("existing_test_smoke"), limit=8)
    if smoke_txt:
        det_lines.append(f"- Existing Test Smoke Results: {smoke_txt}")
    smoke_labels = det_qa.get("existing_test_smoke_labels") or []
    if smoke_labels:
        det_lines.append(f"- Smoke Baseline Labels: {_cap_list_preview(smoke_labels, limit=6, item_chars=160)}")
    gate_warnings = det_qa.get("submission_gate_warnings") or []
    if gate_warnings:
        det_lines.append(f"- Submission Gate Warnings: {_cap_list_preview(gate_warnings, limit=5, item_chars=160)}")
    if latest_test_failure:
        compact_ltf = {
            k: latest_test_failure[k]
            for k in ("target", "manifest", "status", "failed_tests", "observed_revision")
            if k in latest_test_failure
        }
        if latest_test_failure.get("stdout_tail"):
            compact_ltf["stdout_tail"] = str(latest_test_failure["stdout_tail"])[-450:]
        det_lines.append(
            f"- Last Observed Cargo Test Failure (rev {getattr(state, '_revision', None)}): "
            f"{json.dumps(compact_ltf, ensure_ascii=False)[:800]}"
        )
    exec_txt = _compact_executed_targets(det_qa.get("executed_test_targets"), limit=8)
    if exec_txt:
        det_lines.append(f"- Existing Tests Executed After Last Edit: {exec_txt}")
    untested_targets = det_qa.get("untested_integration_targets") or []
    if untested_targets:
        det_lines.append(f"- Untouched Integration Targets in Modified Crates: {_cap_list_preview(untested_targets, limit=8)}")
    related_tests = det_qa.get("related_existing_tests") or []
    if related_tests:
        det_lines.append(f"- Existing Tests Referencing Modified Symbols: {_cap_list_preview(related_tests, limit=8)}")
    reduced_tests_block = _format_reduced_tests_block(blackboard, limit=3)
    if reduced_tests_block:
        det_lines.append(f"- {reduced_tests_block[:500]}")
    untouched_ref = det_qa.get("untouched_referenced_files") or []
    if untouched_ref:
        det_lines.append(f"- Issue-Referenced Source Files Untouched: {_cap_list_preview(untouched_ref, limit=8)}")
    if det_qa.get("unverified_proc_macro_producer"):
        det_lines.append(
            f"- Proc-Macro Producer vs Consumer Warning: diff skips proc-macro crate(s) "
            f"{det_qa.get('proc_macro_crates') or []}; verify the bug is not in generated expansion."
        )
    if det_qa.get("external_assertion_exempt"):
        det_lines.append(
            f"- External Assertion Probe Testability: EXEMPT ({det_qa.get('external_assertion_exempt_reason') or 'internal_only'}; "
            "skip external assertion probes; audit via existing_test and source inspection)."
        )
    else:
        det_lines.append(
            "- External Assertion Probe Testability: available (prefer existing_test; at most 1 assertion probe if unverified)."
        )
    probe_dispute_txt = str(blackboard.get("probe_dispute") or "").strip()[:500]
    if probe_dispute_txt:
        det_lines.append(
            f"- Fixer Probe Dispute (re-audit prior probe against issue contract before repeating rejection): {probe_dispute_txt}"
        )
    if added_inline_tests:
        det_lines.append(f"- Inline #[cfg(test)]/#[test] Blocks Added: {_cap_list_preview(added_inline_tests, limit=6)}")
    if modified_inline_tests:
        det_lines.append(f"- Pre-existing Inline mod tests Modified: {_cap_list_preview(modified_inline_tests, limit=6)}")
    if missing_apis:
        det_lines.append(f"- Missing Requested APIs Heuristic: {_cap_list_preview(missing_apis, limit=8)}")
    sibling_hits = det_qa.get("sibling_pattern_matches") or []
    if sibling_hits:
        det_lines.append(f"- Same-File Sibling Pattern Warnings: {_cap_list_preview(sibling_hits, limit=8)}")
    dropped_comp = det_qa.get("dropped_nav_companions") or []
    if dropped_comp:
        det_lines.append(f"- Dropped Companion Files: {_cap_list_preview(dropped_comp, limit=8)}")

    det_section = "Deterministic Checks:\n" + "\n".join(det_lines) + "\n\n"
    dispute = blackboard.get("scope_dispute") or {}
    scope_dispute_section = (
        f"Unresolved Scope Dispute ({dispute.get('mode')}): plan kept {dispute.get('plan_files')} while inventory flagged {dispute.get('flagged')}; read flagged files before APPROVE.\n\n"
        if dispute else ""
    )
    untouched_checklist_block = (
        f"Untouched Candidate & Sibling Checklist (check against Issue Contract): {_cap_list_preview(untouched_candidates, limit=8)}\n\n"
        if untouched_candidates else ""
    )
    sibling_block = (blackboard.get("sibling_contracts_text") or "").strip()[:600]
    sibling_section = f"{sibling_block}\n\n" if sibling_block else ""
    impact_block = _build_impact_prompt_block(
        state, selected, ckg_enabled=bool(blackboard.get("ckg_enabled", True)),
    )[:900]
    h_scope = (blackboard.get("horizontal_scope_text") or "").strip()[:600]
    h_scope_section = f"Horizontal Scope Inventory:\n{h_scope}\n\n" if h_scope else ""
    qa_hist_block = (
        f"Previous Verifier Decisions (most recent 2):\n{json.dumps(qa_history[-2:], ensure_ascii=False)[:800]}\n\n"
        if qa_history else ""
    )
    plan_anchor_block = ""
    if verifier_plan:
        plan_summary_obj = {
            k: v for k, v in (
                ("advisory_rationale", str(verifier_plan.get("arbitration_rationale") or "")[:240]),
                ("api_checklist", verifier_plan.get("api_checklist") or []),
                ("forbidden_edits", verifier_plan.get("forbidden_edits") or []),
            )
            if v
        }
        if plan_summary_obj:
            plan_anchor_block = (
                "Advisory Plan Constraints: "
                + json.dumps(plan_summary_obj, ensure_ascii=False)[:600]
                + "\n\n"
            )

    cta = (
        "Verify Expected Result alignment against the diff, inspect flagged sibling/untouched/impact sites if listed, "
        "and call submit_qa_decision."
    )
    MAX_PROMPT_CHARS = 16000

    def _assemble(p_cap: int, *, include_secondary: bool = True) -> str:
        patch_snip, tag = _format_patch(p_cap)
        sec = (
            f"{sibling_section}{h_scope_section}{impact_block}{qa_hist_block}{plan_anchor_block}"
            if include_secondary
            else f"{sibling_section}{impact_block[:500]}"
        )
        return (
            f"Issue:\n{issue_text}\n\n"
            f"{det_section}"
            f"{scope_dispute_section}"
            f"{untouched_checklist_block}"
            f"{sec}"
            f"Candidate Unified Diff ({tag}):\n{patch_snip}\n\n"
            f"{cta}"
        )

    prompt = _assemble(patch_cap, include_secondary=True)
    if len(prompt) > MAX_PROMPT_CHARS:
        prompt = _assemble(patch_cap, include_secondary=False)
    if len(prompt) > MAX_PROMPT_CHARS:
        head_budget = len(prompt) - MAX_PROMPT_CHARS + 200
        shrunk_cap = max(2000, patch_cap - head_budget)
        prompt = _assemble(shrunk_cap, include_secondary=False)
    if len(prompt) > MAX_PROMPT_CHARS:
        keep_tail = f"\n\n{cta}"
        prompt = prompt[: MAX_PROMPT_CHARS - len(keep_tail) - 32] + "\n... [prompt truncated]" + keep_tail
    return prompt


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
    if unchanged_patch:
        return True, "QA rejected twice with an unchanged patch; escalate for architectural review."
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


_hooks.register_layer(globals(), ["_build_verifier_prompt"])
