"""Inline test stripping, code-regression check, and degraded patch recovery."""

from __future__ import annotations

import difflib
import importlib.util
from pathlib import Path
import re
import shutil
import sys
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


_common = _load_locate_module("orchestration/common.py")
_audits = _load_locate_module("orchestration/qa/static_audits.py")
_tools_helpers = _load_locate_module("tools.py")

_call_extract_selected = _common.call_extract_selected
_is_non_prod_path = _common.is_non_prod_path
_inline_test_line_ranges = _tools_helpers.inline_test_line_ranges


def _strip_scratch_files_from_selected(state: Any, selected: list[Path], scratch: set[str]) -> list[Path]:
    root = state.root.resolve()
    with state._lock:
        for sf in scratch:
            sp = Path(sf)
            if state.originals.get(sp) is None:
                fpath = root / sp
                try:
                    if fpath.is_file() or fpath.is_symlink():
                        fpath.unlink()
                except OSError:
                    pass
                state.originals.pop(sp, None)
    return [p for p in selected if p.as_posix() not in scratch]


def _synthesize_ordered_edits_from_chains(chains: list[dict[str, Any]], max_steps: int = 4) -> list[dict[str, str]]:
    edits: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ch in chains or []:
        hyp = (ch.get("hypothesis") or "").strip()[:180]
        for node in ch.get("nodes", []):
            p = (node.get("path") or "").strip()
            if not p or _is_non_prod_path(p):
                continue
            sym = (node.get("symbol") or "").strip()
            key = (p, sym)
            if key in seen:
                continue
            seen.add(key)
            l_start = node.get("line_start") or 1
            l_end = node.get("line_end") or l_start
            edits.append({
                "file": p,
                "symbol": sym,
                "line_range": f"{l_start}-{l_end}",
                "action": "modify",
                "description": f"Inspect and fix root cause in {sym or p}. {hyp}".strip(),
            })
            if len(edits) >= max_steps:
                return edits
    return edits


def _restore_inline_test_regions(orig_text: str, cur_text: str) -> str:
    """Restore pre-existing inline #[cfg(test)]/mod tests blocks from orig_text while keeping production edits."""
    orig_eol = "\r\n" if "\r\n" in orig_text else "\n"
    orig_norm = orig_text.replace("\r\n", "\n")
    cur_norm = cur_text.replace("\r\n", "\n")
    ranges = _inline_test_line_ranges(orig_norm)
    if not ranges:
        return cur_norm.replace("\n", orig_eol) if orig_eol != "\n" else cur_norm
    orig_lines = orig_norm.splitlines(keepends=True)
    cur_lines = cur_norm.splitlines(keepends=True)

    def _in_ranges(idx1: int, idx2: int, is_insert: bool) -> bool:
        if is_insert:
            return any(s <= idx1 <= e - 1 for s, e in ranges)
        return any(not (idx2 < s or (idx1 + 1) > e) for s, e in ranges)

    out: list[str] = []
    matcher = difflib.SequenceMatcher(None, orig_lines, cur_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            out.extend(cur_lines[j1:j2])
        elif _in_ranges(i1, i2, tag == "insert"):
            out.extend(orig_lines[i1:i2])
        else:
            out.extend(cur_lines[j1:j2])
    res = "".join(out)
    return res.replace("\n", orig_eol) if orig_eol != "\n" else res


def _strip_inline_test_edits_for_fallback(
    state: Any,
    issue_contract: dict[str, Any],
    selected: list[Path],
    trace: Any = None,
) -> tuple[list[Path], str]:
    """Strip conflicting test-file or inline #[cfg(test)] edits in fallback while preserving production changes."""
    allows_tests, _ = _audits._issue_allows_test_or_doc_changes(issue_contract)
    if allows_tests or not selected:
        return selected, ""
    root = state.root.resolve()
    snap = state._capture_snapshot() if hasattr(state, "_capture_snapshot") else None
    changed_any = False
    kept: list[Path] = []
    for rel in selected:
        rel_str = rel.as_posix()
        if _audits._is_preexisting_test_path(rel_str):
            changed_any = True
            continue
        kept.append(rel)
        if not rel_str.lower().endswith(".rs") or _is_non_prod_path(rel_str):
            continue
        orig = getattr(state, "originals", {}).get(rel)
        fpath = root / rel
        if not orig or orig[0] is None or not fpath.is_file():
            continue
        orig_text = orig[0].decode("utf-8", errors="replace")
        cur_text = fpath.read_bytes().decode("utf-8", errors="replace")
        restored = _restore_inline_test_regions(orig_text, cur_text)
        if restored != cur_text:
            fpath.write_bytes(restored.encode("utf-8"))
            changed_any = True
    if not changed_any or not kept:
        if snap is not None and changed_any and hasattr(state, "_restore_snapshot"):
            state._restore_snapshot(snap)
        return selected, ""
    try:
        if getattr(state, "post_strip_check", False):
            state.run_post_strip_check(kept)
        new_patch = state.build_patch(kept)
    except Exception:
        if snap is not None and hasattr(state, "_restore_snapshot"):
            state._restore_snapshot(snap)
        return selected, ""
    if not new_patch:
        if snap is not None and hasattr(state, "_restore_snapshot"):
            state._restore_snapshot(snap)
        return selected, ""
    if trace:
        trace.record("stripped_inline_test_conflicts_in_fallback", files=[p.as_posix() for p in kept])
    return kept, new_patch


def _clean_and_audit_fallback_patch(
    state: Any,
    issue_contract: dict[str, Any],
    patch_text: str,
    trace: Any = None,
) -> str:
    """Strip leftover scratch helper scripts and enforce hygiene/inline-test isolation checks on fallback patches."""
    if not patch_text:
        return ""
    selected = _call_extract_selected(state)
    if not selected:
        return ""
    hygiene = state.diff_hygiene_report(selected)
    scratch = set(hygiene.get("scratch_files") or [])
    if scratch:
        selected = _strip_scratch_files_from_selected(state, selected, scratch)
        if not selected:
            state.patch = ""
            return ""
        if state.post_strip_check:
            try:
                state.run_post_strip_check(selected)
            except Exception:
                state.patch = ""
                return ""
        hygiene = state.diff_hygiene_report(selected)
        patch_text = hygiene.get("patch", "")
        if trace:
            trace.record("stripped_scratch_from_fallback", scratch=sorted(scratch))
    if (
        not patch_text
        or hygiene.get("added_dbg_lines")
        or _audits._detect_added_inline_tests(patch_text)
    ):
        state.patch = ""
        return ""
    gate = _audits._submission_gate_report(state, issue_contract, patch_text, selected)
    if gate["blocking"] and _audits._detect_preexisting_test_conflicts(patch_text, state, issue_contract):
        selected, stripped_patch = _strip_inline_test_edits_for_fallback(state, issue_contract, selected, trace=trace)
        if stripped_patch:
            patch_text = stripped_patch
            gate = _audits._submission_gate_report(state, issue_contract, patch_text, selected)
    if gate["blocking"]:
        state.patch = ""
        return ""
    if trace and (gate["blocking"] or gate["warnings"]):
        trace.record("submission_gate", path="verified_fallback", blocking=[], warnings=gate["blocking"] + gate["warnings"])
    state.patch = patch_text
    return patch_text


def _current_revision_has_code_regression(state: Any, blackboard: dict[str, Any] | None = None) -> bool:
    rev = getattr(state, "_revision", None)
    cached = getattr(state, "_existing_test_smoke_cache", None)
    if isinstance(cached, tuple) and len(cached) >= 2:
        cache_key, items = cached[0], cached[1]
        cache_rev = cache_key[0] if isinstance(cache_key, tuple) and cache_key else None
        if cache_rev is None or rev is None or cache_rev == rev:
            if any(isinstance(s, dict) and s.get("status") == "failed" and s.get("classification") == "code" for s in (items or ())):
                return True
    last_qa = (blackboard or {}).get("last_det_qa") or {}
    for item in (last_qa.get("existing_test_smoke") or ()):
        if not isinstance(item, dict) or item.get("status") != "failed":
            continue
        obs_rev = item.get("observed_revision")
        if (obs_rev is None or rev is None or obs_rev == rev) and item.get("classification") == "code":
            return True
    return False


def _try_degraded_patch_fallback(
    state: Any,
    trace: Any = None,
    allow_unverified_compiling: bool = False,
    issue_contract: dict[str, Any] | None = None,
    blackboard: dict[str, Any] | None = None,
) -> str:
    """Recover compiling snapshots when possible, enforce hygiene, and record verification gaps."""
    if _current_revision_has_code_regression(state, blackboard):
        setattr(state, "_fallback_blocked_regression", True)
        state.patch = ""
        if trace:
            trace.record("degraded_fallback_rejected", reason="confirmed_code_regression")
        return ""

    from_compiling_snapshot = False
    patch_text = _audits._relaxed_source_patch(state)
    if patch_text and allow_unverified_compiling and getattr(state, "_last_compiling_prod_snapshot", None) is not None:
        stuck_fb = state.stuck_status() if hasattr(state, "stuck_status") else {}
        cur_rev_fb = getattr(state, "_revision", None)
        last_t_fail = stuck_fb.get("last_test_failure") or {}
        has_rev_test_ce = bool(
            last_t_fail
            and (cur_rev_fb is None or last_t_fail.get("observed_revision") == cur_rev_fb)
            and any(
                isinstance(ce, dict)
                for ce in (last_t_fail.get("compile_errors") or ())
            )
        )
        has_rev_chk_ce = bool(
            stuck_fb.get("last_check_errors")
            and (cur_rev_fb is None or getattr(state, "_last_check_rev", None) == cur_rev_fb)
            and not (
                hasattr(state, "is_untouched_test_only_diagnostics")
                and state.is_untouched_test_only_diagnostics(stuck_fb.get("last_check_errors") or [])
            )
        )
        if has_rev_test_ce or has_rev_chk_ce:
            patch_text = ""
    if (
        patch_text
        and allow_unverified_compiling
        and getattr(state, "post_strip_check", False)
        and shutil.which("cargo")
    ):
        cur_sel = _call_extract_selected(state)
        if cur_sel:
            try:
                state.run_post_strip_check(cur_sel)
            except Exception:
                patch_text = ""
    if (
        not patch_text
        and allow_unverified_compiling
        and getattr(state, "_last_compiling_prod_snapshot", None) is not None
        and hasattr(state, "_capture_snapshot")
        and hasattr(state, "_restore_snapshot")
    ):
        cur_snap = state._capture_snapshot()
        try:
            state._restore_snapshot(state._last_compiling_prod_snapshot)
            selected = _call_extract_selected(state)
            if selected:
                if getattr(state, "post_strip_check", False):
                    state.run_post_strip_check(selected)
                patch_text = _audits._relaxed_source_patch(state, selected)
                from_compiling_snapshot = bool(patch_text)
        except Exception:
            patch_text = ""
        if not patch_text:
            state._restore_snapshot(cur_snap)

    if not patch_text:
        return ""

    selected = _call_extract_selected(state)
    hygiene = state.diff_hygiene_report(selected) if selected and hasattr(state, "diff_hygiene_report") else {}
    scratch = set(hygiene.get("scratch_files") or [])
    if scratch:
        selected = _strip_scratch_files_from_selected(state, selected, scratch)
        patch_text = _audits._relaxed_source_patch(state, selected) if selected else ""
        if not patch_text:
            state.patch = ""
            return ""
        hygiene = state.diff_hygiene_report(selected)

    if _audits._detect_preexisting_test_conflicts(patch_text, state, issue_contract):
        selected, stripped_patch = _strip_inline_test_edits_for_fallback(state, issue_contract or {}, selected, trace=trace)
        if stripped_patch:
            patch_text = stripped_patch
            hygiene = state.diff_hygiene_report(selected) if selected and hasattr(state, "diff_hygiene_report") else {}

    hygiene_conflicts: list[str] = []
    if hygiene.get("added_dbg_lines"):
        hygiene_conflicts.append("added_dbg_lines")
    if _audits._detect_added_inline_tests(patch_text):
        hygiene_conflicts.append("added_inline_tests")
    if _audits._detect_preexisting_test_conflicts(patch_text, state, issue_contract):
        hygiene_conflicts.append("preexisting_test_conflict")
        setattr(state, "_fallback_blocked_regression", True)
        state.patch = ""
        if trace:
            trace.record("degraded_fallback_rejected", reason="unverified_preexisting_test_conflict")
        return ""
    if _audits._detect_non_substantive_patch(patch_text, selected, issue_contract, state=state):
        if not hygiene_conflicts:
            setattr(state, "_fallback_blocked_regression", True)
        state.patch = ""
        if trace:
            trace.record(
                "degraded_fallback_rejected",
                reason="hygiene_or_test_isolation_conflict" if hygiene_conflicts else "non_substantive_patch",
            )
        return ""

    qa_hist = (blackboard or {}).get("qa_history") or []
    last_qa = qa_hist[-1] if qa_hist else {}
    last_qa_decision = str(last_qa.get("decision") or "")
    verification_label = (
        "compiling_snapshot" if from_compiling_snapshot
        else "unverified_after_qa_reject" if last_qa_decision == "REJECT"
        else "unverified_partial"
    )
    if trace:
        trace.record(
            "auto_submit_degraded",
            patch=patch_text,
            unverified_compiling=from_compiling_snapshot,
            last_qa_decision=last_qa_decision or None,
            last_qa_objections=list(last_qa.get("objections") or [])[:4],
            verification=verification_label,
            hygiene_conflicts=hygiene_conflicts,
        )
    return patch_text
