"""Edit/compile/test watchdog, budget notices, diff hygiene report, and untouched-test detection."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location(
        "_dsh_impr_loader", Path(__file__).resolve().parents[2] / "_loader.py"
    )
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_config_mod = _loader.load_locate_module("config.py")
_syntax = _loader.load_locate_module("patching/syntax_hygiene.py")
_cargo_support = _loader.load_locate_module("patching/cargo_support.py")
_sandbox_mod = _loader.load_locate_module("patching/state/sandbox.py")

_CFG = _config_mod.DEFAULT_CONFIG
_LIFETIME_ERROR_CODES = _CFG.errors.lifetime_unit_codes
_COMPILER_SUMMARY_MSG_RE = _syntax._COMPILER_SUMMARY_MSG_RE
_loc_in_untouched_tests = _syntax._loc_in_untouched_tests
_normalize_rel_path = _cargo_support.normalize_rel_path
_extract_primary_span_files = _cargo_support.extract_primary_span_files
_is_unreferenced_new_artifact = _sandbox_mod.is_unreferenced_new_artifact


def record_edit_outcome(state: Any, path_key: str, success: bool) -> str:
    with state._lock:
        if success:
            state._consecutive_edit_failures.pop(path_key, None)
            return ""
        count = state._consecutive_edit_failures.get(path_key, 0) + 1
        state._consecutive_edit_failures[path_key] = count
        if count >= 2:
            return (
                f"\n[Recovery notice: {count} consecutive edit failures on '{path_key}'. "
                f"Call read_file('{path_key}', start_line=..., end_line=...) to verify exact lines, "
                "or use revert_file / checkpoint(action='restore').]"
            )
        return ""


def set_budget(state: Any, client, warning_threshold: int | None = None) -> None:
    with state._lock:
        state._budget_client = client
        if warning_threshold is not None:
            state._budget_warning_threshold = warning_threshold
        elif getattr(client, "max_calls", None) is not None:
            max_calls = client.max_calls
            default_thresh = _CFG.patching.budget_warning_threshold
            state._budget_warning_threshold = min(default_thresh, max(2, max_calls // 4)) if max_calls < 20 else default_thresh


def remaining_api_calls(state: Any) -> int | None:
    client = state._budget_client
    if client is None or getattr(client, "max_calls", None) is None:
        return None
    remaining = getattr(client, "remaining_calls", None)
    if isinstance(remaining, int):
        return remaining
    calls = getattr(client, "_calls", 0)
    return max(0, client.max_calls - calls)


def budget_notice(state: Any) -> str | None:
    role = getattr(state, "_active_role", None)
    remaining = state.remaining_api_calls()
    if remaining is not None and remaining <= state._budget_warning_threshold:
        with state._lock:
            if state._submit_hint_override:
                if callable(state._submit_hint_override):
                    hint_text = state._submit_hint_override(state, remaining)
                    if hint_text:
                        return f"[Budget notice: {remaining} API call(s) remaining. {hint_text}]"
                else:
                    return f"[Budget notice: {remaining} API call(s) remaining. {state._submit_hint_override}]"
            role_hints = {
                "navigator": "Call submit_localization_bundle(...) soon.",
                "suggester": "Call submit_repair_plan(...) soon.",
                "fixer": "Finish edits, run required cargo_test checks, and call submit_for_qa(summary=...) soon.",
                "verifier": "Call submit_qa_decision('APPROVE' or 'REJECT', ...) soon.",
            }
            if role in role_hints:
                return f"[Budget notice: {remaining} API call(s) remaining. {role_hints[role]}]"
            return (
                f"[Budget notice: {remaining} API call(s) remaining. "
                "Finish edits, run required cargo_test checks, and call generate_patch soon.]"
            )
    with state._lock:
        if (
            role is None
            and state._read_only_calls >= _CFG.patching.read_only_warning_calls
            and not state.changed_paths()
        ):
            return (
                f"[Exploration notice: {state._read_only_calls} read/search calls made without an edit yet. "
                "Synthesize findings and start minimal production edits via edit_file soon.]"
            )
    return None


def reset_stuck_counters(state: Any) -> None:
    with state._lock:
        state._consecutive_same_check_errors = 0
        state._last_check_sig = None
        state._last_check_rev = -1
        state._consecutive_same_test_failures = 0
        state._last_test_fail_sig = None
        state._last_test_fail_rev = -1
        state._failed_prod_states.clear()
        state._check_sig_history.clear()
        state._check_error_trend.clear()
        state._oscillation_hits = 0
        state._compile_divergence_streak = 0
        state._last_oscillation_rev = -1


def stuck_status(state: Any) -> dict:
    with state._lock:
        return {
            "compile_repeats": state._consecutive_same_check_errors,
            "test_repeats": state._consecutive_same_test_failures,
            "oscillation_hits": state._oscillation_hits,
            "compile_divergence_streak": state._compile_divergence_streak,
            "last_check_errors": list(state._last_check_diagnostics[:5]),
            "last_test_failure": dict(state._last_test_failure_info),
            "current_revision": state._revision,
        }


def prod_state_digest(state: Any) -> str | None:
    """Compute a deterministic digest of current workspace changes."""
    root = state.root.resolve()
    prod_paths = sorted(state.changed_paths(), key=lambda p: p.as_posix())
    if not prod_paths:
        return None
    h = hashlib.sha256()
    for rel in prod_paths:
        h.update(rel.as_posix().encode("utf-8", errors="replace"))
        h.update(b"\0")
        fpath = root / rel
        if fpath.is_file():
            raw = fpath.read_bytes()
            h.update(hashlib.sha256(raw).digest())
        else:
            h.update(b"<deleted>")
    return h.hexdigest()[:20]


def record_watchdog_oscillation(state: Any, kind: str, sig: Any) -> str | None:
    """Detect A->B->A code-state or diagnostic-signature oscillation across edit revisions."""
    prev_rev: int | None = None
    digest = state._prod_state_digest()
    if digest is not None:
        key = (kind, digest)
        prev = state._failed_prod_states.get(key)
        if prev is not None and prev.get("last_rev") != state._revision:
            prev_rev = int(prev["last_rev"])
            prev["last_rev"] = state._revision
            prev["count"] = int(prev.get("count", 1)) + 1
        elif prev is None:
            if len(state._failed_prod_states) >= 24:
                oldest_k = min(
                    state._failed_prod_states,
                    key=lambda k: int(state._failed_prod_states[k].get("last_rev", 0)),
                )
                state._failed_prod_states.pop(oldest_k, None)
            state._failed_prod_states[key] = {"last_rev": state._revision, "count": 1}

    if kind == "compile":
        if not state._check_sig_history or state._check_sig_history[-1][0] != state._revision:
            state._check_sig_history.append((state._revision, sig))
            if len(state._check_sig_history) > 8:
                del state._check_sig_history[:-8]
        if (
            prev_rev is None
            and len(state._check_sig_history) >= 3
            and state._check_sig_history[-1][1] == state._check_sig_history[-3][1]
            and state._check_sig_history[-1][1] != state._check_sig_history[-2][1]
        ):
            prev_rev = state._check_sig_history[-3][0]

    if prev_rev is not None and state._revision != state._last_oscillation_rev:
        state._oscillation_hits += 1
        state._last_oscillation_rev = state._revision
        return (
            f"Watchdog oscillation warning: returned to a previously failed {kind} state/signature "
            f"from revision {prev_rev} (cycle #{state._oscillation_hits}). Stop toggling the same approach; "
            "inspect callers/types or restore a clean checkpoint and switch strategy."
        )
    return None


def diff_hygiene_report(state: Any, selected_paths=None) -> dict:
    with state._lock:
        root = state.root.resolve()
        changed = state.changed_paths()
        source_candidates = list(changed) if selected_paths is None else list(selected_paths)
        scratch_files = [
            p_obj.as_posix()
            for p_obj in source_candidates
            if state.originals.get(p_obj) is None and _is_unreferenced_new_artifact(state, p_obj)
        ]
        patch_text = state.build_patch(source_candidates) if source_candidates else ""
        added_dbg = [
            line[1:].strip() for line in patch_text.splitlines()
            if line.startswith("+") and not line.startswith("+++") and "dbg!(" in line
        ]
        return {
            "source_files": [p.as_posix() for p in source_candidates],
            "scratch_files": scratch_files,
            "added_dbg_lines": added_dbg[:5],
            "patch": patch_text,
        }


def record_lifetime_error(state: Any, paths, code: str) -> None:
    norm_code = str(code or "").strip()
    if norm_code not in _LIFETIME_ERROR_CODES:
        return
    root_dir = state.root.resolve()
    with state._lock:
        for raw in paths or ():
            if not raw:
                continue
            p_str = _normalize_rel_path(raw)
            try:
                p_obj = Path(str(raw))
                if p_obj.is_absolute():
                    p_str = p_obj.resolve().relative_to(root_dir).as_posix()
            except (OSError, ValueError):
                pass
            if p_str:
                state._lifetime_error_files.setdefault(p_str, set()).add(norm_code)


def lifetime_error_files(state: Any) -> dict[str, list[str]]:
    with state._lock:
        return {k: sorted(v) for k, v in state._lifetime_error_files.items() if v}


def is_untouched_test_only_diagnostics(state: Any, diagnostics: list[dict]) -> bool:
    """Return True when all cargo_check error diagnostics satisfy contract-scoped untouched-test isolation."""
    if not diagnostics:
        return False
    root_dir = state.root.resolve()
    compat_mode = str(getattr(state, "_test_compat_mode", "contract_scoped") or "contract_scoped")
    with state._lock:
        proof = _syntax.evaluate_untouched_test_isolation_proof(
            root_dir,
            diagnostics,
            state.originals,
            contract=state._issue_contract or None,
            issue_text=state._issue_text,
            compat_mode=compat_mode,
            ckg=getattr(state, "ckg", None),
        )
        state._last_isolation_proof = proof
        return bool(proof.get("allowed"))


def record_check_result(state: Any, exit_code: int, diagnostics: list[dict]) -> str | None:
    with state._lock:
        errors = [d for d in diagnostics if d.get("level") == "error"]
        isolated_ok = bool(exit_code != 0 and errors and is_untouched_test_only_diagnostics(state, errors))
        state._last_check_diagnostics = errors[:5] if exit_code != 0 else []
        if exit_code != 0 and errors:
            if isolated_ok:
                state._consecutive_same_check_errors = 0
                state._last_check_sig = None
                state._compile_divergence_streak = 0
                return None
            has_impl_mismatch = any(_syntax.diag_is_impl_trait_mismatch(err) for err in errors)
            edited_prod = {
                p.as_posix() for p in state.changed_paths()
                if not p.as_posix().startswith("tests/")
            }
            root_dir = state.root.resolve()
            for err in errors:
                ecode = str(err.get("code") or "").strip()
                if ecode in _LIFETIME_ERROR_CODES and not has_impl_mismatch:
                    span_files = [
                        fn for fn in _extract_primary_span_files(err, root_dir=root_dir)
                        if not edited_prod or fn in edited_prod
                    ]
                    if span_files:
                        state.record_lifetime_error(span_files, ecode)
            sig = tuple(sorted(
                (
                    d.get("code") or "",
                    ((d.get("spans") or [{}])[0].get("file_name") or ""),
                    (d.get("message") or "")[:80],
                )
                for d in errors[:3]
            ))
            if sig == state._last_check_sig:
                if state._revision != state._last_check_rev:
                    state._consecutive_same_check_errors += 1
            else:
                state._consecutive_same_check_errors = 1
            state._last_check_sig = sig
            state._last_check_rev = state._revision
            err_count = len(errors)
            err_files = len({
                ((d.get("spans") or [{}])[0].get("file_name") or "")
                for d in errors
            })
            if not state._check_error_trend or state._check_error_trend[-1][0] != state._revision:
                if state._check_error_trend:
                    _, prev_err_cnt, prev_err_files = state._check_error_trend[-1]
                    worsened = err_count > prev_err_cnt or (
                        err_count == prev_err_cnt and err_files > prev_err_files
                    )
                    state._compile_divergence_streak = (state._compile_divergence_streak + 1) if worsened else 0
                state._check_error_trend.append((state._revision, err_count, err_files))
                if len(state._check_error_trend) > 6:
                    del state._check_error_trend[:-6]
            osc_warn = state._record_watchdog_oscillation("compile", sig)
            div_warn = (
                f"Watchdog divergence warning: compiler errors worsened over "
                f"{state._compile_divergence_streak + 1} consecutive edit revisions "
                f"({err_count} error(s) across {err_files} file(s)). Consider restoring a checkpoint or changing approach."
                if state._compile_divergence_streak >= 2
                else None
            )
            warnings: list[str] = []
            if state._consecutive_same_check_errors >= 2:
                cat = errors[0].get("category", "other")
                if cat in ("trait_bound", "type_mismatch", "lifetime", "borrow_conflict"):
                    warnings.append(
                        f"Strategy warning: the same compiler error persisted across {state._consecutive_same_check_errors} edit revisions. "
                        "Stop applying local fixes at the error line; use rust_symbols(callers=True/references=True) "
                        "to inspect callers, trait bounds, and type definitions, or restore a checkpoint and change approach."
                    )
                else:
                    warnings.append(
                        f"Strategy warning: the same compiler error persisted across {state._consecutive_same_check_errors} edit revisions. "
                        "Re-examine your root cause hypothesis or restore a checkpoint before making further edits."
                    )
            if osc_warn:
                warnings.append(osc_warn)
            if div_warn:
                warnings.append(div_warn)
            if warnings:
                return "\n".join(warnings)
        elif exit_code == 0:
            state._consecutive_same_check_errors = 0
            state._last_check_sig = None
            state._check_sig_history.clear()
            state._check_error_trend.clear()
            state._compile_divergence_streak = 0
            state._oscillation_hits = 0
            state._last_oscillation_rev = -1
            state._maybe_capture_compiling_snapshot()
        return None


def record_test_result(
    state: Any,
    manifest_path: str,
    test_target: str,
    exit_code: int,
    failures: list[str],
    executed: int,
    compile_errors: list[dict],
    failure_details=None,
    selection=None,
) -> str | None:
    with state._lock:
        if exit_code == 0 and executed > 0:
            state._consecutive_same_test_failures = 0
            state._last_test_fail_sig = None
            state._oscillation_hits = 0
            state._last_oscillation_rev = -1
            previous = state._last_test_failure_info
            if (
                previous.get("manifest_path") == manifest_path
                and previous.get("test_target") == test_target
                and previous.get("selection", {}) == (selection or {})
            ):
                state._last_test_failure_info = {}
            return None
        if exit_code != 0:
            state._last_test_failure_info = {
                "manifest_path": manifest_path,
                "test_target": test_target,
                "failures": list(failures[:10]),
                "compile_errors": list((compile_errors or [])[:4]),
                "failure_details": list((failure_details or [])[:10]),
                "selection": dict(selection or {}),
                "observed_revision": state._revision,
            }
        if exit_code != 0 and failures:
            sig = (manifest_path, test_target, tuple(sorted(failures[:10])))
            if sig == state._last_test_fail_sig:
                if state._revision != state._last_test_fail_rev:
                    state._consecutive_same_test_failures += 1
            else:
                state._last_test_fail_sig = sig
                state._consecutive_same_test_failures = 1
            state._last_test_fail_rev = state._revision
            osc_warn = state._record_watchdog_oscillation("test", sig)
            warnings: list[str] = []
            if state._consecutive_same_test_failures >= 2:
                warnings.append(
                    f"Strategy warning: the same test failure(s) {list(failures[:5])} persisted across "
                    f"{state._consecutive_same_test_failures} edit revisions. Re-check the issue assumptions, "
                    "inspect runtime behavior or callers, or restore a checkpoint to try a different fix."
                )
            if osc_warn:
                warnings.append(osc_warn)
            if warnings:
                return "\n".join(warnings)
        elif exit_code != 0 and compile_errors and state._prod_state_digest() is not None:
            if not state.is_untouched_test_only_diagnostics(compile_errors):
                return state.record_check_result(exit_code, compile_errors)
        return None
