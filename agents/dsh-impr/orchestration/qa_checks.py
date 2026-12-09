"""Deterministic QA gate facade re-exporting static audits, fallback recovery, and main QA runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any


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
_tools_helpers = _load_locate_module("tools.py")
_syntax_hygiene = _load_locate_module("patching/syntax_hygiene.py")
_audits = _load_locate_module("orchestration/qa/static_audits.py")
_recovery = _load_locate_module("orchestration/qa/fallback_recovery.py")

_TRIVIAL_BACKTICKS = _common._TRIVIAL_BACKTICKS
_is_non_prod_path = _common.is_non_prod_path
_inline_test_line_ranges = _tools_helpers.inline_test_line_ranges
_touched_line_hits_inline_tests = _tools_helpers.touched_line_hits_inline_tests
_is_env_dependency_blocker = _tools_helpers.is_env_dependency_blocker
_find_unmodified_sibling_patterns = _tools_helpers.find_unmodified_sibling_patterns
_contract_allows_untouched_inline_test_break = _syntax_hygiene._contract_allows_untouched_inline_test_break

_extract_selected_source_paths = _common.extract_selected_source_paths
_call_extract_selected = _common.call_extract_selected
_relaxed_source_patch = _audits._relaxed_source_patch
_normalize_api_symbol = _audits._normalize_api_symbol
_check_missing_contract_apis = _audits._check_missing_contract_apis
_detect_same_file_sibling_patterns = _audits._detect_same_file_sibling_patterns
_find_macro_rules_spans = _audits._find_macro_rules_spans
_extract_chunk_edited_lines = _audits._extract_chunk_edited_lines
_patch_touches_macro_rules = _audits._patch_touches_macro_rules
_diff_adds_public_api = _audits._diff_adds_public_api
_detect_added_inline_tests = _audits._detect_added_inline_tests
_detect_modified_inline_tests = _audits._detect_modified_inline_tests
_patch_file_changes = _audits._patch_file_changes
_patch_hunks = _audits._patch_hunks
_is_documentation_path = _audits._is_documentation_path
_is_preexisting_test_path = _audits._is_preexisting_test_path
_rust_line_is_non_substantive = _audits._rust_line_is_non_substantive
_issue_allows_test_or_doc_changes = _audits._issue_allows_test_or_doc_changes
_detect_non_substantive_patch = _audits._detect_non_substantive_patch
_documentation_only_patch = _audits._documentation_only_patch
_detect_preexisting_test_conflicts = _audits._detect_preexisting_test_conflicts
_classify_smoke_failure = _audits._classify_smoke_failure
_smoke_gate_report = _audits._smoke_gate_report
_activity_inspected_paths = _audits._activity_inspected_paths
_cites_inline_test_line = _audits._cites_inline_test_line
_submission_gate_report = _audits._submission_gate_report
_plan_conflict_explanation_has_issue_basis = _audits._plan_conflict_explanation_has_issue_basis
_find_untested_integration_targets = _audits._find_untested_integration_targets
_find_related_existing_tests = _audits._find_related_existing_tests

_synthesize_ordered_edits_from_chains = _recovery._synthesize_ordered_edits_from_chains
_restore_inline_test_regions = _recovery._restore_inline_test_regions
_strip_inline_test_edits_for_fallback = _recovery._strip_inline_test_edits_for_fallback
_clean_and_audit_fallback_patch = _recovery._clean_and_audit_fallback_patch
_current_revision_has_code_regression = _recovery._current_revision_has_code_regression
_try_degraded_patch_fallback = _recovery._try_degraded_patch_fallback


def run_deterministic_qa_checks(
    state: Any, issue_contract: dict[str, Any],
    repair_plan: dict[str, Any] | None = None,
    blackboard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect verification findings without blocking a non-empty source patch."""
    changed = state.changed_paths()
    selected = _call_extract_selected(state)
    if not changed or not selected:
        return {"ok": False, "reason": "No production source changes were made."}

    warnings = []
    documentation_only = _documentation_only_patch(state, issue_contract)

    hygiene = state.diff_hygiene_report(selected)
    if hygiene.get("added_dbg_lines"):
        warnings.append(f"Debug macro dbg!(...) left in patch: {hygiene['added_dbg_lines']}")
    if hygiene.get("scratch_files"):
        warnings.append(f"Temporary helper/scratch files left in repository: {hygiene['scratch_files']}")

    patch_text = hygiene.get("patch", "")
    if not patch_text:
        return {"ok": False, "reason": "No non-empty source patch was generated."}

    # Pre-Cargo fast-fail: run zero-compilation static checks before expensive post-strip / smoke runs.
    pre_submission_gate = _submission_gate_report(state, issue_contract, patch_text, selected, [])
    if pre_submission_gate["blocking"]:
        return {"ok": False, "reason": "Submission gate failed: " + "; ".join(pre_submission_gate["blocking"])}
    missing_apis = _check_missing_contract_apis(issue_contract, patch_text, state, repair_plan=repair_plan)
    sibling_pattern_matches = _detect_same_file_sibling_patterns(state, selected)
    if isinstance(blackboard, dict) and not blackboard.get("_in_rescue_or_low_budget_qa"):
        pre_missing_retry = bool(missing_apis and int(blackboard.get("_det_qa_api_retries") or 0) < 2)
        if pre_missing_retry:
            return {
                "ok": True,
                "selected": selected,
                "hygiene": hygiene,
                "documentation_only": documentation_only,
                "missing_contract_apis": missing_apis,
                "added_inline_tests": [],
                "modified_inline_tests": [],
                "existing_test_failures": [],
                "existing_test_smoke": [],
                "existing_test_smoke_labels": [],
                "post_strip_status": "skipped_pre_cargo",
                "submission_gate_warnings": list(warnings),
                "untouched_referenced_files": [],
                "untested_integration_targets": [],
                "related_existing_tests": [],
                "executed_test_targets": list(getattr(state, "_executed_test_targets", []) or []),
                "sibling_pattern_matches": sibling_pattern_matches,
            }

    post_strip_status = "not_run"
    if state.post_strip_check:
        try:
            post_strip = state.run_post_strip_check(selected) or {}
            post_strip_status = post_strip.get("status", "completed_without_reported_error")
            warnings.extend(post_strip.get("warnings", []))
        except Exception as exc:
            return {"ok": False, "reason": f"Post-strip check failed: {exc}"}

    smoke_results = []
    if hasattr(state, "run_existing_test_smoke"):
        try:
            smoke_results = state.run_existing_test_smoke(selected)
        except Exception as exc:
            smoke_results = [{"target": "existing-test-smoke", "status": "error", "details": str(exc)}]

    added_inline_tests = _detect_added_inline_tests(patch_text)
    if added_inline_tests:
        warnings.append(f"Inline tests added in production source files: {added_inline_tests}")
    modified_inline_tests = _detect_modified_inline_tests(patch_text, state=state)
    signals = issue_contract.get("signals") or {}
    if modified_inline_tests and (
        signals.get("mentions_new_api")
        or signals.get("mentions_cli_or_additive_flag")
        or issue_contract.get("new_api_candidates")
        or (repair_plan or {}).get("api_checklist")
    ):
        warnings.append(f"Modified existing inline tests in production source files: {modified_inline_tests}")

    submission_gate = _submission_gate_report(state, issue_contract, patch_text, selected, smoke_results)
    if submission_gate["blocking"]:
        return {"ok": False, "reason": "Submission gate failed: " + "; ".join(submission_gate["blocking"])}
    warnings.extend(submission_gate["warnings"])

    current_rev = getattr(state, "_revision", None)
    existing_failures = [
        dict(x) for x in getattr(state, "_existing_test_failures", [])
        if (current_rev is None or x.get("observed_revision") in (None, current_rev))
        and not (
            str(x.get("baseline_status") or "").lower() == "failed"
            and not (x.get("new_failed_tests") or [])
        )
    ]
    existing_failures.extend(
        item for item in smoke_results
        if item.get("status") == "failed"
        and _classify_smoke_failure(item) not in ("environment", "untouched_inline_test")
        and not (
            str(item.get("baseline_status") or "").lower() == "failed"
            and not (item.get("new_failed_tests") or [])
        )
    )
    root_res = state.root.resolve()
    selected_set = {p.as_posix() for p in selected}
    issue_txt_qa = str(getattr(state, "_issue_text", "") or "")
    non_diag_issue_qa = re.sub(r"(?m)^\s*-->\s*.*$", "", issue_txt_qa) if issue_txt_qa else ""
    has_non_facade_edit = any(
        Path(p).suffix == ".rs" and Path(p).name not in ("lib.rs", "main.rs", "mod.rs")
        for p in selected_set
    )
    untouched_ref_files = []
    for rf in (issue_contract.get("referenced_files") or []):
        if rf in selected_set or not (root_res / rf).is_file():
            continue
        if (
            has_non_facade_edit
            and Path(str(rf)).name in ("lib.rs", "main.rs")
            and issue_txt_qa
            and re.search(rf"-->\s*(?:\./)?{re.escape(str(rf))}(?::\d+|$)", issue_txt_qa)
            and str(rf) not in non_diag_issue_qa
        ):
            continue
        untouched_ref_files.append(rf)
    untested_integration_targets = _find_untested_integration_targets(state, selected, smoke_results=smoke_results)
    related_existing_tests = _find_related_existing_tests(state, patch_text)

    return {
        "ok": True,
        "selected": selected,
        "hygiene": hygiene,
        "documentation_only": documentation_only,
        "missing_contract_apis": missing_apis,
        "added_inline_tests": added_inline_tests,
        "modified_inline_tests": modified_inline_tests,
        "existing_test_failures": existing_failures,
        "existing_test_smoke": smoke_results,
        "existing_test_smoke_labels": [
            {
                "target": item.get("target"),
                "label": item.get("baseline_label"),
                "classification": item.get("classification"),
                "baseline_status": item.get("baseline_status"),
            }
            for item in (smoke_results or [])
            if item.get("baseline_label")
        ],
        "post_strip_status": post_strip_status,
        "submission_gate_warnings": warnings,
        "untouched_referenced_files": untouched_ref_files,
        "untested_integration_targets": untested_integration_targets,
        "related_existing_tests": related_existing_tests,
        "executed_test_targets": list(getattr(state, "_executed_test_targets", []) or []),
        "sibling_pattern_matches": sibling_pattern_matches,
        "breaking_contract_isolation_proof": dict(getattr(state, "_last_isolation_proof", None) or {}),
    }


_hooks.register_layer(
    globals(),
    [
        "_extract_selected_source_paths",
        "run_deterministic_qa_checks",
        "_diff_adds_public_api",
        "_find_untested_integration_targets",
        "_check_missing_contract_apis",
        "_patch_touches_macro_rules",
        "_strip_inline_test_edits_for_fallback",
    ],
)
