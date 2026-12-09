"""Zero-copy stateful view helpers over plain orchestration blackboard and activity dicts."""

from __future__ import annotations

from typing import Any


DET_QA_ROUND_COUNTER_KEYS: tuple[str, ...] = (
    "_det_qa_round_retries",
    "_det_qa_api_retries",
    "_det_qa_no_edit_retries",
    "_det_qa_non_sub_retries",
    "_det_qa_compile_retries",
)


def reset_det_qa_round_counters(blackboard: dict[str, Any]) -> None:
    """Reset per-round deterministic QA retry counters on replan/relocalize or Verifier rejection."""
    for key in DET_QA_ROUND_COUNTER_KEYS:
        blackboard[key] = 0
    blackboard.pop("_det_qa_last_fail_sig", None)


def reset_localization_on_navigator_fallback(
    blackboard: dict[str, Any],
    nav_activity: dict[str, Any],
) -> None:
    """Clear pre-seeded direct-entry CKG artifacts when initial routing falls back to Navigator."""
    blackboard["localization"] = None
    blackboard["_direct_fixer_entry"] = False
    blackboard["shared_read_excerpts"] = {}
    blackboard.pop("ckg_impact_consumers", None)
    blackboard["sibling_contracts"] = {"sibling_impls": [], "test_contracts": []}
    blackboard["sibling_contracts_text"] = ""
    nav_activity["files_read"] = []
    nav_activity["read_excerpts"] = {}


def update_reduced_tests_snapshot(
    blackboard: dict[str, Any],
    sel_tests: dict[str, Any] | None,
) -> None:
    """Store a bounded slice test-selection summary on `blackboard['reduced_tests']`."""
    if not sel_tests:
        return
    blackboard["reduced_tests"] = {
        "slice_symbols": (sel_tests.get("slice_symbols") or [])[:32],
        "direct_count": len(sel_tests.get("direct_tests") or []),
        "impact_count": len(sel_tests.get("impact_tests") or []),
        "direct_tests": (sel_tests.get("direct_tests") or [])[:12],
        "impact_tests": (sel_tests.get("impact_tests") or [])[:12],
        "recommended_targets": (sel_tests.get("recommended_targets") or [])[:8],
    }


def get_candidate_chains(blackboard: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return candidate fault chains from the current localization bundle."""
    loc = (blackboard or {}).get("localization") or {}
    return list(loc.get("candidate_chains") or loc.get("ckg_suggested_chains") or ())
