"""Handoff Pydantic schemas, role tool wrappers, guarded LLM invocation, and scheduled Fixer loop."""

from __future__ import annotations

import functools
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Literal

from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from pydantic import BaseModel, Field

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
_AutoEscalate = _contracts._AutoEscalate
_StageBudgetReached = _contracts._StageBudgetReached
_StageReserveReached = _contracts._StageReserveReached
_TRIVIAL_BACKTICKS = _contracts._TRIVIAL_BACKTICKS
_apply_task_kind_to_context = _contracts._apply_task_kind_to_context
_client_calls_made = _contracts._client_calls_made
_client_remaining_calls = _contracts._client_remaining_calls
_collect_horizontal_trait_scope = _contracts._collect_horizontal_trait_scope
_find_paired_sibling_files = _contracts._find_paired_sibling_files
_is_non_prod_path = _contracts._is_non_prod_path
_is_shared_lib_path = _contracts._is_shared_lib_path
_read_overlaps_cached = _contracts._read_overlaps_cached
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_cosil = _load_locate_module("orchestration/cosil.py")
_apply_nav_discard = _cosil._apply_nav_discard
_extract_suspect_rpitit_trait_files = _ctx._extract_suspect_rpitit_trait_files
_extract_trait_files_from_scope = _ctx._extract_trait_files_from_scope
_find_covering_read = _ctx._find_covering_read
_invalidate_cached_path = _ctx._invalidate_cached_path
_lifetime_counterevidence_files = _ctx._lifetime_counterevidence_files
_norm_locate_node = _cosil._norm_locate_node
_priority_paths_from_blackboard = _ctx._priority_paths_from_blackboard
_record_read_range = _ctx._record_read_range
_store_excerpt_with_priority = _ctx._store_excerpt_with_priority
_update_nav_frontier = _cosil._update_nav_frontier
_validate_and_align_chains = _ctx._validate_and_align_chains
_qa = _load_locate_module("orchestration/qa_checks.py")
_activity_inspected_paths = _qa._activity_inspected_paths
_documentation_only_patch = _qa._documentation_only_patch
_extract_selected_source_paths = _qa._extract_selected_source_paths
_normalize_api_symbol = _qa._normalize_api_symbol
_plan_conflict_explanation_has_issue_basis = _qa._plan_conflict_explanation_has_issue_basis
_rejection_only_targets_untouched_inline_tests = _qa._rejection_only_targets_untouched_inline_tests
_repair_units = _load_locate_module("repair_units.py")
RepairUnitSpec = _repair_units.RepairUnitSpec
_repair_candidates = _load_locate_module("repair_candidates.py")
RepairCandidate = _repair_candidates.RepairCandidate
_rust_slicer = _load_locate_module("rust_slicer.py")
_tools_helpers = _load_locate_module("tools.py")
_is_env_dependency_blocker = _tools_helpers.is_env_dependency_blocker


class ChainNode(BaseModel):
    path: str = Field(description="Repo-relative path")
    symbol: str = Field(default="", description="Symbol name")
    line_start: int = Field(default=1)
    line_end: int = Field(default=1)
    vis: str = Field(default="unknown", description="pub|pub(crate)|private")
    role: str = Field(default="candidate", description="entry_or_symptom|intermediate|root_candidate")
    evidence: str = Field(default="", description="Code or test evidence")


class FaultChain(BaseModel):
    chain_id: str = Field(default="C1")
    hypothesis: str = Field(description="Root-cause explanation")
    nodes: list[ChainNode] = Field(default_factory=list)


class EditStep(BaseModel):
    file: str = Field(description="Repo-relative path")
    symbol: str = Field(default="", description="Target symbol")
    line_range: str = Field(default="")
    action: str = Field(default="modify", description="modify|add|preserve")
    description: str = Field(description="Change required")
    rationale: str = Field(default="")


def _call_extract_selected(state: Any) -> list[Path]:
    return _call_hook("_extract_selected_source_paths", _extract_selected_source_paths, state)


def _call_run_role_agent(*args: Any, **kwargs: Any):
    return _call_hook("_run_role_agent", _run_role_agent, *args, **kwargs)


def _collect_regression_test_contents(state: Any, max_chars: int = 3000) -> str:
    root = state.root.resolve()
    parts: list[str] = []
    for rel, info in state.get_regression_targets().items():
        if info.get("is_in_module"):
            parts.append(f"[In-module test {info['name']} in {info['path'].as_posix()}]:\n{info.get('content', '')[:1200]}")
        else:
            fpath = root / info["path"]
            if fpath.is_file():
                try:
                    txt = fpath.read_text(encoding="utf-8", errors="replace")
                    parts.append(f"[{info['path'].as_posix()}]:\n{txt[:1500]}")
                except OSError:
                    pass
    out = "\n\n".join(parts)
    return out[:max_chars]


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
    candidate_tools = []
    if candidates and role == "suggester":
        @tool
        def request_candidate_comparison(
            trigger: str, reason: str, evidence_ids: list[str] | None = None,
            chain_ids: list[str] | None = None,
        ) -> str:
            """Request brief mechanism comparison on ambiguous chains or verification counterevidence."""
            if trigger == "ambiguous_chains":
                error = candidates.ambiguity(chain_ids or [], reason)
            elif trigger == "verification_counterevidence":
                error = candidates.counterevidence(reason, evidence_ids or [])
            elif trigger == "scope_growth":
                pending = candidates.data["pending"]
                error = None if pending and pending["kind"] == "scope_growth" else "No sustained scope growth observed by Coordinator."
            else:
                error = "Unknown trigger; ordinary complexity/compiler errors alone do not require a second mechanism."
            if error:
                return f"Error: {error}"
            return "Comparison gate opened. Call compare_repair_candidates, then submit only the selected detailed plan."

        candidate_tools.append(request_candidate_comparison)

        @tool
        def compare_repair_candidates(candidates_brief: list[RepairCandidate], next_check: str = "") -> str:
            """Compare two short causal mechanisms before picking one plan."""
            try:
                result = candidates.compare([c.model_dump() for c in candidates_brief], next_check=next_check)
            except ValueError as exc:
                return f"Error in candidate comparison: {exc}"
            return json.dumps(result, ensure_ascii=False)

        candidate_tools.append(compare_repair_candidates)

    if role == "navigator":
        @tool
        def submit_localization_bundle(
            summary: str,
            candidate_chains: list[FaultChain],
            reproduction_status: str = "not_reproduced",
            requested_apis: list[str] | None = None,
            new_public_apis: list[str] | None = None,
            task_kind: Literal["code", "docs_only", "test_update"] = "code",
            needs_architecture_planning: bool = False,
            notes: str = "",
            unresolved_chain_ids: list[str] | None = None,
            ambiguity_reason: str = "",
        ) -> str:
            """Hand off localization findings to Architect or Fixer."""
            chains_dict = [c.model_dump() for c in candidate_chains]
            if unresolved_chain_ids:
                ambiguous = [c for c in chains_dict if c["chain_id"] in unresolved_chain_ids]
                if len({c["chain_id"] for c in ambiguous}) < 2 or not ambiguity_reason.strip():
                    unresolved_chain_ids = []
                    ambiguity_reason = ""
            if (
                not chains_dict
                and int(activity.get("calls_remaining_in_stage", 2) or 0) > 1
            ):
                return (
                    "Error: candidate_chains cannot be empty. Inspect the source code and submit at least one "
                    "concrete production FaultChain node (path + symbol); do not close as 'already satisfied'."
                )
            norm_task_kind = _apply_task_kind_to_context(blackboard, state, task_kind)
            clean_new_apis: list[str] = []
            for raw_api in new_public_apis or []:
                tok = _normalize_api_symbol(raw_api) or str(raw_api or "").strip().strip("`")
                if tok and tok.lower() not in _TRIVIAL_BACKTICKS and tok not in clean_new_apis:
                    clean_new_apis.append(tok)
            if clean_new_apis and isinstance(blackboard, dict):
                ic_mut = blackboard.setdefault("issue_contract", {})
                merged_apis = list(dict.fromkeys(list(ic_mut.get("new_api_candidates") or []) + clean_new_apis))
                ic_mut["new_api_candidates"] = merged_apis[:10]
                ic_mut.setdefault("signals", {})["mentions_new_api"] = True
            has_explored = bool(
                activity.get("files_read")
                or activity.get("symbols_queried")
                or activity.get("files_inspected")
            )
            reg_targets_now = state.get_regression_targets() if (state is not None and hasattr(state, "get_regression_targets")) else {}
            is_docs_issue = norm_task_kind == "docs_only"
            rem_stage = int(activity.get("calls_remaining_in_stage", 0) or 0)
            is_lifetime_nav = (
                blackboard.get("scope_audit_mode") == "lifetime"
                or ((blackboard.get("issue_contract") or {}).get("signals") or {}).get("mentions_lifetime_cleanup")
            )
            if (
                getattr(state, "require_reproduction", False)
                and has_explored
                and not reg_targets_now
                and int(activity.get("wrt_calls", 0) or 0) == 0
                and not activity.get("_nav_repro_nudge_shown")
                and not blackboard.get("environment_blocker")
                and not is_docs_issue
                and not is_lifetime_nav
                and rem_stage >= 3
            ):
                activity["_nav_repro_nudge_shown"] = True
                return (
                    "Reproduction Notice: You have explored candidate code without calling write_regression_test yet. "
                    "Create ONE minimal temporary regression test with write_regression_test and run cargo_test to "
                    "observe Red/fail on the unpatched checkout (or record any blocker), then re-call submit_localization_bundle."
                )
            dyn_obs = _rust_slicer.extract_dynamic_observations(state)
            blackboard["dynamic_observations"] = dyn_obs
            ckg_nav = getattr(state, "ckg", None) if state is not None else None
            if (
                chains_dict
                and ckg_nav is not None
                and norm_task_kind == "code"
                and not is_docs_issue
                and not activity.get("_nav_scope_nudge_shown")
                and rem_stage >= 3
                and not blackboard.get("environment_blocker")
            ):
                submitted_prod = [
                    _norm_locate_node(str(n.get("path") or ""))
                    for ch in chains_dict
                    for n in (ch.get("nodes") or ())
                    if isinstance(n, dict) and n.get("path") and not _is_non_prod_path(str(n.get("path") or ""))
                ]
                seed_scope = submitted_prod or [
                    _norm_locate_node(str(p))
                    for p in (activity.get("files_read") or ())
                    if p and not _is_non_prod_path(str(p))
                ]
                h_scope = _collect_horizontal_trait_scope(
                    ckg_nav,
                    seed_scope,
                    str(blackboard.get("issue_text") or ""),
                    contract=blackboard.get("issue_contract"),
                    max_chars=900,
                )
                if h_scope.get("active"):
                    submitted_set = set(submitted_prod)
                    missing_traits = [p for p in (h_scope.get("trait_files") or ()) if p not in submitted_set]
                    missing_impls = [p for p in (h_scope.get("impl_files") or ()) if p not in submitted_set]
                    if missing_traits or missing_impls:
                        activity["_nav_scope_nudge_shown"] = True
                        parts_nudge: list[str] = []
                        if missing_traits:
                            parts_nudge.append(f"crate pub trait file(s): {missing_traits[:5]}")
                        if missing_impls:
                            parts_nudge.append(f"workspace impl file(s): {missing_impls[:5]}")
                        return (
                            "Horizontal Scope Notice: Issue involves trait/lifetime cleanup beyond the named struct. "
                            "Inspect " + "; ".join(parts_nudge) + " with search_code/read_file and include any "
                            "matching traits and workspace impls in candidate_chains before re-calling submit_localization_bundle."
                        )
            if not chains_dict and ckg_nav is not None:
                ic = blackboard.get("issue_contract") or {}
                issue_syms = list(ic.get("requested_symbols") or []) + list(ic.get("symbol_hints") or [])
                chains_dict = ckg_nav.build_fault_chains(
                    ic.get("requested_symbols", []),
                    seed_files=activity.get("files_read", [])[:4],
                    max_chains=3,
                    dynamic_hits=dyn_obs.get("frames"),
                    issue_symbols=issue_syms,
                )
            chains_dict = _validate_and_align_chains(chains_dict, state, blackboard)
            holder["done"] = True
            holder["payload"] = {
                "summary": summary,
                "candidate_chains": chains_dict[:3],
                "reproduction_status": reproduction_status,
                "requested_apis": requested_apis or blackboard["issue_contract"].get("requested_symbols", []),
                "new_public_apis": clean_new_apis[:10],
                "task_kind": norm_task_kind,
                "needs_architecture_planning": needs_architecture_planning,
                "notes": notes,
                "unresolved_chain_ids": unresolved_chain_ids or [],
                "ambiguity_reason": ambiguity_reason,
            }
            return "LocalizationBundle recorded. Handing off to next stage."

        return [submit_localization_bundle], holder

    if role == "suggester":
        @tool
        def submit_repair_plan(
            selected_chain_id: str,
            arbitration_rationale: str,
            ordered_edits: list[EditStep],
            rust_invariants: list[str] | None = None,
            api_checklist: list[str] | None = None,
            verification_targets: list[str] | None = None,
            forbidden_edits: list[str] | None = None,
            repair_units: list[RepairUnitSpec] | None = None,
            candidate_id: str = "",
        ) -> str:
            """Submit the Rust RepairPlan to the Fixer."""
            concrete_edits = [
                e for e in ordered_edits
                if (e.action or "modify").strip().lower() in ("modify", "add")
                and e.file
                and not _is_non_prod_path(e.file)
            ]
            if not concrete_edits:
                return (
                    "Error: ordered_edits must include at least one concrete 'modify' or 'add' "
                    "step targeting a production source file."
                )
            repo_root = Path(state.root).resolve() if (state is not None and getattr(state, "root", None)) else None
            if repo_root is not None:
                dir_targets = [
                    e.file for e in concrete_edits
                    if (repo_root / str(e.file).replace("\\", "/").lstrip("./")).is_dir()
                ]
                if dir_targets:
                    return (
                        f"Error: ordered_edits targets directory path(s) {dir_targets} instead of concrete source file paths. "
                        "Provide exact `.rs`/source file path(s)."
                    )
            if not getattr(state, "_allows_test_changes", False):
                bad_non_prod = [
                    e.file for e in ordered_edits
                    if (e.action or "modify").strip().lower() in ("modify", "add")
                    and e.file
                    and (_is_non_prod_path(e.file) or Path(str(e.file)).name == "Cargo.lock")
                ]
                if bad_non_prod:
                    return (
                        f"Error: ordered_edits/repair_units must NOT target tests/, benches/, or Cargo.lock ({bad_non_prod}). "
                        "Keep only production source files in ordered_edits; regression tests are created via write_regression_test."
                    )
                bad_inline_tests = [
                    f"{e.file}:{e.symbol}" for e in ordered_edits
                    if (e.action or "modify").strip().lower() in ("modify", "add")
                    and str(e.file or "").endswith(".rs")
                    and (
                        re.search(r"#\[(?:cfg\(test\)|test)\]", f"{e.symbol} {e.description}")
                        or (
                            (e.action or "modify").strip().lower() == "add"
                            and (
                                re.match(r"^(?:tests::|mod\s+tests?\b|test_[A-Za-z0-9_]+$)", str(e.symbol or "").strip())
                                or re.search(r"\b(?:unit|regression|inline)\s+tests?\b", f"{e.symbol} {e.description}", re.IGNORECASE)
                            )
                        )
                    )
                ]
                if bad_inline_tests:
                    return (
                        f"Error: ordered_edits must NOT schedule inline #[cfg(test)]/unit-test edits inside production .rs files ({bad_inline_tests}). "
                        "Keep only production code changes in ordered_edits and verify via write_regression_test."
                    )
            payload = {
                "action": "plan",
                "selected_chain_id": selected_chain_id,
                "arbitration_rationale": arbitration_rationale,
                "ordered_edits": [e.model_dump() for e in ordered_edits],
                "rust_invariants": rust_invariants or [],
                "api_checklist": api_checklist or [],
                "verification_targets": verification_targets or [],
                "forbidden_edits": forbidden_edits or [],
                "repair_units": [u.model_dump() for u in repair_units or []],
            }
            try:
                normalized_units = _repair_units.normalize_units(payload, [])
            except ValueError as exc:
                return f"Error in repair units: {exc}. Correct the plan and submit again."
            edit_paths = {str(e.file).replace("\\", "/").lstrip("./") for e in concrete_edits}
            read_now = _activity_inspected_paths(activity)
            rem_calls = activity.get("calls_remaining_in_stage")
            can_nudge = rem_calls is None or rem_calls > 2
            gate_issues: list[str] = []

            scope_mode = str(blackboard.get("scope_audit_mode") or "")
            scope_needs_nudge = False
            scope_focus_hint: list[str] = []
            missing_suspect_traits: list[str] = []
            unread_focus: list[str] = []
            if scope_mode:
                scope_txt = str(blackboard.get("horizontal_scope_text") or "")
                trait_files = _extract_trait_files_from_scope(scope_txt)
                suspect_trait_files = (
                    _extract_suspect_rpitit_trait_files(scope_txt, trait_files)
                    if scope_mode == "lifetime"
                    else []
                )
                lt_exempt = _lifetime_counterevidence_files(state, blackboard)
                missing_suspect_traits = [
                    f for f in suspect_trait_files
                    if f not in edit_paths and f not in lt_exempt
                ]
                sibling_or_shared = [
                    f for f in re.findall(r"^- ([^\s:]+):", scope_txt, re.MULTILINE)
                    if f not in edit_paths
                ]
                scope_needs_nudge = (
                    (scope_mode == "cross_binary" and not any(_is_shared_lib_path(p) for p in edit_paths))
                    or (
                        scope_mode == "lifetime"
                        and ((len(edit_paths) <= 1 and bool(trait_files)) or bool(missing_suspect_traits))
                    )
                )
                scope_focus_hint = (
                    list(dict.fromkeys(missing_suspect_traits + [f for f in trait_files if f not in edit_paths and f not in lt_exempt]))[:4]
                    if scope_mode == "lifetime"
                    else sibling_or_shared[:4]
                )
                required_reads = scope_focus_hint[:3]
                unread_focus = [f for f in required_reads if f not in read_now]
                bundled_units = (
                    [
                        u["unit_id"]
                        for u in normalized_units
                        if len([
                            st for st in suspect_trait_files
                            if st not in lt_exempt and st in (u.get("paths") or ())
                        ]) >= 2
                    ]
                    if scope_mode == "lifetime" and len([f for f in suspect_trait_files if f not in lt_exempt]) >= 2
                    else []
                )
                unit_missing_impls: list[str] = []
                if scope_mode == "lifetime":
                    trait_to_impls: dict[str, set[str]] = {}
                    trait_file_names: dict[str, set[str]] = {}
                    for ln in scope_txt.splitlines():
                        m_tr = re.match(r"^\s*-\s+([^\s:]+):\d+\s+\[suspect\]\s+\[(?:trait|fn)\]\s+.*?\bpub(?:\([^)]*\))?\s+trait\s+([A-Za-z_]\w*)", ln)
                        if m_tr:
                            tf_rel = m_tr.group(1).replace("\\", "/").lstrip("./")
                            trait_file_names.setdefault(tf_rel, set()).add(m_tr.group(2))
                    for ln in scope_txt.splitlines():
                        m_im = re.match(r"^\s*-\s+([^\s:]+):\d+\s+impl\s+([A-Za-z0-9_:<>]+)\s+for\s+", ln)
                        if m_im:
                            im_rel = m_im.group(1).replace("\\", "/").lstrip("./")
                            tr_leaf = m_im.group(2).split("::")[-1].split("<")[0].strip()
                            if tr_leaf and not _is_non_prod_path(im_rel):
                                trait_to_impls.setdefault(tr_leaf, set()).add(im_rel)
                    ckg_obj = getattr(state, "ckg", None)
                    all_trait_names = sorted({t for ts in trait_file_names.values() for t in ts})
                    if ckg_obj is not None and all_trait_names:
                        try:
                            for surf in _contracts._rust_impact._trait_impl_surfaces_many(ckg_obj, all_trait_names[:12], limit=24):
                                im_rel = str(surf.get("path") or "").replace("\\", "/").lstrip("./")
                                tr_leaf = str(surf.get("trait") or "").split("::")[-1].split("<")[0].strip()
                                if im_rel and tr_leaf and not _is_non_prod_path(im_rel):
                                    trait_to_impls.setdefault(tr_leaf, set()).add(im_rel)
                        except Exception:
                            pass
                    for u in normalized_units:
                        u_paths = {str(p).replace("\\", "/").lstrip("./") for p in (u.get("paths") or ())}
                        for tf in suspect_trait_files:
                            if tf in lt_exempt or tf not in u_paths:
                                continue
                            expected_impls = {
                                imp for tn in trait_file_names.get(tf, ())
                                for imp in trait_to_impls.get(tn, ())
                                if imp != tf and imp not in u_paths and imp not in lt_exempt
                            }
                            if expected_impls:
                                unit_missing_impls.append(f"{u['unit_id']} ({tf}) missing impls {sorted(expected_impls)[:4]}")
                if scope_needs_nudge:
                    if unread_focus:
                        gate_issues.append(
                            f"Scope Check Gate ({scope_mode}): unread flagged candidate(s) {unread_focus} "
                            f"(from {required_reads}). Inspect them with read_file "
                            "to include needed edits/shared helpers in ordered_edits or confirm no change is needed."
                        )
                    if scope_mode == "lifetime" and missing_suspect_traits:
                        gate_issues.append(
                            f"Scope Check Gate (lifetime): Horizontal Scope Inventory flagged [suspect] RPITIT pub trait "
                            f"file(s) {missing_suspect_traits[:4]}. In Rust, `-> impl Trait` / `async fn` implicitly captures "
                            "ALL elided input lifetimes, so explicit `'a` on `&'a self`/parameters is NOT needed to bind borrows "
                            "to the opaque future (it over-constrains callers). Include EACH of "
                            f"{missing_suspect_traits[:4]} (and its direct workspace `impl`s) in `ordered_edits` using "
                            "separate per-trait `repair_units`, unless `cargo_test(check_only=True)` failed with E0491/E0106/E0700 or `'lt` "
                            "appears inside a non-reference generic type argument (e.g. `SavedAsset<'a, _>`)."
                        )
                    if not unread_focus and not missing_suspect_traits:
                        missing_hint = f" Untouched crate/sibling candidates: {required_reads}." if required_reads else ""
                        if scope_mode == "cross_binary":
                            scope_guidance = (
                                "Inspect ALL listed candidates in `Horizontal Scope Inventory`—if another subcommand/binary "
                                "repeats the same logic or shares the behavior, extract shared logic into a shared library "
                                "module (`lib.rs`, `manifest.rs`, `metadata.rs`, etc.) and update matching binaries."
                            )
                        else:
                            scope_guidance = (
                                "Inspect `Horizontal Scope Inventory`—if a sibling trait/public API should also be updated, "
                                "include it in ordered_edits or explain why the single target is complete."
                            )
                        gate_issues.append(
                            f"Scope Check Notice ({scope_mode}): ordered_edits currently targets only {sorted(edit_paths)}."
                            f"{missing_hint} {scope_guidance}"
                        )
                if bundled_units:
                    gate_issues.append(
                        f"Scope Check Gate (lifetime units): repair_unit(s) {bundled_units} bundle multiple "
                        "[suspect] RPITIT pub trait files together. Split EACH `[suspect]` pub trait file (with its "
                        "direct workspace `impl`s) into its OWN independent `repair_unit` with disjoint dependencies."
                    )
                if unit_missing_impls:
                    gate_issues.append(
                        f"Scope Check Gate (lifetime impls): {unit_missing_impls}. Keep each `[suspect]` RPITIT "
                        "`pub trait` file TOGETHER with its direct workspace `impl` files in the SAME `repair_unit` "
                        "so trait and impl signatures compile atomically without transient E0195/E0491 mismatches."
                    )

            all_plan_paths = {str(e.file).replace("\\", "/").lstrip("./") for e in ordered_edits if e.file}
            loc_chains = (blackboard.get("localization") or {}).get("candidate_chains") or []
            nav_companions: list[str] = []
            nav_additive_candidates: list[str] = []
            for ch in loc_chains:
                for node in ch.get("nodes") or []:
                    np = str(node.get("path") or "").replace("\\", "/").lstrip("./")
                    if not np or _is_non_prod_path(np):
                        continue
                    nrole = str(node.get("role") or "").strip().lower()
                    nbasename = Path(np).name.lower()
                    if nrole in ("root_candidate", "modify") or nbasename in ("lib.rs", "mod.rs", "cargo.toml", "build.rs"):
                        if np not in all_plan_paths and np not in nav_companions:
                            nav_companions.append(np)
                        if np not in edit_paths and np not in nav_additive_candidates:
                            nav_additive_candidates.append(np)
            for sib_rel in _find_paired_sibling_files(getattr(state, "root", None), sorted(edit_paths), exclude=all_plan_paths):
                if sib_rel not in nav_companions:
                    nav_companions.append(sib_rel)
            paired_additive = _find_paired_sibling_files(getattr(state, "root", None), sorted(edit_paths), exclude=edit_paths)
            companion_checklist: list[str] = []
            for cand in (
                nav_additive_candidates
                + missing_suspect_traits
                + list(blackboard.get("horizontal_sibling_candidates") or ())
                + paired_additive
                + list(blackboard.get("preserved_unplanned_paths") or ())
            ):
                norm_c = str(cand or "").replace("\\", "/").lstrip("./")
                if norm_c and not _is_non_prod_path(norm_c) and norm_c not in edit_paths and norm_c not in companion_checklist:
                    companion_checklist.append(norm_c)
            unread_comp = [c for c in nav_companions if c not in read_now]
            if unread_comp:
                gate_issues.append(
                    f"Companion File Notice: Navigator localized or paired with {nav_companions}, which are omitted from ordered_edits. "
                    "Inspect them before dropping: either add them to ordered_edits (modify/add) or include explicit action='preserve' steps with rationale."
                )

            can_nudge_now = can_nudge or (
                not unread_focus
                and not unread_comp
                and (rem_calls is None or rem_calls >= 1)
            )
            if gate_issues and can_nudge_now and not activity.get("_plan_gate_nudged"):
                activity["_plan_gate_nudged"] = True
                return "\n".join(gate_issues) + "\nResolve all item(s) above and re-call submit_repair_plan."

            if scope_mode and scope_needs_nudge and scope_focus_hint:
                blackboard["scope_dispute"] = {
                    "mode": scope_mode,
                    "plan_files": sorted(edit_paths),
                    "flagged": scope_focus_hint,
                    **({"suspect_traits": missing_suspect_traits} if missing_suspect_traits else {}),
                }
            else:
                blackboard.pop("scope_dispute", None)
            if nav_companions:
                blackboard["dropped_nav_companions"] = nav_companions
            else:
                blackboard.pop("dropped_nav_companions", None)
            payload["companion_checklist"] = companion_checklist[:8]
            if companion_checklist:
                blackboard["additive_companion_checklist"] = companion_checklist[:8]
            else:
                blackboard.pop("additive_companion_checklist", None)
            if candidates:
                error = candidates.plan_gate(payload, candidate_id)
                if error:
                    payload.setdefault("gate_warnings", []).append(error)
            loc_obj = blackboard.get("localization")
            if isinstance(loc_obj, dict) and loc_obj.get("candidate_chains"):
                chain_prod_paths = {
                    str(n.get("path") or "").replace("\\", "/").lstrip("./")
                    for ch in (loc_obj.get("candidate_chains") or [])
                    for n in (ch.get("nodes") or [])
                    if n.get("path") and not _is_non_prod_path(str(n.get("path") or ""))
                }
                if chain_prod_paths and edit_paths and not (chain_prod_paths & edit_paths):
                    loc_obj["candidate_chains"] = [{
                        "chain_id": str(payload.get("selected_chain_id") or "C1"),
                        "hypothesis": str(payload.get("arbitration_rationale") or "")[:300],
                        "nodes": [
                            {
                                "path": str(e.file).replace("\\", "/").lstrip("./"),
                                "symbol": str(e.symbol or "crate_root"),
                                "kind": "fn",
                                "role": "root_candidate",
                            }
                            for e in concrete_edits[:6]
                        ],
                    }]
            holder["done"] = True
            holder["payload"] = payload
            return "RepairPlan recorded. Handing off to Fixer."

        @tool
        def request_relocalization(reason: str) -> str:
            """Request Navigator to re-explore if all candidate chains are irrelevant to the issue."""
            if int(blackboard.get("suggester_relocalize_count") or 0) >= 1 or (
                int(blackboard.get("relocalize_count") or 0) >= 1 and blackboard.get("last_relocalize_unchanged")
            ):
                return (
                    "Error: relocalization was already attempted without uncovering new candidate chains/files. "
                    "Do NOT call request_relocalization again; call submit_repair_plan(...) with the best minimal edit on the current codebase."
                )
            blackboard["suggester_relocalize_count"] = int(blackboard.get("suggester_relocalize_count") or 0) + 1
            holder["done"] = True
            holder["payload"] = {"action": "relocalize", "reason": reason}
            return "Relocalization requested."

        @tool
        def release_locked_regression(name: str, reason: str) -> str:
            """Release the Red-phase lock on a factually wrong regression test (once per test)."""
            unlock = getattr(state, "unlock_regression", None)
            if not callable(unlock):
                return "Error: unlocking a locked regression test is not available in this session."
            result = unlock(name=name, reason=reason, approved_by="architect")
            if not result.get("ok"):
                return "Error: " + str(result.get("error", "unlock refused"))
            unlock_entry = {
                "name": result.get("unlocked", name),
                "path": result.get("path", ""),
                "reason": result.get("reason", reason),
            }
            activity.setdefault("unlocked_regressions", []).append(unlock_entry)
            holder["done"] = True
            holder["payload"] = {
                "action": "unlock",
                "unlocked": unlock_entry["name"],
                "path": unlock_entry["path"],
                "reason": unlock_entry["reason"],
            }
            return (
                "Released the Red-phase lock on '" + str(result.get("unlocked", name)) + "' ("
                + str(result.get("path", "")) + "). The Fixer may now correct that test; the release "
                "and its reason are recorded and will be shown to the Verifier."
            )

        return [submit_repair_plan, request_relocalization, release_locked_regression] + candidate_tools, holder

    if role == "fixer":
        coordinator = activity.get("unit_coordinator")

        @tool
        def complete_repair_unit(summary: str) -> str:
            """Close the current dependency-closed unit for Coordinator's targeted Cargo verification."""
            if not coordinator or not coordinator.active:
                return "No active repair unit. Finish final verification and call submit_for_qa."
            active_unit = coordinator._unit(coordinator.active)
            selected_prod = {p.as_posix() for p in _call_extract_selected(state)}
            if hasattr(state, "_substantive_changed_paths") and not _documentation_only_patch(
                state, blackboard.get("issue_contract") or {}
            ):
                substantive_prod = {p.as_posix() for p in state._substantive_changed_paths()}
            else:
                substantive_prod = selected_prod
            unit_prod_paths = {
                str(p).replace("\\", "/").lstrip("./")
                for p in (set(active_unit.get("paths") or ()) | set(active_unit.get("touched") or ()))
                if p and not _is_non_prod_path(str(p))
            }
            qa_missing_files: set[str] = set()
            if blackboard.get("_qa_repair_pending"):
                for req in ((blackboard.get("_last_qa_payload") or {}).get("missing_requirements") or []):
                    for m in re.findall(r"([A-Za-z0-9_./-]+\.(?:rs|toml))(?!::)", str(req)):
                        qa_missing_files.add(m.replace("\\", "/").lstrip("./"))
            qa_unit_missing = unit_prod_paths & qa_missing_files
            if qa_unit_missing:
                has_unit_edit = bool(qa_unit_missing & substantive_prod)
            else:
                has_unit_edit = bool(unit_prod_paths & substantive_prod) if unit_prod_paths else bool(substantive_prod)
            if not has_unit_edit:
                qa_alt = (
                    " (or call submit_for_qa / escalate_for_replan if this secondary unit is unneeded after QA feedback)"
                    if blackboard.get("_qa_repair_pending") and substantive_prod
                    else ""
                )
                esc_hint = (
                    " or call escalate_for_replan if the localization/plan is wrong"
                    if allow_escalate
                    else ""
                )
                return (
                    f"Cannot complete repair unit '{coordinator.active}': no substantive production source edits "
                    f"exist in {sorted(unit_prod_paths) or 'this unit'}. Implement the fix with edit_file/write_file first"
                    f"{esc_hint}{qa_alt}."
                )
            holder["done"] = True
            holder["payload"] = {"action": "unit_complete", "summary": summary}
            return "Unit handed to Coordinator for verification; do not continue editing."

        @tool
        def submit_for_qa(summary: str, unreproduced_reason: str = "") -> str:
            """Submit edits to QA; explain why a passing original test cannot reproduce the issue if needed."""
            changed = state.changed_paths()
            selected = _call_extract_selected(state)
            if not changed or not selected:
                attempts = activity.get("no_edit_qa_attempts", 0) + 1
                activity["no_edit_qa_attempts"] = attempts
                if allow_escalate and attempts >= 2:
                    raise _AutoEscalate(
                        f"Repeated submit_for_qa calls without production source edits ({attempts} attempts)",
                        {"no_edit_qa_attempts": attempts},
                    )
                return (
                    "Cannot submit for QA: no source code changes detected in src/. "
                    "Edit the target production file with edit_file before calling submit_for_qa."
                )
            pending_nudge = blackboard.get("_pending_det_qa_nudge") if isinstance(blackboard, dict) else None
            if isinstance(pending_nudge, dict) and pending_nudge.get("items"):
                cur_patch = state.build_patch(selected) or ""
                cur_sha = hashlib.sha256(cur_patch.encode("utf-8", errors="replace")).hexdigest()
                rem_fix = activity.get("calls_remaining_in_stage")
                if cur_sha == pending_nudge.get("patch_sha256") and (rem_fix is None or rem_fix > 1):
                    nudge_items = pending_nudge["items"]
                    rev_now = getattr(state, "_revision", 0)
                    read_ranges = activity.get("_session_read_ranges")
                    unread_labels = []
                    for it in nudge_items:
                        cov = _find_covering_read(read_ranges, it["path"], it["line"], it["line"], rev_now)
                        if cov is None or cov[3] <= 0:
                            unread_labels.append(it["label"])
                    sum_low = (summary or "").strip().lower()
                    mentions_target = any(
                        tok.lower() in sum_low
                        for it in nudge_items
                        for tok in (it.get("tokens") or ())
                        if tok
                    )
                    if unread_labels or not mentions_target or len((summary or "").strip()) < 30:
                        labels_txt = ", ".join(it["label"] for it in nudge_items[:4])
                        return (
                            f"Error: deterministic QA flagged matching sibling pattern(s) ({labels_txt}) and your diff is unchanged. "
                            "Use read_file on those exact line(s) and either update them too or explicitly explain in "
                            "submit_for_qa(summary=...) referencing the flagged file/line/symbol why they must NOT be changed."
                        )
                    blackboard["nudge_resolution_note"] = summary.strip()[:600]
                    blackboard["_nudge_diff_unchanged"] = True
                elif isinstance(blackboard, dict):
                    blackboard.pop("_nudge_diff_unchanged", None)
                blackboard.pop("_pending_det_qa_nudge", None)
            elif isinstance(blackboard, dict):
                blackboard.pop("_nudge_diff_unchanged", None)
            activity["no_edit_qa_attempts"] = 0
            holder["done"] = True
            holder["payload"] = {"action": "qa", "summary": summary,
                                 "unreproduced_reason": unreproduced_reason}
            return "Submitted to Patch QA & Verifier."

        @tool
        def escalate_for_replan(reason: str) -> str:
            """Escalate back to Architect/Suggester when stuck on trait/lifetime/design errors or wrong localization."""
            holder["done"] = True
            holder["payload"] = {"action": "escalate", "reason": reason}
            return "Escalation recorded. Handing off to Architect for replanning."

        handoffs = [submit_for_qa]
        if coordinator and len(getattr(coordinator, "units", ()) or ()) > 1:
            handoffs.append(complete_repair_unit)
        if allow_escalate:
            handoffs.append(escalate_for_replan)
            handoffs.extend(candidate_tools)
        return handoffs, holder

    if role == "verifier":
        @tool
        def submit_qa_decision(
            decision: str,
            summary: str,
            missing_requirements: list[str] | None = None,
            objections: list[str] | None = None,
            plan_consistency: str = "not_checked",
            plan_conflicts: list[str] | None = None,
            explanation: str = "",
        ) -> str:
            """Finalize QA audit with 'APPROVE' or 'REJECT' (include `explanation` if `plan_consistency='conflict'`)."""
            norm = decision.strip().upper()
            if norm not in ("APPROVE", "REJECT"):
                return "Error: decision must be 'APPROVE' or 'REJECT'."
            consistency = plan_consistency.strip().lower()
            if consistency not in ("consistent", "conflict", "not_checked", "not_applicable"):
                return "Error: plan_consistency must be consistent, conflict, not_checked, or not_applicable."
            has_plan = bool(blackboard.get("repair_plan"))
            if not has_plan:
                # Without an Architect plan there is nothing to compare against, so
                # 'consistent' is meaningless. Normalize it instead of rejecting the
                # whole decision and burning a full verifier round. A 'conflict'
                # without a plan is a real reporting error and stays an error.
                if consistency == "consistent":
                    consistency = "not_applicable"
                    plan_conflicts = []
            if consistency == "conflict" and not plan_conflicts:
                return "Error: describe the observed plan_conflicts with supporting evidence."
            if plan_conflicts and consistency != "conflict":
                return "Error: set plan_consistency='conflict' when reporting plan_conflicts."
            if consistency == "conflict" and not _plan_conflict_explanation_has_issue_basis(
                explanation, blackboard.get("issue_contract")
            ):
                return (
                    "Error: explain how the conflict relates to the issue contract and concrete test, caller, "
                    "API, compile, or runtime evidence in the `explanation` parameter (not only `summary`)."
                )
            if consistency == "not_applicable" and has_plan:
                return "Error: an Architect plan exists; audit it or select not_checked."
            if consistency in ("consistent", "conflict") and not has_plan:
                return "Error: no Architect plan exists; select not_applicable or not_checked."
            if norm == "REJECT" and not (objections or missing_requirements):
                return "Error: provide concrete objections or missing_requirements when rejecting."
            if norm == "REJECT" and state is not None:
                ver_read = _activity_inspected_paths(activity)
                rem_calls = activity.get("calls_remaining_in_stage")
                det_qa_now = blackboard.get("_last_det_qa") or {}
                probes = activity.get("probe_results") or []
                if _rejection_only_targets_untouched_inline_tests(
                    state, det_qa_now, probes, missing_requirements, objections
                ):
                    return (
                        "Error: do NOT reject solely for E0063/E0560 or struct initializers inside untouched pre-existing "
                        "#[cfg(test)]/mod tests fixtures (the benchmark evaluation test_patch updates inline test literals, "
                        "and candidate patches must never edit #[cfg(test)] blocks or add wrapper workarounds around structs). "
                        "Verify production behavior via verifier_probe(probe_type='assertion') or source inspection, and "
                        "call submit_qa_decision('APPROVE', ...) unless a concrete production-code defect exists."
                    )
                has_failed_probe = any(
                    p.get("status") == "failed" or int(p.get("tests_failed") or 0) > 0
                    for p in probes
                )
                selected_norm = {
                    p.as_posix() if hasattr(p, "as_posix") else str(p).replace("\\", "/").lstrip("./")
                    for p in (det_qa_now.get("selected") or _call_extract_selected(state) or ())
                }
                inspected_modified = bool(selected_norm & ver_read)
                rej_blob = " ".join(
                    [str(summary or "")]
                    + [str(x) for x in (missing_requirements or ())]
                    + [str(x) for x in (objections or ())]
                )
                cites_concrete_source = bool(
                    any(Path(sp).name in rej_blob or sp in rej_blob for sp in selected_norm)
                    or re.search(r"`[A-Za-z_][A-Za-z0-9_:]{2,}`|[A-Za-z0-9_./-]+\.rs\b", rej_blob)
                )
                grounded_source_rejection = (
                    inspected_modified
                    and cites_concrete_source
                    and (bool(probes) or bool(activity.get("_reject_probe_nudged")))
                )
                scope_file_cited = bool(blackboard.get("scope_audit_mode")) and any(
                    re.search(r"[A-Za-z0-9_./-]+\.rs\b", str(txt))
                    for txt in list(missing_requirements or ()) + list(objections or ())
                )
                is_hard_static_defect = (
                    not det_qa_now.get("ok", True)
                    or bool(det_qa_now.get("missing_contract_apis"))
                    or bool(det_qa_now.get("existing_test_failures"))
                    or bool(det_qa_now.get("passed_on_original"))
                    or bool(det_qa_now.get("added_inline_tests") or det_qa_now.get("modified_inline_tests"))
                    or bool(det_qa_now.get("untouched_paired_siblings"))
                    or bool(det_qa_now.get("sibling_pattern_matches"))
                    or bool(det_qa_now.get("sibling_dir_pattern_matches"))
                    or bool(blackboard.get("scope_dispute"))
                    or scope_file_cited
                    or consistency == "conflict"
                )
                if (
                    not is_hard_static_defect
                    and not has_failed_probe
                    and not grounded_source_rejection
                    and (rem_calls is None or rem_calls > 1)
                ):
                    activity["_reject_probe_nudged"] = True
                    return (
                        "Error: deterministic checks passed cleanly without test/API regressions. "
                        "Inspect the modified source file(s) and run verifier_probe to demonstrate a failing assertion if feasible, "
                        "or cite concrete file/symbol evidence after probing before calling REJECT."
                    )
            if norm == "APPROVE" and state is not None:
                def _reject_approve(msg: str, missing: list[str] | tuple[str, ...] = ()) -> str:
                    activity["_last_blocked_approve"] = {"reason": msg, "missing": list(missing)}
                    return msg

                ver_read = _activity_inspected_paths(activity)
                rem_calls = activity.get("calls_remaining_in_stage")
                det_qa_now = blackboard.get("_last_det_qa") or {}
                untouched_paired_now = [
                    str(p).replace("\\", "/").lstrip("./")
                    for p in (det_qa_now.get("untouched_paired_siblings") or [])
                    if p
                ]
                if untouched_paired_now:
                    unread_paired = [p for p in untouched_paired_now if p not in ver_read]
                    if unread_paired and (rem_calls is None or rem_calls > 2):
                        return _reject_approve(
                            f"Error: Untouched paired sibling file(s) {unread_paired} exist beside edited template/script files. "
                            f"Use read_file on {unread_paired} to inspect them directly (ignoring identifier casing differences) before calling APPROVE.",
                            unread_paired,
                        )
                ver_ranges = activity.get("_session_read_ranges")
                ver_rev = getattr(state, "_revision", 0)
                dir_sib_items = [
                    it for it in (det_qa_now.get("sibling_dir_pattern_matches") or ())
                    if isinstance(it, dict) and it.get("sibling")
                ]
                unread_dir_items = []
                for it in dir_sib_items:
                    sp = str(it["sibling"]).replace("\\", "/").lstrip("./")
                    sl = int(it.get("line") or 1)
                    if isinstance(ver_ranges, list) and ver_ranges:
                        if _find_covering_read(ver_ranges, sp, sl, sl, ver_rev) is None:
                            unread_dir_items.append((it, sp, sl))
                    elif sp not in ver_read:
                        unread_dir_items.append((it, sp, sl))
                if unread_dir_items:
                    unread_dir_sibs = sorted({sp for _, sp, _ in unread_dir_items})
                    sib_refs = "; ".join(
                        f"{it['sibling']}:{it.get('line', 1)} ({it.get('pattern', '')})"
                        for it, _, _ in unread_dir_items[:4]
                    )
                    return _reject_approve(
                        f"Error: Same-directory sibling file(s) {unread_dir_sibs} contain matching error/edge branches ({sib_refs}) "
                        "that Fixer did not inspect/update. Use read_file on those exact line(s) to verify whether they must also be fixed "
                        "or call submit_qa_decision('REJECT', ..., missing_requirements=...) so Fixer updates them.",
                        unread_dir_sibs,
                    )
                same_fn_items = [
                    it for it in (det_qa_now.get("sibling_pattern_matches") or ())
                    if isinstance(it, dict) and it.get("same_enclosing_fn") and it.get("path")
                ]
                if same_fn_items and (rem_calls is None or rem_calls > 1):
                    unread_same_fn = []
                    for it in same_fn_items:
                        sp = str(it["path"]).replace("\\", "/").lstrip("./")
                        sl = int(it.get("line") or 1)
                        if isinstance(ver_ranges, list) and ver_ranges:
                            if _find_covering_read(ver_ranges, sp, sl, sl, ver_rev) is None:
                                unread_same_fn.append(f"{sp}:{sl}")
                        elif sp not in ver_read:
                            unread_same_fn.append(f"{sp}:{sl}")
                    if unread_same_fn:
                        return _reject_approve(
                            f"Error: Same-function sibling pattern(s) at {unread_same_fn} remain unedited. "
                            "Use read_file covering those exact line(s) to verify whether they must also be fixed "
                            "or call submit_qa_decision('REJECT', ..., missing_requirements=...) so Fixer updates them.",
                            unread_same_fn,
                        )
                probes = activity.get("probe_results") or []
                failing_reg_probes = [
                    p for p in probes
                    if p.get("status") == "failed" and int(p.get("tests_failed") or 0) > 0
                    and any("__test_regression_" in str(ft) or "test_regression_" in str(ft) for ft in (p.get("failed_tests") or []))
                ]
                if failing_reg_probes:
                    return _reject_approve(
                        "Error: cannot APPROVE while a temporary regression test is failing in verifier_probe "
                        f"({failing_reg_probes[-1].get('failed_tests')}). Call submit_qa_decision('REJECT', ...) "
                        "so Fixer fixes the bug or Architect releases/corrects the locked test."
                    )
                assertion_probes = [p for p in probes if p.get("probe_type") == "assertion"]
                if assertion_probes and assertion_probes[-1].get("status") == "failed" and int(assertion_probes[-1].get("tests_failed") or 0) > 0:
                    return _reject_approve(
                        "Error: cannot APPROVE when your latest assertion probe failed "
                        f"({assertion_probes[-1].get('failed_tests')}). Call submit_qa_decision('REJECT', ...) "
                        "with the failing assertion evidence, or rerun a corrected assertion probe if the probe itself was flawed."
                    )
                ver_read = _activity_inspected_paths(activity)
                rem_calls = activity.get("calls_remaining_in_stage")
                det_qa_now = blackboard.get("_last_det_qa") or {}
                reg_targets = set(state.get_regression_targets().keys()) if hasattr(state, "get_regression_targets") else set()
                unrepro_reason = str(det_qa_now.get("unreproduced_reason") or "")
                repro_notes_vals = " ".join(str(v) for v in (getattr(state, "_reproduction_notes", {}) or {}).values())
                env_blocked = bool(blackboard.get("environment_blocker")) or _is_env_dependency_blocker(unrepro_reason) or _is_env_dependency_blocker(repro_notes_vals)
                compile_failed_regs = getattr(state, "_compile_failed_regressions", set()) or set()
                active_compile_failed = sorted(
                    f"{k[0]}::{k[1]}" for k in reg_targets if (str(k[0]), k[1]) in compile_failed_regs
                )
                if (
                    active_compile_failed
                    and det_qa_now.get("reproduction") != "not_applicable_documentation"
                    and not env_blocked
                ):
                    return _reject_approve(
                        "Error: cannot APPROVE while temporary regression test(s) fail to compile: "
                        f"{active_compile_failed}. Fix the implementation or broken test so it compiles and executes, "
                        "or call submit_qa_decision('REJECT', ...)."
                    )
                missing_apis = det_qa_now.get("missing_contract_apis") or []
                passing_assertion_probe = bool(
                    assertion_probes
                    and assertion_probes[-1].get("status") == "passed"
                    and int(assertion_probes[-1].get("tests_passed") or 0) > 0
                )
                if (
                    missing_apis
                    and det_qa_now.get("reproduction") != "not_applicable_documentation"
                    and (any("private/unexported" in m for m in missing_apis) or not passing_assertion_probe)
                ):
                    return _reject_approve(
                        "Error: cannot APPROVE while requested new API(s) are missing or not publicly exported: "
                        f"{missing_apis}. Implement/export them as pub (or pub use) and verify externally, "
                        "or call submit_qa_decision('REJECT', ...).",
                        missing_apis,
                    )
                repro_kind = str(det_qa_now.get("reproduction") or "")
                smoke_ok_now = any(
                    isinstance(item, dict) and item.get("status") == "passed"
                    for item in (det_qa_now.get("existing_test_smoke") or [])
                )
                selected_for_probe = det_qa_now.get("selected") or _call_extract_selected(state)
                affected_manifests: set[str] = set()
                affected_pkgs: set[str] = set()
                if selected_for_probe and getattr(state, "root", None):
                    root_p = Path(state.root).resolve()
                    for sel_rel in selected_for_probe:
                        cur_dir = (root_p / sel_rel).parent
                        while cur_dir != root_p.parent:
                            mf = cur_dir / "Cargo.toml"
                            if mf.is_file():
                                affected_manifests.add(mf.relative_to(root_p).as_posix())
                                try:
                                    m_pkg = re.search(r'(?m)^\s*name\s*=\s*"([^"]+)"', mf.read_text(encoding="utf-8", errors="replace")[:4000])
                                    if m_pkg:
                                        affected_pkgs.add(m_pkg.group(1).strip())
                                except OSError:
                                    pass
                                break
                            cur_dir = cur_dir.parent

                def _probe_matches_modified_crate(p: dict[str, Any]) -> bool:
                    if p.get("probe_type") == "assertion":
                        return True
                    if not p.get("targeted"):
                        return False
                    pm = str(p.get("manifest_path") or "").replace("\\", "/").lstrip("./")
                    ppkg = str(p.get("package") or "").strip()
                    if not pm and not ppkg:
                        return True
                    if affected_manifests and pm in affected_manifests:
                        return True
                    if affected_pkgs and ppkg in affected_pkgs:
                        return True
                    ptarget = str(p.get("test_target") or "").strip()
                    related_tests = {str(t) for t in (det_qa_now.get("related_existing_tests") or ())}
                    return bool(ptarget and ptarget in related_tests)

                probe_passed_now = any(
                    p.get("status") == "passed"
                    and int(p.get("tests_passed") or 0) > 0
                    and p.get("baseline_status") != "passed_on_baseline"
                    and _probe_matches_modified_crate(p)
                    for p in probes
                )
                untested_targets_now = [
                    str(x).strip() for x in (det_qa_now.get("untested_integration_targets") or ()) if str(x).strip()
                ]
                related_tests_now = [str(t) for t in (det_qa_now.get("related_existing_tests") or ())]
                related_stems = {Path(rt.split("::", 1)[0]).stem for rt in related_tests_now if "::" in rt}
                high_signal_untested = [
                    ut for ut in untested_targets_now
                    if (ut.rsplit(":", 1)[-1] in related_stems)
                    or re.search(r":(?:spec_tests|.*snapshot.*|test)$", ut, re.I)
                ]
                if high_signal_untested and not smoke_ok_now and (rem_calls is None or rem_calls > 2):
                    probed_targets = {str(p.get("test_target") or "").strip() for p in probes if p.get("status") == "passed"}
                    still_unprobed = [
                        ut for ut in high_signal_untested
                        if ut.rsplit(":", 1)[-1] not in probed_targets
                    ]
                    if still_unprobed:
                        return _reject_approve(
                            f"Error: cannot APPROVE while related/snapshot integration test target(s) {still_unprobed[:4]} "
                            "in modified crate(s) have not been executed. Run verifier_probe(probe_type='existing_test' or 'snapshot', "
                            "test_target=...) on the relevant target before calling APPROVE.",
                            still_unprobed[:4],
                        )
                refactor_clean = (
                    repro_kind == "not_applicable_refactor"
                    and (
                        det_qa_now.get("post_strip_status") in ("passed", "not_run")
                        or (det_qa_now.get("post_strip_status") == "inconclusive" and (smoke_ok_now or probe_passed_now))
                    )
                )
                needs_probe_audit = (
                    repro_kind in ("waived_tdd_cap", "unverified", "unreproduced_original_passed")
                    or bool(det_qa_now.get("passed_on_original"))
                    or (repro_kind == "waived_existing_tests" and not smoke_ok_now)
                )
                if (
                    getattr(state, "require_reproduction", False)
                    and repro_kind not in ("not_applicable_documentation",)
                    and not refactor_clean
                    and not env_blocked
                    and not probe_passed_now
                    and (rem_calls is None or rem_calls > 1)
                    and needs_probe_audit
                ):
                    return _reject_approve(
                        "Error: cannot APPROVE an unverified or TDD-waived patch without a passing targeted verifier_probe "
                        "(probe_type='assertion' confirming Red->Green vs baseline, or targeted existing_test/snapshot with test_filter/test_target). "
                        "Run verifier_probe first or call submit_qa_decision('REJECT', ...)."
                    )
                mod_gaps = det_qa_now.get("mod_test_import_gaps") or []
                if (
                    mod_gaps
                    and det_qa_now.get("reproduction") != "not_applicable_documentation"
                    and (rem_calls is None or rem_calls > 1)
                ):
                    return _reject_approve(
                        "Error: cannot APPROVE while inline `mod tests { use super::*; }` import gap(s) exist: "
                        f"{mod_gaps}. Call submit_qa_decision('REJECT', ...) so Fixer adds top-level `use` imports.",
                        mod_gaps,
                    )
                dispute_now = blackboard.get("scope_dispute") or {}
                suspect_disputed = [
                    str(p).replace("\\", "/").lstrip("./")
                    for p in (dispute_now.get("suspect_traits") or [])
                    if p
                ]
                if not suspect_disputed and blackboard.get("scope_audit_mode") == "lifetime":
                    suspect_disputed = _extract_suspect_rpitit_trait_files(
                        str(blackboard.get("horizontal_scope_text") or "")
                    )
                if suspect_disputed and getattr(state, "post_strip_check", False):
                    changed_now = {
                        p.as_posix()
                        for p in (det_qa_now.get("selected") or _call_extract_selected(state))
                    }
                    lt_exempt_now = _lifetime_counterevidence_files(state, blackboard)
                    unresolved_suspect = [
                        p for p in suspect_disputed
                        if p not in changed_now and p not in lt_exempt_now
                    ]
                    if unresolved_suspect:
                        return _reject_approve(
                            f"Error: cannot APPROVE while [suspect] RPITIT pub trait file(s) {unresolved_suspect} remain "
                            "unedited without compiler counterevidence (E0491/E0106/E0700). `-> impl Trait` implicitly "
                            "captures elided lifetimes; call submit_qa_decision('REJECT', ..., "
                            f"missing_requirements={unresolved_suspect}) so Fixer simplifies them and workspace impls.",
                            unresolved_suspect,
                        )
            holder["done"] = True
            holder["payload"] = {
                "decision": norm,
                "summary": summary,
                "missing_requirements": missing_requirements or [],
                "objections": objections or [],
                "plan_consistency": consistency,
                "plan_conflicts": plan_conflicts or [],
                "explanation": explanation,
            }
            return f"QA decision recorded: {norm}"

        return [submit_qa_decision], holder

    return [], holder


def _clone_tool_with_func(t_obj: Any, new_func: Any) -> Any:
    """Create a shallow copy of a LangChain StructuredTool with wrapped func without mutating shared tools."""
    if hasattr(t_obj, "model_copy"):
        return t_obj.model_copy(update={"func": new_func})
    import copy
    cloned = copy.copy(t_obj)
    cloned.func = new_func
    return cloned


def _attach_discard_arg_schema(t_obj: Any) -> Any:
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


_READ_ONLY_BROWSE_TOOLS = frozenset({
    "read_file", "read_lines", "search_code", "cargo_workspace",
    "rust_symbols", "inspect_rust_neighborhood", "rust_error_explain",
})
_PROGRESS_ACTION_TOOLS = frozenset({
    "edit_file", "write_file", "write_regression_test", "revert_file",
    "checkpoint", "cargo_check", "cargo_test",
})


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
):
    activity.setdefault("read_excerpts", {})
    activity.setdefault("ckg_notes", {})
    activity.setdefault("files_inspected", [])
    activity.setdefault("last_passed_reg_count", len(getattr(state, "_passed_regressions", set())))
    if cosil_enabled is not None:
        cosil_flag = bool(cosil_enabled)
    elif isinstance(blackboard, dict) and "cosil_enabled" in blackboard:
        cosil_flag = bool(blackboard["cosil_enabled"])
    else:
        cosil_flag = bool(activity.get("cosil_enabled", True))
    ckg_flag = True if not isinstance(blackboard, dict) else bool(blackboard.get("ckg_enabled", True))
    selected = []
    for name in allowed_names:
        t_obj = tools_by_name.get(name)
        if t_obj is None:
            continue
        orig_func = t_obj.func

        @functools.wraps(orig_func)
        def _wrapped(*args, __fn=orig_func, __tname=name, **kwargs):
            coordinator = activity.get("unit_coordinator") if role == "fixer" else None
            revision_before = getattr(state, "_revision", 0)
            if coordinator:
                if holder.get("done"):
                    raise _repair_units.UnitBoundary("Structured unit handoff already submitted")
                # StructuredTool normally passes kwargs; binding covers direct callers too.
                import inspect
                arguments = inspect.signature(__fn).bind_partial(*args, **kwargs).arguments
                blocked = coordinator.before_tool(__tname, arguments)
                if blocked:
                    return blocked
            if stage_cap is not None:
                rem_stage = max(0, stage_cap - (_client_calls_made(client) - stage_start_calls))
                activity["calls_remaining_in_stage"] = rem_stage
            if __tname in ("read_lines", "read_file"):
                p = kwargs.get("path") or (args[0] if args else "")
                if p and p not in activity["files_read"]:
                    activity["files_read"].append(str(p))
                if p and blackboard is not None and role in ("navigator", "suggester", "fixer", "verifier"):
                    s_l = kwargs.get("start_line")
                    e_l = kwargs.get("end_line")
                    r_key = f"{p}:{s_l}-{e_l}" if (s_l is not None or e_l is not None) else str(p)
                    cached_reads = blackboard.get("shared_read_excerpts") or {}
                    stats = blackboard.setdefault("coord_stats", {})
                    stats["downstream_reads"] = int(stats.get("downstream_reads", 0)) + 1
                    if r_key in cached_reads or str(p) in cached_reads or _read_overlaps_cached(cached_reads, str(p), s_l, e_l):
                        stats["duplicate_reads"] = int(stats.get("duplicate_reads", 0)) + 1
            elif __tname == "inspect_rust_neighborhood":
                if role == "navigator" and cosil_flag:
                    discard_val = kwargs.pop("discard_node", "")
                    if discard_val:
                        _apply_nav_discard(activity, blackboard, str(discard_val))
                else:
                    kwargs.pop("discard_node", None)
                tgt = kwargs.get("target") or (args[0] if args else "")
                if tgt and tgt not in activity["symbols_queried"]:
                    activity["symbols_queried"].append(str(tgt))
            elif __tname == "rust_symbols":
                if role == "navigator" and cosil_flag:
                    discard_val = kwargs.pop("discard_node", "")
                    if discard_val:
                        _apply_nav_discard(activity, blackboard, str(discard_val))
                else:
                    kwargs.pop("discard_node", None)
                if role == "navigator":
                    sym = kwargs.get("name") or (args[0] if args else "")
                    if sym and sym not in activity["symbols_queried"]:
                        activity["symbols_queried"].append(str(sym))

            session_cache = activity.setdefault("_session_read_cache", {})
            seq_now = activity.get("_session_tool_seq", 0) + 1
            activity["_session_tool_seq"] = seq_now
            cache_hit = False
            cache_key = None
            if __tname in ("read_lines", "read_file", "cargo_workspace", "inspect_rust_neighborhood"):
                cache_key = (
                    revision_before,
                    __tname,
                    json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True, default=str),
                )
                prev_entry = session_cache.get(cache_key)
                if prev_entry is not None and (seq_now - prev_entry[0]) <= 4:
                    cache_hit = True
                    out = (
                        f"[Duplicate call skipped — identical {__tname} output from {seq_now - prev_entry[0]} "
                        f"step(s) ago at revision {revision_before} is already in your recent messages.]"
                    )
            if not cache_hit and __tname in ("read_lines", "read_file"):
                # Range-containment dedup: a previous read of the same file may already cover
                # the requested line range. Re-reading it wastes a call and context window.
                req_path = _norm_locate_node(str(kwargs.get("path") or (args[0] if args else "")))
                req_start = kwargs.get("start_line")
                req_end = kwargs.get("end_line")
                req_ranges = kwargs.get("ranges")
                if req_path and isinstance(req_ranges, list) and req_ranges:
                    parsed_ranges = []
                    for item in req_ranges[:8]:
                        if isinstance(item, (list, tuple)) and len(item) == 2:
                            try:
                                parsed_ranges.append((int(item[0]), int(item[1]) if item[1] is not None else None))
                            except (TypeError, ValueError):
                                parsed_ranges = []
                                break
                    if parsed_ranges and all(
                        _find_covering_read(activity.get("_session_read_ranges"), req_path, s, e, revision_before) is not None
                        for s, e in parsed_ranges
                    ):
                        cache_hit = True
                        out = (
                            f"[Duplicate call skipped — all requested ranges {parsed_ranges} of {req_path} "
                            f"are already in your context at revision {revision_before}.]"
                        )
                elif req_path:
                    covered = _find_covering_read(
                        activity.get("_session_read_ranges"), req_path, req_start, req_end, revision_before
                    )
                    if covered is not None:
                        prev_start, prev_end, prev_rev, prev_seq = covered
                        cache_hit = True
                        if prev_seq == 0:
                            out = (
                                f"[Duplicate call skipped — {req_path} range "
                                f"[{req_start if req_start is not None else 1}, {req_end if req_end is not None else 'end'}] "
                                f"is already provided verbatim as [{prev_start}, {prev_end}] at revision {prev_rev} "
                                "in your Targeted Source Excerpts above. Edit or reason directly from those lines instead of re-reading.]"
                            )
                        else:
                            out = (
                                f"[Duplicate call skipped — {req_path} range "
                                f"[{req_start if req_start is not None else 1}, {req_end if req_end is not None else 'end'}] "
                                f"was already read {seq_now - prev_seq} step(s) ago as "
                                f"[{prev_start}, {prev_end}] at revision {prev_rev}. "
                                "Use the content already in your context instead of re-reading it.]"
                            )

            if role == "verifier" and __tname == "verifier_probe" and len(activity.get("probe_results") or []) >= 6:
                return json.dumps({
                    "status": "skipped",
                    "error": "Verifier probe cap (6) reached for this QA round; call submit_qa_decision now using gathered evidence.",
                })

            if not cache_hit:
                out = __fn(*args, **kwargs)
                if (
                    role == "verifier"
                    and __tname in ("read_lines", "read_file")
                    and isinstance(out, str)
                    and "__TEST_REGRESSION_START:" in out
                ):
                    out = re.sub(
                        r"(?ms)^(?:\d+:\s*)?// __TEST_REGRESSION_START: [^\n]+\r?\n(?:.*?^(?:\d+:\s*)?// __TEST_REGRESSION_END:[^\n]*\r?\n?|.*)",
                        "// [Temporary framework regression test block omitted (auto-stripped before submission)]\n",
                        out,
                    )
                if cache_key is not None and isinstance(out, str) and not out.startswith("Error") and '"error"' not in out[:60]:
                    session_cache[cache_key] = (seq_now, True)
            if coordinator:
                evidence_id = coordinator.observe(__tname, arguments, out, revision_before)
                if evidence_id and isinstance(out, str):
                    if __tname in ("cargo_check", "cargo_test"):
                        result = json.loads(out)
                        result["candidate_evidence_id"] = evidence_id
                        out = json.dumps(result, ensure_ascii=False)
                    else:
                        out += f"\n[Coordinator execution evidence: {evidence_id}, revision={state._revision}]"

            if isinstance(out, str):
                if __tname in ("read_lines", "read_file"):
                    p = str(kwargs.get("path") or (args[0] if args else ""))
                    req_ranges = kwargs.get("ranges")
                    if not cache_hit and p and not out.startswith("Error"):
                        if __tname == "read_file" and hasattr(state, "_lock"):
                            with state._lock:
                                state._read_only_calls += 1
                        if isinstance(req_ranges, list) and req_ranges:
                            for item in req_ranges[:8]:
                                if isinstance(item, (list, tuple)) and len(item) == 2:
                                    _record_read_range(activity, p, item[0], item[1], revision_before, seq_now)
                        elif __tname == "read_file" and kwargs.get("start_line") is None and kwargs.get("end_line") is None and "displaying lines 1-120 and " in out:
                            _record_read_range(activity, p, 1, 120, revision_before, seq_now)
                        else:
                            _record_read_range(
                                activity, p, kwargs.get("start_line"), kwargs.get("end_line"),
                                revision_before, seq_now,
                            )
                    is_file_read = bool(
                        not cache_hit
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
                    if is_file_read and not cache_hit and not p.startswith("tests/") and "/tests/" not in p:
                        activity.setdefault("_genuine_ro_files", set()).add(p)
                    if is_file_read and not p.startswith("tests/") and "/tests/" not in p:
                        keep_shared = True
                        nav_hint = ""
                        if role == "navigator":
                            graph_provider = getattr(state, "ckg", None) if ckg_flag else None
                            keep_shared, nav_hint = _cosil.observe_navigation_tool(
                                __tname, args, kwargs, out,
                                activity=activity, blackboard=blackboard, state=state,
                                cache_hit=cache_hit, graph_provider=graph_provider, cosil_enabled=cosil_flag,
                            )
                        if keep_shared:
                            s_l = kwargs.get("start_line")
                            e_l = kwargs.get("end_line")
                            if isinstance(req_ranges, list) and req_ranges and isinstance(req_ranges[0], (list, tuple)) and len(req_ranges[0]) == 2:
                                key = f"{p}:{req_ranges[0][0]}-{req_ranges[-1][1]}"
                            elif s_l is not None or e_l is not None:
                                key = f"{p}:{s_l}-{e_l}"
                            else:
                                key = p
                            _store_excerpt_with_priority(
                                activity["read_excerpts"],
                                key,
                                out[:4800],
                                limit=10,
                                priority_paths=_priority_paths_from_blackboard(blackboard),
                            )
                        if nav_hint:
                            out += nav_hint
                elif __tname in ("rust_symbols", "search_code") and role == "navigator":
                    if not cache_hit and not out.startswith("Error"):
                        graph_provider = getattr(state, "ckg", None) if ckg_flag else None
                        _, nav_hint = _cosil.observe_navigation_tool(
                            __tname, args, kwargs, out,
                            activity=activity, blackboard=blackboard, state=state,
                            cache_hit=cache_hit, graph_provider=graph_provider, cosil_enabled=cosil_flag,
                        )
                        if nav_hint:
                            out += nav_hint
                elif __tname == "inspect_rust_neighborhood":
                    tgt = str(kwargs.get("target") or (args[0] if args else ""))
                    if not cache_hit and tgt and '"error"' not in out[:60]:
                        rs_cand = tgt.split(":", 1)[0].strip() if ".rs:" in tgt else tgt.strip()
                        if rs_cand.endswith(".rs") and rs_cand not in activity["files_inspected"]:
                            activity["files_inspected"].append(rs_cand)
                        keep_shared = True
                        nav_hint = ""
                        if role == "navigator":
                            graph_provider = getattr(state, "ckg", None) if ckg_flag else None
                            keep_shared, nav_hint = _cosil.observe_navigation_tool(
                                __tname, args, kwargs, out,
                                activity=activity, blackboard=blackboard, state=state,
                                cache_hit=cache_hit, graph_provider=graph_provider, cosil_enabled=cosil_flag,
                            )
                        if keep_shared:
                            activity["ckg_notes"][tgt] = out[:1200]
                        if nav_hint:
                            out += nav_hint
                elif __tname in ("edit_file", "write_file", "revert_file", "write_regression_test"):
                    session_cache.clear()
                    activity.pop("_session_read_ranges", None)
                    if __tname in ("edit_file", "write_file", "revert_file"):
                        p = str(kwargs.get("path") or (args[0] if args else ""))
                        if p and blackboard is not None:
                            _invalidate_cached_path(blackboard, activity, p)
                elif role == "verifier" and __tname == "verifier_probe" and out.lstrip().startswith("{"):
                    try:
                        probe_obj = json.loads(out)
                        if isinstance(probe_obj, dict):
                            activity.setdefault("probe_results", []).append(probe_obj)
                    except Exception:
                        pass
                    if len(activity.get("probe_results") or []) >= 4:
                        out += (
                            "\n[Verifier pacing notice: 4+ verifier_probe runs completed; consolidate any remaining "
                            "assertions into at most 1 final probe or call submit_qa_decision now.]"
                        )

            if isinstance(out, str) and __tname in ("cargo_check", "cargo_test", "edit_file", "write_file") and _is_env_dependency_blocker(out):
                hits = activity.get("env_blocker_hits", 0) + 1
                activity["env_blocker_hits"] = hits
                if blackboard is not None:
                    blackboard["environment_blocker"] = True
                if hits >= 2:
                    out += (
                        "\n[Environment Blocker Hint: Offline Cargo registry lacks this dependency version and Cargo.lock is read-only. "
                        "Do not keep toggling unavailable versions; revert unavailable Cargo.toml bumps and check Cargo.lock for an already-locked crate/version or code-level fix.]"
                    )
                if auto_escalate_on_stuck and hits >= 3:
                    raise _AutoEscalate(
                        "Repeated offline Cargo dependency/lockfile environment blocker (>=3 attempts)",
                        {"env_blocker_hits": hits, "last_output": out[-400:]},
                    )

            if isinstance(out, str):
                if role == "navigator":
                    used_stage = (_client_calls_made(client) - stage_start_calls) if stage_cap is not None else 0
                    if __tname == "write_regression_test":
                        activity["wrt_calls"] = activity.get("wrt_calls", 0) + 1
                        if activity["wrt_calls"] >= 2 and not state.reproduced() and "[Navigator pacing notice:" not in out:
                            out += (
                                "\n[Navigator pacing notice: 2+ write_regression_test attempts without clean reproduction. "
                                "Stop rewriting temporary tests and call submit_localization_bundle now so Fixer can start editing.]"
                            )
                    pacing_trigger = max(5, int((stage_cap or 32) * 0.35))
                    if used_stage >= pacing_trigger and not state.get_regression_targets() and "[Navigator pacing notice:" not in out:
                        out += (
                            f"\n[Navigator pacing notice: {pacing_trigger}+ calls used without write_regression_test yet. "
                            "Synthesize findings, create ONE temporary regression test, and call submit_localization_bundle soon.]"
                        )
                    elif state.reproduced() and __tname in ("read_file", "read_lines", "search_code", "rust_symbols", "inspect_rust_neighborhood"):
                        activity["post_repro_reads"] = activity.get("post_repro_reads", 0) + 1
                        if activity["post_repro_reads"] >= 2 and "[Navigator pacing notice:" not in out:
                            out += (
                                "\n[Navigator pacing notice: Red reproduction is already confirmed. "
                                "Call submit_localization_bundle now to preserve budget for Fixer.]"
                            )
                elif role == "fixer":
                    if __tname in _READ_ONLY_BROWSE_TOOLS:
                        activity["read_only_streak"] = activity.get("read_only_streak", 0) + 1
                        cur_api_call = _client_calls_made(client)
                        if cur_api_call > 0:
                            if activity.get("_last_read_only_api_call") != cur_api_call:
                                activity["_last_read_only_api_call"] = cur_api_call
                                activity["read_only_turns"] = activity.get("read_only_turns", 0) + 1
                        else:
                            activity["read_only_turns"] = (activity["read_only_streak"] + 1) // 2
                    elif __tname in _PROGRESS_ACTION_TOOLS:
                        activity["read_only_streak"] = 0
                        activity["read_only_turns"] = 0
                        activity["_last_read_only_api_call"] = None
                    if __tname in ("edit_file", "write_file") and not out.startswith("Error"):
                        if _call_extract_selected(state):
                            activity["reg_write_streak"] = 0
                        if not coordinator:
                            if __tname == "edit_file" and kwargs.get("check") and "[cargo_check (" in out:
                                activity["edits_since_check"] = 0
                            else:
                                activity["edits_since_check"] = activity.get("edits_since_check", 0) + 1
                            if activity["edits_since_check"] >= 4:
                                out += (
                                    "\n[Pacing notice: 4+ source edits made without running a check or test. "
                                    "Pass edit_file(..., check=True) or run cargo_test now to catch compiler/test errors early.]"
                                )
                    elif __tname in ("cargo_check", "cargo_test"):
                        if not coordinator:
                            activity["edits_since_check"] = 0
                        if len(getattr(state, "_passed_regressions", set())) > activity.get("last_passed_reg_count", 0):
                            activity["reg_write_streak"] = 0
                            activity["last_passed_reg_count"] = len(getattr(state, "_passed_regressions", set()))
                    elif __tname == "write_regression_test":
                        prev_passed = len(getattr(state, "_passed_regressions", set()))
                        activity["reg_write_streak"] = activity.get("reg_write_streak", 0) + 1
                        activity["reg_write_total"] = activity.get("reg_write_total", 0) + 1
                        if prev_passed > activity.get("last_passed_reg_count", 0):
                            activity["reg_write_streak"] = 0
                        activity["last_passed_reg_count"] = prev_passed
                        if activity["reg_write_streak"] >= 2 or (activity["reg_write_total"] >= 3 and not state.reproduced()):
                            out += (
                                "\n[Pacing notice: multiple write_regression_test edits without passing; "
                                "stop rewriting temporary tests, proceed with production edits and existing crate tests (or record unreproduced_reason).]"
                            )
                    streak = activity.get("read_only_streak", 0)
                    ro_turns = activity.get("read_only_turns", 0)
                    no_plan = not (blackboard or {}).get("repair_plan")
                    direct_initial = bool(
                        (blackboard or {}).get("_direct_fixer_entry")
                        and no_plan
                        and not (blackboard or {}).get("escalations")
                        and not (blackboard or {}).get("qa_history")
                    )
                    warn_turns = 10 if direct_initial else (7 if no_plan else 6)
                    warn_streak = 24 if direct_initial else 18
                    if __tname in _READ_ONLY_BROWSE_TOOLS and (ro_turns >= warn_turns or streak >= warn_streak):
                        out += (
                            f"\n[Pacing warning: {ro_turns} consecutive read-only turn(s) ({streak} browse calls) without edits or Cargo checks. "
                            "Apply a concrete edit (with check=True), run cargo_test, or submit now.]"
                        )

            if auto_escalate_on_stuck and role == "fixer":
                streak = activity.get("read_only_streak", 0)
                ro_turns = activity.get("read_only_turns", 0)
                no_plan = not (blackboard or {}).get("repair_plan")
                direct_initial = bool(
                    (blackboard or {}).get("_direct_fixer_entry")
                    and no_plan
                    and not (blackboard or {}).get("escalations")
                    and not (blackboard or {}).get("qa_history")
                )
                genuine_files_cnt = len(activity.get("_genuine_ro_files") or ())
                ro_limit = 15 if direct_initial else (14 if (no_plan and genuine_files_cnt >= 4) else (10 if no_plan else 8))
                streak_limit = 30 if direct_initial else (28 if (no_plan and genuine_files_cnt >= 4) else 24)
                if (ro_turns >= ro_limit or streak >= streak_limit) and int((blackboard or {}).get("replan_count") or 0) < 1:
                    raise _AutoEscalate(
                        f"Fixer read-only exploration stalled ({ro_turns} consecutive read-only turns, {streak} browse calls without edits or Cargo checks); synthesize a concrete minimal edit step",
                        {"read_only_turns": ro_turns, "read_only_streak": streak},
                    )
                no_src_edits = not _call_extract_selected(state)
                reg_streak = activity.get("reg_write_streak", 0)
                if (not coordinator and reg_streak >= 6) or (no_src_edits and reg_streak >= 3):
                    raise _AutoEscalate(
                        f"Repeated temporary regression test rewrites without progress ({reg_streak} attempts)",
                        {"reg_write_streak": reg_streak, "has_source_edits": not no_src_edits},
                    )
            if auto_escalate_on_stuck and (
                __tname in ("cargo_check", "cargo_test")
                or (__tname == "edit_file" and kwargs.get("check") and "[cargo_check (" in out)
            ):
                stuck = state.stuck_status()
                if stuck.get("compile_repeats", 0) >= 3 or stuck.get("test_repeats", 0) >= 3:
                    raise _AutoEscalate(
                        f"Repeated identical {'compiler' if stuck.get('compile_repeats', 0) >= 3 else 'test'} failure (>=3 revisions)",
                        stuck,
                    )
                if stuck.get("oscillation_hits", 0) >= 2:
                    raise _AutoEscalate(
                        f"Watchdog detected repeated A<->B patch oscillation ({stuck['oscillation_hits']} cycles)",
                        stuck,
                    )
                if stuck.get("compile_divergence_streak", 0) >= 3:
                    raise _AutoEscalate(
                        f"Watchdog detected compiler error divergence across {stuck['compile_divergence_streak'] + 1} consecutive revisions",
                        stuck,
                    )
            return out

        cloned = _clone_tool_with_func(t_obj, _wrapped)
        if role == "navigator" and name in ("inspect_rust_neighborhood", "rust_symbols") and cosil_flag:
            cloned = _attach_discard_arg_schema(cloned)
        selected.append(cloned)

    selected.extend(handoff_tools)
    return selected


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
        model=model, api_key=api_key, base_url=base_url,
        temperature=0, timeout=180, max_retries=3, http_client=client,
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
                compressed = compress_fn(msgs)
                if isinstance(compressed, list) and len(compressed) > 8:
                    cutoff = len(compressed) - 6
                    trimmed = []
                    for idx, m in enumerate(compressed):
                        is_tool = getattr(m, "type", None) == "tool" or (isinstance(m, dict) and m.get("role") == "tool")
                        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
                        if idx < cutoff and is_tool:
                            raw_txt = None
                            if isinstance(content, str):
                                raw_txt = content
                            elif isinstance(content, list):
                                raw_txt = "\n".join(str(x.get("text", x) if isinstance(x, dict) else x) for x in content)
                            if raw_txt is not None and len(raw_txt) > 900:
                                short = f"{raw_txt[:400]}\n... [truncated {len(raw_txt) - 700} chars] ...\n{raw_txt[-300:]}"
                                new_content = [{"type": "text", "text": short}] if isinstance(content, list) else short
                                if isinstance(m, dict):
                                    m = {**m, "content": new_content}
                                elif hasattr(m, "model_copy"):
                                    m = m.model_copy(update={"content": new_content})
                        trimmed.append(m)
                    return trimmed
                return compressed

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


def _bound_slice_history(msgs: Any, max_messages: int = 12, *, pin_first_user: bool = True) -> list[Any]:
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
    max_safety_retries: int = 2,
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
            time.sleep(0.5)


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
) -> tuple[dict[str, Any] | None, str]:
    """Execute one bounded sub-agent role with clean context, forced handoff wrap-up, and shared TraceHTTPClient."""
    start_calls = _client_calls_made(client)
    started_at = time.perf_counter()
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
    import sys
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


def _run_scheduled_fixer(system_prompt, user_prompt, role_tools, holder, *, coordinator,
                         allow_escalate, activity: dict[str, Any] | None = None, **kwargs):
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
            "fixer", system_prompt, prompt, role_tools, holder, stage_cap=slice_cap, history=history, **kwargs,
        )
        history = _bound_slice_history(holder.get("history") or history)
        if activity and isinstance(activity.get("_session_read_ranges"), list):
            activity["_session_read_ranges"] = [
                e for e in activity["_session_read_ranges"]
                if not (isinstance(e, tuple) and len(e) == 5 and e[4] == 0)
            ]
        slices += 1
        action = (payload or {}).get("action")
        no_handoff_slices = (no_handoff_slices + 1) if (outcome == "no_handoff" and not action) else 0
        if action == "qa":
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
            # Check at closed units and bounded exploration/edit boundaries.
            # Never mark an incomplete/coupled unit finished on compile alone.
            active = coordinator._unit(coordinator.active)
            changed = bool(coordinator.delta_paths(active))
            if changed or action in ("unit_complete", "qa"):
                ok, feedback = coordinator.verify(complete=action in ("unit_complete", "qa"),
                                                   summary=(payload or {}).get("summary", ""))
                if action == "qa" and ok and coordinator.all_done():
                    return payload, outcome
                if policy:
                    policy.repeated_test_failure()
                stuck = coordinator.state.stuck_status()
                if not ok and active.get("refuted_by") and allow_escalate:
                    reason = f"Repair unit '{active['unit_id']}' refuted ({active['refuted_by']}): {feedback[-1200:]}"
                    coordinator.rollback({active["unit_id"]}, reason=reason)
                    return {
                        "action": "escalate",
                        "reason": reason,
                        "detail": stuck,
                    }, "unit_blocked"
                if not ok and action != "unit_complete" and allow_escalate and (stuck["compile_repeats"] >= 3 or stuck["test_repeats"] >= 3):
                    other_verified = any(u["status"] == "verified" for u in coordinator.units if u["unit_id"] != active["unit_id"])
                    if stuck["compile_repeats"] >= 3 and other_verified:
                        coordinator.rollback({active["unit_id"]}, reason="Repeated unit compilation failure")
                    return {"action": "escalate", "reason": "Repeated unit verification failure: " + feedback,
                            "detail": stuck}, "unit_blocked"
            else:
                coordinator.steps = coordinator.unchecked_edits = 0
                feedback = "No edits since unit start. Implement current unit from supplied excerpts or escalate with a concrete blocker."
        else:
            feedback = "All units checked. Perform final regression/existing-test verification and call submit_for_qa."
        progressed = (coordinator.state._revision != revision_before
                      or sum(u["status"] in {"verified", "completed_unverified"} for u in coordinator.units) > done_before)
        idle_slices = 0 if progressed else idle_slices + 1
        lock_rep = (
            coordinator.state.locked_regression_report()
            if (not progressed and allow_escalate and hasattr(coordinator.state, "locked_regression_report"))
            else {}
        )
        if lock_rep.get("violations") and lock_rep.get("locked") and not coordinator.state.verified():
            reason = "Fixer hit Red-phase lock violation(s) without progress; inspect locked oracle and release/replan if wrong. " + feedback[-1200:]
            return {"action": "escalate", "reason": reason}, "unit_blocked"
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
