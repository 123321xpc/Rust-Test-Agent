"""Role-specific structured handoff validators and tool builders."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Annotated, Any, Literal

from langchain_core.tools import tool
from pydantic import BeforeValidator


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
_contracts = _load_locate_module("orchestration/contracts_and_routing.py")
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_qa = _load_locate_module("orchestration/qa_checks.py")
_repair_units = _load_locate_module("repair_units.py")
_repair_candidates = _load_locate_module("repair_candidates.py")
_tools_helpers = _load_locate_module("tools.py")

ChainNode = _common.ChainNode
FaultChain = _common.FaultChain
EditStep = _common.EditStep
RepairUnitSpec = _repair_units.RepairUnitSpec
RepairCandidate = _repair_candidates.RepairCandidate
_coerce_json_list = _repair_candidates.coerce_json_list


def _rem_explore_calls(activity: dict[str, Any] | None, *, default: int | None = None) -> int | None:
    """Return remaining exploration calls for a role, returning 0 during handoff-only wrapup."""
    if not isinstance(activity, dict):
        return default
    if activity.get("in_wrapup"):
        return 0
    val = activity.get("calls_remaining_in_stage")
    return default if val is None else int(val)


def build_suggester_candidate_tools(candidates: Any) -> list[Any]:
    """Create candidate-comparison tools exposed to Suggester and escalating Fixer."""
    if not candidates:
        return []

    @tool
    def request_candidate_comparison(
        trigger: str,
        reason: str,
        evidence_ids: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
        chain_ids: Annotated[list[str] | None, BeforeValidator(_coerce_json_list)] = None,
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

    @tool
    def compare_repair_candidates(
        candidates_brief: Annotated[list[RepairCandidate], BeforeValidator(_coerce_json_list)],
        next_check: str = "",
    ) -> str:
        """Compare two short causal mechanisms before picking one plan."""
        try:
            result = candidates.compare([c.model_dump() for c in candidates_brief], next_check=next_check)
        except ValueError as exc:
            return f"Error in candidate comparison: {exc}"
        return json.dumps(result, ensure_ascii=False)

    return [request_candidate_comparison, compare_repair_candidates]


class NavigatorHandoffService:
    """Validation and blackboard persistence for Navigator's `submit_localization_bundle`."""

    def __init__(self, state: Any, blackboard: dict[str, Any], activity: dict[str, Any], holder: dict[str, Any]) -> None:
        self.state = state
        self.blackboard = blackboard
        self.activity = activity
        self.holder = holder

    def submit_localization_bundle(
        self,
        summary: str,
        candidate_chains: list[FaultChain],
        requested_apis: list[str] | None = None,
        new_public_apis: list[str] | None = None,
        task_kind: Literal["code", "docs_only", "test_update"] = "code",
        needs_architecture_planning: bool = False,
        notes: str = "",
        unresolved_chain_ids: list[str] | None = None,
        ambiguity_reason: str = "",
    ) -> str:
        chains_dict = [c.model_dump() for c in candidate_chains]
        if unresolved_chain_ids:
            ambiguous = [c for c in chains_dict if c["chain_id"] in unresolved_chain_ids]
            if len({c["chain_id"] for c in ambiguous}) < 2 or not ambiguity_reason.strip():
                unresolved_chain_ids = []
                ambiguity_reason = ""
        if not chains_dict and (_rem_explore_calls(self.activity, default=2) or 0) > 1:
            return (
                "Error: candidate_chains cannot be empty. Inspect the source code and submit at least one "
                "concrete production FaultChain node (path + symbol); do not close as 'already satisfied'."
            )
        norm_task_kind = _contracts._apply_task_kind_to_context(self.blackboard, self.state, task_kind)
        clean_new_apis: list[str] = []
        for raw_api in new_public_apis or []:
            tok = _qa._normalize_api_symbol(raw_api) or str(raw_api or "").strip().strip("`")
            if tok and tok.lower() not in _common._TRIVIAL_BACKTICKS and tok not in clean_new_apis:
                clean_new_apis.append(tok)
        if clean_new_apis and isinstance(self.blackboard, dict):
            ic_mut = self.blackboard.setdefault("issue_contract", {})
            merged_apis = list(dict.fromkeys(list(ic_mut.get("new_api_candidates") or []) + clean_new_apis))
            ic_mut["new_api_candidates"] = merged_apis[:10]
            ic_mut.setdefault("signals", {})["mentions_new_api"] = True
        is_docs_issue = norm_task_kind == "docs_only"
        rem_stage = _rem_explore_calls(self.activity, default=0) or 0
        ckg_nav = getattr(self.state, "ckg", None) if self.state is not None else None
        if (
            chains_dict
            and ckg_nav is not None
            and norm_task_kind == "code"
            and not is_docs_issue
            and not self.activity.get("_nav_scope_nudge_shown")
            and rem_stage >= 3
            and not self.blackboard.get("environment_blocker")
        ):
            submitted_prod = [
                _common.norm_locate_node(str(n.get("path") or ""))
                for ch in chains_dict
                for n in (ch.get("nodes") or ())
                if isinstance(n, dict) and n.get("path") and not _common.is_non_prod_path(str(n.get("path") or ""))
            ]
            seed_scope = submitted_prod or [
                _common.norm_locate_node(str(p))
                for p in (self.activity.get("files_read") or ())
                if p and not _common.is_non_prod_path(str(p))
            ]
            h_scope = _contracts._collect_horizontal_trait_scope(
                ckg_nav,
                seed_scope,
                str(self.blackboard.get("issue_text") or ""),
                contract=self.blackboard.get("issue_contract"),
                max_chars=900,
            )
            if h_scope.get("active"):
                submitted_set = set(submitted_prod)
                missing_traits = [p for p in (h_scope.get("trait_files") or ()) if p not in submitted_set]
                missing_impls = [p for p in (h_scope.get("impl_files") or ()) if p not in submitted_set]
                if missing_traits or missing_impls:
                    self.activity["_nav_scope_nudge_shown"] = True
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
            ic = self.blackboard.get("issue_contract") or {}
            issue_syms = list(ic.get("requested_symbols") or []) + list(ic.get("new_api_candidates") or [])
            chains_dict = ckg_nav.build_fault_chains(
                ic.get("requested_symbols", []),
                seed_files=self.activity.get("files_read", [])[:4],
                max_chains=3,
                issue_symbols=issue_syms,
            )
        chains_dict = _ctx._validate_and_align_chains(chains_dict, self.state, self.blackboard)
        self.holder["done"] = True
        self.holder["payload"] = {
            "summary": summary,
            "candidate_chains": chains_dict[:3],
            "requested_apis": requested_apis or self.blackboard["issue_contract"].get("requested_symbols", []),
            "new_public_apis": clean_new_apis[:10],
            "task_kind": norm_task_kind,
            "needs_architecture_planning": needs_architecture_planning,
            "notes": notes,
            "unresolved_chain_ids": unresolved_chain_ids or [],
            "ambiguity_reason": ambiguity_reason,
        }
        return "LocalizationBundle recorded. Handing off to next stage."


class SuggesterHandoffService:
    """Validation rules for Suggester plan submission, relocalization, and lock release."""

    def __init__(
        self,
        state: Any,
        blackboard: dict[str, Any],
        activity: dict[str, Any],
        holder: dict[str, Any],
        candidates: Any,
    ) -> None:
        self.state = state
        self.blackboard = blackboard
        self.activity = activity
        self.holder = holder
        self.candidates = candidates

    def _validate_ordered_edits(self, ordered_edits: list[EditStep]) -> tuple[list[EditStep], str | None]:
        concrete_edits = [
            e for e in ordered_edits
            if (e.action or "modify").strip().lower() in ("modify", "add")
            and e.file
            and not _common.is_non_prod_path(e.file)
        ]
        if not concrete_edits:
            return [], (
                "Error: ordered_edits must include at least one concrete 'modify' or 'add' "
                "step targeting a production source file."
            )
        repo_root = Path(self.state.root).resolve() if (self.state is not None and getattr(self.state, "root", None)) else None
        if repo_root is not None:
            dir_targets = [
                e.file for e in concrete_edits
                if (repo_root / _common.normalize_rel_path(e.file)).is_dir()
            ]
            if dir_targets:
                return [], (
                    f"Error: ordered_edits targets directory path(s) {dir_targets} instead of concrete source file paths. "
                    "Provide exact `.rs`/source file path(s)."
                )
        if not getattr(self.state, "_allows_test_changes", False):
            bad_non_prod = [
                e.file for e in ordered_edits
                if (e.action or "modify").strip().lower() in ("modify", "add")
                and e.file
                and (_common.is_non_prod_path(e.file) or Path(str(e.file)).name == "Cargo.lock")
            ]
            if bad_non_prod:
                return [], (
                    f"Error: ordered_edits/repair_units must NOT target tests/, benches/, or Cargo.lock ({bad_non_prod}). "
                    "Keep only production source files in ordered_edits."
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
                return [], (
                    f"Error: ordered_edits must NOT schedule inline #[cfg(test)]/unit-test edits inside production .rs files ({bad_inline_tests}). "
                    "Keep only production code changes in ordered_edits and verify via cargo_check/cargo_test."
                )
        return concrete_edits, None

    def _collect_scope_and_companion_gates(
        self,
        ordered_edits: list[EditStep],
        edit_paths: set[str],
        normalized_units: list[dict[str, Any]],
        read_now: set[str],
    ) -> dict[str, Any]:
        gate_issues: list[str] = []
        scope_mode = str(self.blackboard.get("scope_audit_mode") or "")
        scope_needs_nudge = False
        scope_focus_hint: list[str] = []
        unread_focus: list[str] = []
        missing_trait_files: list[str] = []
        if scope_mode:
            scope_txt = str(self.blackboard.get("horizontal_scope_text") or "")
            trait_files = _ctx._extract_trait_files_from_scope(scope_txt)
            lt_exempt = _ctx._lifetime_counterevidence_files(self.state, self.blackboard)
            missing_trait_files = [
                f for f in trait_files
                if f not in edit_paths and f not in lt_exempt
            ]
            sibling_or_shared = [
                f for f in re.findall(r"^- ([^\s:]+):", scope_txt, re.MULTILINE)
                if f not in edit_paths
            ]
            scope_needs_nudge = (
                (scope_mode == "cross_binary" and not any(_common.is_shared_lib_path(p) for p in edit_paths))
                or (scope_mode == "lifetime" and len(edit_paths) <= 1 and bool(missing_trait_files))
            )
            scope_focus_hint = (
                missing_trait_files[:4]
                if scope_mode == "lifetime"
                else sibling_or_shared[:4]
            )
            required_reads = scope_focus_hint[:3]
            unread_focus = [f for f in required_reads if f not in read_now]
            unit_missing_impls: list[str] = []
            if normalized_units and trait_files:
                trait_to_impls: dict[str, set[str]] = {}
                trait_file_names: dict[str, set[str]] = {}
                for ln in scope_txt.splitlines():
                    m_tr = re.match(
                        r"^\s*-\s+([^\s:]+):\d+\s+(?:\[suspect\]\s+)?\[(?:trait|fn)\]\s+.*?\bpub(?:\([^)]*\))?\s+trait\s+([A-Za-z_]\w*)",
                        ln,
                    )
                    if m_tr:
                        tf_rel = _common.normalize_rel_path(m_tr.group(1))
                        trait_file_names.setdefault(tf_rel, set()).add(m_tr.group(2))
                for ln in scope_txt.splitlines():
                    m_im = re.match(r"^\s*-\s+([^\s:]+):\d+\s+impl\s+([A-Za-z0-9_:<>]+)\s+for\s+", ln)
                    if m_im:
                        im_rel = _common.normalize_rel_path(m_im.group(1))
                        tr_leaf = m_im.group(2).split("::")[-1].split("<")[0].strip()
                        if tr_leaf and not _common.is_non_prod_path(im_rel):
                            trait_to_impls.setdefault(tr_leaf, set()).add(im_rel)
                ckg_obj = getattr(self.state, "ckg", None)
                all_trait_names = sorted({t for ts in trait_file_names.values() for t in ts})
                if ckg_obj is not None and all_trait_names:
                    try:
                        for surf in _contracts._rust_impact._trait_impl_surfaces_many(ckg_obj, all_trait_names[:12], limit=24):
                            im_rel = _common.normalize_rel_path(surf.get("path"))
                            tr_leaf = str(surf.get("trait") or "").split("::")[-1].split("<")[0].strip()
                            if im_rel and tr_leaf and not _common.is_non_prod_path(im_rel):
                                trait_to_impls.setdefault(tr_leaf, set()).add(im_rel)
                    except Exception:
                        pass
                for u in normalized_units:
                    u_paths = {_common.normalize_rel_path(p) for p in (u.get("paths") or ())}
                    for tf in trait_files:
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
                if not unread_focus:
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
            if unit_missing_impls:
                gate_issues.append(
                    f"Scope Check Gate (trait impls): {unit_missing_impls}. Keep each modified "
                    "`trait` declaration file TOGETHER with its direct workspace `impl` files in the SAME `repair_unit` "
                    "so trait and impl signatures compile atomically."
                )

        all_plan_paths = {_common.normalize_rel_path(e.file) for e in ordered_edits if e.file}
        loc_chains = (self.blackboard.get("localization") or {}).get("candidate_chains") or []
        nav_companions: list[str] = []
        nav_additive_candidates: list[str] = []
        for ch in loc_chains:
            for node in ch.get("nodes") or []:
                np = _common.normalize_rel_path(node.get("path"))
                if not np or _common.is_non_prod_path(np):
                    continue
                nrole = str(node.get("role") or "").strip().lower()
                nbasename = Path(np).name.lower()
                if nrole in ("root_candidate", "modify") or nbasename in ("lib.rs", "mod.rs", "cargo.toml", "build.rs"):
                    if np not in all_plan_paths and np not in nav_companions:
                        nav_companions.append(np)
                    if np not in edit_paths and np not in nav_additive_candidates:
                        nav_additive_candidates.append(np)
        companion_checklist: list[str] = []
        for cand in (
            nav_additive_candidates
            + missing_trait_files
            + list(self.blackboard.get("horizontal_sibling_candidates") or ())
            + list(self.blackboard.get("preserved_unplanned_paths") or ())
        ):
            norm_c = _common.normalize_rel_path(cand)
            if norm_c and not _common.is_non_prod_path(norm_c) and norm_c not in edit_paths and norm_c not in companion_checklist:
                companion_checklist.append(norm_c)
        unread_comp = [c for c in nav_companions if c not in read_now]
        return {
            "gate_issues": gate_issues,
            "unread_focus": unread_focus,
            "unread_comp": unread_comp,
            "scope_mode": scope_mode,
            "scope_needs_nudge": scope_needs_nudge,
            "scope_focus_hint": scope_focus_hint,
            "missing_suspect_traits": [],
            "nav_companions": nav_companions,
            "companion_checklist": companion_checklist,
        }

    def submit_repair_plan(
        self,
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
        concrete_edits, err = self._validate_ordered_edits(ordered_edits)
        if err:
            return err
        repair_units_on = self.blackboard.get("repair_units_enabled", True)
        payload = {
            "action": "plan",
            "selected_chain_id": selected_chain_id,
            "arbitration_rationale": arbitration_rationale,
            "ordered_edits": [e.model_dump() for e in ordered_edits],
            "rust_invariants": rust_invariants or [],
            "api_checklist": api_checklist or [],
            "verification_targets": verification_targets or [],
            "forbidden_edits": forbidden_edits or [],
            "repair_units": [u.model_dump() for u in repair_units or []] if repair_units_on else [],
        }
        try:
            normalized_units = _repair_units.normalize_units(payload, []) if repair_units_on else []
        except ValueError as exc:
            return f"Error in repair units: {exc}. Correct the plan and submit again."
        edit_paths = {_common.normalize_rel_path(e.file) for e in concrete_edits}
        read_now = _qa._activity_inspected_paths(self.activity)
        rem_calls = _rem_explore_calls(self.activity)
        can_nudge = rem_calls is None or rem_calls > 2
        audit = self._collect_scope_and_companion_gates(ordered_edits, edit_paths, normalized_units, read_now)
        can_nudge_now = can_nudge or (
            not audit["unread_focus"]
            and (rem_calls is None or rem_calls >= 1)
        )
        if audit["gate_issues"] and can_nudge_now and not self.activity.get("_plan_gate_nudged"):
            self.activity["_plan_gate_nudged"] = True
            return "\n".join(audit["gate_issues"]) + "\nResolve all item(s) above and re-call submit_repair_plan."

        if audit["scope_mode"] and audit["scope_needs_nudge"] and audit["scope_focus_hint"]:
            self.blackboard["scope_dispute"] = {
                "mode": audit["scope_mode"],
                "plan_files": sorted(edit_paths),
                "flagged": audit["scope_focus_hint"],
                **({"suspect_traits": audit["missing_suspect_traits"]} if audit["missing_suspect_traits"] else {}),
            }
        else:
            self.blackboard.pop("scope_dispute", None)
        if audit["nav_companions"]:
            self.blackboard["dropped_nav_companions"] = audit["nav_companions"]
        else:
            self.blackboard.pop("dropped_nav_companions", None)
        companion_checklist = audit["companion_checklist"]
        payload["companion_checklist"] = companion_checklist[:8]
        if companion_checklist:
            self.blackboard["additive_companion_checklist"] = companion_checklist[:8]
        else:
            self.blackboard.pop("additive_companion_checklist", None)
        if self.candidates is not None:
            error = self.candidates.plan_gate(payload, candidate_id)
            if error:
                in_wrapup = bool(isinstance(self.activity, dict) and self.activity.get("in_wrapup"))
                if can_nudge and not in_wrapup and not self.activity.get("_candidate_gate_nudged"):
                    self.activity["_candidate_gate_nudged"] = True
                    return error
                payload.setdefault("gate_warnings", []).append(error)
        else:
            if candidate_id == "B" and can_nudge and not (isinstance(self.activity, dict) and self.activity.get("in_wrapup")):
                return "Candidate comparison is disabled; submit a plan using the default single mechanism A (candidate_id='A' or '')."
            payload["candidate_id"] = "A"
        loc_obj = self.blackboard.get("localization")
        if isinstance(loc_obj, dict) and loc_obj.get("candidate_chains"):
            chain_prod_paths = {
                _common.normalize_rel_path(n.get("path"))
                for ch in (loc_obj.get("candidate_chains") or [])
                for n in (ch.get("nodes") or [])
                if n.get("path") and not _common.is_non_prod_path(str(n.get("path") or ""))
            }
            if chain_prod_paths and edit_paths and not (chain_prod_paths & edit_paths):
                loc_obj["candidate_chains"] = [{
                    "chain_id": str(payload.get("selected_chain_id") or "C1"),
                    "hypothesis": str(payload.get("arbitration_rationale") or "")[:300],
                    "nodes": [
                        {
                            "path": _common.normalize_rel_path(e.file),
                            "symbol": str(e.symbol or "crate_root"),
                            "kind": "fn",
                            "role": "root_candidate",
                        }
                        for e in concrete_edits[:6]
                    ],
                }]
        self.holder["done"] = True
        self.holder["payload"] = payload
        return "RepairPlan recorded. Handing off to Fixer."

    def request_relocalization(self, reason: str) -> str:
        if int(self.blackboard.get("suggester_relocalize_count") or 0) >= 1 or (
            int(self.blackboard.get("relocalize_count") or 0) >= 1 and self.blackboard.get("last_relocalize_unchanged")
        ):
            return (
                "Error: relocalization was already attempted without uncovering new candidate chains/files. "
                "Do NOT call request_relocalization again; call submit_repair_plan(...) with the best minimal edit on the current codebase."
            )
        self.blackboard["suggester_relocalize_count"] = int(self.blackboard.get("suggester_relocalize_count") or 0) + 1
        self.holder["done"] = True
        self.holder["payload"] = {"action": "relocalize", "reason": reason}
        return "Relocalization requested."


class FixerHandoffService:
    """Validation and handoff persistence for Fixer's unit/QA/escalation tools."""

    def __init__(
        self,
        state: Any,
        blackboard: dict[str, Any],
        activity: dict[str, Any],
        holder: dict[str, Any],
        *,
        allow_escalate: bool,
        coordinator: Any,
    ) -> None:
        self.state = state
        self.blackboard = blackboard
        self.activity = activity
        self.holder = holder
        self.allow_escalate = allow_escalate
        self.coordinator = coordinator

    def complete_repair_unit(self, summary: str) -> str:
        coordinator = self.coordinator
        if coordinator and not coordinator.active and callable(getattr(coordinator, "select", None)):
            coordinator.select()
        if not coordinator or not coordinator.active:
            return "No active repair unit. Finish final verification and call submit_for_qa."
        active_unit = coordinator._unit(coordinator.active)
        selected_prod = {p.as_posix() for p in _common.call_extract_selected(self.state)}
        if hasattr(self.state, "_substantive_changed_paths") and not _qa._documentation_only_patch(
            self.state, self.blackboard.get("issue_contract") or {}
        ):
            substantive_prod = {p.as_posix() for p in self.state._substantive_changed_paths()}
        else:
            substantive_prod = selected_prod
        unit_prod_paths = {
            _common.normalize_rel_path(p)
            for p in (set(active_unit.get("paths") or ()) | set(active_unit.get("touched") or ()))
            if p and not _common.is_non_prod_path(str(p))
        }
        qa_missing_files: set[str] = set()
        if self.blackboard.get("_qa_repair_pending"):
            for req in ((self.blackboard.get("_last_qa_payload") or {}).get("missing_requirements") or []):
                for m in re.findall(r"([A-Za-z0-9_./-]+\.(?:rs|toml))(?!::)", str(req)):
                    qa_missing_files.add(_common.normalize_rel_path(m))
        qa_unit_missing = unit_prod_paths & qa_missing_files
        if qa_unit_missing:
            has_unit_edit = bool(qa_unit_missing & substantive_prod)
        else:
            has_unit_edit = bool(unit_prod_paths & substantive_prod) if unit_prod_paths else bool(substantive_prod)
        if not has_unit_edit:
            qa_alt = (
                " (or call submit_for_qa / escalate_for_replan if this secondary unit is unneeded after QA feedback)"
                if self.blackboard.get("_qa_repair_pending") and substantive_prod
                else ""
            )
            esc_hint = (
                " or call escalate_for_replan if the localization/plan is wrong"
                if self.allow_escalate
                else ""
            )
            return (
                f"Cannot complete repair unit '{coordinator.active}': no substantive production source edits "
                f"exist in {sorted(unit_prod_paths) or 'this unit'}. Implement the fix with edit_file/write_file first"
                f"{esc_hint}{qa_alt}."
            )
        self.holder["done"] = True
        self.holder["payload"] = {"action": "unit_complete", "summary": summary}
        return "Unit handed to Coordinator for verification; do not continue editing."

    def submit_for_qa(self, summary: str, probe_dispute: str = "") -> str:
        changed = self.state.changed_paths()
        selected = _common.call_extract_selected(self.state)
        if not changed or not selected:
            attempts = self.activity.get("no_edit_qa_attempts", 0) + 1
            self.activity["no_edit_qa_attempts"] = attempts
            if self.allow_escalate and attempts >= 2:
                raise _common._AutoEscalate(
                    f"Repeated submit_for_qa calls without production source edits ({attempts} attempts)",
                    {"no_edit_qa_attempts": attempts},
                )
            return (
                "Cannot submit for QA: no source code changes detected in src/. "
                "Edit the target production file with edit_file before calling submit_for_qa."
            )
        coordinator = self.coordinator
        rem_for_coord = _rem_explore_calls(self.activity)
        if (
            coordinator
            and len(getattr(coordinator, "units", ()) or ()) > 1
            and callable(getattr(coordinator, "can_submit", None))
            and not coordinator.can_submit()
            and (rem_for_coord is None or rem_for_coord > 2)
        ):
            v_detail = ""
            if callable(getattr(coordinator, "verify_pending_edited", None)):
                _v_ok, v_detail = coordinator.verify_pending_edited(summary)
            if not coordinator.can_submit():
                if not coordinator.active and callable(getattr(coordinator, "select", None)):
                    coordinator.select()
                pending_uids = [
                    u["unit_id"] for u in coordinator.units
                    if u.get("status") not in ("verified", "completed_unverified")
                ]
                extra = f" ({v_detail[-300:]})" if v_detail else ""
                return (
                    f"Cannot submit for QA yet: multi-unit plan still has incomplete unit(s) {pending_uids}{extra}. "
                    "Finish remaining unit(s) and call `complete_repair_unit` before `submit_for_qa`."
                )
        clean_dispute = str(probe_dispute or "").strip()
        if isinstance(self.blackboard, dict):
            if clean_dispute:
                self.blackboard["probe_dispute"] = clean_dispute[:1200]
            else:
                self.blackboard.pop("probe_dispute", None)
        self.activity["no_edit_qa_attempts"] = 0
        self.holder["done"] = True
        self.holder["payload"] = {
            "action": "qa",
            "summary": summary,
            **({"probe_dispute": clean_dispute[:1200]} if clean_dispute else {}),
        }
        return "Submitted to Patch QA & Verifier."

    def escalate_for_replan(self, reason: str) -> str:
        self.holder["done"] = True
        self.holder["payload"] = {"action": "escalate", "reason": reason}
        return "Escalation recorded. Handing off to Architect for replanning."


class VerifierHandoffService:
    """Deterministic APPROVE/REJECT audit gates for Verifier's `submit_qa_decision`."""

    def __init__(self, state: Any, blackboard: dict[str, Any], activity: dict[str, Any], holder: dict[str, Any]) -> None:
        self.state = state
        self.blackboard = blackboard
        self.activity = activity
        self.holder = holder

    @staticmethod
    def _is_probe_compile_defect(probe: Any) -> bool:
        return bool(
            isinstance(probe, dict)
            and probe.get("probe_type") == "assertion"
            and (
                probe.get("probe_compile_defect")
                or probe.get("differential_quadrant") == "probe_compile_defect"
                or probe.get("status") == "circuit_open"
            )
        )

    @classmethod
    def _is_probe_runtime_failure(cls, probe: Any) -> bool:
        if not isinstance(probe, dict) or cls._is_probe_compile_defect(probe):
            return False
        if probe.get("differential_quadrant") == "env_blocked":
            return False
        if probe.get("probe_type") == "assertion":
            return int(probe.get("tests_failed") or 0) > 0
        return (
            (probe.get("status") == "failed" or int(probe.get("tests_failed") or 0) > 0)
            and not probe.get("untouched_inline_test")
        )

    def _reject_approve(self, msg: str, missing: list[str] | tuple[str, ...] = ()) -> str:
        self.activity["_last_blocked_approve"] = {"reason": msg, "missing": list(missing)}
        return msg

    def _validate_reject(
        self,
        summary: str,
        consistency: str,
        missing_requirements: list[str] | None,
        objections: list[str] | None,
    ) -> str | None:
        if not (objections or missing_requirements):
            return "Error: provide concrete objections or missing_requirements when rejecting."
        if self.state is None:
            return None
        ver_read = _qa._activity_inspected_paths(self.activity)
        rem_calls = _rem_explore_calls(self.activity)
        det_qa_now = self.blackboard.get("_last_det_qa") or {}
        probes = self.activity.get("probe_results") or []
        has_failed_probe = any(self._is_probe_runtime_failure(p) for p in probes)
        only_compile_defect_probes = bool(probes) and all(self._is_probe_compile_defect(p) for p in probes)
        selected_norm = {
            p.as_posix() if hasattr(p, "as_posix") else _common.normalize_rel_path(p)
            for p in (det_qa_now.get("selected") or _common.call_extract_selected(self.state) or ())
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
        ext_assertion_exempt = bool(det_qa_now.get("external_assertion_exempt"))
        probe_circuit_open = any(isinstance(p, dict) and p.get("status") == "circuit_open" for p in probes)
        grounded_source_rejection = (
            inspected_modified
            and cites_concrete_source
            and (
                ext_assertion_exempt
                or probe_circuit_open
                or (bool(probes) and not only_compile_defect_probes)
                or bool(self.activity.get("_reject_probe_nudged"))
            )
        )
        scope_file_cited = bool(self.blackboard.get("scope_audit_mode")) and any(
            re.search(r"[A-Za-z0-9_./-]+\.rs\b", str(txt))
            for txt in list(missing_requirements or ()) + list(objections or ())
        )
        is_hard_static_defect = (
            not det_qa_now.get("ok", True)
            or bool(det_qa_now.get("missing_contract_apis"))
            or bool(det_qa_now.get("existing_test_failures"))
            or bool(det_qa_now.get("added_inline_tests") or det_qa_now.get("modified_inline_tests"))
            or bool(self.blackboard.get("scope_dispute"))
            or scope_file_cited
            or consistency == "conflict"
        )
        cur_rev = getattr(self.state, "_revision", None)
        has_passing_tests = any(
            isinstance(s, dict) and s.get("status") == "passed"
            for s in (det_qa_now.get("existing_test_smoke") or ())
        ) or any(
            isinstance(e, dict)
            and e.get("status") == "passed"
            and (cur_rev is None or e.get("observed_revision") in (None, cur_rev))
            for e in (det_qa_now.get("executed_test_targets") or ())
        )
        probe_enabled = bool(self.blackboard.get("verifier_probe_enabled", True))
        if not is_hard_static_defect and not has_failed_probe and only_compile_defect_probes and not grounded_source_rejection:
            return (
                "Error: your assertion probe(s) failed only due to a probe compile/visibility defect (0 tests ran). "
                "Do NOT reject a compiling production patch solely on an uncompilable probe; inspect modified source / "
                "existing tests and call submit_qa_decision('APPROVE', ...) unless a concrete production defect exists."
            )
        if (
            not is_hard_static_defect
            and not has_failed_probe
            and not (ext_assertion_exempt and grounded_source_rejection)
            and (
                (probe_enabled and has_passing_tests and not probe_circuit_open)
                or (not grounded_source_rejection and (rem_calls is None or rem_calls > 1))
            )
        ):
            self.activity["_reject_probe_nudged"] = True
            return (
                "Error: deterministic checks and existing tests passed cleanly without compiler/API regressions or a failing verifier_probe. "
                "Inspect the modified source file(s) and run verifier_probe to demonstrate a concrete failing assertion or regression before rejecting; "
                "otherwise call submit_qa_decision('APPROVE', ...)."
            )
        return None

    def _validate_approve(self) -> str | None:
        if self.state is None:
            return None
        ver_read = _qa._activity_inspected_paths(self.activity)
        rem_calls = _rem_explore_calls(self.activity)
        det_qa_now = self.blackboard.get("_last_det_qa") or {}
        probes = self.activity.get("probe_results") or []
        assertion_probes = [p for p in probes if p.get("probe_type") == "assertion"]
        if assertion_probes and self._is_probe_runtime_failure(assertion_probes[-1]):
            return self._reject_approve(
                "Error: cannot APPROVE when your latest assertion probe failed "
                f"({assertion_probes[-1].get('failed_tests')}). Call submit_qa_decision('REJECT', ...) "
                "with the failing assertion evidence, or rerun a corrected assertion probe if the probe itself was flawed."
            )
        missing_apis = det_qa_now.get("missing_contract_apis") or []
        passing_assertion_probe = bool(
            assertion_probes
            and assertion_probes[-1].get("status") == "passed"
            and int(assertion_probes[-1].get("tests_passed") or 0) > 0
            and assertion_probes[-1].get("baseline_status") != "passed_on_baseline"
            and assertion_probes[-1].get("differential_quadrant") != "vacuous_pass"
        )
        if (
            missing_apis
            and not det_qa_now.get("documentation_only")
            and (any("private/unexported" in m for m in missing_apis) or not passing_assertion_probe)
        ):
            return self._reject_approve(
                "Error: cannot APPROVE while requested new API(s) are missing or not publicly exported: "
                f"{missing_apis}. Implement/export them as pub (or pub use) and verify externally, "
                "or call submit_qa_decision('REJECT', ...).",
                missing_apis,
            )
        smoke_ok_now = any(
            isinstance(item, dict) and item.get("status") == "passed"
            for item in (det_qa_now.get("existing_test_smoke") or [])
        )
        selected_for_probe = det_qa_now.get("selected") or _common.call_extract_selected(self.state)
        if selected_for_probe and not det_qa_now.get("documentation_only"):
            has_rs_edit = any(str(p).endswith(".rs") for p in selected_for_probe)
            ref_files = [
                str(x).replace("\\", "/").lower()
                for x in ((self.blackboard.get("issue_contract") or {}).get("referenced_files") or [])
            ]
            explicit_manifest_issue = any(rf.endswith("cargo.toml") or rf.endswith("build.rs") for rf in ref_files)
            if not has_rs_edit and not explicit_manifest_issue and (rem_calls is None or rem_calls > 1):
                return self._reject_approve(
                    "Error: cannot APPROVE a patch that modifies only config/manifest files (zero .rs source edits) "
                    "for a non-documentation issue. Verify whether a Rust source fix is required and call REJECT if so."
                )
        affected_manifests: set[str] = set()
        affected_pkgs: set[str] = set()
        if selected_for_probe and getattr(self.state, "root", None):
            root_p = Path(self.state.root).resolve()
            for mf in _common.find_cargo_manifests_for_paths(root_p, selected_for_probe):
                affected_manifests.add(mf.relative_to(root_p).as_posix() if mf.is_relative_to(root_p) else mf.as_posix())
                try:
                    m_pkg = re.search(r'(?m)^\s*name\s*=\s*"([^"]+)"', mf.read_text(encoding="utf-8", errors="replace")[:4000])
                    if m_pkg:
                        affected_pkgs.add(m_pkg.group(1).strip())
                except OSError:
                    pass

        untested_targets_now = [
            str(x).strip() for x in (det_qa_now.get("untested_integration_targets") or ()) if str(x).strip()
        ]
        related_tests_now = [str(t) for t in (det_qa_now.get("related_existing_tests") or ())]
        related_stems = {Path(rt.split("::", 1)[0]).stem for rt in related_tests_now if "::" in rt}
        rt_bb = self.blackboard.get("reduced_tests") or {}
        rec_target_names = {
            str(r.get("test_target") or "").strip()
            for r in (rt_bb.get("recommended_targets") or ())
            if isinstance(r, dict) and not r.get("lib") and r.get("test_target")
        }
        high_signal_untested = [
            ut for ut in untested_targets_now
            if (ut.rsplit(":", 1)[-1] in related_stems)
            or (ut.rsplit(":", 1)[-1] in rec_target_names)
        ]
        probe_enabled = self.blackboard.get("verifier_probe_enabled", True)
        if probe_enabled and high_signal_untested and not smoke_ok_now and (rem_calls is None or rem_calls > 2):
            probed_targets = {str(p.get("test_target") or "").strip() for p in probes if p.get("status") == "passed"}
            still_unprobed = [ut for ut in high_signal_untested if ut.rsplit(":", 1)[-1] not in probed_targets]
            if still_unprobed:
                return self._reject_approve(
                    f"Error: cannot APPROVE while related/snapshot integration test target(s) {still_unprobed[:4]} "
                    "in modified crate(s) have not been executed. Run verifier_probe(probe_type='existing_test' or 'snapshot', "
                    "test_target=...) on the relevant target before calling APPROVE.",
                    still_unprobed[:4],
                )
        return None

    def submit_qa_decision(
        self,
        decision: str,
        summary: str,
        missing_requirements: list[str] | None = None,
        objections: list[str] | None = None,
        plan_consistency: str = "not_checked",
        plan_conflicts: list[str] | None = None,
        explanation: str = "",
    ) -> str:
        norm = decision.strip().upper()
        if norm not in ("APPROVE", "REJECT"):
            return "Error: decision must be 'APPROVE' or 'REJECT'."
        consistency = plan_consistency.strip().lower()
        if consistency not in ("consistent", "conflict", "not_checked", "not_applicable"):
            return "Error: plan_consistency must be consistent, conflict, not_checked, or not_applicable."
        has_plan = bool(self.blackboard.get("repair_plan"))
        if not has_plan and consistency == "consistent":
            consistency = "not_applicable"
            plan_conflicts = []
        if consistency == "conflict" and not plan_conflicts:
            return "Error: describe the observed plan_conflicts with supporting evidence."
        if plan_conflicts and consistency != "conflict":
            return "Error: set plan_consistency='conflict' when reporting plan_conflicts."
        if consistency == "conflict" and not _qa._plan_conflict_explanation_has_issue_basis(
            explanation, self.blackboard.get("issue_contract")
        ):
            return (
                "Error: explain how the conflict relates to the issue contract and concrete test, caller, "
                "API, compile, or runtime evidence in the `explanation` parameter (not only `summary`)."
            )
        if consistency == "not_applicable" and has_plan:
            return "Error: an Architect plan exists; audit it or select not_checked."
        if consistency in ("consistent", "conflict") and not has_plan:
            return "Error: no Architect plan exists; select not_applicable or not_checked."
        if norm == "REJECT":
            err = self._validate_reject(summary, consistency, missing_requirements, objections)
            if err:
                return err
        elif norm == "APPROVE":
            err = self._validate_approve()
            if err:
                return err
        self.holder["done"] = True
        self.holder["payload"] = {
            "decision": norm,
            "summary": summary,
            "missing_requirements": missing_requirements or [],
            "objections": objections or [],
            "plan_consistency": consistency,
            "plan_conflicts": plan_conflicts or [],
            "explanation": explanation,
        }
        return f"QA decision recorded: {norm}"
