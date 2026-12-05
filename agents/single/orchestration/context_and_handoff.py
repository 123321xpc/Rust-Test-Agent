"""Shared context assembly, handoff cards, Navigator frontier tracking, and coordination milestones."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import importlib.util
import sys
from pathlib import Path


def _load_locate_module(rel_path: str):
    loader = sys.modules.get("_single_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[1] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_single_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_single_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)

_hooks = _load_locate_module("orchestration/facade_hooks.py")
_call_hook = _hooks.call_hook
_contracts = _load_locate_module("orchestration/contracts_and_routing.py")
_StageBudgetReached = _contracts._StageBudgetReached
_StageReserveReached = _contracts._StageReserveReached
_client_calls_made = _contracts._client_calls_made
_client_remaining_calls = _contracts._client_remaining_calls
_is_non_prod_path = _contracts._is_non_prod_path
_rust_impact = _load_locate_module("rust_impact.py")
_rust_slicer = _load_locate_module("rust_slicer.py")
_rust_ckg_helpers = _load_locate_module("rust_ckg.py")
_has_non_ref_param_lifetime = _rust_ckg_helpers.has_non_ref_param_lifetime


def _qa_mod():
    return _load_locate_module("orchestration/qa_checks.py")


def _role_mod():
    return _load_locate_module("orchestration/role_tools_and_llm.py")


def _call_extract_selected(state: Any) -> list[Path]:
    return _call_hook("_extract_selected_source_paths", _qa_mod()._extract_selected_source_paths, state)


def _build_snippet_context(
    root: Path,
    chains: list[dict[str, Any]],
    max_chars: int = 7500,
    *,
    blackboard: dict[str, Any] | None = None,
    ckg: Any = None,
) -> str:
    """Pre-load compact line-numbered Repair-Feasible Slices around candidate chain nodes."""
    text, stats = _rust_slicer.build_sliced_snippet_context(
        root,
        chains,
        blackboard=blackboard,
        ckg=ckg,
        max_chars=max_chars,
    )
    if isinstance(blackboard, dict) and stats:
        blackboard["slice_stats"] = stats
    return text


def _format_reduced_tests_block(blackboard: dict[str, Any] | None, *, limit: int = 3) -> str:
    """Format a 1-2 line Recommended Reduced Tests (T_R) summary for Fixer and Verifier."""
    if not isinstance(blackboard, dict):
        return ""
    rt = blackboard.get("reduced_tests") or {}
    recs = rt.get("recommended_targets") or []
    if not recs:
        return ""
    parts: list[str] = []
    for rec in recs[:limit]:
        m = rec.get("manifest_path") or "Cargo.toml"
        tgt = "lib=True" if rec.get("lib") else f"test_target='{rec.get('test_target', '')}'"
        tf = f", test_filter='{rec['test_filter']}'" if rec.get("test_filter") else ""
        parts.append(f"{m}: {tgt}{tf} ({rec.get('matched_count', 0)}/{rec.get('total_in_target', 0)})")
    header = f"Recommended Reduced Tests (T_R: direct={rt.get('direct_count', 0)}, impact={rt.get('impact_count', 0)}): "
    if len(parts) <= 2:
        return header + " | ".join(parts)
    return header + " | ".join(parts[:2]) + "\n  | " + " | ".join(parts[2:])


def _priority_paths_from_blackboard(blackboard: dict[str, Any] | None) -> set[str]:
    """Identify core issue-referenced, root_candidate, and CKG consumer paths to retain in shared memory."""
    if not isinstance(blackboard, dict):
        return set()
    priorities: set[str] = set()
    contract = blackboard.get("issue_contract") or {}
    for rf in contract.get("referenced_files") or []:
        if rf:
            priorities.add(str(rf).replace("\\", "/"))
    loc = blackboard.get("localization") or {}
    for ch in (loc.get("candidate_chains") or loc.get("ckg_suggested_chains") or []):
        for node in ch.get("nodes") or []:
            p = node.get("path")
            if p and (str(node.get("role") or "").strip().lower() in ("root_candidate", "modify") or not priorities):
                priorities.add(str(p).replace("\\", "/"))
    for cp in blackboard.get("ckg_impact_consumers") or []:
        if cp:
            priorities.add(str(cp).replace("\\", "/"))
    return priorities


def _preload_consumer_excerpts(
    blackboard: dict[str, Any],
    state: Any,
    surface: dict[str, Any],
    effective_files: set[str],
    *,
    limit: int = 3,
) -> None:
    """Pre-load compact numbered excerpts for top external CKG impact consumers into shared cache."""
    root_dir = getattr(state, "root", None)
    if root_dir is None or not surface:
        return
    root = Path(root_dir).resolve()
    reads = blackboard.setdefault("shared_read_excerpts", {})
    priority_paths = _priority_paths_from_blackboard(blackboard)
    loaded = 0
    seen_sites: set[tuple[str, int]] = set()
    for item in surface.get("consumers") or []:
        rel = str(item.get("path") or "").replace("\\", "/")
        if not rel or rel in effective_files or _is_non_prod_path(rel):
            continue
        ln = int(item.get("line") or 1)
        s_line = max(1, ln - 8)
        e_line = s_line + 30
        if (rel, s_line) in seen_sites:
            continue
        seen_sites.add((rel, s_line))
        fpath = (root / rel).resolve()
        if not fpath.is_file() or not fpath.is_relative_to(root):
            continue
        try:
            lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        e_line = min(len(lines), e_line)
        if s_line > e_line:
            continue
        excerpt = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s_line, e_line + 1))
        key = f"{rel}:{s_line}-{e_line}"
        _store_excerpt_with_priority(reads, key, excerpt, limit=14, priority_paths=priority_paths)
        loaded += 1
        if loaded >= limit:
            break


_STDLIB_SUBMOD_TYPE_RE = re.compile(
    r"\b(?:std|core|alloc)::(num|cell|sync|time|fmt|ops|cmp|ptr|mem|slice|str|ffi|task|pin|borrow|convert|future)::([A-Z][A-Za-z0-9_]*)\b"
)


def _collect_stdlib_module_sibling_excerpts(
    root: Path,
    blackboard: dict[str, Any],
    chains: list[dict[str, Any]],
    *,
    max_chars: int = 1400,
) -> str:
    """When targeting std/core wrapper types (e.g. std::num::*), surface sibling module impls, lib.rs facade, and build.rs."""
    issue_txt = str(blackboard.get("issue_text") or "")
    syms_txt = " ".join(str(s) for s in ((blackboard.get("issue_contract") or {}).get("requested_symbols") or ()))
    mods = list(dict.fromkeys(m.group(1) for m in _STDLIB_SUBMOD_TYPE_RE.finditer(f"{issue_txt}\n{syms_txt}")))
    if not mods:
        return ""
    root_res = Path(root).resolve()
    chain_files: list[str] = []
    manifests: list[Path] = []
    for ch in chains or ():
        for node in ch.get("nodes") or ():
            rel = str(node.get("path") or "").replace("\\", "/").lstrip("./")
            if rel.endswith(".rs") and rel not in chain_files:
                chain_files.append(rel)
                cur = (root_res / rel).parent
                while cur != root_res.parent:
                    mf = cur / "Cargo.toml"
                    if mf.is_file() and mf not in manifests:
                        manifests.append(mf)
                        break
                    cur = cur.parent
    candidate_files = list(chain_files[:4])
    for mf in manifests[:2]:
        for extra in (mf.parent / "src" / "lib.rs", mf.parent / "build.rs"):
            if extra.is_file() and extra.is_relative_to(root_res):
                erel = extra.relative_to(root_res).as_posix()
                if erel not in candidate_files:
                    candidate_files.append(erel)
    if not candidate_files:
        return ""
    mod_pat = re.compile(r"\b(?:" + "|".join(re.escape(m) for m in mods) + r")::[A-Za-z_][A-Za-z0-9_]*")
    blocks: list[str] = []
    used = 0
    for rel in candidate_files:
        fpath = root_res / rel
        if not fpath.is_file():
            continue
        try:
            lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        hit_line = None
        if rel.endswith("build.rs"):
            for i, ln in enumerate(lines, 1):
                if "rustc-cfg=" in ln:
                    hit_line = i
        else:
            for i, ln in enumerate(lines, 1):
                if mod_pat.search(ln):
                    hit_line = i
                    break
        if hit_line is None:
            continue
        s_ln = max(1, hit_line - 2)
        e_ln = min(len(lines), hit_line + 8)
        snippet = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s_ln, e_ln + 1))
        blk = f"--- {rel}:{s_ln}-{e_ln} ---\n{snippet}"
        if used + len(blk) + 2 > max_chars:
            continue
        blocks.append(blk)
        used += len(blk) + 2
        if len(blocks) >= 4:
            break
    if not blocks:
        return ""
    return (
        f"Stdlib-Module Sibling References ({', '.join(mods)}::*, crate facade & build.rs):\n"
        + "\n".join(blocks)
    )


def _collect_same_dir_sibling_summary(
    root: Path,
    files_or_chains: Any,
    *,
    ckg: Any = None,
    max_chars: int = 900,
) -> str:
    """When targeting a `<dir>/mod.rs` submodule, summarize untouched sibling `.rs` files in `<dir>`."""
    root_res = Path(root).resolve()
    seed_paths: list[str] = []
    for item in files_or_chains or ():
        if isinstance(item, dict) and "nodes" in item:
            for n in item.get("nodes") or ():
                p = str(n.get("path") or "").replace("\\", "/").lstrip("./")
                if p and p not in seed_paths:
                    seed_paths.append(p)
        else:
            p = str(item or "").replace("\\", "/").lstrip("./")
            if p and p not in seed_paths:
                seed_paths.append(p)
    mod_dirs: list[Path] = []
    for rel in seed_paths:
        if not rel.endswith("/mod.rs") and rel != "mod.rs":
            continue
        d = (root_res / rel).parent
        if d.is_dir() and d.is_relative_to(root_res) and d not in mod_dirs:
            mod_dirs.append(d)
    if not mod_dirs:
        return ""
    seed_set = set(seed_paths)
    lines: list[str] = []
    used = 0
    for d in mod_dirs[:2]:
        rs_siblings = sorted(
            f for f in d.glob("*.rs")
            if f.is_file() and f.name != "mod.rs" and not f.name.startswith("test_")
        )
        if not rs_siblings or len(rs_siblings) > 12:
            continue
        for sib in rs_siblings:
            rel = sib.relative_to(root_res).as_posix()
            if rel in seed_set or _is_non_prod_path(rel):
                continue
            sigs: list[str] = []
            if ckg is not None and hasattr(ckg, "get_parsed_file"):
                pf = ckg.get_parsed_file(sib)
                if pf is not None:
                    for it in pf.items:
                        if it.get("is_test"):
                            continue
                        kind = it.get("kind")
                        name = str(it.get("name") or "").strip()
                        if kind == "macro":
                            sigs.append(f"macro {name}! (L{it.get('line', 1)})")
                        elif kind in ("struct", "enum", "trait", "fn") and str(it.get("vis") or "").startswith("pub"):
                            sigs.append(f"{kind} {name} (L{it.get('line', 1)})")
                        if len(sigs) >= 4:
                            break
            if not sigs:
                try:
                    txt = sib.read_text(encoding="utf-8", errors="replace")[:4000]
                except OSError:
                    continue
                for idx_l, ln in enumerate(txt.splitlines(), 1):
                    m = re.match(r"^\s*(?:macro_rules!\s+([A-Za-z_]\w*)|pub(?:\([^)]*\))?\s+(?:struct|enum|trait|fn)\s+([A-Za-z_]\w*))", ln)
                    if m:
                        sigs.append(f"{m.group(1) or m.group(2)} (L{idx_l})")
                        if len(sigs) >= 4:
                            break
            if sigs:
                entry = f"- {rel}: " + ", ".join(sigs)
                if used + len(entry) + 1 <= max_chars:
                    lines.append(entry)
                    used += len(entry) + 1
                    if len(lines) >= 8:
                        break
        if len(lines) >= 8:
            break
    if not lines:
        return ""
    return "Same-Directory Sibling Modules (check paired macros/handlers):\n" + "\n".join(lines)


def _build_shared_context(
    root: Path,
    blackboard: dict[str, Any],
    chains: list[dict[str, Any]],
    max_chars: int = 6000,
    *,
    ckg: Any = None,
) -> str:
    """Combine sliced chain excerpts with CatCoder 1-hop Type Context, contracts & CKG notes."""
    parts: list[str] = []
    used = 0

    chain_ctx = _build_snippet_context(
        root,
        chains,
        max_chars=min(6500, int(max_chars * 0.78)),
        blackboard=blackboard,
        ckg=ckg,
    )
    if chain_ctx:
        parts.append(chain_ctx)
        used += len(chain_ctx)

    type_ctx_text = ""
    if ckg is not None and hasattr(ckg, "extract_type_context"):
        try:
            st = blackboard.get("slice_stats") or {}
            contract = blackboard.get("issue_contract") or {}
            dyn_obs = blackboard.get("dynamic_observations") or {}
            chain_syms = [
                str(n.get("symbol") or "")
                for ch in (chains or ())
                for n in (ch.get("nodes") or ())
                if n.get("symbol")
            ]
            seed_types = list(dict.fromkeys(
                list(st.get("active_types") or ())
                + list(contract.get("requested_symbols") or ())
                + list(dyn_obs.get("symbols") or ())
            ))
            seed_symbols = list(dict.fromkeys(
                chain_syms
                + list(st.get("active_symbols") or ())
                + list(contract.get("requested_symbols") or ())
            ))
            query_terms = list(dict.fromkeys(
                list(contract.get("requested_symbols") or ())
                + list(contract.get("new_api_candidates") or ())
                + list(dyn_obs.get("symbols") or ())
                + chain_syms
            ))
            type_budget = min(1800, max(700, max_chars // 5))
            tc = ckg.extract_type_context(
                seed_types,
                seed_symbols=seed_symbols,
                query_terms=query_terms,
                exclude_tests=True,
                max_types=5,
                max_methods_per_type=8,
                max_chars=type_budget,
                allow_1hop_neighbors=True,
            )
            type_ctx_text = str(tc.get("text") or "")
            if isinstance(blackboard, dict):
                st_mut = blackboard.setdefault("slice_stats", {})
                st_mut["type_context_types"] = len(tc.get("types") or ())
                st_mut["type_context_chars"] = len(type_ctx_text)
        except Exception:
            type_ctx_text = ""

    if type_ctx_text and used + len(type_ctx_text) <= max_chars:
        parts.append(type_ctx_text)
        used += len(type_ctx_text)

    sib_mod_ctx = _collect_stdlib_module_sibling_excerpts(root, blackboard, chains)
    if sib_mod_ctx and used + len(sib_mod_ctx) <= max_chars:
        parts.append(sib_mod_ctx)
        used += len(sib_mod_ctx)

    dir_sib_ctx = _collect_same_dir_sibling_summary(root, chains, ckg=ckg)
    if dir_sib_ctx and used + len(dir_sib_ctx) <= max_chars:
        parts.append(dir_sib_ctx)
        used += len(dir_sib_ctx)

    ckg_notes = blackboard.get("shared_ckg_notes") or {}
    reserve_for_ckg = min(1500, max_chars // 4) if ckg_notes else 0

    shared_reads = blackboard.get("shared_read_excerpts") or {}
    priority_paths = _priority_paths_from_blackboard(blackboard)
    chain_paths = {
        str(n.get("path") or "").replace("\\", "/")
        for ch in (chains or ())
        for n in (ch.get("nodes") or ())
        if n.get("path")
    }
    consumer_exempt = {
        str(p).replace("\\", "/")
        for p in (blackboard.get("ckg_impact_consumers") or ())
        if p and str(p).replace("\\", "/") not in chain_paths
    }
    ordered_reads = sorted(
        shared_reads.items(),
        key=lambda kv: (0 if kv[0].split(":", 1)[0].replace("\\", "/") in priority_paths else 1),
    )
    verbatim_ranges = (blackboard.get("slice_stats") or {}).get("verbatim_ranges") or ()
    for key, text_val in ordered_reads:
        if not text_val:
            continue
        if text_val[:80] in chain_ctx:
            continue
        k_path, _, k_rng = str(key).partition(":")
        k_lo, _, k_hi = k_rng.partition("-")
        norm_k_path = k_path.replace("\\", "/")
        if k_lo.isdigit() and k_hi.isdigit() and any(
            vr_p == norm_k_path and vr_s <= int(k_lo) and int(k_hi) <= vr_e
            for vr_p, vr_s, vr_e in verbatim_ranges
        ):
            continue
        ex_sliced = _rust_slicer.slice_shared_read_excerpt(
            key,
            text_val,
            blackboard=blackboard,
            chains=chains,
            exempt_paths=consumer_exempt,
            max_display_lines=56,
        )
        display_text = ex_sliced["text"]
        if ex_sliced.get("sliced") and isinstance(blackboard, dict):
            st = blackboard.setdefault("slice_stats", {})
            st["shared_sliced_excerpts"] = int(st.get("shared_sliced_excerpts", 0)) + 1
            st["omitted_lines"] = int(st.get("omitted_lines", 0)) + int(ex_sliced.get("omitted_lines", 0))
        slice_tag = " [SLICED]" if ex_sliced.get("sliced") else ""
        block = f"--- Cached Read ({key}){slice_tag} ---\n{display_text}"
        if used + len(block) > max_chars - reserve_for_ckg:
            continue
        parts.append(block)
        used += len(block)

    for tgt, note_val in ckg_notes.items():
        if not note_val:
            continue
        block = f"--- CKG Neighborhood ({tgt}) ---\n{note_val}"
        if used + len(block) > max_chars:
            continue
        parts.append(block)
        used += len(block)

    return "\n\n".join(parts)


def _compact_handoff_text(value: Any, limit: int = 320) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


def build_handoff_card(
    issue_contract: dict[str, Any],
    blackboard: dict[str, Any],
    *,
    det_qa: dict[str, Any] | None = None,
    qa_feedback: str = "",
    failure_route: str = "",
    active_unit: dict[str, Any] | None = None,
) -> str:
    """Build a compact five-line Fixer handoff from structured state.

    Scopes edits/constraints to the active repair unit when present so large plans
    never lose downstream contract obligations via fixed-index truncation.
    """
    loc = blackboard.get("localization") or {}
    plan = blackboard.get("repair_plan") or {}
    chains = loc.get("candidate_chains") or loc.get("ckg_suggested_chains") or []
    root_paths = []
    for chain in chains[:3]:
        for node in (chain.get("nodes") or [])[:3]:
            path = node.get("path")
            if path and path not in root_paths:
                root_paths.append(path)

    unit_ledger = blackboard.get("repair_units") or {}
    verified_units = [
        u.get("unit_id") for u in (unit_ledger.get("units") or [])
        if u.get("status") == "verified" and u.get("unit_id")
    ]
    all_edits = plan.get("ordered_edits") or []
    unit_work = (active_unit or {}).get("work") or []
    if unit_work:
        selected_edits = unit_work[:10]
        extra_edits = max(0, len(all_edits) - len(selected_edits))
    else:
        priority_set = _priority_paths_from_blackboard(blackboard) | set(root_paths)
        prioritized = sorted(
            all_edits,
            key=lambda e: (0 if str(e.get("file") or "").replace("\\", "/") in priority_set else 1),
        )
        selected_edits = prioritized[:8]
        extra_edits = max(0, len(all_edits) - len(selected_edits))

    edits = [
        _compact_handoff_text({
            "file": edit.get("file"),
            "symbol": edit.get("symbol"),
            "action": edit.get("action"),
            "description": edit.get("description"),
        }, 260)
        for edit in selected_edits
    ]
    if extra_edits:
        edits.append(f"(+{extra_edits} more plan edit(s) in other units)")

    api_items: list[str] = []
    for item in (
        list(issue_contract.get("requested_symbols") or [])
        + list(loc.get("new_public_apis") or [])
        + list(issue_contract.get("new_api_candidates") or [])
        + list(plan.get("api_checklist") or [])
    ):
        s = str(item).strip()
        if s and s not in api_items:
            api_items.append(s)
    contract = ", ".join(api_items) or "no named API"
    expected = (
        _compact_handoff_text(plan.get("arbitration_rationale") or loc.get("summary") or issue_contract.get("expected_result_excerpt"), 260)
        or "follow the issue's stated behavior"
    )

    unit_paths = set((active_unit or {}).get("paths") or [])
    raw_invariants = list(plan.get("rust_invariants") or [])
    raw_forbidden = list(plan.get("forbidden_edits") or [])
    if unit_paths:
        raw_invariants.sort(key=lambda x: (0 if any(p in str(x) for p in unit_paths) else 1))
        raw_forbidden.sort(key=lambda x: (0 if any(p in str(x) for p in unit_paths) else 1))
    invariants = "; ".join(_compact_handoff_text(x, 180) for x in raw_invariants[:6]) or "preserve unrelated behavior"
    forbidden = "; ".join(_compact_handoff_text(x, 160) for x in raw_forbidden[:6]) or "none recorded"

    qa = _compact_handoff_text(qa_feedback, 420) or "none"
    if plan.get("_qa_conflicts"):
        qa += f"; plan_conflicts_superseded_by_qa={_compact_handoff_text(plan['_qa_conflicts'], 220)}"
    if det_qa:
        qa = _compact_handoff_text(
            f"deterministic_ok={det_qa.get('ok')}; missing={det_qa.get('missing_contract_apis') or []}; "
            f"doctest_shifts={(det_qa.get('hygiene') or {}).get('doctest_shifts') or []}; feedback={qa}",
            520,
        )
    unit_tag = ""
    if active_unit and active_unit.get("unit_id"):
        unit_tag = f" unit={active_unit['unit_id']}"
        if active_unit.get("expected_outcome"):
            unit_tag += f" (expect={_compact_handoff_text(active_unit['expected_outcome'], 140)})"
    if verified_units:
        unit_tag += f" verified_units={verified_units}"

    consumer_paths = [
        str(p) for p in (blackboard.get("ckg_impact_consumers") or [])
        if p and p not in root_paths
    ][:4]
    consumer_seg = f"; consumers={', '.join(consumer_paths)}" if consumer_paths else ""

    concrete_selected_paths = {
        str(edit.get("file") or "").replace("\\", "/").lstrip("./")
        for edit in selected_edits
        if (edit.get("action") or "modify").strip().lower() in ("modify", "add") and edit.get("file")
    }
    concrete_all_plan_paths = {
        str(edit.get("file") or "").replace("\\", "/").lstrip("./")
        for edit in all_edits
        if (edit.get("action") or "modify").strip().lower() in ("modify", "add") and edit.get("file")
    }
    excluded_planned = concrete_selected_paths | concrete_all_plan_paths
    companion_items: list[str] = []
    if plan or blackboard.get("horizontal_sibling_candidates"):
        raw_comp = (
            list(plan.get("companion_checklist") or [])
            + list(blackboard.get("additive_companion_checklist") or [])
            + list(blackboard.get("horizontal_sibling_candidates") or [])
            + list(blackboard.get("dropped_nav_companions") or [])
            + list(root_paths)
        )
        for item in raw_comp:
            norm_it = str(item or "").replace("\\", "/").lstrip("./")
            if norm_it and norm_it not in excluded_planned and norm_it not in companion_items:
                companion_items.append(norm_it)
    companion_seg = (
        f"; companion_checklist={', '.join(companion_items[:6])} (verify & edit if contract requires)"
        if companion_items
        else ""
    )

    return "\n".join([
        f"1. Contract: APIs={contract}; expected={expected}",
        f"2. Root: paths={', '.join(root_paths[:6]) or 'relocalize from issue'}{consumer_seg}; summary={_compact_handoff_text(loc.get('summary'), 260)}",
        f"3. Plan: chain={plan.get('selected_chain_id') or 'direct'}{unit_tag}; edits={' | '.join(edits) or 'minimal root-cause edit'}{companion_seg}",
        f"4. Constraints: invariants={_compact_handoff_text(invariants, 520)}; forbidden={_compact_handoff_text(forbidden, 420)}",
        f"5. QA/route: {qa}; failure_route={failure_route or 'normal'}",
    ])


def _classify_failure_route(
    reason: str,
    stuck_status: dict[str, Any] | None = None,
    *,
    prefer_navigator_on_stall: bool = False,
) -> str:
    """Classify a failed repair for targeted Navigator or Architect routing."""
    text = (reason or "") + " " + json.dumps(stuck_status or {}, ensure_ascii=False)
    low = text.lower()
    if "read-only exploration stalled" in low:
        return "navigator" if prefer_navigator_on_stall else "architect"
    localization_signals = (
        "wrong file", "wrong module", "wrong symbol", "unrelated file", "out of scope",
        "localization", "mislocalized", "relocalize", "re-localize", "candidate chain", "no relevant source",
    )
    trait_signals = (
        "trait", "lifetime", "borrow", "type mismatch", "bound", "associated type",
        "method takes", "expected .* argument", "compiler error",
    )
    if any(signal in low for signal in localization_signals):
        return "navigator"
    if any(signal in low for signal in trait_signals):
        return "architect"
    return "architect"


def _extract_trait_files_from_scope(scope_txt: str) -> list[str]:
    """Extract files with traits/trait-fns > 0 from Horizontal Scope Inventory."""
    return [
        f for f, _cnt in re.findall(
            r"^\s*\*\s+([^\s:]+):\s*traits/trait-fns=([1-9]\d*)",
            scope_txt or "",
            re.MULTILINE,
        )
    ]


def _extract_suspect_rpitit_trait_files(scope_txt: str, trait_files: list[str] | None = None) -> list[str]:
    """Identify pub trait files flagged with [suspect] RPITIT lifetimes (`-> impl` / `async fn` without return-type `'lt`)."""
    tfiles = trait_files if trait_files is not None else _extract_trait_files_from_scope(scope_txt)
    if not scope_txt or not tfiles:
        return []
    trait_set = set(tfiles)
    lt_re = re.compile(r"'(?!static\b|_+\b)[A-Za-z_]\w*")
    found: set[str] = set()
    for line in scope_txt.splitlines():
        m = re.match(r"^\s*-\s+([^\s:]+):\d+\s+\[suspect\]\s+\[(?:trait|fn)\]\s+(.*)$", line)
        if not m:
            continue
        rel = m.group(1).replace("\\", "/").lstrip("./")
        if rel not in trait_set:
            continue
        rest = m.group(2)
        if not re.search(r"\bpub(?:\([^)]*\))?\s+trait\b", rest):
            continue
        if "-> impl " not in rest and "async fn " not in rest:
            continue
        if "->" in rest:
            _pre, ret_part = rest.split("->", 1)
            if lt_re.search(ret_part):
                continue
        fn_decl = re.search(r"\bfn\s+[A-Za-z_]\w*\s*<([^>]+)>", rest)
        if fn_decl:
            decl_lts = set(lt_re.findall(fn_decl.group(1)))
            if decl_lts and all(_has_non_ref_param_lifetime(rest, lt) for lt in decl_lts):
                continue
        found.add(rel)
    return [f for f in tfiles if f in found]


def _lifetime_counterevidence_files(
    state: Any, blackboard: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    """Return mapping of files that observed concrete compiler lifetime errors (e.g. E0491) -> codes."""
    merged: dict[str, set[str]] = {}
    bb_map = (blackboard or {}).get("lifetime_counterevidence_files")
    if isinstance(bb_map, dict):
        for k, vals in bb_map.items():
            if k:
                merged.setdefault(str(k).replace("\\", "/").lstrip("./"), set()).update(str(v) for v in (vals or ()))
    if state is not None and hasattr(state, "lifetime_error_files"):
        for k, vals in (state.lifetime_error_files() or {}).items():
            if k:
                merged.setdefault(str(k).replace("\\", "/").lstrip("./"), set()).update(str(v) for v in (vals or ()))
    out = {k: sorted(v) for k, v in merged.items() if v}
    if isinstance(blackboard, dict) and out:
        blackboard["lifetime_counterevidence_files"] = out
    return out


def _resolve_escalation_target(ctx: SimpleNamespace, raw_route: str) -> tuple[str, str]:
    """Map classified failure route to target role while preventing no-op relocalization loops."""
    reloc_cnt = int(ctx.blackboard.get("relocalize_count") or 0)
    if raw_route == "navigator":
        if reloc_cnt >= 2 or (reloc_cnt >= 1 and ctx.blackboard.get("last_relocalize_unchanged")):
            return "architect", "suggester"
        return "navigator", "navigator"
    if _architect_replan_exhausted(ctx, max_replans=1) and reloc_cnt == 0:
        return "navigator", "navigator"
    return raw_route, "suggester"


def _store_excerpt_with_priority(
    store: dict[str, str], key: str, value: str, *, limit: int, priority_paths: set[str],
) -> None:
    if len(store) >= limit and key not in store:
        evict = next(
            (rk for rk in store if rk.split(":", 1)[0].replace("\\", "/") not in priority_paths),
            next(iter(store)),
        )
        store.pop(evict, None)
    store[key] = value


def _merge_activity_into_blackboard(blackboard: dict[str, Any], activity: dict[str, Any]) -> None:
    reads = blackboard.setdefault("shared_read_excerpts", {})
    priority_paths = _priority_paths_from_blackboard(blackboard)
    for k, v in (activity.get("read_excerpts") or {}).items():
        _store_excerpt_with_priority(reads, k, v, limit=14, priority_paths=priority_paths)
    ckg = blackboard.setdefault("shared_ckg_notes", {})
    for k, v in (activity.get("ckg_notes") or {}).items():
        if len(ckg) >= 8 and k not in ckg:
            ckg.pop(next(iter(ckg)), None)
        ckg[k] = v
    if activity.get("visible_nodes"):
        blackboard["locate_visible_nodes"] = list(activity["visible_nodes"])[:12]
    if activity.get("context_nodes"):
        blackboard["locate_context_nodes"] = list(activity["context_nodes"])[:12]
    if activity.get("pruned_nodes"):
        existing_pruned = blackboard.setdefault("locate_pruned_nodes", [])
        for pn in activity["pruned_nodes"]:
            if pn and pn not in existing_pruned:
                existing_pruned.append(pn)


def _norm_locate_node(raw: str) -> str:
    return str(raw or "").strip().replace("\\", "/")


def _record_read_range(
    activity: dict[str, Any],
    path: str,
    start_line: Any,
    end_line: Any,
    revision: Any,
    seq: int,
) -> None:
    """Remember the line range a read covered so later contained ranges can be skipped."""
    norm_path = _norm_locate_node(path)
    if not norm_path:
        return
    try:
        start = int(start_line) if start_line is not None else 1
    except (TypeError, ValueError):
        start = 1
    try:
        end = int(end_line) if end_line is not None else None
    except (TypeError, ValueError):
        end = None
    ranges = activity.setdefault("_session_read_ranges", [])
    ranges.append((norm_path, start, end, revision, seq))


def _find_covering_read(
    ranges: Any,
    path: str,
    start_line: Any,
    end_line: Any,
    revision: Any,
) -> tuple[int, Any, Any, int] | None:
    """Return the most recent read whose range covers the requested one, if any.

    A prior read of ``[1, 189]`` covers a later request for ``[34, 164]``, so the
    second read only repeats content the model already has.
    """
    if not isinstance(ranges, list) or not ranges:
        return None
    norm_path = _norm_locate_node(path)
    if not norm_path:
        return None
    try:
        req_start = int(start_line) if start_line is not None else 1
    except (TypeError, ValueError):
        req_start = 1
    try:
        req_end = int(end_line) if end_line is not None else None
    except (TypeError, ValueError):
        req_end = None

    best: tuple[int, Any, Any, int] | None = None
    for entry in ranges:
        if not (isinstance(entry, tuple) and len(entry) == 5):
            continue
        p_path, p_start, p_end, p_rev, p_seq = entry
        if p_path != norm_path:
            continue
        if p_rev != revision:
            continue
        # An unbounded prior read covers everything.
        if p_end is None:
            if best is None or p_seq > best[3]:
                best = (p_start, p_end, p_rev, p_seq)
            continue
        if req_end is None:
            # Unbounded request is not fully covered by a bounded prior read.
            continue
        if p_start <= req_start and p_end >= req_end:
            if best is None or p_seq > best[3]:
                best = (p_start, p_end, p_rev, p_seq)
    return best


def _add_unique_capped(dst: list[str], val: str, *, cap: int = 12, exclude: set[str] | None = None) -> None:
    clean = _norm_locate_node(val)
    if not clean or (exclude and clean in exclude):
        return
    if clean not in dst:
        dst.append(clean)
        if len(dst) > cap:
            del dst[cap:]


def _apply_nav_discard(activity: dict[str, Any], blackboard: dict[str, Any] | None, raw_discard: str) -> None:
    """Explicit backtracking hook: prune discarded node/path from frontier and shared cache."""
    clean = _norm_locate_node(raw_discard)
    if not clean:
        return
    pruned = activity.setdefault("pruned_nodes", [])
    _add_unique_capped(pruned, clean, cap=24)
    if isinstance(blackboard, dict):
        falsified = blackboard.setdefault("locate_falsified_nodes", [])
        _add_unique_capped(falsified, clean, cap=24)
    vis = activity.get("visible_nodes")
    if isinstance(vis, list):
        activity["visible_nodes"] = [v for v in vis if clean not in v]
    ctx_nodes = activity.get("context_nodes")
    if isinstance(ctx_nodes, list):
        activity["context_nodes"] = [
            cn for cn in ctx_nodes
            if clean not in (str(cn.get("target") or ""), str(cn.get("path") or ""), str(cn.get("symbol") or ""))
        ]
    for store_key in ("read_excerpts", "ckg_notes"):
        store = activity.get(store_key)
        if isinstance(store, dict):
            for k in [k for k in store if k == clean or k.startswith(clean + ":") or clean in k]:
                store.pop(k, None)
    if isinstance(blackboard, dict):
        for store_key in ("shared_read_excerpts", "shared_ckg_notes"):
            store = blackboard.get(store_key)
            if isinstance(store, dict):
                for k in [k for k in store if k == clean or k.startswith(clean + ":") or clean in k]:
                    store.pop(k, None)


def _score_nav_observation(
    tool_name: str,
    path: str,
    target: str,
    out_text: str,
    parsed_json: dict[str, Any] | None,
    state: Any,
    activity: dict[str, Any],
    blackboard: dict[str, Any] | None,
) -> tuple[float, list[str]]:
    """CoSIL-style Soft Pruner score for Navigator reads/graph inspections."""
    score = 0.0
    reasons: list[str] = []
    norm_path = _norm_locate_node(path)
    norm_target = _norm_locate_node(target)
    if norm_path and _is_non_prod_path(norm_path):
        return -1.0, ["non_prod_path"]

    bb = blackboard if isinstance(blackboard, dict) else {}
    contract = bb.get("issue_contract") or {}
    dyn_obs = _rust_slicer.extract_dynamic_observations(state) if state is not None else (bb.get("dynamic_observations") or {})
    if isinstance(blackboard, dict) and dyn_obs.get("frames"):
        blackboard["dynamic_observations"] = dyn_obs

    dyn_files = {_norm_locate_node(f) for f in (dyn_obs.get("files") or ())}
    dyn_syms = {str(s).split("::")[-1].removeprefix("r#") for s in (dyn_obs.get("symbols") or ()) if s}
    ref_files = {_norm_locate_node(f) for f in (contract.get("referenced_files") or ())}
    contract_syms = {
        str(s).split("::")[-1].removeprefix("r#")
        for s in (
            list(contract.get("requested_symbols") or ())
            + list(contract.get("symbol_hints") or ())
            + list(contract.get("new_api_candidates") or ())
        )
        if str(s).strip()
    }
    sym_base = norm_target.split(":")[-1].split("::")[-1].removeprefix("r#")
    falsified = {_norm_locate_node(x) for x in (bb.get("locate_falsified_nodes") or ())}

    if (norm_path and norm_path in dyn_files) or (sym_base and sym_base in dyn_syms):
        score += 0.60
        reasons.append("dynamic_hit")
    if (norm_path and any(rf in norm_path or norm_path.endswith(rf) for rf in ref_files if rf)) or (
        sym_base and sym_base in contract_syms
    ):
        score += 0.45
        reasons.append("contract_hit")
    elif contract_syms and any(re.search(rf"\b{re.escape(cs)}\b", out_text[:1800]) for cs in list(contract_syms)[:6] if len(cs) >= 3):
        score += 0.30
        reasons.append("contract_text_overlap")

    visible_set = {_norm_locate_node(v) for v in (activity.get("visible_nodes") or ())}
    if norm_target in visible_set or norm_path in visible_set or any(norm_target and (norm_target in v or v in norm_target) for v in visible_set):
        score += 0.35
        reasons.append("frontier_hit")

    if tool_name == "inspect_rust_neighborhood" and isinstance(parsed_json, dict):
        if parsed_json.get("slice_text") or parsed_json.get("structure_tree"):
            score += 0.25
            reasons.append("ckg_structured")

    stopwords = getattr(getattr(_rust_slicer, "_rust_ckg", None), "_GENERIC_SLICE_STOPWORDS", frozenset())
    if sym_base and sym_base in stopwords and sym_base not in dyn_syms and sym_base not in contract_syms:
        score -= 0.35
        reasons.append("generic_stopword")
    if (norm_path and norm_path in falsified) or (norm_target and norm_target in falsified):
        score -= 0.50
        reasons.append("falsified_node")

    return round(score, 3), reasons


def _update_nav_frontier(
    activity: dict[str, Any],
    blackboard: dict[str, Any] | None,
    state: Any,
    tool_name: str,
    path: str,
    target: str,
    out_text: str,
    cache_hit: bool,
) -> tuple[bool, str]:
    """Update CoSIL visible_nodes / context_nodes / pruned_nodes and return (keep_in_shared, hint_suffix)."""
    if cache_hit or not isinstance(out_text, str) or out_text.startswith("Error") or '"error"' in out_text[:60]:
        return False, ""

    parsed_json: dict[str, Any] | None = None
    if tool_name == "inspect_rust_neighborhood" and out_text.lstrip().startswith("{"):
        try:
            obj = json.loads(out_text)
            if isinstance(obj, dict):
                parsed_json = obj
        except Exception:
            parsed_json = None

    score, reasons = _score_nav_observation(tool_name, path, target, out_text, parsed_json, state, activity, blackboard)
    norm_key = _norm_locate_node(target or path)
    visited = activity.setdefault("visited_nodes", [])
    pruned = activity.setdefault("pruned_nodes", [])
    visible = activity.setdefault("visible_nodes", [])
    ctx_nodes = activity.setdefault("context_nodes", [])

    if norm_key and norm_key not in visited:
        visited.append(norm_key)
    visible[:] = [v for v in visible if v != norm_key and v not in pruned]

    # Warm-up allowance: allow initial 2 non-penalized production reads before frontier populates.
    warm_keep = (len(ctx_nodes) < 2 and score >= 0.0 and "non_prod_path" not in reasons and "generic_stopword" not in reasons)
    keep_shared = (score >= 0.25) or warm_keep

    if not keep_shared:
        if norm_key:
            _add_unique_capped(pruned, norm_key, cap=24)
        if tool_name == "inspect_rust_neighborhood" and visible and "[Soft Pruner:" not in out_text:
            top_v = ", ".join(visible[:4])
            return False, (
                f"\n[Soft Pruner (score={score}): excluded from downstream shared cache; "
                f"refocus on visible_nodes: {top_v} or pass discard_node=\"{norm_key}\"]"
            )
        return False, ""

    resolved_path = _norm_locate_node(path)
    resolved_sym = _norm_locate_node(target)
    if isinstance(parsed_json, dict):
        defs = parsed_json.get("definitions") or parsed_json.get("items") or []
        if defs and isinstance(defs[0], dict):
            resolved_path = resolved_path or _norm_locate_node(str(defs[0].get("path") or ""))
            resolved_sym = str(defs[0].get("name") or resolved_sym)
    entry = {"target": norm_key, "path": resolved_path, "symbol": resolved_sym, "score": score}
    if not any(c.get("target") == norm_key for c in ctx_nodes):
        ctx_nodes.append(entry)
        ctx_nodes.sort(key=lambda c: -float(c.get("score") or 0.0))
        if len(ctx_nodes) > 12:
            del ctx_nodes[12:]

    if tool_name != "inspect_rust_neighborhood" or not isinstance(parsed_json, dict):
        return True, ""

    bb_falsified = {_norm_locate_node(x) for x in ((blackboard or {}).get("locate_falsified_nodes") or ())}
    excluded = set(visited) | set(pruned) | bb_falsified
    stopwords = getattr(getattr(_rust_slicer, "_rust_ckg", None), "_GENERIC_SLICE_STOPWORDS", frozenset())

    for cl in parsed_json.get("callers") or ():
        cname = str(cl.get("caller") or "").strip()
        cpath = _norm_locate_node(str(cl.get("path") or ""))
        if cname and cname not in stopwords and cpath and not _is_non_prod_path(cpath):
            _add_unique_capped(visible, f"{cpath}:{cname}", cap=10, exclude=excluded)
    for ce in parsed_json.get("callees") or ():
        d_at = [str(x) for x in (ce.get("defined_at") or ()) if not _is_non_prod_path(str(x).split(":", 1)[0])]
        cname = str(ce.get("name") or "").split("::")[-1].strip()
        if d_at:
            _add_unique_capped(visible, d_at[0], cap=10, exclude=excluded)
        elif cname and cname not in stopwords:
            _add_unique_capped(visible, cname, cap=10, exclude=excluded)
    for ti in parsed_json.get("trait_impls") or ():
        tpath = _norm_locate_node(str(ti.get("path") or ""))
        ftype = str(ti.get("for_type") or "").strip()
        if tpath and ftype and not _is_non_prod_path(tpath):
            _add_unique_capped(visible, f"{tpath}:{ftype}", cap=10, exclude=excluded)

    ckg = getattr(state, "ckg", None) if state is not None else None
    defs_for_enum = parsed_json.get("definitions") or parsed_json.get("items") or []
    if ckg is not None and defs_for_enum and isinstance(defs_for_enum[0], dict):
        d0 = defs_for_enum[0]
        if d0.get("kind") in ("enum", "fn") and d0.get("path"):
            try:
                match_hits = _rust_impact._enum_match_consumers(
                    ckg,
                    [{"path": d0["path"], "symbols": [d0]}],
                    exclude_paths=set(),
                    limit=4,
                )
                for mh in match_hits:
                    mpath = _norm_locate_node(str(mh.get("path") or ""))
                    mfn = str(mh.get("caller") or "").strip()
                    if mpath and not _is_non_prod_path(mpath):
                        _add_unique_capped(visible, f"{mpath}:{mfn or mh.get('line', 1)}", cap=10, exclude=excluded)
            except Exception:
                pass

    if visible and "[Graph Frontier (visible_nodes):" not in out_text:
        return True, f"\n[Graph Frontier (visible_nodes): {', '.join(visible[:5])}]"
    return True, ""


def _validate_and_align_chains(
    chains_dict: list[dict[str, Any]],
    state: Any,
    blackboard: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically align submitted ChainNodes with CKG definitions/spans and filter test roots."""
    ckg = getattr(state, "ckg", None) if state is not None else None
    all_files = None
    if ckg is not None and hasattr(ckg, "_all_parsed"):
        try:
            all_files = ckg._all_parsed(exclude_tests=True)
        except Exception:
            all_files = None

    def _find_unique_symbol_item(sym_base: str) -> dict[str, Any] | None:
        if not all_files or not sym_base:
            return None
        matches: list[dict[str, Any]] = []
        for pf in all_files:
            for it in pf.items:
                if not it.get("is_test") and str(it.get("name") or "").removeprefix("r#") == sym_base:
                    matches.append(it)
        if len(matches) == 1:
            return matches[0]
        ctx_paths = {str(cn.get("path") or "") for cn in ((blackboard or {}).get("locate_context_nodes") or ())}
        ctx_matches = [m for m in matches if m.get("path") in ctx_paths]
        if len(ctx_matches) == 1:
            return ctx_matches[0]
        return None

    aligned: list[dict[str, Any]] = []
    for ch in chains_dict or ():
        if not isinstance(ch, dict):
            continue
        new_nodes: list[dict[str, Any]] = []
        nodes = ch.get("nodes") or []
        has_prod_node = any(not _is_non_prod_path(str(n.get("path") or "")) for n in nodes if isinstance(n, dict))
        for raw_n in nodes:
            if not isinstance(raw_n, dict):
                continue
            n = dict(raw_n)
            p = _norm_locate_node(str(n.get("path") or ""))
            n["path"] = p
            if has_prod_node and _is_non_prod_path(p):
                if n.get("role") == "root_candidate":
                    n["role"] = "entry_or_symptom"
                continue
            if _is_non_prod_path(p) and n.get("role") == "root_candidate":
                n["role"] = "entry_or_symptom"

            if ckg is not None and p:
                sym = str(n.get("symbol") or "").strip()
                sym_base = sym.split("::")[-1].removeprefix("r#") if sym else ""
                sym_owner = sym.split("::")[-2] if "::" in sym else ""
                ln = int(n.get("line_start") or 1)
                pf = ckg.get_parsed_file((ckg.root / p).resolve())
                if pf is not None:
                    cands = [
                        it for it in pf.items
                        if not it.get("is_test")
                        and sym_base
                        and str(it.get("name") or "").removeprefix("r#") == sym_base
                        and (not sym_owner or sym_owner in (it.get("enclosing") or ""))
                    ]
                    if cands:
                        best = min(cands, key=lambda it: (0 if it.get("has_body") else 1, abs(int(it.get("line") or 0) - ln)))
                    else:
                        encl = [it for it in pf.items if not it.get("is_test") and int(it.get("line") or 0) <= ln <= int(it.get("end_line") or it.get("line") or 0)]
                        best = min(encl, key=lambda it: int(it.get("end_line") or 0) - int(it.get("line") or 0)) if encl else None
                    if best is not None:
                        n["line_start"] = int(best.get("line") or ln)
                        n["line_end"] = int(best.get("end_line") or n["line_start"])
                        if n.get("vis") in ("", "unknown", None):
                            n["vis"] = str(best.get("vis") or "unknown")
                        if not sym:
                            n["symbol"] = str(best.get("name") or "")
                elif sym_base:
                    uniq = _find_unique_symbol_item(sym_base)
                    if uniq is not None:
                        n["path"] = str(uniq.get("path") or p)
                        n["line_start"] = int(uniq.get("line") or 1)
                        n["line_end"] = int(uniq.get("end_line") or n["line_start"])
                        if n.get("vis") in ("", "unknown", None):
                            n["vis"] = str(uniq.get("vis") or "unknown")
            new_nodes.append(n)
        ch_copy = dict(ch)
        ch_copy["nodes"] = new_nodes
        aligned.append(ch_copy)
    return aligned


def _record_falsified_chains(blackboard: dict[str, Any] | None) -> None:
    if not isinstance(blackboard, dict):
        return
    falsified = blackboard.setdefault("locate_falsified_nodes", [])
    loc = blackboard.get("localization") or {}
    for ch in loc.get("candidate_chains") or ():
        for n in ch.get("nodes") or ():
            if not isinstance(n, dict):
                continue
            p = _norm_locate_node(str(n.get("path") or ""))
            s = str(n.get("symbol") or "").strip()
            if n.get("role") == "root_candidate" or s:
                if p and s:
                    _add_unique_capped(falsified, f"{p}:{s}", cap=24)
                elif p:
                    _add_unique_capped(falsified, p, cap=24)


def _extract_last_ai_text(messages: list[Any] | None, *, max_chars: int = 800) -> str:
    for m in reversed(messages or ()):
        role_type = getattr(m, "type", "") if not isinstance(m, dict) else m.get("role", "")
        if role_type in ("ai", "assistant"):
            content = getattr(m, "content", "") if not isinstance(m, dict) else m.get("content", "")
            if isinstance(content, list):
                content = " ".join(str(x.get("text") or "") for x in content if isinstance(x, dict))
            txt = str(content or "").strip()
            if txt:
                return txt[:max_chars]
    return ""


def _build_nav_wrapup_context(
    issue: str,
    issue_contract: dict[str, Any],
    state: Any,
    activity: dict[str, Any],
    blackboard: dict[str, Any],
    base_msgs: list[Any],
    wrap_msg: str,
) -> list[dict[str, str]]:
    """CoSIL clean short-context wrap-up input (replaces bloated full conversation compression)."""
    dyn_obs = _rust_slicer.extract_dynamic_observations(state) if state is not None else (blackboard.get("dynamic_observations") or {})
    repro_status = "reproduced" if (state is not None and getattr(state, "reproduced", lambda: False)()) else "not_reproduced"
    ctx_lines = [
        f"- {cn.get('path')}:{cn.get('symbol')} (score={cn.get('score')})"
        for cn in (activity.get("context_nodes") or blackboard.get("locate_context_nodes") or ())[:10]
    ]
    vis_nodes = list((activity.get("visible_nodes") or blackboard.get("locate_visible_nodes") or ())[:6])
    falsified = list((blackboard.get("locate_falsified_nodes") or ())[:8])
    last_ai = _extract_last_ai_text(base_msgs, max_chars=750)
    last_tool_err = ""
    for msg in reversed(base_msgs[-8:]):
        m_type = str(getattr(msg, "type", "") or (msg.get("role", "") if isinstance(msg, dict) else "")).lower()
        if m_type != "tool":
            continue
        t_content = getattr(msg, "content", None) if not isinstance(msg, dict) else msg.get("content")
        if isinstance(t_content, list):
            t_content = " ".join(str(x.get("text") or "") for x in t_content if isinstance(x, dict))
        t_txt = str(t_content or "").strip()
        if t_txt.startswith("Error") or "Notice:" in t_txt or "rejected" in t_txt.lower():
            last_tool_err = t_txt[:600]
            break
    parts = [
        f"Issue Summary:\n{issue[:950]}",
        f"Issue Anchors: symbols={issue_contract.get('requested_symbols', [])[:15]}, files={issue_contract.get('referenced_files', [])[:8]}",
        f"Dynamic Reproduction ({repro_status}): failed_tests={dyn_obs.get('failed_tests', [])[:4]}, frames={dyn_obs.get('frames', [])[:4]}",
    ]
    if ctx_lines:
        parts.append("Verified Graph Context Nodes:\n" + "\n".join(ctx_lines))
    if vis_nodes:
        parts.append(f"Unexplored Visible Frontier: {', '.join(vis_nodes)}")
    if falsified:
        parts.append(f"Falsified / Discarded Nodes (exclude from root_candidate): {', '.join(falsified)}")
    if last_tool_err:
        parts.append(f"Latest Rejected Handoff / Tool Feedback (fix this before resubmitting):\n{last_tool_err}")
    if last_ai:
        parts.append(f"Last Navigator Reasoning:\n{last_ai}")
    parts.append(wrap_msg)
    return [{"role": "user", "content": "\n\n".join(parts)}]


def _run_nav_reflective_alignment(
    ctx: SimpleNamespace,
    nav_handoff: list[Any],
    nav_holder: dict[str, Any],
    nav_payload: dict[str, Any],
    *,
    nav_auto_synthesized: bool,
    nav_outcome: str,
    suggester_locked: bool = False,
) -> dict[str, Any]:
    """Optional single-step CoSIL Reflective Alignment pass on clean short context."""
    if suggester_locked:
        return nav_payload
    chains = nav_payload.get("candidate_chains") or []
    rem = _client_remaining_calls(ctx.client)
    distinct_paths = {n.get("path") for ch in chains for n in (ch.get("nodes") or ()) if isinstance(n, dict) and n.get("path")}
    should_align = (
        len(chains) >= 2
        and (
            nav_auto_synthesized
            or nav_outcome != "completed"
            or (
                not nav_payload.get("needs_architecture_planning")
                and not nav_payload.get("unresolved_chain_ids")
                and len(distinct_paths) >= 2
            )
        )
        and (rem is None or rem >= max((ctx.budgets.get("verifier_reserve") or 3) + 8, 12))
    )
    if not should_align or not nav_handoff:
        return nav_payload

    nav_holder["done"] = False
    nav_holder["payload"] = None
    align_prompt = (
        "Reflective Localization Alignment (final single step):\n"
        "Review the candidate chains below against the Verified Graph Context Nodes and Dynamic Reproduction observations.\n"
        "- Prune bystander chains if one chain is clearly backed by direct code/backtrace evidence (set needs_architecture_planning=False if single-file root is clear).\n"
        "- If two chains remain genuinely indistinguishable, keep both in candidate_chains, set unresolved_chain_ids, and explain why.\n"
        "- Ensure every root_candidate ChainNode cites concrete evidence and accurate CKG path/symbol/spans.\n\n"
        f"Candidate Chains to Align:\n{json.dumps(chains, ensure_ascii=False)[:1800]}\n\n"
        "Call submit_localization_bundle(...) now."
    )
    align_msgs = _call_hook("_build_nav_wrapup_context", _build_nav_wrapup_context,
        ctx.issue, ctx.issue_contract, ctx.state, ctx.nav_activity, ctx.blackboard,
        nav_holder.get("history") or [], align_prompt,
    )
    align_start = _client_calls_made(ctx.client)
    align_llm = _role_mod()._make_guarded_llm(
        ctx.chat_model_factory, ctx.model, ctx.api_key, ctx.base_url, ctx.client, ctx.compress_fn,
        "navigator_align", align_start, 1, ctx.budgets["verifier_reserve"],
    )
    align_agent = ctx.create_agent_fn(model=align_llm, tools=nav_handoff, system_prompt=ctx.prompts_mod.NAVIGATOR_PROMPT)
    import sys
    config: dict[str, Any] = {"recursion_limit": sys.maxsize}
    if ctx.trace:
        cb = ctx.role_callback_cls(ctx.trace, role="navigator_align", attempt=1) if ctx.role_callback_cls else ctx.trace
        config["callbacks"] = [cb]
    try:
        align_agent.invoke({"messages": align_msgs}, config=config)
    except (_StageBudgetReached, _StageReserveReached):
        pass
    except RuntimeError as exc:
        if "Model API call limit reached" not in str(exc):
            raise
    aligned_payload = nav_holder.get("payload")
    if isinstance(aligned_payload, dict) and aligned_payload.get("candidate_chains"):
        if ctx.trace:
            ctx.trace.record(
                "nav_reflective_alignment",
                before_chains=len(chains),
                after_chains=len(aligned_payload["candidate_chains"]),
            )
        return aligned_payload
    return nav_payload


def _invalidate_cached_path(blackboard: dict[str, Any], activity: dict[str, Any], rel_path: str) -> None:
    for store in (blackboard.get("shared_read_excerpts"), activity.get("read_excerpts")):
        if not isinstance(store, dict):
            continue
        for k in [k for k in store if k == rel_path or k.startswith(rel_path + ":")]:
            store.pop(k, None)


_MILESTONE_KEYS = (
    "m1_reproduced",
    "m2_compiled",
    "m3_regression_green",
    "m4_smoke_passed",
    "m5_qa_approved",
)


def _compute_milestone_state(
    state: Any,
    *,
    det_qa: dict[str, Any] | None = None,
    ver_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute deterministic MultiAgentBench milestone flags and monotonic progress score."""
    selected = _call_extract_selected(state) if hasattr(state, "changed_paths") else []
    stuck = state.stuck_status() if hasattr(state, "stuck_status") else {}
    check_errs = stuck.get("last_check_errors") or []
    failed_tests = (stuck.get("last_test_failure") or {}).get("failed_tests") or []
    repro_clean = bool(state.reproduced_cleanly()) if hasattr(state, "reproduced_cleanly") else False
    repro_any = bool(state.reproduced()) if hasattr(state, "reproduced") else False
    m1 = repro_clean or (repro_any and not getattr(state, "require_reproduction", True))
    if det_qa is not None:
        m2 = bool(selected) and det_qa.get("post_strip_status") != "failed" and not check_errs
    else:
        m2 = bool(selected) and not check_errs
    m3 = bool(state.verified()) if hasattr(state, "verified") else False
    smoke_passed = sum(
        1 for item in ((det_qa or {}).get("existing_test_smoke") or [])
        if isinstance(item, dict) and item.get("status") == "passed"
    )
    m4 = bool(det_qa and det_qa.get("ok") and smoke_passed > 0)
    m5 = bool(ver_payload and str(ver_payload.get("decision") or "").upper() == "APPROVE")
    flags = {
        "m1_reproduced": m1,
        "m2_compiled": m2,
        "m3_regression_green": m3,
        "m4_smoke_passed": m4,
        "m5_qa_approved": m5,
    }
    achieved = sum(1 for k in _MILESTONE_KEYS if flags[k])
    score = (
        int(m1),
        int(m2),
        int(m3),
        int(m4),
        int(m5),
        smoke_passed,
        -len(check_errs),
        -len(failed_tests),
    )
    return {
        "flags": flags,
        "achieved": achieved,
        "total": len(_MILESTONE_KEYS),
        "progress_score": list(score),
    }


def _update_milestones_and_kpi(
    ctx: SimpleNamespace,
    role: str,
    *,
    det_qa: dict[str, Any] | None = None,
    ver_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Update milestone states and attribute newly achieved milestones to `role`."""
    cur = _compute_milestone_state(ctx.state, det_qa=det_qa, ver_payload=ver_payload)
    prev = ctx.blackboard.get("milestones") or {k: False for k in _MILESTONE_KEYS}
    credits = ctx.blackboard.setdefault("milestone_credits", {})
    newly_achieved = [k for k in _MILESTONE_KEYS if cur["flags"][k] and not prev.get(k)]
    if newly_achieved:
        credits[role] = int(credits.get(role, 0)) + len(newly_achieved)
        ctx.blackboard.setdefault("milestone_history", []).append({
            "role": role,
            "newly_achieved": newly_achieved,
            "achieved_total": cur["achieved"],
        })
    # Monotonic milestone latching for reproduction/compile/smoke history when progressing
    merged = {k: bool(prev.get(k) or cur["flags"][k]) if k == "m1_reproduced" else cur["flags"][k] for k in _MILESTONE_KEYS}
    ctx.blackboard["milestones"] = merged
    cur["flags"] = merged
    cur["achieved"] = sum(1 for k in _MILESTONE_KEYS if merged[k])
    return cur


def _architect_replan_exhausted(ctx: SimpleNamespace, *, max_replans: int | None = 1) -> bool:
    """Read-only check whether Architect replanning budget is already exhausted."""
    replan_count = int(ctx.blackboard.get("replan_count") or 0)
    if replan_count < 1:
        return False
    if ctx.candidate_policy and ctx.candidate_policy.data.get("pending"):
        return False
    lock_rep = ctx.state.locked_regression_report() if hasattr(ctx.state, "locked_regression_report") else {}
    if lock_rep.get("violations") and lock_rep.get("locked"):
        return False
    return max_replans is not None and replan_count >= max_replans


def _should_prune_suggester_replan(ctx: SimpleNamespace, *, max_replans: int | None = None) -> tuple[bool, str]:
    """Prune redundant -> suggester edges when prior replans exceeded cap or produced zero milestone progress."""
    replan_count = int(ctx.blackboard.get("replan_count") or 0)
    if replan_count < 1:
        return False, ""
    if ctx.candidate_policy and ctx.candidate_policy.data.get("pending"):
        return False, ""
    lock_rep = ctx.state.locked_regression_report() if hasattr(ctx.state, "locked_regression_report") else {}
    if lock_rep.get("violations") and lock_rep.get("locked"):
        return False, ""
    if max_replans is not None and replan_count >= max_replans:
        return True, f"Max architect replan count ({replan_count}) reached; pruning redundant architect loop"
    last_score = ctx.blackboard.get("last_replan_score")
    if not last_score:
        return False, ""
    cur_score = _compute_milestone_state(ctx.state)["progress_score"]
    if tuple(cur_score) <= tuple(last_score):
        zero_runs = int(ctx.blackboard.get("zero_progress_replans") or 0) + 1
        ctx.blackboard["zero_progress_replans"] = zero_runs
        has_prod_edits = bool(_call_extract_selected(ctx.state)) if hasattr(ctx.state, "changed_paths") else True
        threshold = 1 if has_prod_edits else 2
        if zero_runs >= threshold:
            return True, f"Zero milestone progress after {replan_count} replan(s); pruning redundant architect loop"
    else:
        ctx.blackboard["zero_progress_replans"] = 0
    return False, ""


def _append_cognitive_entry(
    ctx: SimpleNamespace,
    *,
    source: str,
    actual: str,
    expected: str = "",
    falsified: str = "",
) -> None:
    """Append an Expected vs Actual reflection record for Cognitive Evolving Planning."""
    ledger = ctx.blackboard.setdefault("cognitive_ledger", [])
    changed = [p.as_posix() for p in _call_extract_selected(ctx.state)] if hasattr(ctx.state, "changed_paths") else []
    exp_text = expected or str(ctx.blackboard.get("last_plan_expectation") or "resolve root cause and pass regression/existing tests")
    entry = {
        "step": len(ledger) + 1,
        "source": source,
        "changed_files": changed[:6],
        "expected": _compact_handoff_text(exp_text, 160),
        "actual": _compact_handoff_text(actual, 220),
        "falsified": _compact_handoff_text(falsified, 160),
    }
    ledger.append(entry)
    if len(ledger) > 6:
        del ledger[:-6]


def _format_cognitive_ledger(blackboard: dict[str, Any], max_entries: int = 5) -> str:
    ledger = blackboard.get("cognitive_ledger") or []
    if not ledger:
        return ""
    lines = ["Cognitive Evolving Ledger (Expected -> Actual -> Falsified; do NOT repeat falsified attempts):"]
    for item in ledger[-max_entries:]:
        files = ",".join(item.get("changed_files") or []) or "none"
        fal = f" | falsified={item['falsified']}" if item.get("falsified") else ""
        lines.append(
            f"- #{item.get('step')} [{item.get('source')}] files=[{files}] "
            f"expected={item.get('expected')} | actual={item.get('actual')}{fal}"
        )
    return "\n".join(lines)


def _reconcile_plan_with_qa_rejection(blackboard: dict[str, Any], ver_payload: dict[str, Any] | None) -> None:
    """Annotate active RepairPlan with QA rejections so handoff card does not conflict with QA feedback."""
    plan = blackboard.get("repair_plan")
    if not isinstance(plan, dict) or not ver_payload:
        return
    if str(ver_payload.get("plan_consistency") or "").lower() == "conflict":
        plan["_qa_conflicts"] = list(ver_payload.get("plan_conflicts") or [])[:5]
    reqs = list(ver_payload.get("missing_requirements") or []) + list(ver_payload.get("objections") or [])
    if reqs:
        plan["_qa_required_fixes"] = [str(r)[:180] for r in reqs[:6]]


def _refresh_sibling_contracts(ctx: SimpleNamespace) -> str:
    """Probe sibling trait impls and existing test expectations for requested/localized symbols."""
    ckg = getattr(ctx.state, "ckg", None)
    if ckg is None:
        return ""
    loc = ctx.blackboard.get("localization") or {}
    chains = loc.get("candidate_chains") or loc.get("ckg_suggested_chains") or []
    symbols: list[str] = list(ctx.issue_contract.get("requested_symbols") or []) + list(ctx.issue_contract.get("new_api_candidates") or [])
    for ch in chains[:3]:
        for node in (ch.get("nodes") or [])[:4]:
            sym = node.get("symbol")
            if sym and sym not in symbols:
                symbols.append(sym)
    try:
        contracts = _rust_impact.collect_sibling_contracts(ckg, symbols[:10])
        text = _rust_impact.format_sibling_contracts(contracts, max_chars=1200)
    except Exception:
        contracts, text = {"sibling_impls": [], "test_contracts": []}, ""
    ctx.blackboard["sibling_contracts"] = contracts
    ctx.blackboard["sibling_contracts_text"] = text
    return text


def _emit_coordination_metrics(ctx: SimpleNamespace) -> None:
    """Emit MultiAgentBench-aligned coordination KPI, duplicate work, and efficiency metrics."""
    if not ctx.trace:
        return
    milestones = _compute_milestone_state(
        ctx.state,
        ver_payload=((ctx.blackboard.get("qa_history") or [])[-1] if ctx.blackboard.get("qa_history") else None),
    )
    merged = ctx.blackboard.get("milestones") or milestones["flags"]
    achieved = sum(1 for k in _MILESTONE_KEYS if merged.get(k))
    total_m = len(_MILESTONE_KEYS)
    credits = dict(ctx.blackboard.get("milestone_credits") or {})
    roles = ("navigator", "suggester", "fixer", "verifier")
    role_kpi = {r: round(int(credits.get(r, 0)) / total_m, 4) for r in roles}
    overall_kpi = round(sum(role_kpi.values()) / len(roles), 4)
    coord_stats = ctx.blackboard.get("coord_stats") or {}
    downstream_reads = int(coord_stats.get("downstream_reads") or 0)
    duplicate_reads = int(coord_stats.get("duplicate_reads") or 0)
    dup_rate = round(duplicate_reads / downstream_reads, 4) if downstream_reads > 0 else 0.0
    total_trans = int(coord_stats.get("total_transitions") or 0)
    zero_delta_handoffs = int(coord_stats.get("zero_delta_handoffs") or 0)
    t_metrics = ctx.trace.metrics() if hasattr(ctx.trace, "metrics") else {}
    api_calls = int(t_metrics.get("api_calls") or _client_calls_made(ctx.client) or 0)
    total_tokens = int(t_metrics.get("total_tokens") or 0)
    eff_per_call = round(achieved / max(1, api_calls), 4)
    eff_per_100k = round((achieved * 100_000) / total_tokens, 4) if total_tokens > 0 else None
    tdd_waiver_reason = str(getattr(ctx.state, "_tdd_gate_waived_reason", "") or "").strip()
    ctx.trace.record(
        "coordination_metrics",
        milestones=merged,
        milestones_achieved=achieved,
        milestones_total=total_m,
        role_kpi=role_kpi,
        overall_kpi=overall_kpi,
        downstream_reads=downstream_reads,
        duplicate_reads=duplicate_reads,
        duplicate_work_rate=dup_rate,
        total_transitions=total_trans,
        zero_delta_handoffs=zero_delta_handoffs,
        replan_count=int(ctx.blackboard.get("replan_count") or 0),
        pruned_replans=int(ctx.blackboard.get("pruned_replans") or 0),
        tdd_waived=bool(tdd_waiver_reason),
        tdd_waiver_reason=tdd_waiver_reason or None,
        coordination_efficiency_per_call=eff_per_call,
        coordination_efficiency_per_100k_tokens=eff_per_100k,
    )
