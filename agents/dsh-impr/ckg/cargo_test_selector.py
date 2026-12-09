"""Cargo test target indexing and upward inter-procedural slice test selection (T_R)."""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_loader = sys.modules["_dsh_impr_loader"]
_config_mod = _loader.load_locate_module("config.py")
_parser_mod = _loader.load_locate_module("ckg/ast_parser.py")

_CFG = _config_mod.DEFAULT_CONFIG.ckg
_GENERIC_SLICE_STOPWORDS = _parser_mod._GENERIC_SLICE_STOPWORDS
_is_test_rel_path = _parser_mod._is_test_rel_path


def resolve_test_target_info(graph: Any, rel_path: str) -> tuple[str, str] | None:
    """Map a parsed test file path to Cargo (target_kind, target_name), or None if not runnable."""
    norm = rel_path.replace("\\", "/").lstrip("./")
    parts = norm.split("/")
    if "benches" in parts[:-1] or "examples" in parts[:-1]:
        return None
    pkg_dir = graph._manifest_dir_for_path(norm)
    try:
        rel_pkg = (graph.root / norm).resolve().relative_to(pkg_dir).as_posix()
    except ValueError:
        rel_pkg = norm
    pkg_parts = rel_pkg.split("/")
    if pkg_parts[0] == "tests":
        if len(pkg_parts) == 2 and pkg_parts[1].endswith(".rs"):
            return "test", Path(pkg_parts[1]).stem
        if len(pkg_parts) >= 3:
            stem = pkg_parts[1]
            if (pkg_dir / "tests" / f"{stem}.rs").is_file() or (pkg_dir / "tests" / stem / "main.rs").is_file():
                return "test", stem
        return None
    if pkg_parts[0] == "src" or (len(pkg_parts) == 1 and rel_pkg.endswith(".rs")):
        return "lib", ""
    return None


def _collect_fn_qualified_refs(pf: Any, fn_item: dict[str, Any], sem_idx: Any) -> set[str]:
    qrefs: set[str] = set()
    fn_name = str(fn_item.get("name") or "").removeprefix("r#")
    fn_line = int(fn_item.get("line") or 0)
    for qc in fn_item.get("qualified_callees") or ():
        qs = str(qc).strip()
        if "::" in qs:
            q_owner, q_leaf = qs.rsplit("::", 1)
            q_owner_c = sem_idx.resolve_alias(q_owner) if sem_idx is not None else q_owner
            if q_owner_c and q_owner_c[:1].isupper() and q_leaf:
                qrefs.add(f"{q_owner_c}::{q_leaf.removeprefix('r#')}")
    for ce in getattr(pf, "call_edges", ()):
        if int(ce.get("caller_line") or 0) != fn_line or str(ce.get("caller") or "").removeprefix("r#") != fn_name:
            continue
        leaf = str(ce.get("callee") or "").split("::")[-1].removeprefix("r#")
        if not leaf:
            continue
        if sem_idx is not None:
            rt, rtr, _ = sem_idx.resolve_edge_receiver(ce)
        else:
            rt, rtr = ce.get("receiver_type"), ce.get("receiver_trait")
        owner = rt or rtr
        if owner and str(owner)[:1].isupper():
            qrefs.add(f"{owner}::{leaf}")
    return qrefs


def collect_test_index(graph: Any) -> dict[str, Any]:
    """Index runnable Cargo test functions, 1-hop test helpers, and per-symbol test coverage."""
    all_files = graph._all_parsed(exclude_tests=False)
    sem_on = bool(getattr(graph, "semantic_enabled", True))
    sem_idx = graph.semantic_index() if (sem_on and hasattr(graph, "semantic_index")) else None
    helper_refs_local: dict[tuple[str, str], set[str]] = {}
    helper_refs_global: dict[str, set[str]] = {}
    helper_qrefs_local: dict[tuple[str, str], set[str]] = {}
    helper_qrefs_global: dict[str, set[str]] = {}
    test_entries: list[dict[str, Any]] = []
    target_totals: dict[tuple[str, str, str], int] = {}
    sym_to_tests: dict[str, set[str]] = {}

    for pf in all_files:
        rel = pf.rel_path
        is_test_file = _is_test_rel_path(rel)
        for it in pf.items:
            if it.get("kind") != "fn" or not it.get("has_body"):
                continue
            fn_name = str(it.get("name") or "").removeprefix("r#")
            is_runnable = bool(it.get("has_test_attr"))
            refs = {str(c).split("::")[-1].removeprefix("r#") for c in (it.get("callees") or ())}
            refs.update(str(t).removeprefix("r#") for t in (it.get("type_refs") or ()))
            refs.discard("")
            qrefs = _collect_fn_qualified_refs(pf, it, sem_idx) if sem_on else set()
            if not is_runnable and (it.get("is_test") or is_test_file):
                helper_refs_local[(rel, fn_name)] = refs
                helper_refs_global.setdefault(fn_name, set()).update(refs)
                if qrefs:
                    helper_qrefs_local[(rel, fn_name)] = qrefs
                    helper_qrefs_global.setdefault(fn_name, set()).update(qrefs)

    for pf in all_files:
        rel = pf.rel_path
        t_info = graph._resolve_test_target_info(rel)
        if t_info is None:
            continue
        target_kind, target_name = t_info
        manifest = graph.manifest_for_path(rel)
        for it in pf.items:
            if it.get("kind") != "fn" or not it.get("has_body") or not it.get("has_test_attr"):
                continue
            fn_name = str(it.get("name") or "").removeprefix("r#")
            mod_path = str(it.get("module_path") or getattr(pf, "module_path", "") or "crate")
            target_key = (manifest, target_kind, target_name)
            target_totals[target_key] = target_totals.get(target_key, 0) + 1
            direct_refs = {str(c).split("::")[-1].removeprefix("r#") for c in (it.get("callees") or ())}
            direct_refs.update(str(t).removeprefix("r#") for t in (it.get("type_refs") or ()))
            direct_refs.discard("")
            expanded_refs = set(direct_refs)
            expanded_qrefs = _collect_fn_qualified_refs(pf, it, sem_idx) if sem_on else set()
            for ref in direct_refs:
                h_refs = helper_refs_local.get((rel, ref)) or helper_refs_global.get(ref)
                if h_refs:
                    expanded_refs |= h_refs
                h_qrefs = helper_qrefs_local.get((rel, ref)) or helper_qrefs_global.get(ref)
                if h_qrefs:
                    expanded_qrefs |= h_qrefs
            test_id = f"{manifest}:{target_kind}:{target_name or 'lib'}::{mod_path}::{fn_name}"
            for sym in expanded_refs:
                sym_to_tests.setdefault(sym, set()).add(test_id)
            for qsym in expanded_qrefs:
                sym_to_tests.setdefault(qsym, set()).add(test_id)
            submod = mod_path.removeprefix("crate::") if mod_path.startswith("crate::") else ""
            if submod == "crate":
                submod = ""
            test_entries.append({
                "test_id": test_id,
                "manifest": manifest,
                "target_kind": target_kind,
                "target_name": target_name,
                "test_name": fn_name,
                "module_path": mod_path,
                "submod": submod,
                "path": rel,
                "line": it.get("line", 0),
                "refs": expanded_refs,
                "qualified_refs": expanded_qrefs,
            })
    return {
        "tests": test_entries,
        "target_totals": target_totals,
        "sym_to_tests": sym_to_tests,
    }


def select_tests_for_slice(
    graph: Any,
    slice_symbols: set[str] | list[str] = (),
    slice_files: set[str] | list[str] = (),
    *,
    max_hops: int = 2,
) -> dict[str, Any]:
    """Derive reduced test suite T_R from type-qualified inter-procedural program slice P_S."""
    all_prod = graph._all_parsed(exclude_tests=True)
    sem_on = bool(getattr(graph, "semantic_enabled", True))
    sem_idx = graph.semantic_index() if (sem_on and hasattr(graph, "semantic_index")) else None
    seed_syms = {
        str(s).split("::")[-1].strip().removeprefix("r#")
        for s in (slice_symbols or ())
        if str(s).strip()
    }
    seed_qual_owners: dict[str, set[str]] = {}
    for raw_s in (slice_symbols or ()):
        parts = [p.strip().removeprefix("r#") for p in str(raw_s).split("::") if p.strip()]
        if len(parts) >= 2 and parts[-2][:1].isupper():
            ow = sem_idx.resolve_alias(parts[-2]) if sem_idx is not None else parts[-2]
            seed_qual_owners.setdefault(parts[-1], set()).add(ow or parts[-2])

    norm_files = {str(f).replace("\\", "/").lstrip("./") for f in (slice_files or ()) if f}
    derive_seeds = (not seed_syms) and bool(norm_files)
    seed_items: list[dict[str, Any]] = []
    prod_fn_by_loc: dict[tuple[str, int, str], dict[str, Any]] = {}
    for pf in all_prod:
        for it in pf.items:
            if it.get("is_test"):
                continue
            if it.get("kind") == "fn":
                prod_fn_by_loc[(pf.rel_path, int(it.get("line") or 0), str(it.get("name") or "").removeprefix("r#"))] = it
            if pf.rel_path in norm_files and it.get("kind") in (
                "fn", "struct", "enum", "trait", "macro", "type", "const", "static"
            ):
                nm = str(it.get("name") or "").removeprefix("r#")
                if derive_seeds and nm and nm not in _GENERIC_SLICE_STOPWORDS:
                    seed_syms.add(nm)
                if nm and (derive_seeds or nm in seed_syms):
                    seed_items.append(it)
                    if it.get("kind") == "fn" and it.get("owner_type"):
                        ow = sem_idx.resolve_alias(it["owner_type"]) if sem_idx is not None else it["owner_type"]
                        if ow:
                            seed_qual_owners.setdefault(nm, set()).add(ow)
    if not seed_items and seed_syms:
        for pf in all_prod:
            for it in pf.items:
                if it.get("is_test") or it.get("kind") != "fn":
                    continue
                nm = str(it.get("name") or "").removeprefix("r#")
                if nm in seed_syms:
                    allowed = seed_qual_owners.get(nm)
                    if not allowed or (it.get("owner_type") in allowed):
                        seed_items.append(it)
    if not seed_syms:
        return {
            "slice_symbols": [],
            "direct_tests": [],
            "impact_tests": [],
            "recommended_targets": [],
            "target_totals": {},
        }

    inter_syms = set(seed_syms)
    inter_items = list(seed_items)
    inter_qual_owners: dict[str, set[str]] = {k: set(v) for k, v in seed_qual_owners.items()}
    caller_degree: Counter[str] = Counter()
    for pf in all_prod:
        for ce in pf.call_edges:
            if ce.get("is_test"):
                continue
            cb = str(ce.get("callee") or "").split("::")[-1].removeprefix("r#")
            if cb:
                caller_degree[cb] += 1
        for it in pf.items:
            if it.get("is_test") or it.get("kind") != "fn":
                continue
            enc = str(it.get("enclosing") or "")
            nm = str(it.get("name") or "").removeprefix("r#")
            if nm and nm not in _GENERIC_SLICE_STOPWORDS and any(
                re.search(rf"\b{re.escape(s)}\b", enc) for s in seed_syms
            ):
                inter_syms.add(nm)
                inter_items.append(it)
        for ms in getattr(pf, "match_sites", ()):
            if ms.get("is_test"):
                continue
            pat_types = set(ms.get("pattern_types") or ())
            if pat_types & seed_syms and ms.get("fn_name"):
                inter_syms.add(str(ms["fn_name"]).removeprefix("r#"))

    max_inter_syms = _CFG.slice_max_inter_syms
    hub_threshold = _CFG.hub_caller_degree_threshold
    frontier = {
        s for s in inter_syms
        if s not in _GENERIC_SLICE_STOPWORDS and (s in seed_syms or caller_degree.get(s, 0) <= hub_threshold)
    } or set(seed_syms)
    frontier_items = [
        it for it in inter_items if str(it.get("name") or "").removeprefix("r#") in frontier
    ]
    for _hop in range(max(0, max_hops)):
        if len(inter_syms) >= max_inter_syms:
            break
        next_frontier: set[str] = set()
        next_frontier_items: list[dict[str, Any]] = []
        items_by_name: dict[str, list[dict[str, Any]]] = {}
        for fit in frontier_items:
            items_by_name.setdefault(str(fit.get("name") or "").removeprefix("r#"), []).append(fit)
        for pf in all_prod:
            for ce in pf.call_edges:
                if ce.get("is_test"):
                    continue
                callee_base = str(ce.get("callee") or "").split("::")[-1].removeprefix("r#")
                caller_base = str(ce.get("caller") or "").removeprefix("r#")
                if callee_base in frontier and caller_base and caller_base not in inter_syms:
                    tgt_items = items_by_name.get(callee_base, ())
                    if sem_on and sem_idx is not None and tgt_items:
                        if all(
                            sem_idx.classify_call_match(ce, tgt, semantic_enabled=True) == "type_conflict"
                            for tgt in tgt_items
                        ):
                            continue
                    inter_syms.add(caller_base)
                    caller_item = prod_fn_by_loc.get((pf.rel_path, int(ce.get("caller_line") or 0), caller_base))
                    if caller_item is not None:
                        inter_items.append(caller_item)
                        if caller_item.get("owner_type"):
                            inter_qual_owners.setdefault(caller_base, set()).add(str(caller_item["owner_type"]))
                    if caller_base not in _GENERIC_SLICE_STOPWORDS and caller_degree.get(caller_base, 0) <= hub_threshold:
                        next_frontier.add(caller_base)
                        if caller_item is not None:
                            next_frontier_items.append(caller_item)
                    if len(inter_syms) >= max_inter_syms:
                        break
            if len(inter_syms) >= max_inter_syms:
                break
        frontier = next_frontier
        frontier_items = next_frontier_items
        if not frontier:
            break

    def _test_matches(
        test_refs: set[str],
        test_qrefs: set[str],
        target_set: set[str],
        qual_map: dict[str, set[str]],
    ) -> bool:
        overlap = test_refs & target_set
        if not overlap:
            return False
        if not sem_on or not qual_map:
            return True
        for sym in overlap:
            allowed_owners = qual_map.get(sym)
            if not allowed_owners:
                return True
            t_owners = {
                qr.split("::", 1)[0]
                for qr in test_qrefs
                if qr.endswith(f"::{sym}")
            }
            if not t_owners or (t_owners & allowed_owners):
                return True
        return False

    effective_seed = {s for s in seed_syms if s not in _GENERIC_SLICE_STOPWORDS} or seed_syms
    effective_inter = {s for s in inter_syms if s not in _GENERIC_SLICE_STOPWORDS} or inter_syms
    idx = graph._collect_test_index()
    direct_tests: list[dict[str, Any]] = []
    impact_tests: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for t in idx["tests"]:
        refs = t["refs"]
        qrefs = t.get("qualified_refs") or set()
        if _test_matches(refs, qrefs, effective_seed, seed_qual_owners):
            entry = {k: v for k, v in t.items() if k not in ("refs", "qualified_refs")}
            entry["tier"] = 1
            direct_tests.append(entry)
            grouped.setdefault((t["manifest"], t["target_kind"], t["target_name"]), []).append(entry)
        elif _test_matches(refs, qrefs, effective_inter, inter_qual_owners):
            entry = {k: v for k, v in t.items() if k not in ("refs", "qualified_refs")}
            entry["tier"] = 2
            impact_tests.append(entry)
            grouped.setdefault((t["manifest"], t["target_kind"], t["target_name"]), []).append(entry)

    recommended_targets: list[dict[str, Any]] = []
    target_totals = idx["target_totals"]
    seed_manifests = {graph.manifest_for_path(f) for f in norm_files} if norm_files else set()
    sorted_groups = sorted(
        grouped.items(),
        key=lambda kv: (
            0 if (not seed_manifests or kv[0][0] in seed_manifests) else 1,
            -sum(1 for x in kv[1] if x["tier"] == 1),
            -len(kv[1]),
            kv[0],
        ),
    )
    for (manifest, tkind, tname), items in sorted_groups:
        total_in_tgt = target_totals.get((manifest, tkind, tname), len(items))
        tier = 1 if any(x["tier"] == 1 for x in items) else 2
        if tkind == "lib":
            submods = list(dict.fromkeys(
                (x["submod"].split("::tests")[0] + "::") if x["submod"] else ""
                for x in items
            ))
            clean_mods = [m for m in submods if m]
            if len(items) == 1 and total_in_tgt > 2:
                recommended_targets.append({
                    "manifest_path": manifest,
                    "lib": True,
                    "test_target": "",
                    "test_filter": items[0]["test_name"],
                    "matched_count": 1,
                    "total_in_target": total_in_tgt,
                    "tier": tier,
                })
            elif clean_mods and len(clean_mods) <= 2 and len(items) * 2 < total_in_tgt:
                for mod_f in clean_mods:
                    cnt = sum(1 for x in items if mod_f.rstrip(":") in (x["submod"] or ""))
                    recommended_targets.append({
                        "manifest_path": manifest,
                        "lib": True,
                        "test_target": "",
                        "test_filter": mod_f,
                        "matched_count": cnt or len(items),
                        "total_in_target": total_in_tgt,
                        "tier": tier,
                    })
            else:
                recommended_targets.append({
                    "manifest_path": manifest,
                    "lib": True,
                    "test_target": "",
                    "test_filter": "",
                    "matched_count": len(items),
                    "total_in_target": total_in_tgt,
                    "tier": tier,
                })
        else:
            test_filter = ""
            if total_in_tgt > 10 and len(items) == 1:
                test_filter = items[0]["test_name"]
            recommended_targets.append({
                "manifest_path": manifest,
                "lib": False,
                "test_target": tname,
                "test_filter": test_filter,
                "matched_count": len(items),
                "total_in_target": total_in_tgt,
                "tier": tier,
            })

    return {
        "slice_symbols": sorted(inter_syms),
        "direct_tests": direct_tests,
        "impact_tests": impact_tests,
        "recommended_targets": recommended_targets[:8],
        "target_totals": {
            f"{m}:{k}:{n or 'lib'}": c for (m, k, n), c in target_totals.items()
        },
    }
