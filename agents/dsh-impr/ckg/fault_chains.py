"""Candidate fault-chain ranking (Ochiai + backtrace + contract), alignment, and frontier expansion."""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from typing import Any

_loader = sys.modules["_dsh_impr_loader"]
_config_mod = _loader.load_locate_module("config.py")
_parser_mod = _loader.load_locate_module("ckg/ast_parser.py")

_CFG = _config_mod.DEFAULT_CONFIG.ckg
_GENERIC_SLICE_STOPWORDS = _parser_mod._GENERIC_SLICE_STOPWORDS
_is_test_rel_path = _parser_mod._is_test_rel_path


def _matches_owner(enc: str, owner: str) -> bool:
    return bool(owner) and (
        enc == owner
        or enc.startswith(owner + "<")
        or owner in re.findall(r"[A-Za-z_]\w*", enc)
    )


def build_fault_chains(
    graph: Any,
    seed_symbols: list[str],
    seed_files: list[str] | None = None,
    max_chains: int = 3,
    max_depth: int = 3,
    *,
    reduced_tests: list[str] | None = None,
    issue_symbols: list[str] | None = None,
    bm25_seeds: list[str] | None = None,
    excluded_nodes: set[str] | frozenset[str] | None = None,
    issue_text: str = "",
) -> list[dict[str, Any]]:
    """Build 1..max_chains fault chains ranked by type-qualified static test-slice specificity (S_spec)."""
    all_files = graph._all_parsed(exclude_tests=True)
    sem_on = bool(getattr(graph, "semantic_enabled", True))
    sem_idx = graph.semantic_index() if (sem_on and hasattr(graph, "semantic_index")) else None
    compiler_edges = list(graph.compiler_verified_edges()) if (sem_on and hasattr(graph, "compiler_verified_edges")) else []
    excluded_set = {
        str(x).replace("\\", "/").lstrip("./")
        for x in (excluded_nodes or ())
        if x
    }
    fn_defs: dict[str, list[dict[str, Any]]] = {}
    prod_caller_counts: Counter[str] = Counter()
    imports_by_file: dict[str, set[str]] = {}
    call_edges_by_caller: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for pf in all_files:
        imp_toks: set[str] = set()
        for imp in getattr(pf, "imports", ()) or ():
            raw_imp = str(imp.get("target") or "")
            for seg in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", raw_imp):
                imp_toks.add(seg)
        imports_by_file[pf.rel_path] = imp_toks
        for ce in pf.call_edges:
            if not ce.get("is_test"):
                cb = str(ce.get("callee") or "").split("::")[-1].removeprefix("r#")
                if cb:
                    prod_caller_counts[cb] += 1
                ckey = (pf.rel_path, int(ce.get("caller_line") or 0), str(ce.get("caller") or "").removeprefix("r#"))
                call_edges_by_caller.setdefault(ckey, []).append(ce)
        for it in pf.items:
            if not it.get("is_test"):
                fn_defs.setdefault(it["name"], []).append(it)

    def _is_excluded(item: dict[str, Any]) -> bool:
        if not excluded_set:
            return False
        p = str(item.get("path") or "").replace("\\", "/").lstrip("./")
        nm = str(item.get("name") or "").removeprefix("r#")
        return p in excluded_set or f"{p}:{nm}" in excluded_set

    contract_srcs = issue_symbols if issue_symbols is not None else seed_symbols
    issue_bare: set[str] = set()
    issue_owned: dict[str, set[str]] = {}
    for sym_s in (contract_srcs or ()):
        parts = [p.strip().removeprefix("r#") for p in str(sym_s).split("::") if p.strip()]
        if not parts:
            continue
        leaf = parts[-1]
        if len(parts) >= 2 and parts[-2][:1].isupper():
            issue_owned.setdefault(leaf, set()).add(parts[-2])
            issue_bare.add(parts[-2])
        else:
            issue_bare.add(leaf)
    issue_clean = issue_bare | set(issue_owned)
    bm25_bare = {
        str(s).split("::")[-1].strip().removeprefix("r#")
        for s in (bm25_seeds or ())
        if str(s).strip()
    }

    test_cov = graph.tests_per_symbol()
    if reduced_tests is not None:
        tr_ids = set(reduced_tests)
    elif test_cov:
        sel = graph.select_tests_for_slice(
            list(seed_symbols or ()),
            seed_files or [],
            max_hops=2,
        )
        tr_ids = {t["test_id"] for t in sel["direct_tests"] + sel["impact_tests"]}
    else:
        tr_ids = set()

    def _score_item(item: dict[str, Any]) -> tuple[float, list[str]]:
        score = 0.0
        reasons: list[str] = []
        nm = str(item.get("name") or "").removeprefix("r#")
        enc = str(item.get("enclosing") or "")
        owner_matched = any(_matches_owner(enc, ow) for ow in issue_owned.get(nm, ()))
        sym_matched = (nm in issue_bare) or owner_matched
        if sym_matched:
            score += _CFG.weight_issue_contract
            reasons.append("issue_contract_match")
        elif nm in bm25_bare:
            score += _CFG.weight_bm25_seed
            reasons.append("bm25_seed_match")
        elif set(item.get("type_refs") or ()) & issue_clean:
            score += _CFG.weight_issue_type_overlap
            reasons.append("issue_type_overlap")
        cov = test_cov.get(nm, set())
        if sem_on:
            owner_t = str(item.get("owner_type") or "").removeprefix("r#")
            if owner_t and f"{owner_t}::{nm}" in test_cov:
                cov = test_cov[f"{owner_t}::{nm}"]
        if tr_ids and cov:
            in_tr = len(cov & tr_ids)
            out_tr = len(cov - tr_ids)
            slice_spec = in_tr / ((len(cov) * len(tr_ids)) ** 0.5)
            score += getattr(_CFG, "weight_slice_specificity", _CFG.weight_ochiai) * slice_spec
            if in_tr > 0 and out_tr == 0:
                reasons.append(f"tr_focused({in_tr})")
            elif out_tr > in_tr * 4 and in_tr > 0:
                score -= min(2.0, 0.5 * math.log2(out_tr / max(1, in_tr)))
                reasons.append(f"utility_penalized({in_tr}/{len(cov)})")
        if prod_caller_counts.get(nm, 0) > _CFG.hub_caller_degree_threshold and not sym_matched:
            score -= _CFG.hub_damp_penalty
            reasons.append("hub_damped")
        if nm in _GENERIC_SLICE_STOPWORDS and not sym_matched:
            score -= _CFG.stopword_penalty
        if item.get("has_body"):
            score += _CFG.has_body_bonus
        return round(score, 4), reasons

    ordered_seeds: list[str] = []
    for s in list(seed_symbols or ()):
        if s and s not in ordered_seeds:
            ordered_seeds.append(s)

    chains: list[dict[str, Any]] = []
    seen_roots: set[tuple[str, str]] = set()

    for sym in ordered_seeds:
        sym_parts = [p.strip().removeprefix("r#") for p in str(sym).split("::") if p.strip()]
        clean = sym_parts[-1] if sym_parts else ""
        sym_owner = sym_parts[-2] if len(sym_parts) >= 2 and sym_parts[-2][:1].isupper() else ""
        cand_pool = [c for c in fn_defs.get(clean, []) if not _is_excluded(c)]
        if sym_owner:
            owned_cands = [c for c in cand_pool if _matches_owner(str(c.get("enclosing") or ""), sym_owner)]
            cand_pool = owned_cands if owned_cands else [c for c in fn_defs.get(sym_owner, []) if not _is_excluded(c)]
        root_cands = sorted(
            cand_pool,
            key=lambda x: (-_score_item(x)[0], 0 if x.get("has_body") else 1, x["path"]),
        )
        for root_item in root_cands[:2]:
            rkey = (root_item["path"], root_item["name"])
            if rkey in seen_roots:
                continue
            seen_roots.add(rkey)
            r_score, r_reasons = _score_item(root_item)
            path_nodes = [{
                "path": root_item["path"],
                "line": root_item["line"],
                "end_line": root_item.get("end_line", root_item["line"]),
                "symbol": root_item["name"],
                "kind": root_item["kind"],
                "vis": root_item["vis"],
                "enclosing": root_item.get("enclosing"),
                "role": "entry_or_seed",
                "suspiciousness": r_score,
                **({"slice_reasons": r_reasons} if r_reasons else {}),
            }]
            cur_item = root_item
            cur_file = root_item["path"]
            cur_callees = list(root_item.get("callees", []))
            visited = {root_item["name"]}
            for depth in range(max_depth):
                cur_crate = graph.crate_for_path(cur_file)
                cur_imps = imports_by_file.get(cur_file, set())
                scored_cands: list[tuple[float, int, int, str, dict[str, Any], list[str]]] = []
                cur_name_clean = str(cur_item.get("name") or "").removeprefix("r#")
                cur_edges = call_edges_by_caller.get((cur_file, int(cur_item.get("line") or 0), cur_name_clean), [])
                edge_iter: list[tuple[str, dict[str, Any] | None]] = (
                    [(str(e.get("callee") or ""), e) for e in cur_edges]
                    if cur_edges
                    else [(c, None) for c in cur_callees]
                )
                if compiler_edges:
                    s_ln = int(cur_item.get("line") or 0)
                    e_ln = int(cur_item.get("end_line") or s_ln)
                    seen_ce_names = {str(cn).split("::")[-1].removeprefix("r#") for cn, _ in edge_iter}
                    for comp_e in compiler_edges:
                        if comp_e.get("caller_path") == cur_file and s_ln <= int(comp_e.get("call_line") or 0) <= e_ln:
                            comp_leaf = str(comp_e.get("callee") or "").split("::")[-1].removeprefix("r#")
                            if comp_leaf and comp_leaf not in seen_ce_names:
                                seen_ce_names.add(comp_leaf)
                                edge_iter.append((
                                    comp_leaf,
                                    {
                                        "caller_path": cur_file,
                                        "call_line": comp_e.get("call_line"),
                                        "callee": comp_leaf,
                                        "receiver_type": comp_e.get("callee_owner") or None,
                                    },
                                ))

                for cname, edge_obj in edge_iter:
                    cb = cname.split("::")[-1].removeprefix("r#")
                    if cb in visited:
                        continue
                    for cand in fn_defs.get(cb, []):
                        if cand["kind"] != "fn" or _is_excluded(cand):
                            continue
                        sc, rs = _score_item(cand)
                        if sem_idx is not None and edge_obj is not None:
                            match_kind = sem_idx.classify_call_match(edge_obj, cand, semantic_enabled=sem_on)
                            if match_kind == "type_conflict":
                                continue
                            if match_kind == "compiler_verified":
                                sc += getattr(_CFG, "compiler_verified_edge_bonus", 2.2)
                                rs = list(rs) + ["compiler_verified"]
                            elif match_kind in ("exact_owner", "trait_dispatch"):
                                sc += getattr(_CFG, "typed_receiver_bonus", 1.4)
                                rs = list(rs) + [match_kind]
                        cand_crate = graph.crate_for_path(cand["path"])
                        if cand["path"] == cur_file:
                            sc += _CFG.hop_same_file_bonus
                        elif cand_crate and cand_crate == cur_crate:
                            sc += _CFG.hop_same_crate_bonus
                        elif cand_crate and cand_crate.replace("-", "_") in cur_imps:
                            sc += _CFG.hop_imported_crate_bonus
                        elif cur_crate and cand_crate and cand_crate != cur_crate and cb not in cur_imps:
                            sc -= _CFG.hop_unimported_cross_crate_penalty
                        scored_cands.append((
                            -sc,
                            0 if cand.get("has_body") else 1,
                            0 if cand["path"] == root_item["path"] else 1,
                            cand["path"],
                            cand,
                            rs,
                        ))
                if not scored_cands:
                    break
                scored_cands.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
                neg_sc, _, _, _, next_node, n_reasons = scored_cands[0]
                visited.add(next_node["name"].removeprefix("r#"))
                cur_item = next_node
                cur_file = next_node["path"]
                path_nodes.append({
                    "path": next_node["path"],
                    "line": next_node["line"],
                    "end_line": next_node.get("end_line", next_node["line"]),
                    "symbol": next_node["name"],
                    "kind": next_node["kind"],
                    "vis": next_node["vis"],
                    "enclosing": next_node.get("enclosing"),
                    "role": "callee" if depth < max_depth - 1 else "inner_candidate",
                    "suspiciousness": round(-neg_sc, 4),
                    **({"slice_reasons": n_reasons} if n_reasons else {}),
                })
                cur_callees = list(next_node.get("callees", []))

            chains.append({
                "chain_id": f"C{len(chains) + 1}",
                "seed": sym,
                "nodes": path_nodes,
            })
            if len(chains) >= max_chains:
                return chains

    merged_seed_files = list(dict.fromkeys(list(seed_files or ())))
    for sf in merged_seed_files:
        if len(chains) >= max_chains:
            break
        pf = graph.get_parsed_file((graph.root / sf).resolve())
        if pf is None:
            continue
        top_fns = sorted(
            (it for it in pf.items if it["kind"] == "fn" and not it.get("is_test") and not _is_excluded(it)),
            key=lambda x: (-_score_item(x)[0], x["line"]),
        )[:3]
        if top_fns:
            nodes = []
            for it in top_fns:
                sc, rs = _score_item(it)
                nodes.append({
                    "path": it["path"],
                    "line": it["line"],
                    "end_line": it.get("end_line", it["line"]),
                    "symbol": it["name"],
                    "kind": it["kind"],
                    "vis": it["vis"],
                    "enclosing": it.get("enclosing"),
                    "role": "file_candidate",
                    "suspiciousness": sc,
                    **({"slice_reasons": rs} if rs else {}),
                })
            chains.append({
                "chain_id": f"C{len(chains) + 1}",
                "seed": sf,
                "nodes": nodes,
            })

    if not chains and issue_text:
        bm25_hits = graph.retrieve_relevant_items(issue_text, top_k=max(3, max_chains * 2), exclude_tests=True)
        for hit in bm25_hits:
            if len(chains) >= max_chains:
                break
            if _is_excluded(hit):
                continue
            rkey = (hit["path"], hit["name"])
            if rkey in seen_roots:
                continue
            seen_roots.add(rkey)
            chains.append({
                "chain_id": f"C{len(chains) + 1}",
                "seed": hit["name"],
                "nodes": [{
                    "path": hit["path"],
                    "line": hit["line"],
                    "end_line": hit["end_line"],
                    "symbol": hit["name"],
                    "kind": hit["kind"],
                    "vis": hit["vis"],
                    "enclosing": hit.get("enclosing"),
                    "role": "bm25_rrf_candidate",
                    "suspiciousness": hit["rrf_score"],
                    "slice_reasons": ["bm25_rrf_retrieval"],
                }],
            })
    return chains[:max_chains]


def align_fault_chains(
    graph: Any,
    chains_dict: list[dict[str, Any]],
    *,
    context_paths: set[str] | frozenset[str] = frozenset(),
    exclude_tests: bool = True,
) -> list[dict[str, Any]]:
    """Align candidate ChainNodes with CKG definitions, spans, and visibility."""
    all_files = graph.iter_parsed_files(exclude_tests=exclude_tests)

    def _find_unique_symbol_item(sym_base: str) -> dict[str, Any] | None:
        if not all_files or not sym_base:
            return None
        matches = [
            it
            for pf in all_files
            for it in pf.items
            if not it.get("is_test") and str(it.get("name") or "").removeprefix("r#") == sym_base
        ]
        if len(matches) == 1:
            return matches[0]
        ctx_matches = [m for m in matches if m.get("path") in context_paths]
        return ctx_matches[0] if len(ctx_matches) == 1 else None

    aligned: list[dict[str, Any]] = []
    for ch in chains_dict or ():
        if not isinstance(ch, dict):
            continue
        new_nodes: list[dict[str, Any]] = []
        for raw_n in ch.get("nodes") or ():
            if not isinstance(raw_n, dict):
                continue
            n = dict(raw_n)
            p = str(n.get("path") or "").strip().replace("\\", "/")
            if p:
                sym = str(n.get("symbol") or "").strip()
                sym_base = sym.split("::")[-1].removeprefix("r#") if sym else ""
                sym_owner = sym.split("::")[-2] if "::" in sym else ""
                ln = int(n.get("line_start") or 1)
                pf = graph.get_parsed_file((graph.root / p).resolve())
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
                        encl = [
                            it for it in pf.items
                            if not it.get("is_test")
                            and int(it.get("line") or 0) <= ln <= int(it.get("end_line") or it.get("line") or 0)
                        ]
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


def expand_frontier_neighbors(
    graph: Any,
    target: str = "",
    *,
    path: str = "",
    parsed_payload: dict[str, Any] | None = None,
    exclude_tests: bool = True,
    limit: int = 10,
) -> dict[str, Any]:
    """Return normalized 1-hop code-graph neighbor nodes for search-frontier expansion."""
    norm_path = str(path or "").strip().replace("\\", "/").lstrip("./")
    clean_target = str(target or "").strip().replace("\\", "/").lstrip("./")
    if not norm_path and clean_target:
        head = clean_target.split(":", 1)[0]
        if head.endswith(".rs"):
            norm_path = head

    stopwords = _GENERIC_SLICE_STOPWORDS
    neighbors: list[str] = []

    def _push_neighbor(val: str) -> None:
        clean = str(val or "").strip().replace("\\", "/")
        if not clean or clean in neighbors:
            return
        file_part = clean.split(":", 1)[0]
        if file_part.endswith(".rs") and _is_test_rel_path(file_part):
            return
        if len(neighbors) < limit:
            neighbors.append(clean)

    def _ingest_payload(payload: dict[str, Any]) -> None:
        for cl in payload.get("callers") or ():
            cname = str(cl.get("caller") or "").strip()
            cpath = str(cl.get("path") or "").strip().replace("\\", "/")
            if cname and cname not in stopwords and cpath and not _is_test_rel_path(cpath):
                _push_neighbor(f"{cpath}:{cname}")
        for ce in payload.get("callees") or ():
            d_at = [
                str(x).replace("\\", "/")
                for x in (ce.get("defined_at") or ())
                if not _is_test_rel_path(str(x).split(":", 1)[0])
            ]
            cname = str(ce.get("name") or "").split("::")[-1].strip()
            if d_at:
                _push_neighbor(d_at[0])
            elif cname and cname not in stopwords:
                _push_neighbor(cname)
        for ti in payload.get("trait_impls") or ():
            tpath = str(ti.get("path") or "").strip().replace("\\", "/")
            ftype = str(ti.get("for_type") or "").strip()
            if tpath and ftype and not _is_test_rel_path(tpath):
                _push_neighbor(f"{tpath}:{ftype}")
        for nb_path in list(payload.get("imports_from") or ()) + list(payload.get("imported_by") or ()):
            clean_nb = str(nb_path or "").strip().replace("\\", "/")
            if clean_nb and not _is_test_rel_path(clean_nb):
                _push_neighbor(clean_nb)
        for cons in list(payload.get("enum_match_consumers") or ()) + list(payload.get("struct_literal_consumers") or ()):
            if not isinstance(cons, dict):
                continue
            cpath = str(cons.get("path") or "").strip().replace("\\", "/")
            cfn = str(cons.get("caller") or "").strip()
            if cpath and not _is_test_rel_path(cpath):
                _push_neighbor(f"{cpath}:{cfn or cons.get('line', 1)}")

    payload = parsed_payload
    if payload is None and clean_target and not norm_path:
        try:
            payload = graph.query_neighborhood(
                clean_target,
                hops=1,
                exclude_tests=exclude_tests,
                max_neighbors=min(6, limit),
                include_structure_tree=False,
            )
        except Exception:
            payload = None

    structured_hint = False
    resolved_path = norm_path
    resolved_symbol = clean_target
    defs_for_consumers: list[dict[str, Any]] = []
    if isinstance(payload, dict) and not payload.get("error"):
        structured_hint = bool(payload.get("structure_tree") or payload.get("definitions"))
        defs = payload.get("definitions") or payload.get("items") or []
        if defs and isinstance(defs[0], dict):
            resolved_path = resolved_path or str(defs[0].get("path") or "").strip().replace("\\", "/")
            resolved_symbol = str(defs[0].get("name") or resolved_symbol)
            defs_for_consumers = [d for d in defs[:2] if isinstance(d, dict)]
        _ingest_payload(payload)

    if norm_path and not _is_test_rel_path(norm_path):
        pf = graph.get_parsed_file((graph.root / norm_path).resolve())
        if pf is not None:
            structured_hint = True
            if not defs_for_consumers:
                defs_for_consumers = [
                    it for it in pf.items
                    if not (exclude_tests and it.get("is_test")) and it.get("kind") in ("enum", "fn", "trait")
                ][:2]
            try:
                sub = graph.build_module_call_subgraph([norm_path], max_neighbors=min(6, limit), exclude_tests=exclude_tests)
                for nb_path in (sub.get("imports_from", {}).get(norm_path) or ()):
                    _push_neighbor(nb_path)
                for nb_path in (sub.get("imported_by", {}).get(norm_path) or ()):
                    _push_neighbor(nb_path)
            except Exception:
                pass
            for ce in pf.call_edges:
                if exclude_tests and ce.get("is_test"):
                    continue
                callee = str(ce.get("callee") or "").split("::")[-1].strip()
                if callee and callee not in stopwords:
                    for other_pf in graph.iter_parsed_files(exclude_tests=exclude_tests):
                        if other_pf.rel_path == norm_path or _is_test_rel_path(other_pf.rel_path):
                            continue
                        if any(
                            not it.get("is_test") and it.get("kind") == "fn" and it.get("name") == callee
                            for it in other_pf.items
                        ):
                            _push_neighbor(f"{other_pf.rel_path}:{callee}")
                            break
                if len(neighbors) >= limit:
                    break

    return {
        "neighbors": neighbors[:limit],
        "structured_hint": structured_hint,
        "resolved_path": resolved_path,
        "resolved_symbol": resolved_symbol,
        "defs_for_consumers": defs_for_consumers,
    }
