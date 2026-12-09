"""Structural file trees, 1-hop module subgraphs, neighborhood queries, and CatCoder type context."""

from __future__ import annotations

import re
import sys
from collections import Counter
from typing import Any

_loader = sys.modules["_dsh_impr_loader"]
_parser_mod = _loader.load_locate_module("ckg/ast_parser.py")

_STD_SKIP_TYPES = _parser_mod._STD_SKIP_TYPES
_clean_rust_type_name = _parser_mod._clean_rust_type_name
_split_code_terms = _parser_mod._split_code_terms


def _impact_mod() -> Any:
    return _loader.load_locate_module("rust_impact.py")


def build_file_structure_tree(
    pf: Any,
    *,
    exclude_tests: bool = True,
    max_entries: int = 45,
) -> dict[str, Any]:
    """Group a file's items into types, impl blocks with methods, and free functions."""
    items = [it for it in pf.items if not (exclude_tests and it.get("is_test"))]
    impls = [ib for ib in pf.impl_blocks if not (exclude_tests and ib.get("is_test"))]
    types = [
        {
            "name": it["name"],
            "kind": it["kind"],
            "line": it["line"],
            "end_line": it.get("end_line", it["line"]),
            "vis": it.get("vis", "private"),
        }
        for it in items
        if it.get("kind") in ("struct", "enum", "trait", "type", "union")
    ][:20]

    impl_entries: list[dict[str, Any]] = []
    used_fn_keys: set[tuple[int, str]] = set()
    remaining = max_entries
    for ib in impls:
        s_ln = int(ib.get("line") or 0)
        e_ln = int(ib.get("end_line") or s_ln)
        methods: list[dict[str, Any]] = []
        for it in items:
            if it.get("kind") != "fn":
                continue
            fn_ln = int(it.get("line") or 0)
            if s_ln <= fn_ln <= e_ln:
                used_fn_keys.add((fn_ln, str(it.get("name") or "")))
                if remaining > 0 and len(methods) < 15:
                    methods.append({
                        "name": it["name"],
                        "line": fn_ln,
                        "end_line": it.get("end_line", fn_ln),
                        "vis": it.get("vis", "private"),
                        "sig": str(it.get("context") or "")[:140],
                    })
                    remaining -= 1
        impl_entries.append({
            "header": str(ib.get("header") or "")[:120],
            "for_type": ib.get("for_type") or "",
            "trait": ib.get("trait") or "",
            "line": s_ln,
            "end_line": e_ln,
            "methods": methods,
        })

    free_fns: list[dict[str, Any]] = []
    for it in items:
        if it.get("kind") != "fn":
            continue
        fn_ln = int(it.get("line") or 0)
        key = (fn_ln, str(it.get("name") or ""))
        if key in used_fn_keys:
            continue
        if remaining <= 0:
            break
        free_fns.append({
            "name": it["name"],
            "line": fn_ln,
            "end_line": it.get("end_line", fn_ln),
            "vis": it.get("vis", "private"),
            "sig": str(it.get("context") or "")[:140],
        })
        remaining -= 1

    return {
        "total_items": len(items),
        "types": types,
        "impls": impl_entries[:15],
        "free_functions": free_fns,
    }


def build_module_call_subgraph(
    graph: Any,
    seed_files: list[str] | set[str],
    *,
    max_neighbors: int = 8,
    exclude_tests: bool = True,
) -> dict[str, Any]:
    """Build 1-hop Rust module dependency subgraph (mod decls + use imports) around seed_files."""
    all_files = graph._all_parsed(exclude_tests=exclude_tests)
    by_path = {pf.rel_path: pf for pf in all_files}
    mod_index: dict[tuple[str, str], str] = {}
    crate_mod_index: dict[str, str] = {}
    for pf in all_files:
        cr = graph.crate_for_path(pf.rel_path)
        mod_index[(cr, pf.module_path)] = pf.rel_path
        sub = pf.module_path[len("crate"):].lstrip(":")
        qual = f"{cr}::{sub}" if sub else cr
        crate_mod_index[qual] = pf.rel_path

    def _resolve_import_target(src_pf: Any, imp: dict[str, Any]) -> str | None:
        raw_target = str(imp.get("target") or "").strip()
        if not raw_target:
            return None
        src_crate = graph.crate_for_path(src_pf.rel_path)
        cur_mod = str(imp.get("module_path") or src_pf.module_path or "crate")
        parts = [p for p in raw_target.split("::") if p and p != "*"]
        if not parts:
            return None

        cand_crate = src_crate
        norm_parts: list[str]
        if parts[0] == "crate":
            norm_parts = parts
        elif parts[0] == "self":
            norm_parts = cur_mod.split("::") + parts[1:]
        elif parts[0] == "super":
            base = cur_mod.split("::")
            idx = 0
            while idx < len(parts) and parts[idx] == "super":
                if len(base) > 1:
                    base.pop()
                idx += 1
            norm_parts = base + parts[idx:]
        else:
            norm_parts = []
            cand_crate = parts[0]

        if norm_parts:
            for end in range(len(norm_parts), 0, -1):
                hit = mod_index.get((cand_crate, "::".join(norm_parts[:end])))
                if hit and hit != src_pf.rel_path:
                    return hit
            return None

        for end in range(len(parts), 0, -1):
            hit = crate_mod_index.get("::".join(parts[:end]))
            if hit and hit != src_pf.rel_path:
                return hit
        return None

    imports_from_all: dict[str, list[str]] = {}
    imported_by_all: dict[str, list[str]] = {}

    def _add_edge(src: str, dst: str) -> None:
        if not src or not dst or src == dst:
            return
        out_lst = imports_from_all.setdefault(src, [])
        if dst not in out_lst:
            out_lst.append(dst)
        in_lst = imported_by_all.setdefault(dst, [])
        if src not in in_lst:
            in_lst.append(src)

    for pf in all_files:
        src_crate = graph.crate_for_path(pf.rel_path)
        for md in pf.mod_decls:
            if exclude_tests and md.get("is_test"):
                continue
            if md.get("inline"):
                continue
            dst = mod_index.get((src_crate, str(md.get("child_module") or "")))
            if dst:
                _add_edge(pf.rel_path, dst)
        for imp in pf.imports:
            if exclude_tests and imp.get("is_test"):
                continue
            dst = _resolve_import_target(pf, imp)
            if dst:
                _add_edge(pf.rel_path, dst)

    norm_seeds: list[str] = []
    for s in seed_files or ():
        clean_s = str(s or "").replace("\\", "/").strip()
        if clean_s in by_path and clean_s not in norm_seeds:
            norm_seeds.append(clean_s)

    imports_from = {s: imports_from_all.get(s, [])[:max_neighbors] for s in norm_seeds if imports_from_all.get(s)}
    imported_by = {s: imported_by_all.get(s, [])[:max_neighbors] for s in norm_seeds if imported_by_all.get(s)}
    lines: list[str] = []
    for s in norm_seeds[:5]:
        out_s = ", ".join(imports_from.get(s, ())[:4])
        in_s = ", ".join(imported_by.get(s, ())[:4])
        if out_s or in_s:
            seg = [f"- {s}"]
            if out_s:
                seg.append(f"imports -> [{out_s}]")
            if in_s:
                seg.append(f"imported_by <- [{in_s}]")
            lines.append(" | ".join(seg))

    return {
        "seed_files": norm_seeds,
        "imports_from": imports_from,
        "imported_by": imported_by,
        "summary": "\n".join(lines),
    }


def _query_file_target(
    graph: Any,
    clean: str,
    file_part: str,
    line_num: int | None,
    symbol_name: str | None,
    hops: int,
    exclude_tests: bool,
    max_neighbors: int,
    include_structure_tree: bool,
) -> dict[str, Any]:
    fpath = (graph.root / file_part).resolve()
    pf = graph.get_parsed_file(fpath)
    if pf is None:
        return {"error": f"Rust file not found: {file_part}"}
    items = [it for it in pf.items if not (exclude_tests and it.get("is_test"))]
    if line_num is not None:
        enclosing_items = [it for it in items if it["line"] <= line_num <= it.get("end_line", it["line"])]
        enclosing_items.sort(key=lambda x: (x.get("end_line", x["line"]) - x["line"], -x["line"]))
        focus_items = enclosing_items[:3]
    elif symbol_name is not None:
        wanted = symbol_name.removeprefix("r#")
        wanted_base = wanted.split("::")[-1]
        wanted_owner = wanted.split("::")[-2] if "::" in wanted else ""
        focus_items = [
            it for it in items
            if it.get("name", "").removeprefix("r#") in (wanted, wanted_base)
            and (not wanted_owner or wanted_owner in (it.get("enclosing") or ""))
        ]
        if not focus_items:
            return {
                "error": f"Symbol not found in {file_part}: {symbol_name}",
                "target": clean,
                "available_symbols": [it.get("name", "") for it in items[:40]],
            }
    else:
        focus_items = items[:25]
    is_file_overview = include_structure_tree and line_num is None and symbol_name is None
    result: dict[str, Any] = {
        "target": clean,
        "mode": "file_line" if line_num is not None else ("file_symbol" if symbol_name else "file"),
        "module_path": pf.module_path,
        "crate": graph.crate_for_path(pf.rel_path),
        "reexports": pf.reexports[:15],
    }
    if is_file_overview:
        result["structure_tree"] = graph.build_file_structure_tree(pf, exclude_tests=exclude_tests)
        sub = graph.build_module_call_subgraph(
            [pf.rel_path], max_neighbors=max_neighbors, exclude_tests=exclude_tests,
        )
        imp_from = sub.get("imports_from", {}).get(pf.rel_path)
        imp_by = sub.get("imported_by", {}).get(pf.rel_path)
        if imp_from:
            result["imports_from"] = imp_from
        if imp_by:
            result["imported_by"] = imp_by
    else:
        result["items"] = focus_items
        result["impl_blocks"] = [ib for ib in pf.impl_blocks if not (exclude_tests and ib.get("is_test"))][:15]
    if (line_num is not None or symbol_name is not None) and focus_items:
        fn_item = next((x for x in focus_items if x["kind"] == "fn"), None)
        if fn_item:
            nb = graph.query_neighborhood(
                fn_item["name"],
                kind="fn",
                hops=hops,
                exclude_tests=exclude_tests,
                max_neighbors=max_neighbors,
            )
            result["callers"] = nb.get("callers", [])
            result["callees"] = nb.get("callees", [])
    return result


def _query_symbol_target(
    graph: Any,
    clean: str,
    kind: str,
    hops: int,
    exclude_tests: bool,
    max_neighbors: int,
    all_files: list[Any],
) -> dict[str, Any]:
    owner_filter = None
    sym_name = clean
    if "::" in clean:
        parts = [p.strip() for p in clean.split("::") if p.strip()]
        if len(parts) >= 2:
            owner_filter = parts[-2]
            sym_name = parts[-1]

    sem_on = bool(getattr(graph, "semantic_enabled", True))
    sem_idx = graph.semantic_index() if (sem_on and hasattr(graph, "semantic_index")) else None
    compiler_edges = list(graph.compiler_verified_edges()) if (sem_on and hasattr(graph, "compiler_verified_edges")) else []

    resolved_owner = sem_idx.resolve_alias(owner_filter) if (owner_filter and sem_idx is not None) else ""
    matched_defs: list[dict[str, Any]] = []
    clean_sym = sym_name.removeprefix("r#")
    for pf in all_files:
        for it in pf.items:
            if exclude_tests and it.get("is_test"):
                continue
            if kind and it["kind"] != kind:
                continue
            if it["name"].removeprefix("r#") == clean_sym:
                if owner_filter:
                    enc_str = str(it.get("enclosing") or "")
                    mod_str = str(it.get("module_path") or "")
                    ow_type = str(it.get("owner_type") or "")
                    has_owner = (
                        owner_filter in enc_str
                        or owner_filter in mod_str
                        or owner_filter == ow_type
                        or (resolved_owner and (resolved_owner in enc_str or resolved_owner == ow_type))
                    )
                    if not has_owner:
                        continue
                matched_defs.append(dict(it))
    matched_defs.sort(key=lambda x: (0 if x.get("vis") == "pub" else 1, 0 if x.get("has_body") else 1, x["path"], x["line"]))
    for enriched in matched_defs[:5]:
        enriched["public_paths"] = graph._public_paths_for_item(enriched, all_files)

    def_paths = {str(d["path"]) for d in matched_defs[:5] if d.get("path")}
    def_crates = {graph.crate_for_path(p) for p in def_paths if p} - {""}
    by_path = {pf.rel_path: pf for pf in all_files}
    import_tokens_cache: dict[str, set[str]] = {}

    def _import_tokens(pf: Any) -> set[str]:
        if pf is None:
            return set()
        cached = import_tokens_cache.get(pf.rel_path)
        if cached is not None:
            return cached
        toks: set[str] = set()
        for imp in getattr(pf, "imports", ()) or ():
            if exclude_tests and imp.get("is_test"):
                continue
            raw_imp = str(imp.get("target") or "")
            for seg in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", raw_imp):
                toks.add(seg)
        import_tokens_cache[pf.rel_path] = toks
        return toks

    def _file_imports_target(pf: Any, target_crates: set[str], sym_leaf: str) -> bool:
        toks = _import_tokens(pf)
        if sym_leaf and sym_leaf in toks:
            return True
        return any(cr and cr.replace("-", "_") in toks for cr in target_crates)

    trait_impls: list[dict[str, Any]] = []
    for pf in all_files:
        for ib in pf.impl_blocks:
            if exclude_tests and ib.get("is_test"):
                continue
            if ib.get("for_type") == sym_name or ib.get("trait") == sym_name or (owner_filter and ib.get("for_type") == owner_filter):
                trait_impls.append(ib)

    callers: list[dict[str, Any]] = []
    seen_callers: set[str] = set()
    seen_caller_locs: set[tuple[str, int]] = set()
    frontier = {sym_name}
    for hop in range(1, hops + 1):
        candidates: list[tuple[tuple[int, int, int, str, int], dict[str, Any], str]] = []
        for pf in all_files:
            for ce in pf.call_edges:
                if exclude_tests and ce.get("is_test"):
                    continue
                callee_str = str(ce["callee"] or "")
                callee_base = callee_str.split("::")[-1]
                if callee_str in frontier or callee_base in frontier:
                    sem_rank = 0
                    if hop == 1 and sem_idx is not None and matched_defs:
                        match_kinds = [
                            sem_idx.classify_call_match(ce, d, semantic_enabled=sem_on)
                            for d in matched_defs[:5]
                        ]
                        if all(mk == "type_conflict" for mk in match_kinds):
                            continue
                        if "compiler_verified" in match_kinds:
                            sem_rank = -2
                        elif "exact_owner" in match_kinds or "trait_dispatch" in match_kinds:
                            sem_rank = -1
                    cid = ce["caller_id"]
                    if cid in seen_callers:
                        continue
                    cpath = str(ce["caller_path"] or "")
                    cline = int(ce["caller_line"] or 0)
                    owner_or_exact_prio = (
                        0
                        if (
                            (owner_filter and owner_filter in callee_str)
                            or callee_str in frontier
                            or callee_str == clean
                        )
                        else 1
                    )
                    if cpath in def_paths:
                        locality_tier = 0
                    elif def_crates and graph.crate_for_path(cpath) in def_crates:
                        locality_tier = 1
                    elif _file_imports_target(pf, def_crates, clean_sym):
                        locality_tier = 2
                    else:
                        locality_tier = 3
                    candidates.append((
                        (sem_rank, owner_or_exact_prio, locality_tier, cpath, cline),
                        {
                            "hop": hop,
                            "caller": ce["caller"],
                            "path": cpath,
                            "line": cline,
                            "enclosing": ce.get("caller_enclosing"),
                        },
                        cid,
                    ))
        if hop == 1 and compiler_edges:
            for comp_e in compiler_edges:
                comp_callee = str(comp_e.get("callee") or "").split("::")[-1].removeprefix("r#")
                comp_tp = str(comp_e.get("target_path") or "")
                if (comp_tp and comp_tp in def_paths and comp_callee in (clean_sym, "")) or comp_callee == clean_sym:
                    cp = str(comp_e.get("caller_path") or "")
                    cl = int(comp_e.get("call_line") or 0)
                    if cp and cl:
                        cid = f"cv:{cp}:{cl}:{comp_callee}"
                        candidates.append((
                            (-3, 0, 0 if cp in def_paths else 1, cp, cl),
                            {
                                "hop": 1,
                                "caller": comp_callee or clean_sym,
                                "path": cp,
                                "line": cl,
                                "enclosing": None,
                                "compiler_verified": True,
                            },
                            cid,
                        ))
        candidates.sort(key=lambda item: item[0])
        next_frontier: set[str] = set()
        for _, caller_entry, cid in candidates:
            if cid in seen_callers or (caller_entry["path"], caller_entry["line"]) in seen_caller_locs:
                continue
            if len(callers) >= max_neighbors:
                break
            seen_callers.add(cid)
            seen_caller_locs.add((caller_entry["path"], caller_entry["line"]))
            callers.append(caller_entry)
            next_frontier.add(caller_entry["caller"])
        frontier = next_frontier
        if not frontier or len(callers) >= max_neighbors:
            break

    callees: list[dict[str, Any]] = []
    seen_callee_names: set[str] = set()
    for d in sorted(matched_defs, key=lambda x: (0 if x.get("has_body") else 1, x["path"]))[:5]:
        d_path = str(d.get("path") or "")
        d_line = int(d.get("line") or 0)
        d_name = str(d.get("name") or "").removeprefix("r#")
        d_crate = graph.crate_for_path(d_path) if d_path else ""
        d_imports = _import_tokens(by_path.get(d_path))
        edge_by_callee: dict[str, dict[str, Any]] = {}
        pf_d = by_path.get(d_path)
        if pf_d is not None:
            for e in getattr(pf_d, "call_edges", ()):
                if int(e.get("caller_line") or 0) == d_line and str(e.get("caller") or "").removeprefix("r#") == d_name:
                    edge_by_callee.setdefault(str(e.get("callee") or ""), e)
        for cname in d.get("callees", [])[:max_neighbors]:
            if cname not in seen_callee_names:
                seen_callee_names.add(cname)
                c_edge = edge_by_callee.get(cname)
                c_parts = [p.strip().removeprefix("r#") for p in str(cname).split("::") if p.strip()]
                c_base = c_parts[-1] if c_parts else str(cname).split("::")[-1].removeprefix("r#")
                c_owner = c_parts[-2] if len(c_parts) >= 2 and c_parts[-2][:1].isupper() else ""
                ranked_defs: list[tuple[tuple[int, int, int, int, str, int], str]] = []
                for pf in all_files:
                    pf_crate = graph.crate_for_path(pf.rel_path)
                    for it in pf.items:
                        if not (exclude_tests and it.get("is_test")) and it["kind"] == "fn" and it["name"].removeprefix("r#") == c_base:
                            sem_prio = 2
                            if sem_idx is not None and c_edge is not None:
                                mk = sem_idx.classify_call_match(c_edge, it, semantic_enabled=sem_on)
                                if mk == "type_conflict":
                                    continue
                                if mk == "compiler_verified":
                                    sem_prio = 0
                                elif mk in ("exact_owner", "trait_dispatch"):
                                    sem_prio = 1
                            owner_prio = 0 if (c_owner and c_owner in (it.get("enclosing") or "")) else 1
                            if it["path"] == d_path:
                                loc_tier = 0
                            elif d_crate and pf_crate == d_crate:
                                loc_tier = 1
                            elif pf_crate and (pf_crate.replace("-", "_") in d_imports or c_base in d_imports):
                                loc_tier = 2
                            else:
                                loc_tier = 3
                            ranked_defs.append((
                                (sem_prio, owner_prio, loc_tier, 0 if it.get("has_body") else 1, it["path"], int(it["line"] or 0)),
                                f"{it['path']}:{it['line']}",
                            ))
                ranked_defs.sort(key=lambda item: item[0])
                c_defs = [loc for _, loc in ranked_defs[:2]]
                callees.append({"name": cname, "defined_at": c_defs})

    result_sym: dict[str, Any] = {
        "target": clean,
        "mode": "symbol",
        "definitions": matched_defs[:5],
        "trait_impls": trait_impls[:6],
        "callers": callers,
        "callees": callees[:max_neighbors],
    }
    enum_defs = [d for d in matched_defs[:5] if d.get("kind") == "enum" and d.get("path")]
    if enum_defs:
        try:
            enum_hits = _impact_mod().enum_match_consumers_for_defs(
                graph, enum_defs, exclude_paths=def_paths, limit=min(6, max_neighbors),
            )
            if enum_hits:
                result_sym["enum_match_consumers"] = [
                    {
                        "path": c["path"],
                        "line": c["line"],
                        "caller": c.get("caller", ""),
                        "wildcard_match": bool(c.get("wildcard_match")),
                    }
                    for c in enum_hits
                ]
        except Exception:
            pass
    pub_structs = [
        d for d in matched_defs[:5]
        if d.get("kind") == "struct" and str(d.get("vis") or "").startswith("pub") and d.get("path")
    ]
    if pub_structs:
        try:
            grouped_structs: dict[str, list[dict[str, Any]]] = {}
            for sd in pub_structs:
                grouped_structs.setdefault(str(sd["path"]), []).append(sd)
            struct_hits = _impact_mod()._struct_literal_consumers(
                graph,
                [{"path": p, "symbols": syms} for p, syms in grouped_structs.items()],
                exclude_paths=def_paths,
                limit=min(6, max_neighbors),
                all_files=all_files,
            )
            if struct_hits:
                result_sym["struct_literal_consumers"] = [
                    {"path": c["path"], "line": c["line"], "caller": c.get("caller", "")}
                    for c in struct_hits
                ]
        except Exception:
            pass
    has_type_def = any(d.get("kind") in ("struct", "enum", "trait", "type", "union") for d in matched_defs[:5])
    if has_type_def:
        tc = graph.extract_type_context(
            [clean_sym],
            exclude_tests=exclude_tests,
            max_types=1,
            max_methods_per_type=10,
            max_chars=900,
            allow_1hop_neighbors=False,
        )
        if tc.get("text"):
            result_sym["type_context"] = tc["text"]
    elif not matched_defs:
        bm25_hits = graph.retrieve_relevant_items(clean, top_k=min(5, max_neighbors), exclude_tests=exclude_tests)
        if bm25_hits:
            result_sym["bm25_rrf_matches"] = bm25_hits
    return result_sym


def query_neighborhood(
    graph: Any,
    target: str,
    kind: str = "",
    hops: int = 1,
    exclude_tests: bool = True,
    max_neighbors: int = 8,
    include_structure_tree: bool = True,
) -> dict[str, Any]:
    """Inspect a symbol (foo, Type::method) or file (src/lib.rs, src/lib.rs:42, src/lib.rs:symbol)."""
    clean = target.strip()
    if not clean:
        return {"error": "Provide a symbol name, Type::method, or file[:line]"}
    hops = max(1, min(3, hops))
    all_files = graph._all_parsed(exclude_tests=exclude_tests)

    file_part = clean
    line_num: int | None = None
    symbol_name: str | None = None
    if ":" in clean and not clean.startswith("::"):
        fp, lp = clean.rsplit(":", 1)
        if lp.isdigit():
            file_part = fp.strip()
            line_num = int(lp)
        elif fp.strip().endswith(".rs") and lp.strip():
            file_part = fp.strip()
            symbol_name = lp.strip()

    if file_part.endswith(".rs"):
        return _query_file_target(
            graph, clean, file_part, line_num, symbol_name, hops, exclude_tests, max_neighbors, include_structure_tree
        )
    return _query_symbol_target(graph, clean, kind, hops, exclude_tests, max_neighbors, all_files)


def resolve_method_owner(item: dict[str, Any], pf: Any) -> tuple[str, str]:
    """Resolve (owner_type, trait_name) for a method item using enclosing impl/trait blocks."""
    ln = int(item.get("line") or 0)
    best_ib: dict[str, Any] | None = None
    best_span = 10**9
    for ib in pf.impl_blocks:
        s_ln = int(ib.get("line") or 0)
        e_ln = int(ib.get("end_line") or 0)
        if s_ln <= ln <= e_ln and (e_ln - s_ln) < best_span:
            best_span = e_ln - s_ln
            best_ib = ib
    if best_ib is not None:
        return str(best_ib.get("for_type") or ""), str(best_ib.get("trait") or "")
    enc = str(item.get("enclosing") or "")
    m_tr = re.search(r"\btrait\s+([A-Za-z_]\w*)", enc)
    if m_tr:
        return m_tr.group(1).removeprefix("r#"), ""
    return "", ""


def extract_type_context(
    graph: Any,
    seed_types: list[str] | set[str] = (),
    *,
    seed_symbols: list[str] | set[str] = (),
    query_terms: list[str] | set[str] = (),
    exclude_tests: bool = True,
    max_types: int = 6,
    max_methods_per_type: int = 10,
    max_chars: int = 2000,
    allow_1hop_neighbors: bool = True,
) -> dict[str, Any]:
    """Extract CatCoder 1-hop Type Context (fields, variants, traits, and method signatures)."""
    all_files = graph._all_parsed(exclude_tests=exclude_tests)
    type_defs: dict[str, list[dict[str, Any]]] = {}
    methods_by_type: dict[str, list[tuple[dict[str, Any], str]]] = {}
    traits_by_type: dict[str, list[str]] = {}
    fn_by_name: dict[str, list[tuple[dict[str, Any], Any]]] = {}

    for pf in all_files:
        for ib in pf.impl_blocks:
            if exclude_tests and ib.get("is_test"):
                continue
            ft = str(ib.get("for_type") or "").removeprefix("r#")
            tr = str(ib.get("trait") or "").removeprefix("r#")
            if ft and tr:
                tlist = traits_by_type.setdefault(ft, [])
                if tr not in tlist:
                    tlist.append(tr)
        for it in pf.items:
            if exclude_tests and it.get("is_test"):
                continue
            kind = it.get("kind")
            name = str(it.get("name") or "").removeprefix("r#")
            if not name:
                continue
            if kind in ("struct", "enum", "trait", "type", "union"):
                type_defs.setdefault(name, []).append(it)
            elif kind == "fn":
                fn_by_name.setdefault(name, []).append((it, pf))
                owner, tr_name = graph._resolve_method_owner(it, pf)
                if owner:
                    methods_by_type.setdefault(owner, []).append((it, tr_name))

    if not type_defs and not methods_by_type:
        return {"types": [], "text": ""}

    known_types = set(type_defs.keys()) | set(methods_by_type.keys())
    hop0_order: list[str] = []
    hop0_seen: set[str] = set()

    def _add_hop0(raw_t: str) -> None:
        clean = _clean_rust_type_name(raw_t)
        if not clean or clean in _STD_SKIP_TYPES or clean in hop0_seen:
            return
        if clean in known_types:
            hop0_seen.add(clean)
            hop0_order.append(clean)

    for raw in seed_types or ():
        _add_hop0(str(raw))

    for raw_sym in seed_symbols or ():
        s = str(raw_sym or "").strip()
        if not s:
            continue
        if "::" in s:
            parts = [p.strip() for p in s.split("::") if p.strip()]
            for p in parts[:-1]:
                _add_hop0(p)
        leaf = s.split("::")[-1].removeprefix("r#")
        _add_hop0(leaf)
        for fn_it, pf in fn_by_name.get(leaf, ())[:3]:
            owner, _ = graph._resolve_method_owner(fn_it, pf)
            if owner:
                _add_hop0(owner)
            for tr in fn_it.get("type_refs") or ():
                _add_hop0(str(tr))

    if not hop0_order:
        return {"types": [], "text": ""}

    neighbor_counts: Counter[str] = Counter()
    if allow_1hop_neighbors:
        for tname in hop0_order:
            for td in type_defs.get(tname, ())[:2]:
                for ref in td.get("type_refs") or ():
                    if ref in known_types and ref not in _STD_SKIP_TYPES and ref not in hop0_seen:
                        neighbor_counts[ref] += 2
            for meth, _tr in methods_by_type.get(tname, ())[:15]:
                for ref in meth.get("type_refs") or ():
                    if ref in known_types and ref not in _STD_SKIP_TYPES and ref not in hop0_seen:
                        neighbor_counts[ref] += 1

    candidate_types: list[tuple[str, int]] = [(t, 0) for t in hop0_order]
    for nb_t, _cnt in neighbor_counts.most_common(max_types):
        candidate_types.append((nb_t, 1))

    q_terms = set(_split_code_terms(" ".join(str(x) for x in list(query_terms or ()) + list(seed_symbols or ()))))
    _ctor_prefixes = ("new", "with_", "from_", "try_from", "get_", "len", "is_empty", "parse", "build")

    def _score_method(meth: dict[str, Any], tr_name: str) -> tuple[int, int, int, int, int]:
        mname = str(meth.get("name") or "")
        m_terms = set(_split_code_terms(mname + " " + str(meth.get("context") or "")))
        overlap = len(m_terms & q_terms) if q_terms else 0
        vis_rank = 0 if meth.get("vis") == "pub" else (1 if str(meth.get("vis") or "").startswith("pub(") else 2)
        inherent_rank = 0 if not tr_name else 1
        ctor_rank = 0 if mname.startswith(_ctor_prefixes) else 1
        return (-overlap, inherent_rank, vis_rank, ctor_rank, int(meth.get("line") or 0))

    rendered_blocks: list[str] = []
    selected_types: list[dict[str, Any]] = []
    header = "--- 1-Hop Type Context (CatCoder Structural View) ---"
    used_chars = len(header)

    for tname, hop in candidate_types:
        if len(selected_types) >= max_types:
            break
        defs = sorted(
            type_defs.get(tname, ()),
            key=lambda d: (0 if d.get("vis") == "pub" else 1, 0 if d.get("kind") in ("struct", "enum", "trait") else 1, d.get("path", "")),
        )
        primary = defs[0] if defs else None
        lines: list[str] = []
        if primary is not None:
            lines.append(f"// {primary['path']}:{primary['line']} {primary['context']} (hop={hop})")
            fields = primary.get("fields") or []
            if fields:
                shown_f = ", ".join(fields[:10])
                extra_f = f" (+{len(fields) - 10} more)" if len(fields) > 10 else ""
                lines.append(f"  fields: {shown_f}{extra_f}")
            vsigs = primary.get("variant_sigs") or primary.get("variants") or []
            if vsigs:
                shown_v = ", ".join(vsigs[:10])
                extra_v = f" (+{len(vsigs) - 10} more)" if len(vsigs) > 10 else ""
                lines.append(f"  variants: {shown_v}{extra_v}")
        else:
            lines.append(f"// type {tname} (impl-only, hop={hop})")

        traits = traits_by_type.get(tname, ())
        if traits:
            lines.append(f"  traits: {', '.join(traits[:10])}")

        raw_methods = methods_by_type.get(tname, ())
        seen_sigs: set[tuple[str, str]] = set()
        ranked_methods: list[tuple[dict[str, Any], str]] = []
        for m_item, tr_name in sorted(raw_methods, key=lambda pair: _score_method(pair[0], pair[1])):
            sig_key = (str(m_item.get("name") or ""), tr_name)
            if sig_key in seen_sigs:
                continue
            seen_sigs.add(sig_key)
            ranked_methods.append((m_item, tr_name))
            if len(ranked_methods) >= max_methods_per_type:
                break
        if ranked_methods:
            lines.append("  methods:")
            for m_item, tr_name in ranked_methods:
                tr_tag = f" [via {tr_name}]" if tr_name else ""
                lines.append(f"    {m_item['context']}{tr_tag} (line {m_item['line']})")

        block = "\n".join(lines)
        if used_chars + len(block) + 2 > max_chars:
            if not rendered_blocks:
                avail = max(120, max_chars - used_chars - 2)
                rendered_blocks.append(block[:avail])
                selected_types.append({
                    "name": tname,
                    "hop": hop,
                    "path": primary["path"] if primary else "",
                    "method_count": len(ranked_methods),
                })
            break
        rendered_blocks.append(block)
        used_chars += len(block) + 2
        selected_types.append({
            "name": tname,
            "hop": hop,
            "path": primary["path"] if primary else "",
            "method_count": len(ranked_methods),
        })

    if not rendered_blocks:
        return {"types": [], "text": ""}
    return {
        "types": selected_types,
        "text": header + "\n" + "\n".join(rendered_blocks),
    }


def summarize_ckg_note(payload: dict[str, Any], *, max_chars: int = 900) -> str:
    """Format a query_neighborhood payload into compact, line-bounded prose for shared_ckg_notes."""
    if not isinstance(payload, dict) or payload.get("error"):
        return ""
    mode = str(payload.get("mode") or "")
    target = str(payload.get("target") or "")
    lines: list[str] = []

    if mode in ("file", "file_line", "file_symbol"):
        crate_s = payload.get("crate") or ""
        mod_s = payload.get("module_path") or ""
        lines.append(f"File {target} (crate={crate_s}, mod={mod_s})")
        imp_from = payload.get("imports_from") or ()
        if imp_from:
            lines.append("imports -> " + ", ".join(str(x) for x in imp_from[:6]))
        imp_by = payload.get("imported_by") or ()
        if imp_by:
            lines.append("imported_by <- " + ", ".join(str(x) for x in imp_by[:6]))
        reexports = [
            str(rx.get("reexport") or rx.get("exported_name") or "").strip()
            for rx in (payload.get("reexports") or ())[:5]
            if isinstance(rx, dict)
        ]
        reexports = [r for r in reexports if r]
        if reexports:
            lines.append("reexports: " + "; ".join(reexports[:4]))
        st = payload.get("structure_tree")
        if isinstance(st, dict):
            types = [f"{t.get('kind')} {t.get('name')}:{t.get('line')}" for t in (st.get("types") or ())[:6] if isinstance(t, dict)]
            if types:
                lines.append("types: " + ", ".join(types))
            impl_parts: list[str] = []
            for ib in (st.get("impls") or ())[:4]:
                if not isinstance(ib, dict):
                    continue
                mnames = [str(m.get("name") or "") for m in (ib.get("methods") or ())[:4] if isinstance(m, dict)]
                hdr = str(ib.get("header") or "").strip()
                impl_parts.append(f"{hdr} [{', '.join(mnames)}]" if mnames else hdr)
            if impl_parts:
                lines.append("impls: " + "; ".join(impl_parts))
            free_fns = [f"{fn.get('name')}:{fn.get('line')}" for fn in (st.get("free_functions") or ())[:6] if isinstance(fn, dict)]
            if free_fns:
                lines.append("fns: " + ", ".join(free_fns))
        elif payload.get("items"):
            item_s = [
                f"{it.get('kind')} {it.get('name')}:{it.get('line')}"
                for it in (payload.get("items") or ())[:8]
                if isinstance(it, dict)
            ]
            if item_s:
                lines.append("items: " + ", ".join(item_s))
    else:
        lines.append(f"Symbol {target}")
        defs = payload.get("definitions") or ()
        for d in defs[:3]:
            if not isinstance(d, dict):
                continue
            pp = d.get("public_paths") or ()
            pub_tag = f" [pub: {', '.join(str(x) for x in pp[:2])}]" if pp else ""
            lines.append(
                f"def: {d.get('path')}:{d.get('line')} {d.get('vis', '')} {d.get('kind', '')} {d.get('name', '')}{pub_tag}".strip()
            )
        impls = payload.get("trait_impls") or ()
        if impls:
            imp_s = []
            for ib in impls[:5]:
                if not isinstance(ib, dict):
                    continue
                hdr = str(ib.get("header") or "").strip() or f"impl {ib.get('trait', '')} for {ib.get('for_type', '')}"
                imp_s.append(f"{ib.get('path')}:{ib.get('line')} {hdr}")
            lines.append("trait_impls: " + "; ".join(imp_s))
        enum_c = payload.get("enum_match_consumers") or ()
        if enum_c:
            ec_s = [
                f"{c.get('path')}:{c.get('line')} ({c.get('caller') or 'match'}"
                + (" [wildcard]" if c.get("wildcard_match") else "")
                + ")"
                for c in enum_c[:4]
                if isinstance(c, dict)
            ]
            lines.append("enum_match_consumers: " + ", ".join(ec_s))
        struct_c = payload.get("struct_literal_consumers") or ()
        if struct_c:
            sc_s = [
                f"{c.get('path')}:{c.get('line')} ({c.get('caller') or 'literal'})"
                for c in struct_c[:4]
                if isinstance(c, dict)
            ]
            lines.append("struct_literal_consumers: " + ", ".join(sc_s))
        if payload.get("type_context"):
            tc_lines = [ln.strip() for ln in str(payload["type_context"]).splitlines() if ln.strip()]
            if tc_lines:
                lines.append("type_context: " + " | ".join(tc_lines[:4]))
        elif not defs and payload.get("bm25_rrf_matches"):
            hits = [
                f"{h.get('path')}:{h.get('line')} {h.get('name')}"
                for h in (payload.get("bm25_rrf_matches") or ())[:4]
                if isinstance(h, dict)
            ]
            if hits:
                lines.append("bm25_matches: " + ", ".join(hits))

    callers = payload.get("callers") or ()
    if callers:
        cl_s = [
            f"{c.get('path')}:{c.get('line')} {c.get('caller')}"
            for c in callers[:5]
            if isinstance(c, dict)
        ]
        if cl_s:
            lines.append("callers: " + ", ".join(cl_s))
    callees = payload.get("callees") or ()
    if callees:
        ce_s = []
        for c in callees[:5]:
            if not isinstance(c, dict):
                continue
            d_at = c.get("defined_at") or ()
            ce_s.append(f"{c.get('name')}@{d_at[0]}" if d_at else str(c.get("name") or ""))
        if ce_s:
            lines.append("callees: " + ", ".join(ce_s))

    kept: list[str] = []
    used = 0
    for ln in lines:
        add_len = len(ln) + (1 if kept else 0)
        if used + add_len > max_chars:
            if not kept and max_chars > 0:
                kept.append(ln[:max_chars])
            break
        kept.append(ln)
        used += add_len
    return "\n".join(kept)
