"""CKG (tree-sitter) backed Rust symbol, trait impl, re-export, and caller lookup."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location("_dsh_impr_loader", Path(__file__).with_name("_loader.py"))
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_shared = _loader.export_shared_module("rust_symbols.py", globals())

_shared_lookup_symbol_details = _shared.lookup_symbol_details
_shared_find_trait_implementations = _shared.find_trait_implementations
_shared_find_reexports = _shared.find_reexports
_shared_find_rust_references = _shared.find_rust_references
_collect_rs_files = _shared._collect_rs_files
_matches_name = _shared._matches_name
_MAX_WIDE_SCAN_BYTES = _shared._MAX_WIDE_SCAN_BYTES


def _load_ckg_graph(root: Path, ckg: Any = None):
    if ckg is not None:
        return ckg
    ckg_mod = _loader.load_locate_module("rust_ckg.py")
    return ckg_mod.RustCodeGraph(Path(root).resolve())


def _sort_files_by_priority(files: list[Path], root: Path, priority_dir: Path | None) -> list[Path]:
    prio_resolved = Path(priority_dir).resolve() if priority_dir is not None else None

    def _sort_key(p: Path):
        try:
            resolved = p.resolve()
            in_prio = 0 if (prio_resolved is not None and resolved.is_relative_to(prio_resolved)) else 1
            rel = resolved.relative_to(root).as_posix()
        except ValueError:
            in_prio = 1
            rel = p.as_posix()
        if rel.startswith("src/") or "/src/" in rel:
            return (in_prio, 0, rel)
        if "/" not in rel:
            return (in_prio, 1, rel)
        return (in_prio, 2, rel)

    return sorted(files, key=_sort_key)


def _ckg_file_entries(
    pf: Any,
    rel_path: str,
    *,
    kind: str = "",
    query: str = "",
    exact: bool = False,
    exclude_tests: bool = False,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for it in getattr(pf, "items", ()) or ():
        if exclude_tests and it.get("is_test"):
            continue
        ikind = str(it.get("kind") or "")
        iname = str(it.get("name") or "")
        if (kind and ikind != kind) or not _matches_name(query, ikind, iname, exact):
            continue
        entry: dict[str, Any] = {
            "path": rel_path,
            "line": int(it.get("line") or 0),
            "end_line": int(it.get("end_line") or it.get("line") or 0),
            "kind": ikind,
            "name": iname,
            "context": str(it.get("context") or ""),
            "vis": str(it.get("vis") or "private"),
        }
        if it.get("enclosing") and ikind != "impl":
            entry["enclosing"] = it["enclosing"]
        if it.get("attrs"):
            entry["attrs"] = list(it["attrs"])
        entries.append(entry)

    if kind in ("", "use"):
        grouped_reexports: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for rx in getattr(pf, "reexports", ()) or ():
            if rx.get("vis") == "private":
                continue
            rline = int(rx.get("line") or 0)
            rraw = str(rx.get("reexport") or "").strip()
            if rraw:
                grouped_reexports.setdefault((rline, rraw), []).append(rx)
        clean_q = query.strip().removeprefix("r#")
        for (rline, rraw), group in grouped_reexports.items():
            use_body = rraw
            for prefix in ("pub(crate) use ", "pub(super) use ", "pub(in ", "pub use "):
                if use_body.startswith(prefix):
                    if prefix == "pub(in ":
                        idx = use_body.find(") use ")
                        if idx >= 0:
                            use_body = use_body[idx + 6 :]
                    else:
                        use_body = use_body[len(prefix) :]
                    break
            use_body = use_body.rstrip(";").strip()
            matched = not clean_q or _matches_name(query, "use", use_body, exact) or any(
                (
                    str(rx.get("exported_name") or "").removeprefix("r#") == clean_q
                    or str(rx.get("target") or "").split("::")[-1].removeprefix("r#") == clean_q
                )
                if exact
                else (
                    clean_q in str(rx.get("exported_name") or "")
                    or clean_q in str(rx.get("target") or "")
                )
                for rx in group
            )
            if not matched:
                continue
            entries.append({
                "path": rel_path,
                "line": rline,
                "kind": "use",
                "name": use_body,
                "context": rraw,
                "vis": str(group[0].get("vis") or "pub"),
            })

    entries.sort(key=lambda e: (e["line"], e["kind"], e["name"]))
    return entries


def _ast_call_sites_in_file(
    file_path: Path,
    rel_path: str,
    name: str,
    *,
    exact: bool = False,
    exclude_tests: bool = False,
) -> list[dict[str, Any]]:
    parser_mod = _loader.load_locate_module("ckg/ast_parser.py")
    try:
        source_bytes = file_path.read_bytes()
    except OSError:
        return []
    source_text = source_bytes.decode("utf-8", errors="replace")
    clean_q = name.strip().removeprefix("r#")
    if not clean_q:
        return []

    tree = parser_mod._get_parser().parse(source_bytes)
    lines = source_text.splitlines()
    hits: list[dict[str, Any]] = []
    seen_lines: set[int] = set()

    def _name_matches(raw_name: str | None) -> bool:
        if not raw_name:
            return False
        cand = raw_name.removeprefix("r#")
        leaf = cand.split("::")[-1].removeprefix("r#")
        if exact:
            return leaf == clean_q or cand == clean_q
        return clean_q in leaf or clean_q in cand

    def _record_line(line_no: int) -> None:
        if line_no <= 0 or line_no in seen_lines or line_no > len(lines):
            return
        seen_lines.add(line_no)
        hits.append({"path": rel_path, "line": line_no, "context": lines[line_no - 1].strip()})

    def _scan_token_tree(tt: Any) -> None:
        ch = tt.children
        n = len(ch)
        i = 0
        while i < n:
            c = ch[i]
            ct = c.type
            if ct == "token_tree":
                _scan_token_tree(c)
            elif ct in ("identifier", "type_identifier"):
                txt = parser_mod._node_text(source_bytes, c)
                nxt_i = i + 1
                if nxt_i + 1 < n and ch[nxt_i].type == "::" and ch[nxt_i + 1].type == "<":
                    ang_d = 0
                    k = nxt_i + 1
                    while k < n:
                        kt = ch[k].type
                        if kt == "<":
                            ang_d += 1
                        elif kt == ">":
                            ang_d -= 1
                            if ang_d == 0:
                                nxt_i = k + 1
                                break
                        k += 1
                nxt = ch[nxt_i] if nxt_i < n else None
                if nxt is not None and nxt.type == "token_tree" and parser_mod._node_text(source_bytes, nxt).startswith("("):
                    if _name_matches(txt):
                        _record_line(c.start_point.row + 1)
                elif nxt is not None and nxt.type == "!" and nxt_i + 1 < n and ch[nxt_i + 1].type == "token_tree":
                    if _name_matches(txt):
                        _record_line(c.start_point.row + 1)
            i += 1

    def _walk(node: Any, in_test: bool) -> None:
        pending_test = in_test
        for child in node.children:
            ctype = child.type
            if ctype == "attribute_item":
                attr_txt = parser_mod._format_attr_text(source_bytes, child)
                if parser_mod._RUNNABLE_TEST_ATTR_RE.match(attr_txt) or parser_mod._CFG_TEST_ATTR_RE.match(attr_txt):
                    pending_test = True
                continue
            if not child.is_named:
                if ctype == ";":
                    pending_test = in_test
                continue
            child_in_test = pending_test
            if ctype == "mod_item":
                nm = child.child_by_field_name("name")
                if nm is not None and parser_mod._node_text(source_bytes, nm) == "tests":
                    child_in_test = True
            elif ctype == "function_item":
                nm = child.child_by_field_name("name")
                if nm is not None and parser_mod._node_text(source_bytes, nm).startswith("test_") and in_test:
                    child_in_test = True
            if exclude_tests and child_in_test and ctype in ("mod_item", "function_item", "impl_item", "struct_item", "enum_item"):
                pending_test = in_test
                continue
            if ctype == "call_expression":
                target_name = parser_mod._extract_call_target_name(child.child_by_field_name("function"), source_bytes)
                if _name_matches(target_name):
                    fn_node = child.child_by_field_name("function")
                    _record_line((fn_node.end_point.row if fn_node is not None else child.start_point.row) + 1)
            elif ctype == "macro_invocation":
                m_name = parser_mod._extract_macro_target_name(child.child_by_field_name("macro"), source_bytes)
                if _name_matches(m_name):
                    _record_line(child.start_point.row + 1)
                for mch in child.children:
                    if mch.type == "token_tree":
                        _scan_token_tree(mch)
                pending_test = in_test
                continue
            if child.children:
                _walk(child, child_in_test)
            pending_test = in_test

    _walk(tree.root_node, False)
    return hits


def find_rust_references(
    root: Path,
    name: str,
    target: Path | None = None,
    max_results: int = 100,
    exclude_tests: bool = False,
    callers_only: bool = False,
    mask_cache: dict | None = None,
    ckg: Any = None,
    exact: bool = False,
) -> tuple[list[dict], bool]:
    """Find call sites (via tree-sitter AST) or identifier references outside comments and strings."""
    if not callers_only:
        return _shared_find_rust_references(
            root, name=name, target=target, max_results=max_results,
            exclude_tests=exclude_tests, callers_only=False, mask_cache=mask_cache,
        )
    root_res = Path(root).resolve()
    search_target = (target or root_res).resolve()
    clean_q = name.strip().removeprefix("r#")
    if not clean_q:
        return [], False
    graph = _load_ckg_graph(root_res, ckg)
    files = _collect_rs_files(root_res, search_target, exclude_tests=exclude_tests)
    results: list[dict[str, Any]] = []
    for fpath in files:
        pf = graph.get_parsed_file(fpath)
        if pf is None:
            continue
        has_edge = any(
            (not (exclude_tests and ce.get("is_test")))
            and (
                (ce.get("callee", "").split("::")[-1].removeprefix("r#") == clean_q or ce.get("callee", "") == clean_q)
                if exact
                else (clean_q in str(ce.get("callee") or ""))
            )
            for ce in pf.call_edges
        )
        has_val_init = any(
            not (exclude_tests and it.get("is_test")) and it.get("kind") in ("const", "static")
            for it in pf.items
        )
        if not has_edge and not has_val_init:
            continue
        rel = fpath.resolve().relative_to(root_res).as_posix()
        for hit in _ast_call_sites_in_file(fpath, rel, clean_q, exact=exact, exclude_tests=exclude_tests):
            results.append(hit)
            if len(results) > max_results:
                return results[:max_results], True
    return results, False


def make_rust_symbols_tool(root, resolve_path, ckg: Any = None, *, allow_ckg: bool = True):
    if not allow_ckg:
        return _shared.make_rust_symbols_tool(root, resolve_path)
    mask_cache = {}
    root_res = Path(root).resolve()
    graph_holder = [ckg]

    def _get_graph():
        if graph_holder[0] is None:
            graph_holder[0] = _load_ckg_graph(root_res)
        return graph_holder[0]

    @tool
    def rust_symbols(
        name: str = "",
        kind: str = "",
        path: str = ".",
        max_results: int = 100,
        exact: bool = False,
        exclude_tests: bool = False,
        outline: bool = False,
        callers: bool = False,
        references: bool = False,
    ) -> str:
        """Find Rust definitions, callers, or identifier references in repository-relative path.

        Default mode searches definitions (kinds: fn, struct, enum, trait, impl, mod, union, type, const, static, macro, use).
        Returns item kind, name, visibility (pub/pub(crate)/private), enclosing impl/trait signature, and derive/cfg attributes when applicable.
        Set exact=True for exact identifier matches; exclude_tests=True to skip tests/ and benches/.
        Set outline=True for an ordered structural summary of all definitions in target path/file.
        Set callers=True with a symbol name to find AST call sites (excluding the fn definition itself).
        Set references=True with a symbol name to find all non-comment/non-string identifier occurrences.
        """
        try:
            if callers and references:
                raise ValueError("Select at most one of callers and references")
            if (callers or references) and not name.strip():
                raise ValueError("Provide a symbol name when searching callers or references")
            if not 1 <= max_results <= 500:
                raise ValueError("max_results must be between 1 and 500")
            target = resolve_path(path)
            if not target.exists():
                raise ValueError("Path does not exist")

            graph = _get_graph()
            if callers or references:
                results, truncated = find_rust_references(
                    root_res,
                    name=name,
                    target=target,
                    max_results=max_results,
                    exclude_tests=exclude_tests,
                    callers_only=callers,
                    mask_cache=mask_cache,
                    ckg=graph,
                    exact=exact,
                )
                return json.dumps({
                    "method": "tree_sitter_ckg" if callers else "text_approximation",
                    "mode": "callers" if callers else "references",
                    "results": results,
                    "truncated": truncated,
                }, ensure_ascii=False)

            kinds = {"fn", "struct", "enum", "trait", "impl", "mod", "union", "type", "const", "static", "macro", "use"}
            if kind and kind not in kinds:
                raise ValueError("Unknown kind; use fn, struct, enum, trait, impl, mod, union, type, const, static, macro, or use")

            files = _collect_rs_files(root_res, target, exclude_tests=exclude_tests)
            matches: list[dict[str, Any]] = []
            for file in files:
                pf = graph.get_parsed_file(file)
                if pf is None:
                    continue
                rel = file.resolve().relative_to(root_res).as_posix()
                for entry in _ckg_file_entries(pf, rel, kind=kind, query=name, exact=exact, exclude_tests=exclude_tests):
                    matches.append(entry)
                    if len(matches) > max_results:
                        res = matches[:max_results]
                        if outline:
                            return json.dumps({"outline": res, "truncated": True}, ensure_ascii=False)
                        return json.dumps({"method": "tree_sitter_ckg", "results": res, "truncated": True}, ensure_ascii=False)
            if outline:
                return json.dumps({"outline": matches, "truncated": False}, ensure_ascii=False)
            return json.dumps({"method": "tree_sitter_ckg", "results": matches, "truncated": False}, ensure_ascii=False)
        except (OSError, ValueError) as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    return rust_symbols


def lookup_symbol_details(
    root: Path,
    name: str,
    kind: str = "",
    exact: bool = True,
    max_results: int = 5,
    exclude_tests: bool = True,
    mask_cache: dict | None = None,
    priority_dir: Path | None = None,
    deadline: float | None = None,
    ckg: Any = None,
) -> list[dict]:
    """Search for exact or fuzzy symbol definitions via CKG AST cache when available."""
    if ckg is None:
        return _shared_lookup_symbol_details(
            root, name, kind=kind, exact=exact, max_results=max_results,
            exclude_tests=exclude_tests, mask_cache=mask_cache, priority_dir=priority_dir, deadline=deadline,
        )
    root_res = Path(root).resolve()
    clean_name = name.strip().removeprefix("r#")
    if not clean_name:
        return []
    files = _sort_files_by_priority(
        _collect_rs_files(root_res, root_res, exclude_tests=exclude_tests, max_file_bytes=_MAX_WIDE_SCAN_BYTES),
        root_res,
        priority_dir,
    )
    prio_resolved = Path(priority_dir).resolve() if priority_dir is not None else None
    matches: list[dict[str, Any]] = []
    for fpath in files:
        if deadline is not None and time.monotonic() >= deadline:
            break
        pf = ckg.get_parsed_file(fpath)
        if pf is None:
            continue
        matches.extend(_ckg_file_entries(
            pf, pf.rel_path, kind=kind, query=clean_name, exact=exact, exclude_tests=exclude_tests,
        ))
        if len(matches) >= max_results * 3:
            break
        if prio_resolved is not None and len(matches) >= max_results:
            try:
                if not fpath.resolve().is_relative_to(prio_resolved):
                    break
            except Exception:
                pass

    def _match_priority(m: dict[str, Any]):
        kind_prio = 0 if m["kind"] in ("struct", "enum", "trait", "fn", "type", "const", "mod", "union") else 1
        path_prio = 0 if m["path"].startswith("src/") else 1
        return (kind_prio, path_prio, m["path"], m["line"])

    matches.sort(key=_match_priority)
    return matches[:max_results]


def find_trait_implementations(
    root: Path,
    trait_name: str,
    max_results: int = 3,
    mask_cache: dict | None = None,
    priority_dir: Path | None = None,
    deadline: float | None = None,
    ckg: Any = None,
) -> list[dict]:
    """Find existing 'impl ... Trait for ...' blocks via CKG AST cache when available."""
    if ckg is None:
        return _shared_find_trait_implementations(
            root, trait_name, max_results=max_results,
            mask_cache=mask_cache, priority_dir=priority_dir, deadline=deadline,
        )
    root_res = Path(root).resolve()
    clean_trait = trait_name.strip().removeprefix("r#")
    if not clean_trait:
        return []
    files = _collect_rs_files(root_res, root_res, exclude_tests=True, priority_dir=priority_dir, max_file_bytes=_MAX_WIDE_SCAN_BYTES)
    matches: list[dict[str, Any]] = []
    for fpath in files:
        if deadline is not None and time.monotonic() >= deadline:
            break
        pf = ckg.get_parsed_file(fpath)
        if pf is None:
            continue
        for ib in getattr(pf, "impl_blocks", ()) or ():
            if ib.get("is_test"):
                continue
            tr = str(ib.get("trait") or "").split("::")[-1].removeprefix("r#")
            if tr == clean_trait:
                matches.append({
                    "path": pf.rel_path,
                    "line": int(ib.get("line") or 0),
                    "header": str(ib.get("header") or ""),
                })
                if len(matches) >= max_results:
                    return matches
    return matches


def find_reexports(
    root: Path,
    symbol_name: str,
    max_results: int = 3,
    mask_cache: dict | None = None,
    priority_dir: Path | None = None,
    deadline: float | None = None,
    ckg: Any = None,
) -> list[dict]:
    """Find 'pub use ...::<symbol>' re-exports via CKG AST cache when available."""
    if ckg is None:
        return _shared_find_reexports(
            root, symbol_name, max_results=max_results,
            mask_cache=mask_cache, priority_dir=priority_dir, deadline=deadline,
        )
    root_res = Path(root).resolve()
    clean_name = symbol_name.strip().removeprefix("r#")
    if not clean_name:
        return []
    files = _collect_rs_files(root_res, root_res, exclude_tests=True, priority_dir=priority_dir, max_file_bytes=_MAX_WIDE_SCAN_BYTES)
    matches: list[dict[str, Any]] = []
    for fpath in files:
        if deadline is not None and time.monotonic() >= deadline:
            break
        pf = ckg.get_parsed_file(fpath)
        if pf is None:
            continue
        for rx in getattr(pf, "reexports", ()) or ():
            if rx.get("vis") == "private":
                continue
            exp_name = str(rx.get("exported_name") or "").removeprefix("r#")
            target_leaf = str(rx.get("target") or "").split("::")[-1].removeprefix("r#")
            rraw = str(rx.get("reexport") or "")
            if exp_name == clean_name or target_leaf == clean_name or (exp_name == "*" and clean_name in rraw):
                matches.append({
                    "path": pf.rel_path,
                    "line": int(rx.get("line") or 0),
                    "reexport": rraw,
                })
                if len(matches) >= max_results:
                    return matches
    return matches
