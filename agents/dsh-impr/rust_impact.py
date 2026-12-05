"""Derive producer->consumer impact surfaces from the Rust Code Knowledge Graph.

The repair agents need a deterministic, machine-readable blast-radius view whenever
production code changes: which symbols were modified, which other files consume
them, and which trait impls / match arms may now be stale. This module turns the
parsed CKG into that compact view so agents stop re-discovering it via ad-hoc grep.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


_IMPACT_SYMBOL_KINDS = ("fn", "struct", "enum", "trait", "type", "const", "static", "macro")
_DECL_PREFIX_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:impl\b|trait\b|struct\b|enum\b|union\b|mod\b|type\b)"
)


def _item_to_changed_symbol(item: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": item.get("name", ""),
        "kind": item.get("kind", ""),
        "line": item.get("line", 0),
        "vis": item.get("vis", ""),
        "enclosing": item.get("enclosing", ""),
    }
    if "has_body" in item:
        out["has_body"] = bool(item.get("has_body"))
    if item.get("kind") == "macro":
        out["is_macro_export"] = bool(item.get("is_macro_export"))
    if item.get("kind") == "trait" and item.get("header_end_line"):
        out["header_end_line"] = int(item.get("header_end_line") or item.get("line") or 0)
    return out


def _changed_symbols(ckg: Any, rel_path: str) -> list[dict[str, Any]]:
    """Return the non-test items defined in a changed file."""
    try:
        parsed = ckg.get_parsed_file((ckg.root / rel_path).resolve())
    except Exception:
        parsed = None
    if parsed is None:
        return []
    return [
        _item_to_changed_symbol(item)
        for item in parsed.items
        if not item.get("is_test") and item.get("kind") in _IMPACT_SYMBOL_KINDS
    ]


def _changed_symbols_for_lines(ckg: Any, rel_path: str, line_numbers: list[int]) -> list[dict[str, Any]]:
    """Return the non-test items in a changed file that enclose any of the changed lines.

    When the changed line numbers are known, default trait method bodies (has_body=True)
    must not attribute changes to the enclosing trait declaration itself.
    """
    try:
        parsed = ckg.get_parsed_file((ckg.root / rel_path).resolve())
    except Exception:
        parsed = None
    if parsed is None:
        return []
    default_trait_fn_spans = [
        (int(it.get("line", 0) or 0), int(it.get("end_line", it.get("line", 0)) or 0))
        for it in parsed.items
        if not it.get("is_test")
        and it.get("kind") == "fn"
        and it.get("has_body")
        and "trait " in str(it.get("enclosing") or "")
    ]
    out: list[dict[str, Any]] = []
    for item in parsed.items:
        if item.get("is_test"):
            continue
        if item.get("kind") not in _IMPACT_SYMBOL_KINDS:
            continue
        start = int(item.get("line", 0) or 0)
        end = int(item.get("end_line", start) or start)
        if not any(start <= number <= end for number in line_numbers):
            continue
        if item.get("kind") == "trait":
            header_end = int(item.get("header_end_line") or start)
            hits_contract = any(
                start <= number <= header_end
                or (
                    start <= number <= end
                    and not any(fs <= number <= fe for fs, fe in default_trait_fn_spans)
                )
                for number in line_numbers
            )
            if not hits_contract:
                continue
        out.append(_item_to_changed_symbol(item))
    return out


def _iter_parsed(ckg: Any, *, exclude_tests: bool = True) -> list[Any]:
    if ckg is None:
        return []
    if hasattr(ckg, "iter_parsed_files"):
        return ckg.iter_parsed_files(exclude_tests=exclude_tests)
    if hasattr(ckg, "_all_parsed"):
        return ckg._all_parsed(exclude_tests=exclude_tests)
    return []


def _consumers_of(ckg: Any, symbol: str, exclude_paths: set[str], limit: int = 12) -> list[dict[str, Any]]:
    """Find non-test call sites that consume `symbol`."""
    try:
        all_files = _iter_parsed(ckg, exclude_tests=True)
    except Exception:
        return []
    consumers: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for parsed in all_files:
        if parsed.rel_path in exclude_paths:
            continue
        for edge in parsed.call_edges:
            if edge.get("is_test"):
                continue
            callee = str(edge.get("callee", ""))
            base = callee.split("::")[-1]
            if base != symbol and callee != symbol:
                continue
            key = (edge.get("caller_path", ""), int(edge.get("caller_line", 0)))
            if key in seen:
                continue
            seen.add(key)
            consumers.append({
                "path": edge.get("caller_path", ""),
                "line": edge.get("caller_line", 0),
                "caller": edge.get("caller", ""),
                "enclosing": edge.get("caller_enclosing", ""),
                "call": callee,
            })
            if len(consumers) >= limit:
                return consumers
    return consumers


def _consumer_symbols(ckg: Any, symbols: list[str], exclude_paths: set[str], limit: int = 12) -> list[dict[str, Any]]:
    """Find non-test call sites consuming any of `symbols` in one repository scan."""
    try:
        all_files = _iter_parsed(ckg, exclude_tests=True)
    except Exception:
        return []
    wanted = {s for s in symbols if s}
    if not wanted:
        return []
    consumers: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for parsed in all_files:
        if parsed.rel_path in exclude_paths:
            continue
        for edge in parsed.call_edges:
            if edge.get("is_test"):
                continue
            callee = str(edge.get("callee", ""))
            base = callee.split("::")[-1]
            if base not in wanted and callee not in wanted:
                continue
            key = (edge.get("caller_path", ""), int(edge.get("caller_line", 0)))
            if key in seen:
                continue
            seen.add(key)
            consumers.append({
                "path": edge.get("caller_path", ""),
                "line": edge.get("caller_line", 0),
                "caller": edge.get("caller", ""),
                "enclosing": edge.get("caller_enclosing", ""),
                "call": callee,
            })
            if len(consumers) >= limit:
                return consumers
    return consumers


def _trait_impl_surfaces(ckg: Any, symbol: str, limit: int = 10) -> list[dict[str, Any]]:
    """Return trait/impl blocks that mention the symbol (likely match-arm or impl sites)."""
    try:
        all_files = _iter_parsed(ckg, exclude_tests=True)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for parsed in all_files:
        for block in parsed.impl_blocks:
            if block.get("is_test"):
                continue
            blob = " ".join(str(block.get(k, "")) for k in ("trait", "for_type", "context", "header"))
            if symbol and symbol in blob:
                out.append({
                    "path": parsed.rel_path,
                    "line": block.get("line", 0),
                    "trait": block.get("trait", ""),
                    "for_type": block.get("for_type", ""),
                    "context": str(block.get("context", ""))[:200],
                })
                if len(out) >= limit:
                    return out
    return out


def _trait_impl_surfaces_many(ckg: Any, symbols: list[str], limit: int = 10) -> list[dict[str, Any]]:
    """Return trait/impl blocks referencing any of `symbols` in one repository scan."""
    try:
        all_files = _iter_parsed(ckg, exclude_tests=True)
    except Exception:
        return []
    wanted = {s for s in symbols if s}
    if not wanted:
        return []
    out: list[dict[str, Any]] = []
    for parsed in all_files:
        for block in parsed.impl_blocks:
            if block.get("is_test"):
                continue
            blob = " ".join(str(block.get(k, "")) for k in ("trait", "for_type", "context", "header"))
            hit = next((s for s in wanted if s and s in blob), None)
            if hit is None:
                continue
            out.append({
                "path": parsed.rel_path,
                "line": block.get("line", 0),
                "trait": block.get("trait", ""),
                "for_type": block.get("for_type", ""),
                "context": str(block.get("context", ""))[:200],
            })
            if len(out) >= limit:
                return out
    return out


def _enum_match_consumers(
    ckg: Any,
    files: list[dict[str, Any]],
    exclude_paths: set[str],
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Find cross-file `match` sites consuming edited enums or enums in edited function signatures."""
    try:
        all_files = _iter_parsed(ckg, exclude_tests=True)
    except Exception:
        return []

    enum_defs: dict[str, list[tuple[str, set[str]]]] = {}
    fn_sigs: dict[tuple[str, int, str], str] = {}
    for parsed in all_files:
        for item in parsed.items:
            if item.get("is_test"):
                continue
            kind = item.get("kind")
            name = str(item.get("name") or "").removeprefix("r#")
            if not name:
                continue
            if kind == "enum":
                enum_defs.setdefault(name, []).append(
                    (parsed.rel_path, {str(v) for v in (item.get("variants") or ()) if v})
                )
            elif kind == "fn":
                fn_sigs[(parsed.rel_path, int(item.get("line") or 0), name)] = str(item.get("context") or "")

    if not enum_defs:
        return []

    target_enums: dict[str, tuple[str, set[str]]] = {}
    for entry in files:
        rel = entry.get("path", "")
        for sym in entry.get("symbols", ()):
            sname = str(sym.get("name") or "").removeprefix("r#")
            skind = sym.get("kind")
            if skind == "enum" and sname in enum_defs:
                cands = enum_defs[sname]
                chosen = next((c for c in cands if c[0] == rel), cands[0])
                target_enums[sname] = chosen
            elif skind == "fn":
                sig = fn_sigs.get((rel, int(sym.get("line") or 0), sname), "")
                if sig:
                    for tok in _IDENT_RE.findall(sig):
                        if tok in enum_defs and tok not in target_enums:
                            cands = enum_defs[tok]
                            chosen = next((c for c in cands if c[0] == rel), cands[0])
                            target_enums[tok] = chosen

    if not target_enums:
        return []

    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()
    for parsed in all_files:
        if parsed.rel_path in exclude_paths:
            continue
        for ms in getattr(parsed, "match_sites", ()):
            if ms.get("is_test"):
                continue
            pat_types = set(ms.get("pattern_types") or ())
            pat_idents = set(ms.get("pattern_idents") or ())
            fn_types = set(ms.get("fn_type_refs") or ())
            scrut = set(ms.get("scrutinee_tokens") or ())
            for ename, (prod_path, evariants) in target_enums.items():
                var_hits = evariants & pat_idents
                matched = (
                    (ename in pat_types)
                    or (len(var_hits) >= 2)
                    or (
                        len(var_hits) >= 1
                        and (ename in fn_types or any(ename.lower() in s.lower() for s in scrut))
                    )
                )
                if not matched:
                    continue
                ln = int(ms["wildcard_line"] if (ms.get("has_wildcard") and ms.get("wildcard_line")) else ms.get("line") or 0)
                key = (parsed.rel_path, ln, ename)
                if key in seen:
                    continue
                seen.add(key)
                out.append({
                    "path": parsed.rel_path,
                    "line": ln,
                    "caller": ms.get("fn_name") or "",
                    "enclosing": "",
                    "call": f"match {ename}",
                    "kind": "enum_match",
                    "wildcard_match": bool(ms.get("has_wildcard")),
                    "producer_symbol": ename,
                    "producer_path": prod_path,
                })
                if len(out) >= limit:
                    return out
    out.sort(key=lambda c: (0 if c.get("wildcard_match") else 1, c.get("path", ""), int(c.get("line") or 0)))
    return out


def _struct_literal_consumers(
    ckg: Any,
    files: list[dict[str, Any]],
    exclude_paths: set[str],
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Find cross-file struct literal / field destructuring sites for edited `pub struct` defs."""
    target_structs: dict[str, str] = {}
    for entry in files:
        rel = entry.get("path", "")
        for sym in entry.get("symbols", ()):
            if sym.get("kind") == "struct" and str(sym.get("vis") or "").startswith("pub"):
                sname = str(sym.get("name") or "").removeprefix("r#")
                if sname and sname not in target_structs:
                    target_structs[sname] = rel
    if not target_structs:
        return []
    try:
        all_files = _iter_parsed(ckg, exclude_tests=True)
    except Exception:
        return []

    lit_pats = {
        sname: (
            re.compile(rf"\b{re.escape(sname)}\s*\{{"),
            re.compile(rf"\b(?:impl|for|struct|enum|trait|union)\b[^;\n]*\b{re.escape(sname)}\s*\{{"),
        )
        for sname in target_structs
    }
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()
    for parsed in all_files:
        if parsed.rel_path in exclude_paths:
            continue
        prod_items = [
            it for it in getattr(parsed, "items", ())
            if not it.get("is_test") and it.get("kind") in ("fn", "const", "static")
        ]
        if not prod_items:
            continue
        type_hits = {
            sname for sname in target_structs
            if any(sname in (it.get("type_refs") or ()) for it in prod_items)
        }
        if not type_hits:
            continue
        try:
            src_lines = (ckg.root / parsed.rel_path).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for it in prod_items:
            s_ln = max(1, int(it.get("line") or 1))
            e_ln = min(len(src_lines), int(it.get("end_line") or s_ln))
            for ln_no in range(s_ln, e_ln + 1):
                clean_ln = src_lines[ln_no - 1].split("//", 1)[0]
                if not clean_ln.strip() or _DECL_PREFIX_RE.match(clean_ln):
                    continue
                for sname in type_hits:
                    lit_re, decl_re = lit_pats[sname]
                    if lit_re.search(clean_ln) and not decl_re.search(clean_ln):
                        key = (parsed.rel_path, ln_no, sname)
                        if key in seen:
                            continue
                        seen.add(key)
                        out.append({
                            "path": parsed.rel_path,
                            "line": ln_no,
                            "caller": str(it.get("name") or ""),
                            "enclosing": str(it.get("enclosing") or ""),
                            "call": f"{sname} {{ ... }}",
                            "kind": "struct_literal",
                            "producer_symbol": sname,
                            "producer_path": target_structs[sname],
                        })
                        if len(out) >= limit:
                            return out
    return out


def build_impact_surface(
    ckg: Any,
    changed_paths: list[str],
    *,
    max_consumers: int = 12,
    max_symbols_per_file: int = 8,
    changed_lines: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Build the producer->consumer impact surface for a set of changed production files."""
    if ckg is None or not changed_paths:
        return {"files": [], "consumers": [], "trait_impls": [], "cross_file": False}
    rels = [p for p in changed_paths if p and p.endswith(".rs")]
    files: list[dict[str, Any]] = []
    consumers: list[dict[str, Any]] = []
    impls: list[dict[str, Any]] = []
    for rel in rels[:12]:
        line_numbers = (changed_lines or {}).get(rel) or []
        symbols = (
            _changed_symbols_for_lines(ckg, rel, line_numbers)
            if line_numbers else _changed_symbols(ckg, rel)
        )
        top = symbols[:max_symbols_per_file]
        files.append({
            "path": rel,
            "symbols": top,
            "symbol_count": len(symbols),
        })
    sym_def_path = {
        sym.get("name", ""): entry.get("path", "")
        for entry in files
        for sym in entry.get("symbols", [])
        if sym.get("name")
    }
    names = [
        sym.get("name", "")
        for entry in files
        for sym in entry.get("symbols", [])
        if sym.get("name") and not str(sym.get("name")).startswith("__")
    ]
    if names:
        for consumer in _consumer_symbols(ckg, names, exclude_paths=set(rels), limit=max_consumers):
            base = consumer.get("call", "").split("::")[-1]
            consumer["producer_symbol"] = base
            consumer["producer_path"] = sym_def_path.get(base, consumer.get("path", ""))
            consumers.append(consumer)
        for impl in _trait_impl_surfaces_many(ckg, names):
            impl["producer_symbol"] = next(
                (s for s in names if s and s in " ".join(str(impl.get(k, "")) for k in ("trait", "for_type", "context", "header"))),
                "",
            )
            impls.append(impl)
    consumers.extend(_enum_match_consumers(ckg, files, exclude_paths=set(rels), limit=max_consumers))
    consumers.extend(_struct_literal_consumers(ckg, files, exclude_paths=set(rels), limit=max_consumers))
    seen_c: set[tuple[str, int, str]] = set()
    unique_consumers = []
    for item in consumers:
        key = (item.get("path", ""), int(item.get("line", 0)), item.get("producer_symbol", ""))
        if key in seen_c:
            continue
        seen_c.add(key)
        unique_consumers.append(item)
    unique_consumers.sort(
        key=lambda c: (0 if c.get("wildcard_match") else 1, 0 if c.get("kind") == "enum_match" else 1)
    )
    seen_i: set[tuple[str, int, str]] = set()
    unique_impls = []
    for item in impls:
        key = (item.get("path", ""), int(item.get("line", 0)), item.get("producer_symbol", ""))
        if key in seen_i:
            continue
        seen_i.add(key)
        unique_impls.append(item)
    type_or_trait_syms = {
        sym.get("name", "")
        for entry in files
        for sym in entry.get("symbols", [])
        if sym.get("name") and sym.get("kind") in ("trait", "struct", "enum")
    }
    impl_consumer_paths = {
        i.get("path", "")
        for i in unique_impls
        if i.get("path")
        and i.get("path") not in rels
        and (
            i.get("producer_symbol") in type_or_trait_syms
            or i.get("trait", "").split("::")[-1] in type_or_trait_syms
            or i.get("for_type", "").split("::")[-1].split("<")[0].strip() in type_or_trait_syms
        )
    }
    consumer_paths = sorted(
        {c.get("path", "") for c in unique_consumers if c.get("path")} | impl_consumer_paths
    )
    return {
        "files": files,
        "consumers": unique_consumers[: max_consumers * 2],
        "trait_impls": unique_impls[: max_consumers],
        "consumer_paths": consumer_paths,
        "cross_file": bool(consumer_paths),
    }


def format_impact_surface(surface: dict[str, Any], *, max_chars: int = 4000) -> str:
    """Render the impact surface as a compact agent-readable block."""
    if not surface or not surface.get("files"):
        return ""
    lines: list[str] = ["CKG Impact Surface (producer -> consumer, derived from the parsed code graph):"]
    for entry in surface.get("files", []):
        syms = entry.get("symbols", [])
        names = ", ".join(
            f"{s.get('name')}({s.get('kind')}, line {s.get('line')})" for s in syms[:6] if s.get("name")
        )
        if names:
            lines.append(f"- Modified {entry.get('path')}: {names}")
    consumers = surface.get("consumers") or []
    if consumers:
        lines.append("Consumers that may need synchronized updates:")
        for item in consumers[:12]:
            if item.get("kind") == "enum_match":
                hazard = (
                    " [WILDCARD '_' hazard — verify new/modified variants do not silently fall into '_']"
                    if item.get("wildcard_match") else ""
                )
                lines.append(
                    f"  * {item.get('path')}:{item.get('line')} {item.get('caller')}() "
                    f"matches enum {item.get('producer_symbol')}{hazard} (producer {item.get('producer_path')})"
                )
            else:
                lines.append(
                    f"  * {item.get('path')}:{item.get('line')} {item.get('caller')}() "
                    f"calls {item.get('producer_symbol')} (producer {item.get('producer_path')})"
                )
    impls = surface.get("trait_impls") or []
    if impls:
        lines.append("Trait/impl or match-arm sites referencing modified symbols:")
        for item in impls[:8]:
            lines.append(
                f"  * {item.get('path')}:{item.get('line')} "
                f"impl {item.get('trait') or '?'} for {item.get('for_type') or '?'} "
                f"(references {item.get('producer_symbol')})"
            )
    if surface.get("cross_file"):
        lines.append(
            "Cross-file impact detected: verify every listed consumer handles the new producer output "
            "before submitting."
        )
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... (impact surface truncated)"
    return text


def detect_impact_triggers(surface: dict[str, Any]) -> list[str]:
    """Return human-readable triggers that justify cross-file verification."""
    triggers: list[str] = []
    consumers = surface.get("consumers") or []
    impls = surface.get("trait_impls") or []
    if consumers:
        paths = sorted({c.get("path", "") for c in consumers if c.get("path")})
        triggers.append(
            "producer->consumer cross-file impact on: " + ", ".join(paths[:6])
        )
    if impls:
        triggers.append(
            "trait/impl or match-arm sites may be stale: "
            + ", ".join(f"{i.get('path')}:{i.get('line')}" for i in impls[:6])
        )
    return triggers


_CONTRACT_PANIC_RE = re.compile(
    r'(?:panic!\s*\(|assert!\s*\(|assert_eq!\s*\(|assert_ne!\s*\(|\bexpect\s*\(|#\[should_panic[^]]*\])'
)


def collect_sibling_contracts(
    ckg: Any,
    target_symbols: list[str],
    *,
    exclude_paths: set[str] | None = None,
    max_entries: int = 5,
) -> dict[str, Any]:
    """Extract panic/assert contract patterns from sibling impls and existing tests."""
    if ckg is None or not target_symbols:
        return {"sibling_impls": [], "test_contracts": []}
    wanted = {
        str(s).split("::")[-1].removeprefix("r#")
        for s in target_symbols
        if str(s).strip() and len(str(s).split("::")[-1]) >= 3
    }
    if not wanted:
        return {"sibling_impls": [], "test_contracts": []}
    try:
        all_files = _iter_parsed(ckg, exclude_tests=False)
    except Exception:
        return {"sibling_impls": [], "test_contracts": []}

    excluded = {p.replace("\\", "/") for p in (exclude_paths or ())}
    file_lines_cache: dict[str, list[str]] = {}

    def _get_lines(rel_path: str) -> list[str]:
        if rel_path not in file_lines_cache:
            try:
                fpath = (ckg.root / rel_path).resolve()
                file_lines_cache[rel_path] = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                file_lines_cache[rel_path] = []
        return file_lines_cache[rel_path]

    sibling_impls: list[dict[str, Any]] = []
    test_contracts: list[dict[str, Any]] = []
    seen_sib: set[tuple[str, int]] = set()
    seen_tst: set[tuple[str, int]] = set()

    for parsed in all_files:
        rel = parsed.rel_path.replace("\\", "/")
        is_test_file = rel.startswith("tests/") or "/tests/" in rel or rel.endswith(("_test.rs", "tests.rs"))
        for item in parsed.items:
            if item.get("kind") != "fn":
                continue
            name = str(item.get("name") or "").removeprefix("r#")
            start = int(item.get("line") or 0)
            end = min(int(item.get("end_line") or start), start + 80)
            if start <= 0:
                continue

            if not item.get("is_test") and not is_test_file:
                if name not in wanted or rel in excluded:
                    continue
                key = (rel, start)
                if key in seen_sib or len(sibling_impls) >= max_entries:
                    continue
                lines = _get_lines(rel)
                if not lines:
                    continue
                snippet_lines = lines[max(0, start - 1):min(len(lines), end)]
                clauses: list[str] = []
                for idx, ln in enumerate(snippet_lines):
                    if _CONTRACT_PANIC_RE.search(ln):
                        # Capture up to 2 lines if panic!/assert! wraps onto next line
                        block = " ".join(x.strip() for x in snippet_lines[idx:idx + 2])
                        if '"' in block:
                            clauses.append(block[:180])
                    if len(clauses) >= 2:
                        break
                if clauses:
                    seen_sib.add(key)
                    sibling_impls.append({
                        "path": rel,
                        "line": start,
                        "symbol": name,
                        "enclosing": str(item.get("enclosing") or "")[:100],
                        "clauses": clauses,
                    })
            else:
                if len(test_contracts) >= max_entries:
                    continue
                callees = {str(c).split("::")[-1].removeprefix("r#") for c in (item.get("callees") or ())}
                lines = _get_lines(rel)
                if not lines:
                    continue
                attr_start = max(0, start - 4)
                body_text = "\n".join(lines[attr_start:min(len(lines), end)])
                if not (callees & wanted) and not any(re.search(rf"\b{re.escape(w)}\s*\(", body_text) for w in wanted):
                    continue
                key = (rel, start)
                if key in seen_tst:
                    continue
                hints: list[str] = []
                for ln in lines[attr_start:min(len(lines), end)]:
                    st = ln.strip()
                    if "should_panic" in st or (any(w in st for w in wanted) and ("assert" in st or "panic" in st)):
                        hints.append(st[:180])
                    elif "should_panic" in body_text and '"' in st and ("panic!" in st or "expected" in st or "assert" in st):
                        hints.append(st[:180])
                    if len(hints) >= 2:
                        break
                if hints:
                    seen_tst.add(key)
                    test_contracts.append({
                        "path": rel,
                        "line": start,
                        "test_name": name,
                        "hints": hints,
                    })

    return {"sibling_impls": sibling_impls, "test_contracts": test_contracts}


def format_sibling_contracts(contracts: dict[str, Any] | None, *, max_chars: int = 1600) -> str:
    """Format sibling implementation panic/assert wording and existing test contracts."""
    if not contracts:
        return ""
    sibs = contracts.get("sibling_impls") or []
    tests = contracts.get("test_contracts") or []
    if not sibs and not tests:
        return ""
    lines: list[str] = ["Sibling & Existing Test Contracts (match established error/panic wording and invariants):"]
    for s in sibs:
        enc = f" in `{s['enclosing']}`" if s.get("enclosing") else ""
        lines.append(f"- {s['path']}:{s['line']} `{s['symbol']}`{enc}: {' | '.join(s['clauses'])}")
    for t in tests:
        lines.append(f"- {t['path']}:{t['line']} test `{t['test_name']}`: {' | '.join(t['hints'])}")
    out = "\n".join(lines)
    return out[:max_chars] + ("\n... (truncated)" if len(out) > max_chars else "")


def enum_match_consumers_for_defs(
    ckg: Any,
    defs: list[dict[str, Any]],
    *,
    exclude_paths: set[str] | None = None,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Public wrapper returning cross-file `match` consumers for enum/fn definition items."""
    if ckg is None or not defs:
        return []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in defs:
        if not isinstance(item, dict):
            continue
        if item.get("kind") in ("enum", "fn") and item.get("path"):
            grouped.setdefault(str(item["path"]), []).append(item)
    if not grouped:
        return []
    files_arg = [{"path": p, "symbols": syms} for p, syms in grouped.items()]
    return _enum_match_consumers(ckg, files_arg, exclude_paths=set(exclude_paths or ()), limit=limit)
