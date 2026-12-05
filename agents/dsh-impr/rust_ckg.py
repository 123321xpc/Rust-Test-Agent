"""Lightweight, zero-dependency Rust Code Knowledge Graph (CKG) and token-aware structural parser.

Supports:
- Rust lexical tokenization (comments, nested block comments, raw/byte/c strings, lifetimes vs chars)
- Structural extraction (mod, pub use re-exports, struct/enum/trait/type/impl/fn/macro)
- Accurate function body spans & #[test]/#[cfg(test)] separation
- Incremental per-file cache keyed by (mtime_ns, size)
- Neighborhood queries (definitions, public re-export paths, trait impls, callers, callees)
- Multi-chain candidate fault propagation paths along call/trait/re-export edges
"""

import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_core.tools import tool


def _load_sibling(filename: str):
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is not None and hasattr(loader, "load_locate_module"):
        return loader.load_locate_module(filename)
    mod_key = f"_locate_sibling_{Path(filename).stem}"
    cached = sys.modules.get(mod_key)
    if cached is not None:
        return cached
    target = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(mod_key, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load sibling module: {target}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_key] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_key, None)
        raise
    return mod


_lexer = _load_sibling("rust_lexer.py")
RustToken = _lexer.RustToken
tokenize_rust = _lexer.tokenize_rust
_SKIP_CALL_NAMES = _lexer._SKIP_CALL_NAMES
_STD_SKIP_TYPES = _lexer._STD_SKIP_TYPES


def has_non_ref_param_lifetime(sig: str, lt: str) -> bool:
    """Return True when lifetime `lt` is bound inside a non-reference parameter type (e.g. SavedAsset<'a, T>)."""
    m = re.search(r"\bfn\s+[A-Za-z_]\w*\s*<[^>]+>", sig or "")
    if not m:
        return False
    open_p = sig.find("(", m.end())
    if open_p < 0:
        return False
    depth = 0
    close_p = -1
    for idx in range(open_p, len(sig)):
        ch = sig[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_p = idx
                break
    params = sig[open_p + 1:close_p] if close_p > open_p else sig[open_p + 1:].split("->", 1)[0]
    stripped = re.sub(rf"&\s*{re.escape(lt)}\b(?:\s+mut\b)?", "", params)
    return bool(re.search(rf"{re.escape(lt)}\b", stripped))


def _find_matching(tokens: list[RustToken], open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(tokens)
    i = open_idx
    while i < n:
        t = tokens[i].text
        if t == open_ch:
            depth += 1
        elif t == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n - 1


def _find_matching_angles(tokens: list[RustToken], open_idx: int) -> int:
    depth = 0
    n = len(tokens)
    i = open_idx
    while i < n:
        t = tokens[i].text
        if t == "<":
            depth += 1
        elif t == ">":
            depth -= 1
            if depth == 0:
                return i
        elif t in ("{", ";"):
            return i - 1
        i += 1
    return open_idx


def _norm_snippet(source: str, start_off: int, end_off: int, limit: int = 240) -> str:
    txt = " ".join(source[start_off:end_off].split())
    return txt[:limit] if len(txt) > limit else txt


def _expand_use_tree(tokens: list[RustToken]) -> list[tuple[str, str]]:
    """Expand a Rust use token slice (after use, before semicolon) into [(full_path, exported_name)]."""
    def parse_group(idx: int, prefix: str) -> tuple[list[tuple[str, str]], int]:
        items: list[tuple[str, str]] = []
        n = len(tokens)
        while idx < n:
            if tokens[idx].text == "}":
                return items, idx + 1
            if tokens[idx].text == ",":
                idx += 1
                continue
            seg_parts: list[str] = []
            alias: str | None = None
            while idx < n and tokens[idx].text not in (",", "}", "{"):
                if tokens[idx].text == "as" and idx + 1 < n:
                    alias = tokens[idx + 1].text
                    idx += 2
                    break
                if tokens[idx].text != "::":
                    seg_parts.append(tokens[idx].text)
                idx += 1
            joined_seg = "::".join(seg_parts)
            full = f"{prefix}::{joined_seg}" if (prefix and joined_seg) else (prefix or joined_seg)
            if idx < n and tokens[idx].text == "{":
                sub_items, idx = parse_group(idx + 1, full)
                items.extend(sub_items)
            else:
                if joined_seg == "self":
                    base_name = prefix.split("::")[-1] if prefix else ""
                    items.append((prefix, alias or base_name))
                elif joined_seg == "*":
                    items.append((full, "*"))
                elif full:
                    base_name = full.split("::")[-1]
                    items.append((full, alias or base_name))
        return items, idx

    if not tokens:
        return []
    res, _ = parse_group(0, "")
    return res


def _derive_module_path(rel_posix: str) -> str:
    """Map repository-relative .rs path to an approximate crate-relative module path."""
    parts = list(Path(rel_posix).parts)
    if "src" in parts:
        idx = len(parts) - 1 - parts[::-1].index("src")
        sub = parts[idx + 1:]
    else:
        sub = parts
    if not sub:
        return "crate"
    stem_parts = list(sub)
    last = stem_parts[-1]
    if last in ("lib.rs", "main.rs"):
        stem_parts = stem_parts[:-1]
    elif last == "mod.rs":
        stem_parts = stem_parts[:-1]
    elif last.endswith(".rs"):
        stem_parts[-1] = last[:-3]
    clean = [p for p in stem_parts if p and p != "."]
    return "crate" + ("::" + "::".join(clean) if clean else "")


def _parse_visibility(tokens: list[RustToken], idx: int) -> tuple[str, int]:
    """Parse optional visibility starting at idx; returns (vis_str, next_idx)."""
    n = len(tokens)
    if idx < n and tokens[idx].text == "pub":
        if idx + 1 < n and tokens[idx + 1].text == "(":
            close_i = _find_matching(tokens, idx + 1, "(", ")")
            inner = "".join(t.text for t in tokens[idx + 2:close_i])
            return f"pub({inner})", close_i + 1
        return "pub", idx + 1
    return "private", idx


def _extract_calls_and_types(tokens: list[RustToken], start_i: int, end_i: int) -> tuple[list[str], list[str]]:
    """Extract called function/method names and referenced CamelCase types inside a function body."""
    callees: list[str] = []
    seen_callees: set[str] = set()
    type_refs: list[str] = []
    seen_types: set[str] = set()

    def add_callee(name: str):
        clean = name.removeprefix("r#")
        if clean and clean not in _SKIP_CALL_NAMES and clean not in seen_callees:
            seen_callees.add(clean)
            callees.append(clean)

    i = start_i
    while i <= end_i and i < len(tokens):
        tok = tokens[i]
        if tok.kind == "IDENT":
            nxt = tokens[i + 1].text if i + 1 <= end_i else ""
            if nxt == "(":
                add_callee(tok.text)
                if i >= 2 and tokens[i - 1].text == "::" and tokens[i - 2].kind == "IDENT":
                    add_callee(f"{tokens[i - 2].text}::{tok.text}")
            elif nxt == "::" and i + 2 <= end_i and tokens[i + 2].text == "<":
                end_ang = _find_matching_angles(tokens, i + 2)
                if end_ang + 1 <= end_i and tokens[end_ang + 1].text == "(":
                    add_callee(tok.text)
            elif nxt == "!" and i + 2 <= end_i and tokens[i + 2].text in ("(", "[", "{"):
                add_callee(tok.text)

            raw = tok.text.removeprefix("r#")
            if raw and raw[0].isupper() and any(c.islower() for c in raw) and raw not in _SKIP_CALL_NAMES:
                if raw not in seen_types:
                    seen_types.add(raw)
                    type_refs.append(raw)
        i += 1
    return callees, type_refs


_SKIP_PATTERN_IDENTS = frozenset({"_", "mut", "ref", "if", "Some", "None", "Ok", "Err", "true", "false"})
_SKIP_PATTERN_TYPES = frozenset({"Self", "crate", "super", "std", "core", "alloc", "Option", "Result"})
_CODE_TERM_STOPWORDS = frozenset({
    "pub", "fn", "let", "mut", "ref", "self", "struct", "enum", "trait", "impl", "type",
    "const", "static", "mod", "use", "crate", "super", "where", "for", "in", "if", "else",
    "match", "loop", "while", "return", "break", "continue", "async", "await", "move",
    "unsafe", "extern", "dyn", "as", "true", "false", "some", "none", "ok", "err",
    "option", "result", "vec", "string", "str", "box", "arc", "rc", "bool", "usize",
    "isize", "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "f32", "f64",
    "the", "and", "with", "when", "from", "into", "this", "that", "not", "are", "should",
    "must", "does", "doesn", "have", "has", "for", "error", "fix", "bug", "issue",
})


def _extract_camel_type_refs(tokens: list[RustToken], start_i: int, end_i: int) -> list[str]:
    """Extract distinct repository-candidate CamelCase type identifiers from a token range."""
    refs: list[str] = []
    seen: set[str] = set()
    limit = min(end_i, len(tokens) - 1)
    for idx in range(max(0, start_i), limit + 1):
        tok = tokens[idx]
        if tok.kind != "IDENT":
            continue
        raw = tok.text.removeprefix("r#")
        if (
            raw
            and raw[0].isupper()
            and any(c.islower() for c in raw)
            and raw not in _SKIP_CALL_NAMES
            and raw not in _STD_SKIP_TYPES
            and raw not in seen
        ):
            seen.add(raw)
            refs.append(raw)
    return refs


def _split_code_terms(text: str) -> list[str]:
    """Split snake_case and CamelCase identifiers into normalized lowercase retrieval terms."""
    out: list[str] = []
    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text or ""):
        clean = raw.removeprefix("r#")
        if len(clean) < 2:
            continue
        low = clean.lower()
        if low not in _CODE_TERM_STOPWORDS:
            out.append(low)
        for seg in clean.split("_"):
            if not seg:
                continue
            parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+", seg)
            for p in parts:
                pl = p.lower()
                if len(pl) >= 2 and pl not in _CODE_TERM_STOPWORDS and pl != low:
                    out.append(pl)
    return out


def _clean_rust_type_name(raw_type: str) -> str:
    """Normalize a Rust type expression (e.g. '&mut crate::mod::Foo<T>') to leaf type name."""
    s = (raw_type or "").strip()
    if not s:
        return ""
    while True:
        updated = re.sub(r"<[^<>]*>", "", s)
        if updated == s:
            break
        s = updated
    s = re.sub(r"^\s*(?:&(?:\s*'[A-Za-z_]\w*)?(?:\s*mut)?|\*(?:const|mut)|dyn\s+|impl\s+|box\s+)+", "", s)
    s = s.split("::")[-1].strip().strip("()[] ")
    s = s.removeprefix("r#")
    return s if re.match(r"^[A-Za-z_]\w*$", s) else ""


def _extract_comma_items(
    source: str,
    tokens: list[RustToken],
    open_idx: int,
    close_idx: int,
    *,
    max_items: int = 16,
    item_limit: int = 90,
) -> tuple[list[str], list[str]]:
    """Extract top-level comma-separated normalized clauses and CamelCase type refs inside braces/parens."""
    clauses: list[str] = []
    type_refs: list[str] = []
    seen_refs: set[str] = set()
    depth = 0
    i = open_idx + 1
    seg_start = i
    limit = min(close_idx, len(tokens))

    def _flush(a: int, b: int) -> None:
        while a < b and tokens[a].kind == "ATTR_HASH":
            if a + 1 < b and tokens[a + 1].text == "[":
                a = _find_matching(tokens, a + 1, "[", "]") + 1
            else:
                a += 1
        if a >= b:
            return
        txt = _norm_snippet(source, tokens[a].start, tokens[b - 1].end, item_limit)
        if txt and len(clauses) < max_items:
            clauses.append(txt)
        for tr in _extract_camel_type_refs(tokens, a, b - 1):
            if tr not in seen_refs:
                seen_refs.add(tr)
                type_refs.append(tr)

    while i < limit:
        tok = tokens[i]
        if tok.kind == "ATTR_HASH" and depth == 0 and i + 1 < limit and tokens[i + 1].text == "[":
            attr_end = _find_matching(tokens, i + 1, "[", "]")
            if seg_start == i:
                seg_start = attr_end + 1
            i = attr_end + 1
            continue
        if tok.text in ("(", "[", "{", "<"):
            depth += 1
        elif tok.text in (")", "]", "}", ">") and (i == 0 or tokens[i - 1].text != "-"):
            depth = max(0, depth - 1)
        elif depth == 0 and tok.text == ",":
            _flush(seg_start, i)
            seg_start = i + 1
        i += 1
    _flush(seg_start, limit)
    return clauses, type_refs


def _extract_enum_variants(tokens: list[RustToken], brace_idx: int, end_idx: int) -> list[str]:
    """Extract top-level variant names inside `enum Foo { ... }`."""
    variants: list[str] = []
    depth = 0
    expect_variant = True
    i = brace_idx + 1
    while i < end_idx:
        tok = tokens[i]
        if tok.kind == "ATTR_HASH" and depth == 0:
            j = i + 1
            if j < end_idx and tokens[j].text == "[":
                i = _find_matching(tokens, j, "[", "]") + 1
                continue
        if tok.text in ("(", "[", "{", "<"):
            depth += 1
        elif tok.text in (")", "]", "}", ">") and (i == 0 or tokens[i - 1].text != "-"):
            depth = max(0, depth - 1)
        elif depth == 0:
            if tok.text == ",":
                expect_variant = True
            elif expect_variant and tok.kind == "IDENT":
                clean = tok.text.removeprefix("r#")
                if clean and clean not in variants:
                    variants.append(clean)
                expect_variant = False
        i += 1
    return variants


def _extract_match_sites(
    tokens: list[RustToken],
    start_i: int,
    end_i: int,
    fn_name: str,
    fn_line: int,
    rel_path: str,
    is_test: bool,
    fn_type_refs: list[str],
) -> list[dict[str, Any]]:
    """Extract `match` expressions inside a function body, including pattern types/idents and `_ =>` wildcards."""
    sites: list[dict[str, Any]] = []
    i = start_i
    limit = min(end_i, len(tokens) - 1)
    while i <= limit:
        tok = tokens[i]
        if tok.kind == "IDENT" and tok.text == "match":
            if i > start_i and tokens[i - 1].text == ".":
                i += 1
                continue
            k = i + 1
            par = brk = ang = 0
            brace_i = -1
            close_b = -1
            while k <= limit:
                t = tokens[k].text
                if t == "(":
                    par += 1
                elif t == ")":
                    par = max(0, par - 1)
                elif t == "[":
                    brk += 1
                elif t == "]":
                    brk = max(0, brk - 1)
                elif t == "<":
                    ang += 1
                elif t == ">" and (k == 0 or tokens[k - 1].text != "-"):
                    ang = max(0, ang - 1)
                elif t == ";" and par == 0 and brk == 0 and ang == 0:
                    break
                elif t == "{" and par == 0 and brk == 0 and ang == 0:
                    cand_close = min(limit, _find_matching(tokens, k, "{", "}"))
                    # Verify this brace block contains a top-level `=>` (skip struct-literal scrutinees).
                    inner_d = 0
                    has_arrow = False
                    for m in range(k + 1, cand_close):
                        mt = tokens[m].text
                        if mt in ("(", "[", "{"):
                            inner_d += 1
                        elif mt in (")", "]", "}"):
                            inner_d = max(0, inner_d - 1)
                        elif inner_d == 0 and mt == "=>":
                            has_arrow = True
                            break
                    if has_arrow:
                        brace_i = k
                        close_b = cand_close
                        break
                    k = cand_close + 1
                    continue
                k += 1

            if brace_i > i and close_b > brace_i:
                scrutinee_tokens = [
                    tokens[s].text.removeprefix("r#")
                    for s in range(i + 1, brace_i)
                    if tokens[s].kind == "IDENT"
                ][:8]
                pattern_types: list[str] = []
                pattern_idents: list[str] = []
                seen_pt: set[str] = set()
                seen_pi: set[str] = set()
                has_wildcard = False
                wildcard_line: int | None = None

                in_pattern = True
                in_guard = False
                pat_depth = 0
                body_depth = 0
                arm_pat: list[RustToken] = []
                p = brace_i + 1
                while p < close_b:
                    pt = tokens[p]
                    if in_pattern:
                        if pat_depth == 0 and pt.text == "=>":
                            # Split arm pattern by top-level `|` to detect `_ =>` accurately.
                            alt: list[RustToken] = []
                            ad = 0
                            alts: list[list[RustToken]] = []
                            for at in arm_pat:
                                if ad == 0 and at.text == "|":
                                    alts.append(alt)
                                    alt = []
                                else:
                                    if at.text in ("(", "[", "{"):
                                        ad += 1
                                    elif at.text in (")", "]", "}"):
                                        ad = max(0, ad - 1)
                                    alt.append(at)
                            alts.append(alt)
                            for group in alts:
                                stripped_g = [g for g in group if g.text not in ("ref", "mut")]
                                if len(stripped_g) == 1 and stripped_g[0].text == "_":
                                    has_wildcard = True
                                    if wildcard_line is None:
                                        wildcard_line = stripped_g[0].line
                            for idx_a, at in enumerate(arm_pat):
                                if at.kind == "IDENT":
                                    clean_a = at.text.removeprefix("r#")
                                    if (
                                        idx_a + 2 < len(arm_pat)
                                        and arm_pat[idx_a + 1].text == "::"
                                        and arm_pat[idx_a + 2].kind == "IDENT"
                                        and clean_a
                                        and clean_a[0].isupper()
                                        and clean_a not in _SKIP_PATTERN_TYPES
                                        and clean_a not in seen_pt
                                    ):
                                        seen_pt.add(clean_a)
                                        pattern_types.append(clean_a)
                                    if clean_a and clean_a not in _SKIP_PATTERN_IDENTS and clean_a not in seen_pi:
                                        seen_pi.add(clean_a)
                                        pattern_idents.append(clean_a)
                            in_pattern = False
                            in_guard = False
                            arm_pat = []
                            body_depth = 0
                            p += 1
                            continue
                        if pat_depth == 0 and pt.text == "if":
                            in_guard = True
                        else:
                            if pt.text in ("(", "[", "{"):
                                pat_depth += 1
                            elif pt.text in (")", "]", "}"):
                                pat_depth = max(0, pat_depth - 1)
                            if not in_guard:
                                arm_pat.append(pt)
                        p += 1
                    else:
                        if body_depth == 0 and pt.text == "{":
                            p = min(close_b - 1, _find_matching(tokens, p, "{", "}")) + 1
                            if p < close_b and tokens[p].text == ",":
                                p += 1
                            in_pattern = True
                            continue
                        if body_depth == 0 and pt.text == ",":
                            p += 1
                            in_pattern = True
                            continue
                        if pt.text in ("(", "[", "{"):
                            body_depth += 1
                        elif pt.text in (")", "]", "}"):
                            body_depth = max(0, body_depth - 1)
                        p += 1

                if pattern_types or pattern_idents or has_wildcard:
                    sites.append({
                        "path": rel_path,
                        "line": tok.line,
                        "wildcard_line": wildcard_line,
                        "fn_name": fn_name,
                        "fn_line": fn_line,
                        "fn_type_refs": list(fn_type_refs[:16]),
                        "has_wildcard": has_wildcard,
                        "scrutinee_tokens": scrutinee_tokens,
                        "pattern_types": pattern_types[:12],
                        "pattern_idents": pattern_idents[:24],
                        "is_test": is_test,
                    })
        i += 1
    return sites


_RUNNABLE_TEST_ATTR_RE = re.compile(
    r"^(?:(?:[\w:]+::)?test(?:\s*\(.*\))?|cfg_attr\s*\([^)]*,\s*(?:[\w:]+::)?test(?:\s*\(.*\))?\s*\))$"
)
_GENERIC_SLICE_STOPWORDS = frozenset({
    "new", "default", "from", "into", "clone", "fmt", "eq", "ne", "partial_cmp",
    "cmp", "hash", "drop", "len", "is_empty", "as_ref", "deref", "deref_mut",
    "index", "next", "iter", "into_iter", "try_from", "try_into", "ok", "err",
    "unwrap", "expect", "map", "and_then", "to_string",
})
_REGRESSION_FILE_PREFIXES = ("test_regression_", "normal_regression_")


def _is_test_rel_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lower()
    name = Path(norm).name
    return (
        norm.startswith(("tests/", "benches/"))
        or "/tests/" in norm
        or "/benches/" in norm
        or name.endswith(("_test.rs", "tests.rs"))
    )


def _is_regression_item(rel_path: str, module_path: str, fn_name: str) -> bool:
    name = Path(rel_path).name
    return (
        name.startswith(_REGRESSION_FILE_PREFIXES)
        or "__test_regression_" in (module_path or "")
        or fn_name.startswith("__test_regression_")
    )


class ParsedRustFile:
    def __init__(self, rel_path: str, module_path: str):
        self.rel_path = rel_path
        self.module_path = module_path
        self.items: list[dict[str, Any]] = []
        self.imports: list[dict[str, Any]] = []
        self.reexports: list[dict[str, Any]] = []
        self.impl_blocks: list[dict[str, Any]] = []
        self.mod_decls: list[dict[str, Any]] = []
        self.call_edges: list[dict[str, Any]] = []
        self.match_sites: list[dict[str, Any]] = []


def parse_rust_file(source: str, rel_path: str) -> ParsedRustFile:
    """Parse a Rust file using token stream analysis into items, impls, re-exports, and call edges."""
    tokens = tokenize_rust(source)
    base_mod = _derive_module_path(rel_path)
    parsed = ParsedRustFile(rel_path=rel_path, module_path=base_mod)
    total_lines = source.count("\n") + 1

    def parse_block(tok_start: int, tok_end: int, mod_stack: list[str], enclosing_hdr: str | None, in_test_scope: bool):
        i = tok_start
        pending_attrs: list[str] = []
        pending_is_test = in_test_scope

        while i < tok_end:
            tok = tokens[i]

            if tok.kind == "ATTR_HASH":
                j = i + 1
                if j < tok_end and tokens[j].text == "!":
                    j += 1
                if j < tok_end and tokens[j].text == "[":
                    close_b = _find_matching(tokens, j, "[", "]")
                    attr_txt = _norm_snippet(
                        source,
                        tokens[j + 1].start if j + 1 < close_b else tokens[j].start,
                        tokens[close_b].start,
                        180,
                    )
                    if i + 1 < tok_end and tokens[i + 1].text != "!":
                        is_runnable_test_attr = bool(_RUNNABLE_TEST_ATTR_RE.match(attr_txt))
                        if (
                            attr_txt.startswith("derive(")
                            or attr_txt.startswith("cfg(")
                            or attr_txt == "macro_export"
                            or is_runnable_test_attr
                        ):
                            pending_attrs.append(attr_txt)
                        if is_runnable_test_attr or attr_txt == "cfg(test)":
                            pending_is_test = True
                    i = close_b + 1
                    continue
                i += 1
                continue

            if tok.text == ";":
                pending_attrs.clear()
                pending_is_test = in_test_scope
                i += 1
                continue

            vis, k = _parse_visibility(tokens, i)
            if k >= tok_end:
                break

            # pub use ...; or use ...;
            if tokens[k].text == "use":
                semi = k + 1
                while semi < tok_end and tokens[semi].text != ";":
                    semi += 1
                expanded = _expand_use_tree(tokens[k + 1:semi])
                mod_str = "::".join(mod_stack)
                for target_path, exported_name in expanded:
                    parsed.imports.append({
                        "path": rel_path,
                        "line": tok.line,
                        "vis": vis,
                        "module_path": mod_str,
                        "target": target_path,
                        "exported_name": exported_name,
                        "is_test": pending_is_test,
                    })
                if vis != "private":
                    raw_use = _norm_snippet(source, tokens[i].start, tokens[min(semi, tok_end - 1)].end, 220)
                    for target_path, exported_name in expanded:
                        parsed.reexports.append({
                            "path": rel_path,
                            "line": tok.line,
                            "vis": vis,
                            "module_path": mod_str,
                            "target": target_path,
                            "exported_name": exported_name,
                            "reexport": raw_use,
                        })
                pending_attrs.clear()
                pending_is_test = in_test_scope
                i = semi + 1
                continue

            # mod foo; or mod foo { ... }
            if tokens[k].text == "mod" and k + 1 < tok_end and tokens[k + 1].kind == "IDENT":
                mod_name = tokens[k + 1].text
                cur_mod = "::".join(mod_stack)
                child_mod = f"{cur_mod}::{mod_name}"
                if k + 2 < tok_end and tokens[k + 2].text == ";":
                    parsed.mod_decls.append({
                        "path": rel_path,
                        "line": tok.line,
                        "name": mod_name,
                        "vis": vis,
                        "module_path": cur_mod,
                        "child_module": child_mod,
                        "inline": False,
                        "is_test": pending_is_test,
                    })
                    parsed.items.append({
                        "path": rel_path,
                        "line": tok.line,
                        "end_line": tok.line,
                        "kind": "mod",
                        "name": mod_name,
                        "vis": vis,
                        "module_path": cur_mod,
                        "context": _norm_snippet(source, tok.start, tokens[k + 2].end),
                        "is_test": pending_is_test,
                    })
                    pending_attrs.clear()
                    pending_is_test = in_test_scope
                    i = k + 3
                    continue
                if k + 2 < tok_end and tokens[k + 2].text == "{":
                    close_b = _find_matching(tokens, k + 2, "{", "}")
                    end_line = tokens[close_b].line
                    parsed.mod_decls.append({
                        "path": rel_path,
                        "line": tok.line,
                        "name": mod_name,
                        "vis": vis,
                        "module_path": cur_mod,
                        "child_module": child_mod,
                        "inline": True,
                        "is_test": pending_is_test,
                    })
                    parsed.items.append({
                        "path": rel_path,
                        "line": tok.line,
                        "end_line": end_line,
                        "kind": "mod",
                        "name": mod_name,
                        "vis": vis,
                        "module_path": cur_mod,
                        "context": _norm_snippet(source, tok.start, tokens[k + 1].end),
                        "is_test": pending_is_test,
                    })
                    child_test = pending_is_test or mod_name == "tests" or mod_name.startswith("__test_regression_")
                    parse_block(k + 3, close_b, mod_stack + [mod_name], None, child_test)
                    pending_attrs.clear()
                    pending_is_test = in_test_scope
                    i = close_b + 1
                    continue

            # macro_rules! foo { ... }
            if tokens[k].text == "macro_rules" and k + 2 < tok_end and tokens[k + 1].text == "!" and tokens[k + 2].kind == "IDENT":
                m_name = tokens[k + 2].text
                j = k + 3
                if j < tok_end and tokens[j].text in ("{", "(", "["):
                    close_ch = {"{": "}", "(": ")", "[": "]"}[tokens[j].text]
                    close_b = _find_matching(tokens, j, tokens[j].text, close_ch)
                    parsed.items.append({
                        "path": rel_path,
                        "line": tok.line,
                        "end_line": tokens[close_b].line,
                        "kind": "macro",
                        "name": m_name,
                        "vis": "pub" if any("macro_export" in a for a in pending_attrs) else vis,
                        "is_macro_export": any("macro_export" in a for a in pending_attrs),
                        "module_path": "::".join(mod_stack),
                        "context": f"macro_rules! {m_name}",
                        "is_test": pending_is_test,
                    })
                    pending_attrs.clear()
                    pending_is_test = in_test_scope
                    i = close_b + 1
                    continue

            is_unsafe = False
            if tokens[k].text == "unsafe" and k + 1 < tok_end and tokens[k + 1].text in ("trait", "impl"):
                is_unsafe = True
                k += 1

            # impl ... { ... }
            if tokens[k].text == "impl":
                j = k + 1
                ang = par = brk = 0
                brace_i = -1
                while j < tok_end:
                    t = tokens[j].text
                    if t == "<":
                        ang += 1
                    elif t == ">":
                        if j > 0 and tokens[j - 1].text != "-":
                            ang = max(0, ang - 1)
                    elif t == "(":
                        par += 1
                    elif t == ")":
                        par = max(0, par - 1)
                    elif t == "[":
                        brk += 1
                    elif t == "]":
                        brk = max(0, brk - 1)
                    elif t == "{" and ang == 0 and par == 0 and brk == 0:
                        brace_i = j
                        break
                    elif t == ";" and ang == 0 and par == 0 and brk == 0:
                        break
                    j += 1
                if brace_i > 0:
                    close_b = _find_matching(tokens, brace_i, "{", "}")
                    hdr_tokens = tokens[k:brace_i]
                    hdr_text = _norm_snippet(source, tokens[i].start, tokens[brace_i].start, 240)
                    for_pos = -1
                    ang_d = par_d = brk_d = 0
                    for hi, ht in enumerate(hdr_tokens):
                        if ht.text == "<": ang_d += 1
                        elif ht.text == ">" and (hi == 0 or hdr_tokens[hi - 1].text != "-"): ang_d = max(0, ang_d - 1)
                        elif ht.text == "(": par_d += 1
                        elif ht.text == ")": par_d = max(0, par_d - 1)
                        elif ht.text == "[": brk_d += 1
                        elif ht.text == "]": brk_d = max(0, brk_d - 1)
                        elif ht.text == "for" and ang_d == 0 and par_d == 0 and brk_d == 0:
                            for_pos = hi
                            break
                    trait_name = None
                    for_type = None
                    if for_pos > 0:
                        t_slice = hdr_tokens[1:for_pos]
                        if t_slice and t_slice[0].text == "<":
                            d = 0
                            cut = 0
                            for si, st in enumerate(t_slice):
                                if st.text == "<": d += 1
                                elif st.text == ">":
                                    d -= 1
                                    if d == 0:
                                        cut = si + 1
                                        break
                            t_slice = t_slice[cut:]
                        t_idents = [x.text for x in t_slice if x.kind == "IDENT"]
                        for si, st in enumerate(t_slice):
                            if st.text == "<":
                                t_idents = [x.text for x in t_slice[:si] if x.kind == "IDENT"]
                                break
                        if t_idents:
                            trait_name = t_idents[-1]
                        ty_slice = hdr_tokens[for_pos + 1:]
                        for si, st in enumerate(ty_slice):
                            if st.text == "where":
                                ty_slice = ty_slice[:si]
                                break
                        ty_idents = []
                        ang2 = 0
                        for st in ty_slice:
                            if st.text == "<": ang2 += 1
                            elif st.text == ">": ang2 = max(0, ang2 - 1)
                            elif ang2 == 0 and st.kind == "IDENT":
                                ty_idents.append(st.text)
                        if ty_idents:
                            for_type = ty_idents[-1]
                    else:
                        ty_slice = hdr_tokens[1:]
                        if ty_slice and ty_slice[0].text == "<":
                            d = 0
                            cut = 0
                            for si, st in enumerate(ty_slice):
                                if st.text == "<": d += 1
                                elif st.text == ">":
                                    d -= 1
                                    if d == 0:
                                        cut = si + 1
                                        break
                            ty_slice = ty_slice[cut:]
                        for si, st in enumerate(ty_slice):
                            if st.text == "where":
                                ty_slice = ty_slice[:si]
                                break
                        ty_idents = []
                        ang2 = 0
                        for st in ty_slice:
                            if st.text == "<": ang2 += 1
                            elif st.text == ">": ang2 = max(0, ang2 - 1)
                            elif ang2 == 0 and st.kind == "IDENT":
                                ty_idents.append(st.text)
                        if ty_idents:
                            for_type = ty_idents[-1]

                    impl_entry = {
                        "path": rel_path,
                        "line": tok.line,
                        "end_line": tokens[close_b].line,
                        "header": hdr_text,
                        "trait": trait_name,
                        "for_type": for_type,
                        "module_path": "::".join(mod_stack),
                        "is_test": pending_is_test,
                    }
                    parsed.impl_blocks.append(impl_entry)
                    parsed.items.append({
                        "path": rel_path,
                        "line": tok.line,
                        "end_line": tokens[close_b].line,
                        "kind": "impl",
                        "name": hdr_text,
                        "vis": vis,
                        "module_path": "::".join(mod_stack),
                        "context": hdr_text,
                        "is_test": pending_is_test,
                    })
                    parse_block(brace_i + 1, close_b, mod_stack, hdr_text, pending_is_test)
                    pending_attrs.clear()
                    pending_is_test = in_test_scope
                    i = close_b + 1
                    continue

            # trait Foo ... { ... }
            if tokens[k].text == "trait" and k + 1 < tok_end and tokens[k + 1].kind == "IDENT":
                tr_name = tokens[k + 1].text
                j = k + 2
                brace_i = -1
                ang = par = brk = 0
                while j < tok_end:
                    t = tokens[j].text
                    if t == "<": ang += 1
                    elif t == ">" and (j == 0 or tokens[j - 1].text != "-"): ang = max(0, ang - 1)
                    elif t == "(": par += 1
                    elif t == ")": par = max(0, par - 1)
                    elif t == "[": brk += 1
                    elif t == "]": brk = max(0, brk - 1)
                    elif t == "{" and ang == 0 and par == 0 and brk == 0:
                        brace_i = j
                        break
                    elif t == ";" and ang == 0 and par == 0 and brk == 0:
                        break
                    j += 1
                if brace_i > 0:
                    close_b = _find_matching(tokens, brace_i, "{", "}")
                    hdr_text = _norm_snippet(source, tokens[i].start, tokens[brace_i].start, 240)
                    parsed.items.append({
                        "path": rel_path,
                        "line": tok.line,
                        "header_end_line": tokens[brace_i].line,
                        "end_line": tokens[close_b].line,
                        "kind": "trait",
                        "name": tr_name,
                        "vis": vis,
                        "module_path": "::".join(mod_stack),
                        "context": hdr_text,
                        "attrs": list(pending_attrs),
                        "is_test": pending_is_test,
                    })
                    parse_block(brace_i + 1, close_b, mod_stack, hdr_text, pending_is_test)
                    pending_attrs.clear()
                    pending_is_test = in_test_scope
                    i = close_b + 1
                    continue

            # fn (with optional qualifiers)
            fk = k
            fn_qualifiers: list[str] = []
            if is_unsafe:
                fn_qualifiers.append("unsafe")
            while fk < tok_end:
                t = tokens[fk].text
                if t in ("default", "async", "unsafe", "const"):
                    fn_qualifiers.append(t)
                    fk += 1
                elif t == "extern":
                    fn_qualifiers.append(t)
                    fk += 1
                    if fk < tok_end and tokens[fk].kind == "STRING":
                        fk += 1
                else:
                    break

            if fk < tok_end and tokens[fk].text == "fn" and fk + 1 < tok_end and tokens[fk + 1].kind == "IDENT":
                fn_name = tokens[fk + 1].text
                j = fk + 2
                par = brk = ang = 0
                saw_params = False
                brace_i = -1
                semi_i = -1
                while j < tok_end:
                    t = tokens[j].text
                    if t == "(":
                        if par == 0 and brk == 0 and ang == 0:
                            saw_params = True
                        par += 1
                    elif t == ")":
                        par = max(0, par - 1)
                    elif t == "[":
                        brk += 1
                    elif t == "]":
                        brk = max(0, brk - 1)
                    elif t == "<":
                        ang += 1
                    elif t == ">":
                        if j > 0 and tokens[j - 1].text != "-":
                            ang = max(0, ang - 1)
                    elif t == "{" and saw_params and par == 0 and brk == 0:
                        brace_i = j
                        break
                    elif t == ";" and par == 0 and brk == 0:
                        semi_i = j
                        break
                    j += 1

                if brace_i > 0:
                    close_b = _find_matching(tokens, brace_i, "{", "}")
                    sig_text = _norm_snippet(source, tokens[i].start, tokens[brace_i].start, 360)
                    sig_types = _extract_camel_type_refs(tokens, fk + 2, brace_i - 1)
                    callees, body_types = _extract_calls_and_types(tokens, brace_i + 1, close_b - 1)
                    type_refs = list(dict.fromkeys(sig_types + body_types))
                    is_fn_test = pending_is_test or (fn_name.startswith("test_") and in_test_scope)
                    has_test_attr = any(_RUNNABLE_TEST_ATTR_RE.match(a) for a in pending_attrs)
                    parsed.match_sites.extend(_extract_match_sites(
                        tokens, brace_i + 1, close_b - 1, fn_name, tok.line, rel_path, is_fn_test, type_refs
                    ))
                    fn_entry = {
                        "path": rel_path,
                        "line": tok.line,
                        "end_line": tokens[close_b].line,
                        "kind": "fn",
                        "name": fn_name,
                        "vis": vis,
                        "module_path": "::".join(mod_stack),
                        "context": sig_text,
                        "has_body": True,
                        "is_const": "const" in fn_qualifiers,
                        "body_open_offset": tokens[brace_i].start,
                        "is_test": is_fn_test,
                        "has_test_attr": has_test_attr,
                        "callees": callees,
                        "type_refs": type_refs,
                    }
                    if enclosing_hdr:
                        fn_entry["enclosing"] = enclosing_hdr
                    if pending_attrs:
                        fn_entry["attrs"] = list(pending_attrs)
                    parsed.items.append(fn_entry)
                    caller_id = f"{rel_path}:{tok.line}:{fn_name}"
                    for ce in callees:
                        parsed.call_edges.append({
                            "caller_id": caller_id,
                            "caller": fn_name,
                            "caller_path": rel_path,
                            "caller_line": tok.line,
                            "caller_enclosing": enclosing_hdr,
                            "callee": ce,
                            "is_test": is_fn_test,
                        })
                    pending_attrs.clear()
                    pending_is_test = in_test_scope
                    i = close_b + 1
                    continue
                elif semi_i > 0:
                    sig_text = _norm_snippet(source, tokens[i].start, tokens[semi_i].start, 360)
                    sig_types = _extract_camel_type_refs(tokens, fk + 2, semi_i - 1)
                    fn_entry = {
                        "path": rel_path,
                        "line": tok.line,
                        "end_line": tokens[semi_i].line,
                        "kind": "fn",
                        "name": fn_name,
                        "vis": vis,
                        "module_path": "::".join(mod_stack),
                        "context": sig_text,
                        "has_body": False,
                        "is_const": "const" in fn_qualifiers,
                        "is_test": pending_is_test,
                    }
                    if sig_types:
                        fn_entry["type_refs"] = sig_types
                    if enclosing_hdr:
                        fn_entry["enclosing"] = enclosing_hdr
                    if pending_attrs:
                        fn_entry["attrs"] = list(pending_attrs)
                    parsed.items.append(fn_entry)
                    pending_attrs.clear()
                    pending_is_test = in_test_scope
                    i = semi_i + 1
                    continue

            # struct / enum / union / type / const / static
            if tokens[k].text in ("struct", "enum", "union", "type", "const", "static"):
                item_kind = tokens[k].text
                name_idx = k + 1
                if item_kind == "static" and name_idx < tok_end and tokens[name_idx].text == "mut":
                    name_idx += 1
                if name_idx < tok_end and tokens[name_idx].kind == "IDENT":
                    item_name = tokens[name_idx].text
                    j = name_idx + 1
                    par = brk = ang = br_d = 0
                    end_idx = j
                    is_brace = False
                    while j < tok_end:
                        t = tokens[j].text
                        if t == "(": par += 1
                        elif t == ")": par = max(0, par - 1)
                        elif t == "[": brk += 1
                        elif t == "]": brk = max(0, brk - 1)
                        elif t == "<": ang += 1
                        elif t == ">" and (j == 0 or tokens[j - 1].text != "-"):
                            ang = max(0, ang - 1)
                        elif t == "{" and par == 0 and brk == 0 and br_d == 0 and item_kind in ("struct", "enum", "union"):
                            end_idx = _find_matching(tokens, j, "{", "}")
                            is_brace = True
                            break
                        elif t == "{":
                            br_d += 1
                        elif t == "}":
                            br_d = max(0, br_d - 1)
                        elif t == ";" and par == 0 and brk == 0 and br_d == 0:
                            end_idx = j
                            break
                        j += 1
                    end_idx = min(end_idx, tok_end - 1)
                    sig_end = tokens[j].start if (is_brace and j < tok_end) else tokens[end_idx].end
                    item_entry = {
                        "path": rel_path,
                        "line": tok.line,
                        "end_line": min(total_lines, tokens[end_idx].line),
                        "kind": item_kind,
                        "name": item_name,
                        "vis": vis,
                        "module_path": "::".join(mod_stack),
                        "context": _norm_snippet(source, tokens[i].start, sig_end, 220),
                        "is_test": pending_is_test,
                    }
                    if enclosing_hdr:
                        item_entry["enclosing"] = enclosing_hdr
                    if pending_attrs:
                        item_entry["attrs"] = list(pending_attrs)
                    if item_kind == "enum" and is_brace and j < end_idx:
                        variants = _extract_enum_variants(tokens, j, end_idx)
                        if variants:
                            item_entry["variants"] = variants
                        variant_sigs, v_types = _extract_comma_items(source, tokens, j, end_idx, item_limit=85)
                        if variant_sigs:
                            item_entry["variant_sigs"] = variant_sigs
                        if v_types:
                            item_entry["type_refs"] = v_types
                    elif item_kind in ("struct", "union") and is_brace and j < end_idx:
                        fields, f_types = _extract_comma_items(source, tokens, j, end_idx, item_limit=90)
                        if fields:
                            item_entry["fields"] = fields
                        if f_types:
                            item_entry["type_refs"] = f_types
                    elif item_kind == "struct" and not is_brace:
                        paren_i = next(
                            (idx_t for idx_t in range(name_idx + 1, end_idx) if tokens[idx_t].text == "("),
                            -1,
                        )
                        if paren_i > 0:
                            paren_end = min(end_idx, _find_matching(tokens, paren_i, "(", ")"))
                            t_fields, t_types = _extract_comma_items(source, tokens, paren_i, paren_end, item_limit=70)
                            if t_fields:
                                item_entry["fields"] = [f"({', '.join(t_fields)})"]
                            if t_types:
                                item_entry["type_refs"] = t_types
                    elif item_kind == "type" and name_idx + 1 < end_idx:
                        alias_types = _extract_camel_type_refs(tokens, name_idx + 1, end_idx - 1)
                        if alias_types:
                            item_entry["type_refs"] = alias_types
                    parsed.items.append(item_entry)

                    if item_kind in ("struct", "enum"):
                        for attr in pending_attrs:
                            if attr.startswith("derive(") and attr.endswith(")"):
                                for d_tr in attr[7:-1].split(","):
                                    d_clean = d_tr.strip().split("::")[-1]
                                    if d_clean:
                                        parsed.impl_blocks.append({
                                            "path": rel_path,
                                            "line": tok.line,
                                            "end_line": tok.line,
                                            "header": f"#[derive({d_clean})] for {item_name}",
                                            "trait": d_clean,
                                            "for_type": item_name,
                                            "module_path": "::".join(mod_stack),
                                            "is_test": pending_is_test,
                                        })

                    pending_attrs.clear()
                    pending_is_test = in_test_scope
                    i = end_idx + 1
                    continue

            if tok.text == "{":
                close_b = _find_matching(tokens, i, "{", "}")
                pending_attrs.clear()
                pending_is_test = in_test_scope
                i = close_b + 1
                continue

            pending_attrs.clear()
            pending_is_test = in_test_scope
            i += 1

    parse_block(0, len(tokens), base_mod.split("::"), None, False)
    return parsed


_CKG_SKIP_DIRS = {
    ".git", "target", ".cargo", "node_modules", "vendor", "website",
    "dist", "build", ".next", ".yarn", "test262", "babel", "Typescript", "typescript",
}


class RustCodeGraph:
    """Incremental repository-level Rust Code Knowledge Graph (CKG)."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self._file_cache: dict[Path, tuple[int, int, ParsedRustFile]] = {}
        self._pkg_roots: list[tuple[Path, str]] | None = None
        self._rs_files_cache: dict[tuple[bool, int | None], list[Path]] = {}

    def _refresh_package_roots(self):
        roots: list[tuple[Path, str]] = []
        for dirpath, dirs, files in os.walk(self.root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in _CKG_SKIP_DIRS and not (Path(dirpath) / d).is_symlink())
            if "Cargo.toml" in files:
                mpath = Path(dirpath) / "Cargo.toml"
                try:
                    content = mpath.read_text(encoding="utf-8", errors="replace")
                    m_sec = re.search(r"(?ms)^\[package\](.*?)(?:^\[|\Z)", content)
                    if m_sec:
                        m_name = re.search(r'(?m)^name\s*=\s*["\']([^"\']+)["\']', m_sec.group(1))
                        if m_name:
                            roots.append((Path(dirpath).resolve(), m_name.group(1).replace("-", "_")))
                except OSError:
                    pass
        roots.sort(key=lambda x: len(x[0].parts), reverse=True)
        self._pkg_roots = roots

    def package_roots(self) -> list[tuple[Path, str]]:
        """Return discovered workspace package roots as (manifest_dir, crate_ident)."""
        if self._pkg_roots is None:
            self._refresh_package_roots()
        return list(self._pkg_roots or ())

    def crate_for_path(self, rel_path: str) -> str:
        if self._pkg_roots is None:
            self._refresh_package_roots()
        fpath = (self.root / rel_path).resolve()
        for pkg_dir, import_name in self._pkg_roots or ():
            if fpath.is_relative_to(pkg_dir):
                return import_name
        return "crate"

    def manifest_for_path(self, rel_path: str) -> str:
        if self._pkg_roots is None:
            self._refresh_package_roots()
        fpath = (self.root / rel_path).resolve()
        for pkg_dir, _ in self._pkg_roots or ():
            mf = pkg_dir / "Cargo.toml"
            if fpath.is_relative_to(pkg_dir) and mf.is_file():
                return mf.relative_to(self.root).as_posix()
        return "Cargo.toml"

    def _manifest_dir_for_path(self, rel_path: str) -> Path:
        if self._pkg_roots is None:
            self._refresh_package_roots()
        fpath = (self.root / rel_path).resolve()
        for pkg_dir, _ in self._pkg_roots or ():
            if fpath.is_relative_to(pkg_dir):
                return pkg_dir
        return self.root

    def _collect_rs_files(self, exclude_tests: bool = True, max_file_bytes: int = 400_000) -> list[Path]:
        cache_key = (bool(exclude_tests), max_file_bytes)
        cached_list = self._rs_files_cache.get(cache_key)
        if cached_list is not None:
            return list(cached_list)
        skip_dirs = _CKG_SKIP_DIRS | ({"tests", "benches", "examples"} if exclude_tests else set())
        out: list[Path] = []
        for dirpath, dirs, files in os.walk(self.root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not (Path(dirpath) / d).is_symlink())
            for f in sorted(files):
                if not f.endswith(".rs"):
                    continue
                fpath = Path(dirpath) / f
                if max_file_bytes is not None:
                    try:
                        if fpath.stat().st_size > max_file_bytes:
                            continue
                    except OSError:
                        continue
                out.append(fpath.resolve())

        def _prio(p: Path):
            rel = p.relative_to(self.root).as_posix()
            if rel.startswith("src/") or "/src/" in rel:
                return (0, rel)
            if "/" not in rel:
                return (1, rel)
            return (2, rel)

        out.sort(key=_prio)
        self._rs_files_cache[cache_key] = list(out)
        return out

    def get_parsed_file(self, fpath: Path) -> ParsedRustFile | None:
        resolved = fpath.resolve()
        if not resolved.is_file() or not resolved.is_relative_to(self.root):
            return None
        try:
            st = resolved.stat()
            cached = self._file_cache.get(resolved)
            if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                return cached[2]
            source = resolved.read_text(encoding="utf-8")
            rel = resolved.relative_to(self.root).as_posix()
            parsed = parse_rust_file(source, rel)
            self._file_cache[resolved] = (st.st_mtime_ns, st.st_size, parsed)
            return parsed
        except (OSError, UnicodeError):
            return None

    def _all_parsed(self, exclude_tests: bool = True) -> list[ParsedRustFile]:
        files = self._collect_rs_files(exclude_tests=exclude_tests)
        res = []
        for f in files:
            pf = self.get_parsed_file(f)
            if pf is not None:
                res.append(pf)
        return res

    def iter_parsed_files(self, exclude_tests: bool = True) -> list[ParsedRustFile]:
        """Public accessor for parsed repository Rust files."""
        return self._all_parsed(exclude_tests=exclude_tests)

    def invalidate_cache(self) -> None:
        """Invalidate cached repository file listings after workspace mutations."""
        self._rs_files_cache.clear()

    @staticmethod
    def generic_stopwords() -> frozenset[str]:
        """Return generic Rust trait/std method names filtered from slice/frontier expansion."""
        return _GENERIC_SLICE_STOPWORDS

    def _public_paths_for_item(self, item: dict[str, Any], all_files: list[ParsedRustFile]) -> list[str]:
        crate_name = self.crate_for_path(item["path"])
        name = item["name"].removeprefix("r#")
        mod_path = item.get("module_path", "crate")
        paths: list[str] = []
        if item.get("vis") == "pub":
            direct = mod_path.replace("crate", crate_name, 1) if crate_name else mod_path
            paths.append(f"{direct}::{name}")
        for pf in all_files:
            pf_crate = self.crate_for_path(pf.rel_path)
            for rx in pf.reexports:
                if rx.get("vis") != "pub":
                    continue
                target = rx.get("target", "")
                exp_name = rx.get("exported_name", "")
                if exp_name == name or target.endswith(f"::{name}") or target == name:
                    rx_mod = rx.get("module_path", "crate").replace("crate", pf_crate, 1)
                    candidate = f"{rx_mod}::{exp_name}" if exp_name != "*" else target
                    if candidate not in paths:
                        paths.append(candidate)
        return paths[:6]

    def build_file_structure_tree(
        self,
        pf: ParsedRustFile,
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

    def _build_file_structure_tree(
        self,
        pf: ParsedRustFile,
        *,
        exclude_tests: bool = True,
        max_entries: int = 45,
    ) -> dict[str, Any]:
        return self.build_file_structure_tree(pf, exclude_tests=exclude_tests, max_entries=max_entries)

    def build_module_call_subgraph(
        self,
        seed_files: list[str] | set[str],
        *,
        max_neighbors: int = 8,
        exclude_tests: bool = True,
    ) -> dict[str, Any]:
        """Build 1-hop Rust module dependency subgraph (mod decls + use imports) around seed_files."""
        all_files = self._all_parsed(exclude_tests=exclude_tests)
        by_path = {pf.rel_path: pf for pf in all_files}
        mod_index: dict[tuple[str, str], str] = {}
        crate_mod_index: dict[str, str] = {}
        for pf in all_files:
            cr = self.crate_for_path(pf.rel_path)
            mod_index[(cr, pf.module_path)] = pf.rel_path
            sub = pf.module_path[len("crate"):].lstrip(":")
            qual = f"{cr}::{sub}" if sub else cr
            crate_mod_index[qual] = pf.rel_path

        def _resolve_import_target(src_pf: ParsedRustFile, imp: dict[str, Any]) -> str | None:
            raw_target = str(imp.get("target") or "").strip()
            if not raw_target:
                return None
            src_crate = self.crate_for_path(src_pf.rel_path)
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

            # External or workspace crate import: e.g. my_crate::foo::Bar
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
            src_crate = self.crate_for_path(pf.rel_path)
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

    def query_neighborhood(
        self,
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
        all_files = self._all_parsed(exclude_tests=exclude_tests)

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
            fpath = (self.root / file_part).resolve()
            pf = self.get_parsed_file(fpath)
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
            result: dict[str, Any] = {
                "target": clean,
                "mode": "file_line" if line_num is not None else ("file_symbol" if symbol_name else "file"),
                "module_path": pf.module_path,
                "crate": self.crate_for_path(pf.rel_path),
                "items": focus_items,
                "reexports": pf.reexports[:15],
                "impl_blocks": [ib for ib in pf.impl_blocks if not (exclude_tests and ib.get("is_test"))][:15],
            }
            if include_structure_tree and line_num is None and symbol_name is None:
                result["structure_tree"] = self.build_file_structure_tree(pf, exclude_tests=exclude_tests)
            if (line_num is not None or symbol_name is not None) and focus_items:
                fn_item = next((x for x in focus_items if x["kind"] == "fn"), None)
                if fn_item:
                    nb = self.query_neighborhood(
                        fn_item["name"],
                        kind="fn",
                        hops=hops,
                        exclude_tests=exclude_tests,
                        max_neighbors=max_neighbors,
                    )
                    result["callers"] = nb.get("callers", [])
                    result["callees"] = nb.get("callees", [])
            return result

        owner_filter = None
        sym_name = clean
        if "::" in clean:
            parts = [p.strip() for p in clean.split("::") if p.strip()]
            if len(parts) >= 2:
                owner_filter = parts[-2]
                sym_name = parts[-1]

        matched_defs: list[dict[str, Any]] = []
        clean_sym = sym_name.removeprefix("r#")
        for pf in all_files:
            for it in pf.items:
                if exclude_tests and it.get("is_test"):
                    continue
                if kind and it["kind"] != kind:
                    continue
                if it["name"].removeprefix("r#") == clean_sym:
                    if owner_filter and owner_filter not in (it.get("enclosing") or "") and owner_filter not in it.get("module_path", ""):
                        continue
                    matched_defs.append(dict(it))
        matched_defs.sort(key=lambda x: (0 if x.get("vis") == "pub" else 1, 0 if x.get("has_body") else 1, x["path"], x["line"]))
        for enriched in matched_defs[:5]:
            enriched["public_paths"] = self._public_paths_for_item(enriched, all_files)

        trait_impls: list[dict[str, Any]] = []
        for pf in all_files:
            for ib in pf.impl_blocks:
                if exclude_tests and ib.get("is_test"):
                    continue
                if ib.get("for_type") == sym_name or ib.get("trait") == sym_name or (owner_filter and ib.get("for_type") == owner_filter):
                    trait_impls.append(ib)

        callers: list[dict[str, Any]] = []
        seen_callers: set[str] = set()
        frontier = {sym_name}
        for hop in range(1, hops + 1):
            next_frontier: set[str] = set()
            for pf in all_files:
                for ce in pf.call_edges:
                    if exclude_tests and ce.get("is_test"):
                        continue
                    callee_base = ce["callee"].split("::")[-1]
                    if ce["callee"] in frontier or callee_base in frontier:
                        cid = ce["caller_id"]
                        if cid not in seen_callers and len(callers) < max_neighbors:
                            seen_callers.add(cid)
                            callers.append({
                                "hop": hop,
                                "caller": ce["caller"],
                                "path": ce["caller_path"],
                                "line": ce["caller_line"],
                                "enclosing": ce.get("caller_enclosing"),
                            })
                            next_frontier.add(ce["caller"])
            frontier = next_frontier
            if not frontier:
                break

        callees: list[dict[str, Any]] = []
        seen_callee_names: set[str] = set()
        for d in sorted(matched_defs, key=lambda x: (0 if x.get("has_body") else 1, x["path"]))[:5]:
            for cname in d.get("callees", [])[:max_neighbors]:
                if cname not in seen_callee_names:
                    seen_callee_names.add(cname)
                    c_base = cname.split("::")[-1]
                    c_defs = []
                    for pf in all_files:
                        for it in pf.items:
                            if not (exclude_tests and it.get("is_test")) and it["kind"] == "fn" and it["name"] == c_base:
                                c_defs.append(f"{it['path']}:{it['line']}")
                                if len(c_defs) >= 2:
                                    break
                        if len(c_defs) >= 2:
                            break
                    callees.append({"name": cname, "defined_at": c_defs})

        result_sym: dict[str, Any] = {
            "target": clean,
            "mode": "symbol",
            "definitions": matched_defs[:5],
            "trait_impls": trait_impls[:6],
            "callers": callers,
            "callees": callees[:max_neighbors],
        }
        has_type_def = any(d.get("kind") in ("struct", "enum", "trait", "type", "union") for d in matched_defs[:5])
        if has_type_def:
            tc = self.extract_type_context(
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
            bm25_hits = self.retrieve_relevant_items(clean, top_k=min(5, max_neighbors), exclude_tests=exclude_tests)
            if bm25_hits:
                result_sym["bm25_rrf_matches"] = bm25_hits
        return result_sym

    def _resolve_method_owner(self, item: dict[str, Any], pf: ParsedRustFile) -> tuple[str, str]:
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
        self,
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
        all_files = self._all_parsed(exclude_tests=exclude_tests)
        type_defs: dict[str, list[dict[str, Any]]] = {}
        methods_by_type: dict[str, list[tuple[dict[str, Any], str]]] = {}
        traits_by_type: dict[str, list[str]] = {}
        fn_by_name: dict[str, list[tuple[dict[str, Any], ParsedRustFile]]] = {}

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
                    owner, tr_name = self._resolve_method_owner(it, pf)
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
                owner, _ = self._resolve_method_owner(fn_it, pf)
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
                    # Keep truncated single block so caller still gets primary fields/methods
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

    def retrieve_relevant_items(
        self,
        query: str,
        *,
        top_k: int = 8,
        exclude_tests: bool = True,
        max_chars_per_item: int = 900,
        preferred_crates: set[str] | frozenset[str] | None = None,
    ) -> list[dict[str, Any]]:
        """CatCoder-style structure-preserving BM25 + structural-type RRF retrieval over repo items."""
        q_terms = _split_code_terms(query)
        if not q_terms:
            return []
        q_term_set = set(q_terms)
        q_idents = {
            tok.removeprefix("r#")
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query or "")
            if len(tok) >= 3 and tok.lower() not in _CODE_TERM_STOPWORDS
        }
        q_code_spans = "\n".join(re.findall(r"```[\s\S]*?```|`[^`\n]+`", query or ""))
        q_strong_idents = {
            tok.removeprefix("r#")
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", q_code_spans)
            if len(tok) >= 3 and tok.lower() not in _CODE_TERM_STOPWORDS
        }
        for path_expr in re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+", query or ""):
            for seg in path_expr.split("::"):
                seg = seg.removeprefix("r#")
                if len(seg) >= 3 and seg.lower() not in _CODE_TERM_STOPWORDS:
                    q_strong_idents.add(seg)
        for tok in q_idents:
            if "_" in tok or (any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok)):
                q_strong_idents.add(tok)

        all_files = self._all_parsed(exclude_tests=exclude_tests)
        file_lines_cache: dict[str, list[str]] = {}

        def _get_lines(rel_path: str) -> list[str]:
            if rel_path not in file_lines_cache:
                try:
                    file_lines_cache[rel_path] = (self.root / rel_path).read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    file_lines_cache[rel_path] = []
            return file_lines_cache[rel_path]

        docs: list[dict[str, Any]] = []
        for pf in all_files:
            for it in pf.items:
                if exclude_tests and it.get("is_test"):
                    continue
                if it.get("kind") not in ("fn", "struct", "enum", "trait", "type", "macro"):
                    continue
                rel = it["path"]
                s_ln = max(1, int(it.get("line") or 1))
                e_ln = min(int(it.get("end_line") or s_ln), s_ln + 35)
                lines = _get_lines(rel)
                body_text = "\n".join(lines[s_ln - 1 : min(len(lines), e_ln)])[:max_chars_per_item]
                body_tokens = _split_code_terms(body_text)
                struct_blob = " ".join([
                    str(it.get("name") or ""),
                    str(it.get("context") or ""),
                    str(it.get("enclosing") or ""),
                    str(it.get("path") or ""),
                    " ".join(str(x) for x in (it.get("callees") or ())[:12]),
                    " ".join(str(x) for x in (it.get("type_refs") or ())[:12]),
                    " ".join(str(x) for x in (it.get("fields") or ())[:10]),
                    " ".join(str(x) for x in (it.get("variants") or ())[:10]),
                ])
                struct_tokens = _split_code_terms(struct_blob)
                if not body_tokens and not struct_tokens:
                    continue
                docs.append({
                    "item": it,
                    "body_tf": Counter(body_tokens),
                    "body_len": len(body_tokens),
                    "struct_tf": Counter(struct_tokens),
                    "struct_len": len(struct_tokens),
                })

        if not docs:
            return []

        def _bm25_ranks(tf_key: str, len_key: str, k1: float, b: float) -> tuple[dict[int, int], dict[int, float], dict[int, bool]]:
            n_docs = len(docs)
            avg_len = sum(d[len_key] for d in docs) / max(1, n_docs)
            df: Counter[str] = Counter()
            for d in docs:
                for term in q_term_set:
                    if d[tf_key].get(term, 0) > 0:
                        df[term] += 1
            scored: list[tuple[float, int]] = []
            raw_scores: dict[int, float] = {}
            exact_hits: dict[int, bool] = {}
            for idx_d, d in enumerate(docs):
                dl = d[len_key]
                if dl <= 0:
                    continue
                score = 0.0
                tf_map = d[tf_key]
                for term in q_term_set:
                    tf = tf_map.get(term, 0)
                    if tf <= 0:
                        continue
                    idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
                    denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_len)))
                    score += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))
                if tf_key == "struct_tf":
                    it = d["item"]
                    iname = it.get("name")
                    if iname in q_strong_idents:
                        score += 4.0 if it.get("kind") in ("struct", "enum", "trait") else 2.5
                        exact_hits[idx_d] = True
                    elif iname in q_idents:
                        score += 1.0
                    elif set(it.get("type_refs") or ()) & q_idents:
                        score += 1.0
                if score > 0.0:
                    raw_scores[idx_d] = score
                    scored.append((-score, idx_d))
            scored.sort()
            return {idx_d: rank + 1 for rank, (_neg, idx_d) in enumerate(scored)}, raw_scores, exact_hits

        body_ranks, body_raw, _ = _bm25_ranks("body_tf", "body_len", k1=1.5, b=0.75)
        struct_ranks, struct_raw, exact_name_hits = _bm25_ranks("struct_tf", "struct_len", k1=1.2, b=0.5)
        pref_crates = {str(c) for c in (preferred_crates or ()) if c}
        fused: list[tuple[float, float, int]] = []
        for idx_d in set(body_ranks.keys()) | set(struct_ranks.keys()):
            rrf = 0.0
            if idx_d in body_ranks:
                rrf += 0.6 / (body_ranks[idx_d] + 60.0)
            if idx_d in struct_ranks:
                rrf += 0.4 / (struct_ranks[idx_d] + 60.0)
            if pref_crates and self.crate_for_path(docs[idx_d]["item"]["path"]) in pref_crates:
                rrf *= 2.0
            raw_comb = 0.6 * body_raw.get(idx_d, 0.0) + 0.4 * struct_raw.get(idx_d, 0.0)
            fused.append((-rrf, raw_comb, idx_d))
        fused.sort()

        second_raw = fused[1][1] if len(fused) > 1 else 0.0
        results: list[dict[str, Any]] = []
        for rank_i, (neg_rrf, raw_comb, idx_d) in enumerate(fused[:top_k]):
            it = docs[idx_d]["item"]
            ref_raw = second_raw if rank_i == 0 else fused[0][1]
            results.append({
                "path": it["path"],
                "line": it["line"],
                "end_line": it.get("end_line", it["line"]),
                "kind": it["kind"],
                "name": it["name"],
                "vis": it.get("vis", ""),
                "enclosing": it.get("enclosing"),
                "context": it.get("context", ""),
                "type_refs": list(it.get("type_refs") or ())[:8],
                "rrf_score": round(-neg_rrf, 6),
                "raw_body_score": round(body_raw.get(idx_d, 0.0), 4),
                "raw_struct_score": round(struct_raw.get(idx_d, 0.0), 4),
                "exact_name_match": bool(exact_name_hits.get(idx_d, False)),
                "top_margin": round(raw_comb / max(ref_raw, 1e-6), 4) if ref_raw > 0 else (99.0 if raw_comb > 0 else 0.0),
            })
        return results

    def _resolve_test_target_info(self, rel_path: str) -> tuple[str, str] | None:
        """Map a parsed test file path to Cargo (target_kind, target_name), or None if not runnable."""
        norm = rel_path.replace("\\", "/").lstrip("./")
        parts = norm.split("/")
        if "benches" in parts[:-1] or "examples" in parts[:-1]:
            return None
        pkg_dir = self._manifest_dir_for_path(norm)
        try:
            rel_pkg = (self.root / norm).resolve().relative_to(pkg_dir).as_posix()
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

    def _collect_test_index(self, *, exclude_regression_tests: bool = True) -> dict[str, Any]:
        """Index runnable Cargo test functions, 1-hop test helpers, and per-symbol test coverage."""
        all_files = self._all_parsed(exclude_tests=False)
        helper_refs_local: dict[tuple[str, str], set[str]] = {}
        helper_refs_global: dict[str, set[str]] = {}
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
                mod_path = str(it.get("module_path") or "")
                if exclude_regression_tests and _is_regression_item(rel, mod_path, fn_name):
                    continue
                is_runnable = bool(it.get("has_test_attr"))
                refs = {str(c).split("::")[-1].removeprefix("r#") for c in (it.get("callees") or ())}
                refs.update(str(t).removeprefix("r#") for t in (it.get("type_refs") or ()))
                refs.discard("")
                if not is_runnable and (it.get("is_test") or is_test_file):
                    helper_refs_local[(rel, fn_name)] = refs
                    helper_refs_global.setdefault(fn_name, set()).update(refs)

        for pf in all_files:
            rel = pf.rel_path
            t_info = self._resolve_test_target_info(rel)
            if t_info is None:
                continue
            target_kind, target_name = t_info
            manifest = self.manifest_for_path(rel)
            for it in pf.items:
                if it.get("kind") != "fn" or not it.get("has_body") or not it.get("has_test_attr"):
                    continue
                fn_name = str(it.get("name") or "").removeprefix("r#")
                mod_path = str(it.get("module_path") or "")
                if exclude_regression_tests and _is_regression_item(rel, mod_path, fn_name):
                    continue
                target_key = (manifest, target_kind, target_name)
                target_totals[target_key] = target_totals.get(target_key, 0) + 1
                direct_refs = {str(c).split("::")[-1].removeprefix("r#") for c in (it.get("callees") or ())}
                direct_refs.update(str(t).removeprefix("r#") for t in (it.get("type_refs") or ()))
                direct_refs.discard("")
                expanded_refs = set(direct_refs)
                for ref in direct_refs:
                    h_refs = helper_refs_local.get((rel, ref)) or helper_refs_global.get(ref)
                    if h_refs:
                        expanded_refs |= h_refs
                test_id = f"{manifest}:{target_kind}:{target_name or 'lib'}::{mod_path}::{fn_name}"
                for sym in expanded_refs:
                    sym_to_tests.setdefault(sym, set()).add(test_id)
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
                })
        return {
            "tests": test_entries,
            "target_totals": target_totals,
            "sym_to_tests": sym_to_tests,
        }

    def tests_per_symbol(self, *, exclude_regression_tests: bool = True) -> dict[str, set[str]]:
        return self._collect_test_index(exclude_regression_tests=exclude_regression_tests)["sym_to_tests"]

    def select_tests_for_slice(
        self,
        slice_symbols: set[str] | list[str] = (),
        slice_files: set[str] | list[str] = (),
        *,
        max_hops: int = 2,
        exclude_regression_tests: bool = True,
    ) -> dict[str, Any]:
        """Derive reduced test suite T_R from inter-procedural program slice P_S."""
        all_prod = self._all_parsed(exclude_tests=True)
        seed_syms = {
            str(s).split("::")[-1].strip().removeprefix("r#")
            for s in (slice_symbols or ())
            if str(s).strip()
        }
        norm_files = {str(f).replace("\\", "/").lstrip("./") for f in (slice_files or ()) if f}
        if not seed_syms and norm_files:
            for pf in all_prod:
                if pf.rel_path in norm_files:
                    for it in pf.items:
                        if not it.get("is_test") and it.get("kind") in (
                            "fn", "struct", "enum", "trait", "macro", "type", "const", "static"
                        ):
                            nm = str(it.get("name") or "").removeprefix("r#")
                            if nm and nm not in _GENERIC_SLICE_STOPWORDS:
                                seed_syms.add(nm)
        if not seed_syms:
            return {
                "slice_symbols": [],
                "direct_tests": [],
                "impact_tests": [],
                "recommended_targets": [],
                "target_totals": {},
            }

        # Expand P_S^inter upward (callee -> caller) with hub damping and size cap to avoid utility explosion.
        inter_syms = set(seed_syms)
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
            for ms in getattr(pf, "match_sites", ()):
                if ms.get("is_test"):
                    continue
                pat_types = set(ms.get("pattern_types") or ())
                if pat_types & seed_syms and ms.get("fn_name"):
                    inter_syms.add(str(ms["fn_name"]).removeprefix("r#"))

        max_inter_syms = 120
        frontier = {
            s for s in inter_syms
            if s not in _GENERIC_SLICE_STOPWORDS and (s in seed_syms or caller_degree.get(s, 0) <= 30)
        } or set(seed_syms)
        for _hop in range(max(0, max_hops)):
            if len(inter_syms) >= max_inter_syms:
                break
            next_frontier: set[str] = set()
            for pf in all_prod:
                for ce in pf.call_edges:
                    if ce.get("is_test"):
                        continue
                    callee_base = str(ce.get("callee") or "").split("::")[-1].removeprefix("r#")
                    caller_base = str(ce.get("caller") or "").removeprefix("r#")
                    if callee_base in frontier and caller_base and caller_base not in inter_syms:
                        inter_syms.add(caller_base)
                        if caller_base not in _GENERIC_SLICE_STOPWORDS and caller_degree.get(caller_base, 0) <= 30:
                            next_frontier.add(caller_base)
                        if len(inter_syms) >= max_inter_syms:
                            break
                if len(inter_syms) >= max_inter_syms:
                    break
            frontier = next_frontier
            if not frontier:
                break

        effective_seed = {s for s in seed_syms if s not in _GENERIC_SLICE_STOPWORDS} or seed_syms
        effective_inter = {s for s in inter_syms if s not in _GENERIC_SLICE_STOPWORDS} or inter_syms
        idx = self._collect_test_index(exclude_regression_tests=exclude_regression_tests)
        direct_tests: list[dict[str, Any]] = []
        impact_tests: list[dict[str, Any]] = []
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

        for t in idx["tests"]:
            refs = t["refs"]
            if refs & effective_seed:
                entry = {k: v for k, v in t.items() if k != "refs"}
                entry["tier"] = 1
                direct_tests.append(entry)
                grouped.setdefault((t["manifest"], t["target_kind"], t["target_name"]), []).append(entry)
            elif refs & effective_inter:
                entry = {k: v for k, v in t.items() if k != "refs"}
                entry["tier"] = 2
                impact_tests.append(entry)
                grouped.setdefault((t["manifest"], t["target_kind"], t["target_name"]), []).append(entry)

        recommended_targets: list[dict[str, Any]] = []
        target_totals = idx["target_totals"]
        seed_manifests = {self.manifest_for_path(f) for f in norm_files} if norm_files else set()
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
                # Filter lib unit tests to matched module(s) when selective; keep unfiltered if broad.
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

    def detect_scope_patterns(
        self,
        rel_files: list[str],
        issue_text: str = "",
        *,
        mentions_lifetime: bool = False,
        lifetime_cleanup_wording: bool = False,
    ) -> dict[str, Any]:
        """Detect horizontal cross-binary or crate-wide lifetime refactoring scope."""
        norm_files = [
            str(f).split(":", 1)[0].replace("\\", "/").lstrip("./")
            for f in (rel_files or ()) if f
        ]
        norm_set = set(norm_files)
        out: dict[str, Any] = {
            "cross_binary_shared_refactor": False,
            "crate_wide_lifetime_cleanup": False,
            "sibling_bins": [],
            "lifetime_files": [],
        }
        if not norm_files:
            return out

        def _bin_stem(rel: str) -> str:
            if "/src/bin/" in rel:
                tail = rel.split("/src/bin/", 1)[1]
            elif rel.startswith("src/bin/"):
                tail = rel[len("src/bin/"):]
            else:
                return ""
            head = tail.split("/", 1)[0]
            return head[:-3] if head.endswith(".rs") else head

        touches_bin = any(_bin_stem(f) for f in norm_files)
        if not touches_bin and not (mentions_lifetime and lifetime_cleanup_wording):
            return out

        all_prod = self._all_parsed(exclude_tests=True)
        seed_manifests = {self.manifest_for_path(f) for f in norm_files}

        if touches_bin:
            bin_names = {_bin_stem(pf.rel_path) for pf in all_prod if _bin_stem(pf.rel_path)}
            if len(bin_names) >= 2:
                touched_bins = {_bin_stem(f) for f in norm_files if _bin_stem(f)}
                sibling_bins = [
                    b for b in sorted(bin_names)
                    if b not in touched_bins
                    and issue_text
                    and re.search(
                        rf"(?<![A-Za-z0-9_])(?:cargo[-_])?{r'[-_]'.join(re.escape(p) for p in re.split(r'[-_]+', b) if p)}(?![A-Za-z0-9_])",
                        issue_text,
                        re.IGNORECASE,
                    )
                ]
                touches_shared = any(
                    not _bin_stem(f) and not _is_test_rel_path(f) and f.endswith(".rs")
                    for f in norm_set
                )
                if sibling_bins or touches_shared or (len(touched_bins) >= 2 and not touches_shared):
                    out["cross_binary_shared_refactor"] = True
                    out["sibling_bins"] = sibling_bins

        if mentions_lifetime and lifetime_cleanup_wording:
            lt_re = re.compile(r"'(?!static\b|_+\b)[A-Za-z_]\w*")
            lt_files: list[str] = []
            for pf in all_prod:
                if self.manifest_for_path(pf.rel_path) not in seed_manifests:
                    continue
                if any(
                    not it.get("is_test")
                    and it.get("kind") in ("trait", "fn")
                    and (it.get("kind") == "trait" or str(it.get("vis") or "").startswith("pub") or "trait " in str(it.get("enclosing") or ""))
                    and lt_re.search(str(it.get("context") or ""))
                    for it in pf.items
                ):
                    lt_files.append(pf.rel_path)
            if len(lt_files) >= 2:
                out["crate_wide_lifetime_cleanup"] = True
                out["lifetime_files"] = lt_files[:12]

        return out

    def summarize_horizontal_scope(
        self,
        rel_files: list[str],
        *,
        mode: str = "lifetime",
        sibling_bins: tuple[str, ...] | list[str] = (),
        max_chars: int = 1600,
    ) -> str:
        """Render a centrality-ranked horizontal sibling/shared-API inventory for Suggester and Verifier."""
        norm_files = [
            str(f).split(":", 1)[0].replace("\\", "/").lstrip("./")
            for f in (rel_files or ()) if f
        ]
        norm_set = set(norm_files)
        if not norm_set:
            return ""
        all_prod = self._all_parsed(exclude_tests=True)
        seed_manifests = {self.manifest_for_path(f) for f in norm_set}
        crate_files = [pf for pf in all_prod if self.manifest_for_path(pf.rel_path) in seed_manifests]

        # Precompute topological centrality within the crate from `use` references & `lib.rs` re-exports.
        use_refs_all: Counter[str] = Counter()
        bin_use_refs: Counter[str] = Counter()
        lib_reexports: set[str] = set()
        for pf in crate_files:
            rel = pf.rel_path
            is_bin = rel.startswith("src/bin/") or "/src/bin/" in rel
            crate_ident = self.crate_for_path(rel)
            try:
                raw_head = (self.root / rel).read_text(encoding="utf-8", errors="replace")[:8000]
            except OSError:
                raw_head = ""
            if rel.endswith("lib.rs"):
                for m in re.finditer(r"\bpub\s+(?:mod|use)\s+(?:crate::)?([A-Za-z_]\w*)", raw_head):
                    lib_reexports.add(m.group(1))
            seen_mods_here: set[str] = set()
            for m in re.finditer(rf"\buse\s+(?:crate|{re.escape(crate_ident)})::([A-Za-z_]\w*)", raw_head):
                mod_tok = m.group(1)
                if mod_tok not in seen_mods_here:
                    seen_mods_here.add(mod_tok)
                    use_refs_all[mod_tok] += 1
                    if is_bin:
                        bin_use_refs[mod_tok] += 1

        def _mod_stem(rel: str) -> str:
            stem = Path(rel).stem
            return Path(rel).parent.name if stem == "mod" else stem

        lines: list[str] = []
        if mode == "lifetime":
            lt_re = re.compile(r"'(?!static\b|_+\b)[A-Za-z_]\w*")

            def _is_suspect_lifetime(sig: str) -> bool:
                m = re.search(r"(?:fn|struct|enum|trait)\s+[A-Za-z_]\w*\s*<([^>]+)>", sig)
                if not m:
                    return False
                decl = lt_re.findall(m.group(1))
                if not decl:
                    return False
                uniq = set(decl)
                if len(uniq) >= 2:
                    return True
                is_rpitit = "async fn " in sig or "Future +" in sig or "-> impl " in sig
                if is_rpitit and all(has_non_ref_param_lifetime(sig, lt) for lt in uniq):
                    return any(len(re.findall(rf"{re.escape(lt)}\b", sig)) <= 1 for lt in uniq)
                if any(len(re.findall(rf"{re.escape(lt)}\b", sig)) <= 2 for lt in uniq):
                    return True
                return is_rpitit

            per_file: dict[str, list[tuple[bool, bool, int, str]]] = {}
            for pf in crate_files:
                for it in pf.items:
                    if it.get("is_test") or it.get("kind") not in ("trait", "fn", "struct", "enum"):
                        continue
                    ctx = str(it.get("context") or "").strip()
                    vis = str(it.get("vis") or "")
                    enc = str(it.get("enclosing") or "")
                    is_trait = it.get("kind") == "trait" or "trait " in enc
                    if not (is_trait or vis.startswith("pub")) or not lt_re.search(ctx):
                        continue
                    suspect = _is_suspect_lifetime(ctx)
                    enc_tag = f" ({enc})" if enc else ""
                    suspect_tag = " [suspect]" if suspect else ""
                    line_txt = f"- {pf.rel_path}:{it['line']}{suspect_tag} [{it['kind']}] {it['name']}{enc_tag}: {ctx[:320]}"
                    per_file.setdefault(pf.rel_path, []).append((suspect, is_trait, int(it["line"]), line_txt))
            if not per_file:
                return ""

            # Sort files by structural centrality: trait-defining / lib-exported / imported modules first.
            ranked_files = sorted(
                per_file.keys(),
                key=lambda r: (
                    0 if any(t for _s, t, _, _ in per_file[r]) else 1,
                    0 if r not in norm_set else 1,
                    0 if _mod_stem(r) in lib_reexports else 1,
                    -use_refs_all[_mod_stem(r)],
                    -len(per_file[r]),
                    r,
                ),
            )
            lines.append("Crate-Wide Lifetime / Trait Inventory (file overview first, then prioritized signatures):")
            used = len(lines[0])
            for rel in ranked_files[:12]:
                t_cnt = sum(1 for _s, t, _, _ in per_file[rel] if t)
                ov = f"  * {rel}: traits/trait-fns={t_cnt}, pub-lt={len(per_file[rel])}"
                if used + len(ov) + 1 > max_chars // 2:
                    break
                lines.append(ov)
                used += len(ov) + 1
            per_file_sorted = {
                rel: sorted(items, key=lambda x: (0 if x[0] else 1, 0 if x[1] else 1, x[2]))
                for rel, items in per_file.items()
            }
            # Round-robin 1 signature per file first so one large file does not starve sibling traits.
            for pass_slice in (slice(0, 1), slice(1, 2), slice(2, None)):
                for rel in ranked_files:
                    for _sus, _is_tr, _ln, txt in per_file_sorted[rel][pass_slice]:
                        if used + len(txt) + 1 > max_chars:
                            return "\n".join(lines)
                        lines.append(txt)
                        used += len(txt) + 1
            return "\n".join(lines)

        if mode == "cross_binary":
            sib_set = set(sibling_bins or ())
            if not sib_set:
                target_bins: set[str] = set()
                for p in norm_set:
                    parts = Path(p).parts
                    if "bin" in parts and parts.index("bin") + 1 < len(parts):
                        target_bins.add(parts[parts.index("bin") + 1].removesuffix(".rs"))
                for pf in crate_files:
                    parts = Path(pf.rel_path).parts
                    if "bin" in parts and parts.index("bin") + 1 < len(parts):
                        bname = parts[parts.index("bin") + 1].removesuffix(".rs")
                        if bname not in target_bins:
                            sib_set.add(bname)
            sib_entries: list[tuple[tuple[int, int, int, str], str, str]] = []
            lib_candidates: list[tuple[tuple[int, int, int, int, str], str]] = []
            for pf in crate_files:
                rel = pf.rel_path
                is_bin = rel.startswith("src/bin/") or "/src/bin/" in rel
                if not is_bin:
                    pubs = [
                        f"{it['name']}({it['kind']})"
                        for it in pf.items
                        if not it.get("is_test") and str(it.get("vis") or "").startswith("pub") and it.get("kind") in ("fn", "struct", "trait")
                    ]
                    if rel.endswith("lib.rs"):
                        try:
                            raw_lib = (self.root / rel).read_text(encoding="utf-8", errors="replace")
                            reexp = [ln.strip() for ln in raw_lib.splitlines() if ln.lstrip().startswith("pub use ")]
                        except OSError:
                            reexp = []
                        tag = "; ".join(reexp)[:180] or ", ".join(dict.fromkeys(pubs))[:160]
                    else:
                        tag = ", ".join(dict.fromkeys(pubs))[:160]
                    if tag:
                        stem = _mod_stem(rel)
                        rank_key = (
                            0 if rel.endswith("lib.rs") else 1,
                            -bin_use_refs[stem],
                            0 if stem in lib_reexports else 1,
                            -len(pubs),
                            rel,
                        )
                        lib_candidates.append((rank_key, f"- {rel}: {tag}"))
                elif any(f"/bin/{sb}/" in rel or f"/bin/{sb}.rs" in rel or rel.startswith(f"src/bin/{sb}/") or rel == f"src/bin/{sb}.rs" for sb in sib_set):
                    crate_ident = self.crate_for_path(rel)
                    try:
                        raw = (self.root / rel).read_text(encoding="utf-8", errors="replace")
                        crate_uses = [
                            ln.strip() for ln in raw.splitlines()
                            if ln.lstrip().startswith(("use crate::", f"use {crate_ident}::"))
                        ][:6]
                    except OSError:
                        crate_uses = []
                    fns = [it["name"] for it in pf.items if it.get("kind") == "fn" and not it.get("is_test")][:8]
                    parts = Path(rel).parts
                    bkey = parts[parts.index("bin") + 1].removesuffix(".rs") if "bin" in parts and parts.index("bin") + 1 < len(parts) else rel
                    is_thin_main = rel.endswith("/main.rs") and not crate_uses and len(fns) <= 2
                    sib_rank = (1 if is_thin_main else 0, -len(crate_uses), -len(fns), rel)
                    sib_entries.append((sib_rank, bkey, f"- {rel}: imports={crate_uses}; fns={fns}"))
            sib_entries.sort(key=lambda x: x[0])
            lib_candidates.sort(key=lambda x: x[0])
            used = 0
            if sib_entries:
                lines.append("Sibling Binary Imports & Helpers:")
                used = len(lines[0])
                per_bin_seen: Counter[str] = Counter()
                for _rk, bkey, sl in sib_entries:
                    if per_bin_seen[bkey] >= 2:
                        continue
                    if used + len(sl) + 1 > max_chars // 2:
                        continue
                    per_bin_seen[bkey] += 1
                    lines.append(sl)
                    used += len(sl) + 1
            if lib_candidates:
                hdr = "Shared Library Modules & Public Exports (ranked by lib.rs / binary import centrality):"
                lines.append(hdr)
                used += len(hdr) + 1
                for _k, lt in lib_candidates[:10]:
                    if used + len(lt) + 1 > max_chars:
                        break
                    lines.append(lt)
                    used += len(lt) + 1
            return "\n".join(lines)[:max_chars]

        return ""

    def build_fault_chains(
        self,
        seed_symbols: list[str],
        seed_files: list[str] | None = None,
        max_chains: int = 3,
        max_depth: int = 3,
        *,
        dynamic_hits: list[dict[str, Any]] | None = None,
        reduced_tests: list[str] | None = None,
        issue_symbols: list[str] | None = None,
        bm25_seeds: list[str] | None = None,
        excluded_nodes: set[str] | frozenset[str] | None = None,
        issue_text: str = "",
    ) -> list[dict[str, Any]]:
        """Build 1..max_chains fault chains ranked by slice-weighted Ochiai & dynamic panic hits (SL_R)."""
        all_files = self._all_parsed(exclude_tests=True)
        excluded_set = {
            str(x).replace("\\", "/").lstrip("./")
            for x in (excluded_nodes or ())
            if x
        }
        fn_defs: dict[str, list[dict[str, Any]]] = {}
        prod_caller_counts: Counter[str] = Counter()
        imports_by_file: dict[str, set[str]] = {}
        for pf in all_files:
            imp_toks: set[str] = set()
            for imp in getattr(pf, "imports", ()) or ():
                raw_imp = str(imp.get("path") or "")
                for seg in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", raw_imp):
                    imp_toks.add(seg)
            imports_by_file[pf.rel_path] = imp_toks
            for ce in pf.call_edges:
                if not ce.get("is_test"):
                    cb = str(ce.get("callee") or "").split("::")[-1].removeprefix("r#")
                    if cb:
                        prod_caller_counts[cb] += 1
            for it in pf.items:
                if not it.get("is_test"):
                    fn_defs.setdefault(it["name"], []).append(it)

        def _is_excluded(item: dict[str, Any]) -> bool:
            if not excluded_set:
                return False
            p = str(item.get("path") or "").replace("\\", "/").lstrip("./")
            nm = str(item.get("name") or "").removeprefix("r#")
            return p in excluded_set or f"{p}:{nm}" in excluded_set

        dyn_file_lines: dict[str, set[int]] = {}
        dyn_syms: set[str] = set()
        for hit in dynamic_hits or ():
            if not isinstance(hit, dict):
                continue
            hp = str(hit.get("path") or "").replace("\\", "/").lstrip("./")
            hs = str(hit.get("symbol") or "").split("::")[-1].strip().removeprefix("r#")
            hl = hit.get("line")
            if hp and isinstance(hl, int) and hl > 0:
                dyn_file_lines.setdefault(hp, set()).add(hl)
            if hs:
                dyn_syms.add(hs)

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

        def _matches_owner(enc: str, owner: str) -> bool:
            return bool(owner) and (
                enc == owner
                or enc.startswith(owner + "<")
                or owner in re.findall(r"[A-Za-z_]\w*", enc)
            )
        test_cov = self.tests_per_symbol(exclude_regression_tests=True)
        if reduced_tests is not None:
            tr_ids = set(reduced_tests)
        elif test_cov:
            sel = self.select_tests_for_slice(
                list(seed_symbols or ()) + sorted(dyn_syms),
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
            pth = str(item.get("path") or "")
            l_start = int(item.get("line") or 0)
            l_end = int(item.get("end_line") or l_start)
            if pth in dyn_file_lines and any(l_start <= ln <= l_end for ln in dyn_file_lines[pth]):
                score += 5.0
                reasons.append("dynamic_backtrace_span")
            elif nm in dyn_syms:
                score += 3.0
                reasons.append("dynamic_backtrace_symbol")
            enc = str(item.get("enclosing") or "")
            owner_matched = any(_matches_owner(enc, ow) for ow in issue_owned.get(nm, ()))
            sym_matched = (nm in issue_bare) or owner_matched
            if sym_matched:
                score += 2.0
                reasons.append("issue_contract_match")
            elif nm in bm25_bare:
                score += 0.5
                reasons.append("bm25_seed_match")
            elif set(item.get("type_refs") or ()) & issue_clean:
                score += 1.0
                reasons.append("issue_type_overlap")
            cov = test_cov.get(nm, set())
            if tr_ids and cov:
                in_tr = len(cov & tr_ids)
                out_tr = len(cov - tr_ids)
                ochiai = in_tr / ((len(cov) * len(tr_ids)) ** 0.5)
                score += 2.5 * ochiai
                if in_tr > 0 and out_tr == 0:
                    reasons.append(f"tr_focused({in_tr})")
                elif out_tr > in_tr * 4 and in_tr > 0:
                    score -= min(2.0, 0.5 * math.log2(out_tr / max(1, in_tr)))
                    reasons.append(f"utility_penalized({in_tr}/{len(cov)})")
            if prod_caller_counts.get(nm, 0) > 30 and nm not in dyn_syms and not sym_matched:
                score -= 1.5
                reasons.append("hub_damped")
            if nm in _GENERIC_SLICE_STOPWORDS and nm not in dyn_syms and not sym_matched:
                score -= 2.0
            if item.get("has_body"):
                score += 0.3
            return round(score, 4), reasons

        ordered_seeds: list[str] = []
        for s in list(dyn_syms) + list(seed_symbols or ()):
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
                root_crate = self.crate_for_path(root_item["path"])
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
                cur_file = root_item["path"]
                cur_callees = list(root_item.get("callees", []))
                visited = {root_item["name"]}
                for depth in range(max_depth):
                    cur_crate = self.crate_for_path(cur_file)
                    cur_imps = imports_by_file.get(cur_file, set())
                    scored_cands: list[tuple[float, int, int, str, dict[str, Any], list[str]]] = []
                    for cname in cur_callees:
                        cb = cname.split("::")[-1].removeprefix("r#")
                        if cb in visited:
                            continue
                        for cand in fn_defs.get(cb, []):
                            if cand["kind"] != "fn" or _is_excluded(cand):
                                continue
                            sc, rs = _score_item(cand)
                            cand_crate = self.crate_for_path(cand["path"])
                            if cand["path"] == cur_file:
                                sc += 1.2
                            elif cand_crate and cand_crate == cur_crate:
                                sc += 0.6
                            elif cand_crate and cand_crate.replace("-", "_") in cur_imps:
                                sc += 0.8
                            elif cur_crate and cand_crate and cand_crate != cur_crate and cb not in cur_imps:
                                sc -= 2.0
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

        merged_seed_files = list(dict.fromkeys(list(dyn_file_lines.keys()) + list(seed_files or ())))
        for sf in merged_seed_files:
            if len(chains) >= max_chains:
                break
            pf = self.get_parsed_file((self.root / sf).resolve())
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
            bm25_hits = self.retrieve_relevant_items(issue_text, top_k=max(3, max_chains * 2), exclude_tests=True)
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
        self,
        chains_dict: list[dict[str, Any]],
        *,
        context_paths: set[str] | frozenset[str] = frozenset(),
        exclude_tests: bool = True,
    ) -> list[dict[str, Any]]:
        """Align candidate ChainNodes with CKG definitions, spans, and visibility."""
        all_files = self.iter_parsed_files(exclude_tests=exclude_tests)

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
                    pf = self.get_parsed_file((self.root / p).resolve())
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
        self,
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

        payload = parsed_payload
        if payload is None and clean_target and not norm_path:
            try:
                payload = self.query_neighborhood(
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
            pf = self.get_parsed_file((self.root / norm_path).resolve())
            if pf is not None:
                structured_hint = True
                if not defs_for_consumers:
                    defs_for_consumers = [
                        it for it in pf.items
                        if not (exclude_tests and it.get("is_test")) and it.get("kind") in ("enum", "fn", "trait")
                    ][:2]
                try:
                    sub = self.build_module_call_subgraph([norm_path], max_neighbors=min(6, limit), exclude_tests=exclude_tests)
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
                        for other_pf in self.iter_parsed_files(exclude_tests=exclude_tests):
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


def make_rust_ckg_tool(root: Path, graph: RustCodeGraph | None = None):
    ckg = graph or RustCodeGraph(root)

    @tool
    def inspect_rust_neighborhood(
        target: str,
        kind: str = "",
        hops: int = 1,
        exclude_tests: bool = True,
    ) -> str:
        """Inspect Rust symbol, `Type::method`, or `file[:line|symbol]` via CKG (definitions, structure tree, callers/callees, types)."""
        try:
            res = ckg.query_neighborhood(target=target, kind=kind, hops=hops, exclude_tests=exclude_tests)
            return json.dumps(res, ensure_ascii=False, separators=(",", ":"))
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    return inspect_rust_neighborhood, ckg
