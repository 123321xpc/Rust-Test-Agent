"""Program slicing utilities (P1 dynamic criterion + P2 intra-procedural skeleton slice)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
import sys
from typing import Any

if "rust_ckg" in sys.modules:
    _rust_ckg = sys.modules["rust_ckg"]
else:
    _ckg_spec = importlib.util.spec_from_file_location("rust_ckg", Path(__file__).with_name("rust_ckg.py"))
    _rust_ckg = importlib.util.module_from_spec(_ckg_spec)
    _ckg_spec.loader.exec_module(_rust_ckg)
RustToken = _rust_ckg.RustToken
tokenize_rust = _rust_ckg.tokenize_rust

_RUST_STD_FRAME_PREFIXES = (
    "/rustc/",
    "/.cargo/",
    "/library/core/",
    "/library/std/",
    "/library/alloc/",
)
_BACKTRACE_FN_RE = re.compile(r"^\s*\d+:\s*(.+?)\s*$")
_BACKTRACE_AT_RE = re.compile(r"^\s*(?:->\s*)?(?:at\s+)?((?:\./)?(?:[\w.-]+/)*[\w.-]+\.rs):(\d+)(?::\d+)?(?:\s*\(in\s+([^)]+)\))?")
_PANIC_LOC_RE = re.compile(r"panicked at .*?(?:,\s*|\s+)((?:\./)?(?:[\w.-]+/)*[\w.-]+\.rs):(\d+)(?::\d+)?")
_HASH_SUFFIX_RE = re.compile(r"::h[0-9a-f]{8,}$")
_GENERIC_SUFFIX_RE = re.compile(r"<[^<>]*>")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_SLICE_IGNORE_IDENTS = frozenset({
    "self", "Self", "mut", "ref", "let", "if", "else", "match", "for", "while",
    "loop", "return", "break", "continue", "true", "false", "Some", "None",
    "Ok", "Err", "pub", "fn", "in", "as", "where", "crate", "super", "mod",
    "use", "struct", "enum", "trait", "impl", "type", "const", "static", "async",
    "await", "move", "unsafe",
})


def _clean_backtrace_symbol(raw_fn: str) -> tuple[str, str]:
    """Normalize a Rust symbol from panic backtraces into (full_symbol, leaf_symbol)."""
    sym = raw_fn.strip()
    sym = _HASH_SUFFIX_RE.sub("", sym)
    while "<" in sym and ">" in sym:
        updated = _GENERIC_SUFFIX_RE.sub("", sym)
        if updated == sym:
            break
        sym = updated
    sym = sym.replace("<", "").replace(">", "").strip(": ")
    if "::{{closure}}" in sym:
        sym = sym.split("::{{closure}}", 1)[0]
    leaf = sym.split("::")[-1].strip().removeprefix("r#") if sym else ""
    return sym, leaf


def _normalize_project_path(raw_path: str) -> str:
    rel = raw_path.strip().replace("\\", "/")
    if rel.startswith("./"):
        rel = rel[2:]
    return rel


def extract_project_frames_from_text(text: str) -> list[dict[str, Any]]:
    """Extract deduplicated repository-local panic frames (path, line, symbol) from test output."""
    if not text or ("panicked at" not in text and "stack backtrace:" not in text and "at " not in text):
        return []

    frames: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()
    current_fn = ""
    in_trace = False

    for line in text.splitlines():
        if "stack backtrace:" in line:
            in_trace = True
            current_fn = ""
            continue
        if in_trace and (not line.strip() or line.startswith("test result:")):
            in_trace = False
            current_fn = ""

        m_panic = _PANIC_LOC_RE.search(line)
        if m_panic:
            rel = _normalize_project_path(m_panic.group(1))
            ln = int(m_panic.group(2))
            if rel and not any(tok in rel for tok in _RUST_STD_FRAME_PREFIXES):
                key = (rel, ln, "")
                if key not in seen:
                    seen.add(key)
                    frames.append({"path": rel, "line": ln, "symbol": "", "kind": "panic"})

        if in_trace:
            m_fn = _BACKTRACE_FN_RE.match(line)
            if m_fn:
                current_fn = m_fn.group(1).strip()
                continue

        m_at = _BACKTRACE_AT_RE.match(line)
        if m_at:
            rel = _normalize_project_path(m_at.group(1))
            ln = int(m_at.group(2))
            inline_fn = (m_at.group(3) or "").strip()
            raw_fn = inline_fn or current_fn
            if not rel or any(tok in rel for tok in _RUST_STD_FRAME_PREFIXES):
                continue
            full_sym, leaf = _clean_backtrace_symbol(raw_fn)
            if leaf.startswith("__test_regression_"):
                continue
            key = (rel, ln, leaf)
            if key not in seen:
                seen.add(key)
                frames.append({
                    "path": rel,
                    "line": ln,
                    "symbol": leaf,
                    **({"full_symbol": full_sym} if full_sym else {}),
                    "kind": "backtrace",
                })
    return frames


def extract_dynamic_observations(state: Any) -> dict[str, Any]:
    """Aggregate Red-phase panic frames, failing tests, and dynamically invoked production symbols."""
    frames: list[dict[str, Any]] = []
    seen_frames: set[tuple[str, int, str]] = set()
    files: list[str] = []
    symbols: list[str] = []
    failed_tests: list[str] = []

    def _add_unique(dst: list[str], value: str) -> None:
        v = str(value or "").strip()
        if v and v not in dst:
            dst.append(v)

    def _ingest_frame(fr: dict[str, Any]) -> None:
        rel = _normalize_project_path(str(fr.get("path") or ""))
        ln = int(fr.get("line") or 0)
        sym = str(fr.get("symbol") or "").split("::")[-1].strip().removeprefix("r#")
        if not rel or ln <= 0:
            return
        key = (rel, ln, sym)
        if key not in seen_frames:
            seen_frames.add(key)
            entry = {"path": rel, "line": ln, "symbol": sym}
            if fr.get("full_symbol"):
                entry["full_symbol"] = str(fr["full_symbol"])
            frames.append(entry)
        if not rel.startswith("tests/") and "/tests/" not in rel:
            _add_unique(files, rel)
        if sym and not sym.startswith(("test_", "__test_regression_")):
            _add_unique(symbols, sym)

    for obs in getattr(state, "_red_observations", ()) or ():
        if not isinstance(obs, dict):
            continue
        for fr in obs.get("frames") or ():
            if isinstance(fr, dict):
                _ingest_frame(fr)
        for ft in obs.get("failures") or ():
            _add_unique(failed_tests, ft)

    for (_rel_manifest, _tgt), info in (getattr(state, "_reproduced_regressions", {}) or {}).items():
        if not isinstance(info, dict):
            continue
        for fr in info.get("frames") or ():
            if isinstance(fr, dict):
                _ingest_frame(fr)
        for ft in info.get("failures") or ():
            _add_unique(failed_tests, ft)

    ckg = getattr(state, "ckg", None)
    root = getattr(state, "root", None)
    if ckg is not None and root is not None:
        root_path = Path(root).resolve()
        reg_files = getattr(state, "regression_files", None) or {}
        for rel_file in list(reg_files.keys()):
            parsed = ckg.get_parsed_file((root_path / rel_file).resolve())
            if parsed is None:
                continue
            for it in parsed.items:
                if it.get("kind") != "fn":
                    continue
                for ce in it.get("callees") or ():
                    leaf = str(ce).split("::")[-1].strip().removeprefix("r#")
                    if leaf and leaf not in _SLICE_IGNORE_IDENTS and not leaf.startswith("assert"):
                        _add_unique(symbols, leaf)
                for tr in it.get("type_refs") or ():
                    if tr and tr not in _SLICE_IGNORE_IDENTS:
                        _add_unique(symbols, str(tr))

    return {
        "frames": frames[:16],
        "files": files[:10],
        "symbols": symbols[:24],
        "failed_tests": failed_tests[:16],
    }


def _tokens_by_line(tokens: list[RustToken], line_offset: int) -> dict[int, list[RustToken]]:
    by_line: dict[int, list[RustToken]] = {}
    for tok in tokens:
        by_line.setdefault(tok.line + line_offset, []).append(tok)
    return by_line


def _find_matching_brace(tokens: list[RustToken], open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(tokens)):
        txt = tokens[idx].text
        if txt == "{":
            depth += 1
        elif txt == "}":
            depth -= 1
            if depth == 0:
                return idx
    return len(tokens) - 1


def _find_foldable_blocks(
    tokens: list[RustToken],
    body_open_idx: int,
    body_close_idx: int,
    line_offset: int,
    focus_lines: set[int],
    focus_syms: set[str],
    min_fold_lines: int = 7,
) -> tuple[list[tuple[int, int]], set[int]]:
    """Find non-criterion nested `{...}` blocks to fold and structural header/wildcard lines to keep."""
    foldable: list[tuple[int, int]] = []
    important_lines: set[int] = set()
    idx = body_open_idx + 1
    while idx < body_close_idx:
        if tokens[idx].text != "{":
            idx += 1
            continue
        close_idx = min(body_close_idx - 1, _find_matching_brace(tokens, idx))
        open_line = tokens[idx].line + line_offset
        close_line = tokens[close_idx].line + line_offset
        span = close_line - open_line + 1

        # Look slightly back for the arm pattern / control header (e.g. `Foo::Bar(_) => {` or `if cond {`).
        hdr_start = max(body_open_idx + 1, idx - 24)
        hdr_line = tokens[hdr_start].line + line_offset
        for back in range(idx - 1, hdr_start - 1, -1):
            t_txt = tokens[back].text
            if t_txt in (";", "{", "}", ","):
                hdr_start = back + 1
                break
        if hdr_start <= idx - 1:
            hdr_line = tokens[hdr_start].line + line_offset

        hdr_tokens = [tokens[k].text.removeprefix("r#") for k in range(hdr_start, idx + 1)]
        is_wildcard_arm = "=>" in hdr_tokens and "_" in hdr_tokens
        block_idents = {
            tokens[k].text.removeprefix("r#")
            for k in range(hdr_start, close_idx + 1)
            if tokens[k].kind == "IDENT"
        }

        if open_line >= close_line:
            idx = close_idx + 1
            continue

        important_lines.add(open_line)
        important_lines.add(close_line)
        for ln in range(max(open_line - 2, hdr_line), open_line + 1):
            important_lines.add(ln)
        if is_wildcard_arm:
            important_lines.update(range(hdr_line, close_line + 1))

        has_focus_line = any(open_line <= fl <= close_line for fl in focus_lines)
        has_focus_sym = bool(block_idents & focus_syms)

        if span >= min_fold_lines and not has_focus_line and not is_wildcard_arm and not has_focus_sym:
            foldable.append((open_line + 1, close_line - 1))
            idx = close_idx + 1
        else:
            idx += 1

    return foldable, important_lines


def _extract_relevant_bindings(
    by_line: dict[int, list[RustToken]],
    start_line: int,
    end_line: int,
    focus_syms: set[str],
) -> tuple[set[int], set[str]]:
    """Collect `let <var> = ...` lines mentioning criterion symbols and propagate bound var names."""
    kept_bindings: set[int] = set()
    expanded_syms = set(focus_syms)
    for ln in range(start_line, end_line + 1):
        toks = by_line.get(ln)
        if not toks:
            continue
        texts = [t.text for t in toks]
        if "let" not in texts or "=" not in texts:
            continue
        eq_pos = texts.index("=")
        lhs_idents = [
            toks[i].text.removeprefix("r#")
            for i in range(texts.index("let") + 1, eq_pos)
            if toks[i].kind == "IDENT" and toks[i].text not in _SLICE_IGNORE_IDENTS
        ]
        rhs_idents = {
            toks[i].text.removeprefix("r#")
            for i in range(eq_pos + 1, len(toks))
            if toks[i].kind == "IDENT" and toks[i].text not in _SLICE_IGNORE_IDENTS
        }
        if (set(lhs_idents) & expanded_syms) or (rhs_idents & expanded_syms):
            kept_bindings.add(ln)
            expanded_syms.update(lhs_idents)
    return kept_bindings, expanded_syms


def slice_rust_item(
    source_lines: list[str],
    start_line: int,
    end_line: int,
    *,
    focus_lines: tuple[int, ...] | list[int] | set[int] = (),
    focus_symbols: tuple[str, ...] | list[str] | set[str] = (),
    max_display_lines: int = 56,
    context_radius: int = 4,
    line_number_offset: int = 0,
) -> dict[str, Any]:
    """Build a line-number-preserving Repair-Feasible Slice of a Rust item/function."""
    total_file_lines = len(source_lines)
    if total_file_lines == 0:
        return {"text": "", "start_line": 1, "end_line": 0, "total_lines": 0, "kept_lines": 0, "omitted_lines": 0, "sliced": False}

    s = max(1, int(start_line))
    e = min(total_file_lines, max(s, int(end_line)))
    total_lines = e - s + 1
    if total_lines <= max_display_lines:
        rendered = "\n".join(f"{ln + line_number_offset}: {source_lines[ln - 1]}" for ln in range(s, e + 1))
        return {
            "text": rendered,
            "start_line": s + line_number_offset,
            "end_line": e + line_number_offset,
            "total_lines": total_lines,
            "kept_lines": total_lines,
            "omitted_lines": 0,
            "sliced": False,
        }

    snippet = "\n".join(source_lines[s - 1 : e])
    tokens = tokenize_rust(snippet)
    line_offset = s - 1
    by_line = _tokens_by_line(tokens, line_offset)

    focus_line_set = {int(ln) for ln in focus_lines if s <= int(ln) <= e}
    focus_sym_set = {
        part.removeprefix("r#")
        for sym in focus_symbols
        for part in str(sym).split("::")
        if part and part.removeprefix("r#") not in _SLICE_IGNORE_IDENTS
    }

    body_open_idx = next((i for i, t in enumerate(tokens) if t.text == "{"), 0)
    body_close_idx = _find_matching_brace(tokens, body_open_idx) if tokens and body_open_idx < len(tokens) else max(0, len(tokens) - 1)
    sig_end_line = (tokens[body_open_idx].line + line_offset) if tokens and body_open_idx < len(tokens) else min(e, s + 4)

    binding_lines, expanded_syms = _extract_relevant_bindings(by_line, s, e, focus_sym_set)
    foldable_blocks, structural_lines = _find_foldable_blocks(
        tokens, body_open_idx, body_close_idx, line_offset, focus_line_set, expanded_syms
    )

    folded_line_mask: set[int] = set()
    for b_start, b_end in foldable_blocks:
        if b_end - b_start + 1 >= 3:
            folded_line_mask.update(range(b_start, b_end + 1))

    # Priority mapping so we can trim gracefully if still above max_display_lines.
    priority: dict[int, int] = {}

    def _mark(ln: int, score: int) -> None:
        if s <= ln <= e and score > priority.get(ln, -1):
            priority[ln] = score

    # 1. Signature header + closing lines.
    for ln in range(s, min(e, sig_end_line + 2) + 1):
        _mark(ln, 100)
    for ln in range(max(s, e - 1), e + 1):
        _mark(ln, 100)

    # 2. Dynamic / chain focus lines + radius.
    for fl in focus_line_set:
        _mark(fl, 95)
        for ln in range(max(s, fl - context_radius), min(e, fl + context_radius) + 1):
            _mark(ln, 80)

    # 3. Structural control headers & wildcard arms.
    for ln in structural_lines:
        _mark(ln, 75)

    # 4. Data-flow criterion `let` bindings.
    for ln in binding_lines:
        if ln not in folded_line_mask:
            _mark(ln, 72)

    # 5. Type/trait/fn declarations, struct/enum fields, symbol mentions, match arms, error/return/panic paths.
    in_type_depth = 0
    for ln in range(s, e + 1):
        raw_line = source_lines[ln - 1]
        stripped = raw_line.lstrip()
        if re.match(
            r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+|extern\s+(?:\"[^\"]*\"\s+)?)?(?:struct|enum|trait|impl|fn|type)\b",
            stripped,
        ):
            if ln not in folded_line_mask:
                _mark(ln, 78)
            if re.match(r"^(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum)\b", stripped):
                in_type_depth += raw_line.count("{") - raw_line.count("}")
                continue
        if in_type_depth > 0:
            in_type_depth += raw_line.count("{") - raw_line.count("}")
            if ln not in folded_line_mask and stripped and not stripped.startswith("//"):
                _mark(ln, 74)
                continue
        if ln in folded_line_mask:
            continue
        tok_texts = {t.text.removeprefix("r#") for t in by_line.get(ln, ())}
        if tok_texts & expanded_syms:
            _mark(ln, 65)
            continue
        if ("match " in raw_line or "=>" in raw_line) and ("_" in tok_texts or "?" in raw_line or "Err(" in raw_line):
            _mark(ln, 62)
            continue
        if any(marker in raw_line for marker in ("return ", "Err(", "panic!", "unreachable!", "todo!", "bail!", "ensure!")):
            _mark(ln, 55)
            continue
        if stripped.startswith(("match ", "if ", "} else", "else ")):
            _mark(ln, 50)

    if len(priority) > max_display_lines:
        ranked = sorted(priority.items(), key=lambda kv: (-kv[1], kv[0]))[:max_display_lines]
        kept_set = {ln for ln, _ in ranked}
    else:
        kept_set = set(priority.keys())

    # Never emit an ellipsis comment for a tiny 1..2 line gap.
    sorted_kept = sorted(kept_set)
    for idx in range(len(sorted_kept) - 1):
        gap = sorted_kept[idx + 1] - sorted_kept[idx] - 1
        if 1 <= gap <= 2:
            for fill in range(sorted_kept[idx] + 1, sorted_kept[idx + 1]):
                kept_set.add(fill)

    sorted_kept = sorted(kept_set)
    out_lines: list[str] = []
    prev_ln = s - 1
    for ln in sorted_kept:
        if ln - prev_ln > 1:
            gap_start = prev_ln + 1 + line_number_offset
            gap_end = ln - 1 + line_number_offset
            out_lines.append(f"/* ... [slice omitted lines {gap_start}-{gap_end}] ... */")
        out_lines.append(f"{ln + line_number_offset}: {source_lines[ln - 1]}")
        prev_ln = ln
    if prev_ln < e:
        out_lines.append(
            f"/* ... [slice omitted lines {prev_ln + 1 + line_number_offset}-{e + line_number_offset}] ... */"
        )

    omitted = total_lines - len(kept_set)
    return {
        "text": "\n".join(out_lines),
        "start_line": s + line_number_offset,
        "end_line": e + line_number_offset,
        "total_lines": total_lines,
        "kept_lines": len(kept_set),
        "omitted_lines": omitted,
        "sliced": omitted > 0,
    }


def _collect_slice_focus(
    chains: list[dict[str, Any]],
    blackboard: dict[str, Any] | None,
) -> tuple[dict[str, set[int]], set[str]]:
    focus_lines_by_file: dict[str, set[int]] = {}
    focus_syms: set[str] = set()

    if isinstance(blackboard, dict):
        contract = blackboard.get("issue_contract") or {}
        for sh in contract.get("symbol_hints") or ():
            if sh:
                focus_syms.add(str(sh))
        dyn = blackboard.get("dynamic_observations") or {}
        for fr in dyn.get("frames") or ():
            if isinstance(fr, dict) and fr.get("path") and fr.get("line"):
                p = _normalize_project_path(str(fr["path"]))
                focus_lines_by_file.setdefault(p, set()).add(int(fr["line"]))
            if isinstance(fr, dict) and fr.get("symbol"):
                focus_syms.add(str(fr["symbol"]))
        for ds in dyn.get("symbols") or ():
            if ds:
                focus_syms.add(str(ds))

    for ch in chains:
        for node in ch.get("nodes") or ():
            rel = str(node.get("path") or "").replace("\\", "/")
            if rel and node.get("line"):
                focus_lines_by_file.setdefault(rel, set()).add(int(node["line"]))
            if node.get("symbol"):
                focus_syms.add(str(node["symbol"]))

    return focus_lines_by_file, focus_syms


def _resolve_ckg_item_meta(node: dict[str, Any], parsed: Any) -> tuple[int, int, str] | None:
    """Resolve the enclosing full function/item (line, end_line, kind) from CKG for a chain node."""
    if parsed is None:
        return None
    sym = str(node.get("symbol") or "").split("::")[-1].strip().removeprefix("r#")
    target_line = int(node.get("line_start") or node.get("line") or 0)
    best: tuple[tuple[int, int], int, int, str] | None = None
    for it in getattr(parsed, "items", ()) or ():
        kind = it.get("kind")
        if kind not in ("fn", "impl", "trait") or it.get("is_test"):
            continue
        it_start = int(it.get("line") or 0)
        it_end = int(it.get("end_line") or 0)
        if it_start <= 0 or it_end <= it_start:
            continue
        it_name = str(it.get("name") or "").removeprefix("r#")
        contains = bool(target_line and it_start <= target_line <= it_end)
        name_match = bool(sym and it_name == sym)
        if name_match and contains:
            tier = 0 if kind == "fn" else 1
        elif kind == "fn" and contains:
            tier = 2
        elif name_match:
            tier = 3
        else:
            continue
        cand_key = (tier, it_end - it_start)
        if best is None or cand_key < best[0]:
            best = (cand_key, it_start, it_end, str(kind))
    return (best[1], best[2], best[3]) if best is not None else None


def _resolve_ckg_item_span(node: dict[str, Any], parsed: Any) -> tuple[int, int] | None:
    """Resolve the enclosing full function/item [line, end_line] from CKG for a chain node."""
    meta = _resolve_ckg_item_meta(node, parsed)
    return (meta[0], meta[1]) if meta is not None else None


def build_sliced_snippet_context(
    root: Path,
    chains: list[dict[str, Any]],
    *,
    blackboard: dict[str, Any] | None = None,
    ckg: Any = None,
    max_chars: int = 7500,
    max_display_lines: int = 56,
    verbatim_root_max_lines: int = 120,
    max_verbatim_roots: int = 2,
) -> tuple[str, dict[str, Any]]:
    """Build compact Repair-Feasible Slices over full CKG function spans while keeping exact line numbers."""
    root = Path(root).resolve()
    blocks: list[str] = []
    seen_ranges: set[tuple[str, int, int]] = set()
    seen_spans: set[tuple[str, int, int]] = set()
    total_chars = 0
    verbatim_roots_used = 0
    focus_lines_by_file, focus_syms = _collect_slice_focus(chains, blackboard)
    stats = {
        "nodes": 0,
        "sliced_nodes": 0,
        "verbatim_roots": 0,
        "verbatim_ranges": [],
        "total_lines": 0,
        "kept_lines": 0,
        "omitted_lines": 0,
        "active_types": [],
        "active_symbols": [],
    }
    active_types: list[str] = []
    active_symbols: list[str] = []
    skip_types = getattr(_rust_ckg, "_STD_SKIP_TYPES", frozenset()) | getattr(_rust_ckg, "_SKIP_CALL_NAMES", frozenset())

    def _add_active_type(val: str) -> None:
        clean = str(val or "").removeprefix("r#").strip()
        if clean and clean[0].isupper() and any(c.islower() for c in clean) and clean not in skip_types:
            if clean not in active_types:
                active_types.append(clean)

    def _add_active_sym(val: str) -> None:
        clean = str(val or "").removeprefix("r#").strip()
        if clean and clean not in _SLICE_IGNORE_IDENTS and clean not in active_symbols:
            active_symbols.append(clean)

    ordered_nodes: list[tuple[int, int, int, dict[str, Any]]] = []
    for ch_idx, ch in enumerate(chains):
        for n_idx, node in enumerate(ch.get("nodes", [])):
            nrole = str(node.get("role") or "").strip().lower()
            if nrole in ("root_candidate", "modify"):
                prio = 0
            elif nrole == "bridge_or_helper":
                prio = 1
            elif not nrole:
                prio = 2
            else:
                prio = 3
            ordered_nodes.append((prio, ch_idx, n_idx, node))
    ordered_nodes.sort(key=lambda item: (item[0], item[1], item[2]))

    for _prio, _ch_idx, _n_idx, node in ordered_nodes:
        rel = str(node.get("path") or "").replace("\\", "/")
        if not rel:
            continue
        fpath = (root / rel).resolve()
        if not fpath.is_file() or not fpath.is_relative_to(root):
            continue

        nrole = str(node.get("role") or "").strip().lower()
        parsed = ckg.get_parsed_file(fpath) if ckg is not None else None
        raw_start = int(node.get("line_start") or node.get("line") or 1)
        raw_end = int(node.get("line_end") or node.get("end_line") or node.get("line") or raw_start)
        meta = _resolve_ckg_item_meta(node, parsed)
        if meta is not None:
            span_key = (rel, meta[0], meta[1])
            if span_key in seen_spans:
                continue
        else:
            span_key = None
        is_root_fn = (
            meta is not None
            and meta[2] == "fn"
            and nrole in ("root_candidate", "modify")
            and (meta[1] - meta[0] + 1) <= verbatim_root_max_lines
            and verbatim_roots_used < max_verbatim_roots
        )
        if is_root_fn:
            l_start, l_end = meta[0], meta[1]
            node_max_display = verbatim_root_max_lines
        elif meta is not None:
            l_start = max(1, meta[0] - 1)
            l_end = min(meta[1] + 1, meta[0] + 500)
            node_max_display = max_display_lines
        else:
            l_start = max(1, raw_start - 4)
            l_end = min(max(raw_end + 4, l_start + 30), l_start + 450)
            node_max_display = max_display_lines
        key = (rel, l_start, l_end)
        if key in seen_ranges:
            continue
        seen_ranges.add(key)
        if span_key is not None:
            seen_spans.add(span_key)

        try:
            lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        l_end = min(len(lines), l_end)
        if l_start > l_end:
            continue

        node_focus_lines = set(focus_lines_by_file.get(rel, set()))
        if node.get("line"):
            node_focus_lines.add(int(node["line"]))
        if raw_end >= raw_start and raw_end - raw_start <= 20:
            node_focus_lines.update(range(raw_start, raw_end + 1))

        # Also pull wildcard match lines inside this file from CKG if available.
        if parsed is not None:
            for ms in parsed.match_sites:
                if l_start <= int(ms.get("line") or 0) <= l_end and ms.get("wildcard_line"):
                    node_focus_lines.add(int(ms["wildcard_line"]))

        node_syms = set(focus_syms)
        if node.get("symbol"):
            node_syms.add(str(node["symbol"]))

        sliced = slice_rust_item(
            lines,
            l_start,
            l_end,
            focus_lines=node_focus_lines,
            focus_symbols=node_syms,
            max_display_lines=node_max_display,
        )
        slice_tag = " [SLICED]" if sliced["sliced"] else " [VERBATIM]"
        block = f"--- {rel}:{sliced['start_line']}-{sliced['end_line']} ({node.get('symbol', '')}){slice_tag} ---\n{sliced['text']}"
        if is_root_fn and not sliced["sliced"] and total_chars + len(block) > max_chars:
            # Degrade oversized verbatim root function cleanly to skeleton slice instead of char-chopping.
            sliced = slice_rust_item(
                lines,
                l_start,
                l_end,
                focus_lines=node_focus_lines,
                focus_symbols=node_syms,
                max_display_lines=max_display_lines,
            )
            slice_tag = " [SLICED]" if sliced["sliced"] else " [VERBATIM]"
            block = f"--- {rel}:{sliced['start_line']}-{sliced['end_line']} ({node.get('symbol', '')}){slice_tag} ---\n{sliced['text']}"
            is_root_fn = False

        char_truncated = False
        if total_chars + len(block) > max_chars:
            if not blocks and max_chars > 200:
                trimmed = block[: max_chars - 16].rsplit("\n", 1)[0] + "\n... [truncated]"
                blocks.append(trimmed)
                total_chars += len(trimmed)
                char_truncated = True
            else:
                continue
        else:
            blocks.append(block)
            total_chars += len(block)

        if not sliced["sliced"] and not char_truncated:
            stats["verbatim_ranges"].append((rel, sliced["start_line"], sliced["end_line"]))
            if is_root_fn:
                verbatim_roots_used += 1
                stats["verbatim_roots"] = verbatim_roots_used

        stats["nodes"] += 1
        if sliced["sliced"]:
            stats["sliced_nodes"] += 1
        stats["total_lines"] += sliced["total_lines"]
        stats["kept_lines"] += sliced["kept_lines"]
        stats["omitted_lines"] += sliced["omitted_lines"]

        if node.get("symbol"):
            _add_active_sym(str(node["symbol"]))
        if node.get("enclosing"):
            for tok in _IDENT_RE.findall(str(node["enclosing"])):
                _add_active_type(tok)
        for rendered_ln in sliced["text"].splitlines():
            if "[slice omitted lines " in rendered_ln:
                continue
            for tok in _IDENT_RE.findall(rendered_ln):
                _add_active_type(tok)

    stats["active_types"] = active_types[:24]
    stats["active_symbols"] = active_symbols[:24]
    return "\n\n".join(blocks), stats


_NUMBERED_EXCERPT_LINE_RE = re.compile(r"^(\d+): (.*)$")


def slice_shared_read_excerpt(
    key: str,
    text_val: str,
    *,
    blackboard: dict[str, Any] | None = None,
    chains: list[dict[str, Any]] | None = None,
    exempt_paths: set[str] | None = None,
    max_display_lines: int = 56,
) -> dict[str, Any]:
    """Skeleton-fold overly long Rust numbered excerpts in shared_read_excerpts."""
    rel = key.split(":", 1)[0].replace("\\", "/")
    if (
        not text_val
        or not rel.endswith(".rs")
        or (exempt_paths and rel in exempt_paths)
        or "[slice omitted lines " in text_val
    ):
        return {"text": text_val, "sliced": False, "omitted_lines": 0}

    parsed_lines: list[tuple[int, str]] = []
    for raw in text_val.splitlines():
        m = _NUMBERED_EXCERPT_LINE_RE.match(raw)
        if not m:
            if parsed_lines:
                break
            return {"text": text_val, "sliced": False, "omitted_lines": 0}
        parsed_lines.append((int(m.group(1)), m.group(2)))

    if len(parsed_lines) <= max_display_lines:
        return {"text": text_val, "sliced": False, "omitted_lines": 0}

    base_ln = parsed_lines[0][0]
    if any(ln != base_ln + idx for idx, (ln, _) in enumerate(parsed_lines)):
        return {"text": text_val, "sliced": False, "omitted_lines": 0}

    focus_lines_by_file, focus_syms = _collect_slice_focus(chains or [], blackboard)
    if isinstance(blackboard, dict):
        contract = blackboard.get("issue_contract") or {}
        for req in contract.get("requested_symbols") or ():
            if req:
                focus_syms.add(str(req))
    offset = base_ln - 1
    rel_focus_lines = {ln - offset for ln in focus_lines_by_file.get(rel, set()) if ln >= base_ln}
    code_lines = [code for _, code in parsed_lines]
    return slice_rust_item(
        code_lines,
        1,
        len(code_lines),
        focus_lines=rel_focus_lines,
        focus_symbols=focus_syms,
        max_display_lines=max_display_lines,
        line_number_offset=offset,
    )
