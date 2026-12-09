"""Contiguous line-window context utilities."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location("_dsh_impr_loader", Path(__file__).with_name("_loader.py"))
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

# Keep rust_slicer strictly isolated from rust_ckg (only loads rust_lexer, config, regex_catalog).
_config_mod = _loader.load_locate_module("config.py")
_regex_mod = _loader.load_locate_module("regex_catalog.py")
_rust_lexer = _loader.load_locate_module("rust_lexer.py")

_CFG = _config_mod.DEFAULT_CONFIG.diag_slicer
_STD_SKIP_TYPES = _rust_lexer._STD_SKIP_TYPES
_SKIP_CALL_NAMES = _rust_lexer._SKIP_CALL_NAMES

_IDENT_RE = _regex_mod.IDENT_WORD_RE
_NUMBERED_EXCERPT_LINE_RE = re.compile(r"^(\d+): (.*)$")
_SLICE_IGNORE_IDENTS = frozenset({
    "self", "Self", "mut", "ref", "let", "if", "else", "match", "for", "while",
    "loop", "return", "break", "continue", "true", "false", "Some", "None",
    "Ok", "Err", "pub", "fn", "in", "as", "where", "crate", "super", "mod",
    "use", "struct", "enum", "trait", "impl", "type", "const", "static", "async",
    "await", "move", "unsafe",
})


def render_contiguous_window(
    source_lines: list[str],
    start_line: int,
    end_line: int,
    *,
    focus_lines: tuple[int, ...] | list[int] | set[int] = (),
    max_display_lines: int = _CFG.slicer_max_display_lines,
    line_number_offset: int = 0,
    snap_spans: tuple[tuple[int, int], ...] | list[tuple[int, int]] = (),
) -> dict[str, Any]:
    """Render a contiguous line-numbered window over a Rust item or excerpt."""
    total_file_lines = len(source_lines)
    if total_file_lines == 0:
        return {
            "text": "",
            "start_line": 1,
            "end_line": 0,
            "total_lines": 0,
            "kept_lines": 0,
            "omitted_lines": 0,
            "sliced": False,
            "truncated": False,
        }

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
            "truncated": False,
        }

    valid_focus = sorted(int(ln) for ln in focus_lines if s <= int(ln) <= e)
    if valid_focus:
        center = valid_focus[len(valid_focus) // 2]
        half = max_display_lines // 2
        win_s = max(s, center - half)
        win_e = min(e, win_s + max_display_lines - 1)
        if win_e - win_s + 1 < max_display_lines:
            win_s = max(s, win_e - max_display_lines + 1)
    else:
        win_s = s
        win_e = min(e, s + max_display_lines - 1)

    if snap_spans:
        ordered_spans = sorted(
            ((int(a), int(b)) for a, b in snap_spans if s <= int(a) <= int(b) <= e),
            key=lambda ab: (ab[1] - ab[0], ab[0]),
        )
        max_snapped = max_display_lines + 8
        for sp_s, sp_e in ordered_spans:
            if sp_s < win_s <= sp_e and (win_s - sp_s) <= 6 and (win_e - sp_s + 1) <= max_snapped:
                win_s = sp_s
                break
        for sp_s, sp_e in ordered_spans:
            if sp_s <= win_e < sp_e and (sp_e - win_e) <= 6 and (sp_e - win_s + 1) <= max_snapped:
                win_e = sp_e
                break

    lines_out: list[str] = []
    if win_s > s:
        lines_out.append(f"... [lines {s + line_number_offset}-{win_s - 1 + line_number_offset} omitted; use read_file(...) if needed]")
    lines_out.extend(f"{ln + line_number_offset}: {source_lines[ln - 1]}" for ln in range(win_s, win_e + 1))
    if win_e < e:
        lines_out.append(f"... [lines {win_e + 1 + line_number_offset}-{e + line_number_offset} omitted; use read_file(...) if needed]")

    kept = win_e - win_s + 1
    return {
        "text": "\n".join(lines_out),
        "start_line": win_s + line_number_offset,
        "end_line": win_e + line_number_offset,
        "total_lines": total_lines,
        "kept_lines": kept,
        "omitted_lines": total_lines - kept,
        "sliced": False,
        "truncated": True,
    }


def _collect_slice_focus(
    chains: list[dict[str, Any]],
    blackboard: dict[str, Any] | None,
) -> tuple[dict[str, set[int]], set[str]]:
    focus_lines_by_file: dict[str, set[int]] = {}
    focus_syms: set[str] = set()

    _ = blackboard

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


def _prioritize_chain_nodes(chains: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered: list[tuple[int, int, int, dict[str, Any]]] = []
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
            ordered.append((prio, ch_idx, n_idx, node))
    ordered.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in ordered]


def _resolve_node_focus_lines(
    rel: str,
    node: dict[str, Any],
    lines: list[str],
    l_start: int,
    l_end: int,
    raw_start: int,
    raw_end: int,
    parsed: Any,
    focus_lines_by_file: dict[str, set[int]],
    focus_syms: set[str],
) -> set[int]:
    node_focus_lines = set(focus_lines_by_file.get(rel, set()))
    if node.get("line"):
        node_focus_lines.add(int(node["line"]))
    if raw_end >= raw_start and raw_end - raw_start <= 20:
        node_focus_lines.update(range(raw_start, raw_end + 1))

    if parsed is not None:
        for ms in parsed.match_sites:
            if l_start <= int(ms.get("line") or 0) <= l_end and ms.get("wildcard_line"):
                node_focus_lines.add(int(ms["wildcard_line"]))

    node_syms = set(focus_syms)
    if node.get("symbol"):
        node_syms.add(str(node["symbol"]))
    if not node_focus_lines and node_syms:
        cand_terms = [
            str(s).split("::")[-1].removeprefix("r#").strip()
            for s in node_syms
            if str(s).strip()
        ]
        cand_terms = [
            t for t in dict.fromkeys(cand_terms)
            if len(t) >= 3 and t not in _SLICE_IGNORE_IDENTS
        ]
        cand_terms.sort(key=len, reverse=True)
        for idx_ln in range(l_start, l_end + 1):
            src_ln = lines[idx_ln - 1]
            if any(re.search(rf"\b{re.escape(t)}\b", src_ln) for t in cand_terms[:8]):
                node_focus_lines.add(idx_ln)
                if len(node_focus_lines) >= 6:
                    break
    return node_focus_lines


def build_sliced_snippet_context(
    root: Path,
    chains: list[dict[str, Any]],
    *,
    blackboard: dict[str, Any] | None = None,
    ckg: Any = None,
    max_chars: int = _CFG.slicer_max_chars,
    max_display_lines: int = _CFG.slicer_max_display_lines,
    verbatim_root_max_lines: int = _CFG.slicer_verbatim_root_max_lines,
    max_verbatim_roots: int = _CFG.slicer_max_verbatim_roots,
) -> tuple[str, dict[str, Any]]:
    """Build compact contiguous line-numbered windows over function spans while keeping exact line numbers."""
    root = Path(root).resolve()
    blocks: list[str] = []
    seen_ranges: set[tuple[str, int, int]] = set()
    seen_spans: set[tuple[str, int, int]] = set()
    total_chars = 0
    verbatim_roots_used = 0
    focus_lines_by_file, focus_syms = _collect_slice_focus(chains, blackboard)
    stats: dict[str, Any] = {
        "nodes": 0,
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
    skip_types = _STD_SKIP_TYPES | _SKIP_CALL_NAMES

    def _add_active_type(val: str) -> None:
        clean = str(val or "").removeprefix("r#").strip()
        if clean and clean[0].isupper() and any(c.islower() for c in clean) and clean not in skip_types and clean not in active_types:
            active_types.append(clean)

    def _add_active_sym(val: str) -> None:
        clean = str(val or "").removeprefix("r#").strip()
        if clean and clean not in _SLICE_IGNORE_IDENTS and clean not in active_symbols:
            active_symbols.append(clean)

    for node in _prioritize_chain_nodes(chains):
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

        node_focus_lines = _resolve_node_focus_lines(
            rel, node, lines, l_start, l_end, raw_start, raw_end, parsed, focus_lines_by_file, focus_syms,
        )
        snap_spans: list[tuple[int, int]] = []
        if parsed is not None:
            for it in getattr(parsed, "items", ()) or ():
                if it.get("kind") in ("fn", "struct", "enum", "impl", "trait"):
                    it_s = int(it.get("line") or 0)
                    it_e = int(it.get("end_line") or it_s)
                    if l_start <= it_s <= it_e <= l_end and it_e > it_s:
                        snap_spans.append((it_s, it_e))

        def _render_block(disp_lines: int) -> tuple[dict[str, Any], str]:
            res = render_contiguous_window(
                lines, l_start, l_end, focus_lines=node_focus_lines,
                max_display_lines=disp_lines, snap_spans=snap_spans,
            )
            tag = " [WINDOW]" if res.get("truncated") else " [VERBATIM]"
            return res, f"--- {rel}:{res['start_line']}-{res['end_line']} ({node.get('symbol', '')}){tag} ---\n{res['text']}"

        rendered, block = _render_block(node_max_display)
        if is_root_fn and not rendered.get("truncated") and total_chars + len(block) > max_chars:
            rendered, block = _render_block(max_display_lines)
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

        if not rendered.get("truncated") and not char_truncated:
            stats["verbatim_ranges"].append((rel, rendered["start_line"], rendered["end_line"]))
            if is_root_fn:
                verbatim_roots_used += 1
                stats["verbatim_roots"] = verbatim_roots_used

        stats["nodes"] += 1
        stats["total_lines"] += rendered["total_lines"]
        stats["kept_lines"] += rendered["kept_lines"]
        stats["omitted_lines"] += rendered["omitted_lines"]

        if node.get("symbol"):
            _add_active_sym(str(node["symbol"]))
        if node.get("enclosing"):
            for tok in _IDENT_RE.findall(str(node["enclosing"])):
                _add_active_type(tok)
        for rendered_ln in rendered["text"].splitlines():
            for tok in _IDENT_RE.findall(rendered_ln):
                _add_active_type(tok)

    stats["active_types"] = active_types[:24]
    stats["active_symbols"] = active_symbols[:24]
    return "\n\n".join(blocks), stats


def slice_shared_read_excerpt(
    key: str,
    text_val: str,
    *,
    blackboard: dict[str, Any] | None = None,
    chains: list[dict[str, Any]] | None = None,
    exempt_paths: set[str] | None = None,
    max_display_lines: int = _CFG.slicer_max_display_lines,
) -> dict[str, Any]:
    """Render overly long Rust numbered excerpts in shared_read_excerpts as contiguous windows."""
    rel = key.split(":", 1)[0].replace("\\", "/")
    if not text_val or not rel.endswith(".rs") or (exempt_paths and rel in exempt_paths):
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

    focus_lines_by_file, _focus_syms = _collect_slice_focus(chains or [], blackboard)
    offset = base_ln - 1
    rel_focus_lines = {ln - offset for ln in focus_lines_by_file.get(rel, set()) if ln >= base_ln}
    code_lines = [code for _, code in parsed_lines]
    return render_contiguous_window(
        code_lines,
        1,
        len(code_lines),
        focus_lines=rel_focus_lines,
        max_display_lines=max_display_lines,
        line_number_offset=offset,
    )
