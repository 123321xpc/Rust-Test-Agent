"""Post-edit Rust hygiene warnings, inline test isolation, and macro/CKG notice rules."""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location(
        "_dsh_impr_loader", Path(__file__).resolve().parents[2] / "_loader.py"
    )
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_text_mod = _loader.load_locate_module("patching/hygiene/text_editing.py")
_syntax_mod = _loader.load_locate_module("patching/hygiene/rust_syntax_validator.py")

_mask_rust_noncode = _syntax_mod._mask_rust_noncode

_FN_SIG_RE = re.compile(
    r"(?<![\w#])(?:pub(?:\s*\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)*"
    r"fn\s+(?P<name>(?:r#)?[A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\([^)]*\)(?:\s*->\s*[^\{;]+)?",
    re.DOTALL,
)
_TYPE_SIG_RE = re.compile(
    r"(?<![\w#])(?:pub(?:\s*\([^)]*\))?\s+)?(?P<kind>trait|struct|enum)\s+(?P<name>(?:r#)?[A-Za-z_]\w*)",
    re.UNICODE,
)
_CFG_TEST_LINE_RE = re.compile(r"^#\s*\[\s*cfg\s*\(\s*(?:test\s*\)|all\s*\(\s*test\b)")
_MOD_TESTS_LINE_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?mod\s+(?:tests?|[a-z0-9_]*_tests)\b")
_NONCODE_MASK_FOR_SPANS_RE = re.compile(
    r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"',
    flags=re.DOTALL,
)
_FN_HEADER_PATTERN = r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)*fn\s+([A-Za-z_]\w*)\b"
_IMPL_HEADER_PATTERN = r"^\s*(?:unsafe\s+)?impl\b"
_MACRO_HEADER_PATTERN = r"^\s*(?:#\[[^\]]*\]\s*)*macro_rules!\s+([A-Za-z_]\w*)\b"
_SIBLING_SKIP_PREFIXES = (
    "use ", "//", "/*", "*", "*/", "#[", "pub ", "fn ", "let ", "return",
    "Ok(", "Err(", "{", "}", "else", "mod ", "struct ", "enum ", "impl ",
)


def inline_test_line_ranges(orig_code: str) -> list[tuple[int, int]]:
    """Return 1-based (start, end) line ranges of #[cfg(test)] or mod tests blocks in orig_code."""
    lines = orig_code.splitlines()
    masked_lines = _mask_rust_noncode(orig_code).splitlines()
    ranges: list[tuple[int, int]] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = (masked_lines[i] if i < len(masked_lines) else lines[i]).strip()
        if _CFG_TEST_LINE_RE.match(stripped) or _MOD_TESTS_LINE_RE.match(stripped):
            start_ln = i + 1
            depth = 0
            opened = False
            j = i
            while j < n:
                ln_txt = masked_lines[j] if j < len(masked_lines) else lines[j]
                if "{" in ln_txt:
                    depth += ln_txt.count("{")
                    opened = True
                if "}" in ln_txt:
                    depth -= ln_txt.count("}")
                if opened and depth <= 0:
                    ranges.append((start_ln, j + 1))
                    i = j
                    break
                if not opened and ";" in ln_txt:
                    break
                j += 1
            else:
                if opened:
                    ranges.append((start_ln, n))
        i += 1
    return ranges


def touched_line_hits_inline_tests(touched: tuple[tuple[str, int], ...], ranges: list[tuple[int, int]]) -> bool:
    """Return True when a hunk's real edits touch an inline #[cfg(test)]/mod tests region."""
    for kind, number in touched:
        for start, end in ranges:
            if kind == "line":
                if start <= number <= end:
                    return True
            elif start <= number <= end - 1:
                return True
    return False


def _is_non_prod_rust_path(path_str: str) -> bool:
    norm = path_str.replace("\\", "/").lower()
    return (
        not norm.endswith(".rs")
        or norm.startswith(("tests/", "benches/", "examples/"))
        or "/tests/" in norm
        or "/benches/" in norm
        or "/examples/" in norm
        or norm.endswith(("_test.rs", "tests.rs"))
    )


def _edited_inline_test_warning(orig_code: str, updated_code: str, path_str: str) -> str:
    """Warn immediately when an edit touches a pre-existing inline #[cfg(test)]/mod tests region."""
    if _is_non_prod_rust_path(path_str):
        return ""
    ranges = inline_test_line_ranges(orig_code)
    if not ranges:
        return ""
    orig_lines = orig_code.splitlines()
    clean_lines = updated_code.splitlines()
    touched: list[tuple[str, int]] = []
    matcher = difflib.SequenceMatcher(None, orig_lines, clean_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            if any(ln.strip() for ln in clean_lines[j1:j2]):
                touched.append(("gap", i1))
        else:
            oi1, oi2, cj1, cj2 = i1, i2, j1, j2
            while oi1 < oi2 and cj1 < cj2 and orig_lines[oi1] == clean_lines[cj1]:
                oi1 += 1
                cj1 += 1
            while oi1 < oi2 and cj1 < cj2 and orig_lines[oi2 - 1] == clean_lines[cj2 - 1]:
                oi2 -= 1
                cj2 -= 1
            while oi1 < oi2 and not orig_lines[oi1].strip():
                oi1 += 1
            while oi1 < oi2 and not orig_lines[oi2 - 1].strip():
                oi2 -= 1
            for ln in range(oi1 + 1, oi2 + 1):
                touched.append(("line", ln))
    if touched and touched_line_hits_inline_tests(tuple(touched), ranges):
        span_str = ", ".join(f"{s}-{e}" for s, e in ranges[:3])
        return (
            f"[Inline-Test Isolation Warning in {path_str}]: edit touches pre-existing #[cfg(test)]/mod tests lines ({span_str}). "
            "Submission gate BLOCKS patches that modify pre-existing inline test fixtures. "
            "Leave existing inline tests untouched; if production edits trigger compile mismatches only inside untouched #[cfg(test)] "
            "lines, verify via cargo_check(tests=False) or edit_file(..., check=True) instead."
        )
    return ""


def _extract_brace_spans(
    lines: list[str],
    pattern: str,
    *,
    require_semicolon_break: bool = False,
    header_mode: str = "group",
) -> list[tuple[str, int, int]]:
    """Scan line-based brace-delimited Rust items (fn / impl / macro_rules!)."""
    compiled = re.compile(pattern)
    spans: list[tuple[str, int, int]] = []
    n = len(lines)
    i = 0
    while i < n:
        m = compiled.match(lines[i])
        if m:
            start_ln = i + 1
            depth = 0
            opened = False
            j = i
            while j < n:
                ln_txt = lines[j]
                if "{" in ln_txt or "(" in ln_txt or "[" in ln_txt:
                    if header_mode == "macro":
                        depth += ln_txt.count("{") + ln_txt.count("(") + ln_txt.count("[")
                        if depth > 0:
                            opened = True
                    elif "{" in ln_txt:
                        depth += ln_txt.count("{")
                        opened = True
                if "}" in ln_txt or ")" in ln_txt or "]" in ln_txt:
                    if header_mode == "macro":
                        depth -= ln_txt.count("}") + ln_txt.count(")") + ln_txt.count("]")
                    elif "}" in ln_txt:
                        depth -= ln_txt.count("}")
                if opened and depth <= 0:
                    if header_mode == "impl":
                        hdr = " ".join(lines[i : min(i + 3, j + 1)]).split("{", 1)[0].strip()
                        label = re.sub(r"\s+", " ", hdr)[:48]
                    else:
                        label = m.group(1)
                    spans.append((label, start_ln, j + 1))
                    i = j
                    break
                if require_semicolon_break and not opened and ";" in ln_txt and j > i:
                    break
                j += 1
        i += 1
    return spans


def find_unmodified_sibling_patterns(
    orig_text: str,
    updated_text: str,
    path_str: str,
    *,
    max_items: int = 4,
) -> list[dict[str, Any]]:
    """Find untouched production lines in `updated_text` identical to non-trivial removed lines."""
    if not path_str.endswith(".rs") or not orig_text or not updated_text or orig_text == updated_text:
        return []
    orig_lines = orig_text.splitlines()
    cur_lines = updated_text.splitlines()
    orig_test_ranges = inline_test_line_ranges(orig_text)
    cur_test_ranges = inline_test_line_ranges(updated_text)

    def _in_ranges(ln: int, ranges: list[tuple[int, int]]) -> bool:
        return any(s <= ln <= e for s, e in ranges)

    matcher = difflib.SequenceMatcher(None, orig_lines, cur_lines, autojunk=False)
    changed_cur_lines: set[int] = set()
    candidates: list[tuple[int, str]] = []
    insert_pairs: list[tuple[int, str, str, str]] = []
    seen_pat: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()

    def _is_substantive_anchor(stmt: str) -> bool:
        return (
            len(stmt) >= 12
            and not stmt.startswith(_SIBLING_SKIP_PREFIXES)
            and any(tok in stmt for tok in ("(", ".", "::", "=>"))
        )

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        for j in range(j1, j2):
            changed_cur_lines.add(j + 1)
        if tag in ("replace", "delete"):
            added_stripped = {cur_lines[j].strip() for j in range(j1, j2)}
            for i in range(i1, i2):
                if _in_ranges(i + 1, orig_test_ranges):
                    continue
                s = orig_lines[i].strip()
                if (
                    len(s) < 14
                    or s in added_stripped
                    or s in seen_pat
                    or s.startswith(_SIBLING_SKIP_PREFIXES)
                    or not any(tok in s for tok in ("(", ".", "::", "=>"))
                ):
                    continue
                seen_pat.add(s)
                candidates.append((j1 + 1, s))
        elif tag == "insert" and any(cur_lines[j].strip() and not cur_lines[j].lstrip().startswith("//") for j in range(j1, j2)):
            prev_idx = next(
                (
                    idx for idx in range(i1 - 1, max(-1, i1 - 5), -1)
                    if orig_lines[idx].strip()
                    and not orig_lines[idx].lstrip().startswith("//")
                    and not _in_ranges(idx + 1, orig_test_ranges)
                ),
                None,
            )
            next_idx = next(
                (
                    idx for idx in range(i1, min(len(orig_lines), i1 + 4))
                    if orig_lines[idx].strip()
                    and not orig_lines[idx].lstrip().startswith("//")
                    and not _in_ranges(idx + 1, orig_test_ranges)
                ),
                None,
            )
            if prev_idx is not None and next_idx is not None:
                prev_s = orig_lines[prev_idx].strip()
                next_s = orig_lines[next_idx].strip()
                if prev_s != next_s and (prev_s, next_s) not in seen_pairs:
                    anchor_s = next_s if _is_substantive_anchor(next_s) else (prev_s if _is_substantive_anchor(prev_s) else "")
                    if anchor_s:
                        seen_pairs.add((prev_s, next_s))
                        insert_pairs.append((j1 + 1, prev_s, next_s, anchor_s))

    if not candidates and not insert_pairs:
        return []

    masked_for_spans = _NONCODE_MASK_FOR_SPANS_RE.sub(
        lambda m: ("\n" * m.group(0).count("\n")) if m.group(0).startswith("/*") else ('""' if m.group(0).startswith('"') else ""),
        updated_text,
    )
    fn_spans = _extract_brace_spans(
        masked_for_spans.splitlines(),
        _FN_HEADER_PATTERN,
        require_semicolon_break=True,
    )

    def _enclosing_fn(ln: int) -> tuple[str, int, int] | None:
        hits = [(name, s, e) for name, s, e in fn_spans if s <= ln <= e]
        return min(hits, key=lambda x: x[2] - x[1]) if hits else None

    findings: list[dict[str, Any]] = []
    seen_hits: set[tuple[int, str]] = set()
    for anchor_ln, pat in candidates:
        anchor_fn = _enclosing_fn(anchor_ln)
        for idx, raw_ln in enumerate(cur_lines, 1):
            if idx in changed_cur_lines or _in_ranges(idx, cur_test_ranges):
                continue
            if raw_ln.strip() == pat:
                key = (idx, pat)
                if key in seen_hits:
                    continue
                seen_hits.add(key)
                hit_fn = _enclosing_fn(idx)
                findings.append({
                    "path": path_str,
                    "line": idx,
                    "pattern": pat[:120],
                    "same_enclosing_fn": bool(anchor_fn is not None and hit_fn == anchor_fn),
                    "enclosing_fn": hit_fn[0] if hit_fn else "",
                })
                if len(findings) >= max_items:
                    return findings

    if insert_pairs:
        nonblank_cur = [
            (idx, raw_ln.strip())
            for idx, raw_ln in enumerate(cur_lines, 1)
            if raw_ln.strip() and not raw_ln.lstrip().startswith("//")
        ]
        for anchor_ln, prev_s, next_s, anchor_s in insert_pairs:
            anchor_fn = _enclosing_fn(anchor_ln)
            for k in range(len(nonblank_cur) - 1):
                idx1, s1 = nonblank_cur[k]
                idx2, s2 = nonblank_cur[k + 1]
                if idx2 - idx1 > 3 or s1 != prev_s or s2 != next_s:
                    continue
                if idx1 in changed_cur_lines or idx2 in changed_cur_lines:
                    continue
                if _in_ranges(idx1, cur_test_ranges) or _in_ranges(idx2, cur_test_ranges):
                    continue
                key = (idx2, anchor_s)
                if key in seen_hits:
                    continue
                seen_hits.add(key)
                hit_fn = _enclosing_fn(idx2)
                findings.append({
                    "path": path_str,
                    "line": idx2,
                    "pattern": anchor_s[:120],
                    "same_enclosing_fn": bool(anchor_fn is not None and hit_fn == anchor_fn),
                    "enclosing_fn": hit_fn[0] if hit_fn else "",
                })
                if len(findings) >= max_items:
                    return findings
    return findings


def _collect_call_labels_in_src(
    src: str,
    macro_name: str,
    *,
    skip_span: tuple[int, int] | None = None,
    file_prefix: str = "",
) -> list[str]:
    """Return caller labels (`fn`, `impl ...@L..`, or `top_level@L..`) invoking `macro_name!` in `src`."""
    masked = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src or "", flags=re.DOTALL)
    masked = re.sub(r"//[^\n]*", "", masked)
    lines = masked.splitlines()
    if not lines:
        return []
    fn_spans = _extract_brace_spans(lines, _FN_HEADER_PATTERN, require_semicolon_break=True)
    impl_spans = _extract_brace_spans(lines, _IMPL_HEADER_PATTERN, header_mode="impl")
    pat = re.compile(rf"\b{re.escape(macro_name)}\s*!")
    callers: list[str] = []
    for idx, ln_txt in enumerate(lines, 1):
        if skip_span and skip_span[0] <= idx <= skip_span[1]:
            continue
        if not pat.search(ln_txt):
            continue
        fn_name = next((fn for fn, fs, fe in fn_spans if fs <= idx <= fe), None)
        if fn_name:
            label = f"{file_prefix}{fn_name}"
        else:
            impl_hdr = next((hdr for hdr, is_, ie in impl_spans if is_ <= idx <= ie), None)
            if impl_hdr:
                label = f"{file_prefix}{impl_hdr}@L{idx}"
            else:
                label = f"{file_prefix}top_level@L{idx}"
        if label not in callers:
            callers.append(label)
    return callers


def _macro_invocation_callers(
    code: str,
    changed_lines: list[int],
    root: Path | None = None,
    rel_path: str | None = None,
    ckg: Any = None,
) -> list[tuple[str, list[str]]]:
    """Return [(macro_name, [caller_labels])] for macro_rules! blocks touched by changed_lines."""
    if not code or not changed_lines:
        return []
    lines = code.splitlines()
    changed_set = set(changed_lines)
    macro_blocks = _extract_brace_spans(lines, _MACRO_HEADER_PATTERN, header_mode="macro")
    touched = [(name, s, e) for name, s, e in macro_blocks if any(s <= ln <= e for ln in changed_set)]
    if not touched:
        return []
    other_rs_cache: list[tuple[str, str]] | None = None
    rel_norm = str(rel_path or "").replace("\\", "/").lstrip("./")
    results: list[tuple[str, list[str]]] = []
    for m_name, m_s, m_e in touched:
        callers = _collect_call_labels_in_src(code, m_name, skip_span=(m_s, m_e))
        if root is not None:
            if other_rs_cache is None:
                other_rs_cache = []
                cand_rels: list[str] = []
                if ckg is not None and hasattr(ckg, "iter_parsed_files"):
                    try:
                        cand_rels = sorted(
                            str(pf.rel_path).replace("\\", "/")
                            for pf in ckg.iter_parsed_files(exclude_tests=True)
                        )
                    except Exception:
                        cand_rels = []
                if not cand_rels:
                    try:
                        root_res = root.resolve()
                        for fpath in sorted(root_res.rglob("*.rs")):
                            rel = fpath.relative_to(root_res).as_posix()
                            parts = rel.split("/")
                            if any(seg in parts[:-1] for seg in ("target", ".git", "tests", "benches", "examples")):
                                continue
                            cand_rels.append(rel)
                            if len(cand_rels) >= 250:
                                break
                    except OSError:
                        cand_rels = []
                for other_rel in cand_rels:
                    if rel_norm and other_rel == rel_norm:
                        continue
                    try:
                        txt = (root / other_rel).read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    other_rs_cache.append((other_rel, txt))
            for other_rel, other_txt in other_rs_cache:
                if m_name not in other_txt:
                    continue
                for lbl in _collect_call_labels_in_src(other_txt, m_name, file_prefix=f"{other_rel}:"):
                    if lbl not in callers:
                        callers.append(lbl)
        if callers:
            results.append((m_name, callers))
    return results


def _detect_modified_fn_names(replacements: list[tuple]) -> tuple[list[str], list[tuple[str, str]]]:
    changed_fns = []
    changed_types = []
    for old_item, new_item, _, _ in replacements:
        old_sigs = {}
        for m in _FN_SIG_RE.finditer(old_item or ""):
            old_sigs.setdefault(m.group("name"), []).append(" ".join(m.group(0).split()))
        new_sigs = {}
        for m in _FN_SIG_RE.finditer(new_item or ""):
            new_sigs.setdefault(m.group("name"), []).append(" ".join(m.group(0).split()))
        for name, o_list in old_sigs.items():
            if (name not in new_sigs or o_list != new_sigs[name]) and name not in changed_fns:
                changed_fns.append(name)

        old_types = {m.group("name"): m.group("kind") for m in _TYPE_SIG_RE.finditer(old_item or "")}
        new_types = {m.group("name"): m.group("kind") for m in _TYPE_SIG_RE.finditer(new_item or "")}
        for name, kind in old_types.items():
            if name in new_types and (old_item != new_item) and (name, kind) not in changed_types:
                changed_types.append((name, kind))
    return changed_fns, changed_types


def _ckg_cross_file_impact_notice(
    root: Path,
    state: Any,
    rel_path: str | list[str],
    changed_lines: list[int] | dict[str, list[int]] | None = None,
) -> str:
    """Return a cross-file producer->consumer notice for edited Rust source file(s)."""
    ckg = getattr(state, "ckg", None)
    rel_paths = [rel_path] if isinstance(rel_path, str) else list(rel_path or [])
    rs_paths = [p for p in rel_paths if isinstance(p, str) and p.endswith(".rs")]
    if ckg is None or not rs_paths:
        return ""
    if isinstance(changed_lines, dict):
        changed_map = {k: list(v) for k, v in changed_lines.items() if v} or None
    elif changed_lines and len(rs_paths) == 1:
        changed_map = {rs_paths[0]: list(changed_lines)}
    else:
        changed_map = None
    try:
        impact_mod = _loader.load_locate_module("rust_impact.py")
        surface = impact_mod.build_impact_surface(
            ckg, rs_paths, changed_lines=changed_map,
        )
        text = impact_mod.format_impact_surface(surface, max_chars=1200)
    except Exception:
        return ""
    if not text:
        return ""
    emitted = getattr(state, "_emitted_ckg_impact_sigs", None)
    if isinstance(emitted, set):
        sig = (tuple(sorted(rs_paths)), hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16])
        if sig in emitted:
            return ""
        emitted.add(sig)
    return (
        "\n[CKG cross-file impact: this file's symbols are consumed elsewhere. "
        "Verify each listed consumer handles the new producer output before submitting.]\n"
        f"{text}"
    )
