"""Untouched inline-test error exemption, Cargo JSON diagnostic formatting, and insta/smoke helpers."""

from __future__ import annotations

import difflib
import importlib.util
import json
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

_config_mod = _loader.load_locate_module("config.py")
_regex_mod = _loader.load_locate_module("regex_catalog.py")
_text_mod = _loader.load_locate_module("patching/hygiene/text_editing.py")
_rules_mod = _loader.load_locate_module("patching/hygiene/edit_hygiene_rules.py")

_CFG = _config_mod.DEFAULT_CONFIG
inline_test_line_ranges = _rules_mod.inline_test_line_ranges

_SMOKE_STOP_TOKENS = frozenset({
    "self", "super", "crate", "true", "false", "none", "some", "result", "option",
    "struct", "enum", "trait", "impl", "type", "const", "static", "async", "await",
    "return", "match", "else", "while", "loop", "default", "clone", "copy", "drop",
    "from", "into", "name", "value", "item", "data", "info", "kind", "mode", "state",
    "config", "error", "errors", "test", "tests", "main", "utils", "helper", "common",
})
_COMPILER_SUMMARY_MSG_RE = re.compile(
    r"^(?:could not compile\b|aborting due to\b|build failed\b|\d+ targets? failed\b)",
    re.IGNORECASE,
)
_BROKEN_CONTRACT_SYM_RE = re.compile(
    r"(?:initializer of|fields in|no field(?:s)? named|implemented for|method|function|associated function|trait|struct|enum|fn|field)\s+"
    r"\x60?(?:[A-Za-z0-9_]+::)*([A-Za-z_][A-Za-z0-9_]*)\x60?"
    r"|\x60?(?:[A-Za-z0-9_]+::)*([A-Z][A-Za-z0-9_]*)\x60?\s+initializer\b"
)
_BACKTICK_SYM_RE = re.compile(r"\x60([A-Za-z_][A-Za-z0-9_:<>]*)\x60")
_IDENT_TOKEN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_STOP_SYM_TOKENS = _SMOKE_STOP_TOKENS | frozenset({
    "pub", "mut", "ref", "let", "for", "with", "fn", "mod", "use", "as", "in", "where",
    "super", "crate", "self", "str", "string", "bool", "usize", "isize", "i32", "i64",
    "u8", "u16", "u32", "u64", "f32", "f64", "vec", "box", "arc", "rc",
})
_DECL_ITEM_RE = re.compile(
    r"^\s*(?P<vis>pub(?:\s*\([^)]+\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?"
    r"(?:fn|struct|enum|trait|type|mod)\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)
_IMPL_ITEM_RE = re.compile(
    r"^\s*impl(?:<[^>]*>)?\s+(?:(?P<trait>[A-Za-z_][A-Za-z0-9_:]*)\s+for\s+)?(?P<target>[A-Za-z_][A-Za-z0-9_:]*)"
)
_FIELD_DECL_RE = re.compile(r"^\s*(?P<vis>pub(?:\s*\([^)]+\))?\s+)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*:")
_BREAKING_CONTRACT_SIGNAL_RE = re.compile(
    r"(?:"
    r"\bbreaking\s+change\b|"
    r"\bbreak(?:s|ing)?\s+(?:existing\s+)?(?:api|callers?|compatibility)\b|"
    r"\brename(?:d|s)?\b|"
    r"\b(?:remove|delete|drop)(?:d|s)?\s+(?:the\s+|\x60?[A-Za-z_][A-Za-z0-9_:]*\x60?\s+)?(?:field|method|function|fn|param(?:eter)?s?|arg(?:ument)?s?|type\s+param(?:eter)?|generic|lifetime|trait|variant)\b|"
    r"\b(?:add|introduce|require)(?:d|s|ing)?\s+(?:a\s+)?(?:new\s+)?(?:required\s+)?(?:field|param(?:eter)?s?|arg(?:ument)?s?|method|associated\s+type|generic|lifetime)\b|"
    r"\b(?:change|update|modify|alter|widen|narrow|refactor)(?:d|s|ing)?\s+(?:the\s+|\x60?[A-Za-z_][A-Za-z0-9_:]*\x60?\s+)?(?:signature|return\s+type|param(?:eter)?s?|arg(?:ument)?s?|field\s+type|trait\s+(?:bound|method|signature)|struct\s+(?:fields?|definition|literal))\b|"
    r"\breplace\s+\x60?[A-Za-z_][A-Za-z0-9_:<>]*\x60?\s+with\b|"
    r"\b(?:accept|take)s?\s+\x60(?:[A-Za-z_][A-Za-z0-9_]*\s*:\s*|impl\s+|&|\*|[A-Z])[^`\n]+\x60"
    r")",
    re.IGNORECASE,
)
_NON_BREAKING_GUARD_RE = re.compile(
    r"\b(?:without\s+breaking|non-?breaking|preserve\s+(?:existing\s+)?(?:api|callers?|compatibility)|backwards?-?compat(?:ible|ibility))\b",
    re.IGNORECASE,
)
_STDOUT_BLOCK_RE = re.compile(r"(?ms)^---- .+? stdout ----\s*.*?(?=^---- .+? stdout ----|^failures:|^test result:|\Z)")
_FAILURES_SECTION_RE = re.compile(r"(?ms)^failures:\s*\n.*?(?=^test result:|\Z)")
_SNAPSHOT_SUMMARY_DASH_RE = re.compile(r"(?ms)^-{3,} Snapshot Summary.*?(?=^test result:|\Z)")
_SNAPSHOT_SUMMARY_COLON_RE = re.compile(r"(?ms)^Snapshot Summary:.*?(?=^test result:|\Z)")
_COMPILE_FAILURE_RE = re.compile(r"error\[E\d+\]|could not compile", re.IGNORECASE)
_DIAG_ERROR_HEADER_RE = re.compile(r"(?m)^error(?:\[(E\d{4})\])?:\s*([^\n]+)")
_DIAG_ERROR_LOC_RE = re.compile(r"(?m)^error(?:\[E\d{4}\])?:[^\n]*\n\s*-->\s*([^\n:]+):(\d+):\d+")
_TRAIT_MISMATCH_RE = re.compile(
    r"(?:doesn't match|do not match|do not correspond|incompatible type).*?\btrait\b",
    re.IGNORECASE,
)
_SMOKE_ENV_FAILURE_MARKERS = (
    "failed to download", "failed to fetch", "requires rustc", "network is unreachable",
    "could not resolve host", "connection reset", "connection refused", "connection timed out",
    "failed to connect to", "gnutls recv error", "failed to select a version",
    "failed to update", "failed to load source",
    "only accepted on the nightly compiler",
)


def _extract_diff_symbol_tokens(state_obj: Any, selected_paths: list[Path]) -> set[str]:
    """Extract informative lowercase symbol tokens from changed lines and enclosing CKG items."""
    tokens: set[str] = set()
    root = state_obj.root.resolve()
    ckg = getattr(state_obj, "ckg", None)

    def _add_ident(ident: str) -> None:
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", ident).lower()
        for part in re.split(r"_+", spaced):
            if len(part) >= 4 and part not in _SMOKE_STOP_TOKENS:
                tokens.add(part)

    for p_obj in selected_paths:
        if p_obj.suffix != ".rs":
            continue
        cur_file = root / p_obj
        orig = state_obj.originals.get(p_obj)
        if not cur_file.is_file() or orig is None or orig[0] is None:
            continue
        try:
            old_lines = orig[0].decode("utf-8", errors="replace").splitlines()
            new_lines = cur_file.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
        changed_lines: list[str] = []
        changed_new_nums: set[int] = set()
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag in ("replace", "insert"):
                changed_lines.extend(new_lines[j1:j2])
                changed_new_nums.update(range(j1 + 1, j2 + 1))
            if tag in ("replace", "delete"):
                changed_lines.extend(old_lines[i1:i2])
                changed_new_nums.add(min(len(new_lines), j1 + 1))
        for ln in changed_lines[:120]:
            for ident in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", ln):
                _add_ident(ident)
        if ckg is not None and changed_new_nums and hasattr(ckg, "get_parsed_file"):
            pf = ckg.get_parsed_file(cur_file)
            if pf is not None:
                for it in getattr(pf, "items", ()) or ():
                    if it.get("is_test"):
                        continue
                    s_ln, e_ln = int(it.get("line") or 0), int(it.get("end_line") or 0)
                    if it.get("name") and any(s_ln <= ln_n <= e_ln for ln_n in changed_new_nums):
                        _add_ident(str(it["name"]))
    return tokens


def _extract_cargo_json_diagnostics(stdout: str) -> list[dict]:
    """Extract simplified rustc compiler-message dicts from `cargo --message-format=json` stdout."""
    diagnostics: list[dict] = []
    for line in (stdout or "").splitlines():
        if not line.lstrip().startswith("{"):
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if not isinstance(item, dict) or item.get("reason") != "compiler-message":
            continue
        msg = item.get("message")
        if not isinstance(msg, dict):
            continue
        spans = [
            {
                "file_name": sp.get("file_name"),
                "line_start": sp.get("line_start"),
                "line_end": sp.get("line_end"),
                "is_primary": bool(sp.get("is_primary")),
            }
            for sp in (msg.get("spans") or ())
            if isinstance(sp, dict)
        ]
        diagnostics.append({
            "level": msg.get("level"),
            "code": (msg.get("code") or {}).get("code") if isinstance(msg.get("code"), dict) else None,
            "message": msg.get("message") or "",
            "spans": spans,
        })
    return diagnostics


def _format_diagnostics_summary(diagnostics: list[dict], stderr: str, limit: int = 3000) -> str:
    """Format structured error diagnostics first so trailing warnings never truncate errors."""
    lines: list[str] = []
    for d in diagnostics:
        if d.get("level") != "error":
            continue
        code = d.get("code")
        prefix = f"error[{code}]" if code else "error"
        lines.append(f"{prefix}: {d.get('message', '')}")
        spans = d.get("spans") or []
        primary = [sp for sp in spans if sp.get("is_primary")] or spans[:1]
        for sp in primary:
            if sp.get("file_name") and sp.get("line_start"):
                lines.append(f"  --> {sp['file_name']}:{sp['line_start']}:1")
    if lines:
        head = "\n".join(lines)
        if len(head) >= limit:
            return head[:limit]
        tail = (stderr or "").strip()
        if tail:
            rem = limit - len(head) - 1
            if rem > 80:
                return f"{head}\n{tail[-rem:]}"
        return head
    return (stderr.strip() or "")[-limit:]


def _narrow_smoke_baseline_command(command: list[str], failed_tests: list[str]) -> list[str]:
    """Narrow a failed smoke cargo command to the failing test(s) or common module prefix."""
    cleaned = [re.sub(r" - should panic$", "", str(t)).strip() for t in (failed_tests or ()) if str(t).strip()]
    if not cleaned:
        return list(command)
    if len(cleaned) == 1:
        test_filter = cleaned[0]
    else:
        split_parts = [name.split("::") for name in cleaned]
        prefix: list[str] = []
        for idx in range(min(len(p) for p in split_parts) - 1):
            seg = split_parts[0][idx]
            if all(p[idx] == seg for p in split_parts):
                prefix.append(seg)
            else:
                break
        if not prefix:
            return list(command)
        test_filter = "::".join(prefix) + "::"

    base = list(command)
    if "--lib" in base:
        idx = base.index("--lib")
        if idx + 1 < len(base) and not base[idx + 1].startswith("-"):
            base = base[: idx + 1]
    elif "--test" in base:
        idx = base.index("--test")
        if idx + 2 < len(base) and not base[idx + 2].startswith("-"):
            base = base[: idx + 2]
    else:
        for idx, tok in enumerate(base):
            if tok.startswith("--test="):
                if idx + 1 < len(base) and not base[idx + 1].startswith("-"):
                    base = base[: idx + 1]
                break
    base.append(test_filter)
    return base


def _strip_snapshot_diff_noise(text: str) -> str:
    """Remove insta snapshot diff payload lines so template strings inside snapshots are not misclassified."""
    out = []
    in_snapshot_block = False
    for line in text.splitlines():
        low = line.strip().lower()
        if "snapshot summary" in low:
            in_snapshot_block = True
            continue
        if in_snapshot_block:
            if (
                low.startswith("to update snapshots")
                or low.startswith("thread '")
                or low.startswith("failures:")
                or low.startswith("test result:")
                or low.startswith("---- ")
            ):
                in_snapshot_block = False
            else:
                continue
        if low.startswith("stored new snapshot "):
            continue
        out.append(line)
    return "\n".join(out)


def _extract_smoke_failure_details(stdout: str, stderr: str, limit: int = 2400) -> str:
    """Preserve panic assertions and snapshot diffs instead of trailing .snap.new paths."""
    cleaned_stdout_lines = []
    snap_new_count = 0
    for line in (stdout or "").splitlines():
        if line.lstrip().startswith("stored new snapshot "):
            snap_new_count += 1
            continue
        cleaned_stdout_lines.append(line)
    cleaned_stdout = "\n".join(cleaned_stdout_lines).strip()
    cleaned_stderr = "\n".join(
        line for line in (stderr or "").splitlines()
        if not _regex_mod.CARGO_PROGRESS_LINE_RE.match(line)
    ).strip()

    excerpts = []
    blocks = list(_STDOUT_BLOCK_RE.finditer(cleaned_stdout))
    if blocks:
        for match in blocks[:2]:
            blk = match.group(0).strip()
            if blk:
                excerpts.append(blk[:1000])
    failures_m = _FAILURES_SECTION_RE.search(cleaned_stdout)
    if failures_m:
        excerpts.append(failures_m.group(0).strip()[:500])
    result_lines = [
        line for line in cleaned_stdout.splitlines()
        if line.startswith("test result:") or "panicked at" in line or "FAILED" in line
    ]
    if not excerpts and result_lines:
        excerpts.append("\n".join(result_lines[:15]))
    if snap_new_count:
        excerpts.append(f"[{snap_new_count} .snap.new snapshot mismatch file(s) generated]")
    if cleaned_stderr:
        excerpts.append(cleaned_stderr[-800:])
    combined = "\n\n".join(part for part in excerpts if part).strip()
    if not combined:
        combined = f"{cleaned_stdout}\n{cleaned_stderr}".strip()
    return combined[:limit] if len(combined) > limit else combined


def _extract_snapshot_diff_hunks(stdout: str, limit: int = 4000) -> list[str]:
    """Extract insta snapshot diff hunks from cargo test output."""
    text = stdout or ""
    blocks: list[str] = []
    for match in _SNAPSHOT_SUMMARY_DASH_RE.finditer(text):
        block = match.group(0).strip()
        if block:
            blocks.append(block)
    if not blocks:
        for match in _SNAPSHOT_SUMMARY_COLON_RE.finditer(text):
            block = match.group(0).strip()
            if block:
                blocks.append(block)
    if not blocks:
        for line in text.splitlines():
            if re.match(r"^\s*[-+]\s", line) or "snapshot assertion" in line.lower():
                blocks.append(line.strip())
    joined = "\n\n".join(blocks)
    return [joined[:limit]] if joined else []


def _snapshot_hunks_differ(patched_details: str, baseline_stdout: str) -> bool:
    """Return True when the patched run and the unpatched baseline produce different snapshots."""
    patched_hunks = _extract_snapshot_diff_hunks(patched_details or "")
    baseline_hunks = _extract_snapshot_diff_hunks(baseline_stdout or "")
    if not patched_hunks and not baseline_hunks:
        return False
    patched_norm = re.sub(r"\s+", " ", "\n".join(patched_hunks)).strip()
    baseline_norm = re.sub(r"\s+", " ", "\n".join(baseline_hunks)).strip()
    return patched_norm != baseline_norm


def _has_non_snapshot_panic(text: str) -> bool:
    """Detect panics in cleaned cargo test output that are not insta snapshot assertions."""
    lines = _strip_snapshot_diff_noise(text or "").splitlines()
    for idx, line in enumerate(lines):
        if "panicked at" not in line.lower():
            continue
        window = line.lower()
        if idx + 1 < len(lines):
            window += "\n" + lines[idx + 1].lower()
        if "snapshot assertion" not in window and "/insta-" not in window and "\\insta-" not in window:
            return True
    return False


def _is_pure_insta_snapshot_failure(stdout: str, stderr: str) -> bool:
    """Return True when a failing cargo test run fails solely on insta snapshot mismatches."""
    combined = f"{stdout or ''}\n{stderr or ''}"
    if _COMPILE_FAILURE_RE.search(combined):
        return False
    out_text = stdout or ""
    out_low = out_text.lower()
    if not any(m in out_low for m in ("snapshot summary", "snapshot assertion for", "stored new snapshot ")):
        return False
    blocks = _STDOUT_BLOCK_RE.findall(out_text)
    if blocks:
        for blk in blocks:
            blk_low = blk.lower()
            if "snapshot summary" not in blk_low and "snapshot assertion for" not in blk_low:
                return False
            if _has_non_snapshot_panic(blk):
                return False
    elif _has_non_snapshot_panic(out_text):
        return False
    return True


def _smoke_environment_failure(stdout: str, stderr: str) -> bool:
    """Identify failures that clearly originate outside the code under test."""
    filtered_stdout = _strip_snapshot_diff_noise(stdout or "")
    text = f"{filtered_stdout}\n{stderr or ''}".lower()
    return any(marker in text for marker in _SMOKE_ENV_FAILURE_MARKERS)


def _is_dedicated_test_rel(rel_posix: str) -> bool:
    low = rel_posix.lower()
    return (
        low.startswith(("tests/", "benches/", "examples/"))
        or "/tests/" in low
        or "/benches/" in low
        or "/examples/" in low
        or low.endswith(("_test.rs", "tests.rs"))
    )


def _loc_in_untouched_tests(
    root: Path,
    raw_file: str,
    line_no: int,
    originals: dict,
) -> bool:
    try:
        fpath = (root / str(raw_file).strip()).resolve()
        if not fpath.is_file() or not fpath.is_relative_to(root):
            return False
        rel = fpath.relative_to(root)
        if _is_dedicated_test_rel(rel.as_posix()):
            return rel not in (originals or {})
        cur_text = fpath.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return False
    cur_lines = cur_text.splitlines()
    cur_ranges = inline_test_line_ranges(cur_text)
    if not any(s <= line_no <= e for s, e in cur_ranges):
        return False
    orig_raw = (originals or {}).get(rel)
    if orig_raw and orig_raw[0] is not None:
        orig_text = orig_raw[0].decode("utf-8", errors="replace")
        orig_lines = orig_text.splitlines()
        orig_blocks = [
            [ln.rstrip() for ln in orig_lines[s - 1 : e]]
            for s, e in inline_test_line_ranges(orig_text)
        ]
        hit_span = next(((s, e) for s, e in cur_ranges if s <= line_no <= e), None)
        if hit_span is None:
            return False
        hit_block = [ln.rstrip() for ln in cur_lines[hit_span[0] - 1 : hit_span[1]]]
        if not hit_block or hit_block not in orig_blocks:
            return False
    return True


def _split_symbol_tokens(raw: str) -> set[str]:
    out: set[str] = set()
    clean = str(raw or "").split("<", 1)[0].strip()
    if not clean:
        return out
    for part in re.split(r"::|\.", clean):
        ident = part.strip()
        if len(ident) >= 2 and ident.isidentifier() and ident.lower() not in _STOP_SYM_TOKENS:
            out.add(ident)
    return out


def _extract_contract_requested_symbols(
    contract: dict[str, Any] | None,
    issue_text: str = "",
) -> set[str]:
    syms: set[str] = set()
    if isinstance(contract, dict):
        for key in ("requested_symbols", "symbols", "api_symbols", "identifiers", "anchors"):
            val = contract.get(key)
            if isinstance(val, (list, tuple, set)):
                for item in val:
                    syms |= _split_symbol_tokens(str(item))
    for raw in _BACKTICK_SYM_RE.findall(issue_text or ""):
        syms |= _split_symbol_tokens(raw)
    return syms


def _extract_broken_symbols(
    diag_texts: list[str],
    root: Path | None = None,
    locs: list[tuple[str, int]] | None = None,
) -> set[str]:
    syms: set[str] = set()
    for txt in diag_texts:
        for g1, g2 in _BROKEN_CONTRACT_SYM_RE.findall(txt or ""):
            tok = (g1 or g2 or "").strip()
            if tok and tok.lower() not in _STOP_SYM_TOKENS:
                syms.add(tok)
        for bt in _BACKTICK_SYM_RE.findall(txt or ""):
            syms |= _split_symbol_tokens(bt)
    if root is not None and locs:
        file_cache: dict[str, list[str]] = {}
        for raw_file, ln_no in locs:
            key = str(raw_file).strip()
            lines = file_cache.get(key)
            if lines is None:
                try:
                    fpath = (root / key).resolve()
                    lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines() if fpath.is_file() else []
                except (OSError, ValueError):
                    lines = []
                file_cache[key] = lines
            if 1 <= ln_no <= len(lines):
                window = "\n".join(lines[max(0, ln_no - 4) : min(len(lines), ln_no + 2)])
                for tok in _IDENT_TOKEN_RE.findall(window):
                    if len(tok) >= 2 and tok.lower() not in _STOP_SYM_TOKENS:
                        syms.add(tok)
    return syms


def _is_bare_pub(vis: str | None) -> bool:
    if not vis:
        return False
    return "(" not in vis and vis.strip() == "pub"


def _scan_enclosing_decl(lines: list[str], idx_0: int, diff_syms: set[str], pub_syms: set[str]) -> None:
    """Walk up within enclosing brace scope to record item/impl declarations and bare `pub` visibility."""
    if not (0 <= idx_0 < len(lines)):
        return
    depth = 0
    min_depth = 0
    closed_since_min = False
    for j in range(idx_0, max(-1, idx_0 - 80), -1):
        line = lines[j]
        opens = line.count("{")
        closes = line.count("}")
        is_enclosing = j == idx_0
        if j < idx_0:
            depth += closes - opens
            if depth < min_depth:
                min_depth = depth
                closed_since_min = False
                is_enclosing = True
            elif depth == min_depth < 0 and not closed_since_min:
                is_enclosing = True
            elif closes > 0:
                closed_since_min = True
        if not is_enclosing:
            continue
        m = _DECL_ITEM_RE.match(line)
        if m:
            name = m.group("name")
            if name and name.lower() not in _STOP_SYM_TOKENS:
                diff_syms.add(name)
                if _is_bare_pub(m.group("vis")):
                    pub_syms.add(name)
            if (
                re.search(r"\b(?:struct|enum|trait|mod)\b", line)
                or (line and not line[0].isspace() and opens == closes)
            ):
                break
            continue
        im = _IMPL_ITEM_RE.match(line)
        if im:
            for grp in ("trait", "target"):
                val = im.group(grp)
                if val:
                    diff_syms |= _split_symbol_tokens(val)
            if line and not line[0].isspace():
                break


def _diff_attribution_and_visibility(
    root: Path,
    originals: dict[Path, Any] | None,
    ckg: Any = None,
) -> tuple[bool, set[str], set[str]]:
    """Collect changed production symbols and bare-`pub` items touched across `originals`."""
    diff_syms: set[str] = set()
    pub_syms: set[str] = set()
    has_prod_diff = False
    for raw_rel, orig_raw in (originals or {}).items():
        try:
            rel = Path(raw_rel)
            if _is_dedicated_test_rel(rel.as_posix()):
                continue
            fpath = (root / rel).resolve()
            cur_text = fpath.read_text(encoding="utf-8", errors="replace") if fpath.is_file() else ""
        except (OSError, ValueError):
            continue
        orig_text = (
            orig_raw[0].decode("utf-8", errors="replace")
            if orig_raw and orig_raw[0] is not None
            else ""
        )
        if cur_text == orig_text:
            continue
        cur_lines = cur_text.splitlines()
        orig_lines = orig_text.splitlines()
        cur_test_ranges = inline_test_line_ranges(cur_text)
        orig_test_ranges = inline_test_line_ranges(orig_text)

        def _in_ranges(ln_1based: int, ranges: list[tuple[int, int]]) -> bool:
            return any(s <= ln_1based <= e for s, e in ranges)

        sm = difflib.SequenceMatcher(None, orig_lines, cur_lines)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            prod_orig = [k for k in range(i1, i2) if not _in_ranges(k + 1, orig_test_ranges)]
            prod_cur = [k for k in range(j1, j2) if not _in_ranges(k + 1, cur_test_ranges)]
            if not prod_orig and not prod_cur:
                continue
            has_prod_diff = True
            for k in prod_orig:
                ln = orig_lines[k]
                for tok in _IDENT_TOKEN_RE.findall(ln):
                    if len(tok) >= 2 and tok.lower() not in _STOP_SYM_TOKENS:
                        diff_syms.add(tok)
                fm = _FIELD_DECL_RE.match(ln)
                if fm and _is_bare_pub(fm.group("vis")):
                    pub_syms.add(fm.group("name"))
                _scan_enclosing_decl(orig_lines, k, diff_syms, pub_syms)
            for k in prod_cur:
                ln = cur_lines[k]
                for tok in _IDENT_TOKEN_RE.findall(ln):
                    if len(tok) >= 2 and tok.lower() not in _STOP_SYM_TOKENS:
                        diff_syms.add(tok)
                fm = _FIELD_DECL_RE.match(ln)
                if fm and _is_bare_pub(fm.group("vis")):
                    pub_syms.add(fm.group("name"))
                _scan_enclosing_decl(cur_lines, k, diff_syms, pub_syms)

        if ckg is not None and hasattr(ckg, "get_parsed_file"):
            pf = ckg.get_parsed_file((root / rel).resolve())
            if pf is not None:
                for it in getattr(pf, "items", ()) or ():
                    nm = str(it.get("name") or "")
                    vis = str(it.get("vis") or "")
                    if nm in diff_syms and _is_bare_pub(vis):
                        pub_syms.add(nm)
    return has_prod_diff, diff_syms, pub_syms


def evaluate_untouched_test_isolation_proof(
    root: Path,
    diagnostics_or_text: list[dict[str, Any]] | str,
    originals: dict[Path, Any] | None = None,
    contract: dict[str, Any] | None = None,
    issue_text: str = "",
    compat_mode: str = "contract_scoped",
    ckg: Any = None,
) -> dict[str, Any]:
    """Verify contract-scoped isolation guarantees before allowing untouched test compile breakage."""
    mode = str(compat_mode or "contract_scoped").strip().lower()
    if mode not in ("strict", "contract_scoped"):
        mode = "contract_scoped"

    root_res = root.resolve()
    orig_map = originals or {}
    req_syms = _extract_contract_requested_symbols(contract, issue_text)
    breaking_requested = bool(
        _BREAKING_CONTRACT_SIGNAL_RE.search(issue_text or "")
        and not _NON_BREAKING_GUARD_RE.search(issue_text or "")
    )

    def _result(
        allowed: bool,
        reason: str,
        *,
        error_codes: set[str] | None = None,
        error_files: set[str] | None = None,
        broken_syms: set[str] | None = None,
        matched_syms: set[str] | None = None,
        is_ext_pub: bool = False,
        loc_ok: bool = False,
        causal_ok: bool = False,
        scope: str = "none",
    ) -> dict[str, Any]:
        return {
            "allowed": bool(allowed),
            "compat_mode": mode,
            "reason": reason,
            "error_codes": sorted(error_codes or ()),
            "error_files": sorted(error_files or ()),
            "broken_symbols": sorted(broken_syms or ()),
            "requested_symbols": sorted(req_syms),
            "matched_symbols": sorted(matched_syms or ()),
            "is_external_pub_breakage": bool(is_ext_pub),
            "breaking_change_requested": breaking_requested,
            "location_isolated": bool(loc_ok),
            "causal_diff_verified": bool(causal_ok),
            "scope": scope,
        }

    if mode == "strict":
        return _result(False, "strict_mode_disallowed")

    error_codes: set[str] = set()
    locs: list[tuple[str, int]] = []
    diag_texts: list[str] = []

    if isinstance(diagnostics_or_text, list):
        errors = [d for d in diagnostics_or_text if isinstance(d, dict) and d.get("level") == "error"]
        if not errors:
            return _result(False, "no_errors")
        for err in errors:
            ecode = str(err.get("code") or "").strip()
            msg = str(err.get("message") or "").strip()
            spans = [
                sp for sp in (err.get("spans") or ())
                if isinstance(sp, dict) and sp.get("file_name") and sp.get("line_start")
            ]
            if not ecode and not spans and (_COMPILER_SUMMARY_MSG_RE.match(msg) or "previous error" in msg.lower()):
                continue
            if ecode:
                error_codes.add(ecode)
            primary = [sp for sp in spans if sp.get("is_primary")] or spans[:1]
            if not primary:
                return _result(False, "non_isolated_locations", error_codes=error_codes)
            for sp in primary:
                locs.append((str(sp["file_name"]), int(sp["line_start"])))
            diag_texts.append(msg)
            for ch in (err.get("children") or ()):
                if isinstance(ch, dict) and ch.get("message"):
                    diag_texts.append(str(ch["message"]))
            if err.get("rendered"):
                diag_texts.append(str(err["rendered"]))
    else:
        text = str(diagnostics_or_text or "")
        headers = _DIAG_ERROR_HEADER_RE.findall(text)
        if not headers:
            return _result(False, "no_errors")
        real_errors = 0
        for code, msg in headers:
            stripped_msg = msg.strip()
            if not code and (_COMPILER_SUMMARY_MSG_RE.match(stripped_msg) or "previous error" in stripped_msg.lower()):
                continue
            if code:
                error_codes.add(code)
            real_errors += 1
        if not real_errors:
            return _result(False, "no_errors", error_codes=error_codes)
        raw_locs = _DIAG_ERROR_LOC_RE.findall(text)
        if not raw_locs:
            return _result(False, "non_isolated_locations", error_codes=error_codes)
        locs = [(rf, int(ln_s)) for rf, ln_s in raw_locs]
        diag_texts.append(text)

    if not locs:
        return _result(False, "no_errors", error_codes=error_codes)

    error_files: set[str] = set()
    has_dedicated_test_loc = False
    for raw_file, ln_no in locs:
        if not _loc_in_untouched_tests(root_res, raw_file, ln_no, orig_map):
            return _result(False, "non_isolated_locations", error_codes=error_codes)
        try:
            rel_posix = (root_res / str(raw_file).strip()).resolve().relative_to(root_res).as_posix()
        except (OSError, ValueError):
            rel_posix = str(raw_file).strip()
        error_files.add(rel_posix)
        if _is_dedicated_test_rel(rel_posix):
            has_dedicated_test_loc = True

    broken_syms = _extract_broken_symbols(diag_texts, root=root_res, locs=locs)
    has_prod_diff, diff_syms, pub_syms = _diff_attribution_and_visibility(root_res, orig_map, ckg=ckg)
    matched_diff = broken_syms & diff_syms
    if not has_prod_diff or not matched_diff:
        return _result(
            False,
            "no_causal_production_diff",
            error_codes=error_codes,
            error_files=error_files,
            broken_syms=broken_syms,
            loc_ok=True,
            causal_ok=False,
        )

    is_ext_pub = has_dedicated_test_loc or bool(matched_diff & pub_syms)
    if not is_ext_pub:
        return _result(
            True,
            "contract_scoped_isolated",
            error_codes=error_codes,
            error_files=error_files,
            broken_syms=broken_syms,
            matched_syms=matched_diff,
            is_ext_pub=False,
            loc_ok=True,
            causal_ok=True,
            scope="private_or_inline",
        )

    matched_contract = broken_syms & req_syms
    if breaking_requested and matched_contract:
        return _result(
            True,
            "contract_scoped_isolated",
            error_codes=error_codes,
            error_files=error_files,
            broken_syms=broken_syms,
            matched_syms=matched_contract,
            is_ext_pub=True,
            loc_ok=True,
            causal_ok=True,
            scope="requested_public",
        )
    return _result(
        False,
        "unrequested_breaking_change",
        error_codes=error_codes,
        error_files=error_files,
        broken_syms=broken_syms,
        matched_syms=matched_diff,
        is_ext_pub=True,
        loc_ok=True,
        causal_ok=True,
    )


def _contract_allows_untouched_inline_test_break(
    diag_text_or_msgs: str,
    contract: dict[str, Any] | None = None,
    issue_text: str = "",
    *,
    root: Path | None = None,
    originals: dict[Path, Any] | None = None,
    compat_mode: str = "contract_scoped",
    ckg: Any = None,
) -> bool:
    """Evaluate contract-scoped permission for untouched-test adaptation errors."""
    mode = str(compat_mode or "contract_scoped").strip().lower()
    if mode == "strict":
        return False
    if root is not None:
        proof = evaluate_untouched_test_isolation_proof(
            root,
            diag_text_or_msgs,
            originals or {},
            contract=contract,
            issue_text=issue_text,
            compat_mode=mode,
            ckg=ckg,
        )
        return bool(proof.get("allowed"))
    broken = _extract_broken_symbols([diag_text_or_msgs or ""])
    req = _extract_contract_requested_symbols(contract, issue_text)
    breaking_req = bool(
        _BREAKING_CONTRACT_SIGNAL_RE.search(issue_text or "")
        and not _NON_BREAKING_GUARD_RE.search(issue_text or "")
    )
    return bool(breaking_req and (broken & req))


def _compile_errors_only_in_untouched_inline_tests(
    root: Path,
    compiler_out: str,
    originals: dict,
    contract: dict[str, Any] | None = None,
    issue_text: str = "",
    compat_mode: str = "contract_scoped",
    ckg: Any = None,
) -> bool:
    """Return True when every compiler error satisfies contract-scoped isolation inside untouched tests."""
    proof = evaluate_untouched_test_isolation_proof(
        root,
        compiler_out,
        originals,
        contract=contract,
        issue_text=issue_text,
        compat_mode=compat_mode,
        ckg=ckg,
    )
    return bool(proof.get("allowed"))


def diag_is_impl_trait_mismatch(err: dict[str, Any]) -> bool:
    """Return True when a rustc error diagnostic or its child notes indicate a trait/impl signature mismatch."""
    texts = [str(err.get("message") or "")]
    for ch in (err.get("children") or ()):
        if isinstance(ch, dict) and ch.get("message"):
            texts.append(str(ch["message"]))
    return any(_TRAIT_MISMATCH_RE.search(txt) for txt in texts)
