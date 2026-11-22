"""Shared test-file, generated-file, and inline-test constraints for repair agents."""

from __future__ import annotations

import difflib
import os
import re
from pathlib import Path

_TEST_DIRS = frozenset({"tests", "test", "test_data", "benches"})
_TEST_EXACT_NAMES = frozenset({"test.rs", "tests.rs"})
_GENERATED_EXACT_NAMES = frozenset({"cargo.lock"})
_GENERATED_SUFFIXES = (".rs.bk", ".snap", ".snap.new")


def normalize_repo_rel_path(path: str) -> str:
    """Normalize a repository-relative path to clean POSIX form."""
    if not isinstance(path, str):
        return ""
    norm = path.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def is_test_file_path(path: str) -> bool:
    """Return True if a repository-relative path targets test/bench files or directories."""
    norm = normalize_repo_rel_path(path)
    if not norm:
        return False
    parts = [part.lower() for part in norm.split("/") if part]
    if not parts:
        return False
    if any(part in _TEST_DIRS for part in parts[:-1]):
        return True
    if len(parts) == 1 and parts[0] in _TEST_DIRS:
        return True
    filename = parts[-1]
    if filename in _TEST_EXACT_NAMES:
        return True
    if filename.endswith(".rs") and (
        filename.startswith("test_")
        or filename.endswith("_test.rs")
        or filename.endswith("_tests.rs")
    ):
        return True
    return False


def is_generated_file_path(path: str) -> bool:
    """Return True if a repository-relative path targets lock, build, or snapshot-generated files."""
    norm = normalize_repo_rel_path(path)
    if not norm:
        return False
    parts = [part.lower() for part in norm.split("/") if part]
    if not parts:
        return False
    filename = parts[-1]
    if filename in _GENERATED_EXACT_NAMES:
        return True
    if filename.endswith(_GENERATED_SUFFIXES):
        return True
    if ".cargo" in parts:
        return True
    if len(parts) == 1 and parts[0] == "target":
        return True
    for idx, part in enumerate(parts[:-1]):
        if part == "target" and "src" not in parts[:idx]:
            return True
    return False


def is_prohibited_path(path: str) -> bool:
    """Return True if modifying, creating, or deleting this path is prohibited."""
    return is_test_file_path(path) or is_generated_file_path(path)


def prohibited_write_reason(path: str, *, allow_regression_hint: bool = False) -> str | None:
    """Return an error reason when writing/editing/deleting `path` is prohibited, else None."""
    norm = normalize_repo_rel_path(path)
    if is_test_file_path(norm):
        msg = (
            f"Modifying, deleting, or creating test/bench file '{norm}' is prohibited "
            "to avoid benchmark evaluation conflicts."
        )
        if allow_regression_hint:
            msg += (
                " Use write_regression_test to create temporary tests at "
                "tests/test_regression_<name>.rs (or target_src='src/...'), "
                "or modify production code in src/."
            )
        else:
            msg += " Only modify production source files."
        return msg
    if is_generated_file_path(norm):
        if Path(norm).name.lower() == "cargo.lock":
            return "Modifying Cargo.lock is prohibited to preserve offline dependency resolution."
        return (
            f"Modifying, deleting, or creating generated/build artifact '{norm}' is prohibited. "
            "Only modify production source files."
        )
    return None


def strip_in_module_tests(text: str) -> str:
    """Strip temporary in-module regression test blocks from Rust source code."""
    pattern = r"(?ms)\r?\n// __TEST_REGRESSION_START: [^\n]+\r?\n.*?// __TEST_REGRESSION_END: [^\n]+(?:\r?\n)?"
    return re.sub(pattern, "", text)


def inline_test_line_ranges(orig_code: str) -> list[tuple[int, int]]:
    """Return 1-based (start, end) line ranges of #[cfg(test)] or mod tests blocks in orig_code."""
    lines = orig_code.splitlines()
    ranges: list[tuple[int, int]] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        is_cfg_test = stripped.startswith("#[cfg(test)]")
        is_mod_tests = bool(re.match(r"^(?:pub(?:\([^)]*\))?\s+)?mod\s+(?:tests?|[a-z0-9_]*_tests)\b", stripped))
        if is_cfg_test or is_mod_tests:
            start_ln = i + 1
            depth = 0
            opened = False
            j = i
            while j < n:
                ln_txt = lines[j]
                if "{" in ln_txt:
                    depth += ln_txt.count("{")
                    opened = True
                if "}" in ln_txt:
                    depth -= ln_txt.count("}")
                if opened and depth <= 0:
                    ranges.append((start_ln, j + 1))
                    i = j
                    break
                if not opened and ";" in ln_txt and j > i:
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


def _is_non_test_rs_path(path_str: str) -> bool:
    norm = normalize_repo_rel_path(path_str).lower()
    if not norm.endswith(".rs"):
        return False
    if norm.startswith("examples/") or "/examples/" in norm:
        return False
    return not is_prohibited_path(norm)


def inline_test_edit_error(
    orig_code: str,
    updated_code: str | None,
    path_str: str,
    *,
    regression_hint: bool = False,
) -> str:
    """Return a non-empty error message if an edit touches a pre-existing inline #[cfg(test)]/mod tests region."""
    if not _is_non_test_rs_path(path_str):
        return ""
    ranges = inline_test_line_ranges(orig_code)
    if not ranges:
        return ""
    clean_updated = "" if updated_code is None else strip_in_module_tests(updated_code)
    touched: list[tuple[str, int]] = []
    matcher = difflib.SequenceMatcher(None, orig_code.splitlines(), clean_updated.splitlines(), autojunk=False)
    for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            touched.append(("gap", i1))
        else:
            for ln in range(i1 + 1, i2 + 1):
                touched.append(("line", ln))
    if touched and touched_line_hits_inline_tests(tuple(touched), ranges):
        span_str = ", ".join(f"{s}-{e}" for s, e in ranges[:3])
        tail = (
            "Leave existing inline tests untouched and put regression tests in write_regression_test."
            if regression_hint
            else "Leave existing inline #[cfg(test)]/mod tests blocks untouched."
        )
        return (
            f"[Inline-Test Isolation Warning in {path_str}]: modifying pre-existing "
            f"#[cfg(test)]/mod tests lines ({span_str}) is prohibited. {tail}"
        )
    return ""


def capture_file_entry(fpath: Path) -> tuple[bytes, int, int] | None:
    """Capture a file's raw bytes, mode, and mtime_ns (or None if missing)."""
    if not fpath.is_file():
        return None
    st = fpath.stat()
    return (fpath.read_bytes(), st.st_mode, st.st_mtime_ns)


def restore_file_entry(fpath: Path, data, preserve_mtime: bool = False) -> None:
    """Restore or delete `fpath` from a captured entry (supports 2-tuple or 3-tuple)."""
    if data is None:
        if fpath.is_file() or fpath.is_symlink():
            fpath.unlink()
        return
    raw_bytes = data[0]
    mode = data[1]
    mtime_ns = data[2] if (preserve_mtime and len(data) > 2) else None
    fpath.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(raw_bytes, str):
        fpath.write_text(raw_bytes, encoding="utf-8")
    else:
        fpath.write_bytes(raw_bytes)
    fpath.chmod(mode)
    if mtime_ns is not None:
        try:
            st = fpath.stat()
            os.utime(fpath, ns=(st.st_atime_ns, mtime_ns))
        except OSError:
            pass


def detect_inline_test_patch_conflicts(patch_text: str, read_original_bytes) -> list[str]:
    """Flag hunks in production .rs files that overlap pre-existing inline #[cfg(test)]/mod tests regions."""
    if not patch_text:
        return []
    findings: list[str] = []
    current = ""
    old_path = ""
    old_line = 0
    touched: list[tuple[str, int]] = []
    has_change = False

    def _flush():
        if not current or not has_change or not touched or not _is_non_test_rs_path(current):
            return
        orig_bytes = read_original_bytes(Path(current))
        if not orig_bytes:
            return
        ranges = inline_test_line_ranges(orig_bytes.decode("utf-8", errors="replace"))
        if ranges and touched_line_hits_inline_tests(tuple(touched), ranges):
            tag = f"{current}: hunk overlaps a pre-existing inline #[cfg(test)]/mod tests region"
            if tag not in findings:
                findings.append(tag)

    for line in patch_text.splitlines():
        if line.startswith("--- "):
            old_path = line[4:].split("\t", 1)[0].strip()
        elif line.startswith("+++ "):
            _flush()
            touched = []
            has_change = False
            new_path = line[4:].split("\t", 1)[0].strip()
            raw = new_path if new_path != "/dev/null" else old_path
            if raw.startswith(("a/", "b/")):
                raw = raw[2:]
            current = raw
        elif line.startswith("@@ "):
            _flush()
            touched = []
            has_change = False
            m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+", line)
            old_line = int(m.group(1)) if m else 0
        elif line.startswith("-") and not line.startswith("---"):
            has_change = True
            touched.append(("line", old_line))
            old_line += 1
        elif line.startswith("+") and not line.startswith("+++"):
            has_change = True
            gap = old_line - 1
            if ("gap", gap) not in touched:
                touched.append(("gap", gap))
        elif line.startswith(" "):
            old_line += 1
    _flush()
    return findings[:6]
