"""Rust delimiter balance, unclosed comment/string detection, and E0753 pre-write validation."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location(
        "_dsh_impr_loader", Path(__file__).resolve().parents[2] / "_loader.py"
    )
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_RAW_STRING_OPEN_RE = re.compile(r'(?:br|cr|r)(#*)"')
_CHAR_LITERAL_RE = re.compile(r"'(?:\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\r\n])'")
_SUBSTANTIVE_CODE_RE = re.compile(r"[A-Za-z_]\w*|[{}();=<>+\-*/&|!?]")
_NEW_RUST_DECL_RE = re.compile(r"\b(?:fn|struct|enum|trait|impl|mod|use|const|static|type)\b")
_DELIM_PAIRS = {"}": "{", ")": "(", "]": "["}


def _mask_rust_noncode(source: str) -> str:
    """Mask comments and string/character literals while preserving line offsets."""
    try:
        sym_mod = _loader.load_locate_module("rust_symbols.py")
        return sym_mod._mask_noncode(source)
    except Exception:
        return source


def _rust_has_substantive_code(content: str) -> bool:
    """Return whether Rust text contains code beyond comments and attributes."""
    if not isinstance(content, str) or not content.strip():
        return False
    masked = _mask_rust_noncode(content)
    for line in masked.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if _SUBSTANTIVE_CODE_RE.search(stripped):
            return True
    return False


def _format_line_window(text: str, center_line: int, radius: int = 3) -> str:
    lines = text.splitlines()
    if not lines:
        return "(empty)"
    start = max(1, center_line - radius)
    end = min(len(lines), center_line + radius)
    return "\n".join(
        f"{'>' if ln == center_line else ' '} {ln}: {lines[ln - 1]}"
        for ln in range(start, end + 1)
    )


def _find_unclosed_noncode(source: str, inner_doc_lines: set[int] | None = None) -> tuple[str, int] | None:
    """Return (description, 1-based line) if a comment or string/raw-string literal is unclosed at EOF."""
    n, i = len(source), 0
    while i < n:
        if source.startswith("//", i):
            if inner_doc_lines is not None and source.startswith("//!", i):
                inner_doc_lines.add(source.count("\n", 0, i) + 1)
            end = source.find("\n", i)
            i = n if end < 0 else end + 1
        elif source.startswith("/*", i):
            start_line = source.count("\n", 0, i) + 1
            i += 2
            depth = 1
            while i < n and depth:
                if source.startswith("/*", i):
                    depth += 1
                    i += 2
                elif source.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            if depth > 0:
                return ("unclosed block comment '/*'", start_line)
        else:
            raw = (
                _RAW_STRING_OPEN_RE.match(source[i : i + 260])
                if source[i] in "bcr" and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_"))
                else None
            )
            if raw:
                start_line = source.count("\n", 0, i) + 1
                closing = '"' + raw.group(1)
                end = source.find(closing, i + raw.end())
                if end < 0:
                    return (f"unclosed raw string literal '{raw.group(0)}'", start_line)
                i = end + len(closing)
            elif source[i] == '"':
                start_line = source.count("\n", 0, i) + 1
                i += 1
                closed = False
                while i < n:
                    if source[i] == "\\":
                        i += 2
                    elif source[i] == '"':
                        i += 1
                        closed = True
                        break
                    else:
                        i += 1
                if not closed:
                    return ("unclosed string literal '\"'", start_line)
            elif source[i] == "'":
                char = _CHAR_LITERAL_RE.match(source[i : i + 32])
                i += char.end() if char else 1
            else:
                i += 1
    return None


def _syntax_rejection_error(
    path_str: str,
    line: int,
    reason: str,
    content: str,
    original_content: str | None,
) -> ValueError:
    parts = [
        f"Syntax guardrail error in {path_str}:{line}: {reason}.",
        f"Proposed code around line {line}:\n{_format_line_window(content, line)}",
    ]
    if original_content is not None and original_content != content:
        parts.append(f"Original code around line {line}:\n{_format_line_window(original_content, line)}")
    parts.append("Your changes have NOT been applied. Fix the edit and try again.")
    return ValueError("\n".join(parts))


def _check_delimiter_balance(
    path_str: str,
    content: str,
    masked: str,
    original_content: str | None,
) -> None:
    stack: list[tuple[str, int, int]] = []
    for offset, ch in enumerate(masked):
        if ch in "{([":
            line = content.count("\n", 0, offset) + 1
            stack.append((ch, line, offset))
        elif ch in "})]":
            line = content.count("\n", 0, offset) + 1
            if not stack:
                raise _syntax_rejection_error(
                    path_str,
                    line,
                    f"unexpected closing delimiter '{ch}' with no matching opening delimiter",
                    content,
                    original_content,
                )
            top, top_line, _ = stack.pop()
            if top != _DELIM_PAIRS[ch]:
                raise _syntax_rejection_error(
                    path_str,
                    line,
                    f"mismatched delimiter '{ch}', expected closing for '{top}' from line {top_line}",
                    content,
                    original_content,
                )
    if stack:
        top, top_line, _ = stack[-1]
        raise _syntax_rejection_error(
            path_str,
            top_line,
            f"unclosed opening delimiter '{top}' (reaches end of file without matching closing bracket)",
            content,
            original_content,
        )


def _check_inner_attributes(
    path_str: str,
    content: str,
    masked: str,
    inner_doc_lines: set[int],
    original_content: str | None,
) -> None:
    lines = content.splitlines()
    masked_lines = masked.splitlines()
    scope_first_item: list[int | None] = [None]
    attr_depth = 0
    for lineno, raw_line in enumerate(lines, 1):
        code_line = masked_lines[lineno - 1] if lineno - 1 < len(masked_lines) else ""
        ms = code_line.strip()
        if attr_depth > 0:
            attr_depth = max(0, attr_depth + ms.count("[") - ms.count("]"))
        elif ms.startswith("#!["):
            if scope_first_item[-1] is not None:
                raise _syntax_rejection_error(
                    path_str,
                    lineno,
                    f"inner attribute ('{ms[:25]}') found after code declarations at line {scope_first_item[-1]} (Rust compiler error E0753); inner attributes/docs must be at the top of the file/module",
                    content,
                    original_content,
                )
            attr_depth = max(0, ms.count("[") - ms.count("]"))
        elif ms.startswith("#["):
            attr_depth = max(0, ms.count("[") - ms.count("]"))
        elif ms:
            for ch in code_line:
                if ch == "{":
                    scope_first_item.append(None)
                elif ch == "}":
                    if len(scope_first_item) > 1:
                        scope_first_item.pop()
                elif not ch.isspace() and scope_first_item[-1] is None:
                    scope_first_item[-1] = lineno
        if lineno in inner_doc_lines and scope_first_item[-1] is not None:
            s = raw_line.strip()
            raise _syntax_rejection_error(
                path_str,
                lineno,
                f"inner attribute or doc comment ('{s[:25]}') found after code declarations at line {scope_first_item[-1]} (Rust compiler error E0753); inner attributes/docs must be at the top of the file/module",
                content,
                original_content,
            )


def _collect_ast_error_entries(source_text: str) -> list[tuple[int, str]]:
    """Return `(1-based_line, normalized_line_text)` for tree-sitter ERROR/MISSING nodes."""
    ast_parser = _loader.load_locate_module("ckg/ast_parser.py")
    tree = ast_parser._get_parser().parse(source_text.encode("utf-8", errors="replace"))
    root = tree.root_node
    if not root.has_error:
        return []
    src_lines = source_text.splitlines()
    entries: list[tuple[int, str]] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            ln = node.start_point.row + 1
            ln_txt = src_lines[ln - 1].strip() if 1 <= ln <= len(src_lines) else ""
            entries.append((ln, ln_txt))
            continue
        if node.has_error and node.children:
            stack.extend(reversed(node.children))
    entries.sort(key=lambda item: item[0])
    return entries


def _collect_ast_error_lines(source_text: str) -> list[int]:
    """Return 1-based line numbers of tree-sitter ERROR/MISSING nodes in Rust source."""
    seen: list[int] = []
    for ln, _ in _collect_ast_error_entries(source_text):
        if ln not in seen:
            seen.append(ln)
    return seen


def _check_tree_sitter_syntax(path_str: str, content: str, original_content: str | None) -> None:
    """Reject edits that introduce new Rust AST syntax errors compared to the baseline file."""
    if "\n" not in content.strip() and not _NEW_RUST_DECL_RE.search(content):
        return
    new_entries = _collect_ast_error_entries(content)
    if not new_entries:
        return
    if original_content is not None:
        from collections import Counter

        old_entries = _collect_ast_error_entries(original_content)
        if old_entries:
            remaining = Counter(txt for _, txt in old_entries)
            introduced = []
            for ln, txt in new_entries:
                if remaining[txt] > 0:
                    remaining[txt] -= 1
                else:
                    introduced.append(ln)
            if not introduced and len(new_entries) <= len(old_entries):
                return
            err_line = introduced[0] if introduced else new_entries[0][0]
        else:
            err_line = new_entries[0][0]
    else:
        err_line = new_entries[0][0]
    raise _syntax_rejection_error(
        path_str,
        err_line,
        "Rust AST syntax error introduced (unparseable construct)",
        content,
        original_content,
    )


def _check_rust_syntax(path_str: str, content: str, original_content: str | None = None) -> None:
    """Validate delimiter balance, unclosed comments/strings, E0753, and AST syntax before writing .rs files."""
    if not path_str.endswith(".rs") or not content.strip():
        return
    inner_doc_lines: set[int] = set()
    unclosed = _find_unclosed_noncode(content, inner_doc_lines=inner_doc_lines)
    if unclosed is not None:
        desc, err_line = unclosed
        raise _syntax_rejection_error(
            path_str, err_line, f"{desc} reaches end of file", content, original_content,
        )

    masked = _mask_rust_noncode(content)
    _check_delimiter_balance(path_str, content, masked, original_content)
    _check_inner_attributes(path_str, content, masked, inner_doc_lines, original_content)
    _check_tree_sitter_syntax(path_str, content, original_content)
