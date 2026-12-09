"""Pure text replacement, diff line computation, and snippet formatting helpers."""

from __future__ import annotations

import difflib


def _contains_compression_placeholder(text: str) -> bool:
    if not isinstance(text, str):
        return False
    return (
        "[earlier write omitted" in text
        or "[earlier read of '" in text
        or "... [omitted " in text
        or "... [earlier thought omitted" in text
        or "after API gateway safety filter]" in text
        or ("[earlier " in text and " elided (" in text)
        or ("... [truncated " in text and " chars] ..." in text)
    )


def _format_edit_snippet(content: str, line_ranges: list[tuple[int, int]], context: int = 6) -> str:
    lines = content.splitlines()
    if not lines or not line_ranges:
        return ""
    total = len(lines)
    windows: list[list[int]] = []
    for start, end in sorted(line_ranges):
        w_start = max(1, start - context)
        w_end = min(total, max(start, end) + context)
        if windows and w_start <= windows[-1][1] + 1:
            windows[-1][1] = max(windows[-1][1], w_end)
        else:
            windows.append([w_start, w_end])
    blocks = [
        "\n".join(f"{lineno}: {lines[lineno - 1]}" for lineno in range(w_start, w_end + 1))
        for w_start, w_end in windows
    ]
    return "\n--\n".join(blocks)


def _changed_line_numbers(old_text: str, new_text: str) -> list[int]:
    """Return 1-based line numbers in new_text that differ from old_text."""
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    changed: list[int] = []
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        changed.extend(range(j1 + 1, j2 + 1))
    return changed


def _slice_line_bounds(
    content: str,
    lines: list[str],
    start_line: int | None,
    end_line: int | None,
) -> tuple[str, str, str, int, int, int]:
    total_lines = len(lines)
    if start_line is not None or end_line is not None:
        s_line = 1 if start_line is None else max(1, start_line)
        e_line = total_lines if end_line is None else min(total_lines, max(s_line, end_line))
        if s_line > total_lines:
            raise ValueError(f"start_line ({s_line}) exceeds line count ({total_lines})")
        prefix = "".join(lines[: s_line - 1])
        target_region = "".join(lines[s_line - 1 : e_line])
        suffix = "".join(lines[e_line:])
        return prefix, target_region, suffix, s_line - 1, s_line, e_line
    return "", content, "", 0, 1, total_lines


def _apply_one_replacement(
    content: str,
    old_text: str,
    new_text: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> tuple[str, tuple[int, int]]:
    if not isinstance(old_text, str) or not old_text:
        raise ValueError("old_text must not be empty")
    if not isinstance(new_text, str):
        raise ValueError("new_text must be a string")

    lines = content.splitlines(keepends=True)
    prefix, target_region, suffix, line_offset, s_line, e_line = _slice_line_bounds(
        content, lines, start_line, end_line
    )

    actual_old = old_text
    actual_new = new_text
    position = target_region.find(actual_old)
    if position < 0 and "\r\n" in target_region and "\r\n" not in old_text and "\n" in old_text:
        crlf_old = old_text.replace("\n", "\r\n")
        if target_region.find(crlf_old) >= 0:
            actual_old = crlf_old
            actual_new = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
            position = target_region.find(actual_old)

    if position >= 0:
        if target_region.find(actual_old, position + 1) >= 0:
            match_lines = []
            pos = position
            while pos >= 0 and len(match_lines) < 5:
                match_lines.append(line_offset + target_region.count("\n", 0, pos) + 1)
                pos = target_region.find(actual_old, pos + 1)
            locs = ", ".join(str(ln) for ln in match_lines)
            raise ValueError(
                f"old_text matches more than once (starting at line(s): {locs}); "
                "provide more context or start_line/end_line"
            )
        start_line_out = line_offset + target_region.count("\n", 0, position) + 1
        end_line_out = start_line_out + actual_new.count("\n")
        updated_region = target_region[:position] + actual_new + target_region[position + len(actual_old) :]
        return prefix + updated_region + suffix, (start_line_out, end_line_out)

    target_lines = target_region.splitlines(keepends=True)
    old_lines = old_text.splitlines()
    if old_lines and len(target_lines) >= len(old_lines):
        stripped_old = [l.strip() for l in old_lines if l.strip()]
        matches = []
        for i in range(len(target_lines) - len(old_lines) + 1):
            window = target_lines[i : i + len(old_lines)]
            stripped_win = [l.strip() for l in window if l.strip()]
            if stripped_win == stripped_old:
                matches.append(i)
        if len(matches) > 1:
            locs = ", ".join(str(line_offset + idx + 1) for idx in matches[:5])
            raise ValueError(
                f"old_text matches more than once (whitespace-fuzzy match at line(s): {locs}); "
                "provide more context or start_line/end_line"
            )
        if len(matches) == 1:
            idx = matches[0]
            matched_slice = target_lines[idx : idx + len(old_lines)]
            first_matched_indent = matched_slice[0][: len(matched_slice[0]) - len(matched_slice[0].lstrip(" \t"))]
            first_old_indent = old_lines[0][: len(old_lines[0]) - len(old_lines[0].lstrip(" \t"))]
            newline_char = "\r\n" if any("\r\n" in l for l in matched_slice) else "\n"
            replacement_lines = []
            for nl in new_text.splitlines():
                if nl.startswith(first_old_indent):
                    replacement_lines.append(first_matched_indent + nl[len(first_old_indent) :] + newline_char)
                else:
                    replacement_lines.append(first_matched_indent + nl.lstrip(" \t") + newline_char)
            start_line_out = line_offset + idx + 1
            end_line_out = start_line_out + len(replacement_lines) - 1
            new_target_lines = target_lines[:idx] + replacement_lines + target_lines[idx + len(old_lines) :]
            return prefix + "".join(new_target_lines) + suffix, (start_line_out, max(start_line_out, end_line_out))

    extra_hint = ""
    if start_line is not None or end_line is not None:
        formatted = "\n".join(f"{s_line + idx}: {l.rstrip()}" for idx, l in enumerate(lines[s_line - 1 : e_line]))
        extra_hint = f"\n[Region hint: lines {s_line}-{e_line} currently contain:\n{formatted}]"
    else:
        first_line = next((l.strip() for l in old_lines if l.strip()), "")
        if first_line:
            near_matches = [idx + 1 for idx, l in enumerate(target_lines) if first_line in l]
            if near_matches:
                locs = ", ".join(str(m) for m in near_matches[:4])
                extra_hint = (
                    f"\n[Region hint: the first line of old_text ('{first_line[:40]}...') was found near line(s): {locs}. "
                    "Use read_file(..., start_line=..., end_line=...) to verify exact line contents]"
                )
    raise ValueError(f"old_text was not found.{extra_hint}")
