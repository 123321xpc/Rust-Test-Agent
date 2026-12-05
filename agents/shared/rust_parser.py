"""Zero-dependency Rust structural parser and skeleton compressor shared by baselines."""

from __future__ import annotations

import bisect
import os
import re
from dataclasses import dataclass, field
from pathlib import Path


class RustToken:
    __slots__ = ("kind", "text", "start", "end", "line")

    def __init__(self, kind: str, text: str, start: int, end: int, line: int):
        self.kind = kind
        self.text = text
        self.start = start
        self.end = end
        self.line = line


def _compute_line_starts(source: str) -> list[int]:
    starts = [0]
    idx = 0
    while True:
        pos = source.find("\n", idx)
        if pos < 0:
            break
        starts.append(pos + 1)
        idx = pos + 1
    return starts


def _offset_to_line(line_starts: list[int], offset: int) -> int:
    return bisect.bisect_right(line_starts, offset)


def tokenize_rust(source: str) -> list[RustToken]:
    """Tokenize Rust source while skipping comments and tracking byte offsets & 1-based lines."""
    tokens: list[RustToken] = []
    n = len(source)
    i = 0
    line_starts = _compute_line_starts(source)

    while i < n:
        ch = source[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            end = source.find("\n", i + 2)
            i = n if end < 0 else end + 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            i += 2
            depth = 1
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        if ch in "bcr":
            raw_m = re.match(r'(?:br|cr|r)(#*)"', source[i : i + 64])
            if raw_m and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_")):
                hashes = raw_m.group(1)
                close_seq = '"' + hashes
                start = i
                content_start = i + raw_m.end()
                close_idx = source.find(close_seq, content_start)
                end = n if close_idx < 0 else close_idx + len(close_seq)
                tokens.append(RustToken("STRING", source[start:end], start, end, _offset_to_line(line_starts, start)))
                i = end
                continue
            if ch in ("b", "c") and i + 1 < n and source[i + 1] == '"':
                start = i
                i += 2
                while i < n:
                    if source[i] == "\\":
                        i += 2
                    elif source[i] == '"':
                        i += 1
                        break
                    else:
                        i += 1
                end = min(i, n)
                tokens.append(RustToken("STRING", source[start:end], start, end, _offset_to_line(line_starts, start)))
                continue
        if ch == '"':
            start = i
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                elif source[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            end = min(i, n)
            tokens.append(RustToken("STRING", source[start:end], start, end, _offset_to_line(line_starts, start)))
            continue
        if ch == "b" and i + 1 < n and source[i + 1] == "'":
            char_m = re.match(r"b'(?:\\(?:x[0-9a-fA-F]{2}|.)|[^'\\\r\n])'", source[i : i + 16])
            if char_m:
                start = i
                end = i + char_m.end()
                tokens.append(RustToken("CHAR", source[start:end], start, end, _offset_to_line(line_starts, start)))
                i = end
                continue
        if ch == "'":
            char_m = re.match(r"'(?:\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\r\n])'", source[i : i + 32])
            if char_m:
                start = i
                end = i + char_m.end()
                tokens.append(RustToken("CHAR", source[start:end], start, end, _offset_to_line(line_starts, start)))
                i = end
                continue
            life_m = re.match(r"'[A-Za-z_]\w*", source[i : i + 128])
            if life_m:
                start = i
                end = i + life_m.end()
                tokens.append(RustToken("LIFETIME", source[start:end], start, end, _offset_to_line(line_starts, start)))
                i = end
                continue
            tokens.append(RustToken("PUNCT", "'", i, i + 1, _offset_to_line(line_starts, i)))
            i += 1
            continue
        if ch == "r" and i + 2 < n and source[i + 1] == "#" and (source[i + 2].isalpha() or source[i + 2] == "_"):
            ident_m = re.match(r"r#[A-Za-z_]\w*", source[i : i + 256])
            if ident_m:
                start = i
                end = i + ident_m.end()
                tokens.append(RustToken("IDENT", source[start:end], start, end, _offset_to_line(line_starts, start)))
                i = end
                continue
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
            tokens.append(RustToken("IDENT", source[start:i], start, i, _offset_to_line(line_starts, start)))
            continue
        if ch.isdigit():
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] in "_."):
                if source[i] == "." and i + 1 < n and not source[i + 1].isdigit():
                    break
                i += 1
            tokens.append(RustToken("NUMBER", source[start:i], start, i, _offset_to_line(line_starts, start)))
            continue
        two = source[i : i + 2]
        if two in ("::", "->", "=>", "..", "==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "*=", "/="):
            tokens.append(RustToken("OP", two, i, i + 2, _offset_to_line(line_starts, i)))
            i += 2
            continue
        if ch == "#":
            tokens.append(RustToken("ATTR_HASH", "#", i, i + 1, _offset_to_line(line_starts, i)))
            i += 1
            continue
        if ch in "{}()[];,:<>.*&!?+-=/%|@^~":
            kind = "PUNCT" if ch in "{}()[];,:.<>" else "OP"
            tokens.append(RustToken(kind, ch, i, i + 1, _offset_to_line(line_starts, i)))
            i += 1
            continue
        i += 1

    return tokens


@dataclass
class RustItem:
    kind: str  # struct, enum, trait, mod, impl, fn, macro, type, const, static
    name: str
    start_line: int
    end_line: int
    body_start_off: int | None = None
    body_end_off: int | None = None
    parent_type: str | None = None
    trait_name: str | None = None
    methods: list["RustItem"] = field(default_factory=list)


def _find_matching(tokens: list[RustToken], open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(tokens)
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
    i = open_idx
    n = len(tokens)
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


def _parse_impl_header(tokens: list[RustToken]) -> tuple[str | None, str]:
    """Return (trait_name, self_type_name) from tokens between `impl` and `{`."""
    idx = 0
    n = len(tokens)
    if idx < n and tokens[idx].text == "<":
        idx = _find_matching_angles(tokens, idx) + 1
    # Check for top-level `for` (not inside angle brackets/parens)
    depth = 0
    for_pos = -1
    for i in range(idx, n):
        t = tokens[i].text
        if t in ("<", "(", "["):
            depth += 1
        elif t in (">", ")", "]"):
            depth = max(0, depth - 1)
        elif depth == 0 and t == "for":
            for_pos = i
            break
        elif depth == 0 and t == "where":
            break

    def _extract_type_name(slice_toks: list[RustToken]) -> str:
        # Take the last path identifier before `<` / `where` / end
        last_ident = ""
        d = 0
        for tok in slice_toks:
            if tok.text in ("<", "(", "["):
                d += 1
            elif tok.text in (">", ")", "]"):
                d = max(0, d - 1)
            elif d == 0:
                if tok.text == "where":
                    break
                if tok.kind == "IDENT" and tok.text not in ("dyn", "mut", "const"):
                    last_ident = tok.text
        return last_ident

    if for_pos >= 0:
        trait_name = _extract_type_name(tokens[idx:for_pos]) or None
        self_type = _extract_type_name(tokens[for_pos + 1 :])
        return trait_name, self_type or (trait_name or "impl")
    return None, _extract_type_name(tokens[idx:]) or "impl"


def _is_cfg_test_attr(tokens: list[RustToken], hash_idx: int) -> tuple[bool, int]:
    """If tokens[hash_idx:] starts an attribute `#[...]` or `#![...]`, return (is_cfg_test, end_idx)."""
    n = len(tokens)
    i = hash_idx + 1
    if i < n and tokens[i].text == "!":
        i += 1
    if i >= n or tokens[i].text != "[":
        return False, hash_idx
    close_i = _find_matching(tokens, i, "[", "]")
    inner = [t.text for t in tokens[i + 1 : close_i]]
    is_test = len(inner) >= 4 and inner[0] == "cfg" and inner[1] == "(" and "test" in inner
    return is_test, close_i


def parse_rust_items(source: str) -> list[RustItem]:
    """Parse top-level Rust items and methods inside impl/trait blocks (excluding #[cfg(test)] blocks)."""
    tokens = tokenize_rust(source)
    n = len(tokens)
    if not n:
        return []
    line_starts = _compute_line_starts(source)

    def _end_line(tok_idx: int) -> int:
        return _offset_to_line(line_starts, max(0, tokens[tok_idx].end - 1))

    def _scan_block(start_i: int, end_i: int, parent_type: str | None = None) -> list[RustItem]:
        items: list[RustItem] = []
        i = start_i
        pending_cfg_test = False
        while i < end_i:
            tok = tokens[i]
            if tok.text == "#":
                is_cfg_test, attr_end = _is_cfg_test_attr(tokens, i)
                if is_cfg_test:
                    pending_cfg_test = True
                i = attr_end + 1
                continue
            if tok.text in ("pub", "unsafe", "async", "const", "extern", "default"):
                # Skip visibility `(crate)` or ABI `"C"`
                i += 1
                if tok.text == "pub" and i < end_i and tokens[i].text == "(":
                    i = _find_matching(tokens, i, "(", ")") + 1
                elif tok.text == "extern" and i < end_i and tokens[i].kind == "STRING":
                    i += 1
                continue
            if tok.text == "const" and i + 1 < end_i and tokens[i + 1].text == "fn":
                i += 1
                continue

            if tok.text == "fn" and i + 1 < end_i and tokens[i + 1].kind == "IDENT":
                name = tokens[i + 1].text
                start_ln = tok.line
                j = i + 2
                paren_depth = 0
                while j < end_i:
                    t = tokens[j].text
                    if t in ("(", "["):
                        paren_depth += 1
                    elif t in (")", "]"):
                        paren_depth = max(0, paren_depth - 1)
                    elif paren_depth == 0 and t in ("{", ";"):
                        break
                    j += 1
                if j < end_i and tokens[j].text == "{":
                    close_j = _find_matching(tokens, j, "{", "}")
                    if not pending_cfg_test:
                        items.append(
                            RustItem(
                                kind="fn",
                                name=name,
                                start_line=start_ln,
                                end_line=_end_line(close_j),
                                body_start_off=tokens[j].start,
                                body_end_off=tokens[close_j].end,
                                parent_type=parent_type,
                            )
                        )
                    i = close_j + 1
                elif j < end_i and tokens[j].text == ";":
                    if not pending_cfg_test:
                        items.append(RustItem(kind="fn", name=name, start_line=start_ln, end_line=_end_line(j), parent_type=parent_type))
                    i = j + 1
                else:
                    i = j + 1
                pending_cfg_test = False
                continue

            if tok.text in ("struct", "enum", "trait", "union", "mod") and i + 1 < end_i and tokens[i + 1].kind == "IDENT":
                kind = tok.text
                name = tokens[i + 1].text
                start_ln = tok.line
                j = i + 2
                while j < end_i and tokens[j].text not in ("{", ";"):
                    j += 1
                if j < end_i and tokens[j].text == "{":
                    close_j = _find_matching(tokens, j, "{", "}")
                    if not pending_cfg_test:
                        methods = _scan_block(j + 1, close_j, parent_type=name) if kind in ("trait", "mod") else []
                        items.append(
                            RustItem(
                                kind=kind,
                                name=name,
                                start_line=start_ln,
                                end_line=_end_line(close_j),
                                body_start_off=tokens[j].start,
                                body_end_off=tokens[close_j].end,
                                methods=methods,
                            )
                        )
                    i = close_j + 1
                elif j < end_i and tokens[j].text == ";":
                    if not pending_cfg_test:
                        items.append(RustItem(kind=kind, name=name, start_line=start_ln, end_line=_end_line(j)))
                    i = j + 1
                else:
                    i = j + 1
                pending_cfg_test = False
                continue

            if tok.text == "impl":
                start_ln = tok.line
                j = i + 1
                while j < end_i and tokens[j].text != "{":
                    if tokens[j].text == ";":
                        break
                    j += 1
                if j < end_i and tokens[j].text == "{":
                    close_j = _find_matching(tokens, j, "{", "}")
                    if not pending_cfg_test:
                        trait_name, self_type = _parse_impl_header(tokens[i + 1 : j])
                        methods = _scan_block(j + 1, close_j, parent_type=self_type)
                        items.append(
                            RustItem(
                                kind="impl",
                                name=self_type,
                                start_line=start_ln,
                                end_line=_end_line(close_j),
                                body_start_off=tokens[j].start,
                                body_end_off=tokens[close_j].end,
                                trait_name=trait_name,
                                methods=methods,
                            )
                        )
                    i = close_j + 1
                else:
                    i = j + 1
                pending_cfg_test = False
                continue

            if tok.text == "macro_rules" and i + 2 < end_i and tokens[i + 1].text == "!" and tokens[i + 2].kind == "IDENT":
                name = tokens[i + 2].text
                start_ln = tok.line
                j = i + 3
                if j < end_i and tokens[j].text in ("{", "(", "["):
                    close_ch = {"{": "}", "(": ")", "[": "]"}[tokens[j].text]
                    close_j = _find_matching(tokens, j, tokens[j].text, close_ch)
                    if not pending_cfg_test:
                        items.append(
                            RustItem(
                                kind="macro",
                                name=name,
                                start_line=start_ln,
                                end_line=_end_line(close_j),
                                body_start_off=tokens[j].start,
                                body_end_off=tokens[close_j].end,
                            )
                        )
                    i = close_j + 1
                else:
                    i += 1
                pending_cfg_test = False
                continue

            if tok.text in ("type", "const", "static") and i + 1 < end_i:
                j = i + 1
                if tok.text == "static" and j < end_i and tokens[j].text == "mut":
                    j += 1
                if j < end_i and tokens[j].kind == "IDENT":
                    name = tokens[j].text
                    start_ln = tok.line
                    k = j + 1
                    while k < end_i and tokens[k].text != ";":
                        if tokens[k].text == "{":
                            k = _find_matching(tokens, k, "{", "}")
                        k += 1
                    if not pending_cfg_test:
                        items.append(
                            RustItem(kind=tok.text, name=name, start_line=start_ln, end_line=_end_line(min(k, end_i - 1)))
                        )
                    i = k + 1
                    pending_cfg_test = False
                    continue

            # Skip nested braces/statements so unrelated blocks don't confuse top-level scanning.
            if tok.text == "{":
                i = _find_matching(tokens, i, "{", "}") + 1
            else:
                if tok.text == ";":
                    pending_cfg_test = False
                i += 1
        return items

    return _scan_block(0, n)


def compress_rust_skeleton(source: str) -> str:
    """Collapse Rust function/method bodies to `{ /* ... */ }` while preserving signatures and types."""
    items = parse_rust_items(source)
    spans: list[tuple[int, int]] = []

    def _collect(item_list: list[RustItem]):
        for item in item_list:
            if item.kind == "fn" and item.body_start_off is not None and item.body_end_off is not None:
                body = source[item.body_start_off : item.body_end_off]
                if body.count("\n") >= 2 or len(body) > 80:
                    spans.append((item.body_start_off, item.body_end_off))
            elif item.methods:
                _collect(item.methods)

    _collect(items)
    if not spans:
        return source
    spans.sort()
    # Keep non-overlapping outermost spans
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if not merged or s >= merged[-1][1]:
            merged.append((s, e))

    chunks = []
    cursor = 0
    for s, e in merged:
        chunks.append(source[cursor:s])
        chunks.append("{ /* ... */ }")
        cursor = e
    chunks.append(source[cursor:])
    return "".join(chunks)


def is_rust_test_relpath(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./").lower()
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    if any(p in ("tests", "test", "test_data", "benches", "target", ".git", ".cargo") for p in parts[:-1]):
        return True
    name = parts[-1]
    if name in ("test.rs", "tests.rs"):
        return True
    return name.endswith("_test.rs") or name.endswith("_tests.rs") or name.startswith("test_")


def collect_rust_files(root: Path, *, exclude_tests: bool = True) -> list[Path]:
    root_res = Path(root).resolve()
    skip_dirs = {".git", "target", ".cargo", "node_modules"}
    if exclude_tests:
        skip_dirs.update({"tests", "test", "test_data", "benches"})
    result: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_res, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and not (Path(dirpath) / d).is_symlink())
        for fname in sorted(filenames):
            if not fname.endswith(".rs"):
                continue
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(root_res).as_posix()
            if exclude_tests and is_rust_test_relpath(rel):
                continue
            result.append(fpath)
    return result
