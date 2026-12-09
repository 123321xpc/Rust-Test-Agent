"""Lightweight token-aware Rust lexical tokenizer and standard identifier tables."""

from __future__ import annotations

import bisect
import re

_RAW_STRING_PREFIX_RE = re.compile(r'(?:br|cr|r)(#*)"')
_BYTE_CHAR_RE = re.compile(r"b'(?:\\(?:x[0-9a-fA-F]{2}|.)|[^'\\\r\n])'")
_CHAR_LIT_RE = re.compile(r"'(?:\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\r\n])'")
_LIFETIME_RE = re.compile(r"'[A-Za-z_]\w*")
_RAW_IDENT_RE = re.compile(r"r#[A-Za-z_]\w*")
_TWO_CHAR_OPS = frozenset(("::", "->", "=>", "..", "==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "*=", "/="))
_PUNCT_CHARS = frozenset("{}()[];,:.<>")
_SINGLE_CHAR_TOKENS = frozenset("{}()[];,:<>.*&!?+-=/%|@^~")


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


def _scan_quoted_literal(source: str, start: int, body_start: int, n: int) -> int:
    i = body_start
    while i < n:
        if source[i] == "\\":
            i += 2
        elif source[i] == '"':
            i += 1
            break
        else:
            i += 1
    return min(i, n)


def tokenize_rust(source: str) -> list[RustToken]:
    """Tokenize Rust source code, stripping comments/whitespace while preserving byte offsets and lines."""
    tokens: list[RustToken] = []
    n = len(source)
    i = 0
    line_starts = _compute_line_starts(source)

    while i < n:
        ch = source[i]

        if ch.isspace():
            i += 1
            continue

        # Line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            end = source.find("\n", i + 2)
            i = n if end < 0 else end + 1
            continue

        # Nested block comment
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

        # Raw / byte-raw / c-raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#
        if ch in "bcr":
            raw_m = _RAW_STRING_PREFIX_RE.match(source, i)
            if raw_m and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_")):
                close_seq = '"' + raw_m.group(1)
                start = i
                close_idx = source.find(close_seq, raw_m.end())
                end = n if close_idx < 0 else close_idx + len(close_seq)
                tokens.append(RustToken("STRING", source[start:end], start, end, _offset_to_line(line_starts, start)))
                i = end
                continue
            if ch in ("b", "c") and i + 1 < n and source[i + 1] == '"':
                end = _scan_quoted_literal(source, i, i + 2, n)
                tokens.append(RustToken("STRING", source[i:end], i, end, _offset_to_line(line_starts, i)))
                i = end
                continue

        # Normal string literal
        if ch == '"':
            end = _scan_quoted_literal(source, i, i + 1, n)
            tokens.append(RustToken("STRING", source[i:end], i, end, _offset_to_line(line_starts, i)))
            i = end
            continue

        # Byte char literal
        if ch == "b" and i + 1 < n and source[i + 1] == "'":
            char_m = _BYTE_CHAR_RE.match(source, i)
            if char_m:
                end = char_m.end()
                tokens.append(RustToken("CHAR", source[i:end], i, end, _offset_to_line(line_starts, i)))
                i = end
                continue

        # Char literal vs lifetime
        if ch == "'":
            char_m = _CHAR_LIT_RE.match(source, i)
            if char_m:
                end = char_m.end()
                tokens.append(RustToken("CHAR", source[i:end], i, end, _offset_to_line(line_starts, i)))
                i = end
                continue
            life_m = _LIFETIME_RE.match(source, i)
            if life_m:
                end = life_m.end()
                tokens.append(RustToken("LIFETIME", source[i:end], i, end, _offset_to_line(line_starts, i)))
                i = end
                continue
            tokens.append(RustToken("PUNCT", "'", i, i + 1, _offset_to_line(line_starts, i)))
            i += 1
            continue

        # Identifiers (including r#ident)
        if ch == "r" and i + 2 < n and source[i + 1] == "#" and (source[i + 2].isalpha() or source[i + 2] == "_"):
            ident_m = _RAW_IDENT_RE.match(source, i)
            if ident_m:
                end = ident_m.end()
                tokens.append(RustToken("IDENT", source[i:end], i, end, _offset_to_line(line_starts, i)))
                i = end
                continue

        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
            tokens.append(RustToken("IDENT", source[start:i], start, i, _offset_to_line(line_starts, start)))
            continue

        # Numbers
        if ch.isdigit():
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] in "_."):
                if source[i] == "." and i + 1 < n and not source[i + 1].isdigit():
                    break
                i += 1
            tokens.append(RustToken("NUMBER", source[start:i], start, i, _offset_to_line(line_starts, start)))
            continue

        # Two-char operators
        two = source[i:i + 2]
        if two in _TWO_CHAR_OPS:
            tokens.append(RustToken("OP", two, i, i + 2, _offset_to_line(line_starts, i)))
            i += 2
            continue

        if ch == "#":
            tokens.append(RustToken("ATTR_HASH", "#", i, i + 1, _offset_to_line(line_starts, i)))
            i += 1
            continue

        if ch in _SINGLE_CHAR_TOKENS:
            kind = "PUNCT" if ch in _PUNCT_CHARS else "OP"
            tokens.append(RustToken(kind, ch, i, i + 1, _offset_to_line(line_starts, i)))
            i += 1
            continue

        i += 1

    return tokens


_SKIP_CALL_NAMES = frozenset({
    "if", "else", "for", "while", "loop", "match", "return", "let", "mut", "ref",
    "Some", "None", "Ok", "Err", "Box", "Vec", "String", "assert", "assert_eq",
    "assert_ne", "println", "eprintln", "format", "vec", "panic", "unreachable",
    "todo", "unimplemented", "cfg", "derive", "sizeof", "align_of", "drop",
})

_STD_SKIP_TYPES = frozenset({
    "Self", "Option", "Result", "Vec", "String", "Box", "Arc", "Rc", "Cell", "RefCell",
    "Mutex", "RwLock", "OnceLock", "LazyLock", "HashMap", "HashSet", "BTreeMap", "BTreeSet",
    "VecDeque", "Cow", "Pin", "PhantomData", "NonNull", "MaybeUninit", "ManuallyDrop",
    "Future", "Stream", "Poll", "Context", "Waker", "Error", "Formatter", "Path",
    "PathBuf", "OsStr", "OsString", "CStr", "CString", "Duration", "Instant", "SystemTime",
    "Debug", "Display", "Clone", "Copy", "Default", "Send", "Sync", "Unpin", "Sized",
    "Iterator", "IntoIterator", "ExactSizeIterator", "DoubleEndedIterator", "FromIterator",
    "From", "Into", "TryFrom", "TryInto", "AsRef", "AsMut", "Borrow", "BorrowMut",
    "ToOwned", "ToString", "Deref", "DerefMut", "Drop", "PartialEq", "Eq",
    "PartialOrd", "Ord", "Hash", "Fn", "FnMut", "FnOnce", "Write", "Read", "Seek",
    "BufRead", "BufReader", "BufWriter", "IoResult", "Ordering", "ControlFlow",
})
