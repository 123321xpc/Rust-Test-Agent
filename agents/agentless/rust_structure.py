"""Rust repository structure extraction, skeleton compression, BM25 retrieval, and location mapping for Agentless."""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_SHARED_DIR = Path(__file__).resolve().parents[1] / "shared"


def _load_shared(name: str, filename: str):
    if name in sys.modules:
        return sys.modules[name]
    path = _SHARED_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


_PARSER = _load_shared("shared_rust_parser", "rust_parser.py")


def build_rust_repo_structure(repo_root: Path, *, exclude_tests: bool = True) -> dict[str, Any]:
    """Build an Agentless-compatible nested structure dictionary from Rust `.rs` files."""
    root_res = Path(repo_root).resolve()
    structure: dict[str, Any] = {}
    for fpath in _PARSER.collect_rust_files(root_res, exclude_tests=exclude_tests):
        rel_parts = fpath.relative_to(root_res).parts
        try:
            content = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = content.splitlines()
        items = _PARSER.parse_rust_items(content)

        classes: list[dict[str, Any]] = []
        functions: list[dict[str, Any]] = []
        for item in items:
            if item.kind in ("struct", "enum", "trait", "impl", "mod", "union"):
                methods = [
                    {
                        "name": m.name,
                        "start_line": m.start_line,
                        "end_line": m.end_line,
                        "text": lines[m.start_line - 1 : m.end_line],
                    }
                    for m in item.methods
                ]
                classes.append(
                    {
                        "name": item.name,
                        "kind": item.kind,
                        "start_line": item.start_line,
                        "end_line": item.end_line,
                        "text": lines[item.start_line - 1 : item.end_line],
                        "methods": methods,
                    }
                )
            elif item.kind in ("fn", "macro"):
                functions.append(
                    {
                        "name": item.name,
                        "kind": item.kind,
                        "start_line": item.start_line,
                        "end_line": item.end_line,
                        "text": lines[item.start_line - 1 : item.end_line],
                    }
                )

        cursor = structure
        for folder in rel_parts[:-1]:
            cursor = cursor.setdefault(folder, {})
        cursor[rel_parts[-1]] = {
            "classes": classes,
            "functions": functions,
            "text": lines,
        }
    return structure


def show_project_structure(structure: dict[str, Any], spacing: int = 0) -> str:
    """Pretty-print nested repository structure tree (matching Agentless format)."""
    out = ""
    for key in sorted(structure):
        val = structure[key]
        if isinstance(val, dict) and "text" not in val:
            out += " " * spacing + str(key) + "/\n"
            out += show_project_structure(val, spacing + 4)
        else:
            out += " " * spacing + str(key) + "\n"
    return out


def get_full_file_paths_and_classes_and_functions(structure: dict[str, Any], current_path: str = ""):
    files = []
    classes = []
    functions = []
    for key, value in structure.items():
        if key in ("classes", "functions", "text"):
            continue
        next_path = f"{current_path}/{key}" if current_path else key
        if isinstance(value, dict) and "text" in value:
            files.append((next_path, value["text"]))
            for c in value.get("classes", []):
                classes.append((next_path, c))
            for fn in value.get("functions", []):
                functions.append((next_path, fn))
        elif isinstance(value, dict):
            sub_f, sub_c, sub_fn = get_full_file_paths_and_classes_and_functions(value, next_path)
            files.extend(sub_f)
            classes.extend(sub_c)
            functions.extend(sub_fn)
    return files, classes, functions


def _tokenize_bm25(text: str) -> list[str]:
    raw_tokens = re.findall(r"[A-Za-z0-9_]+", text)
    out: list[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        out.append(low)
        # Split snake_case and CamelCase identifiers for better Rust symbol matching.
        for sub in re.split(r"_+", tok):
            for part in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", sub):
                p_low = part.lower()
                if len(p_low) > 1 and p_low != low:
                    out.append(p_low)
    return out


def bm25_retrieve_files(
    problem_statement: str,
    files: list[tuple[str, list[str]]],
    *,
    excluded_prefixes: list[str] | None = None,
    top_k: int = 10,
) -> list[str]:
    """Rank repository files via pure-Python Okapi BM25 as a zero-dependency replacement for embedding retrieval."""
    prefixes = [p.strip().lstrip("./") for p in (excluded_prefixes or []) if p and p.strip()]
    docs: list[tuple[str, list[str]]] = []
    for rel_path, lines in files:
        if any(rel_path == p or rel_path.startswith(p.rstrip("/") + "/") for p in prefixes):
            continue
        # Weight file path heavily by repeating path tokens.
        doc_text = f"{rel_path} {rel_path}\n" + "\n".join(lines[:400])
        docs.append((rel_path, _tokenize_bm25(doc_text)))
    if not docs:
        return []

    query_tokens = _tokenize_bm25(problem_statement)
    if not query_tokens:
        return [d[0] for d in docs[:top_k]]

    N = len(docs)
    avgdl = sum(len(d[1]) for d in docs) / max(1, N)
    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for _, toks in docs:
        cnt = Counter(toks)
        tfs.append(cnt)
        for t in cnt:
            df[t] += 1

    k1, b = 1.5, 0.75
    scored: list[tuple[float, str]] = []
    for (rel_path, toks), tf in zip(docs, tfs):
        dl = len(toks)
        score = 0.0
        for q in query_tokens:
            f = tf.get(q, 0)
            if f == 0:
                continue
            idf = math.log((N - df[q] + 0.5) / (df[q] + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
            score += idf * (f * (k1 + 1.0)) / max(1e-9, denom)
        scored.append((score, rel_path))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [path for score, path in scored[:top_k] if score > 0] or [path for _, path in scored[:top_k]]


def combine_file_locs(model_files: list[str], retrieved_files: list[str], top_n: int = 3) -> list[str]:
    """Combine LLM file predictions and retrieval predictions (matching Agentless combine.py)."""
    combined: list[str] = []
    for f in model_files:
        if f not in combined:
            combined.append(f)
        if len(combined) >= top_n:
            return combined
    for f in retrieved_files:
        if f not in combined:
            combined.append(f)
        if len(combined) >= top_n:
            return combined
    return combined[:top_n]


def correct_file_paths(model_found_files: list[str], files: list[tuple[str, list[str]]]) -> list[str]:
    all_paths = [f[0] for f in files]
    path_set = set(all_paths)
    found: list[str] = []
    for raw in model_found_files:
        cand = raw.strip().strip("`'\"").lstrip("./")
        if not cand:
            continue
        if cand in path_set and cand not in found:
            found.append(cand)
            continue
        # Suffix match fallback
        matches = [p for p in all_paths if p.endswith("/" + cand) or p == cand]
        for m in matches:
            if m not in found:
                found.append(m)
    return found


def compress_rust_file(lines: list[str]) -> str:
    return _PARSER.compress_rust_skeleton("\n".join(lines))


def line_wrap_content(content: str, context_intervals: list[tuple[int, int]] | None = None) -> str:
    lines = content.splitlines()
    if not lines:
        return ""
    if not context_intervals:
        context_intervals = [(1, len(lines))]
    out: list[str] = []
    for idx, (start, end) in enumerate(context_intervals):
        s = max(1, start)
        e = min(len(lines), end)
        if idx > 0 or s > 1:
            out.append("...")
        for ln in range(s, e + 1):
            out.append(f"{ln}|{lines[ln - 1]}")
        if e < len(lines) and idx == len(context_intervals) - 1:
            out.append("...")
    return "\n".join(out)


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for cur_s, cur_e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if cur_s <= prev_e + 1:
            merged[-1] = (prev_s, max(prev_e, cur_e))
        else:
            merged.append((cur_s, cur_e))
    return merged


def resolve_edit_intervals(
    loc_text: str,
    file_entry: dict[str, Any],
    *,
    context_window: int = 15,
) -> list[tuple[int, int]]:
    """Map Agentless location specs (`line: N`, `function: ...`, `class: ...`) to merged line intervals."""
    lines = file_entry.get("text", [])
    max_line = max(1, len(lines))
    classes = file_entry.get("classes", [])
    functions = file_entry.get("functions", [])

    raw_intervals: list[tuple[int, int]] = []
    for raw_line in (loc_text or "").splitlines():
        entry = raw_line.strip()
        if not entry:
            continue
        m_line = re.match(r"^line:\s*(\d+)", entry, re.IGNORECASE)
        if m_line:
            ln = max(1, min(max_line, int(m_line.group(1))))
            raw_intervals.append((max(1, ln - context_window), min(max_line, ln + context_window)))
            continue

        m_fn = re.match(r"^function:\s*(.+)$", entry, re.IGNORECASE)
        if m_fn:
            target = m_fn.group(1).strip()
            if "." in target or "::" in target:
                sep = "::" if "::" in target else "."
                cls_part, fn_part = target.rsplit(sep, 1)
                for cls in classes:
                    if cls["name"] == cls_part or cls_part in cls["name"]:
                        for meth in cls.get("methods", []):
                            if meth["name"] == fn_part:
                                raw_intervals.append(
                                    (max(1, meth["start_line"] - context_window), min(max_line, meth["end_line"] + context_window))
                                )
            else:
                for fn in functions:
                    if fn["name"] == target:
                        raw_intervals.append(
                            (max(1, fn["start_line"] - context_window), min(max_line, fn["end_line"] + context_window))
                        )
                for cls in classes:
                    for meth in cls.get("methods", []):
                        if meth["name"] == target:
                            raw_intervals.append(
                                (max(1, meth["start_line"] - context_window), min(max_line, meth["end_line"] + context_window))
                            )
            continue

        m_cls = re.match(r"^(?:class|struct|enum|trait|impl):\s*(.+)$", entry, re.IGNORECASE)
        if m_cls:
            target = m_cls.group(1).strip()
            for cls in classes:
                if cls["name"] == target:
                    raw_intervals.append(
                        (max(1, cls["start_line"] - context_window), min(max_line, cls["end_line"] + context_window))
                    )

    if not raw_intervals:
        # Fallback: supply top of file up to 160 lines if no fine-grain lines matched.
        return [(1, min(max_line, 160))]
    return merge_intervals(raw_intervals)
