"""Rust program-structure-aware SearchBackend preserving SpecRover/AutoCodeRover's 8 Search APIs."""

from __future__ import annotations

import importlib.util
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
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

RESULT_SHOW_LIMIT = 3


@dataclass
class SearchResult:
    file_name: str
    start: int | None
    end: int | None
    class_name: str | None
    method_name: str | None
    code: str

    def to_collapsed_str(self, project_path: str) -> str:
        rel = _relpath(self.file_name, project_path)
        header = f"File: {rel}"
        if self.class_name:
            header += f", Class/Type: {self.class_name}"
        if self.method_name:
            header += f", Method/Fn: {self.method_name}"
        if self.start is not None and self.end is not None:
            header += f" (lines {self.start}-{self.end})"
        return f"{header}\n```rust\n{self.code}\n```"


@dataclass
class BugLocation:
    file_name: str
    class_name: str | None
    method_name: str | None
    intended_behavior: str
    code: str

    def to_str(self, project_path: str) -> str:
        rel = _relpath(self.file_name, project_path)
        return (
            f"- File: {rel}\n"
            f"  Class/Type: {self.class_name or 'N/A'}\n"
            f"  Method/Fn: {self.method_name or 'N/A'}\n"
            f"  Intended Behavior: {self.intended_behavior}\n"
            f"  Code:\n```rust\n{self.code}\n```"
        )


def _relpath(path_str: str, root_str: str) -> str:
    try:
        return Path(path_str).resolve().relative_to(Path(root_str).resolve()).as_posix()
    except ValueError:
        return path_str.replace("\\", "/")


def _get_code_snippets(file_full_path: str, start: int, end: int, *, with_lineno: bool = True) -> str:
    try:
        lines = Path(file_full_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    s = max(1, start)
    e = min(len(lines), end)
    if with_lineno:
        return "\n".join(f"{ln} {lines[ln - 1]}" for ln in range(s, e + 1))
    return "\n".join(lines[s - 1 : e])


class RustSearchBackend:
    """Indexes Rust `struct`/`enum`/`trait`/`impl`/`mod`/`fn`/`macro_rules!` into SpecRover's 8 Search APIs."""

    def __init__(self, project_path: str | Path):
        self.project_path = str(Path(project_path).resolve())
        self.parsed_files: list[str] = []
        self.class_index: dict[str, list[tuple[str, tuple[int, int]]]] = defaultdict(list)
        self.class_func_index: dict[str, dict[str, list[tuple[str, tuple[int, int]]]]] = defaultdict(lambda: defaultdict(list))
        self.function_index: dict[str, list[tuple[str, tuple[int, int]]]] = defaultdict(list)
        self.class_relation_index: dict[str, list[str]] = defaultdict(list)
        self._build_index()

    def _build_index(self):
        for fpath in _PARSER.collect_rust_files(Path(self.project_path), exclude_tests=True):
            f_str = str(fpath.resolve())
            try:
                content = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            self.parsed_files.append(f_str)
            items = _PARSER.parse_rust_items(content)
            for item in items:
                if item.kind in ("struct", "enum", "trait", "mod", "union", "impl"):
                    self.class_index[item.name].append((f_str, (item.start_line, item.end_line)))
                    if item.trait_name:
                        if item.trait_name not in self.class_relation_index[item.name]:
                            self.class_relation_index[item.name].append(item.trait_name)
                    for m in item.methods:
                        self.class_func_index[item.name][m.name].append((f_str, (m.start_line, m.end_line)))
                elif item.kind in ("fn", "macro"):
                    self.function_index[item.name].append((f_str, (item.start_line, item.end_line)))

    def _candidate_files(self, file_name: str) -> list[str]:
        norm = file_name.strip().replace("\\", "/").lstrip("./").lower()
        if not norm:
            return []
        exact = [f for f in self.parsed_files if f.replace("\\", "/").lower().endswith("/" + norm) or f.replace("\\", "/").lower() == norm]
        if exact:
            return exact
        return [f for f in self.parsed_files if norm in f.replace("\\", "/").lower()]

    def _format_results(self, results: list[SearchResult], not_found_msg: str) -> tuple[str, list[SearchResult], bool]:
        if not results:
            return not_found_msg, [], False
        shown = results[:RESULT_SHOW_LIMIT]
        text = "\n\n".join(res.to_collapsed_str(self.project_path) for res in shown)
        if len(results) > RESULT_SHOW_LIMIT:
            text += f"\n\n... ({len(results) - RESULT_SHOW_LIMIT} more matches omitted)"
        return text, results, True

    # --- SpecRover / AutoCodeRover 8 Search APIs ---

    def search_class(self, class_name: str) -> tuple[str, list[SearchResult], bool]:
        results: list[SearchResult] = []
        for fname, (start, end) in self.class_index.get(class_name, []):
            code = _get_code_snippets(fname, start, min(end, start + 120))
            results.append(SearchResult(fname, start, end, class_name, None, code))
        return self._format_results(results, f"Could not find class/type/trait `{class_name}` in the codebase.")

    def search_class_in_file(self, class_name: str, file_name: str) -> tuple[str, list[SearchResult], bool]:
        cands = set(self._candidate_files(file_name))
        if not cands:
            return f"Could not find file `{file_name}` in the codebase.", [], False
        results: list[SearchResult] = []
        for fname, (start, end) in self.class_index.get(class_name, []):
            if fname in cands:
                code = _get_code_snippets(fname, start, min(end, start + 120))
                results.append(SearchResult(fname, start, end, class_name, None, code))
        return self._format_results(results, f"Could not find `{class_name}` in `{file_name}`.")

    def search_method_in_class(self, method_name: str, class_name: str) -> tuple[str, list[SearchResult], bool]:
        results: list[SearchResult] = []
        for fname, (start, end) in self.class_func_index.get(class_name, {}).get(method_name, []):
            code = _get_code_snippets(fname, start, end)
            results.append(SearchResult(fname, start, end, class_name, method_name, code))
        return self._format_results(results, f"Could not find method `{method_name}` in `{class_name}`.")

    def search_method_in_file(self, method_name: str, file_path: str) -> tuple[str, list[SearchResult], bool]:
        cands = set(self._candidate_files(file_path))
        if not cands:
            return f"Could not find file `{file_path}` in the codebase.", [], False
        results: list[SearchResult] = []
        for fname, (start, end) in self.function_index.get(method_name, []):
            if fname in cands:
                results.append(SearchResult(fname, start, end, None, method_name, _get_code_snippets(fname, start, end)))
        for cls_name, meth_map in self.class_func_index.items():
            for fname, (start, end) in meth_map.get(method_name, []):
                if fname in cands:
                    results.append(SearchResult(fname, start, end, cls_name, method_name, _get_code_snippets(fname, start, end)))
        return self._format_results(results, f"Could not find function/method `{method_name}` in `{file_path}`.")

    def search_method(self, method_name: str) -> tuple[str, list[SearchResult], bool]:
        results: list[SearchResult] = []
        for fname, (start, end) in self.function_index.get(method_name, []):
            results.append(SearchResult(fname, start, end, None, method_name, _get_code_snippets(fname, start, end)))
        for cls_name, meth_map in self.class_func_index.items():
            for fname, (start, end) in meth_map.get(method_name, []):
                results.append(SearchResult(fname, start, end, cls_name, method_name, _get_code_snippets(fname, start, end)))
        return self._format_results(results, f"Could not find function/method `{method_name}` in the codebase.")

    def search_code_in_file(self, code_str: str, file_path: str) -> tuple[str, list[SearchResult], bool]:
        cands = self._candidate_files(file_path)
        if not cands:
            return f"Could not find file `{file_path}` in the codebase.", [], False
        results = self._search_text_in_files(code_str, cands)
        return self._format_results(results, f"Could not find `{code_str}` in `{file_path}`.")

    def search_code(self, code_str: str) -> tuple[str, list[SearchResult], bool]:
        results = self._search_text_in_files(code_str, self.parsed_files)
        return self._format_results(results, f"Could not find `{code_str}` in the codebase.")

    def get_code_around_line(self, file_path: str, line_number: int, window_size: int = 20) -> tuple[str, list[SearchResult], bool]:
        cands = self._candidate_files(file_path)
        if not cands:
            return f"Could not find file `{file_path}` in the codebase.", [], False
        fname = cands[0]
        try:
            lines = Path(fname).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return f"Failed to read `{file_path}`.", [], False
        ln = max(1, min(len(lines), int(line_number)))
        win = max(1, min(100, int(window_size)))
        s = max(1, ln - win)
        e = min(len(lines), ln + win)
        code = _get_code_snippets(fname, s, e)
        res = SearchResult(fname, s, e, None, None, code)
        return self._format_results([res], f"Empty region around line {line_number} in `{file_path}`.")

    def _search_text_in_files(self, code_str: str, files: list[str]) -> list[SearchResult]:
        if not code_str:
            return []
        pattern = re.compile(re.escape(code_str))
        results: list[SearchResult] = []
        for fname in files:
            try:
                content = Path(fname).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            lines = content.splitlines()
            for match in pattern.finditer(content):
                ln = content.count("\n", 0, match.start()) + 1
                s = max(1, ln - 5)
                e = min(len(lines), ln + 5)
                results.append(SearchResult(fname, s, e, None, None, _get_code_snippets(fname, s, e)))
                if len(results) >= 10:
                    return results
        return results

    def resolve_bug_locations(self, raw_locs: list[dict[str, Any]]) -> list[BugLocation]:
        """Resolve SpecRover JSON bug_locations dicts to concrete BugLocation snippets."""
        resolved: list[BugLocation] = []
        for loc in raw_locs:
            file_val = (loc.get("file") or "").strip()
            cls_val = (loc.get("class") or "").strip() or None
            meth_val = (loc.get("method") or "").strip() or None
            intent = (loc.get("intended_behavior") or "").strip()

            matches: list[SearchResult] = []
            if meth_val and cls_val:
                _, matches, _ = self.search_method_in_class(meth_val, cls_val)
            if not matches and meth_val and file_val:
                _, matches, _ = self.search_method_in_file(meth_val, file_val)
            if not matches and meth_val:
                _, matches, _ = self.search_method(meth_val)
            if not matches and cls_val and file_val:
                _, matches, _ = self.search_class_in_file(cls_val, file_val)
            if not matches and cls_val:
                _, matches, _ = self.search_class(cls_val)
            if not matches and file_val:
                cands = self._candidate_files(file_val)
                if cands:
                    fname = cands[0]
                    code = _get_code_snippets(fname, 1, 140)
                    matches = [SearchResult(fname, 1, 140, cls_val, meth_val, code)]

            for m in matches[:2]:
                bl = BugLocation(
                    file_name=m.file_name,
                    class_name=m.class_name or cls_val,
                    method_name=m.method_name or meth_val,
                    intended_behavior=intent or "Fix the bug described in the issue.",
                    code=m.code,
                )
                if bl not in resolved:
                    resolved.append(bl)
        return resolved
