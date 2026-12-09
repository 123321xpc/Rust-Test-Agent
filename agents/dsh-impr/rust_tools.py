"""Rust-oriented, read-only tools operating on the agent's isolated checkout."""

from __future__ import annotations

import fnmatch
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from langchain_core.tools import tool

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location("_dsh_impr_loader", Path(__file__).with_name("_loader.py"))
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_SCAN_CFG = _loader.load_locate_module("config.py").DEFAULT_CONFIG.scan
_manifest_mod = _loader.load_locate_module("patching/hygiene/manifest_utils.py")
_CARGO_TARGET_KINDS = frozenset({"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro", "bin", "test"})


def _format_context_matches(rel_posix, file_lines, matched_numbers, context_lines):
    windows = []
    total = len(file_lines)
    for num in matched_numbers:
        start = max(1, num - context_lines)
        end = min(total, num + context_lines)
        if windows and start <= windows[-1][1] + 1:
            windows[-1][1] = max(windows[-1][1], end)
        else:
            windows.append([start, end])
    matched_set = set(matched_numbers)
    blocks = []
    for start, end in windows:
        block = [
            f"{rel_posix}:{lineno}{':' if lineno in matched_set else '-'} {file_lines[lineno - 1]}"
            for lineno in range(start, end + 1)
        ]
        blocks.append("\n".join(block))
    return "\n--\n".join(blocks)


def _format_file_match_summary(
    total_matches: int,
    file_match_counts: dict[str, int],
    *,
    overflow: bool = False,
    max_results: int = 50,
    max_files: int = 50,
) -> str:
    if not file_match_counts:
        return "(no matches)"
    if overflow:
        header = (
            f"Search returned too many results ({total_matches} matches across {len(file_match_counts)} file(s), "
            f"exceeding max_results={max_results}; results truncated). "
            "Refine your query, narrow `path`, or set `exclude_tests=True`:"
        )
    else:
        header = f"Found {total_matches} matches across {len(file_match_counts)} files:"
    lines = [header]
    items = list(file_match_counts.items())
    for fpath, cnt in items[:max_files]:
        lines.append(f"  {fpath}: {cnt} match(es)")
    if len(items) > max_files:
        lines.append(f"  ... ({len(items) - max_files} more files omitted; narrow `path` or `query`)")
    return "\n".join(lines)


def read_numbered_lines(
    root: Path,
    resolve_path,
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
    *,
    default_window: int = _SCAN_CFG.read_lines_default_window,
) -> str:
    """Read a UTF-8 file with 1-based inclusive line numbers (clamped to 500 lines)."""
    max_win = _SCAN_CFG.read_lines_max_window
    if start_line < 1:
        raise ValueError("start_line must be at least 1")
    if end_line is None:
        end_line = start_line + max(1, default_window) - 1
    if end_line < start_line:
        raise ValueError("end_line must be greater than or equal to start_line")
    clamped_notice = ""
    if end_line - start_line >= max_win:
        end_line = start_line + max_win - 1
        clamped_notice = f"\n[Notice: requested range exceeded {max_win} lines; clamped to {start_line}-{end_line}]"
    target = resolve_path(path)
    if target.is_dir():
        return "\n".join(p.name + ("/" if p.is_dir() else "") for p in sorted(target.iterdir()) if p.name != ".git") or "(empty directory)"
    rel_posix = target.relative_to(root).as_posix()
    lines = []
    total_lines = 0
    with target.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            total_lines = number
            if start_line <= number <= end_line:
                lines.append(f"{number}: {line.rstrip(chr(10)).rstrip(chr(13))}")
    parts = [f"[File: {rel_posix} ({total_lines} lines total)]"]
    if total_lines == 0:
        parts.append("(empty file)")
    elif not lines:
        parts.append("(no lines in range)")
    else:
        if start_line > 1:
            parts.append(f"({min(start_line - 1, total_lines)} lines above)")
        parts.extend(lines)
        actual_end = start_line + len(lines) - 1
        if actual_end < total_lines:
            parts.append(f"({total_lines - actual_end} lines below)")
    return "\n".join(parts) + clamped_notice


def _walk_matching_files(target: Path, file_glob: str, skip_dirs_lower: set[str]) -> list[Path]:
    if target.is_file():
        return [target]
    files = []
    for directory, dirs, names in os.walk(target, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs
            if d.lower() not in skip_dirs_lower and not (Path(directory) / d).is_symlink()
        )
        files.extend(Path(directory) / name for name in sorted(names) if fnmatch.fnmatch(name, file_glob))
    return files


def _compile_search_pattern(query: str, regex: bool, multiline: bool) -> re.Pattern[str]:
    if multiline:
        if regex:
            return re.compile(query, re.MULTILINE)
        tokens = query.split()
        raw_pat = r"\s+".join(re.escape(t) for t in tokens)
        raw_pat = raw_pat.replace(r"\(", r"\(\s*").replace(r"\)", r",?\s*\)").replace(",", r",\s*")
        return re.compile(raw_pat, re.MULTILINE)
    return re.compile(query if regex else re.escape(query))


def _find_candidate_files(
    root: Path,
    target: Path,
    query: str,
    file_glob: str,
    regex: bool,
    multiline: bool,
    skip_dirs: set[str],
    skip_dirs_lower: set[str],
) -> list[Path]:
    files = None
    rg_bin = None
    if not multiline:
        rg_bin = shutil.which("rg")
        if not rg_bin:
            sib_rg = Path(sys.executable).parent / ("rg.exe" if os.name == "nt" else "rg")
            if sib_rg.is_file():
                rg_bin = str(sib_rg)
    if rg_bin:
        rg_cmd = [rg_bin, "--files-with-matches", "--no-messages", "--max-filesize", "1M"]
        for sd in sorted(skip_dirs):
            rg_cmd.extend(["--glob", f"!{sd}", "--glob", f"!**/{sd}/**"])
        ws_manifest = root / "Cargo.toml"
        if ws_manifest.is_file():
            _, excl_globs = _manifest_mod._workspace_layout_globs(ws_manifest)
            for ex in excl_globs:
                clean_ex = str(ex or "").strip().strip("/")
                if clean_ex:
                    rg_cmd.extend(["--glob", f"!{clean_ex}", "--glob", f"!{clean_ex}/**"])
        if not regex:
            rg_cmd.append("--fixed-strings")
        if file_glob and file_glob != "*":
            rg_cmd.extend(["--glob", file_glob])
        rg_cmd.extend([query, str(target)])
        try:
            rg_res = subprocess.run(
                rg_cmd, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
            )
            if rg_res.returncode in (0, 1):
                files = [Path(line.strip()) for line in rg_res.stdout.splitlines() if line.strip()]
        except (OSError, subprocess.TimeoutExpired):
            files = None
    if files is None:
        files = _walk_matching_files(target, file_glob, skip_dirs_lower)

    def _sort_key(p: Path):
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            rel = p.as_posix()
        if rel.startswith("src/") or "/src/" in rel:
            return (0, rel)
        if "/" not in rel:
            return (1, rel)
        if rel.startswith("examples/") or "/examples/" in rel:
            return (2, rel)
        return (3, rel)

    files.sort(key=_sort_key)
    return files


def make_rust_tools(root, resolve_path, env=None):
    @tool
    def read_lines(path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read a UTF-8 file with 1-based inclusive line numbers (defaults to a 100-line window; at most 500 lines)."""
        try:
            return read_numbered_lines(
                root, resolve_path, path, start_line=start_line, end_line=end_line,
                default_window=_SCAN_CFG.read_lines_default_window,
            )
        except (OSError, UnicodeError, ValueError) as exc:
            return f"Error reading lines: {exc}"

    @tool
    def search_code(
        query: str = "", path: str = ".", file_glob: str = "*.rs", regex: bool = False,
        max_results: int = 50, context_lines: int = 0, multiline: bool = False,
        exclude_tests: bool = False, summarize: bool = False,
    ) -> str:
        """Search UTF-8 files (default `*.rs`) by literal or regex; supports `context_lines`, `multiline`, `exclude_tests`, `summarize`, or empty `query` to list files."""
        try:
            if not 1 <= max_results <= 500:
                raise ValueError("max_results must be between 1 and 500")
            if not isinstance(context_lines, int) or isinstance(context_lines, bool) or not 0 <= context_lines <= 20:
                raise ValueError("context_lines must be an integer between 0 and 20")
            target = resolve_path(path)
            if not target.exists():
                raise ValueError("Search path does not exist")
            skip_dirs = set(_SCAN_CFG.search_skip_dirs) | ({"tests", "benches"} if exclude_tests else set())
            skip_dirs_lower = {d.lower() for d in skip_dirs}
            if not query:
                files = _walk_matching_files(target, file_glob, skip_dirs_lower)
                matching_names = [f.relative_to(root).as_posix() for f in sorted(files, key=lambda p: p.as_posix())]
                if file_glob:
                    if not matching_names:
                        return f"(no files matching '{file_glob}')"
                    out = "\n".join(matching_names[:max_results])
                    if len(matching_names) > max_results:
                        out += f"\n... ({len(matching_names) - max_results} more files; results truncated)"
                    return out
                raise ValueError("Provide a query or file_glob")

            pattern = _compile_search_pattern(query, regex, multiline)
            files = _find_candidate_files(root, target, query, file_glob, regex, multiline, skip_dirs, skip_dirs_lower)

            matches = []
            file_match_counts: dict[str, int] = {}
            total_matches = 0
            overflow = False

            for file in files:
                resolved = file.resolve()
                if not resolved.is_relative_to(root) or not resolved.is_file():
                    continue
                try:
                    if resolved.stat().st_size > _SCAN_CFG.search_max_file_bytes:
                        continue
                    if multiline:
                        text = resolved.read_text(encoding="utf-8")
                        file_lines = text.splitlines()
                        matched_numbers = [text.count("\n", 0, m.start()) + 1 for m in pattern.finditer(text)]
                    else:
                        file_lines = [line.rstrip() for line in resolved.read_text(encoding="utf-8").splitlines()]
                        matched_numbers = [number for number, line in enumerate(file_lines, 1) if pattern.search(line)]
                except (OSError, UnicodeError):
                    continue

                if not matched_numbers:
                    continue

                rel_posix = resolved.relative_to(root).as_posix()
                file_match_counts[rel_posix] = len(matched_numbers)
                total_matches += len(matched_numbers)

                if not summarize and not overflow:
                    if total_matches > max_results:
                        overflow = True
                        matches.clear()
                    elif context_lines == 0:
                        for ln in matched_numbers:
                            line_content = file_lines[ln - 1] if ln <= len(file_lines) else ""
                            matches.append(f"{rel_posix}:{ln}: {line_content}")
                    else:
                        matches.append(_format_context_matches(rel_posix, file_lines, matched_numbers, context_lines))
                elif overflow and not summarize and len(file_match_counts) >= _SCAN_CFG.search_overflow_file_cap:
                    break

            if summarize or overflow:
                return _format_file_match_summary(
                    total_matches, file_match_counts, overflow=overflow, max_results=max_results,
                )
            if not matches:
                return "(no matches)"
            return "\n".join(matches) if context_lines == 0 else "\n--\n".join(matches)
        except (OSError, ValueError, re.error) as exc:
            return f"Error searching code: {exc}"

    @tool
    def cargo_workspace(manifest_path: str = "Cargo.toml") -> str:
        """Query Cargo workspace packages and targets using offline cargo metadata; manifest path is repository-relative."""
        try:
            manifest = resolve_path(manifest_path)
            if not manifest.is_file():
                raise ValueError("Manifest is not a file")
            result = subprocess.run(
                ["cargo", "metadata", "--format-version", "1", "--no-deps", "--offline", "--manifest-path", str(manifest)],
                cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, env=env,
            )
            if result.returncode != 0 and "--offline" in result.stderr:
                result = subprocess.run(
                    ["cargo", "metadata", "--format-version", "1", "--no-deps", "--manifest-path", str(manifest)],
                    cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, env=env,
                )
            if result.returncode:
                return f"Cargo metadata failed: {result.stderr.strip()}"
            metadata = json.loads(result.stdout)
            members = set(metadata["workspace_members"])

            def display_path(path):
                p = Path(path)
                return p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)

            def _compact_targets(targets):
                kept = [
                    {"name": t["name"], "kind": t["kind"], "src_path": display_path(t["src_path"])}
                    for t in targets
                    if set(t.get("kind", [])) & _CARGO_TARGET_KINDS
                ]
                if not kept:
                    kept = [{"name": t["name"], "kind": t["kind"], "src_path": display_path(t["src_path"])} for t in targets[:8]]
                return kept[:15]

            packages = []
            for p in metadata["packages"]:
                if p["id"] not in members:
                    continue
                pkg_entry = {
                    "name": p["name"],
                    "import_name": p["name"].replace("-", "_"),
                    "version": p["version"],
                    "manifest_path": display_path(p["manifest_path"]),
                    "has_lib": any("lib" in t.get("kind", []) for t in p.get("targets", [])),
                    "features": list(p.get("features", {}).keys())[:15],
                    "targets": _compact_targets(p.get("targets", [])),
                }
                if p.get("features", {}).get("default"):
                    pkg_entry["default_features"] = p["features"]["default"]
                packages.append(pkg_entry)
            return json.dumps(
                {"workspace_root": display_path(metadata["workspace_root"]), "workspace_members": packages},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except (OSError, ValueError, subprocess.TimeoutExpired, KeyError) as exc:
            return f"Error querying Cargo workspace: {exc}"

    return [read_lines, search_code, cargo_workspace]
