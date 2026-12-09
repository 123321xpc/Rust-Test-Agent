"""Workspace Cargo crate discovery and mtime/size-keyed ParsedRustFile repository."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_loader = sys.modules["_dsh_impr_loader"]
_config_mod = _loader.load_locate_module("config.py")
_regex_mod = _loader.load_locate_module("regex_catalog.py")
_parser_mod = _loader.load_locate_module("ckg/ast_parser.py")

_CFG = _config_mod.DEFAULT_CONFIG
_CKG_SKIP_DIRS = set(_CFG.scan.ckg_skip_dirs)
_CKG_TEST_DIRS = set(_CFG.scan.ckg_test_dirs)
_manifest_mod = _loader.load_locate_module("patching/hygiene/manifest_utils.py")
ParsedRustFile = _parser_mod.ParsedRustFile
parse_rust_file = _parser_mod.parse_rust_file


def _workspace_scan_roots(root: Path) -> tuple[list[Path], set[Path]]:
    """Return scan root directories (from `[workspace].members` when virtual) and `[workspace].exclude` paths."""
    root_res = root.resolve()
    excluded = _manifest_mod._workspace_excluded_paths(root_res)
    ws_manifest = root_res / "Cargo.toml"
    if not ws_manifest.is_file():
        return [root_res], excluded
    members, _ = _manifest_mod._workspace_layout_globs(ws_manifest)
    if not members or not _manifest_mod._is_virtual_workspace_manifest(ws_manifest):
        return [root_res], excluded
    scan_dirs: list[Path] = []
    for pat in members:
        for cand in sorted(root_res.glob(pat)):
            cdir = (cand if cand.is_dir() else cand.parent).resolve()
            if not cdir.is_dir() or not cdir.is_relative_to(root_res):
                continue
            if any(cdir == ex or cdir.is_relative_to(ex) for ex in excluded):
                continue
            if cdir not in scan_dirs:
                scan_dirs.append(cdir)
    if (root_res / "src").is_dir() and root_res not in scan_dirs:
        scan_dirs.insert(0, root_res)
    return (scan_dirs or [root_res]), excluded


def _path_is_excluded(path: Path, excluded: set[Path]) -> bool:
    if not excluded:
        return False
    res = path.resolve()
    return any(res == ex or res.is_relative_to(ex) for ex in excluded)


def refresh_package_roots(graph: Any) -> None:
    roots: list[tuple[Path, str]] = []
    scan_roots, excluded = _workspace_scan_roots(graph.root)
    seen_dirs: set[Path] = set()
    for base in scan_roots:
        for dirpath, dirs, files in os.walk(base, followlinks=False):
            cur = Path(dirpath)
            dirs[:] = sorted(
                d for d in dirs
                if d not in _CKG_SKIP_DIRS
                and not (cur / d).is_symlink()
                and not _path_is_excluded(cur / d, excluded)
            )
            if "Cargo.toml" in files:
                res_dir = cur.resolve()
                if res_dir in seen_dirs:
                    continue
                seen_dirs.add(res_dir)
                mpath = cur / "Cargo.toml"
                try:
                    content = mpath.read_text(encoding="utf-8", errors="replace")
                    m_sec = _regex_mod.CARGO_PACKAGE_SECTION_RE.search(content)
                    if m_sec:
                        m_name = _regex_mod.CARGO_NAME_FIELD_RE.search(m_sec.group(1))
                        if m_name:
                            roots.append((res_dir, m_name.group(1).replace("-", "_")))
                except OSError:
                    pass
    roots.sort(key=lambda x: len(x[0].parts), reverse=True)
    graph._pkg_roots = roots


def package_roots(graph: Any) -> list[tuple[Path, str]]:
    if graph._pkg_roots is None:
        graph._refresh_package_roots()
    return list(graph._pkg_roots or ())


def crate_for_path(graph: Any, rel_path: str) -> str:
    if graph._pkg_roots is None:
        graph._refresh_package_roots()
    fpath = (graph.root / rel_path).resolve()
    for pkg_dir, import_name in graph._pkg_roots or ():
        if fpath.is_relative_to(pkg_dir):
            return import_name
    return "crate"


def manifest_for_path(graph: Any, rel_path: str) -> str:
    if graph._pkg_roots is None:
        graph._refresh_package_roots()
    fpath = (graph.root / rel_path).resolve()
    for pkg_dir, _ in graph._pkg_roots or ():
        mf = pkg_dir / "Cargo.toml"
        if fpath.is_relative_to(pkg_dir) and mf.is_file():
            return mf.relative_to(graph.root).as_posix()
    return "Cargo.toml"


def manifest_dir_for_path(graph: Any, rel_path: str) -> Path:
    if graph._pkg_roots is None:
        graph._refresh_package_roots()
    fpath = (graph.root / rel_path).resolve()
    for pkg_dir, _ in graph._pkg_roots or ():
        if fpath.is_relative_to(pkg_dir):
            return pkg_dir
    return graph.root


def collect_rs_files(graph: Any, exclude_tests: bool = True, max_file_bytes: int = _CFG.scan.max_scan_file_bytes) -> list[Path]:
    cache_key = (bool(exclude_tests), max_file_bytes)
    cached_list = graph._rs_files_cache.get(cache_key)
    if cached_list is not None:
        return list(cached_list)
    skip_dirs = _CKG_SKIP_DIRS | (_CKG_TEST_DIRS if exclude_tests else set())
    scan_roots, excluded = _workspace_scan_roots(graph.root)
    seen_files: set[Path] = set()
    out: list[Path] = []
    for base in scan_roots:
        for dirpath, dirs, files in os.walk(base, followlinks=False):
            cur = Path(dirpath)
            dirs[:] = sorted(
                d for d in dirs
                if d not in skip_dirs
                and not (cur / d).is_symlink()
                and not _path_is_excluded(cur / d, excluded)
            )
            for f in sorted(files):
                if not f.endswith(".rs"):
                    continue
                fpath = cur / f
                res_fp = fpath.resolve()
                if res_fp in seen_files:
                    continue
                if max_file_bytes is not None:
                    try:
                        if fpath.stat().st_size > max_file_bytes:
                            continue
                    except OSError:
                        continue
                seen_files.add(res_fp)
                out.append(res_fp)

    def _prio(p: Path):
        rel = p.relative_to(graph.root).as_posix()
        if rel.startswith("src/") or "/src/" in rel:
            return (0, rel)
        if "/" not in rel:
            return (1, rel)
        return (2, rel)

    out.sort(key=_prio)
    graph._rs_files_cache[cache_key] = list(out)
    return out


def get_parsed_file(graph: Any, fpath: Path) -> ParsedRustFile | None:
    resolved = fpath.resolve()
    if not resolved.is_file() or not resolved.is_relative_to(graph.root):
        return None
    try:
        st = resolved.stat()
        cached = graph._file_cache.get(resolved)
        if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
        source = resolved.read_bytes().decode("utf-8", errors="replace")
        rel = resolved.relative_to(graph.root).as_posix()
        parsed = parse_rust_file(source, rel)
        graph._file_cache[resolved] = (st.st_mtime_ns, st.st_size, parsed)
        return parsed
    except OSError:
        return None


def all_parsed(graph: Any, exclude_tests: bool = True) -> list[ParsedRustFile]:
    snap_cache = getattr(graph, "_parsed_snapshot_cache", None)
    if isinstance(snap_cache, dict) and exclude_tests in snap_cache:
        return list(snap_cache[exclude_tests])
    files = graph._collect_rs_files(exclude_tests=exclude_tests)
    res = []
    for f in files:
        pf = graph.get_parsed_file(f)
        if pf is not None:
            res.append(pf)
    if isinstance(snap_cache, dict):
        snap_cache[exclude_tests] = res
    return list(res)


def public_paths_for_item(graph: Any, item: dict[str, Any], all_files: list[ParsedRustFile]) -> list[str]:
    crate_name = graph.crate_for_path(item["path"])
    name = item["name"].removeprefix("r#")
    mod_path = item.get("module_path", "crate")
    paths: list[str] = []
    if item.get("vis") == "pub":
        direct = mod_path.replace("crate", crate_name, 1) if crate_name else mod_path
        paths.append(f"{direct}::{name}")
    for pf in all_files:
        pf_crate = graph.crate_for_path(pf.rel_path)
        for rx in pf.reexports:
            if rx.get("vis") != "pub":
                continue
            target = rx.get("target", "")
            exp_name = rx.get("exported_name", "")
            if exp_name == name or target.endswith(f"::{name}") or target == name:
                rx_mod = rx.get("module_path", "crate").replace("crate", pf_crate, 1)
                candidate = f"{rx_mod}::{exp_name}" if exp_name != "*" else target
                if candidate not in paths:
                    paths.append(candidate)
    return paths[:6]


def is_facade_file(pf: Any) -> bool:
    """Return True when a parsed Rust file is structurally a re-export facade rather than an impl module."""
    if pf is None:
        return False
    rel = str(getattr(pf, "rel_path", "") or "").replace("\\", "/")
    if Path(rel).name in ("lib.rs", "mod.rs"):
        return True
    reexports = [rx for rx in (getattr(pf, "reexports", ()) or ()) if not rx.get("is_test")]
    if not reexports:
        return False
    items = [
        it for it in (getattr(pf, "items", ()) or ())
        if not it.get("is_test") and it.get("kind") in ("fn", "struct", "enum", "trait", "type", "macro")
    ]
    body_cnt = sum(1 for it in items if it.get("has_body"))
    reexp_cnt = len(reexports)
    total_decls = reexp_cnt + len(items)
    if reexp_cnt >= 3 and body_cnt <= 1:
        return True
    return reexp_cnt >= 2 and total_decls > 0 and (reexp_cnt / total_decls) >= 0.75
