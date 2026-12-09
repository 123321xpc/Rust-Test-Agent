"""Cargo manifest inspection, lockfile overlaying, feature flags, and FS permission utilities."""

from __future__ import annotations

import importlib.util
import os
import re
import stat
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

_CFG = _config_mod.DEFAULT_CONFIG
_CARGO_PACKAGE_SECTION_RE = _regex_mod.CARGO_PACKAGE_SECTION_RE
_CARGO_NAME_FIELD_RE = _regex_mod.CARGO_NAME_FIELD_RE
_RUST_LINE_COMMENT_RE = _regex_mod.RUST_LINE_COMMENT_RE

_ENV_BLOCKER_PHRASES = (
    "modifying cargo.lock is prohibited",
    "failed to select a version",
    "perhaps a crate was updated and forgotten to be re-vendored",
    "failed to parse lock file",
    "lock file version",
    "lockfile version",
    "requires a newer cargo",
    "read-only file system",
    "failed to acquire package cache lock",
    "no matching package named",
    "attempting to make an http request, but --offline was specified",
)
_NO_STD_ATTR_RE = re.compile(r"#!\s*\[\s*(?:cfg_attr\s*\([^\]]*\bno_std\b|no_std\b)")
_WORKSPACE_HEADER_RE = re.compile(r"(?m)^\[workspace\]")
_PACKAGE_HEADER_RE = re.compile(r"(?m)^\[package\]")
_EXPLICIT_TARGET_HEADER_RE = re.compile(r"(?m)^(?:\[lib\]|\[\[bin\]\]|\[\[test\]\])")
_LIB_HEADER_RE = re.compile(r"(?m)^\[lib\]")
_BIN_SECTION_RE = re.compile(r"(?ms)^\[\[bin\]\](.*?)(?:^\[|\Z)")
_WORKSPACE_SECTION_RE = re.compile(r"(?ms)^\[workspace\]\s*(.*?)(?:^\[|\Z)")
_MEMBERS_ARRAY_RE = re.compile(r"(?m)^\s*members\s*=\s*\[(.*?)\]", re.DOTALL)
_EXCLUDE_ARRAY_RE = re.compile(r"(?m)^\s*exclude\s*=\s*\[(.*?)\]", re.DOTALL)
_QUOTED_ITEM_RE = re.compile(r"[\"']([^\"']+)[\"']")
_COMMAND_REF_RE = re.compile(r"\b(?:Command|cargo_bin|cargo)\b", re.IGNORECASE)
_STD_ONLY_USE_RE = re.compile(
    r"(?m)^\s*use\s+(?:std|core|alloc|tempfile|toml|serde|anyhow|regex|assert_cmd|predicates)\b[^;]*;"
)
_CRATE_IMPORT_USE_RE = re.compile(r"(?m)^\s*(?:use|extern\s+crate)\s+[A-Za-z_]\w*")
_SKIP_TEST_PREFIXES = ("test_verifier_probe",)
_CRATE_MTIME_SKIP_PARTS = ("tests", "benches", "examples", "target", ".git")


def is_env_dependency_blocker(text: str) -> bool:
    """Return True when Cargo failed due to lockfile/offline/environment issues rather than code under test."""
    low = (text or "").lower()
    return any(phrase in low for phrase in _ENV_BLOCKER_PHRASES)


def _overlay_cached_lockfiles(state_root: Path, instance_id: str | None) -> list[str]:
    """Copy harness-cached Cargo.lock files into sandbox checkout without adding them to originals/diffs."""
    iid = (instance_id or "").strip()
    if not iid:
        return []
    lock_root_env = os.environ.get("RUSTBENCH_LOCKFILES_DIR", "").strip()
    if lock_root_env:
        lock_root = Path(lock_root_env)
    else:
        cache_root = os.environ.get("RUSTBENCH_CARGO_CACHE_ROOT", "").strip()
        lock_root = (Path(cache_root) / "lockfiles") if cache_root else Path(_CFG.env.container_lockfiles_dir)
    instance_dir = lock_root / iid
    if not instance_dir.is_dir():
        return []
    root_res = state_root.resolve()
    copied: list[str] = []
    for cached_lock in sorted(instance_dir.rglob("Cargo.lock")):
        if not cached_lock.is_file():
            continue
        rel = cached_lock.relative_to(instance_dir)
        dest = (root_res / rel).resolve()
        if not dest.is_relative_to(root_res):
            continue
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(cached_lock.read_bytes())
            copied.append(rel.as_posix())
        except OSError:
            continue
    return copied


def _collect_crate_test_import_examples(manifest_dir: Path, limit: int = 8) -> list[str]:
    """Collect representative top-level `use` lines from crate tests (or src/lib.rs) for verifier_probe hints."""
    examples: list[str] = []
    seen: set[str] = set()
    tests_dir = manifest_dir / "tests"
    candidates: list[Path] = []
    if tests_dir.is_dir():
        for tf in sorted(tests_dir.glob("*.rs")):
            if tf.name.startswith(_SKIP_TEST_PREFIXES):
                continue
            candidates.append(tf)
            if len(candidates) >= 3:
                break
    if not candidates and (manifest_dir / "src" / "lib.rs").is_file():
        candidates.append(manifest_dir / "src" / "lib.rs")
    for fpath in candidates:
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")[:4000]
        except OSError:
            continue
        for ln in text.splitlines():
            s = ln.strip()
            if not s.startswith(("use ", "pub use ")) or s.startswith(("use super::", "use self::", "use crate::")):
                continue
            clean = s[:140]
            if clean not in seen:
                seen.add(clean)
                examples.append(clean)
                if len(examples) >= limit:
                    return examples
    return examples


def _manifest_declares_no_std(manifest: Path) -> bool:
    """Return True when the crate's lib.rs declares #![no_std] or cfg_attr(..., no_std)."""
    lib_rs = manifest.parent / "src" / "lib.rs"
    if not lib_rs.is_file():
        return False
    try:
        head = lib_rs.read_text(encoding="utf-8", errors="replace")[:8000]
    except OSError:
        return False
    cleaned = _RUST_LINE_COMMENT_RE.sub("", head)
    return bool(_NO_STD_ATTR_RE.search(cleaned))


def _manifest_has_targets(manifest_file: Path) -> bool:
    """Return False for placeholder workspace Cargo.toml files that lack src/ or [lib]/[[bin]]."""
    if not manifest_file.is_file():
        return False
    pkg_dir = manifest_file.parent
    if (pkg_dir / "src").is_dir():
        return True
    try:
        content = manifest_file.read_text(encoding="utf-8", errors="replace")
        if "[workspace]" in content or "[lib]" in content or "[[bin]]" in content:
            return True
    except Exception:
        pass
    return False


def _is_virtual_workspace_manifest(manifest_file: Path) -> bool:
    """Return True if manifest_file defines a Cargo [workspace] without a [package] or src/lib/bin target."""
    if not manifest_file.is_file():
        return False
    pkg_dir = manifest_file.parent
    if (pkg_dir / "src").is_dir():
        return False
    try:
        content = manifest_file.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return False
    has_workspace = bool(_WORKSPACE_HEADER_RE.search(content))
    has_package = bool(_PACKAGE_HEADER_RE.search(content))
    has_explicit_target = bool(_EXPLICIT_TARGET_HEADER_RE.search(content))
    return has_workspace and not has_package and not has_explicit_target


def _manifest_package_name(manifest_file: Path) -> str:
    """Return the [package] name declared by a manifest, or \"\"."""
    try:
        content = manifest_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    section = _CARGO_PACKAGE_SECTION_RE.search(content)
    if not section:
        return ""
    name = _CARGO_NAME_FIELD_RE.search(section.group(1))
    return name.group(1) if name else ""


def _workspace_layout_globs(workspace_manifest: Path) -> tuple[list[str], list[str]]:
    """Return `(members, exclude)` glob lists parsed from the root `[workspace]` section."""
    try:
        content = workspace_manifest.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], []
    sec_m = _WORKSPACE_SECTION_RE.search(content)
    if not sec_m:
        return [], []
    body = sec_m.group(1)
    members: list[str] = []
    for block in _MEMBERS_ARRAY_RE.findall(body):
        members.extend(_QUOTED_ITEM_RE.findall(block))
    excludes: list[str] = []
    for block in _EXCLUDE_ARRAY_RE.findall(body):
        excludes.extend(_QUOTED_ITEM_RE.findall(block))
    return members, excludes


def _workspace_excluded_paths(root: Path) -> set[Path]:
    """Expand `[workspace].exclude` entries in `root/Cargo.toml` to resolved paths."""
    ws_manifest = root / "Cargo.toml"
    if not ws_manifest.is_file():
        return set()
    _, exclude_globs = _workspace_layout_globs(ws_manifest)
    excluded: set[Path] = set()
    for pat in exclude_globs:
        clean = str(pat or "").strip().strip("/")
        if not clean:
            continue
        direct = (root / clean).resolve()
        if direct.exists():
            excluded.add(direct)
        for cand in root.glob(clean):
            try:
                excluded.add(cand.resolve())
            except OSError:
                continue
    return excluded


def _workspace_member_manifests(state: Any, workspace_manifest: Path) -> list[Path]:
    """Return member crate manifests of a virtual workspace, preferring crates that own tests.

    `cargo test --test=<name>` cannot run against a virtual workspace root, so a probe
    must target a member crate. Members that ship an integration test directory are
    preferred because they can host a temporary assertion module.
    """
    root = state.root.resolve()
    workspace_dir = workspace_manifest.parent
    globs, _ = _workspace_layout_globs(workspace_manifest)
    excluded = _workspace_excluded_paths(workspace_dir)
    members: list[Path] = []
    for pattern in globs:
        for candidate in sorted(workspace_dir.glob(pattern)):
            manifest = candidate / "Cargo.toml" if candidate.is_dir() else candidate
            if manifest.is_file():
                res_m = manifest.resolve()
                res_d = res_m.parent
                if any(res_d == ex or res_d.is_relative_to(ex) for ex in excluded):
                    continue
                members.append(res_m)
    if not members:
        for manifest in sorted(root.glob("**/Cargo.toml")):
            if any(part in (".git", "target") for part in manifest.parts):
                continue
            res_m = manifest.resolve()
            if res_m == workspace_manifest.resolve():
                continue
            if any(res_m.parent == ex or res_m.parent.is_relative_to(ex) for ex in excluded):
                continue
            if _is_virtual_workspace_manifest(manifest):
                continue
            members.append(res_m)
    with_tests = [m for m in members if (m.parent / "tests").is_dir()]
    return with_tests or members


def _touch_crate_entry_mtime(root: Path, rel_path: Path) -> None:
    """Refresh mtime on nearest crate entry (.rs) without changing bytes so include_dir!/include_str! rebuilds."""
    if rel_path.suffix == ".rs" or any(p in _CRATE_MTIME_SKIP_PARTS for p in rel_path.parts):
        return
    cur = (root / rel_path).parent
    while cur != root.parent:
        if (cur / "Cargo.toml").is_file():
            for candidate in (cur / "src" / "lib.rs", cur / "src" / "main.rs", cur / "build.rs"):
                if candidate.is_file():
                    try:
                        os.utime(candidate, None)
                    except OSError:
                        pass
                    return
            break
        cur = cur.parent


def _append_cargo_feature_flags(command: list[str], config: dict | None = None) -> None:
    config = config or {}
    if config.get("features"):
        command.append("--features=" + ",".join(config["features"]))
    use_all_features = _CFG.env.all_features_enabled()
    if config.get("all_features") or (use_all_features and not config.get("no_default_features")):
        command.append("--all-features")
    if config.get("no_default_features"):
        command.append("--no-default-features")
    if config.get("target"):
        command.append(f"--target={config['target']}")


def _remove_readonly(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass
