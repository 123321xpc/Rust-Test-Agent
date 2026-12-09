"""Sandbox workspace lifecycle, overlay context managers, git restoration, and unified patch building."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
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
_syntax = _loader.load_locate_module("patching/syntax_hygiene.py")
_cargo_support = _loader.load_locate_module("patching/cargo_support.py")

_CFG = _config_mod.DEFAULT_CONFIG
_remove_readonly = _syntax._remove_readonly
_rust_has_substantive_code = _syntax._rust_has_substantive_code
_touch_crate_entry_mtime = _syntax._touch_crate_entry_mtime
_normalize_rel_path = _cargo_support.normalize_rel_path


def _is_non_rust_fixture_dir(path: Path) -> bool:
    """Heuristically identify dense non-Rust asset/fixture subtrees without domain blacklists."""
    if (path / "Cargo.toml").is_file() or (path / "src").is_dir():
        return False
    non_rs_files = 0
    visited = 0
    stack: list[Path] = [path]
    while stack and visited < 120:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    visited += 1
                    name = entry.name
                    if name == "Cargo.toml" or name.endswith(".rs"):
                        return False
                    if entry.is_dir(follow_symlinks=False):
                        if name == "src":
                            return False
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        non_rs_files += 1
                    if visited >= 120:
                        break
        except OSError:
            return False
    return non_rs_files >= 32


def _copy_checkout_tree(src_root: Path, dst_root: Path) -> None:
    """Copy a non-git checkout while symlinking bulky non-Cargo fixture/vendor subtrees."""
    dst_root.mkdir(parents=True, exist_ok=True)
    for cur_dir, dirs, files in os.walk(src_root, followlinks=False):
        cur_p = Path(cur_dir)
        rel = cur_p.relative_to(src_root)
        out_dir = dst_root / rel
        out_dir.mkdir(parents=True, exist_ok=True)
        is_top = rel == Path(".")
        kept_dirs: list[str] = []
        for d in dirs:
            sp = cur_p / d
            tp = out_dir / d
            if d == ".git" or (is_top and d in ("target", ".cargo")):
                continue
            if sp.is_symlink():
                try:
                    os.symlink(os.readlink(sp), tp)
                    continue
                except (OSError, NotImplementedError):
                    pass
            if _is_non_rust_fixture_dir(sp):
                try:
                    os.symlink(sp, tp)
                    continue
                except (OSError, NotImplementedError):
                    pass
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        for f in files:
            sp = cur_p / f
            tp = out_dir / f
            if sp.is_symlink():
                try:
                    os.symlink(os.readlink(sp), tp)
                    continue
                except (OSError, NotImplementedError):
                    pass
            shutil.copy2(sp, tp, follow_symlinks=False)


def init_sandbox_workspace(state: Any, repo: Any, instance_id: str | None) -> None:
    """Create the isolated checkout directory (via git worktree, clone, or tree copy)."""
    state._temp = None
    state._custom_workspace = False
    state.instance_id = instance_id
    if instance_id and instance_id.strip():
        sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", instance_id.strip()).strip("_")
        env_root = _CFG.env.workspace_root()
        custom_root = Path(env_root) if env_root else (Path(tempfile.gettempdir()) / _CFG.env.default_workspace_subdir)
        base_dir = custom_root / sanitized
        try:
            if base_dir.exists():
                shutil.rmtree(base_dir, onerror=_remove_readonly)
            base_dir.mkdir(parents=True, exist_ok=True)
            state._workspace_dir = base_dir
            state.root = base_dir / _CFG.env.checkout_subdir
            state._custom_workspace = True
        except Exception:
            state._temp = tempfile.TemporaryDirectory(prefix=_CFG.env.temp_workspace_prefix)
            state.root = Path(state._temp.name) / _CFG.env.checkout_subdir
            state._custom_workspace = False
    else:
        state._temp = tempfile.TemporaryDirectory(prefix=_CFG.env.temp_workspace_prefix)
        state.root = Path(state._temp.name) / _CFG.env.checkout_subdir

    state._repo = Path(repo).resolve()
    state._is_worktree = False
    state._is_git = False

    if (state._repo / ".git").exists() and shutil.which("git"):
        try:
            subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=state._repo, capture_output=True, check=True,
            )
            wt_res = subprocess.run(
                ["git", "worktree", "add", "--detach", str(state.root), "HEAD"],
                cwd=state._repo, capture_output=True, text=True,
            )
            if wt_res.returncode == 0:
                state._is_worktree = True
                state._is_git = True
            else:
                clone_res = subprocess.run(
                    [
                        "git", "-c", "core.autocrlf=false", "clone",
                        "--local", "--no-hardlinks", str(state._repo), str(state.root),
                    ],
                    capture_output=True, text=True,
                )
                if clone_res.returncode == 0:
                    state._is_git = True
        except Exception:
            pass

    if not state._is_git:
        try:
            _copy_checkout_tree(state._repo, state.root)
            cargo_dir = state._repo / ".cargo"
            if cargo_dir.is_dir():
                dest_cargo = state.root / ".cargo"
                dest_cargo.mkdir(parents=True, exist_ok=True)
                for item in cargo_dir.iterdir():
                    dest_item = dest_cargo / item.name
                    if not dest_item.exists() and not dest_item.is_symlink():
                        if item.is_dir():
                            try:
                                dest_item.symlink_to(item.resolve())
                            except OSError:
                                pass
                        else:
                            try:
                                dest_item.write_bytes(item.read_bytes())
                            except OSError:
                                pass
        except Exception:
            if state._temp is not None:
                state._temp.cleanup()
            raise
    state._sandbox_init_mtime_ns = time.time_ns()
    state._initial_files = collect_initial_files(state.root, state._is_git)


def close_sandbox_workspace(state: Any) -> None:
    """Remove worktrees and temporary checkout directories created for PatchState."""
    if state._is_worktree:
        try:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(state.root)],
                cwd=state._repo, capture_output=True, timeout=_CFG.patching.git_worktree_cleanup_timeout_sec,
            )
            subprocess.run(
                ["git", "worktree", "prune"],
                cwd=state._repo, capture_output=True, timeout=_CFG.patching.git_worktree_cleanup_timeout_sec,
            )
        except Exception:
            pass
    if getattr(state, "_custom_workspace", False) and hasattr(state, "_workspace_dir"):
        try:
            shutil.rmtree(state._workspace_dir, onerror=_remove_readonly)
        except Exception:
            pass
    elif getattr(state, "_temp", None):
        try:
            state._temp.cleanup()
        except Exception:
            try:
                shutil.rmtree(state._temp.name, onerror=_remove_readonly)
            except Exception:
                pass


def collect_initial_files(root: Path, is_git: bool) -> frozenset[str]:
    """Capture the initial repository file inventory for untracked artifact detection."""
    root_dir = Path(root).resolve()
    if is_git and shutil.which("git"):
        try:
            res = subprocess.run(
                ["git", "ls-files", "-z"],
                cwd=root_dir,
                capture_output=True,
                timeout=15,
            )
            if res.returncode == 0:
                items = [
                    entry.decode("utf-8", errors="replace").replace("\\", "/").lstrip("./")
                    for entry in res.stdout.split(b"\x00")
                    if entry
                ]
                return frozenset(items)
        except (OSError, subprocess.SubprocessError):
            pass
    files: list[str] = []
    try:
        for cur_dir, dirs, filenames in os.walk(root_dir, followlinks=False):
            cur_p = Path(cur_dir)
            rel_dir = cur_p.relative_to(root_dir)
            if rel_dir == Path("."):
                dirs[:] = [d for d in dirs if d not in (".git", "target", ".cargo")]
            else:
                dirs[:] = [d for d in dirs if d != ".git"]
            for fname in filenames:
                rel_p = (rel_dir / fname) if rel_dir != Path(".") else Path(fname)
                files.append(rel_p.as_posix().lstrip("./"))
    except OSError:
        return frozenset()
    return frozenset(files)


def _repo_has_cargo_manifest(root: Path) -> bool:
    """Return True when the checkout contains at least one Cargo.toml manifest."""
    if (root / "Cargo.toml").is_file():
        return True
    try:
        for _cur_dir, dirs, filenames in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if d not in (".git", "target", ".cargo")]
            if "Cargo.toml" in filenames:
                return True
    except OSError:
        pass
    return False


def _collect_reference_corpus(
    state: Any,
    root: Path,
    exclude_rel: str,
    issue_contract: dict[str, Any] | None = None,
    issue_text: str = "",
) -> str:
    """Collect modified Rust/Cargo contents and issue text for artifact reference checks."""
    chunks: list[str] = []
    if issue_text:
        chunks.append(issue_text)
    if isinstance(issue_contract, dict):
        for key in ("target_paths", "terms", "mentioned_symbols"):
            vals = issue_contract.get(key)
            if isinstance(vals, (list, tuple, set)):
                chunks.extend(str(v) for v in vals if v)
    try:
        changed = state.changed_paths()
    except Exception:
        changed = []
    seen: set[str] = set()
    for cp in changed:
        rel_cp = Path(cp).as_posix().lstrip("./")
        if rel_cp == exclude_rel or rel_cp in seen:
            continue
        if cp.suffix == ".rs" or cp.name in ("Cargo.toml", "Cargo.lock", "build.rs"):
            seen.add(rel_cp)
            fp = root / cp
            if fp.is_file():
                chunks.append(fp.read_text(encoding="utf-8", errors="replace"))
    top_manifest = root / "Cargo.toml"
    if top_manifest.is_file() and "Cargo.toml" not in seen:
        chunks.append(top_manifest.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def _is_cargo_reachable_rust_file(root: Path, p_obj: Path, rel: str) -> bool:
    """Return True when a newly added .rs file is a Cargo entry target or referenced via mod/path/include!."""
    if p_obj.name in ("lib.rs", "main.rs", "build.rs"):
        return True
    if any(part in ("tests", "bin", "benches", "examples") for part in p_obj.parts[:-1]):
        return True
    mod_name = p_obj.parent.name if p_obj.name == "mod.rs" else p_obj.stem
    mod_re = re.compile(rf"\bmod\s+{re.escape(mod_name)}\b") if mod_name and mod_name != "." else None
    try:
        for cur_dir, dirs, filenames in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if d not in (".git", "target", ".cargo")]
            for fname in filenames:
                if not (fname.endswith(".rs") or fname == "Cargo.toml"):
                    continue
                fp = Path(cur_dir) / fname
                try:
                    cur_rel = fp.relative_to(root).as_posix().lstrip("./")
                except ValueError:
                    cur_rel = fname
                if cur_rel == rel:
                    continue
                try:
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if rel in txt or p_obj.name in txt or (mod_re is not None and mod_re.search(txt)):
                    return True
    except OSError:
        return True
    return False


def is_unreferenced_new_artifact(
    state: Any,
    p_obj: Path,
    *,
    issue_contract: dict[str, Any] | None = None,
    issue_text: str = "",
) -> bool:
    """Return True when a newly added untracked file is neither Cargo-reachable nor referenced."""
    rel = p_obj.as_posix().lstrip("./")
    if state.originals.get(p_obj) is not None:
        return False
    initial_files = getattr(state, "_initial_files", None)
    if isinstance(initial_files, (set, frozenset)) and rel in initial_files:
        return False
    if p_obj.name in ("Cargo.toml", "Cargo.lock", "build.rs"):
        return False
    root = state.root.resolve()
    if p_obj.suffix == ".rs":
        if not _repo_has_cargo_manifest(root):
            return False
        return not _is_cargo_reachable_rust_file(root, p_obj, rel)
    if p_obj.suffix == ".snap" and "snapshots" in p_obj.parts:
        return False
    corpus = _collect_reference_corpus(state, root, rel, issue_contract=issue_contract, issue_text=issue_text)
    return not (rel in corpus or p_obj.name in corpus)


def changed_paths(state: Any) -> list[Path]:
    with state._lock:
        root = state.root.resolve()
        changed = []
        for relative, original in state.originals.items():
            source = root / relative
            if source.is_file():
                cur_bytes = source.read_bytes()
                if original is None or cur_bytes != original[0]:
                    changed.append(relative)
            elif original is not None:
                changed.append(relative)
        return changed


def substantive_changed_paths(state: Any) -> list[Path]:
    """Return changed production paths that still contain meaningful work."""
    root = state.root.resolve()
    result = []
    for relative in state.changed_paths():
        target = root / relative
        if not target.is_file():
            continue
        original = state.originals.get(relative)
        if relative.suffix == ".rs":
            if _rust_has_substantive_code(target.read_text(encoding="utf-8", errors="replace")):
                result.append(relative)
        elif relative.name.lower() in {"readme.md", "changelog.md"} or relative.suffix.lower() in {".md", ".rst", ".txt"}:
            continue
        elif original is None or target.read_bytes() != original[0]:
            result.append(relative)
    return result


def snapshot_substantive_paths(snap: dict) -> list[Path]:
    """Return meaningful production paths represented by a snapshot."""
    result = []
    for relative, original in snap.get("originals", {}).items():
        data = snap.get("files", {}).get(relative)
        current = data[0] if data else None
        original_bytes = original[0] if original else None
        if current == original_bytes or current is None:
            continue
        if relative.suffix == ".rs":
            if _rust_has_substantive_code(current.decode("utf-8", errors="replace")):
                result.append(relative)
        elif relative.name.lower() in {"readme.md", "changelog.md"} or relative.suffix.lower() in {".md", ".rst", ".txt"}:
            continue
        else:
            result.append(relative)
    return result


def restore_non_original_git_tracked(
    state: Any,
    root: Path | None = None,
    *,
    preserve_paths: set[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Restore files dirtied outside self.originals (e.g. self-updating schema/snapshot tests)."""
    root_dir = (root or state.root).resolve()
    protected = {_normalize_rel_path(p.as_posix() if isinstance(p, Path) else p) for p in state.originals}
    protected.update(_normalize_rel_path(p) for p in (getattr(state, "_overlaid_lockfiles", None) or ()))
    protected.update(_normalize_rel_path(p) for p in (preserve_paths or ()) if p)

    if state._is_git and shutil.which("git"):
        try:
            diff_res = subprocess.run(
                ["git", "-c", "core.quotepath=false", "diff", "--name-only", "-z"],
                cwd=root_dir,
                capture_output=True,
                timeout=_CFG.patching.git_diff_timeout_sec,
            )
            if diff_res.returncode != 0 or not isinstance(diff_res.stdout, (bytes, bytearray)) or not diff_res.stdout:
                return []
            dirty = [
                _normalize_rel_path(raw.decode("utf-8", errors="replace"))
                for raw in diff_res.stdout.split(b"\x00")
                if raw
            ]
            to_restore = [
                rel for rel in dirty
                if rel and "\n" not in rel and "\r" not in rel and rel not in protected
            ]
            if not to_restore:
                return []
            subprocess.run(
                ["git", "checkout", "--", *to_restore],
                cwd=root_dir,
                capture_output=True,
                timeout=_CFG.patching.git_checkout_timeout_sec,
            )
            for rel in to_restore:
                _touch_crate_entry_mtime(root_dir, Path(rel))
            return to_restore
        except (OSError, subprocess.SubprocessError):
            return []

    repo_dir = getattr(state, "_repo", None)
    if not repo_dir or not repo_dir.is_dir():
        return []
    asset_dirs = _CFG.scan.dirty_asset_dirs
    prune_dirs = {".git", "target", ".cargo", "node_modules"}
    init_mtime_ns = int(getattr(state, "_sandbox_init_mtime_ns", 0) or 0)
    restored: list[str] = []
    try:
        for dirpath, dirnames, filenames in os.walk(root_dir):
            dirnames[:] = [d for d in dirnames if d not in prune_dirs]
            cur_dir = Path(dirpath)
            for fname in filenames:
                dst = cur_dir / fname
                if dst.is_symlink():
                    continue
                rel = dst.relative_to(root_dir).as_posix()
                if rel in protected:
                    continue
                parts = Path(rel).parts
                in_asset_dir = any(p in asset_dirs for p in parts[:-1])
                try:
                    dst_st = dst.stat()
                except OSError:
                    continue
                src = repo_dir / rel
                if src.is_file() and not src.is_symlink():
                    try:
                        src_st = src.stat()
                    except OSError:
                        continue
                    changed_since_init = bool(init_mtime_ns and dst_st.st_mtime_ns > init_mtime_ns)
                    if not (in_asset_dir or changed_since_init or dst_st.st_size != src_st.st_size):
                        continue
                    src_bytes = src.read_bytes()
                    if dst.read_bytes() != src_bytes:
                        dst.write_bytes(src_bytes)
                        dst.chmod(src_st.st_mode & 0o777)
                        os.utime(dst, None)
                        _touch_crate_entry_mtime(root_dir, Path(rel))
                        restored.append(rel)
                elif not src.exists() and dst.is_file():
                    if not in_asset_dir and not (init_mtime_ns and dst_st.st_mtime_ns > init_mtime_ns):
                        continue
                    dst.unlink()
                    restored.append(rel)
    except OSError:
        return restored
    return restored


def _write_or_unlink_bytes(
    root: Path,
    rel: Path,
    data: tuple[Any, ...] | None,
    *,
    is_text: bool = False,
    restore_mtime: bool = True,
    touch_crate: bool = True,
) -> None:
    fpath = root / rel
    if data is None:
        if fpath.is_file() or fpath.is_symlink():
            fpath.unlink()
    else:
        fpath.parent.mkdir(parents=True, exist_ok=True)
        if is_text and isinstance(data[0], str):
            fpath.write_text(data[0], encoding="utf-8", newline="")
        else:
            fpath.write_bytes(data[0])
        fpath.chmod(data[1])
        if restore_mtime:
            if len(data) >= 3 and data[2] is not None:
                try:
                    os.utime(fpath, ns=(data[2], data[2]))
                except Exception:
                    pass
        else:
            os.utime(fpath, None)
    if touch_crate:
        _touch_crate_entry_mtime(root, rel)


class WorkspaceOverlayContext:
    """RAII context manager for unpatched baseline comparisons."""

    @staticmethod
    @contextmanager
    def unpatched_baseline(
        state: Any,
        root: Path,
        *,
        prod_paths: list[Path] | None = None,
        restore_mtime_from_backup: bool = True,
        reset_mtime: bool = False,
        restore_git_tracked_on_exit: bool = False,
        preserve_paths: set[str] | tuple[str, ...] | None = None,
    ):
        """Temporarily revert production edits to originals, yielding on baseline, then restore."""
        target_paths = list(state.originals) if prod_paths is None else list(prod_paths)

        current_files: dict[Path, tuple[bytes, int, int] | None] = {}
        try:
            for rel in target_paths:
                fpath = root / rel
                if fpath.is_file():
                    st = fpath.stat()
                    current_files[rel] = (fpath.read_bytes(), st.st_mode, st.st_mtime_ns)
                else:
                    current_files[rel] = None
            for rel in target_paths:
                orig = state.originals.get(rel)
                fpath = root / rel
                if orig is None:
                    if fpath.is_file() or fpath.is_symlink():
                        fpath.unlink()
                else:
                    fpath.parent.mkdir(parents=True, exist_ok=True)
                    fpath.write_bytes(orig[0])
                    fpath.chmod(orig[1])
                    if reset_mtime:
                        os.utime(fpath, None)
                    _touch_crate_entry_mtime(root, rel)
            yield
        finally:
            if restore_git_tracked_on_exit:
                state._restore_non_original_git_tracked(root, preserve_paths=preserve_paths)
            for rel, data in current_files.items():
                _write_or_unlink_bytes(
                    root,
                    rel,
                    data,
                    restore_mtime=(restore_mtime_from_backup and not reset_mtime),
                    touch_crate=True,
                )


def build_patch(state: Any, paths: list[Path]) -> str:
    return state._build_patch_internal(paths, state.root.resolve())


def build_patch_internal(state: Any, paths: list[Path], root: Path) -> str:
    if state._is_git:
        try:
            posix_paths = [p.as_posix() for p in paths]
            for relative in paths:
                source = root / relative
                if state.originals.get(relative) is None and source.is_file():
                    subprocess.run(
                        ["git", "-c", "core.autocrlf=false", "add", "-N", "--force", "--", relative.as_posix()],
                        cwd=root, capture_output=True, check=True,
                    )
            diff = subprocess.run(
                [
                    "git", "-c", "core.autocrlf=false", "-c", "core.quotepath=false",
                    "diff", "--no-ext-diff", "--no-color", "--binary", "HEAD", "--", *posix_paths,
                ],
                cwd=root, capture_output=True, check=True,
            ).stdout.decode("utf-8")
            for relative in paths:
                if state.originals.get(relative) is None and (root / relative).is_file():
                    subprocess.run(
                        ["git", "reset", "-q", "--", relative.as_posix()],
                        cwd=root, capture_output=True,
                    )
            return diff
        except Exception:
            pass

    def git(directory, *args):
        return subprocess.run(
            ["git", "-c", "core.autocrlf=false", "-c", "core.quotepath=false", *args],
            cwd=directory, capture_output=True, check=True,
        ).stdout

    with tempfile.TemporaryDirectory(prefix=_CFG.env.temp_patch_prefix) as directory:
        work = Path(directory)
        git(work, "init", "-q")
        for relative in paths:
            original = state.originals[relative]
            if original is not None:
                destination = work / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(original[0])
                destination.chmod(original[1])
        git(work, "add", "--force", "--all")
        baseline = git(work, "write-tree").decode("ascii").strip()
        for relative in paths:
            original = state.originals[relative]
            source = root / relative
            destination = work / relative
            if not source.is_file():
                if destination.exists():
                    destination.unlink()
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(source.read_bytes())
                if original is not None:
                    destination.chmod(original[1])
        git(work, "add", "--force", "--all")
        return git(work, "diff", "--cached", "--no-ext-diff", "--no-color", "--binary", baseline).decode("utf-8")
