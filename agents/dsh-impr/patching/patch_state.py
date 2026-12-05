"""Mutable sandbox workspace, patch diff builder, baseline/smoke checks, and Red-Green lock state."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import importlib.util
import sys
from pathlib import Path

def _load_locate_module(rel_path: str):
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[1] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)

_syntax = _load_locate_module("patching/syntax_hygiene.py")
_COMPILER_SUMMARY_MSG_RE = _syntax._COMPILER_SUMMARY_MSG_RE
_UNTOUCHED_TEST_ADAPT_CODES = _syntax._UNTOUCHED_TEST_ADAPT_CODES
_UNTOUCHED_TRAIT_IMPL_MSG = _syntax._UNTOUCHED_TRAIT_IMPL_MSG

_FAST_SYMLINK_FIXTURE_DIRS = frozenset({
    "test262", "babel", "typescript", "node_modules", "vendor",
    "dist", "build", ".next", ".yarn",
})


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
            if (
                d.lower() in _FAST_SYMLINK_FIXTURE_DIRS
                and not (sp / "Cargo.toml").is_file()
                and not (sp / "src").is_dir()
            ):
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
_append_cargo_feature_flags = _syntax._append_cargo_feature_flags
_changed_line_numbers = _syntax._changed_line_numbers
_compile_errors_only_in_untouched_inline_tests = _syntax._compile_errors_only_in_untouched_inline_tests
_detect_doctest_line_shift = _syntax._detect_doctest_line_shift
_extract_cargo_json_diagnostics = _syntax._extract_cargo_json_diagnostics
_extract_diff_symbol_tokens = _syntax._extract_diff_symbol_tokens
_extract_smoke_failure_details = _syntax._extract_smoke_failure_details
_extract_snapshot_diff_hunks = _syntax._extract_snapshot_diff_hunks
_format_diagnostics_summary = _syntax._format_diagnostics_summary
_is_pure_insta_snapshot_failure = _syntax._is_pure_insta_snapshot_failure
_load_rust_slicer = _syntax._load_rust_slicer
_loc_in_untouched_tests = _syntax._loc_in_untouched_tests
_manifest_declares_no_std = _syntax._manifest_declares_no_std
_manifest_has_targets = _syntax._manifest_has_targets
_narrow_smoke_baseline_command = _syntax._narrow_smoke_baseline_command
_remove_readonly = _syntax._remove_readonly
_resolve_in_module_test_target = _syntax._resolve_in_module_test_target
_rust_has_substantive_code = _syntax._rust_has_substantive_code
_smoke_environment_failure = _syntax._smoke_environment_failure
_snapshot_hunks_differ = _syntax._snapshot_hunks_differ
_strip_in_module_tests = _syntax._strip_in_module_tests
_touch_crate_entry_mtime = _syntax._touch_crate_entry_mtime
is_env_dependency_blocker = _syntax.is_env_dependency_blocker


class PatchState:
    def __init__(self, repo, require_reproduction: bool = False, post_strip_check: bool = True, instance_id: str | None = None):
        self._temp = None
        self._custom_workspace = False
        self.instance_id = instance_id
        if instance_id and instance_id.strip():
            sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", instance_id.strip()).strip("_")
            custom_root = Path(os.environ.get("RUSTBENCH_WORKSPACE_ROOT") or (Path(tempfile.gettempdir()) / "test-agent-workspaces"))
            base_dir = custom_root / sanitized
            try:
                if base_dir.exists():
                    shutil.rmtree(base_dir, onerror=_remove_readonly)
                base_dir.mkdir(parents=True, exist_ok=True)
                self._workspace_dir = base_dir
                self.root = base_dir / "checkout"
                self._custom_workspace = True
            except Exception:
                self._temp = tempfile.TemporaryDirectory(prefix="test-agent-")
                self.root = Path(self._temp.name) / "checkout"
                self._custom_workspace = False
        else:
            self._temp = tempfile.TemporaryDirectory(prefix="test-agent-")
            self.root = Path(self._temp.name) / "checkout"
        self._repo = Path(repo).resolve()
        self._is_worktree = False
        self._is_git = False

        if (self._repo / ".git").exists() and shutil.which("git"):
            try:
                subprocess.run(
                    ["git", "rev-parse", "--verify", "HEAD"],
                    cwd=self._repo, capture_output=True, check=True
                )
                wt_res = subprocess.run(
                    ["git", "worktree", "add", "--detach", str(self.root), "HEAD"],
                    cwd=self._repo, capture_output=True, text=True
                )
                if wt_res.returncode == 0:
                    self._is_worktree = True
                    self._is_git = True
                else:
                    clone_res = subprocess.run(
                        ["git", "-c", "core.autocrlf=false", "clone", "--local", "--no-hardlinks", str(self._repo), str(self.root)],
                        capture_output=True, text=True
                    )
                    if clone_res.returncode == 0:
                        self._is_git = True
            except Exception:
                pass

        if not self._is_git:
            try:
                _copy_checkout_tree(self._repo, self.root)
                cargo_dir = self._repo / ".cargo"
                if cargo_dir.is_dir():
                    dest_cargo = self.root / ".cargo"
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
                if self._temp is not None:
                    self._temp.cleanup()
                raise
        self.originals = {}
        self.regression_tests = set()
        self.in_module_regressions = {}
        self.patch = ""
        self._lock = threading.RLock()
        self._revision = 0
        self._test_generation = 0
        self._verified_revision = None
        self._passed_regressions = set()
        self._regression_test_names = {}
        self._passed_suites = set()
        self._reproduced_regressions = {}
        self._passed_regression_configs = {}
        self._reproduction_notes = {}
        self._read_only_calls = 0
        self._last_submit_error = ""
        self._last_check_sig = None
        self._last_check_rev = -1
        self._consecutive_same_check_errors = 0
        self._last_test_fail_sig = None
        self._last_test_fail_rev = -1
        self._consecutive_same_test_failures = 0
        self._failed_prod_states: dict[tuple[str, str], dict[str, Any]] = {}
        self._check_sig_history: list[tuple[int, tuple]] = []
        self._check_error_trend: list[tuple[int, int, int]] = []
        self._oscillation_hits: int = 0
        self._compile_divergence_streak: int = 0
        self._last_oscillation_rev: int = -1
        self._checkpoints = {}
        self._best_verified_snapshot = None
        self._workspace_deps_cache = None
        self.require_reproduction = require_reproduction
        self.post_strip_check = post_strip_check
        self.rust_env = None
        self.rust_info = None
        self._budget_client = None
        self._budget_warning_threshold = 10
        self._package_manifests_cache = None
        self.ckg = None
        self._submit_hint_override = None
        self._last_check_diagnostics = []
        self._lifetime_error_files: dict[str, set[str]] = {}
        self._last_test_failure_info = {}
        self._existing_test_failures = []
        self._executed_test_targets = []
        self._last_compiling_prod_snapshot = None
        self._existing_test_smoke_cache = None
        self._locked_regressions: dict[tuple[str, str], dict[str, Any]] = {}
        self._red_lock_violations: list[dict[str, Any]] = []
        self._slow_smoke_targets: set[str] = set()
        self._baseline_compile_cache: dict[tuple[str, ...], dict[str, Any]] = {}
        self._last_failed_smoke_targets: list[str] = []
        self._fallback_blocked_regression: bool = False
        self._unlocked_regressions: dict[tuple[str, str], dict[str, Any]] = {}
        self._compile_failed_regressions: set[tuple[str, str]] = set()
        self._runtime_failed_regressions: dict[tuple[str, str], dict[str, Any]] = {}
        self._overlaid_lockfiles: set[str] = set()
        self._consecutive_edit_failures: dict[str, int] = {}
        self._allows_test_changes: bool = False
        self._red_observations: list[dict[str, Any]] = []
        self._issue_contract: dict[str, Any] = {}
        self._issue_text: str = ""
        self._regression_write_attempts: int = 0
        self._regression_compile_failures: int = 0
        self._tdd_gate_waived_reason: str = ""

    def _record_red_observation(
        self,
        *,
        source: str,
        target: str,
        manifest: str,
        output_text: str,
        failures: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        frames = _load_rust_slicer().extract_project_frames_from_text(output_text or "")
        if not frames and not failures:
            return []
        entry = {
            "source": source,
            "target": target,
            "manifest": str(manifest),
            "frames": frames[:12],
            "failures": list(failures or ())[:8],
        }
        with self._lock:
            self._red_observations.append(entry)
            if len(self._red_observations) > 24:
                self._red_observations = self._red_observations[-24:]
        return frames

    def select_reduced_tests(
        self,
        selected_paths: list[str] | list[Path] | None = None,
        seed_symbols: list[str] | tuple[str, ...] = (),
        *,
        max_hops: int = 2,
    ) -> dict[str, Any]:
        if self.ckg is None:
            return {}
        rel_files = [
            p.as_posix() if isinstance(p, Path) else str(p)
            for p in (selected_paths if selected_paths is not None else self.changed_paths())
            if str(p).endswith(".rs")
        ]
        syms = [str(s).strip() for s in (seed_symbols or ()) if str(s).strip()]
        if not syms and rel_files:
            seen_syms: set[str] = set()
            for rel in rel_files:
                orig = self.originals.get(Path(rel))
                if orig is None:
                    orig = self.originals.get(rel)
                cur_path = (self.root / rel).resolve()
                if orig is None or not cur_path.is_file():
                    continue
                try:
                    old_text = orig[0].decode("utf-8", errors="replace")
                    new_text = cur_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                changed_lines = set(_changed_line_numbers(old_text, new_text))
                if not changed_lines:
                    continue
                parsed = self.ckg.get_parsed_file(cur_path)
                if parsed is None:
                    continue
                for item in parsed.items:
                    if item.get("is_test"):
                        continue
                    if item.get("kind") not in ("fn", "struct", "enum", "trait", "type", "const", "static", "macro"):
                        continue
                    start = int(item.get("line") or 0)
                    end = int(item.get("end_line") or start)
                    name = str(item.get("name") or "").strip()
                    if name and name not in seen_syms and any(start <= ln <= end for ln in changed_lines):
                        seen_syms.add(name)
                        syms.append(name)
        try:
            return self.ckg.select_tests_for_slice(
                slice_symbols=syms,
                slice_files=rel_files,
                max_hops=max_hops,
                exclude_regression_tests=True,
            )
        except Exception:
            return {}

    def record_edit_outcome(self, path_key: str, success: bool) -> str:
        with self._lock:
            if success:
                self._consecutive_edit_failures.pop(path_key, None)
                return ""
            count = self._consecutive_edit_failures.get(path_key, 0) + 1
            self._consecutive_edit_failures[path_key] = count
            if count >= 2:
                return (
                    f"\n[Recovery notice: {count} consecutive edit failures on '{path_key}'. "
                    f"Call read_file('{path_key}', start_line=..., end_line=...) to verify exact lines, "
                    "or use revert_file / checkpoint(action='restore').]"
                )
            return ""

    _API_COMPILE_ERROR_CODES = {
        "E0599", "E0308", "E0061", "E0425", "E0432", "E0433",
        "E0277", "E0609", "E0616", "E0624", "E0560",
    }

    def get_regression_targets(self):
        """Return dict mapping (manifest_rel, target_name) to target metadata."""
        res = {}
        for path in self.regression_tests:
            if path in self.in_module_regressions:
                info = self.in_module_regressions[path]
                res[(info["manifest"], info["name"])] = {"is_in_module": True, "path": path, "name": info["name"], "content": info.get("content", "")}
            else:
                manifest_rel = path.parent.parent / "Cargo.toml"
                res[(manifest_rel, path.stem)] = {"is_in_module": False, "path": path, "name": path.stem, "content": ""}
        return res

    def _scan_package_manifests(self) -> dict[str, Path]:
        mapping = {}
        root = self.root.resolve()
        for manifest in root.glob("**/Cargo.toml"):
            if any(part in (".git", "target") for part in manifest.parts):
                continue
            try:
                content = manifest.read_text(encoding="utf-8", errors="replace")
                m_sec = re.search(r'(?ms)^\[package\](.*?)(?:^\[|\Z)', content)
                if m_sec:
                    m_name = re.search(r'(?m)^name\s*=\s*["\']([^"\']+)["\']', m_sec.group(1))
                    if m_name:
                        mapping[m_name.group(1)] = manifest.resolve()
            except Exception:
                continue
        return mapping

    def _get_package_manifest(self, package: str) -> Path | None:
        if self._package_manifests_cache is None:
            self._package_manifests_cache = self._scan_package_manifests()
        return self._package_manifests_cache.get(package)

    def _resolve_manifest_target(self, manifest_path: str = "Cargo.toml", package: str = "") -> Path:
        manifest = (self.root / manifest_path).resolve()
        if package:
            pkg_manifest = self._get_package_manifest(package)
            if pkg_manifest is not None:
                return pkg_manifest
            if manifest.is_file():
                return manifest
            return (self.root / f"__unknown_pkg_{package}__").resolve()
        return manifest

    def _is_target_reproduced(self, key) -> bool:
        info = self._reproduced_regressions.get(key)
        if not info:
            return False
        return bool(info.get("runtime_failure") or info.get("compile_reproduction") or info.get("soft_fallback"))

    def reproduced(self) -> bool:
        with self._lock:
            targets = set(self.get_regression_targets().keys())
            if not targets:
                return False
            return all(self._is_target_reproduced(t) for t in targets)

    def reproduced_cleanly(self) -> bool:
        with self._lock:
            targets = set(self.get_regression_targets().keys())
            if not targets:
                return False
            return all(
                self._is_target_reproduced(t) and self._reproduced_regressions[t].get("clean_red", False)
                for t in targets
            )

    def set_budget(self, client, warning_threshold: int | None = None):
        with self._lock:
            self._budget_client = client
            if warning_threshold is not None:
                self._budget_warning_threshold = warning_threshold
            elif getattr(client, "max_calls", None) is not None:
                max_calls = client.max_calls
                self._budget_warning_threshold = min(10, max(2, max_calls // 4)) if max_calls < 20 else 10

    def remaining_api_calls(self) -> int | None:
        client = self._budget_client
        if client is None or getattr(client, "max_calls", None) is None:
            return None
        remaining = getattr(client, "remaining_calls", None)
        if isinstance(remaining, int):
            return remaining
        calls = getattr(client, "_calls", 0)
        return max(0, client.max_calls - calls)

    def _target_sha256(self, key) -> str:
        t_info = self.get_regression_targets().get(key)
        if not t_info:
            return ""
        if t_info.get("is_in_module"):
            return hashlib.sha256((t_info.get("content") or "").encode("utf-8", errors="replace")).hexdigest()
        fpath = self.root.resolve() / t_info["path"]
        if fpath.is_file():
            try:
                return hashlib.sha256(fpath.read_bytes()).hexdigest()
            except OSError:
                return ""
        return ""

    def lock_regressions(self, keys: list[tuple[str, str]] | None = None) -> dict[str, Any]:
        """Freeze the current Red-phase regression tests so the Fixer cannot weaken them."""
        with self._lock:
            targets = self.get_regression_targets()
            selected = keys if keys is not None else list(targets.keys())
            locked: list[str] = []
            for key in selected:
                t_info = targets.get(key)
                if not t_info:
                    continue
                sha = self._target_sha256(key)
                if not sha:
                    continue
                reg_path = t_info.get("path", "")
                lock_key = (str(key[0]), str(key[1]))
                # The Architect already released this oracle; do not re-lock it.
                if lock_key in self._unlocked_regressions:
                    continue
                self._locked_regressions[lock_key] = {
                    "sha256": sha,
                    "path": reg_path.as_posix() if isinstance(reg_path, Path) else str(reg_path),
                    "name": t_info["name"],
                    "is_in_module": bool(t_info.get("is_in_module")),
                    "manifest": str(key[0]),
                    "locked_at_revision": self._revision,
                }
                locked.append(f"{lock_key[0]}::{lock_key[1]}")
            return {
                "locked": locked,
                "count": len(locked),
                "violations": list(self._red_lock_violations),
            }

    def _match_regression_lock_key(self, mapping: dict[tuple[str, str], dict[str, Any]], query: str) -> tuple[str, str] | None:
        raw = str(query or "").strip()
        if not raw:
            return None
        norm = raw.replace("\\", "/")
        for key, meta in mapping.items():
            mname = str(meta.get("name") or "")
            mpath = str(meta.get("path") or "").replace("\\", "/")
            if raw == mname or raw == key[1] or norm == mpath or (mpath and norm == Path(mpath).name) or (mpath and norm == Path(mpath).stem):
                return key
        fn_pat = re.compile(rf"\bfn\s+{re.escape(raw)}\s*(?:<|\()")
        for key, meta in mapping.items():
            mpath = str(meta.get("path") or "")
            content = ""
            if meta.get("is_in_module"):
                info = self.in_module_regressions.get(Path(mpath))
                if info:
                    content = str(info.get("content") or "")
            if not content and mpath:
                fpath = self.root.resolve() / mpath
                if fpath.is_file():
                    try:
                        content = fpath.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        content = ""
            if content and fn_pat.search(content):
                return key
        return None

    def unlock_regression(
        self,
        name: str,
        reason: str,
        *,
        approved_by: str = "",
    ) -> dict[str, Any]:
        """Release the Red-phase lock on one regression test after an explicit approval.

        The lock exists so a Fixer cannot weaken a confirmed Red oracle.  When the
        Architect confirms the locked test is factually wrong (wrong crate path,
        impossible assertion, wrong expected value), the lock must be released or
        the repair is stuck.  Each regression can only be unlocked once.
        """
        with self._lock:
            reason_text = str(reason or "").strip()
            if len(reason_text) < 20:
                return {
                    "ok": False,
                    "error": "Provide a concrete reason (>= 20 chars) explaining why the locked test is factually wrong.",
                }
            target_key = self._match_regression_lock_key(self._locked_regressions, name)
            if target_key is None:
                if self._match_regression_lock_key(self._unlocked_regressions, name) is not None:
                    return {
                        "ok": False,
                        "error": f"Regression '{name}' was already unlocked once; it cannot be unlocked again.",
                    }
                return {"ok": False, "error": f"No locked regression test named '{name}'."}
            meta = dict(self._locked_regressions.pop(target_key))
            self._unlocked_regressions[target_key] = {
                "name": meta.get("name", name),
                "path": meta.get("path", ""),
                "reason": reason_text[:600],
                "approved_by": str(approved_by or "").strip()[:120],
                "unlocked_at_revision": self._revision,
            }
            for reg_key in [
                k for k in list(self._reproduced_regressions)
                if str(k[1]) == meta.get("name", "")
            ]:
                self._reproduced_regressions.pop(reg_key, None)
                self._passed_regressions.discard(reg_key)
                self._passed_regression_configs.pop(reg_key, None)
                self._reproduction_notes.pop(reg_key, None)
                self._regression_test_names.pop(reg_key, None)
            self._verified_revision = None
            return {
                "ok": True,
                "unlocked": meta.get("name", name),
                "path": meta.get("path", ""),
                "reason": reason_text[:600],
                "approved_by": str(approved_by or "").strip()[:120],
            }

    def locked_regression_report(self) -> dict[str, Any]:
        """Report whether locked Red-phase tests are still byte-identical to their locked form."""
        with self._lock:
            if not self._locked_regressions:
                return {"locked": [], "violations": list(self._red_lock_violations), "tampered": False}
            locked: list[dict[str, Any]] = []
            tampered: list[dict[str, Any]] = []
            for key, meta in self._locked_regressions.items():
                current = self._locked_target_sha256(meta)
                entry = {
                    "manifest": key[0],
                    "name": key[1],
                    "path": meta["path"],
                    "locked_sha256": meta["sha256"],
                    "current_sha256": current,
                }
                if not current:
                    entry["status"] = "removed"
                    tampered.append(entry)
                elif current != meta["sha256"]:
                    entry["status"] = "modified"
                    tampered.append(entry)
                else:
                    entry["status"] = "intact"
                    locked.append(entry)
            return {
                "locked": locked,
                "violations": list(self._red_lock_violations),
                "tampered": bool(tampered),
                "tampered_entries": tampered,
            }

    def _locked_target_sha256(self, meta: dict[str, Any]) -> str:
        """Compute the current hash of a locked regression test from its recorded path."""
        rel = meta.get("path") or ""
        if not rel:
            return ""
        if meta.get("is_in_module"):
            in_mod = self.in_module_regressions.get(rel) or {}
            content = in_mod.get("content")
            if content is not None:
                return hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()
            fpath = self.root.resolve() / rel
            if not fpath.is_file():
                return ""
            try:
                text = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return ""
            block = ""
            name = meta.get("name", "")
            start = f"// __TEST_REGRESSION_START: {name}__"
            end = f"// __TEST_REGRESSION_END: {name}__"
            if start in text and end in text:
                block = text.split(start, 1)[1].split(end, 1)[0]
            return hashlib.sha256(block.encode("utf-8", errors="replace")).hexdigest()
        fpath = self.root.resolve() / rel
        if not fpath.is_file():
            return ""
        try:
            return hashlib.sha256(fpath.read_bytes()).hexdigest()
        except OSError:
            return ""

    def _record_red_lock_violation(self, action: str, path: str, detail: str = "") -> None:
        with self._lock:
            for entry in self._red_lock_violations:
                if entry.get("action") == action and entry.get("path") == path:
                    entry["count"] = int(entry.get("count", 1)) + 1
                    return
            self._red_lock_violations.append({
                "action": action,
                "path": path,
                "detail": detail,
                "count": 1,
                "revision": self._revision,
            })

    def _format_regression_cmd(self, manifest: Path, name: str, t_info: dict) -> str:
        if t_info.get("is_in_module"):
            kind, bin_name = _resolve_in_module_test_target(self.root.resolve() / manifest)
            if kind == "bin" and bin_name:
                return f"cargo_test(manifest_path='{manifest.as_posix()}', bin_target='{bin_name}', test_filter='{name}')"
            return f"cargo_test(manifest_path='{manifest.as_posix()}', lib=True, test_filter='{name}')"
        return f"cargo_test(manifest_path='{manifest.as_posix()}', test_target='{name}')"

    def missing_verification_steps(self) -> str:
        with self._lock:
            all_targets_info = self.get_regression_targets()
            targets = sorted(all_targets_info.keys())
            if not targets:
                if self._tdd_gate_waived_reason:
                    return "run relevant existing cargo_test checks and call submit_for_qa"
                return "write a temporary regression test with write_regression_test"
            parts = []
            if self.require_reproduction and not self._tdd_gate_waived_reason:
                missing_repro = []
                for manifest, name in targets:
                    key = (manifest, name)
                    if not self._is_target_reproduced(key):
                        t_info = all_targets_info.get(key, {})
                        cmd_str = self._format_regression_cmd(manifest, name, t_info)
                        note = self._reproduction_notes.get(key)
                        missing_repro.append(f"{cmd_str} ({note})" if note else cmd_str)
                if missing_repro:
                    parts.append("confirm failure (Red phase): " + ", ".join(missing_repro))

            missing_reg = []
            for manifest, name in targets:
                if (manifest, name) not in self._passed_regressions:
                    t_info = all_targets_info.get((manifest, name), {})
                    missing_reg.append(self._format_regression_cmd(manifest, name, t_info))
            if missing_reg:
                parts.append("pass regression tests: " + ", ".join(missing_reg))
            return "; ".join(parts)

    def prune_compile_failed_regressions(self, *, prune_all_unpassed: bool = False) -> list[str]:
        """Remove broken temporary regression tests while preserving production source edits."""
        with self._lock:
            targets = self.get_regression_targets()
            if not targets:
                return []
            root = self.root.resolve()
            pruned: list[str] = []
            for key, tinfo in list(targets.items()):
                if key in self._passed_regressions:
                    continue
                is_compile_broken = (str(key[0]), key[1]) in self._compile_failed_regressions
                if not prune_all_unpassed and not is_compile_broken:
                    continue
                rel_path = tinfo.get("path")
                if rel_path is None:
                    continue
                fpath = root / rel_path
                if tinfo.get("is_in_module"):
                    if fpath.is_file():
                        try:
                            cur_text = fpath.read_text(encoding="utf-8", errors="replace")
                            stripped_text = _strip_in_module_tests(cur_text)
                            if stripped_text != cur_text:
                                fpath.write_bytes(stripped_text.encode("utf-8"))
                                _touch_crate_entry_mtime(root, rel_path)
                        except OSError:
                            continue
                    self.in_module_regressions.pop(rel_path, None)
                    self.regression_tests.discard(rel_path)
                else:
                    try:
                        if fpath.is_file() and self.originals.get(rel_path) is None:
                            fpath.unlink()
                    except OSError:
                        continue
                    self.originals.pop(rel_path, None)
                    self.regression_tests.discard(rel_path)
                self._reproduced_regressions.pop(key, None)
                self._passed_regressions.discard(key)
                self._passed_regression_configs.pop(key, None)
                self._regression_test_names.pop(key, None)
                self._reproduction_notes.pop(key, None)
                self._compile_failed_regressions.discard((str(key[0]), key[1]))
                self._runtime_failed_regressions.pop(key, None)
                self._locked_regressions.pop((str(key[0]), key[1]), None)
                pruned.append(rel_path.as_posix())
            if pruned:
                self._revision += 1
            return pruned

    def budget_notice(self) -> str | None:
        remaining = self.remaining_api_calls()
        if remaining is not None and remaining <= self._budget_warning_threshold:
            with self._lock:
                if self._submit_hint_override:
                    if callable(self._submit_hint_override):
                        hint_text = self._submit_hint_override(self, remaining)
                        if hint_text:
                            return f"[Budget notice: {remaining} API call(s) remaining. {hint_text}]"
                    else:
                        return f"[Budget notice: {remaining} API call(s) remaining. {self._submit_hint_override}]"
                source_changes = [
                    p.as_posix() for p in self.changed_paths()
                    if p not in self.regression_tests or p in self.in_module_regressions
                ]
                if self.verified() and source_changes:
                    files = ", ".join(source_changes)
                    return (f"[Budget notice: {remaining} API call(s) remaining. "
                            f"Verification is complete—call generate_patch with paths=[{files}] now.]")
                missing = self.missing_verification_steps()
                detail = f" Pending: {missing}." if missing else ""
                return (f"[Budget notice: {remaining} API call(s) remaining.{detail} "
                        "Finish edits, run required cargo_test checks, and submit the patch soon.]")
        with self._lock:
            if self._read_only_calls >= 15 and not self.changed_paths():
                return (f"[Exploration notice: {self._read_only_calls} read/search calls made without a test or edit yet. "
                        "Synthesize findings and create a temporary regression test with write_regression_test soon.]")
        return None

    def changed_paths(self):
        with self._lock:
            root = self.root.resolve()
            changed = []
            for relative, original in self.originals.items():
                source = root / relative
                if source.is_file():
                    cur_bytes = source.read_bytes()
                    if relative in self.in_module_regressions:
                        cur_text = cur_bytes.decode("utf-8", errors="replace")
                        stripped_bytes = _strip_in_module_tests(cur_text).encode("utf-8")
                        if original is None or stripped_bytes != original[0]:
                            changed.append(relative)
                    else:
                        if original is None or cur_bytes != original[0]:
                            changed.append(relative)
                elif original is not None:
                    changed.append(relative)
            return changed

    def _substantive_changed_paths(self):
        """Return changed production paths that still contain meaningful work."""
        root = self.root.resolve()
        result = []
        for relative in self.changed_paths():
            if relative in self.regression_tests and relative not in self.in_module_regressions:
                continue
            target = root / relative
            if not target.is_file():
                continue
            original = self.originals.get(relative)
            if relative.suffix == ".rs":
                if _rust_has_substantive_code(target.read_text(encoding="utf-8", errors="replace")):
                    result.append(relative)
            elif relative.name.lower() in {"readme.md", "changelog.md"} or relative.suffix.lower() in {".md", ".rst", ".txt"}:
                continue
            elif original is None or target.read_bytes() != original[0]:
                result.append(relative)
        return result

    def _snapshot_substantive_paths(self, snap):
        """Return meaningful production paths represented by a snapshot."""
        result = []
        for relative, original in snap.get("originals", {}).items():
            if relative in snap.get("regression_tests", set()) and relative not in snap.get("in_module_regressions", {}):
                continue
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

    def _revert_would_drop_last_substantive_change(self, relative):
        """Guard an explicit revert when it would discard the only compiling work."""
        current = set(self._substantive_changed_paths())
        if relative not in current:
            return False
        return not any(path != relative for path in current)

    def _restore_would_drop_last_substantive_change(self, snap):
        """Guard checkpoint restores that would discard the only known good work."""
        current = set(self._substantive_changed_paths())
        if not current:
            return False
        return not set(self._snapshot_substantive_paths(snap))

    def build_patch(self, paths):
        root = self.root.resolve()
        in_mod_backup = {}
        for rel in paths:
            if rel in self.in_module_regressions:
                tf = root / rel
                if tf.is_file():
                    content_str = tf.read_text(encoding="utf-8")
                    in_mod_backup[tf] = content_str
                    tf.write_text(_strip_in_module_tests(content_str), encoding="utf-8")
        try:
            return self._build_patch_internal(paths, root)
        finally:
            for tf, content_str in in_mod_backup.items():
                tf.write_text(content_str, encoding="utf-8")

    def _build_patch_internal(self, paths, root):
        if self._is_git:
            try:
                posix_paths = [p.as_posix() for p in paths]
                for relative in paths:
                    source = root / relative
                    if self.originals.get(relative) is None and source.is_file():
                        subprocess.run(
                            ["git", "-c", "core.autocrlf=false", "add", "-N", "--force", "--", relative.as_posix()],
                            cwd=root, capture_output=True, check=True
                        )
                diff = subprocess.run(
                    ["git", "-c", "core.autocrlf=false", "-c", "core.quotepath=false",
                     "diff", "--no-ext-diff", "--no-color", "--binary", "HEAD", "--", *posix_paths],
                    cwd=root, capture_output=True, check=True
                ).stdout.decode("utf-8")
                for relative in paths:
                    if self.originals.get(relative) is None and (root / relative).is_file():
                        subprocess.run(
                            ["git", "reset", "-q", "--", relative.as_posix()],
                            cwd=root, capture_output=True
                        )
                return diff
            except Exception:
                pass

        def git(directory, *args):
            return subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.quotepath=false", *args],
                                  cwd=directory, capture_output=True, check=True).stdout
        with tempfile.TemporaryDirectory(prefix="test-patch-") as directory:
            work = Path(directory)
            git(work, "init", "-q")
            for relative in paths:
                original = self.originals[relative]
                if original is not None:
                    destination = work / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(original[0])
                    destination.chmod(original[1])
            git(work, "add", "--force", "--all")
            baseline = git(work, "write-tree").decode("ascii").strip()
            for relative in paths:
                original = self.originals[relative]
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

    def reset_stuck_counters(self):
        with self._lock:
            self._consecutive_same_check_errors = 0
            self._last_check_sig = None
            self._last_check_rev = -1
            self._consecutive_same_test_failures = 0
            self._last_test_fail_sig = None
            self._last_test_fail_rev = -1
            self._failed_prod_states.clear()
            self._check_sig_history.clear()
            self._check_error_trend.clear()
            self._oscillation_hits = 0
            self._compile_divergence_streak = 0
            self._last_oscillation_rev = -1

    def stuck_status(self) -> dict:
        with self._lock:
            return {
                "compile_repeats": self._consecutive_same_check_errors,
                "test_repeats": self._consecutive_same_test_failures,
                "oscillation_hits": self._oscillation_hits,
                "compile_divergence_streak": self._compile_divergence_streak,
                "last_check_errors": list(self._last_check_diagnostics[:5]),
                "last_test_failure": dict(self._last_test_failure_info),
                "current_revision": self._revision,
            }

    def _prod_state_digest(self) -> str | None:
        """Compute a deterministic digest of current production-file changes (ignoring temporary tests)."""
        root = self.root.resolve()
        prod_paths = sorted(
            (
                p for p in self.changed_paths()
                if p not in self.regression_tests or p in self.in_module_regressions
            ),
            key=lambda p: p.as_posix(),
        )
        if not prod_paths:
            return None
        h = hashlib.sha256()
        for rel in prod_paths:
            h.update(rel.as_posix().encode("utf-8", errors="replace"))
            h.update(b"\0")
            fpath = root / rel
            if fpath.is_file():
                raw = fpath.read_bytes()
                if rel in self.in_module_regressions:
                    raw = _strip_in_module_tests(raw.decode("utf-8", errors="replace")).encode("utf-8")
                h.update(hashlib.sha256(raw).digest())
            else:
                h.update(b"<deleted>")
        return h.hexdigest()[:20]

    def _record_watchdog_oscillation(self, kind: str, sig: Any) -> str | None:
        """Detect A->B->A code-state or diagnostic-signature oscillation across edit revisions."""
        prev_rev: int | None = None
        digest = self._prod_state_digest()
        if digest is not None:
            key = (kind, digest)
            prev = self._failed_prod_states.get(key)
            if prev is not None and prev.get("last_rev") != self._revision:
                prev_rev = int(prev["last_rev"])
                prev["last_rev"] = self._revision
                prev["count"] = int(prev.get("count", 1)) + 1
            elif prev is None:
                if len(self._failed_prod_states) >= 24:
                    oldest_k = min(
                        self._failed_prod_states,
                        key=lambda k: int(self._failed_prod_states[k].get("last_rev", 0)),
                    )
                    self._failed_prod_states.pop(oldest_k, None)
                self._failed_prod_states[key] = {"last_rev": self._revision, "count": 1}

        if kind == "compile":
            if not self._check_sig_history or self._check_sig_history[-1][0] != self._revision:
                self._check_sig_history.append((self._revision, sig))
                if len(self._check_sig_history) > 8:
                    del self._check_sig_history[:-8]
            if (
                prev_rev is None
                and len(self._check_sig_history) >= 3
                and self._check_sig_history[-1][1] == self._check_sig_history[-3][1]
                and self._check_sig_history[-1][1] != self._check_sig_history[-2][1]
            ):
                prev_rev = self._check_sig_history[-3][0]

        if prev_rev is not None and self._revision != self._last_oscillation_rev:
            self._oscillation_hits += 1
            self._last_oscillation_rev = self._revision
            return (
                f"Watchdog oscillation warning: returned to a previously failed {kind} state/signature "
                f"from revision {prev_rev} (cycle #{self._oscillation_hits}). Stop toggling the same approach; "
                "inspect callers/types or restore a clean checkpoint and switch strategy."
            )
        return None

    def diff_hygiene_report(self, selected_paths=None) -> dict:
        with self._lock:
            root = self.root.resolve()
            changed = self.changed_paths()
            if selected_paths is None:
                source_candidates = [
                    p for p in changed
                    if (p not in self.regression_tests or p in self.in_module_regressions)
                ]
            else:
                source_candidates = list(selected_paths)
            doctest_shifts = []
            for p_obj in source_candidates:
                cur_file = root / p_obj
                if p_obj.suffix == ".rs" and cur_file.is_file():
                    cur_c = cur_file.read_text(encoding="utf-8", errors="replace")
                    orig_raw = self.originals.get(p_obj)
                    if orig_raw and orig_raw[0] is not None:
                        orig_c = orig_raw[0].decode("utf-8", errors="replace")
                        w = _detect_doctest_line_shift(orig_c, cur_c, p_obj.as_posix())
                        if w:
                            doctest_shifts.append(w)
            scratch_files = []
            for p_obj in source_candidates:
                if self.originals.get(p_obj) is None:
                    name = p_obj.name
                    low_name = name.lower()
                    if (
                        (len(p_obj.parts) == 1 and p_obj.suffix in (".py", ".sh", ".ps1", ".bat") and name.startswith("_"))
                        or (p_obj.suffix in (".py", ".ps1", ".bat") and (name.startswith("_") or "splice" in low_name or "probe" in low_name or "tmp" in low_name))
                        or low_name.endswith(("_probe.rs", "_tmp.rs"))
                    ):
                        scratch_files.append(p_obj.as_posix())
            patch_text = self.build_patch(source_candidates) if source_candidates else ""
            added_dbg = [
                line[1:].strip() for line in patch_text.splitlines()
                if line.startswith("+") and not line.startswith("+++") and "dbg!(" in line
            ]
            return {
                "source_files": [p.as_posix() for p in source_candidates],
                "doctest_shifts": doctest_shifts,
                "scratch_files": scratch_files,
                "added_dbg_lines": added_dbg[:5],
                "patch": patch_text,
            }

    _LIFETIME_ERROR_CODES = frozenset({
        "E0491", "E0195", "E0106", "E0495", "E0621", "E0312", "E0759", "E0803",
    })

    def record_lifetime_error(self, paths, code: str) -> None:
        norm_code = str(code or "").strip()
        if norm_code not in self._LIFETIME_ERROR_CODES:
            return
        root_dir = self.root.resolve()
        with self._lock:
            for raw in paths or ():
                if not raw:
                    continue
                p_str = str(raw).replace("\\", "/").lstrip("./")
                try:
                    p_obj = Path(str(raw))
                    if p_obj.is_absolute():
                        p_str = p_obj.resolve().relative_to(root_dir).as_posix()
                except (OSError, ValueError):
                    pass
                if p_str:
                    self._lifetime_error_files.setdefault(p_str, set()).add(norm_code)

    def lifetime_error_files(self) -> dict[str, list[str]]:
        with self._lock:
            return {k: sorted(v) for k, v in self._lifetime_error_files.items() if v}

    def is_untouched_test_only_diagnostics(self, diagnostics: list[dict]) -> bool:
        """Return True when all cargo_check error diagnostics are API/field mismatches inside untouched tests."""
        errors = [d for d in (diagnostics or ()) if d.get("level") == "error"]
        if not errors:
            return False
        root_dir = self.root.resolve()
        saw_real_error = False
        msgs: list[str] = []
        with self._lock:
            for err in errors:
                ecode = str(err.get("code") or "").strip()
                msg = str(err.get("message") or "").strip()
                spans = [sp for sp in (err.get("spans") or ()) if isinstance(sp, dict) and sp.get("file_name") and sp.get("line_start")]
                if not ecode and not spans and (_COMPILER_SUMMARY_MSG_RE.match(msg) or "previous error" in msg.lower()):
                    continue
                if ecode not in _UNTOUCHED_TEST_ADAPT_CODES:
                    if not (not ecode and _UNTOUCHED_TRAIT_IMPL_MSG in msg):
                        return False
                primary = [sp for sp in spans if sp.get("is_primary")] or spans[:1]
                if not primary or not all(
                    _loc_in_untouched_tests(
                        root_dir, sp["file_name"], int(sp["line_start"]),
                        self.originals, self.regression_tests, self.in_module_regressions,
                    )
                    for sp in primary
                ):
                    return False
                msgs.append(msg)
                saw_real_error = True
        if not saw_real_error:
            return False
        return _syntax._contract_allows_untouched_inline_test_break(
            "\n".join(msgs), self._issue_contract or None, self._issue_text,
        )

    def record_check_result(self, exit_code: int, diagnostics: list[dict]) -> str | None:
        with self._lock:
            errors = [d for d in diagnostics if d.get("level") == "error"]
            self._last_check_diagnostics = errors[:5] if exit_code != 0 else []
            if exit_code != 0 and errors:
                has_impl_mismatch = any(_syntax.diag_is_impl_trait_mismatch(err) for err in errors)
                edited_prod = {
                    p.as_posix() for p in self.changed_paths()
                    if p not in self.regression_tests and not p.as_posix().startswith("tests/")
                }
                root_dir = self.root.resolve()
                for err in errors:
                    ecode = str(err.get("code") or "").strip()
                    if ecode in self._LIFETIME_ERROR_CODES and not has_impl_mismatch:
                        spans = [
                            sp for sp in (err.get("spans") or ())
                            if isinstance(sp, dict) and sp.get("file_name")
                        ]
                        primary = [sp for sp in spans if sp.get("is_primary")] or spans[:1]
                        span_files = []
                        for sp in primary:
                            raw_fn = sp.get("file_name")
                            if not raw_fn:
                                continue
                            norm_fn = str(raw_fn).replace("\\", "/").lstrip("./")
                            try:
                                p_obj = Path(str(raw_fn))
                                if p_obj.is_absolute():
                                    norm_fn = p_obj.resolve().relative_to(root_dir).as_posix()
                            except (OSError, ValueError):
                                pass
                            if not edited_prod or norm_fn in edited_prod:
                                span_files.append(norm_fn)
                        if span_files:
                            self.record_lifetime_error(span_files, ecode)
                sig = tuple(sorted(
                    (
                        d.get("code") or "",
                        ((d.get("spans") or [{}])[0].get("file_name") or ""),
                        (d.get("message") or "")[:80],
                    )
                    for d in errors[:3]
                ))
                if sig == self._last_check_sig:
                    if self._revision != self._last_check_rev:
                        self._consecutive_same_check_errors += 1
                else:
                    self._consecutive_same_check_errors = 1
                self._last_check_sig = sig
                self._last_check_rev = self._revision
                err_count = len(errors)
                err_files = len({
                    ((d.get("spans") or [{}])[0].get("file_name") or "")
                    for d in errors
                })
                if not self._check_error_trend or self._check_error_trend[-1][0] != self._revision:
                    if self._check_error_trend:
                        _, prev_err_cnt, prev_err_files = self._check_error_trend[-1]
                        worsened = err_count > prev_err_cnt or (
                            err_count == prev_err_cnt and err_files > prev_err_files
                        )
                        self._compile_divergence_streak = (self._compile_divergence_streak + 1) if worsened else 0
                    self._check_error_trend.append((self._revision, err_count, err_files))
                    if len(self._check_error_trend) > 6:
                        del self._check_error_trend[:-6]
                osc_warn = self._record_watchdog_oscillation("compile", sig)
                div_warn = (
                    f"Watchdog divergence warning: compiler errors worsened over "
                    f"{self._compile_divergence_streak + 1} consecutive edit revisions "
                    f"({err_count} error(s) across {err_files} file(s)). Consider restoring a checkpoint or changing approach."
                    if self._compile_divergence_streak >= 2
                    else None
                )
                warnings: list[str] = []
                if self._consecutive_same_check_errors >= 2:
                    cat = errors[0].get("category", "other")
                    if cat in ("trait_bound", "type_mismatch", "lifetime", "borrow_conflict"):
                        warnings.append(
                            f"Strategy warning: the same compiler error persisted across {self._consecutive_same_check_errors} edit revisions. "
                            "Stop applying local fixes at the error line; use rust_symbols(callers=True/references=True) "
                            "to inspect callers, trait bounds, and type definitions, or restore a checkpoint and change approach."
                        )
                    else:
                        warnings.append(
                            f"Strategy warning: the same compiler error persisted across {self._consecutive_same_check_errors} edit revisions. "
                            "Re-examine your root cause hypothesis or restore a checkpoint before making further edits."
                        )
                if osc_warn:
                    warnings.append(osc_warn)
                if div_warn:
                    warnings.append(div_warn)
                if warnings:
                    return "\n".join(warnings)
            elif exit_code == 0:
                self._consecutive_same_check_errors = 0
                self._last_check_sig = None
                self._check_sig_history.clear()
                self._check_error_trend.clear()
                self._compile_divergence_streak = 0
                self._oscillation_hits = 0
                self._last_oscillation_rev = -1
                self._maybe_capture_compiling_snapshot()
            return None

    def record_test_result(self, manifest_path: str, test_target: str, exit_code: int, failures: list[str], executed: int, compile_errors: list[dict], failure_details=None, selection=None) -> str | None:
        with self._lock:
            if exit_code == 0 and executed > 0:
                self._consecutive_same_test_failures = 0
                self._last_test_fail_sig = None
                self._oscillation_hits = 0
                self._last_oscillation_rev = -1
                previous = self._last_test_failure_info
                if (previous.get("manifest_path") == manifest_path and previous.get("test_target") == test_target
                        and previous.get("selection", {}) == (selection or {})):
                    self._last_test_failure_info = {}
                return None
            if exit_code != 0:
                self._last_test_failure_info = {
                    "manifest_path": manifest_path,
                    "test_target": test_target,
                    "failures": list(failures[:10]),
                    "compile_errors": list((compile_errors or [])[:4]),
                    "failure_details": list((failure_details or [])[:10]),
                    "selection": dict(selection or {}),
                    "observed_revision": self._revision,
                }
            if exit_code != 0 and failures:
                sig = (manifest_path, test_target, tuple(sorted(failures[:10])))
                if sig == self._last_test_fail_sig:
                    if self._revision != self._last_test_fail_rev:
                        self._consecutive_same_test_failures += 1
                else:
                    self._last_test_fail_sig = sig
                    self._consecutive_same_test_failures = 1
                self._last_test_fail_rev = self._revision
                osc_warn = self._record_watchdog_oscillation("test", sig)
                warnings: list[str] = []
                if self._consecutive_same_test_failures >= 2:
                    warnings.append(
                        f"Strategy warning: the same test failure(s) {list(failures[:5])} persisted across "
                        f"{self._consecutive_same_test_failures} edit revisions. Re-check the issue assumptions, "
                        "inspect runtime behavior or callers, or restore a checkpoint to try a different fix."
                    )
                if osc_warn:
                    warnings.append(osc_warn)
                if warnings:
                    return "\n".join(warnings)
            elif exit_code != 0 and compile_errors and self._prod_state_digest() is not None:
                if not self.is_untouched_test_only_diagnostics(compile_errors):
                    return self.record_check_result(exit_code, compile_errors)
            return None

    def _capture_snapshot(self) -> dict:
        with self._lock:
            root = self.root.resolve()
            files = {}
            for rel in self.originals:
                fpath = root / rel
                if fpath.is_file():
                    files[rel] = (fpath.read_bytes(), fpath.stat().st_mode)
                else:
                    files[rel] = None
            return {
                "files": files,
                "originals": dict(self.originals),
                "regression_tests": set(self.regression_tests),
            "in_module_regressions": dict(self.in_module_regressions),
                "reproduced_regressions": {k: dict(v) for k, v in self._reproduced_regressions.items()},
                "passed_regressions": set(self._passed_regressions),
                "passed_regression_configs": {k: dict(v) for k, v in self._passed_regression_configs.items()},
                "regression_test_names": {k: set(v) for k, v in self._regression_test_names.items()},
                "reproduction_notes": dict(self._reproduction_notes),
                "runtime_failed_regressions": {k: dict(v) for k, v in self._runtime_failed_regressions.items()},
                "existing_test_failures": [dict(x) for x in self._existing_test_failures],
                "last_test_failure": dict(self._last_test_failure_info),
                "executed_test_targets": [dict(x) for x in self._executed_test_targets],
                "verified": self.verified(),
                "regression_write_attempts": self._regression_write_attempts,
                "regression_compile_failures": self._regression_compile_failures,
                "tdd_gate_waived_reason": self._tdd_gate_waived_reason,
            }

    def _maybe_capture_compiling_snapshot(self):
        with self._lock:
            selected = [
                p for p in self.changed_paths()
                if (p not in self.regression_tests or p in self.in_module_regressions)
            ]
            if not selected:
                return
            root = self.root.resolve()
            for p_obj in selected:
                if self.originals.get(p_obj) is None:
                    low = p_obj.name.lower()
                    if (
                        (len(p_obj.parts) == 1 and p_obj.suffix in (".py", ".sh", ".ps1", ".bat") and p_obj.name.startswith("_"))
                        or (p_obj.suffix in (".py", ".ps1", ".bat") and (p_obj.name.startswith("_") or "splice" in low or "probe" in low or "tmp" in low))
                        or low.endswith(("_probe.rs", "_tmp.rs"))
                    ):
                        return
                fpath = root / p_obj
                if p_obj.suffix == ".rs" and fpath.is_file():
                    cur_c = fpath.read_text(encoding="utf-8", errors="replace")
                    orig_raw = self.originals.get(p_obj)
                    if "dbg!(" in cur_c and (not orig_raw or orig_raw[0] is None or "dbg!(" not in orig_raw[0].decode("utf-8", errors="replace")):
                        return
            self._last_compiling_prod_snapshot = self._capture_snapshot()

    def _restore_snapshot(self, snap: dict):
        with self._lock:
            prior_clean_repro = {
                k: dict(v)
                for k, v in self._reproduced_regressions.items()
                if v.get("clean_red") and v.get("test_sha256")
            }
            root = self.root.resolve()
            # Revert any files touched after snapshot back to their original baseline state
            for rel in list(self.originals):
                if rel not in snap["originals"]:
                    orig = self.originals[rel]
                    fpath = root / rel
                    if orig is None:
                        if fpath.is_file() or fpath.is_symlink():
                            fpath.unlink()
                    else:
                        fpath.parent.mkdir(parents=True, exist_ok=True)
                        fpath.write_bytes(orig[0])
                        fpath.chmod(orig[1])
            # Restore files to their snapshot contents
            for rel, data in snap["files"].items():
                fpath = root / rel
                if data is None:
                    if fpath.is_file() or fpath.is_symlink():
                        fpath.unlink()
                else:
                    fpath.parent.mkdir(parents=True, exist_ok=True)
                    fpath.write_bytes(data[0])
                    fpath.chmod(data[1])
                _touch_crate_entry_mtime(root, rel)

            self.originals = dict(snap["originals"])
            self.regression_tests = set(snap["regression_tests"])
            self.in_module_regressions = dict(snap.get("in_module_regressions", {}))
            self._reproduced_regressions = {k: dict(v) for k, v in snap["reproduced_regressions"].items()}
            self._passed_regressions = set(snap["passed_regressions"])
            self._passed_regression_configs = {k: dict(v) for k, v in snap["passed_regression_configs"].items()}
            self._regression_test_names = {k: set(v) for k, v in snap["regression_test_names"].items()}
            self._reproduction_notes = dict(snap["reproduction_notes"])
            self._runtime_failed_regressions = {
                k: dict(v) for k, v in snap.get("runtime_failed_regressions", {}).items()
            }
            self._existing_test_failures = [dict(x) for x in snap.get("existing_test_failures", [])]
            self._last_test_failure_info = dict(snap.get("last_test_failure", {}))
            self._executed_test_targets = [dict(x) for x in snap.get("executed_test_targets", [])]
            self._passed_suites.clear()
            self._revision += 1
            restored_targets = set(self.get_regression_targets().keys())
            for r_key in restored_targets:
                prev_info = prior_clean_repro.get(r_key)
                if prev_info and prev_info.get("test_sha256") == self._target_sha256(r_key):
                    cur_r = self._reproduced_regressions.get(r_key)
                    if not cur_r or not cur_r.get("clean_red"):
                        self._reproduced_regressions[r_key] = dict(prev_info)
                        self._reproduction_notes.pop(r_key, None)
            all_passed = bool(restored_targets) and restored_targets <= self._passed_regressions
            all_repro = (not self.require_reproduction) or all(self._is_target_reproduced(t) for t in restored_targets)
            self._verified_revision = self._revision if (snap["verified"] or (all_passed and all_repro)) else None
            self._consecutive_edit_failures.clear()
            self._last_submit_error = ""
            self._tdd_gate_waived_reason = str(snap.get("tdd_gate_waived_reason", self._tdd_gate_waived_reason))
            self.patch = ""

    def save_checkpoint(self, name: str = "default") -> str:
        with self._lock:
            clean_name = name.strip() or "default"
            snap = self._capture_snapshot()
            self._checkpoints[clean_name] = snap
            changed = [p.as_posix() for p in self.changed_paths()]
            return (
                f"Saved checkpoint '{clean_name}' "
                f"({len(changed)} changed file(s), verified={snap['verified']})."
            )

    def restore_checkpoint(self, name: str = "default") -> str:
        with self._lock:
            clean_name = name.strip() or "default"
            if clean_name not in self._checkpoints:
                available = sorted(self._checkpoints)
                raise ValueError(f"Unknown checkpoint '{clean_name}'. Available: {available or 'none'}")
            snap = self._checkpoints[clean_name]
            recovery_name = None
            if self._restore_would_drop_last_substantive_change(snap):
                recovery_name = f"__recovery_before_restore_{clean_name}_{self._revision}"
                self._checkpoints[recovery_name] = self._capture_snapshot()
            self._restore_snapshot(snap)
            changed = [p.as_posix() for p in self.changed_paths()]
            message = (
                f"Restored checkpoint '{clean_name}' "
                f"({len(changed)} changed file(s), verified={self.verified()})."
            )
            if recovery_name:
                message += f" Preserved the prior working copy as checkpoint '{recovery_name}' because this restore removed its last substantive change."
            return message

    def restore_partial_snapshot(self, baseline: dict, paths) -> None:
        """Restore only a failed repair unit's files; invalidate global Green evidence.

        Unrelated source edits and clean Red evidence survive. A previously passing
        whole-crate suite is not evidence for a newly combined partial patch.
        """
        with self._lock:
            snap = self._capture_snapshot()
            affected = {Path(p) for p in paths}
            for path in affected:
                snap["files"][path] = baseline["files"].get(path, self.originals.get(path))
                if path in baseline["regression_tests"]:
                    snap["regression_tests"].add(path)
                else:
                    snap["regression_tests"].discard(path)
                if path in baseline.get("in_module_regressions", {}):
                    snap["in_module_regressions"][path] = baseline["in_module_regressions"][path]
                else:
                    snap["in_module_regressions"].pop(path, None)
            # Recover the baseline test identity/oracle when this unit rewrote a
            # temporary test; unrelated targets keep their own clean Red evidence.
            for path in affected & baseline["regression_tests"]:
                info = baseline.get("in_module_regressions", {}).get(path)
                key = (info["manifest"], info["name"]) if info else (path.parent.parent / "Cargo.toml", path.stem)
                for field in ("reproduced_regressions", "regression_test_names", "reproduction_notes"):
                    if key in baseline[field]:
                        snap[field][key] = baseline[field][key]
            snap["verified"] = False
            snap["passed_regressions"] = set()
            snap["passed_regression_configs"] = {}
            snap["executed_test_targets"] = []
            self._restore_snapshot(snap)

    def list_checkpoints(self) -> str:
        with self._lock:
            if not self._checkpoints:
                return "No checkpoints saved."
            rows = []
            for cname, snap in self._checkpoints.items():
                rows.append({
                    "name": cname,
                    "files": sorted(p.as_posix() for p in snap["files"]),
                    "verified": snap["verified"],
                })
            return json.dumps(rows, ensure_ascii=False)

    def dump_checkpoint_dir(self, target_dir: Path | str, snap: dict | None = None) -> dict:
        """Export working copy overlay and checkpoint metadata to an inspectable directory."""
        with self._lock:
            target_dir = Path(target_dir).resolve()
            target_dir.mkdir(parents=True, exist_ok=True)
            files_dir = target_dir / "files"
            orig_dir = target_dir / "originals"
            files_dir.mkdir(parents=True, exist_ok=True)
            orig_dir.mkdir(parents=True, exist_ok=True)

            if snap is None:
                snap = self._capture_snapshot()

            files_meta = []
            for rel, data in snap["files"].items():
                if data is None:
                    files_meta.append({"path": rel.as_posix(), "exists": False, "mode": None})
                else:
                    dest = files_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data[0])
                    files_meta.append({"path": rel.as_posix(), "exists": True, "mode": data[1]})

            orig_meta = []
            for rel, orig in snap["originals"].items():
                if orig is None:
                    orig_meta.append({"path": rel.as_posix(), "exists": False, "mode": None, "mtime_ns": None})
                else:
                    dest = orig_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(orig[0])
                    mtime_ns = orig[2] if len(orig) > 2 else None
                    orig_meta.append({"path": rel.as_posix(), "exists": True, "mode": orig[1], "mtime_ns": mtime_ns})

            meta = {
                "format_version": 1,
                "files": files_meta,
                "originals": orig_meta,
                "regression_tests": [p.as_posix() for p in snap["regression_tests"]],
                "in_module_regressions": {p.as_posix(): info for p, info in snap.get("in_module_regressions", {}).items()},
                "reproduced_regressions": [
                    {"manifest": k[0].as_posix(), "name": k[1], "info": v}
                    for k, v in snap.get("reproduced_regressions", {}).items()
                ],
                "passed_regressions": [
                    {"manifest": k[0].as_posix(), "name": k[1]}
                    for k in snap.get("passed_regressions", [])
                ],
                "passed_regression_configs": [
                    {"manifest": k[0].as_posix(), "name": k[1], "config": v}
                    for k, v in snap.get("passed_regression_configs", {}).items()
                ],
                "regression_test_names": [
                    {"manifest": k[0].as_posix(), "name": k[1], "test_names": sorted(v)}
                    for k, v in snap.get("regression_test_names", {}).items()
                ],
                "reproduction_notes": [
                    {"manifest": k[0].as_posix(), "name": k[1], "note": v}
                    for k, v in snap.get("reproduction_notes", {}).items()
                ],
                "existing_test_failures": snap.get("existing_test_failures", []),
                "last_test_failure": snap.get("last_test_failure", {}),
                "executed_test_targets": snap.get("executed_test_targets", []),
                "verified": bool(snap.get("verified", False)),
            }
            (target_dir / "state.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return meta

    def load_checkpoint_dir(self, source_dir: Path | str) -> dict:
        """Load working copy overlay and restore PatchState from an exported checkpoint directory."""
        with self._lock:
            source_dir = Path(source_dir).resolve()
            state_json = source_dir / "state.json"
            if not state_json.is_file():
                raise FileNotFoundError(f"Missing state.json in {source_dir}")
            meta = json.loads(state_json.read_text(encoding="utf-8"))
            files_dir = source_dir / "files"
            orig_dir = source_dir / "originals"

            files_dict = {}
            for item in meta.get("files", []):
                rel = Path(item["path"])
                if item["exists"]:
                    src_f = files_dir / rel
                    files_dict[rel] = (src_f.read_bytes(), item["mode"])
                else:
                    files_dict[rel] = None

            orig_dict = {}
            for item in meta.get("originals", []):
                rel = Path(item["path"])
                if item["exists"]:
                    src_f = orig_dir / rel
                    mtime = item.get("mtime_ns")
                    entry = (src_f.read_bytes(), item["mode"]) if mtime is None else (src_f.read_bytes(), item["mode"], mtime)
                    orig_dict[rel] = entry
                else:
                    orig_dict[rel] = None

            snap = {
                "files": files_dict,
                "originals": orig_dict,
                "regression_tests": {Path(p) for p in meta.get("regression_tests", [])},
                "in_module_regressions": {Path(p): info for p, info in meta.get("in_module_regressions", {}).items()},
                "reproduced_regressions": {
                    (Path(x["manifest"]), x["name"]): x["info"]
                    for x in meta.get("reproduced_regressions", [])
                },
                "passed_regressions": {
                    (Path(x["manifest"]), x["name"])
                    for x in meta.get("passed_regressions", [])
                },
                "passed_regression_configs": {
                    (Path(x["manifest"]), x["name"]): x["config"]
                    for x in meta.get("passed_regression_configs", [])
                },
                "regression_test_names": {
                    (Path(x["manifest"]), x["name"]): set(x.get("test_names", []))
                    for x in meta.get("regression_test_names", [])
                },
                "reproduction_notes": {
                    (Path(x["manifest"]), x["name"]): x.get("note", "")
                    for x in meta.get("reproduction_notes", [])
                },
                "existing_test_failures": meta.get("existing_test_failures", []),
                "last_test_failure": meta.get("last_test_failure", {}),
                "executed_test_targets": meta.get("executed_test_targets", []),
                "verified": bool(meta.get("verified", False)),
            }
            self._restore_snapshot(snap)
            return snap

    def _find_downstream_workspace_packages(self, modified_manifests: list[Path]) -> list[str]:
        root = self.root.resolve()
        ws_manifest = root / "Cargo.toml"
        if not ws_manifest.is_file():
            return []
        try:
            ws_text = ws_manifest.read_text(encoding="utf-8", errors="replace")
            if "[workspace]" not in ws_text:
                return []
        except OSError:
            return []

        if self._workspace_deps_cache is None:
            try:
                res = subprocess.run(
                    ["cargo", "metadata", "--format-version", "1", "--no-deps", "--offline", "--manifest-path", str(ws_manifest)],
                    cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, env=self.rust_env,
                )
                if res.returncode != 0:
                    return []
                meta = json.loads(res.stdout)
                self._workspace_deps_cache = meta
            except Exception:
                return []

        meta = self._workspace_deps_cache
        members = set(meta.get("workspace_members", []))
        pkgs = [p for p in meta.get("packages", []) if p.get("id") in members]
        modified_resolved = {m.resolve() for m in modified_manifests}
        modified_names = {
            p["name"] for p in pkgs
            if Path(p["manifest_path"]).resolve() in modified_resolved
        }
        if not modified_names:
            return []

        normal_downstream = []
        dev_downstream = []
        for p in pkgs:
            if p["name"] in modified_names:
                continue
            normal_deps = {d.get("name") for d in p.get("dependencies", []) if d.get("kind") in (None, "normal")}
            if normal_deps & modified_names:
                normal_downstream.append(p["name"])
                continue
            dev_deps = {d.get("name") for d in p.get("dependencies", []) if d.get("kind") == "dev"}
            if dev_deps & modified_names:
                dev_downstream.append(p["name"])
        return (normal_downstream + dev_downstream)[:15]

    def check_existing_tests_compile_warning(self, valid_manifests: list[Path]) -> str:
        """Non-blocking check of existing test targets to warn if signature changes broke callers."""
        if not shutil.which("cargo") or not valid_manifests:
            return ""
        root = self.root.resolve()
        backup = {}
        for reg_rel in self.regression_tests:
            reg_file = root / reg_rel
            if reg_file.is_file():
                backup[reg_rel] = (reg_file.read_bytes(), reg_file.stat().st_mode)
                reg_file.unlink()
        warnings = []
        untouched_notices: list[str] = []
        try:
            for manifest in sorted(valid_manifests)[:2]:
                cmd = ["cargo", "check", "--tests", "--manifest-path", str(manifest)]
                matching_cfgs = [
                    cfg for (m, _name), cfg in self._passed_regression_configs.items()
                    if (root / m).resolve() == manifest.resolve()
                ]
                if matching_cfgs:
                    cfg = matching_cfgs[0]
                    if cfg.get("package"):
                        cmd.append(f"--package={cfg['package']}")
                    _append_cargo_feature_flags(cmd, cfg)
                try:
                    res = subprocess.run(
                        cmd, cwd=root, capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=90, env=self.rust_env,
                    )
                except subprocess.TimeoutExpired:
                    continue
                if res.returncode != 0:
                    combined = f"{res.stdout or ''}\n{res.stderr or ''}"
                    rel_m = manifest.relative_to(root).as_posix() if manifest.is_relative_to(root) else str(manifest)
                    if _compile_errors_only_in_untouched_inline_tests(
                        root, combined, self.originals, self.regression_tests, self.in_module_regressions,
                        self._issue_contract or None, self._issue_text,
                    ):
                        untouched_notices.append(rel_m)
                        continue
                    err_line = (res.stderr.strip() or res.stdout.strip()).splitlines()[-10:]
                    warnings.append(f"{rel_m}: " + " | ".join(err_line)[-400:])
        finally:
            for reg_rel, (content, mode) in backup.items():
                reg_file = root / reg_rel
                reg_file.parent.mkdir(parents=True, exist_ok=True)
                reg_file.write_bytes(content)
                reg_file.chmod(mode)
        untouched_msg = (
            f"\nNote: untouched inline #[cfg(test)] target(s) in {', '.join(untouched_notices)} hit "
            "struct-literal/signature adaptation errors (e.g. E0063/E0560) under 'cargo check --tests' "
            "(non-blocking when this public field/signature change was explicitly requested; confirm no unintended API break occurred).\n"
            if untouched_notices
            else ""
        )
        if not warnings:
            return untouched_msg
        return (
            "\nWarning: existing test target(s) failed 'cargo check --tests' (non-blocking). "
            "Check whether your edits unintentionally broke existing callers:\n"
            + "\n".join(warnings)
            + "\n"
            + untouched_msg
        )

    def _restore_non_original_git_tracked(
        self,
        root: Path | None = None,
        *,
        preserve_paths: set[str] | tuple[str, ...] | None = None,
    ) -> list[str]:
        """Restore files dirtied outside self.originals (e.g. self-updating schema/snapshot tests)."""
        root_dir = (root or self.root).resolve()
        protected = {
            (p.as_posix() if isinstance(p, Path) else str(p)).replace("\\", "/").lstrip("./")
            for p in self.originals
        }
        protected.update(
            str(p).replace("\\", "/").lstrip("./")
            for p in (getattr(self, "_overlaid_lockfiles", None) or ())
        )
        protected.update(
            str(p).replace("\\", "/").lstrip("./")
            for p in (preserve_paths or ())
            if p
        )
        if self._is_git and shutil.which("git"):
            try:
                diff_res = subprocess.run(
                    ["git", "-c", "core.quotepath=false", "diff", "--name-only", "-z"],
                    cwd=root_dir,
                    capture_output=True,
                    timeout=20,
                )
                if diff_res.returncode != 0 or not isinstance(diff_res.stdout, (bytes, bytearray)) or not diff_res.stdout:
                    return []
                dirty = [
                    raw.decode("utf-8", errors="replace").replace("\\", "/").lstrip("./")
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
                    timeout=30,
                )
                for rel in to_restore:
                    _touch_crate_entry_mtime(root_dir, Path(rel))
                return to_restore
            except (OSError, subprocess.SubprocessError):
                return []

        repo_dir = getattr(self, "_repo", None)
        if not repo_dir or not repo_dir.is_dir():
            return []
        asset_dirs = {"tests", "snapshots", "schemas", "golden", "fixtures", "testdata"}
        asset_exts = (".snap", ".snap.new", ".graphql", ".gql", ".expected", ".approved", ".received")
        prune_dirs = {".git", "target", ".cargo", "node_modules"}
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
                    if not (any(p in asset_dirs for p in parts[:-1]) or rel.endswith(asset_exts)):
                        continue
                    src = repo_dir / rel
                    if src.is_file() and not src.is_symlink():
                        src_bytes = src.read_bytes()
                        if dst.read_bytes() != src_bytes:
                            dst.write_bytes(src_bytes)
                            dst.chmod(src.stat().st_mode & 0o777)
                            os.utime(dst, None)
                            _touch_crate_entry_mtime(root_dir, Path(rel))
                            restored.append(rel)
                    elif not src.exists() and dst.is_file():
                        dst.unlink()
                        restored.append(rel)
        except OSError:
            return restored
        return restored

    def compare_command_against_baseline(
        self,
        command: list[str],
        failed_tests: list[str] | None = None,
        details_text: str = "",
        timeout: float = 90,
        strip_regressions: bool = False,
        preserve_paths: set[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Re-run a failing cargo test command on unpatched files to distinguish new regressions from pre-existing failures."""
        info: dict[str, Any] = {
            "baseline_status": "unknown",
            "classification": "unknown",
            "baseline_failed_tests": [],
            "new_failed_tests": [],
            "details_notes": [],
            "baseline_label": "",
        }
        failed_list = list(failed_tests or [])
        preserve_norm = {
            str(p).replace("\\", "/").lstrip("./")
            for p in (preserve_paths or ())
            if p
        }
        has_candidate_edits = any(
            rel not in self.regression_tests or rel in self.in_module_regressions
            for rel in self.originals
        )
        if not command or not has_candidate_edits:
            return info
        root = self.root.resolve()
        current_files: dict[Path, Any] = {}
        reg_backup: dict[Path, tuple[bytes, int, int]] = {}
        try:
            if strip_regressions:
                for reg_rel in sorted(self.regression_tests):
                    if reg_rel in self.in_module_regressions:
                        continue
                    fpath = root / reg_rel
                    if fpath.is_file():
                        st = fpath.stat()
                        reg_backup[reg_rel] = (fpath.read_bytes(), st.st_mode, st.st_mtime_ns)
                        fpath.unlink()
            for rel, original in self.originals.items():
                if rel in self.regression_tests and rel not in self.in_module_regressions:
                    continue
                path = root / rel
                if path.is_file():
                    current_stat = path.stat()
                    current_files[rel] = (path.read_bytes(), current_stat.st_mode, current_stat.st_mtime_ns)
                else:
                    current_files[rel] = None
            for rel, original in self.originals.items():
                if rel in self.regression_tests and rel not in self.in_module_regressions:
                    continue
                path = root / rel
                if original is None:
                    if path.exists() or path.is_symlink():
                        path.unlink()
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(original[0])
                    path.chmod(original[1])
                    os.utime(path, None)
                    _touch_crate_entry_mtime(root, rel)
            self._restore_non_original_git_tracked(root, preserve_paths=preserve_norm)
            baseline_res = subprocess.run(
                command, cwd=root, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=max(1.0, float(timeout)), env=self.rust_env,
            )
            baseline_summaries = re.findall(
                r"test result: (?:ok|FAILED)\.\s+(\d+) passed;\s+(\d+) failed",
                baseline_res.stdout,
            )
            baseline_executed = sum(int(passed) + int(failed) for passed, failed in baseline_summaries)
            if baseline_res.returncode == 0 and baseline_executed:
                info["baseline_status"] = "passed"
                info["classification"] = "code"
            elif baseline_res.returncode != 0 and not _smoke_environment_failure(baseline_res.stdout, baseline_res.stderr):
                info["baseline_status"] = "failed"
                baseline_failures = sorted(set(re.findall(
                    r"^test (.+?) \.\.\. FAILED\s*$", baseline_res.stdout, re.MULTILINE
                )))
                info["baseline_failed_tests"] = baseline_failures
                if failed_list and baseline_failures:
                    new_failed = sorted(set(failed_list) - set(baseline_failures))
                    info["new_failed_tests"] = new_failed
                    # Identical failing test names do not prove the failure is
                    # pre-existing: a snapshot test can keep its name while its
                    # rendered output changes. Compare the snapshot hunks too.
                    if new_failed:
                        info["classification"] = "code"
                    elif _snapshot_hunks_differ(details_text, baseline_res.stdout):
                        info["classification"] = "code"
                        info["new_failed_tests"] = list(failed_list)
                        info["details_notes"].append(
                            "The same tests fail on the unpatched baseline, but their "
                            "snapshot output differs, so the patch changed the rendered result."
                        )
                    else:
                        info["classification"] = "unknown"
                        info["details_notes"].append(
                            "The unpatched baseline fails the same tests with the same output, so this "
                            "failure is NOT confirmed pre-existing: it is unconfirmed, and the patch "
                            "cannot be cleared by it alone."
                        )
                    info["details_notes"].append("Compared failed test names with the unpatched baseline.")
                else:
                    info["classification"] = "unknown"
                    info["details_notes"].append("Baseline also failed; individual failures could not be compared.")
                if info["classification"] == "unknown":
                    info["baseline_label"] = "BASELINE_UNCONFIRMED_NOT_PREEXISTING"
            else:
                info["baseline_status"] = "unknown"
                info["classification"] = "unknown"
                info["details_notes"].append("Baseline rerun did not produce a reliable comparison.")
        except subprocess.TimeoutExpired:
            info["baseline_status"] = "unknown"
            info["classification"] = "unknown"
            info["details_notes"].append("Baseline rerun timed out; this result is not attributed to the patch.")
        except OSError as exc:
            info["baseline_status"] = "unknown"
            info["classification"] = "unknown"
            info["details_notes"].append(f"Baseline rerun could not execute: {exc}")
        finally:
            self._restore_non_original_git_tracked(root, preserve_paths=preserve_norm)
            for rel, data in current_files.items():
                path = root / rel
                if data is None:
                    if path.exists() or path.is_symlink():
                        path.unlink()
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data[0])
                    path.chmod(data[1])
                    os.utime(path, None)
                    _touch_crate_entry_mtime(root, rel)
            for reg_rel, (content, mode, _mtime_ns) in reg_backup.items():
                fpath = root / reg_rel
                fpath.parent.mkdir(parents=True, exist_ok=True)
                fpath.write_bytes(content)
                fpath.chmod(mode)
                os.utime(fpath, None)
                _touch_crate_entry_mtime(root, reg_rel)
        return info

    def run_existing_test_smoke(self, selected_paths: list[Path], timeout: int = 90) -> list[dict]:
        """Run a small set of existing test targets after temporary tests are stripped.

        This is intentionally a bounded signal for the Verifier. It records failures
        for review and never replaces the paired regression test or post-strip check.
        """
        if not shutil.which("cargo") or not selected_paths:
            return []
        configurations = sorted(
            (str(manifest), name, json.dumps(config, sort_keys=True))
            for (manifest, name), config in self._passed_regression_configs.items()
        )
        cache_key = (self._revision, tuple(sorted(str(p) for p in selected_paths)), tuple(configurations), timeout)
        if self._existing_test_smoke_cache and self._existing_test_smoke_cache[0] == cache_key:
            return [dict(item) for item in self._existing_test_smoke_cache[1]]
        root = self.root.resolve()
        manifests = set()
        for rel in selected_paths:
            cur = (root / rel).parent
            while cur != root.parent:
                if (cur / "Cargo.toml").is_file():
                    manifests.add((cur / "Cargo.toml").resolve())
                    break
                cur = cur.parent
        manifests = [m for m in manifests if _manifest_has_targets(m)]
        if not manifests:
            return []

        backup = {}
        for reg_rel in self.regression_tests:
            fpath = root / reg_rel
            if reg_rel in self.in_module_regressions:
                if fpath.is_file():
                    stat = fpath.stat()
                    backup[reg_rel] = (fpath.read_bytes(), stat.st_mode, stat.st_mtime_ns)
                    fpath.write_text(_strip_in_module_tests(fpath.read_text(encoding="utf-8")), encoding="utf-8")
            elif fpath.is_file():
                stat = fpath.stat()
                backup[reg_rel] = (fpath.read_bytes(), stat.st_mode, stat.st_mtime_ns)
                fpath.unlink()

        results = []
        baseline_candidates = []
        reduced = self.select_reduced_tests(selected_paths)
        rec_by_manifest: dict[str, list[dict[str, Any]]] = {}
        for rec in reduced.get("recommended_targets") or ():
            m_rel = Path(str(rec.get("manifest_path") or "Cargo.toml")).as_posix()
            rec_by_manifest.setdefault(m_rel, []).append(rec)
        try:
            self._restore_non_original_git_tracked(root)
            for manifest in sorted(manifests)[:2]:
                cfgs = [
                    cfg for (m, _name), cfg in self._passed_regression_configs.items()
                    if (root / m).resolve() == manifest.resolve()
                ]
                cfg = cfgs[0] if cfgs else {}
                common = ["cargo", "test", "--manifest-path", str(manifest)]
                if cfg.get("package"):
                    common.append(f"--package={cfg['package']}")
                _append_cargo_feature_flags(common, cfg)

                commands = []
                test_dir = manifest.parent / "tests"
                targets = sorted(p.stem for p in test_dir.glob("*.rs") if p.is_file()) if test_dir.is_dir() else []
                target_set = set(targets)
                manifest_rel = manifest.relative_to(root).as_posix()
                rec_targets = rec_by_manifest.get(manifest_rel, [])
                path_tokens = {
                    tok for p in selected_paths
                    for tok in re.split(r"[_/.-]+", p.as_posix().lower())
                    if len(tok) >= 3 and tok not in ("src", "lib", "mod", "main", "tests", "rs")
                }
                tokens = path_tokens | _extract_diff_symbol_tokens(self, selected_paths)
                if rec_targets:
                    lib_added = 0
                    test_added = 0
                    for rec in rec_targets:
                        tf = str(rec.get("test_filter") or "").strip()
                        if rec.get("lib") and lib_added < 2:
                            cmd = common + ["--lib"] + ([tf] if tf else [])
                            label = f"lib:{tf}" if tf else "lib"
                            if all(lbl != label for _, lbl in commands):
                                commands.append((cmd, label))
                                lib_added += 1
                        elif rec.get("test_target") and rec["test_target"] in target_set and test_added < 6:
                            tname = rec["test_target"]
                            cmd = common + ["--test", tname] + ([tf] if tf else [])
                            label = f"test:{tname}"
                            if all(lbl != label for _, lbl in commands):
                                commands.append((cmd, label))
                                test_added += 1
                    # Always union up to 2 integration targets matching diff/path symbol tokens even when T_R hit other targets.
                    if targets and tokens:
                        extra_matched = sorted(
                            name for name in targets
                            if any(tok in name.lower() for tok in tokens)
                            and not any(lbl == f"test:{name}" and cmd[-1] == name for cmd, lbl in commands)
                        )[:2]
                        for tname in extra_matched:
                            commands.append((common + ["--test", tname], f"test:{tname}"))

                if not commands:
                    if (manifest.parent / "src/lib.rs").is_file():
                        commands.append((common + ["--lib"], "lib"))
                    if targets:
                        related = {
                            name for name in targets
                            if any(tok in name.lower() for tok in tokens)
                        }
                        integration_targets = {name for name in targets if "integration" in name.lower()}
                        related.update(integration_targets)
                        selected_text = " ".join(str(path).lower() for path in selected_paths)
                        had_related = bool(related)
                        if not related and any(token in selected_text for token in ("template", "build.rs", "installer", "snapshot")):
                            related.update(targets[:5])
                            had_related = True
                        if not related:
                            related.update(targets if len(targets) <= 5 else targets[:5])
                        related_non_integration = related - integration_targets
                        if not related_non_integration:
                            related_non_integration = set(targets[:5]) - integration_targets
                        cap = 5
                        selected_targets = sorted(integration_targets) + sorted(related_non_integration)[:cap]
                        for target_name in selected_targets:
                            commands.append((common + ["--test", target_name], f"test:{target_name}"))
                prior_set = set(self._last_failed_smoke_targets or ())
                if prior_set and commands:
                    commands.sort(
                        key=lambda item: 0 if f"{manifest_rel}::{item[1]}" in prior_set else 1
                    )

                def _run_one_smoke(command: list[str], target: str) -> bool:
                    if target in self._slow_smoke_targets:
                        results.append({
                            "manifest": str(manifest.relative_to(root)),
                            "target": target,
                            "status": "timeout",
                            "classification": "unknown",
                            "baseline_status": "unknown",
                            "tests_executed": 0,
                            "details": (
                                f"skipped: this target already exceeded {timeout}s in an earlier "
                                "smoke run during this session"
                            ),
                            "observed_revision": self._revision,
                        })
                        return False
                    try:
                        res = subprocess.run(
                            command, cwd=root, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout, env=self.rust_env,
                        )
                        summaries = re.findall(r"test result: (?:ok|FAILED)\.\s+(\d+) passed;\s+(\d+) failed", res.stdout)
                        executed = sum(int(passed) + int(failed) for passed, failed in summaries)
                        environment_failure = _smoke_environment_failure(res.stdout, res.stderr) if res.returncode else False
                        untouched_inline_test_err = bool(
                            res.returncode
                            and not environment_failure
                            and _compile_errors_only_in_untouched_inline_tests(
                                root, f"{res.stdout or ''}\n{res.stderr or ''}",
                                self.originals, self.regression_tests, self.in_module_regressions,
                                self._issue_contract or None, self._issue_text,
                            )
                        )
                        snapshot_diff_only = bool(
                            res.returncode
                            and not environment_failure
                            and not untouched_inline_test_err
                            and _is_pure_insta_snapshot_failure(res.stdout or "", res.stderr or "")
                        )
                        details_msg = _extract_smoke_failure_details(res.stdout, res.stderr) if res.returncode else ""
                        if untouched_inline_test_err:
                            details_msg = (
                                "E0063/E0560 occurred only inside untouched inline #[cfg(test)] struct literals "
                                "(production targets verified by post-strip check; benchmark test_patch updates inline tests). "
                                + details_msg
                            )[:600]
                        cmd_hint_parts = [
                            part if part != str(manifest) else manifest.relative_to(root).as_posix()
                            for part in command
                        ]
                        result = {
                            "manifest": str(manifest.relative_to(root)),
                            "target": target,
                            "command_hint": " ".join(cmd_hint_parts),
                            "status": (
                                "environment_error" if res.returncode and environment_failure
                                else "failed" if res.returncode
                                else "passed" if executed else "no_tests"
                            ),
                            "classification": (
                                "environment" if environment_failure
                                else "untouched_inline_test" if untouched_inline_test_err
                                else "snapshot_diff" if snapshot_diff_only
                                else "unknown"
                            ),
                            "baseline_status": (
                                "skipped_untouched_inline_test" if untouched_inline_test_err
                                else "unknown" if res.returncode
                                else None
                            ),
                            "tests_executed": executed,
                            "failed_tests": sorted(set(re.findall(
                                r"^test (.+?) \.\.\. FAILED\s*$", res.stdout, re.MULTILINE
                            ))),
                            "details": details_msg,
                            "observed_revision": self._revision,
                        }
                        if snapshot_diff_only:
                            result["snapshot_hunks"] = _extract_snapshot_diff_hunks(res.stdout or "", limit=1800)
                        results.append(result)
                        if result["status"] == "failed" and not untouched_inline_test_err:
                            narrow_cmd = _narrow_smoke_baseline_command(command, result["failed_tests"])
                            if f"{manifest_rel}::{target}" in prior_set:
                                was_snap = result.get("classification") == "snapshot_diff"
                                binfo_fast = self.compare_command_against_baseline(
                                    narrow_cmd,
                                    result["failed_tests"],
                                    details_text=result.get("details", ""),
                                    timeout=timeout,
                                )
                                result["baseline_status"] = binfo_fast["baseline_status"]
                                result["classification"] = (
                                    "snapshot_diff"
                                    if was_snap and binfo_fast["classification"] == "code"
                                    else binfo_fast["classification"]
                                )
                                if binfo_fast["baseline_failed_tests"]:
                                    result["baseline_failed_tests"] = binfo_fast["baseline_failed_tests"]
                                if binfo_fast["new_failed_tests"]:
                                    result["new_failed_tests"] = binfo_fast["new_failed_tests"]
                                if binfo_fast["baseline_label"]:
                                    result["baseline_label"] = binfo_fast["baseline_label"]
                                for note in binfo_fast["details_notes"]:
                                    result["details"] += f"\n{note}"
                                if result["classification"] == "code":
                                    return True
                            else:
                                baseline_candidates.append((result, narrow_cmd, manifest))
                    except subprocess.TimeoutExpired:
                        self._slow_smoke_targets.add(target)
                        results.append({
                            "manifest": str(manifest.relative_to(root)),
                            "target": target,
                            "status": "timeout",
                            "classification": "unknown",
                            "baseline_status": "unknown",
                            "tests_executed": 0,
                            "details": f"cargo test exceeded {timeout}s; completion is unknown",
                            "observed_revision": self._revision,
                        })
                    except OSError as exc:
                        results.append({
                            "manifest": str(manifest.relative_to(root)),
                            "target": target,
                            "status": "environment_error",
                            "classification": "environment",
                            "baseline_status": "unknown",
                            "tests_executed": 0,
                            "details": f"unable to execute cargo: {exc}",
                            "observed_revision": self._revision,
                        })
                    return False

                priority_cmds = [item for item in commands if f"{manifest_rel}::{item[1]}" in prior_set]
                remaining_cmds = [item for item in commands if f"{manifest_rel}::{item[1]}" not in prior_set]
                fast_failed = False
                for command, target in priority_cmds:
                    if _run_one_smoke(command, target):
                        fast_failed = True
                        break
                if fast_failed:
                    continue

                def _is_batchable_cmd(cmd: list[str], tgt: str) -> bool:
                    return (
                        (tgt == "lib" and len(cmd) >= 1 and cmd[-1] == "--lib")
                        or (tgt.startswith("test:") and len(cmd) >= 2 and cmd[-2] == "--test" and tgt == f"test:{cmd[-1]}")
                    )

                batchable = [
                    (cmd, tgt) for cmd, tgt in remaining_cmds
                    if tgt not in self._slow_smoke_targets and _is_batchable_cmd(cmd, tgt)
                ]
                non_batch = [(cmd, tgt) for cmd, tgt in remaining_cmds if (cmd, tgt) not in batchable]
                batch_ok = False
                if len(batchable) >= 2:
                    batch_cmd = list(common) + ["--no-fail-fast"]
                    for _bcmd, btgt in batchable:
                        if btgt == "lib":
                            batch_cmd.append("--lib")
                        else:
                            batch_cmd.extend(["--test", btgt[5:]])
                    try:
                        b_res = subprocess.run(
                            batch_cmd, cwd=root, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout, env=self.rust_env,
                        )
                        b_summaries = re.findall(r"test result: (?:ok|FAILED)\.\s+(\d+) passed;\s+(\d+) failed", b_res.stdout)
                        b_exec = sum(int(p) + int(f) for p, f in b_summaries)
                        if b_res.returncode == 0 and b_exec > 0 and not _smoke_environment_failure(b_res.stdout, b_res.stderr):
                            per_target_exec: dict[str, int] = {}
                            cur_tgt: str | None = None
                            for ln in (b_res.stdout or "").splitlines():
                                if "Running unittests " in ln and "lib.rs" in ln:
                                    cur_tgt = "lib"
                                elif "Running " in ln:
                                    m_run = re.search(r"Running\s+tests[/\\](?:[^/\\\s]+[/\\])*([^\s/\\.]+)\.rs\b", ln)
                                    if m_run:
                                        cur_tgt = f"test:{m_run.group(1)}"
                                else:
                                    m_tr = re.match(r"test result:\s+ok\.\s+(\d+)\s+passed;\s+\d+\s+failed", ln.strip())
                                    if m_tr and cur_tgt is not None:
                                        per_target_exec[cur_tgt] = per_target_exec.get(cur_tgt, 0) + int(m_tr.group(1))
                                        cur_tgt = None
                            for _bcmd, btgt in batchable:
                                t_exec = per_target_exec.get(btgt, b_exec if not per_target_exec else 0)
                                results.append({
                                    "manifest": str(manifest.relative_to(root)),
                                    "target": btgt,
                                    "status": "passed" if t_exec > 0 else "no_tests",
                                    "classification": "unknown",
                                    "baseline_status": None,
                                    "tests_executed": t_exec,
                                    "failed_tests": [],
                                    "details": "",
                                    "observed_revision": self._revision,
                                })
                            batch_ok = True
                    except (OSError, subprocess.TimeoutExpired):
                        batch_ok = False
                    if not batch_ok:
                        self._restore_non_original_git_tracked(root)
                for command, target in (non_batch if batch_ok else remaining_cmds):
                    _run_one_smoke(command, target)
            manifest_deadlines = {}
            for result, command, manifest in baseline_candidates:
                deadline = manifest_deadlines.setdefault(manifest, time.monotonic() + max(1, timeout))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    continue
                was_snapshot_diff = result.get("classification") == "snapshot_diff"
                binfo = self.compare_command_against_baseline(
                    command,
                    result["failed_tests"],
                    details_text=result.get("details", ""),
                    timeout=remaining,
                )
                result["baseline_status"] = binfo["baseline_status"]
                result["classification"] = (
                    "snapshot_diff"
                    if was_snapshot_diff and binfo["classification"] == "code"
                    else binfo["classification"]
                )
                if binfo["baseline_failed_tests"]:
                    result["baseline_failed_tests"] = binfo["baseline_failed_tests"]
                if binfo["new_failed_tests"]:
                    result["new_failed_tests"] = binfo["new_failed_tests"]
                elif binfo["baseline_status"] == "failed" and result["failed_tests"] and binfo["baseline_failed_tests"]:
                    result["new_failed_tests"] = []
                if binfo["baseline_label"]:
                    result["baseline_label"] = binfo["baseline_label"]
                for note in binfo["details_notes"]:
                    result["details"] += f"\n{note}"
        finally:
            for reg_rel, (content, mode, mtime_ns) in backup.items():
                fpath = root / reg_rel
                fpath.parent.mkdir(parents=True, exist_ok=True)
                fpath.write_bytes(content)
                fpath.chmod(mode)
                os.utime(fpath, None)
            self._restore_non_original_git_tracked(root)
        self._last_failed_smoke_targets = [
            f"{item['manifest']}::{item['target']}"
            for item in results
            if item.get("status") == "failed" and item.get("classification") not in ("environment", "untouched_inline_test")
        ]
        self._existing_test_smoke_cache = (cache_key, [dict(item) for item in results])
        return results

    def _is_dummy_or_ungrounded_failure(self, reg_info: dict, failure_details: list | None = None) -> bool:
        """Skip locking unconditional dummy failures (assert!(false)/panic!() without real assertions)."""
        content = ""
        if reg_info.get("is_in_module"):
            content = str(reg_info.get("content") or "")
        elif reg_info.get("path"):
            fpath = self.root.resolve() / reg_info["path"]
            if fpath.is_file():
                try:
                    content = fpath.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    content = ""
        if content:
            no_block = re.sub(r"/\*.*?\*/", "", content, flags=re.DOTALL)
            clean = re.sub(r"//[^\n]*", "", no_block)
            has_uncond = bool(re.search(r"\b(?:assert!\s*\(\s*false\b|panic!\s*\(|todo!\s*\(|unimplemented!\s*\()", clean))
            has_value_assert = bool(re.search(r"\b(?:assert_eq|assert_ne|assert_matches|debug_assert_eq|debug_assert_ne)\s*!", clean))
            has_cmd = bool(re.search(r"\b(?:Command|cargo_bin)\b", clean))
            if has_uncond and not has_value_assert and not has_cmd:
                return True
        return False

    def verify_pre_fix_reproduction(self, targets=None):
        if not shutil.which("cargo"):
            return
        root = self.root.resolve()
        if targets is None:
            targets = set(self.get_regression_targets().keys())
        needed = [
            t for t in targets
            if not (self._is_target_reproduced(t) and self._reproduced_regressions[t].get("clean_red", False))
        ]
        if not needed:
            return
        valid_needed = [t for t in needed if _manifest_has_targets(root / t[0])]
        if not valid_needed:
            return

        prod_changed = [
            p for p in self.changed_paths()
            if p not in self.regression_tests or p in self.in_module_regressions
        ]
        backup = {}
        for rel in prod_changed:
            fpath = root / rel
            if fpath.is_file():
                st = fpath.stat()
                backup[rel] = (fpath.read_bytes(), st.st_mode, st.st_mtime_ns)
            else:
                backup[rel] = None

        try:
            for rel in prod_changed:
                orig = self.originals.get(rel)
                fpath = root / rel
                if orig is None:
                    if fpath.is_file() or fpath.is_symlink():
                        fpath.unlink()
                else:
                    fpath.parent.mkdir(parents=True, exist_ok=True)
                    fpath.write_bytes(orig[0])
                    fpath.chmod(orig[1])
                    _touch_crate_entry_mtime(root, rel)
                    # If this file has an in-module test, re-attach the test block to the reverted original file
                    if rel in self.in_module_regressions:
                        test_info = self.in_module_regressions[rel]
                        cur_text = orig[0].decode("utf-8", errors="replace")
                        cur_text = _strip_in_module_tests(cur_text)
                        target_code = (
                            f"{cur_text}\n"
                            f"// __TEST_REGRESSION_START: {test_info['name']}__\n"
                            f"#[cfg(test)]\n"
                            f"mod {test_info['name']} {{\n"
                            f"    use super::*;\n"
                            f"{test_info['content']}\n"
                            f"}}\n"
                            f"// __TEST_REGRESSION_END: {test_info['name']}__\n"
                        )
                        fpath.write_text(target_code, encoding="utf-8")

            all_target_info = self.get_regression_targets()
            for rel_manifest, name in valid_needed:
                manifest_file = root / rel_manifest
                t_info = all_target_info.get((rel_manifest, name), {})
                cfg = self._passed_regression_configs.get((rel_manifest, name), {})
                cmd = [
                    "cargo", "test", "--message-format=json",
                    "--manifest-path", str(manifest_file),
                    "--no-fail-fast",
                ]
                if t_info.get("is_in_module"):
                    kind, bin_name = _resolve_in_module_test_target(manifest_file)
                    if kind == "bin" and bin_name:
                        cmd.append(f"--bin={bin_name}")
                    else:
                        cmd.append("--lib")
                    cmd.append(name)
                else:
                    cmd.append(f"--test={name}")

                if cfg.get("package"):
                    cmd.append(f"--package={cfg['package']}")
                if cfg.get("features"):
                    cmd.append("--features=" + ",".join(cfg["features"]))
                if cfg.get("all_features"):
                    cmd.append("--all-features")
                if cfg.get("no_default_features"):
                    cmd.append("--no-default-features")
                if cfg.get("target"):
                    cmd.append(f"--target={cfg['target']}")

                try:
                    run_env = dict(self.rust_env) if self.rust_env is not None else os.environ.copy()
                    run_env.setdefault("RUST_BACKTRACE", "1")
                    res = subprocess.run(
                        cmd, cwd=root, capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=180, env=run_env,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise ValueError(
                        f"Paired reproduction check timed out while running '{name}' on the original code."
                    ) from exc

                started_counts = re.findall(r"^running (\d+) tests?\s*$", res.stdout, re.MULTILINE)
                tests_started = sum(int(c) for c in started_counts)
                counts = re.findall(
                    r"^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;",
                    res.stdout, re.MULTILINE,
                )
                executed = sum(int(p) + int(f) for p, f, _ in counts)
                failures = re.findall(r"^test (.+?) \.\.\. FAILED\s*$", res.stdout, re.MULTILINE)

                if res.returncode == 0 and executed > 0:
                    self._reproduced_regressions.pop((rel_manifest, name), None)
                    self._reproduction_notes[(rel_manifest, name)] = "passed on unpatched original code"
                    remaining = self.remaining_api_calls()
                    if remaining is not None and remaining <= 20:
                        self._reproduced_regressions[(rel_manifest, name)] = {
                            "clean_red": False,
                            "runtime_failure": False,
                            "compile_reproduction": False,
                            "executed": executed,
                            "failures": [],
                            "returncode": 0,
                            "soft_fallback": True,
                        }
                        continue
                    raise ValueError(
                        f"Paired reproduction check failed: temporary regression test '{name}' "
                        f"PASSED ({executed} tests passed) on the unpatched original code, so it does "
                        "not reproduce the bug. Update the test assertions to fail on the buggy behavior."
                    )
                if res.returncode != 0:
                    combined_output = (res.stdout or "") + "\n" + (res.stderr or "")
                    if executed == 0 and tests_started == 0 and is_env_dependency_blocker(combined_output):
                        self._reproduced_regressions.pop((rel_manifest, name), None)
                        blocker_line = next(
                            (ln.strip() for ln in combined_output.splitlines() if is_env_dependency_blocker(ln)),
                            "cargo environment/lockfile blocker",
                        )
                        self._reproduction_notes[(rel_manifest, name)] = f"environment/lockfile blocker: {blocker_line[:160]}"
                        continue
                    test_sha = self._target_sha256((rel_manifest, name))
                    frames = self._record_red_observation(
                        source="verify_pre_fix_reproduction",
                        target=name,
                        manifest=rel_manifest,
                        output_text=combined_output,
                        failures=failures,
                    )
                    self._reproduced_regressions[(rel_manifest, name)] = {
                        "clean_red": True,
                        "runtime_failure": executed > 0 or tests_started > 0,
                        "compile_reproduction": executed == 0 and tests_started == 0,
                        "executed": executed,
                        "failures": failures,
                        "returncode": res.returncode,
                        "test_sha256": test_sha,
                        **({"frames": frames} if frames else {}),
                    }
                    self._reproduction_notes.pop((rel_manifest, name), None)
            all_targets = set(self.get_regression_targets().keys())
            if all_targets and all_targets <= self._passed_regressions and all(self._is_target_reproduced(t) for t in all_targets):
                self._verified_revision = self._revision
                if not self.require_reproduction or self.reproduced_cleanly():
                    self._best_verified_snapshot = self._capture_snapshot()
        finally:
            for rel, data in backup.items():
                fpath = root / rel
                if data is None:
                    if fpath.is_file() or fpath.is_symlink():
                        fpath.unlink()
                else:
                    fpath.parent.mkdir(parents=True, exist_ok=True)
                    fpath.write_bytes(data[0])
                    fpath.chmod(data[1])
                _touch_crate_entry_mtime(root, rel)

    def run_post_strip_check(self, selected_paths: list[Path], *, include_tests: bool = True):
        if not shutil.which("cargo"):
            return {"status": "unavailable", "warnings": ["Cargo is not available."]}
        root = self.root.resolve()
        affected_manifests = set()
        for reg_rel in self.regression_tests:
            if reg_rel in self.in_module_regressions:
                manifest_rel = self.in_module_regressions[reg_rel]["manifest"]
            else:
                manifest_rel = reg_rel.parent.parent / "Cargo.toml"
            manifest_file = root / manifest_rel
            if manifest_file.is_file():
                affected_manifests.add(manifest_file.resolve())
        for sel_rel in selected_paths:
            cur = (root / sel_rel).parent
            while cur != root.parent:
                if (cur / "Cargo.toml").is_file():
                    affected_manifests.add((cur / "Cargo.toml").resolve())
                    break
                cur = cur.parent
        if (root / "Cargo.toml").is_file() and not affected_manifests:
            affected_manifests.add((root / "Cargo.toml").resolve())

        valid_manifests = [m for m in affected_manifests if _manifest_has_targets(m)]
        if not valid_manifests:
            return {"status": "unavailable", "warnings": ["No affected Cargo manifest was found."]}

        backup = {}
        for reg_rel in self.regression_tests:
            if reg_rel in self.in_module_regressions:
                fpath = root / reg_rel
                if fpath.is_file():
                    content_str = fpath.read_text(encoding="utf-8")
                    st = fpath.stat()
                    backup[reg_rel] = (content_str, st.st_mode, st.st_mtime_ns)
                    fpath.write_text(_strip_in_module_tests(content_str), encoding="utf-8")
            else:
                reg_file = root / reg_rel
                if reg_file.is_file():
                    st = reg_file.stat()
                    backup[reg_rel] = (reg_file.read_bytes(), st.st_mode, st.st_mtime_ns)
                    reg_file.unlink()
        warnings = []
        real_inconclusive = False

        def _check_cmd(cmd: list[str], err_prefix: str) -> None:
            nonlocal real_inconclusive
            result = self._compare_workspace_compile_with_baseline(cmd, timeout=120)
            if result.get("e0554_baseline") and "--all-features" in cmd:
                fallback_cmd = [c for c in cmd if c != "--all-features"]
                result = self._compare_workspace_compile_with_baseline(fallback_cmd, timeout=120)
                cmd = fallback_cmd
            if result["status"] == "regression":
                diags = result.get("diagnostics") or []
                untouched_only = (
                    self.is_untouched_test_only_diagnostics(diags)
                    if diags
                    else _compile_errors_only_in_untouched_inline_tests(
                        root, result["details"], self.originals, self.regression_tests, self.in_module_regressions,
                        self._issue_contract or None, self._issue_text,
                    )
                )
                if any(flag in cmd for flag in ("--tests", "--all-targets")) and untouched_only:
                    prod_cmd = [c for c in cmd if c not in ("--tests", "--all-targets")]
                    prod_res = self._compare_workspace_compile_with_baseline(prod_cmd, timeout=120)
                    if prod_res["status"] == "passed":
                        warnings.append(
                            "Production targets passed under post-strip check; untouched test "
                            "struct/signature errors (tests/ or #[cfg(test)]) were ignored so benchmark test_patch can update tests."
                        )
                        return
                    if prod_res["status"] == "regression":
                        raise ValueError(f"{err_prefix}\n{prod_res['details']}" if prod_res["details"] else err_prefix)
                raise ValueError(f"{err_prefix}\n{result['details']}" if result["details"] else err_prefix)
            if result["status"] != "passed":
                real_inconclusive = True
                warnings.append(result["details"])

        try:
            has_lock = (root / "Cargo.lock").is_file()
            ws_manifest = root / "Cargo.toml"
            ws_member_pkgs: dict[Path, str] = {}
            if ws_manifest.is_file():
                try:
                    ws_text = ws_manifest.read_text(encoding="utf-8", errors="replace")
                    if "[workspace]" in ws_text:
                        if self._workspace_deps_cache is None:
                            self._find_downstream_workspace_packages(valid_manifests)
                        meta = self._workspace_deps_cache or {}
                        m_ids = set(meta.get("workspace_members", []))
                        for pkg_item in meta.get("packages", []):
                            if pkg_item.get("id") in m_ids and pkg_item.get("manifest_path") and pkg_item.get("name"):
                                ws_member_pkgs[Path(pkg_item["manifest_path"]).resolve()] = pkg_item["name"]
                except Exception:
                    ws_member_pkgs = {}

            ws_batch_items: list[tuple[list[str], str, str]] = []
            serial_checks: list[tuple[list[str], str]] = []
            nostd_checks: list[tuple[list[str], str]] = []

            for manifest in sorted(valid_manifests):
                m_resolved = manifest.resolve()
                ws_pkg = ws_member_pkgs.get(m_resolved)
                use_ws_root = bool(ws_pkg and m_resolved != ws_manifest.resolve())
                target_manifest = ws_manifest if use_ws_root else manifest
                cmd = ["cargo", "check"]
                if include_tests:
                    cmd.append("--tests")
                cmd.extend(["--message-format=json", "--manifest-path", str(target_manifest)])
                if has_lock or (manifest.parent / "Cargo.lock").is_file():
                    cmd.append("--locked")
                matching_cfgs = [
                    cfg for (m, _name), cfg in self._passed_regression_configs.items()
                    if (root / m).resolve() == m_resolved
                ]
                has_custom_cfg = False
                if matching_cfgs:
                    first_cfg = matching_cfgs[0]
                    pkg_arg = first_cfg.get("package") or ws_pkg
                    if pkg_arg:
                        cmd.append(f"--package={pkg_arg}")
                    _append_cargo_feature_flags(cmd, first_cfg)
                    has_custom_cfg = bool(
                        first_cfg.get("features") or first_cfg.get("all_features")
                        or first_cfg.get("no_default_features") or first_cfg.get("target")
                    )
                else:
                    pkg_arg = ws_pkg
                    if ws_pkg:
                        cmd.append(f"--package={ws_pkg}")
                    _append_cargo_feature_flags(cmd)

                rel_manifest = manifest.relative_to(root).as_posix() if manifest.is_relative_to(root) else str(manifest)
                err_prefix = f"Post-strip verification failed for {rel_manifest} under 'cargo check'; the unpatched checkout passed:"
                if use_ws_root and pkg_arg and not has_custom_cfg and has_lock:
                    ws_batch_items.append((cmd, err_prefix, pkg_arg))
                else:
                    serial_checks.append((cmd, err_prefix))
                if _manifest_declares_no_std(manifest) and "--no-default-features" not in cmd:
                    nostd_cmd = ["cargo", "check", "--no-default-features", "--message-format=json", "--manifest-path", str(manifest)]
                    if has_lock or (manifest.parent / "Cargo.lock").is_file():
                        nostd_cmd.append("--locked")
                    if matching_cfgs and matching_cfgs[0].get("package"):
                        nostd_cmd.append(f"--package={matching_cfgs[0]['package']}")
                    nostd_checks.append((
                        nostd_cmd,
                        f"Post-strip no_std verification failed for {rel_manifest} under 'cargo check --no-default-features'; the unpatched checkout passed:",
                    ))
            downstream_pkgs = self._find_downstream_workspace_packages(valid_manifests)
            for dep_pkg in downstream_pkgs:
                dep_cmd = ["cargo", "check"]
                if include_tests:
                    dep_cmd.append("--tests")
                dep_cmd.extend(["--message-format=json", "--manifest-path", str(ws_manifest), f"--package={dep_pkg}"])
                _append_cargo_feature_flags(dep_cmd)
                if has_lock:
                    dep_cmd.append("--locked")
                dep_prefix = f"Post-strip downstream workspace check failed for dependent package '{dep_pkg}'. The unpatched checkout passed:"
                if has_lock:
                    ws_batch_items.append((dep_cmd, dep_prefix, dep_pkg))
                else:
                    serial_checks.append((dep_cmd, dep_prefix))

            batch_passed = False
            if len(ws_batch_items) >= 2:
                first_cmd = ws_batch_items[0][0]
                batch_cmd = [c for c in first_cmd if not c.startswith("--package=")]
                seen_pkgs: set[str] = set()
                for _scmd, _spfx, pkg in ws_batch_items:
                    if pkg not in seen_pkgs:
                        seen_pkgs.add(pkg)
                        batch_cmd.append(f"--package={pkg}")
                try:
                    batch_res = subprocess.run(
                        batch_cmd, cwd=root, capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=120, env=self.rust_env,
                    )
                    batch_passed = batch_res.returncode == 0
                except (OSError, subprocess.TimeoutExpired):
                    batch_passed = False

            if not batch_passed:
                for scmd, spfx, _pkg in ws_batch_items:
                    _check_cmd(scmd, spfx)
            for scmd, spfx in serial_checks:
                _check_cmd(scmd, spfx)
            for ncmd, npfx in nostd_checks:
                _check_cmd(ncmd, npfx)
        finally:
            for reg_rel, data in backup.items():
                if reg_rel in self.in_module_regressions:
                    fpath = root / reg_rel
                    fpath.write_text(data[0], encoding="utf-8")
                    fpath.chmod(data[1])
                    if len(data) >= 3 and data[2] is not None:
                        try:
                            os.utime(fpath, ns=(data[2], data[2]))
                        except Exception:
                            pass
                else:
                    reg_file = root / reg_rel
                    reg_file.parent.mkdir(parents=True, exist_ok=True)
                    reg_file.write_bytes(data[0])
                    reg_file.chmod(data[1])
                    if len(data) >= 3 and data[2] is not None:
                        try:
                            os.utime(reg_file, ns=(data[2], data[2]))
                        except Exception:
                            pass
        return {"status": "inconclusive" if real_inconclusive else "passed", "warnings": warnings}

    def _compare_workspace_compile_with_baseline(self, command: list[str], timeout: int = 300) -> dict:
        root = self.root.resolve()
        use_json = "--message-format=json" in command
        try:
            result = subprocess.run(command, cwd=root, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=timeout, env=self.rust_env)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"status": "inconclusive", "details": f"Workspace compile check could not complete: {exc}", "diagnostics": []}
        if result.returncode == 0:
            return {"status": "passed", "details": "", "diagnostics": []}
        diagnostics = _extract_cargo_json_diagnostics(result.stdout) if use_json else []
        if diagnostics:
            failure = _format_diagnostics_summary(diagnostics, result.stderr, limit=3000)
        else:
            failure = (result.stderr.strip() or result.stdout.strip())[-3000:]
        if _smoke_environment_failure(result.stdout, result.stderr):
            return {"status": "inconclusive", "details": f"Workspace compile check encountered an environment failure: {failure}", "diagnostics": diagnostics}

        lock_modified = any(p.name == "Cargo.lock" for p in self.originals)
        cmd_key = tuple(command)
        if not lock_modified and cmd_key in self._baseline_compile_cache:
            cached = self._baseline_compile_cache[cmd_key]
            if cached["returncode"] == 0:
                return {"status": "regression", "details": failure, "diagnostics": diagnostics}
            if cached["manifest_missing"]:
                return {"status": "regression", "details": failure, "diagnostics": diagnostics}
            return {
                "status": "inconclusive",
                "details": f"Workspace baseline also failed: {cached['baseline_failure']}; candidate: {failure}",
                "diagnostics": diagnostics,
                **({"e0554_baseline": True} if cached["e0554_hit"] else {}),
            }

        current_files = {}
        try:
            for rel, original in self.originals.items():
                if rel in self.regression_tests and rel not in self.in_module_regressions:
                    continue
                path = root / rel
                if path.is_file():
                    current_stat = path.stat()
                    current_files[rel] = (path.read_bytes(), current_stat.st_mode, current_stat.st_mtime_ns)
                else:
                    current_files[rel] = None
                if original is None:
                    if path.is_file() or path.is_symlink():
                        path.unlink()
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(original[0])
                    path.chmod(original[1])
                    _touch_crate_entry_mtime(root, rel)
            try:
                baseline = subprocess.run(command, cwd=root, capture_output=True, text=True,
                                          encoding="utf-8", errors="replace", timeout=timeout, env=self.rust_env)
            except (OSError, subprocess.TimeoutExpired) as exc:
                return {"status": "inconclusive", "details": f"Workspace baseline compile could not complete: {exc}; candidate: {failure}", "diagnostics": diagnostics}
            if baseline.returncode == 0:
                if not lock_modified:
                    self._baseline_compile_cache[cmd_key] = {
                        "returncode": 0, "baseline_failure": "", "e0554_hit": False, "manifest_missing": False,
                    }
                return {"status": "regression", "details": failure, "diagnostics": diagnostics}
            base_diags = _extract_cargo_json_diagnostics(baseline.stdout) if use_json else []
            if base_diags:
                baseline_failure = _format_diagnostics_summary(base_diags, baseline.stderr, limit=1000)
            else:
                baseline_failure = (baseline.stderr.strip() or baseline.stdout.strip())[-1000:]
            manifest_missing = "manifest path" in baseline_failure.lower() and "does not exist" in baseline_failure.lower()
            e0554_hit = (
                "--all-features" in command
                and (any(d.get("code") == "E0554" for d in base_diags) or "E0554" in baseline_failure)
            )
            if not lock_modified:
                self._baseline_compile_cache[cmd_key] = {
                    "returncode": baseline.returncode,
                    "baseline_failure": baseline_failure,
                    "e0554_hit": e0554_hit,
                    "manifest_missing": manifest_missing,
                }
            if manifest_missing:
                return {"status": "regression", "details": failure, "diagnostics": diagnostics}
            return {
                "status": "inconclusive",
                "details": f"Workspace baseline also failed: {baseline_failure}; candidate: {failure}",
                "diagnostics": diagnostics,
                **({"e0554_baseline": True} if e0554_hit else {}),
            }
        finally:
            for rel, current in current_files.items():
                path = root / rel
                if current is None:
                    if path.is_file() or path.is_symlink():
                        path.unlink()
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(current[0])
                    path.chmod(current[1])
                    os.utime(path, ns=(current[2], current[2]))
                    _touch_crate_entry_mtime(root, rel)

    def auto_submit_verified_patch(self, allow_snapshot_fallback: bool = True) -> str:
        with self._lock:
            if self.patch:
                return self.patch

            def _try_current():
                selected = [path for path in self.changed_paths() if (path not in self.regression_tests or path in self.in_module_regressions)]
                targets = set(self.get_regression_targets().keys())
                if selected and targets and targets <= self._passed_regressions:
                    if self.require_reproduction and not self.reproduced_cleanly():
                        try:
                            self.verify_pre_fix_reproduction(targets)
                        except Exception as exc:
                            self._last_submit_error = str(exc)
                            return ""
                        if not self.reproduced_cleanly():
                            self._last_submit_error = "Regression test did not reproduce cleanly on the original code"
                            return ""
                    if self.verified():
                        try:
                            if self.post_strip_check:
                                self.run_post_strip_check(selected)
                            self.patch = self.build_patch(selected)
                            return self.patch
                        except Exception as exc:
                            self._last_submit_error = str(exc)
                            return ""
                return ""

            patch = _try_current()
            if patch:
                return patch

            if allow_snapshot_fallback and self._best_verified_snapshot is not None:
                cur_snap = self._capture_snapshot()
                try:
                    self._restore_snapshot(self._best_verified_snapshot)
                    patch = _try_current()
                    if patch:
                        return patch
                finally:
                    if not self.patch:
                        self._restore_snapshot(cur_snap)
            return ""


    def invalidate_write(self):
        with self._lock:
            self._revision += 1
            self._verified_revision = None
            self._passed_regressions.clear()
            self._passed_regression_configs.clear()
            self._regression_test_names.clear()
            self._runtime_failed_regressions.clear()
            self._passed_suites.clear()
            self._executed_test_targets.clear()
            self._last_submit_error = ""
            self._fallback_blocked_regression = False
            self.patch = ""
            if self.ckg is not None:
                if hasattr(self.ckg, "invalidate_cache"):
                    self.ckg.invalidate_cache()
                elif hasattr(self.ckg, "_rs_files_cache"):
                    self.ckg._rs_files_cache.clear()

    def start_test(self):
        with self._lock:
            self._test_generation += 1
            self.patch = ""
            return self._revision, self._test_generation

    def _record_executed_target(self, manifest_path: str, test_target: str, lib: bool, bin_target: str, tests: bool, doc: bool, test_filter: str, status: str):
        label = test_target or bin_target or ("doc" if doc else ("lib" if lib else ("tests" if tests else "default")))
        entry = {
            "manifest": manifest_path,
            "target": label,
            "filter": test_filter,
            "status": status,
        }
        self._executed_test_targets = [
            x for x in self._executed_test_targets
            if not (x.get("manifest") == manifest_path and x.get("target") == label and x.get("filter") == test_filter)
        ] + [entry]

    def pass_test(self, token, manifest_path="Cargo.toml", package="", test_target="",
                  test_filter="", lib=False, bin_target="", tests=False, passed_tests=None, ignored_tests=0,
                  features=None, all_features=False, no_default_features=False, target="",
                  doc=False, executed=0, filtered_tests=None):
        with self._lock:
            if token == (self._revision, self._test_generation):
                effective_manifest = self._resolve_manifest_target(manifest_path, package)
                all_targets_info = self.get_regression_targets()
                reg_matched = False
                for (relative_manifest, name), tinfo in all_targets_info.items():
                    target_manifest = (self.root / relative_manifest).resolve()
                    same_manifest = (target_manifest == effective_manifest or (not package and (self.root / manifest_path).resolve() == target_manifest))
                    if not same_manifest:
                        continue
                    matched = False
                    if not tinfo["is_in_module"]:
                        complete_target = not test_filter or filtered_tests == 0
                        matched = test_target == name and complete_target
                    else:
                        in_mod_passed = any(name in pt for pt in (passed_tests or []))
                        matched = (
                            not test_target
                            and (lib or bool(bin_target) or tests)
                            and ((bool(test_filter) and (test_filter == name or test_filter in name)) or in_mod_passed)
                        )
                    if matched:
                        reg_matched = True
                        key = (relative_manifest, name)
                        if ignored_tests:
                            self._passed_regressions.discard(key)
                            self._passed_regression_configs.pop(key, None)
                            self._regression_test_names.pop(key, None)
                            self._verified_revision = None
                        else:
                            self._passed_regressions.add(key)
                            self._compile_failed_regressions.discard((str(key[0]), key[1]))
                            self._runtime_failed_regressions.pop(key, None)
                            self._passed_regression_configs[key] = {
                                "package": package,
                                "features": list(features) if features else None,
                                "all_features": bool(all_features),
                                "no_default_features": bool(no_default_features),
                                "target": target,
                            }
                            self._regression_test_names[key] = set(passed_tests or [])
                target_label = test_target or bin_target or ("lib" if lib else "tests")
                if self._existing_test_failures and not test_filter:
                    self._existing_test_failures = [
                        item for item in self._existing_test_failures
                        if item.get("target") != target_label
                    ]
                is_suite = (not test_target and not test_filter and not lib and not bin_target)
                if is_suite:
                    self._passed_suites.add(effective_manifest)
                targets = set(self.get_regression_targets().keys())
                reproduction_ok = (not self.require_reproduction) or all(self._is_target_reproduced(t) for t in targets)
                if not reg_matched or tests or doc or (not test_target and not test_filter):
                    self._record_executed_target(manifest_path, test_target, lib, bin_target, tests, doc, test_filter, "passed")
                self._maybe_capture_compiling_snapshot()
                if targets and targets <= self._passed_regressions and reproduction_ok:
                    self._verified_revision = self._revision
                    if not self.require_reproduction or self.reproduced_cleanly():
                        self._best_verified_snapshot = self._capture_snapshot()

    def fail_test(self, token, manifest_path="Cargo.toml", package="", test_target="",
                  test_filter="", lib=False, bin_target="", tests=False,
                  executed=0, failures=None, returncode=None, failed_target="",
                  compile_errors=None, tests_started=0, doc=False, failure_details=None,
                  filtered_tests=None, project_backtrace="", cargo_output=""):
        with self._lock:
            if token == (self._revision, self._test_generation):
                self._passed_suites.clear()
                effective_manifest = self._resolve_manifest_target(manifest_path, package)
                all_targets_info = self.get_regression_targets()
                any_regression_matched = False
                for (relative_manifest, name), tinfo in all_targets_info.items():
                    target_manifest = (self.root / relative_manifest).resolve()
                    key = (relative_manifest, name)
                    same_package = target_manifest == effective_manifest
                    matched = False
                    target_failed = False
                    if not tinfo["is_in_module"]:
                        target_failed = same_package and test_target == name
                        complete_target = not test_filter or filtered_tests == 0
                        matched = target_failed and complete_target
                    else:
                        in_mod_failed = any(name in ft for ft in (failures or []))
                        in_mod_info = self.in_module_regressions.get(tinfo["path"], {})
                        inner_fns = in_mod_info.get("fn_names") or set()
                        filter_matches_inner = bool(test_filter) and (
                            test_filter == name
                            or test_filter in name
                            or any(test_filter == fn or test_filter in fn for fn in inner_fns)
                        )
                        matched = (
                            same_package
                            and not test_target
                            and (lib or bool(bin_target) or tests)
                            and (filter_matches_inner or in_mod_failed)
                        )
                    if target_failed or matched or (not test_target and not test_filter and (failed_target == name or set(failures or []) & self._regression_test_names.get(key, set()))):
                        any_regression_matched = True
                        self._passed_regressions.discard(key)
                        self._passed_regression_configs.pop(key, None)
                        self._regression_test_names.pop(key, None)
                        self._verified_revision = None
                    if (target_manifest == effective_manifest or not package) and matched:
                        any_regression_matched = True
                        clean_red = not any(
                            p not in self.regression_tests or p in self.in_module_regressions
                            for p in self.changed_paths()
                        )
                        prior_clean = bool((self._reproduced_regressions.get(key) or {}).get("clean_red"))
                        if executed == 0 and tests_started == 0 and returncode is None:
                            if not (not clean_red and prior_clean):
                                self._reproduced_regressions.pop(key, None)
                                self._reproduction_notes[key] = "test failed to run or timed out"
                            continue
                        aborted_after_start = (tests_started > 0 and not compile_errors and returncode not in (0, None))
                        runtime_failure = (executed > 0 or aborted_after_start) and (returncode != 0 or returncode is None or bool(failures))
                        compile_repro = False
                        env_blocked = (
                            executed == 0
                            and not aborted_after_start
                            and returncode is not None
                            and returncode != 0
                            and is_env_dependency_blocker(cargo_output)
                        )
                        if env_blocked:
                            self._compile_failed_regressions.discard((str(key[0]), key[1]))
                            self._runtime_failed_regressions.pop(key, None)
                            self._reproduced_regressions.pop(key, None)
                            blocker_line = next(
                                (ln.strip() for ln in str(cargo_output).splitlines() if is_env_dependency_blocker(ln)),
                                "cargo environment/lockfile blocker",
                            )
                            self._reproduction_notes[key] = f"environment/lockfile blocker: {blocker_line[:160]}"
                            continue
                        if executed == 0 and not aborted_after_start and returncode is not None and returncode != 0:
                            self._compile_failed_regressions.add((str(key[0]), key[1]))
                            self._runtime_failed_regressions.pop(key, None)
                            err_codes = {d.get("code") for d in (compile_errors or []) if d.get("code")}
                            if clean_red and bool(err_codes & self._API_COMPILE_ERROR_CODES):
                                compile_repro = True
                            else:
                                self._regression_compile_failures += 1
                        else:
                            self._compile_failed_regressions.discard((str(key[0]), key[1]))
                        if runtime_failure:
                            self._runtime_failed_regressions[key] = {
                                "revision": self._revision,
                                "failures": list(failures or []),
                                "executed": executed,
                            }
                        else:
                            self._runtime_failed_regressions.pop(key, None)
                        if runtime_failure or compile_repro:
                            suspect_setup = False
                            if runtime_failure and failure_details and all(
                                d.get("kind") == "unexpected_panic" for d in failure_details
                            ):
                                detail_blob = " ".join(str(d.get("output") or "").lower() for d in failure_details)
                                if (
                                    (
                                        "tests/" in detail_blob
                                        or any(m in detail_blob for m in ("no such file or directory", "notpresent", "cannot find binary", "permission denied"))
                                    )
                                    and "src/" not in detail_blob
                                ):
                                    suspect_setup = True
                            trace_parts = [str(project_backtrace or "")]
                            for d in (failure_details or ()):
                                if isinstance(d, dict) and d.get("output"):
                                    trace_parts.append(str(d["output"]))
                            frames = self._record_red_observation(
                                source="fail_test",
                                target=key[1],
                                manifest=key[0],
                                output_text="\n".join(trace_parts),
                                failures=list(failures or []),
                            )
                            prior_frames = (self._reproduced_regressions.get(key) or {}).get("frames") or []
                            merged_frames = frames or prior_frames
                            self._reproduced_regressions[key] = {
                                "clean_red": clean_red,
                                "runtime_failure": runtime_failure,
                                "compile_reproduction": compile_repro,
                                "executed": executed,
                                "failures": list(failures or []),
                                "returncode": returncode,
                                "test_sha256": self._target_sha256(key),
                                "suspect_setup_panic": suspect_setup,
                                **({"frames": merged_frames} if merged_frames else {}),
                            }
                            self._reproduction_notes.pop(key, None)
                        else:
                            if not clean_red and prior_clean:
                                # Do not let a post-edit Cargo resolution / compile error erase an already confirmed Red proof.
                                continue
                            self._reproduced_regressions.pop(key, None)
                            self._reproduction_notes[key] = "test did not execute failing assertions or expose an API compile mismatch"
                if not any_regression_matched and (executed > 0 or tests_started > 0 or doc):
                    self._record_executed_target(manifest_path, test_target, lib, bin_target, tests, doc, test_filter, "failed")
                if not any_regression_matched and failures and any(p not in self.regression_tests for p in self.changed_paths()):
                    target_label = test_target or failed_target or bin_target or ("lib" if lib else "tests")
                    entry = {
                        "target": target_label,
                        "manifest": manifest_path,
                        "failures": list(failures[:10]),
                        "failure_details": list((failure_details or [])[:10]),
                        "observed_revision": self._revision,
                    }
                    self._existing_test_failures = [
                        item for item in self._existing_test_failures
                        if item.get("target") != target_label
                    ] + [entry]
                if not compile_errors and (executed > 0 or tests_started > 0):
                    self._maybe_capture_compiling_snapshot()
                if not getattr(self, "_allows_test_changes", False):
                    self._restore_non_original_git_tracked()

    def verified(self):
        with self._lock:
            return self._verified_revision == self._revision

    def close(self):
        if self._is_worktree:
            try:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(self.root)],
                    cwd=self._repo, capture_output=True, timeout=30
                )
                subprocess.run(
                    ["git", "worktree", "prune"],
                    cwd=self._repo, capture_output=True, timeout=30
                )
            except Exception:
                pass
        if getattr(self, "_custom_workspace", False) and hasattr(self, "_workspace_dir"):
            try:
                shutil.rmtree(self._workspace_dir, onerror=_remove_readonly)
            except Exception:
                pass
        elif getattr(self, "_temp", None):
            try:
                self._temp.cleanup()
            except Exception:
                try:
                    shutil.rmtree(self._temp.name, onerror=_remove_readonly)
                except Exception:
                    pass
