"""Shared runtime context and budget-notice decorator for PatchState-bound LangChain tools."""

from __future__ import annotations

from functools import wraps
import importlib.util
import json
import re
import shutil
import subprocess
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
_syntax = _loader.load_locate_module("patching/syntax_hygiene.py")
_rust_tools_mod = _loader.load_locate_module("rust_tools.py")

_CFG = _config_mod.DEFAULT_CONFIG
_LOCK_UPDATE_ERROR_RE = re.compile(
    r"(?:cannot update (?:the )?(?:lock file|Cargo\.lock)|"
    r"(?:lock file|Cargo\.lock).{0,300}(?:needs? to be updated|must be updated|--locked was passed))",
    re.IGNORECASE | re.DOTALL,
)
_READ_ONLY_COUNTED_TOOLS = frozenset({
    "read_lines", "search_code", "rust_symbols", "inspect_rust_neighborhood", "cargo_workspace",
})
_MUTATING_RESET_TOOLS = frozenset({"write_file", "edit_file"})


class ToolRuntimeContext:
    """Explicit shared runtime context passed to modular tool builder factories."""

    def __init__(self, *, state: Any, root: Path, rust_env: dict[str, str] | None) -> None:
        self.state = state
        self.root = root
        self.rust_env = rust_env
        self.cargo_check_ref: list[Any] = [None]
        self.cargo_test_ref: list[Any] = [None]
        self.impact_mask_cache: dict[Any, Any] = {}
        self.symbols_mod: Any = None
        self.rust_tools_mod = _rust_tools_mod
        self.cfg = _CFG

    def synchronized(self, function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            with self.state._lock:
                return function(*args, **kwargs)
        return wrapper

    def resolve_path(self, path: str) -> Path:
        if not isinstance(path, str) or not path:
            raise ValueError("Path must be a non-empty string")
        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root) or any(p.lower() == ".git" for p in target.relative_to(self.root).parts):
            raise ValueError("Path must be inside the repository and outside .git")
        return target

    def nearest_manifest_rel(self, rel_paths: list[str]) -> str:
        manifests: set[str] = set()
        for rp in rel_paths:
            cur = (self.root / rp).resolve().parent
            while cur != self.root.parent and cur.is_relative_to(self.root):
                cand = cur / "Cargo.toml"
                if cand.is_file():
                    manifests.add(cand.relative_to(self.root).as_posix())
                    break
                cur = cur.parent
        if len(manifests) == 1:
            return next(iter(manifests))
        if (self.root / "Cargo.toml").is_file():
            return "Cargo.toml"
        return next(iter(sorted(manifests)), "Cargo.toml")

    def cargo_lock_update_warning(self, manifest: Path) -> str:
        if not shutil.which("cargo"):
            return ""
        current = manifest.parent
        lockfile: Path | None = None
        while current == self.root or current.is_relative_to(self.root):
            candidate = current / "Cargo.lock"
            if candidate.is_file():
                lockfile = candidate
                break
            if current == self.root:
                break
            current = current.parent
        if lockfile is None:
            return ""
        try:
            result = subprocess.run(
                [
                    "cargo", "metadata", "--offline", "--locked", "--format-version", "1",
                    "--manifest-path", str(manifest),
                ],
                cwd=self.root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
                env=self.rust_env,
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        if result.returncode == 0:
            return ""
        diagnostics = result.stderr.strip() or result.stdout.strip()
        if not _LOCK_UPDATE_ERROR_RE.search(diagnostics):
            return ""
        lock_rel = lockfile.relative_to(self.root)
        st_lock = lockfile.stat()
        orig_lock_entry = (lockfile.read_bytes(), st_lock.st_mode, st_lock.st_mtime_ns)
        try:
            sync_res = subprocess.run(
                [
                    "cargo", "metadata", "--offline", "--format-version", "1",
                    "--manifest-path", str(manifest),
                ],
                cwd=self.root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                env=self.rust_env,
            )
        except (OSError, subprocess.TimeoutExpired):
            sync_res = None
        if sync_res is not None and sync_res.returncode == 0:
            if lockfile.is_file() and lockfile.read_bytes() != orig_lock_entry[0]:
                if lock_rel not in self.state.originals:
                    self.state.originals[lock_rel] = orig_lock_entry
                return (
                    f"\n[Cargo.lock synced offline] Updated {lock_rel.as_posix()} from the offline cache "
                    "to match Cargo.toml so --locked/--frozen builds succeed."
                )
            return ""
        if lockfile.is_file() and lockfile.read_bytes() != orig_lock_entry[0]:
            lockfile.write_bytes(orig_lock_entry[0])
            lockfile.chmod(orig_lock_entry[1])
        return (
            "\n[Cargo.lock constraint] Cargo reports that this Cargo.toml change needs a lockfile update, "
            "and offline resolution from cache failed. Revert the dependency/feature change "
            "or solve the issue using dependencies already in Cargo.lock."
        )

    @staticmethod
    def load_local(name: str):
        return _loader.load_locate_module(f"{name}.py")


class BudgetNoticeDecorator:
    """Decorator attaching remaining-budget / exploration notices and counting read-only tool calls."""

    def __init__(self, state: Any) -> None:
        self._state = state

    def decorate(self, tool_obj):
        if tool_obj.name == "read_file":
            return tool_obj
        original_func = tool_obj.func
        state = self._state

        @wraps(original_func)
        def wrapped(*args, **kwargs):
            if tool_obj.name in _READ_ONLY_COUNTED_TOOLS:
                with state._lock:
                    state._read_only_calls += 1
            elif tool_obj.name in _MUTATING_RESET_TOOLS:
                with state._lock:
                    state._read_only_calls = 0
            output = original_func(*args, **kwargs)
            notice = state.budget_notice()
            if not notice or not isinstance(output, str):
                return output
            if tool_obj.name == "generate_patch" and state.patch:
                return output
            if output.startswith("{"):
                try:
                    data = json.loads(output)
                    if isinstance(data, dict):
                        data["budget_notice"] = notice
                        return json.dumps(data, ensure_ascii=False)
                except ValueError:
                    pass
            return f"{output}\n\n{notice}"

        tool_obj.func = wrapped
        return tool_obj
