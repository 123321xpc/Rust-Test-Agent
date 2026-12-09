"""Standalone Rust-aware single-agent tools reusing agents/shared."""

from __future__ import annotations

from functools import wraps
import fnmatch
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

_SHARED_DIR = Path(__file__).resolve().parents[1] / "shared"


def _load_shared(name: str, filename: str):
    if name in sys.modules:
        return sys.modules[name]
    path = _SHARED_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load shared module: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


_SUPPORT = _load_shared("shared_baseline_support", "baseline_support.py")
_CONSTRAINTS = _load_shared("shared_file_constraints", "file_constraints.py")
_RUST_SYMBOLS = _load_shared("shared_rust_symbols", "rust_symbols.py")
_RUST_EXPLAIN = _load_shared("shared_rust_error_explain", "rust_error_explain.py")

IsolatedRepoWorkspace = _SUPPORT.IsolatedRepoWorkspace
run_shell_command = _SUPPORT.run_shell_command
truncate_output = _SUPPORT.truncate_output
_remove_readonly = _SUPPORT._remove_readonly


def _format_edit_snippet(content: str, line_ranges: list[tuple[int, int]], context: int = 3) -> str:
    lines = content.splitlines()
    if not lines or not line_ranges:
        return ""
    total = len(lines)
    windows: list[list[int]] = []
    for start, end in sorted(line_ranges):
        w_start = max(1, start - context)
        w_end = min(total, max(start, end) + context)
        if windows and w_start <= windows[-1][1] + 1:
            windows[-1][1] = max(windows[-1][1], w_end)
        else:
            windows.append([w_start, w_end])
    return "\n--\n".join(
        "\n".join(f"{lineno}: {lines[lineno - 1]}" for lineno in range(ws, we + 1))
        for ws, we in windows
    )


def _apply_exact_replacement(content: str, old_text: str, new_text: str) -> tuple[str, tuple[int, int]]:
    if not isinstance(old_text, str) or not old_text:
        raise ValueError("old_text must not be empty")
    if not isinstance(new_text, str):
        raise ValueError("new_text must be a string")

    actual_old, actual_new = old_text, new_text
    pos = content.find(actual_old)
    if pos < 0 and "\r\n" in content and "\r\n" not in old_text and "\n" in old_text:
        crlf_old = old_text.replace("\n", "\r\n")
        if content.find(crlf_old) >= 0:
            actual_old = crlf_old
            actual_new = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
            pos = content.find(actual_old)

    if pos < 0:
        raise ValueError("old_text was not found")
    if content.find(actual_old, pos + 1) >= 0:
        raise ValueError("old_text matches more than once; provide more context")

    start_line = content.count("\n", 0, pos) + 1
    end_line = start_line + actual_new.count("\n")
    updated = content[:pos] + actual_new + content[pos + len(actual_old):]
    return updated, (start_line, end_line)


def _simplify_diagnostic(message: dict[str, Any]) -> dict[str, Any]:
    spans = [
        {
            "file": sp.get("file_name"),
            "line": sp.get("line_start"),
            "end_line": sp.get("line_end"),
            "column": sp.get("column_start"),
            "primary": bool(sp.get("is_primary")),
            "label": sp.get("label"),
        }
        for sp in (message.get("spans") or [])[:4]
    ]
    code_obj = message.get("code") or {}
    return {
        "level": message.get("level"),
        "code": code_obj.get("code") if isinstance(code_obj, dict) else None,
        "message": message.get("message"),
        "spans": spans,
    }


class SingleAgentState:
    """Session state wrapping IsolatedRepoWorkspace for the standalone Rust ReAct agent."""

    def __init__(self, workspace: Any):
        self.workspace = workspace
        self.root = workspace.root
        self.originals = workspace.originals
        self.rust_env = workspace.rust_env
        self.rust_info = workspace.rust_info
        self._lock = workspace._lock
        self._budget_client = None
        self._budget_warning_threshold = 10

    @property
    def patch(self) -> str:
        return self.workspace.patch

    @patch.setter
    def patch(self, value: str) -> None:
        self.workspace.patch = value

    def set_budget(self, client: Any, warning_threshold: int | None = None) -> None:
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
        return remaining if isinstance(remaining, int) else None

    def budget_notice(self) -> str | None:
        remaining = self.remaining_api_calls()
        if remaining is None or remaining > self._budget_warning_threshold:
            return None
        if remaining <= 1:
            return "[BUDGET CRITICAL: <=1 API call left. Call `generate_patch` immediately.]"
        return f"[Budget notice: {remaining} API call(s) remaining. Call `generate_patch` soon.]"

    def changed_paths(self) -> list[Path]:
        return self.workspace.changed_paths()

    def submittable_paths(self) -> list[Path]:
        return self.workspace.submittable_paths()

    def build_patch(self, paths: list[Path]) -> str:
        return self.workspace.build_patch(paths)

    def extract_clean_patch(self) -> str:
        return self.workspace.extract_clean_patch()

    def close(self) -> None:
        self.workspace.close()


def make_tools(
    repo_path,
    benchmark_version: str | None = None,
    require_reproduction: bool = False,
    instance_id: str | None = None,
):
    """Create tools and state for the standalone Rust ReAct baseline; call state.close() afterward."""
    _ = require_reproduction
    workspace = IsolatedRepoWorkspace(
        repo_path,
        prefix="single",
        instance_id=instance_id,
        rust_version=benchmark_version,
    )
    state = SingleAgentState(workspace)
    root = state.root.resolve()
    rust_env = workspace.rust_env

    def synchronized(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            with state._lock:
                return function(*args, **kwargs)
        return wrapper

    def _prohibited_git_rename_targets() -> set[Path]:
        prohibited: set[Path] = set()
        if not workspace._is_git:
            return prohibited
        try:
            raw = subprocess.run(
                ["git", "-c", "core.quotepath=false", "status", "--porcelain", "-z", "-uall"],
                cwd=root,
                capture_output=True,
                check=True,
            ).stdout
            tokens = raw.split(b"\x00")
            idx = 0
            while idx < len(tokens):
                entry = tokens[idx]
                idx += 1
                if len(entry) < 4:
                    continue
                status = entry[:2].decode("ascii", errors="replace")
                if status[0] in ("R", "C") or status[1] in ("R", "C"):
                    p1 = Path(entry[3:].decode("utf-8", errors="surrogateescape"))
                    p2 = Path(tokens[idx].decode("utf-8", errors="surrogateescape")) if idx < len(tokens) and tokens[idx] else None
                    if p2 is not None:
                        idx += 1
                    if _CONSTRAINTS.is_prohibited_path(p1.as_posix()) or (p2 is not None and _CONSTRAINTS.is_prohibited_path(p2.as_posix())):
                        prohibited.add(p1)
                        if p2 is not None:
                            prohibited.add(p2)
        except Exception:
            pass
        return prohibited

    def _revert_prohibited_changes(pre_snapshots: dict[Path, tuple | None]) -> list[str]:
        reverted: list[str] = []
        rename_targets = _prohibited_git_rename_targets()
        for rel in workspace.changed_paths():
            rel_posix = rel.as_posix()
            if rel_posix in workspace._overlaid_lockfiles:
                continue
            violates = _CONSTRAINTS.is_prohibited_path(rel_posix) or rel in rename_targets
            if not violates and rel.suffix == ".rs":
                orig_bytes = workspace.read_original_bytes(rel)
                if orig_bytes is not None:
                    target_file = root / rel
                    cur_text = target_file.read_bytes().decode("utf-8", errors="replace") if target_file.is_file() else None
                    if _CONSTRAINTS.inline_test_edit_error(orig_bytes.decode("utf-8", errors="replace"), cur_text, rel_posix):
                        violates = True
            if not violates:
                continue
            if rel in pre_snapshots:
                _CONSTRAINTS.restore_file_entry(root / rel, pre_snapshots[rel])
            elif workspace._is_git:
                subprocess.run(["git", "reset", "-q", "HEAD", "--", rel_posix], cwd=root, capture_output=True)
                in_head = subprocess.run(
                    ["git", "cat-file", "-e", f"HEAD:{rel_posix}"], cwd=root, capture_output=True,
                ).returncode == 0
                if in_head:
                    subprocess.run(["git", "checkout", "-q", "--", rel_posix], cwd=root, capture_output=True)
                else:
                    tf = root / rel
                    if tf.is_symlink() or tf.is_file():
                        tf.unlink()
                    elif tf.is_dir():
                        shutil.rmtree(tf, onerror=_remove_readonly)
            elif rel in state.originals:
                _CONSTRAINTS.restore_file_entry(root / rel, state.originals[rel])
            else:
                tf = root / rel
                if tf.is_symlink() or tf.is_file():
                    tf.unlink()
            reverted.append(rel_posix)
        return sorted(set(reverted))

    def _validate_rust_edit(relative: Path, previous_text: str, updated_text: str) -> None:
        rel_posix = relative.as_posix()
        reason = _CONSTRAINTS.prohibited_write_reason(rel_posix, allow_regression_hint=False)
        if reason:
            raise ValueError(reason)
        if relative.suffix == ".rs":
            orig_bytes = workspace.read_original_bytes(relative)
            orig_text = orig_bytes.decode("utf-8", errors="replace") if orig_bytes is not None else previous_text
            if orig_text:
                inline_err = _CONSTRAINTS.inline_test_edit_error(orig_text, updated_text, rel_posix)
                if inline_err:
                    raise ValueError(inline_err)

    @tool
    def read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
        """Read 1-based numbered lines from a UTF-8 file (clamped to 500 lines), or list a directory."""
        try:
            target = workspace.resolve_path(path)
            if target.is_dir():
                entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir() if p.name != ".git")
                return "\n".join(entries) or "(empty directory)"
            if not target.is_file():
                raise ValueError(f"File not found: {path}")
            if isinstance(start_line, bool) or isinstance(end_line, bool):
                raise ValueError("start_line and end_line must be integers")
            if start_line < 1 or end_line < start_line:
                raise ValueError("Require 1 <= start_line <= end_line")
            content = target.read_bytes().decode("utf-8")
            lines = content.splitlines()
            if not lines:
                return "(empty file)"
            clamped_end = min(end_line, start_line + 499, len(lines))
            if start_line > len(lines):
                return f"(file has {len(lines)} lines)"
            body = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(start_line, clamped_end + 1))
            if clamped_end < len(lines):
                body += f"\n... ({len(lines) - clamped_end} more lines; total {len(lines)} lines)"
            return body
        except (OSError, UnicodeError, ValueError) as exc:
            return f"Error reading {path}: {exc}"

    @tool
    def search_code(
        query: str,
        path: str = ".",
        file_glob: str = "*",
        regex: bool = False,
        max_results: int = 100,
    ) -> str:
        """Search files in the workspace for a literal substring or regular expression."""
        try:
            if not isinstance(query, str) or not query:
                raise ValueError("query must not be empty")
            if isinstance(max_results, bool) or max_results < 1:
                raise ValueError("max_results must be a positive integer")
            cap = min(max_results, 200)
            target = workspace.resolve_path(path)
            pattern = re.compile(query if regex else re.escape(query))
            skip_dirs = {".git", "target", ".cargo", "node_modules"}
            matches: list[str] = []
            truncated = False

            def _scan_file(file_path: Path) -> None:
                nonlocal truncated
                if truncated:
                    return
                try:
                    raw = file_path.read_bytes()
                except OSError:
                    return
                if b"\x00" in raw[:4096]:
                    return
                text = raw.decode("utf-8", errors="replace")
                rel = file_path.relative_to(root).as_posix()
                for lineno, line in enumerate(text.splitlines(), 1):
                    if pattern.search(line):
                        matches.append(f"{rel}:{lineno}: {line[:240]}")
                        if len(matches) >= cap:
                            truncated = True
                            return

            if target.is_file():
                _scan_file(target)
            elif target.is_dir():
                for dirpath, dirnames, filenames in os.walk(target):
                    dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and not (Path(dirpath) / d).is_symlink())
                    for name in sorted(filenames):
                        if fnmatch.fnmatch(name, file_glob):
                            _scan_file(Path(dirpath) / name)
                            if truncated:
                                break
                    if truncated:
                        break
            else:
                raise ValueError(f"Path not found: {path}")

            if not matches:
                return "No matches found."
            out = "\n".join(matches)
            if truncated:
                out += f"\n... (truncated at {cap} matches)"
            return out
        except (OSError, re.error, ValueError) as exc:
            return f"Error searching {path}: {exc}"

    @tool
    @synchronized
    def write_file(path: str, content: str | None) -> str:
        """Create, overwrite, or delete (`content=None`) a production file in the workspace."""
        try:
            target = workspace.resolve_path(path)
            relative = Path(workspace.relative_posix(target))
            if not relative.parts or (content is not None and not isinstance(content, str)):
                raise ValueError("Provide a file path and string or null content")
            if target.exists() and not target.is_file():
                raise ValueError("Path is not a regular file")
            if content is None and not target.is_file():
                raise ValueError("Cannot delete a missing file")
            previous = target.read_bytes().decode("utf-8", errors="replace") if target.is_file() else ""
            _validate_rust_edit(relative, previous, content or "")
            workspace.record_original(target)
            state.patch = ""
            if content is None:
                target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content.encode("utf-8"))
            return f"Updated {relative.as_posix()} in the working copy."
        except (OSError, UnicodeError, ValueError) as exc:
            return f"Error writing {path}: {exc}"

    @tool
    @synchronized
    def edit_file(path: str, old_text: str, new_text: str) -> str:
        """Replace exact unique `old_text` with `new_text` in an existing UTF-8 production file."""
        try:
            target = workspace.resolve_path(path)
            relative = Path(workspace.relative_posix(target))
            if not target.is_file():
                raise ValueError("File does not exist")
            content = target.read_bytes().decode("utf-8")
            updated, line_range = _apply_exact_replacement(content, old_text, new_text)
            _validate_rust_edit(relative, content, updated)
            workspace.record_original(target)
            state.patch = ""
            target.write_bytes(updated.encode("utf-8"))
            snippet = _format_edit_snippet(updated, [line_range], context=4)
            return f"Updated {relative.as_posix()} in the working copy.\n{snippet}"
        except (OSError, UnicodeError, ValueError) as exc:
            return f"Error editing {path}: {exc}"

    def _cargo_manifest(manifest_path: str) -> Path:
        manifest = workspace.resolve_path(manifest_path)
        if not manifest.is_file() or manifest.name != "Cargo.toml":
            raise ValueError("manifest_path must point to a Cargo.toml file in the working copy.")
        return manifest

    def _append_cargo_common_flags(
        cmd: list[str],
        manifest: Path,
        package: str,
        features: list[str] | None,
        all_features: bool,
        no_default_features: bool,
    ) -> None:
        if (root / "Cargo.lock").is_file() or (manifest.parent / "Cargo.lock").is_file():
            cmd.append("--locked")
        if os.environ.get("RUSTBENCH_CARGO_CACHE_ROOT", "").strip():
            cmd.append("--offline")
        if package:
            cmd.append(f"--package={package}")
        if no_default_features:
            cmd.append("--no-default-features")
        if all_features:
            cmd.append("--all-features")
        elif features:
            if any(not f.strip() or f.startswith("-") for f in features):
                raise ValueError("features must contain non-empty feature names")
            cmd.append(f"--features={','.join(f.strip() for f in features)}")

    @tool
    def cargo_check(
        manifest_path: str = "Cargo.toml",
        package: str = "",
        features: list[str] | None = None,
        all_features: bool = False,
        no_default_features: bool = False,
        target: str = "",
        tests: bool = False,
        all_targets: bool = False,
    ) -> str:
        """Run `cargo check` and return structured compiler diagnostics without CKG enrichment."""
        try:
            if tests and all_targets:
                return "Error: tests and all_targets cannot both be selected."
            manifest = _cargo_manifest(manifest_path)
            cmd = ["cargo", "check", "--message-format=json", "--manifest-path", str(manifest)]
            if not all_features and not no_default_features and not features and workspace.cargo_all_features_enabled():
                all_features = True
            _append_cargo_common_flags(cmd, manifest, package, features, all_features, no_default_features)
            if target:
                cmd.append(f"--target={target}")
            if tests:
                cmd.append("--tests")
            elif all_targets:
                cmd.append("--all-targets")
            res = run_shell_command(cmd, cwd=root, timeout=300, env=workspace.command_env(), shell=False)
            diags: list[dict[str, Any]] = []
            for line in (res.stdout or "").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get("reason") == "compiler-message" and isinstance(item.get("message"), dict):
                    msg = item["message"]
                    if msg.get("level") in ("error", "warning"):
                        diags.append(_simplify_diagnostic(msg))
            payload = {
                "exit_code": res.returncode,
                "diagnostics": diags[:25],
                "diagnostics_omitted": max(0, len(diags) - 25),
                "cargo_output": truncate_output(res.stderr or "", limit=4000),
            }
            return json.dumps(payload, ensure_ascii=False)
        except subprocess.TimeoutExpired:
            return "Error: cargo check timed out after 300 seconds."
        except (OSError, ValueError) as exc:
            return f"Error running cargo check: {exc}"

    @tool
    def cargo_test(
        manifest_path: str = "Cargo.toml",
        package: str = "",
        features: list[str] | None = None,
        all_features: bool = False,
        no_default_features: bool = False,
        lib: bool = False,
        bin_target: str = "",
        test_target: str = "",
        tests: bool = False,
        doc: bool = False,
        test_filter: str = "",
        no_run: bool = False,
        timeout: int = 300,
    ) -> str:
        """Run `cargo test` inside the isolated checkout and return status and output tails."""
        try:
            if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 600:
                return "Error: timeout must be an integer between 1 and 600."
            manifest = _cargo_manifest(manifest_path)
            cmd = ["cargo", "test", "--manifest-path", str(manifest)]
            if not all_features and not no_default_features and not features and workspace.cargo_all_features_enabled():
                all_features = True
            _append_cargo_common_flags(cmd, manifest, package, features, all_features, no_default_features)
            if lib:
                cmd.append("--lib")
            if bin_target:
                cmd.append(f"--bin={bin_target}")
            if test_target:
                cmd.append(f"--test={test_target}")
            if tests:
                cmd.append("--tests")
            if doc:
                cmd.append("--doc")
            if no_run:
                cmd.append("--no-run")
            cmd.append("--no-fail-fast")
            if test_filter:
                cmd.extend(["--", test_filter])
            env = workspace.command_env()
            env.setdefault("RUST_BACKTRACE", "1")
            res = run_shell_command(cmd, cwd=root, timeout=timeout, env=env, shell=False)
            payload = {
                "status": "passed" if res.returncode == 0 else "failed",
                "exit_code": res.returncode,
                "stdout": truncate_output(res.stdout or "", limit=6000),
                "stderr": truncate_output(res.stderr or "", limit=4000),
            }
            return json.dumps(payload, ensure_ascii=False)
        except subprocess.TimeoutExpired:
            return f"Error running cargo test: timed out after {timeout} seconds."
        except (OSError, ValueError) as exc:
            return f"Error running cargo test: {exc}"

    @tool
    @synchronized
    def run_command(command: str, timeout: int = 120) -> str:
        """Run a shell command in the isolated working copy; edits to tests/lockfiles are reverted."""
        try:
            if not isinstance(command, str) or not command.strip():
                raise ValueError("command must be a non-empty string")
            if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 600:
                raise ValueError("timeout must be an integer between 1 and 600")
            pre_changed = workspace.changed_paths()
            pre_snapshots = {rel: _CONSTRAINTS.capture_file_entry(root / rel) for rel in pre_changed}
            before_diff = workspace.build_patch(pre_changed) if state.patch else None
            res = run_shell_command(command, cwd=root, timeout=timeout, env=workspace.command_env(), shell=True)
            reverted = _revert_prohibited_changes(pre_snapshots)
            if before_diff is not None and workspace.build_patch(workspace.changed_paths()) != before_diff:
                state.patch = ""
            out = (
                f"Exit code: {res.returncode}\n"
                f"STDOUT:\n{truncate_output(res.stdout or '', limit=8000)}\n"
                f"STDERR:\n{truncate_output(res.stderr or '', limit=8000)}"
            )
            if reverted:
                reverted_list = "\n".join(f"- {p}" for p in reverted)
                out += (
                    "\n\n[CONSTRAINT ERROR] Modifying, deleting, or creating test/bench files, "
                    "pre-existing inline #[cfg(test)]/mod tests blocks, or generated/lock files is prohibited. "
                    f"Reverted:\n{reverted_list}"
                )
            return out
        except subprocess.TimeoutExpired:
            return f"Error running command: timed out after {timeout} seconds."
        except (OSError, ValueError) as exc:
            return f"Error running command: {exc}"

    @tool
    @synchronized
    def generate_patch(paths: list[str] | None = None) -> str:
        """Preview changed files/diff when `paths` is omitted, or submit the final patch for `paths`."""
        try:
            changed = workspace.changed_paths()
            if paths is None:
                submittable = workspace.submittable_paths()
                if not submittable:
                    return "No changes to submit."
                names = "\n".join(p.as_posix() for p in submittable)
                hint = f"Call generate_patch(paths={json.dumps([p.as_posix() for p in submittable])}) to submit."
                return f"Unsubmitted preview. Changed files:\n{names}\n{hint}\n\n{workspace.build_patch(submittable)}"
            state.patch = ""
            if not paths:
                raise ValueError("Provide at least one changed file path")
            selected: list[Path] = []
            for p in paths:
                rel = Path(workspace.relative_posix(workspace.resolve_path(p)))
                reason = _CONSTRAINTS.prohibited_write_reason(rel.as_posix())
                if reason:
                    raise ValueError(reason)
                if rel not in changed:
                    raise ValueError(f"Not a changed file: {p}")
                if rel not in selected:
                    selected.append(rel)
            patch = workspace.build_patch(selected)
            inline_conflicts = _CONSTRAINTS.detect_inline_test_patch_conflicts(patch, workspace.read_original_bytes)
            if inline_conflicts:
                raise ValueError(
                    "Refusing to submit patch modifying pre-existing inline #[cfg(test)]/mod tests region(s): "
                    + "; ".join(inline_conflicts)
                )
            state.patch = patch
            return patch or "No changes to submit."
        except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError) as exc:
            return f"Error generating patch: {exc}"

    rust_symbols = _RUST_SYMBOLS.make_rust_symbols_tool(root, workspace.resolve_path)
    rust_error_explain = _RUST_EXPLAIN.make_rust_error_explain_tool(root, rust_env)

    all_tools = [
        read_file,
        search_code,
        write_file,
        edit_file,
        rust_symbols,
        rust_error_explain,
        cargo_check,
        cargo_test,
        run_command,
        generate_patch,
    ]

    def attach_budget_notice(tool_obj):
        original_func = tool_obj.func

        @wraps(original_func)
        def wrapped(*args, **kwargs):
            output = original_func(*args, **kwargs)
            notice = state.budget_notice()
            if not notice or not isinstance(output, str):
                return output
            if tool_obj.name == "generate_patch" and state.patch:
                return output
            return f"{output}\n\n{notice}"

        tool_obj.func = wrapped
        return tool_obj

    return [attach_budget_notice(t) for t in all_tools], state
