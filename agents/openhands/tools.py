"""OpenHands CodeAct tools (`execute_bash`, `str_replace_editor`, `think`, `finish`)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from collections import defaultdict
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
        raise ImportError(f"Cannot load {path}")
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

MAX_RESPONSE_LEN = 16000
SNIPPET_LINES = 4
CLIPPED_NOTICE = (
    "<response clipped><NOTE>To save on context only part of this file has been shown to you. "
    "You should retry this tool after you have searched inside the file with `grep -n` in order "
    "to find the line numbers of what you are looking for.</NOTE>"
)


def _maybe_truncate(text: str, limit: int = MAX_RESPONSE_LEN) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + CLIPPED_NOTICE


def _format_cat_n(lines: list[str], start_line: int = 1) -> str:
    return "\n".join(f"{idx:6d}\t{line}" for idx, line in enumerate(lines, start=start_line))


class OpenHandsState:
    """Mutable session state backing OpenHands CodeAct tools."""

    def __init__(self, workspace: Any):
        self.workspace = workspace
        self.cwd = workspace.root.resolve()
        self.file_history: dict[Path, list[str]] = defaultdict(list)
        self.finished = False
        self.finish_message = ""
        self._budget_client = None
        self._warning_threshold = 10

    def set_budget(self, client: Any):
        self._budget_client = client
        max_calls = getattr(client, "max_calls", None)
        if isinstance(max_calls, int):
            self._warning_threshold = min(10, max(2, max_calls // 4)) if max_calls < 20 else 10

    def budget_notice(self) -> str:
        client = self._budget_client
        if client is None:
            return ""
        remaining = getattr(client, "remaining_calls", None)
        if isinstance(remaining, int) and remaining <= self._warning_threshold:
            return f"\n[Budget notice: {remaining} API call(s) remaining. Call `finish` when ready.]"
        return ""


def make_tools(workspace: Any) -> tuple[list[Any], OpenHandsState]:
    """Create the four OpenHands SWE-bench CodeAct tools and return (tools, state)."""
    state = OpenHandsState(workspace)

    def _resolve_editor_path(raw_path: str) -> Path:
        return workspace.resolve_path(raw_path)

    def _check_writable(target: Path) -> str | None:
        rel = workspace.relative_posix(target)
        return _CONSTRAINTS.prohibited_write_reason(rel, allow_regression_hint=False)

    @tool
    def execute_bash(
        command: str,
        is_input: bool | str = False,
        timeout: float | None = None,
        security_risk: str = "low",
    ) -> str:
        """Execute a bash command in the workspace terminal session.

        Args:
            command: The bash command to execute.
            is_input: Ignored compatibility flag for interactive input.
            timeout: Optional timeout in seconds (default 180s).
            security_risk: Optional security risk assessment label.
        """
        _ = (is_input, security_risk)
        cmd = (command or "").strip()
        if not cmd:
            return "ERROR: command must not be empty."
        effective_timeout = int(timeout) if isinstance(timeout, (int, float)) and timeout > 0 else 180
        effective_timeout = max(1, min(effective_timeout, 1800))

        # Track persistent directory across calls on POSIX using a sentinel line.
        sentinel = "__OPENHANDS_PWD__="
        if sys.platform != "win32":
            wrapped = f"{cmd}\n__oh_rc=$?\nprintf '\\n{sentinel}%s\\n' \"$PWD\"\nexit $__oh_rc"
        else:
            wrapped = cmd

        try:
            proc = _SUPPORT.run_shell_command(
                wrapped,
                cwd=state.cwd,
                timeout=effective_timeout,
                env=workspace.command_env(),
                shell=True,
            )
        except subprocess.TimeoutExpired:
            return f"Command timed out after {effective_timeout}s.{state.budget_notice()}"
        except Exception as exc:
            return f"ERROR executing command: {exc}{state.budget_notice()}"

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        if sys.platform != "win32" and sentinel in stdout:
            lines = stdout.splitlines()
            kept = []
            for ln in lines:
                if ln.startswith(sentinel):
                    new_dir = Path(ln[len(sentinel) :].strip())
                    if new_dir.is_dir():
                        try:
                            new_dir.resolve().relative_to(workspace.root.resolve())
                            state.cwd = new_dir.resolve()
                        except ValueError:
                            pass
                else:
                    kept.append(ln)
            stdout = "\n".join(kept)

        parts = []
        if stdout.strip():
            parts.append(stdout.rstrip())
        if stderr.strip():
            parts.append(f"[stderr]\n{stderr.rstrip()}")
        body = "\n".join(parts) if parts else "(no output)"
        result = f"[Command exited with code {proc.returncode}]\n{_maybe_truncate(body)}"
        return result + state.budget_notice()

    @tool
    def str_replace_editor(
        command: str,
        path: str,
        file_text: str | None = None,
        view_range: list[int] | None = None,
        old_str: str | None = None,
        new_str: str | None = None,
        insert_line: int | None = None,
        security_risk: str = "low",
    ) -> str:
        """View, create, edit, insert into, or undo edits on files in the workspace.

        Allowed `command` options: `view`, `create`, `str_replace`, `insert`, `undo_edit`.
        """
        _ = security_risk
        cmd = (command or "").strip()
        try:
            target = _resolve_editor_path(path)
        except ValueError as exc:
            return f"ERROR: {exc}"

        if cmd == "view":
            if target.is_dir():
                if view_range is not None:
                    return "ERROR: `view_range` is not allowed when `path` points to a directory."
                entries = []
                root_depth = len(target.parts)
                for cur, dirs, files in os.walk(target):
                    cur_p = Path(cur)
                    depth = len(cur_p.parts) - root_depth
                    dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "target")
                    if depth >= 2:
                        dirs[:] = []
                    for d in dirs:
                        entries.append(str((cur_p / d).relative_to(target)).replace("\\", "/") + "/")
                    for f in sorted(files):
                        if not f.startswith("."):
                            entries.append(str((cur_p / f).relative_to(target)).replace("\\", "/"))
                    if len(entries) >= 300:
                        break
                listing = "\n".join(entries[:300]) or "(empty directory)"
                return _maybe_truncate(f"Here's the files and directories up to 2 levels deep in {path}, excluding hidden items:\n{listing}")

            if not target.is_file():
                return f"ERROR: The path {path} does not exist."
            content = target.read_text(encoding="utf-8", errors="replace")
            lines = content.splitlines()
            start = 1
            if view_range is not None:
                if len(view_range) != 2:
                    return "ERROR: `view_range` must be a list of two integers `[start_line, end_line]`."
                init_line, final_line = int(view_range[0]), int(view_range[1])
                n_lines = len(lines)
                if init_line < 1 or init_line > max(1, n_lines):
                    return f"ERROR: Invalid `view_range`: {view_range}. Start line must be in [1, {max(1, n_lines)}]."
                if final_line != -1 and (final_line < init_line or final_line > n_lines):
                    return f"ERROR: Invalid `view_range`: {view_range}. End line must be -1 or in [{init_line}, {n_lines}]."
                end = n_lines if final_line == -1 else final_line
                lines = lines[init_line - 1 : end]
                start = init_line
            formatted = _format_cat_n(lines, start_line=start)
            return _maybe_truncate(f"Here's the result of running `cat -n` on {path}:\n{formatted}")

        if cmd == "create":
            if target.exists():
                return f"ERROR: File already exists at: {path}. Cannot overwrite files using command `create`."
            if file_text is None:
                return "ERROR: Parameter `file_text` is required for command `create`."
            reason = _check_writable(target)
            if reason:
                return f"ERROR: {reason}"
            workspace.record_original(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(file_text, encoding="utf-8")
            return f"File created successfully at: {path}{state.budget_notice()}"

        if cmd == "str_replace":
            if not target.is_file():
                return f"ERROR: The path {path} does not exist."
            if old_str is None:
                return "ERROR: Parameter `old_str` is required for command `str_replace`."
            reason = _check_writable(target)
            if reason:
                return f"ERROR: {reason}"
            raw = target.read_text(encoding="utf-8", errors="replace")
            actual_old = old_str
            actual_new = "" if new_str is None else new_str
            if actual_old not in raw and "\r\n" in raw and "\r\n" not in actual_old:
                crlf_old = actual_old.replace("\n", "\r\n")
                if crlf_old in raw:
                    actual_old = crlf_old
                    actual_new = actual_new.replace("\r\n", "\n").replace("\n", "\r\n")
            count = raw.count(actual_old)
            if count == 0:
                return f"ERROR: No replacement was performed, old_str `{old_str[:120]}` did not appear verbatim in {path}."
            if count > 1:
                lines_found = []
                idx = 0
                while True:
                    pos = raw.find(actual_old, idx)
                    if pos < 0:
                        break
                    lines_found.append(raw.count("\n", 0, pos) + 1)
                    idx = pos + 1
                return (
                    f"ERROR: No replacement was performed. Multiple occurrences of old_str `{old_str[:120]}` "
                    f"in lines {lines_found}. Please ensure it is unique."
                )
            if actual_old == actual_new:
                return "ERROR: No replacement was performed; `old_str` and `new_str` are identical."
            workspace.record_original(target)
            state.file_history[target].append(raw)
            pos = raw.find(actual_old)
            repl_line = raw.count("\n", 0, pos)
            updated = raw.replace(actual_old, actual_new, 1)
            target.write_text(updated, encoding="utf-8")
            out_lines = updated.splitlines()
            s_ln = max(0, repl_line - SNIPPET_LINES)
            e_ln = min(len(out_lines), repl_line + actual_new.count("\n") + SNIPPET_LINES + 1)
            snippet = _format_cat_n(out_lines[s_ln:e_ln], start_line=s_ln + 1)
            return f"The file {path} has been edited. Here's the result of running `cat -n` on a snippet of {path}:\n{snippet}{state.budget_notice()}"

        if cmd == "insert":
            if not target.is_file():
                return f"ERROR: The path {path} does not exist."
            if insert_line is None or new_str is None:
                return "ERROR: Parameters `insert_line` and `new_str` are required for command `insert`."
            reason = _check_writable(target)
            if reason:
                return f"ERROR: {reason}"
            raw = target.read_text(encoding="utf-8", errors="replace")
            lines = raw.splitlines()
            if insert_line < 0 or insert_line > len(lines):
                return f"ERROR: Invalid `insert_line` parameter: {insert_line}. It should be within [0, {len(lines)}]."
            workspace.record_original(target)
            state.file_history[target].append(raw)
            insert_lines = new_str.splitlines()
            new_lines = lines[:insert_line] + insert_lines + lines[insert_line:]
            trailing = "\n" if raw.endswith("\n") or not raw else ""
            updated = "\n".join(new_lines) + trailing
            target.write_text(updated, encoding="utf-8")
            s_ln = max(0, insert_line - SNIPPET_LINES)
            e_ln = min(len(new_lines), insert_line + len(insert_lines) + SNIPPET_LINES)
            snippet = _format_cat_n(new_lines[s_ln:e_ln], start_line=s_ln + 1)
            return f"The file {path} has been edited. Here's a snippet:\n{snippet}{state.budget_notice()}"

        if cmd == "undo_edit":
            history = state.file_history.get(target)
            if not history:
                return f"ERROR: No edit history found for {path}."
            prev = history.pop()
            target.write_text(prev, encoding="utf-8")
            return f"Last edit to {path} undone successfully.{state.budget_notice()}"

        return f"ERROR: Unrecognized command '{cmd}'. Allowed options: view, create, str_replace, insert, undo_edit."

    @tool
    def think(thought: str) -> str:
        """Log a reasoning step or plan without executing code or changing files."""
        _ = thought
        return "Your thought has been logged."

    @tool
    def finish(message: str) -> str:
        """Signal task completion and submit the final patch."""
        state.finished = True
        state.finish_message = message or ""
        patch = workspace.extract_clean_patch()
        if not patch:
            return "Finished, though no modified production source files were detected."
        changed = [p.as_posix() for p in workspace.submittable_paths()]
        return f"Task finished. Submitted patch across {len(changed)} file(s): {', '.join(changed)}"

    return [execute_bash, str_replace_editor, think, finish], state
