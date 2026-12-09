"""Builders for revert_file, generate_patch, and checkpoint tools."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location(
        "_dsh_impr_loader", Path(__file__).resolve().parents[2] / "_loader.py"
    )
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_syntax = _loader.load_locate_module("patching/syntax_hygiene.py")

_touch_crate_entry_mtime = _syntax._touch_crate_entry_mtime


def build_patch_checkpoint_tools(ctx) -> tuple[Any, Any, Any]:
    """Construct `(revert_file, generate_patch, checkpoint)` tools bound to `ctx`."""
    state = ctx.state
    root = ctx.root

    @tool
    @ctx.synchronized
    def revert_file(path: str, force: bool = False) -> str:
        """Revert a modified, created, or deleted file in the working copy back to its original state.

        Pass force=true only if reverting intentionally removes the last substantive production edit.
        """
        try:
            target = ctx.resolve_path(path)
            relative = target.relative_to(root)
            if not relative.parts:
                raise ValueError("Provide a file path")
            recovery_name = None
            if not force and state._revert_would_drop_last_substantive_change(relative):
                recovery_name = f"__recovery_before_revert_{relative.stem}_{state._revision}"
                state._checkpoints[recovery_name] = state._capture_snapshot()
            if relative not in state.originals:
                if not target.exists():
                    raise ValueError(f"File does not exist: {path}")
                if not target.is_file():
                    raise ValueError("Path is not a regular file")
                return f"No changes to revert for {relative.as_posix()}."
            original = state.originals.pop(relative, None)
            state._consecutive_edit_failures.pop(relative.as_posix(), None)
            state.invalidate_write(relative)
            if original is None:
                if target.exists() or target.is_symlink():
                    target.unlink()
                suffix = f" Preserved the prior working copy as checkpoint '{recovery_name}'." if recovery_name else ""
                return f"Reverted {relative.as_posix()} (removed newly created file).{suffix}"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(original[0])
            target.chmod(original[1])
            if len(original) >= 3 and original[2] is not None:
                try:
                    os.utime(target, ns=(original[2], original[2]))
                except Exception:
                    pass
            _touch_crate_entry_mtime(root, relative)
            suffix = f" Preserved the prior working copy as checkpoint '{recovery_name}'." if recovery_name else ""
            return f"Reverted {relative.as_posix()} to its original state.{suffix}"
        except (OSError, UnicodeError, ValueError) as exc:
            return f"Error reverting {path}: {exc}"

    @tool
    @ctx.synchronized
    def generate_patch(paths: list[str] | None = None, submit: bool = False) -> str:
        """Preview changes or submit a patch for explicitly selected files.

        With no paths, preview all changed files and their diff without submitting.
        To submit, pass the repository-relative paths of every file needed for the
        fix, including new files and deletions.
        Call again after any write, which invalidates the previous submission.
        """
        try:
            changed = state.changed_paths()
            if paths is None and submit:
                source_candidates = [p.as_posix() for p in changed]
                if not source_candidates:
                    return "No changes to submit."
                paths = source_candidates

            if paths is None:
                if not changed:
                    return "No changes to submit."
                names = "\n".join(path.as_posix() for path in changed)
                verification_notice = ""
                if state._last_submit_error:
                    verification_notice += f"\nVerification warning: {state._last_submit_error}\n"
                source_candidates = [p.as_posix() for p in changed]
                hint = (
                    f"Call generate_patch(paths={json.dumps(source_candidates)}) to submit."
                    if source_candidates
                    else "Call generate_patch with paths for the final fix to submit."
                )
                return (
                    f"Unsubmitted preview. Changed files:\n{names}\n{verification_notice}"
                    f"{hint}\n\n"
                    + state.build_patch(changed)
                )
            state.patch = ""
            if not paths:
                raise ValueError("Provide at least one changed file path")
            selected = []
            for path in paths:
                relative = ctx.resolve_path(path).relative_to(root)
                if relative not in changed:
                    raise ValueError(f"Not a changed file: {path}")
                if relative not in selected:
                    selected.append(relative)
            omitted = set(changed) - set(selected)
            if omitted:
                names = ", ".join(sorted(path.as_posix() for path in omitted))
                raise ValueError(f"Include all other changed files or revert them and rerun tests: {names}")
            if state.post_strip_check:
                try:
                    state.run_post_strip_check(selected)
                except Exception as exc:
                    state._last_submit_error = f"Relaxed post-strip warning: {exc}"
            patch = state.build_patch(selected)
            state.patch = patch
            return patch or "No changes to submit."
        except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError) as exc:
            return f"Error generating patch: {exc}"

    @tool
    @ctx.synchronized
    def checkpoint(action: str = "save", name: str = "default") -> str:
        """Save, restore, or list working-copy checkpoints for safe experimentation.

        action='save' snapshots all modified files and test state under `name`.
        action='restore' atomically rolls back all edits/new files made since `name` was saved.
        action='list' returns saved checkpoints.
        """
        try:
            act = action.strip().lower()
            if act == "save":
                return state.save_checkpoint(name)
            if act == "restore":
                return state.restore_checkpoint(name)
            if act == "list":
                return state.list_checkpoints()
            raise ValueError("action must be 'save', 'restore', or 'list'")
        except ValueError as exc:
            return f"Error in checkpoint: {exc}"

    return revert_file, generate_patch, checkpoint
