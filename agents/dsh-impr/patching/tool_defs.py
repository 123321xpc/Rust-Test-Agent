"""LangChain tool definitions bound to PatchState for Rust exploration, editing, and verification."""

from __future__ import annotations

from functools import wraps
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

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
_state_mod = _load_locate_module("patching/patch_state.py")
_rust_tools_mod = _load_locate_module("rust_tools.py")
PatchState = _state_mod.PatchState
_append_cargo_feature_flags = _syntax._append_cargo_feature_flags
_apply_one_replacement = _syntax._apply_one_replacement
_changed_line_numbers = _syntax._changed_line_numbers
_check_rust_syntax = _syntax._check_rust_syntax
_ckg_cross_file_impact_notice = _syntax._ckg_cross_file_impact_notice
_collect_crate_test_import_examples = _syntax._collect_crate_test_import_examples
_compile_errors_only_in_untouched_inline_tests = _syntax._compile_errors_only_in_untouched_inline_tests
_contains_compression_placeholder = _syntax._contains_compression_placeholder
_detect_doctest_line_shift = _syntax._detect_doctest_line_shift
_detect_modified_fn_names = _syntax._detect_modified_fn_names
_edited_inline_test_warning = _syntax._edited_inline_test_warning
_eof_append_warning = _syntax._eof_append_warning
_top_use_rewrite_warning = _syntax._top_use_rewrite_warning
_extract_in_module_test_block = _syntax._extract_in_module_test_block
_extract_snapshot_diff_hunks = _syntax._extract_snapshot_diff_hunks
_format_edit_snippet = _syntax._format_edit_snippet
_is_static_manifest_only_test = _syntax._is_static_manifest_only_test
_is_virtual_workspace_manifest = _syntax._is_virtual_workspace_manifest
_macro_invocation_callers = _syntax._macro_invocation_callers
_manifest_has_targets = _syntax._manifest_has_targets
_manifest_package_name = _syntax._manifest_package_name
_minimal_diff_edit_notices = _syntax._minimal_diff_edit_notices
_narrow_smoke_baseline_command = _syntax._narrow_smoke_baseline_command
_overlay_cached_lockfiles = _syntax._overlay_cached_lockfiles
_resolve_in_module_test_target = _syntax._resolve_in_module_test_target
_rust_has_substantive_code = _syntax._rust_has_substantive_code
_smoke_environment_failure = _syntax._smoke_environment_failure
_strip_in_module_tests = _syntax._strip_in_module_tests
_touch_crate_entry_mtime = _syntax._touch_crate_entry_mtime
_unimported_crate_path_hint = _syntax._unimported_crate_path_hint
_workspace_member_manifests = _syntax._workspace_member_manifests
find_unmodified_sibling_patterns = _syntax.find_unmodified_sibling_patterns


def make_tools(repo_path, benchmark_version=None, require_reproduction=False, post_strip_check=True, instance_id=None, enable_ckg=True):
    """Return tools and state; call state.close() after the agent run."""
    repo = Path(repo_path).resolve(strict=True)
    if not repo.is_dir():
        raise ValueError(f"Not a directory: {repo}")
    state = PatchState(repo, require_reproduction=require_reproduction, post_strip_check=post_strip_check, instance_id=instance_id)
    root = state.root.resolve()
    state._overlaid_lockfiles = set(_overlay_cached_lockfiles(root, instance_id))
    rust_env = None
    state.rust_info = None
    environment = _load_locate_module("rust_environment.py")
    if benchmark_version is not None:
        try:
            rust_env, state.rust_info = environment.prepare_rust_environment(root, benchmark_version, repo_path=repo, instance_id=instance_id)
            state.rust_env = rust_env
        except Exception:
            state.close()
            raise
    else:
        try:
            base_env = os.environ.copy()
            cache_info = environment.configure_cargo_cache(base_env, repo_path=repo, instance_id=instance_id)
            state.rust_env = base_env
            rust_env = base_env
            state.rust_info = cache_info
        except Exception:
            pass

    def synchronized(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            with state._lock:
                return function(*args, **kwargs)
        return wrapper

    changed_paths = state.changed_paths
    build_patch = state.build_patch

    def resolve_path(path):
        if not isinstance(path, str) or not path:
            raise ValueError("Path must be a non-empty string")
        target = (root / path).resolve()
        if not target.is_relative_to(root) or any(p.lower() == ".git" for p in target.relative_to(root).parts):
            raise ValueError("Path must be inside the repository and outside .git")
        return target

    def cargo_lock_update_warning(manifest: Path) -> str:
        if not shutil.which("cargo"):
            return ""
        current = manifest.parent
        lockfile: Path | None = None
        while current == root or current.is_relative_to(root):
            candidate = current / "Cargo.lock"
            if candidate.is_file():
                lockfile = candidate
                break
            if current == root:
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
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
                env=rust_env,
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        if result.returncode == 0:
            return ""
        diagnostics = result.stderr.strip() or result.stdout.strip()
        lock_update_error = re.search(
            r"(?:cannot update (?:the )?(?:lock file|Cargo\.lock)|"
            r"(?:lock file|Cargo\.lock).{0,300}(?:needs? to be updated|must be updated|--locked was passed))",
            diagnostics,
            re.IGNORECASE | re.DOTALL,
        )
        if not lock_update_error:
            return ""
        lock_rel = lockfile.relative_to(root)
        st_lock = lockfile.stat()
        orig_lock_entry = (lockfile.read_bytes(), st_lock.st_mode, st_lock.st_mtime_ns)
        try:
            sync_res = subprocess.run(
                [
                    "cargo", "metadata", "--offline", "--format-version", "1",
                    "--manifest-path", str(manifest),
                ],
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                env=rust_env,
            )
        except (OSError, subprocess.TimeoutExpired):
            sync_res = None
        if sync_res is not None and sync_res.returncode == 0:
            if lockfile.is_file() and lockfile.read_bytes() != orig_lock_entry[0]:
                if lock_rel not in state.originals:
                    state.originals[lock_rel] = orig_lock_entry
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

    cargo_check_ref: list[Any] = [None]

    def _nearest_manifest_rel(rel_paths: list[str]) -> str:
        manifests: set[str] = set()
        for rp in rel_paths:
            cur = (root / rp).resolve().parent
            while cur != root.parent and cur.is_relative_to(root):
                cand = cur / "Cargo.toml"
                if cand.is_file():
                    manifests.add(cand.relative_to(root).as_posix())
                    break
                cur = cur.parent
        if len(manifests) == 1:
            return next(iter(manifests))
        if (root / "Cargo.toml").is_file():
            return "Cargo.toml"
        return next(iter(sorted(manifests)), "Cargo.toml")

    @tool
    def read_file(
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        ranges: list[list[int]] | None = None,
    ) -> str:
        """List a directory or read a UTF-8 file (full if <=400 lines/24KB, else previewed; pass `start_line`/`end_line` or `ranges=[[s,e],...]` for numbered ranges)."""
        try:
            if ranges is not None:
                if start_line is not None or end_line is not None:
                    raise ValueError("Provide either start_line/end_line or ranges, not both")
                if not isinstance(ranges, list) or not ranges:
                    raise ValueError("ranges must be a non-empty list of [start_line, end_line] pairs")
                chunks = []
                for item in ranges[:8]:
                    if not isinstance(item, (list, tuple)) or len(item) != 2:
                        raise ValueError("Each range in ranges must be [start_line, end_line]")
                    s_val, e_val = int(item[0]), (int(item[1]) if item[1] is not None else None)
                    chunks.append(
                        _rust_tools_mod.read_numbered_lines(
                            root, resolve_path, path, start_line=s_val, end_line=e_val, default_window=200
                        )
                    )
                out_chunks = "\n---\n".join(chunks)
                if len(ranges) > 8:
                    out_chunks += f"\n[Notice: returned first 8 of {len(ranges)} requested ranges]"
                return out_chunks
            if start_line is not None or end_line is not None:
                return _rust_tools_mod.read_numbered_lines(
                    root,
                    resolve_path,
                    path,
                    start_line=1 if start_line is None else start_line,
                    end_line=end_line,
                    default_window=200,
                )
            target = resolve_path(path)
            if target.is_dir():
                return "\n".join(p.name + ("/" if p.is_dir() else "") for p in sorted(target.iterdir()) if p.name != ".git") or "(empty directory)"
            content = target.read_bytes().decode("utf-8")
            lines = content.splitlines()
            if len(lines) > 400 or len(content) > 24000:
                total_lines = len(lines)
                head = "\n".join(f"{idx}: {ln}" for idx, ln in enumerate(lines[:120], 1))
                tail_start = max(121, total_lines - 29)
                tail = "\n".join(f"{idx}: {ln}" for idx, ln in enumerate(lines[tail_start - 1:], tail_start))
                return (
                    f"[File: {target.relative_to(root).as_posix()} ({total_lines} lines total)]\n"
                    f"{head}\n"
                    f"... [File has {total_lines} lines ({len(content)} chars); displaying lines 1-120 and {tail_start}-{total_lines}. "
                    f"Use read_file('{path}', start_line=..., end_line=...) or read_file('{path}', ranges=[[s1, e1], ...]) to inspect specific ranges, "
                    f"or search_code to locate definitions] ...\n"
                    f"{tail}"
                    f"\n[Note: only lines 1-120 and {tail_start}-{total_lines} are shown above. "
                    f"To read the whole file call read_file('{path}', start_line=1, end_line={total_lines}); "
                    f"to read a specific range call read_file('{path}', start_line=..., end_line=...). "
                    f"Do not call read_file('{path}') without start_line/end_line/ranges again — it returns the same partial view.]"
                )
            return content
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            return f"Error reading {path}: {exc}"

    def _prepare_write_file(path: str, content: str | None, force: bool = False) -> dict[str, Any]:
        """Validate a write/delete target without mutating disk or ToolState."""
        target = resolve_path(path)
        relative = target.relative_to(root)
        if relative in state.regression_tests and relative not in state.in_module_regressions:
            raise ValueError("Use write_regression_test to modify temporary regression tests")
        forbidden_dirs = [part for part in relative.parts[:-1] if part in ("tests", "benches")]
        if forbidden_dirs:
            raise ValueError(
                f"Editing or creating files in {forbidden_dirs[0]}/ is prohibited to avoid benchmark "
                "evaluation conflicts. Use write_regression_test to create temporary tests at "
                "tests/test_regression_<name>.rs, or modify production code in src/."
            )
        if relative.name == "Cargo.lock":
            raise ValueError("Modifying Cargo.lock is prohibited to avoid breaking benchmark dependency environments")
        if not relative.parts or (content is not None and not isinstance(content, str)):
            raise ValueError("Provide a file path and string or null content")
        if target.exists() and not target.is_file():
            raise ValueError("Path is not a regular file")
        if content is None and not target.is_file():
            raise ValueError("Cannot delete a missing file")
        previous_text = ""
        boundary_warning = ""
        if content is not None:
            if _contains_compression_placeholder(content):
                raise ValueError(
                    "Input contains a history-compression omission placeholder; "
                    "use read_file(..., start_line=..., end_line=...) to inspect the actual file instead of copying omitted markers."
                )
            existing_text = (
                target.read_text(encoding="utf-8", errors="replace")
                if target.is_file()
                else None
            )
            previous_text = existing_text or ""
            if (
                relative.suffix == ".rs"
                and existing_text is not None
                and _rust_has_substantive_code(existing_text)
                and not _rust_has_substantive_code(content)
                and not force
            ):
                raise ValueError(
                    "Refusing to replace an existing Rust source file with comments or blank lines only. "
                    "Use read_file(..., start_line=..., end_line=...) to inspect the complete source, or pass force=true for an intentional rollback."
                )
            _check_rust_syntax(relative.as_posix(), content, original_content=existing_text)
            if (
                relative.suffix == ".rs"
                and existing_text is not None
                and not getattr(state, "_allows_test_changes", False)
                and (relative not in state.regression_tests or relative in state.in_module_regressions)
            ):
                orig_entry = state.originals.get(relative)
                if relative not in state.originals:
                    orig_for_inline = _strip_in_module_tests(existing_text) if relative in state.in_module_regressions else existing_text
                elif orig_entry and orig_entry[0] is not None:
                    orig_for_inline = orig_entry[0].decode("utf-8", errors="replace")
                else:
                    orig_for_inline = ""
                if orig_for_inline:
                    inline_block_msg = _edited_inline_test_warning(orig_for_inline, content, relative.as_posix())
                    if inline_block_msg:
                        raise ValueError(inline_block_msg)
                    eof_block_msg = _eof_append_warning(orig_for_inline, content, relative.as_posix())
                    if eof_block_msg:
                        if "[EOF-Append Conflict Warning" in eof_block_msg:
                            raise ValueError(eof_block_msg)
                        boundary_warning = eof_block_msg
                    top_use_warn = _top_use_rewrite_warning(orig_for_inline, content, relative.as_posix())
                    if top_use_warn:
                        boundary_warning = f"{boundary_warning}\n{top_use_warn}" if boundary_warning else top_use_warn
        check_cargo_lock = (
            relative.name == "Cargo.toml"
            and content is not None
            and (not target.is_file() or target.read_bytes() != content.encode("utf-8"))
        )
        return {
            "target": target,
            "relative": relative,
            "content": content,
            "previous_text": previous_text,
            "check_cargo_lock": check_cargo_lock,
            "boundary_warning": boundary_warning,
        }

    def _commit_prepared_write(
        staged: dict[str, Any],
        *,
        invalidate: bool = True,
        include_ckg_notice: bool = True,
    ) -> dict[str, Any]:
        """Commit one previously validated write operation to disk and ToolState."""
        target: Path = staged["target"]
        relative: Path = staged["relative"]
        content: str | None = staged["content"]
        if relative not in state.originals:
            st = target.stat() if target.is_file() else None
            state.originals[relative] = ((target.read_bytes(), st.st_mode, st.st_mtime_ns) if st else None)
        if invalidate:
            state.invalidate_write()
        if content is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content.encode("utf-8"))
        _touch_crate_entry_mtime(root, relative)
        cargo_lock_msg = cargo_lock_update_warning(target) if staged["check_cargo_lock"] else ""
        changed_lines = (
            _changed_line_numbers(staged["previous_text"], content or "")
            if relative.suffix == ".rs" and relative not in state.regression_tests
            else []
        )
        msg = f"Updated {relative.as_posix()} in the working copy." + cargo_lock_msg
        if staged.get("boundary_warning"):
            msg += f"\n{staged['boundary_warning']}"
        if include_ckg_notice and changed_lines is not None and relative.suffix == ".rs" and relative not in state.regression_tests:
            msg += _ckg_cross_file_impact_notice(
                root, state, relative.as_posix(), changed_lines=changed_lines or None
            )
        return {
            "message": msg,
            "cargo_lock_msg": cargo_lock_msg,
            "changed_lines": changed_lines,
        }

    @tool
    @synchronized
    def write_file(path: str, content: str | None, force: bool = False) -> str:
        """Write UTF-8 contents in the working copy; null deletes a file.

        Pass force=true only for an intentional comments-only Rust source replacement.
        Any write invalidates the submitted patch. Call generate_patch after
        all edits, selecting only files that belong in the final fix.
        """
        try:
            staged = _prepare_write_file(path, content, force=force)
            return _commit_prepared_write(staged)["message"]
        except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError) as exc:
            return f"Error writing {path}: {exc}"

    def _strip_rust_comments(src: str) -> str:
        no_block = re.sub(r"/\*.*?\*/", "", src or "", flags=re.DOTALL)
        return re.sub(r"//[^\n]*", "", no_block)

    def _extract_macro_calls(src: str, macro_names: set[str]) -> list[tuple[str, str]]:
        calls: list[tuple[str, str]] = []
        pat = re.compile(r"\b(" + "|".join(re.escape(m) for m in macro_names) + r")\s*!\s*([(\[{])")
        close_for = {"(": ")", "[": "]", "{": "}"}
        for match in pat.finditer(src):
            name = match.group(1)
            open_ch = match.group(2)
            close_ch = close_for[open_ch]
            depth = 1
            idx = match.end()
            in_str = False
            escape = False
            while idx < len(src) and depth > 0:
                ch = src[idx]
                if in_str:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == open_ch:
                        depth += 1
                    elif ch == close_ch:
                        depth -= 1
                idx += 1
            if depth == 0:
                calls.append((name, src[match.end():idx - 1]))
        return calls

    def _is_literal_only_assertion(args_text: str) -> bool:
        no_strs = re.sub(r'"(?:\\.|[^"\\])*"', "", args_text or "")
        tokens = re.findall(r"[A-Za-z_]\w*", no_strs)
        return not any(tok not in {"true", "false"} for tok in tokens)

    def _check_regression_rewrite_not_weakened(old_src: str, new_src: str) -> str | None:
        assert_macros = {
            "assert", "assert_eq", "assert_ne", "assert_matches",
            "debug_assert", "debug_assert_eq", "debug_assert_ne",
        }
        value_macros = {"assert_eq", "assert_ne", "debug_assert_eq", "debug_assert_ne"}
        old_calls = _extract_macro_calls(_strip_rust_comments(old_src), assert_macros)
        new_calls = _extract_macro_calls(_strip_rust_comments(new_src), assert_macros)
        if not new_calls:
            return "rewritten test contains no Rust assertions"
        if old_calls and len(new_calls) < len(old_calls):
            return f"rewritten test reduces assertion count ({len(old_calls)} -> {len(new_calls)})"
        old_eq = sum(1 for name, _ in old_calls if name in value_macros)
        new_eq = sum(1 for name, _ in new_calls if name in value_macros)
        if old_eq and new_eq < old_eq:
            return f"rewritten test downgrades value assertions ({old_eq} -> {new_eq})"
        if all(_is_literal_only_assertion(args) for _, args in new_calls):
            return "rewritten test contains only literal/tautological assertions"
        return None

    def _try_unlock_broken_oracle(
        locked_meta: dict[str, Any],
        locked_key: tuple[Any, ...],
        reason: str,
        proposed_content: str = "",
    ) -> tuple[str | None, bool]:
        clean_reason = str(reason or "").strip()
        if len(clean_reason) < 20:
            return (
                "Error: replace_broken_lock_reason must be at least 20 characters explaining "
                "why the locked oracle is broken or factually wrong."
            ), False
        repro_info = next(
            (
                v for k, v in state._reproduced_regressions.items()
                if str(k[0]) == str(locked_key[0]) and str(k[1]) == str(locked_key[1])
            ),
            {},
        )
        is_compile_broken = (str(locked_key[0]), str(locked_key[1])) in getattr(state, "_compile_failed_regressions", set())
        is_setup_panic = bool(repro_info.get("suspect_setup_panic"))
        existing_src = ""
        rel_path = locked_meta.get("path", "")
        if locked_meta.get("is_in_module") and rel_path:
            existing_src = str((state.in_module_regressions.get(Path(rel_path)) or {}).get("content") or "")
        elif rel_path:
            fpath = root / rel_path
            if fpath.is_file():
                try:
                    existing_src = fpath.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    existing_src = ""
        is_static_only = bool(existing_src and _is_static_manifest_only_test(existing_src))
        is_broken_infra = is_compile_broken or is_setup_panic or is_static_only
        if not is_broken_infra:
            weaken_err = _check_regression_rewrite_not_weakened(existing_src, proposed_content)
            if weaken_err:
                return (
                    f"Error: locked regression '{locked_meta.get('name')}' failed with an assertion failure "
                    f"and cannot self-unlock via replace_broken_lock_reason ({weaken_err}). "
                    "Fix production code or preserve assertion strength and fail on the unpatched base."
                ), False
        approved_by = "fixer_broken_oracle" if is_broken_infra else "fixer_reverified_red"
        res = state.unlock_regression(locked_meta.get("name", ""), clean_reason, approved_by=approved_by)
        if not res.get("ok"):
            return f"Error unlocking broken oracle: {res.get('error', 'unknown')}", False
        return None, (not is_broken_infra)

    def _clear_regression_tracking_for_name(test_name: str) -> None:
        for reg_key_now in [
            k for k in list(state._reproduced_regressions)
            if str(k[1]) == test_name
        ]:
            state._reproduced_regressions.pop(reg_key_now, None)
            state._passed_regressions.discard(reg_key_now)
            state._passed_regression_configs.pop(reg_key_now, None)
            state._reproduction_notes.pop(reg_key_now, None)
            state._regression_test_names.pop(reg_key_now, None)
        state._verified_revision = None

    def _handle_locked_regression_rewrite(
        locked_meta: dict[str, Any] | None,
        locked_key: tuple[Any, ...] | None,
        rel_posix: str,
        proposed_content: str,
        replace_broken_lock_reason: str,
        *,
        renamed_to: str = "",
    ) -> tuple[str | None, dict[str, Any] | None]:
        if not locked_meta or locked_key is None:
            return None, None
        lock_name = str(locked_meta.get("name") or "")
        if not renamed_to:
            proposed_sha = hashlib.sha256(proposed_content.encode("utf-8")).hexdigest()
            if proposed_sha == locked_meta.get("sha256"):
                return None, None
        if replace_broken_lock_reason:
            prev_snapshot = {
                "locked_key": locked_key,
                "locked_meta": dict(locked_meta),
                "repro_entries": {
                    k: dict(v) for k, v in state._reproduced_regressions.items()
                    if str(k[1]) == lock_name
                },
            }
            unlock_err, needs_red_recheck = _try_unlock_broken_oracle(
                locked_meta, locked_key, replace_broken_lock_reason, proposed_content=proposed_content,
            )
            if unlock_err:
                return unlock_err, None
            prev_snapshot["needs_red_recheck"] = needs_red_recheck
            return None, prev_snapshot
        detail = (
            f"Locked regression '{lock_name}' may not be replaced by '{renamed_to}'."
            if renamed_to
            else f"Locked regression '{lock_name}' content was modified."
        )
        state._record_red_lock_violation("rewrite_locked_regression", rel_posix, detail)
        if not renamed_to:
            _clear_regression_tracking_for_name(lock_name)
        return (
            f"Error: '{rel_posix}' holds locked Red-phase regression test '{lock_name}' and cannot be rewritten "
            "without authorization. Fix production code so it passes, pass replace_broken_lock_reason (>=20 chars) "
            "with a non-weakening replacement that still fails on unpatched code, or call escalate_for_replan."
        ), None

    def _verify_or_rollback_self_unlock(
        unlock_ctx: dict[str, Any] | None,
        reg_key: tuple[Any, str],
        target_path: Path,
        prev_bytes: bytes | None,
        *,
        relative: Path,
        prev_in_mod: dict[str, Any] | None = None,
    ) -> str | None:
        if not unlock_ctx or not unlock_ctx.get("needs_red_recheck"):
            return None
        if not shutil.which("cargo"):
            return None
        err_msg: str | None = None
        try:
            state.verify_pre_fix_reproduction({reg_key})
            repro = state._reproduced_regressions.get(reg_key) or {}
            if not repro.get("clean_red"):
                err_msg = "rewritten regression test did not produce a clean Red failure on unpatched code"
        except Exception as exc:
            err_msg = str(exc)
        if err_msg is None:
            return None
        with state._lock:
            if prev_bytes is None:
                try:
                    if target_path.is_file():
                        target_path.unlink()
                except OSError:
                    pass
                state.regression_tests.discard(relative)
            else:
                target_path.write_bytes(prev_bytes)
            if prev_in_mod is not None:
                state.in_module_regressions[relative] = prev_in_mod
            locked_key = unlock_ctx["locked_key"]
            state._unlocked_regressions.pop(locked_key, None)
            state._locked_regressions[locked_key] = unlock_ctx["locked_meta"]
            state._reproduced_regressions.pop(reg_key, None)
            state._reproduced_regressions.update(unlock_ctx.get("repro_entries") or {})
            state._passed_regressions.discard(reg_key)
            state._verified_revision = None
        return (
            f"Error: locked regression '{unlock_ctx['locked_meta'].get('name')}' cannot self-unlock because "
            f"the rewritten test was not confirmed Red on the unpatched original code ({err_msg}). "
            "Restored the previous locked test; fix production code or update the test so it fails on unpatched code."
        )

    def _cleanup_other_regression_tests(keep_key: tuple[Path, str], *, keep_in_module_rel: Path | None = None) -> None:
        """Keep at most one unlocked temporary regression test while preserving locked Red-phase oracles."""
        def _is_locked(key: tuple[Path, str]) -> bool:
            m_str = key[0].as_posix() if isinstance(key[0], Path) else str(key[0])
            return (m_str, str(key[1])) in state._locked_regressions

        for prev_rel in list(state.in_module_regressions.keys()):
            prev_info = state.in_module_regressions[prev_rel]
            prev_key = (prev_info["manifest"], prev_info["name"])
            if (prev_key == keep_key and prev_rel == keep_in_module_rel) or _is_locked(prev_key):
                continue
            prev_file = root / prev_rel
            if prev_file.is_file():
                stripped_bytes = _strip_in_module_tests(prev_file.read_bytes().decode("utf-8", errors="replace")).encode("utf-8")
                prev_file.write_bytes(stripped_bytes)
                orig_prev = state.originals.get(prev_rel)
                if orig_prev is not None and stripped_bytes == orig_prev[0]:
                    state.originals.pop(prev_rel, None)
            state.in_module_regressions.pop(prev_rel, None)
            state.regression_tests.discard(prev_rel)
            state._reproduced_regressions.pop(prev_key, None)
            state._passed_regressions.discard(prev_key)
            state._passed_regression_configs.pop(prev_key, None)
            state._regression_test_names.pop(prev_key, None)
            state._reproduction_notes.pop(prev_key, None)

        for prev_rel in list(state.regression_tests):
            if prev_rel in state.in_module_regressions:
                continue
            prev_key = (prev_rel.parent.parent / "Cargo.toml", prev_rel.stem)
            if (prev_key == keep_key and keep_in_module_rel is None) or _is_locked(prev_key):
                continue
            prev_file = root / prev_rel
            if prev_file.is_file():
                try:
                    prev_file.unlink()
                except OSError:
                    pass
            state.originals.pop(prev_rel, None)
            state.regression_tests.discard(prev_rel)
            state._reproduced_regressions.pop(prev_key, None)
            state._passed_regressions.discard(prev_key)
            state._passed_regression_configs.pop(prev_key, None)
            state._regression_test_names.pop(prev_key, None)
            state._reproduction_notes.pop(prev_key, None)

    @tool
    @synchronized
    def write_regression_test(
        path: str,
        content: str,
        target_src: str | None = None,
        run_now: bool = True,
        replace_broken_lock_reason: str = "",
    ) -> str:
        """Create/update temporary regression test: integration (`tests/test_regression_<name>.rs`) or in-module (`target_src='src/...'`). Executes immediately by default (`run_now=True`); pass `replace_broken_lock_reason` (>=20 chars) once to fix a broken locked test."""
        try:
            if _contains_compression_placeholder(content):
                raise ValueError(
                    "Test content contains a history-compression omission placeholder; "
                    "write complete Rust test code instead of copying omitted markers."
                )
            is_in_module = False
            target_src_path = None
            if target_src:
                target_src_path = resolve_path(target_src)
                is_in_module = True
            elif not path.startswith("tests/") and (path.startswith("src/") or "/src/" in path):
                target_src_path = resolve_path(path)
                is_in_module = True

            if is_in_module:
                target = target_src_path
                relative = target.relative_to(root)
                if not target.is_file() or target.suffix != ".rs":
                    raise ValueError(f"target_src must point to an existing .rs source file: {target_src or path}")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Provide non-empty test content for in-module regression test")

                clean_name = path.replace(".rs", "").split("/")[-1].replace("-", "_")
                if clean_name.startswith("tests/"):
                    clean_name = clean_name.replace("tests/", "")
                if clean_name.startswith("test_regression_"):
                    clean_name = clean_name.replace("test_regression_", "", 1)
                elif clean_name.startswith("normal_regression_"):
                    clean_name = clean_name.replace("normal_regression_", "", 1)
                if not clean_name.startswith("__test_regression_"):
                    clean_name = f"__test_regression_{clean_name}"

                manifest_dir = target.parent
                while manifest_dir != root.parent and not (manifest_dir / "Cargo.toml").is_file():
                    manifest_dir = manifest_dir.parent
                if not (manifest_dir / "Cargo.toml").is_file():
                    manifest_dir = root
                manifest_rel = (manifest_dir / "Cargo.toml").relative_to(root)

                orig_bytes = target.read_bytes()
                orig_text = orig_bytes.decode("utf-8", errors="replace")
                newline = "\r\n" if "\r\n" in orig_text else "\n"
                clean_base_text = _strip_in_module_tests(orig_text)
                norm_content = content.replace("\r\n", "\n").replace("\n", newline)
                test_block = (
                    f"{newline}// __TEST_REGRESSION_START: {clean_name}__{newline}"
                    f"#[cfg(test)]{newline}"
                    f"mod {clean_name} {{{newline}"
                    f"    use super::*;{newline}"
                    f"{norm_content}{newline}"
                    f"}}{newline}"
                    f"// __TEST_REGRESSION_END: {clean_name}__{newline}"
                )
                updated_text = clean_base_text + test_block
                _check_rust_syntax(relative.as_posix(), updated_text, original_content=orig_text)

                locked_meta = None
                locked_key = None
                for prev_key, prev_lock in list(state._locked_regressions.items()):
                    if prev_lock.get("is_in_module") and prev_lock.get("path") == relative.as_posix():
                        locked_meta = prev_lock
                        locked_key = prev_key
                        break
                unlock_ctx = None
                if locked_meta:
                    renamed_to = clean_name if locked_meta.get("name") != clean_name else ""
                    lock_err, unlock_ctx = _handle_locked_regression_rewrite(
                        locked_meta,
                        locked_key,
                        relative.as_posix(),
                        content,
                        replace_broken_lock_reason,
                        renamed_to=renamed_to,
                    )
                    if lock_err:
                        return lock_err

                prev_in_mod = dict(state.in_module_regressions[relative]) if relative in state.in_module_regressions else None

                st = target.stat()
                state.originals.setdefault(relative, (orig_bytes, st.st_mode, st.st_mtime_ns))
                state.invalidate_write()
                state.regression_tests.add(relative)
                fn_names = set(re.findall(r"(?m)^\s*(?:async\s+)?fn\s+([A-Za-z_]\w*)\s*\(", content))
                state.in_module_regressions[relative] = {
                    "name": clean_name,
                    "manifest": manifest_rel,
                    "content": content,
                    "fn_names": fn_names,
                }
                reg_key = (manifest_rel, clean_name)
                state._reproduced_regressions.pop(reg_key, None)
                state._passed_regression_configs.pop(reg_key, None)
                state._reproduction_notes.pop(reg_key, None)

                target.write_bytes(updated_text.encode("utf-8"))
                recheck_err = _verify_or_rollback_self_unlock(
                    unlock_ctx, reg_key, target, orig_bytes, relative=relative, prev_in_mod=prev_in_mod,
                )
                if recheck_err:
                    return recheck_err
                state._regression_write_attempts += 1
                _cleanup_other_regression_tests(reg_key, keep_in_module_rel=relative)
                msg = f"Mounted temporary in-module regression test '{clean_name}' at end of {relative.as_posix()}."
                manifest_file = manifest_dir / "Cargo.toml"
                kind, bin_name = _resolve_in_module_test_target(manifest_file)
                if kind != "bin":
                    msg += (
                        " [Visibility Notice: this in-module test shares private module scope in a [lib] crate. "
                        "If testing a requested public API/type/struct field, ALSO verify crate-boundary accessibility "
                        "via a standalone tests/test_regression_<name>.rs test so external callers do not hit E0425/E0412/E0423.]"
                    )
                if run_now and manifest_file.is_file() and shutil.which("cargo"):
                    if kind == "bin" and bin_name:
                        run_res = cargo_test.func(manifest_path=manifest_rel.as_posix(), bin_target=bin_name, test_filter=clean_name)
                    else:
                        run_res = cargo_test.func(manifest_path=manifest_rel.as_posix(), lib=True, test_filter=clean_name)
                    msg += f"\n\n[Auto-run result for {clean_name}]:\n{run_res}"
                    if (
                        (state._regression_compile_failures >= 2 or state._regression_write_attempts >= 3)
                        and reg_key not in state._passed_regressions
                        and (str(reg_key[0]), reg_key[1]) in state._compile_failed_regressions
                    ):
                        msg += (
                            "\n\n[TDD Waiver Notice: repeated temporary regression test compile/setup failures detected. "
                            "Do NOT loop on write_regression_test; verify your production fix with edit_file(..., check=True) or cargo_test(check_only=True) / existing "
                            "cargo_test targets and call submit_for_qa(summary=..., unreproduced_reason=...) for QA review.]"
                        )
                return msg

            target = resolve_path(path)
            relative = target.relative_to(root)
            if (target.parent.name != "tests" or not (target.name.startswith("test_regression_") or target.name.startswith("normal_regression_"))
                    or target.suffix != ".rs" or not isinstance(content, str) or not content.strip()):
                raise ValueError("Use a nonempty test at tests/test_regression_<name>.rs, or use target_src='src/lib.rs' for in-module test")
            manifest_rel_path = relative.parent.parent / "Cargo.toml"
            manifest_abs = root / manifest_rel_path
            if _is_virtual_workspace_manifest(manifest_abs):
                pkgs = state._scan_package_manifests()
                member_hints = []
                for pkg_name, pkg_manifest in sorted(pkgs.items())[:8]:
                    rel_dir = pkg_manifest.parent.relative_to(root).as_posix()
                    prefix = "" if rel_dir == "." else rel_dir + "/"
                    member_hints.append(f"{pkg_name}: {prefix}tests/{target.name}")
                hint_str = f" Available member crate test paths: {', '.join(member_hints)}." if member_hints else ""
                raise ValueError(
                    f"'{manifest_rel_path.as_posix()}' is a virtual Cargo [workspace] manifest without a [package] section, "
                    f"so Cargo will not compile integration tests at '{relative.as_posix()}'.{hint_str} "
                    "Place the regression test under the target member crate's tests/ directory or use target_src='<crate>/src/...'."
                )
            target_kind, bin_name = _resolve_in_module_test_target(manifest_abs)
            if target_kind == "bin":
                pkg_ident = (bin_name or _manifest_package_name(manifest_abs)).replace("-", "_").strip()
                if pkg_ident and re.search(
                    rf"(?m)\b(?:use|extern\s+crate)\s+{re.escape(pkg_ident)}\b|\b{re.escape(pkg_ident)}::",
                    content,
                ):
                    raise ValueError(
                        f"'{manifest_rel_path.as_posix()}' defines only a binary target (no [lib] target), "
                        f"so standalone integration tests under tests/ cannot import `{pkg_ident}::...`. "
                        f"Use write_regression_test(path='{relative.stem}', target_src='<crate>/src/...', content=...) "
                        "for an in-module unit test, or test the compiled binary via std::process::Command."
                    )
            if relative not in state.regression_tests and target.exists():
                raise ValueError("Regression test must be a new file")
            locked_meta = None
            locked_key = None
            for prev_key, prev_lock in list(state._locked_regressions.items()):
                if not prev_lock.get("is_in_module") and prev_lock.get("path") == relative.as_posix():
                    locked_meta = prev_lock
                    locked_key = prev_key
                    break
            unlock_ctx = None
            if locked_meta:
                lock_err, unlock_ctx = _handle_locked_regression_rewrite(
                    locked_meta, locked_key, relative.as_posix(), content, replace_broken_lock_reason,
                )
                if lock_err:
                    return lock_err
            prev_bytes = target.read_bytes() if target.is_file() else None
            existing_text = prev_bytes.decode("utf-8", errors="replace") if prev_bytes is not None else None
            _check_rust_syntax(relative.as_posix(), content, original_content=existing_text)
            was_registered = relative in state.regression_tests
            state.invalidate_write()
            state.originals.setdefault(relative, None)
            state.regression_tests.add(relative)
            reg_key = (manifest_rel_path, relative.stem)
            state._reproduced_regressions.pop(reg_key, None)
            state._passed_regression_configs.pop(reg_key, None)
            state._reproduction_notes.pop(reg_key, None)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content.encode("utf-8"))
            recheck_err = _verify_or_rollback_self_unlock(
                unlock_ctx, reg_key, target, prev_bytes, relative=relative,
            )
            if recheck_err:
                return recheck_err
            state._regression_write_attempts += 1
            _cleanup_other_regression_tests(reg_key)
            msg = f"Updated temporary regression test {relative.as_posix()} in the working copy."
            if _is_static_manifest_only_test(content):
                msg += (
                    " [Warning: this regression test only reads Cargo.toml text statically without running cargo "
                    "or exercising crate code; write a real compilation/runtime test instead.]"
                )
            if run_now and manifest_abs.is_file() and shutil.which("cargo"):
                manifest_rel = manifest_rel_path.as_posix()
                run_res = cargo_test.func(manifest_path=manifest_rel, test_target=relative.stem)
                if "no test target named" in run_res:
                    if not was_registered:
                        state.originals.pop(relative, None)
                        state.regression_tests.discard(relative)
                        state._reproduced_regressions.pop(reg_key, None)
                        state._passed_regression_configs.pop(reg_key, None)
                        state._reproduction_notes.pop(reg_key, None)
                        try:
                            if target.is_file():
                                target.unlink()
                        except OSError:
                            pass
                    member_hints = []
                    for pkg_name, pkg_manifest in sorted(state._scan_package_manifests().items())[:8]:
                        rel_dir = pkg_manifest.parent.relative_to(root).as_posix()
                        prefix = "" if rel_dir == "." else rel_dir + "/"
                        member_hints.append(f"{pkg_name}: {prefix}tests/{target.name}")
                    hint_str = f" Available member crate test paths: {', '.join(member_hints)}." if member_hints else ""
                    return (
                        f"Error: Cargo reported no test target named '{relative.stem}' under '{manifest_rel}', "
                        f"so '{relative.as_posix()}' was not kept.{hint_str} Place the test under the target member crate's tests/ "
                        f"directory or use target_src='<crate>/src/...'.\n\n[Auto-run output]:\n{run_res}"
                    )
                msg += f"\n\n[Auto-run result for {relative.stem}]:\n{run_res}"
                if (
                    (state._regression_compile_failures >= 2 or state._regression_write_attempts >= 3)
                    and reg_key not in state._passed_regressions
                    and (str(reg_key[0]), reg_key[1]) in state._compile_failed_regressions
                ):
                    msg += (
                        "\n\n[TDD Waiver Notice: repeated temporary regression test compile/setup failures detected. "
                        "Do NOT loop on write_regression_test; verify your production fix with edit_file(..., check=True) or cargo_test(check_only=True) / existing "
                        "cargo_test targets and call submit_for_qa(summary=..., unreproduced_reason=...) for QA review.]"
                    )
            return msg
        except (OSError, UnicodeError, ValueError) as exc:
            return f"Error writing regression test {path}: {exc}"

    def _rust_post_edit_notices(
        relative: Path,
        content: str,
        updated: str,
        line_ranges: list[tuple[int, int]],
        replacements: list[tuple[str, str, int | None, int | None]],
    ) -> tuple[str, list[int]]:
        """Build static notices and changed line list for an edited production .rs file."""
        notes = ""
        clean_updated = _strip_in_module_tests(updated) if relative in state.in_module_regressions else updated
        orig_raw = state.originals.get(relative)
        if orig_raw and orig_raw[0] is not None:
            orig_code = orig_raw[0].decode("utf-8", errors="replace")
            for warn in (
                _detect_doctest_line_shift(orig_code, clean_updated, relative.as_posix()),
                _edited_inline_test_warning(orig_code, clean_updated, relative.as_posix()),
                _eof_append_warning(orig_code, clean_updated, relative.as_posix()),
                _top_use_rewrite_warning(orig_code, clean_updated, relative.as_posix()),
            ):
                if warn:
                    notes += f"\n{warn}"
        clean_prev = _strip_in_module_tests(content) if relative in state.in_module_regressions else content
        scope_hint = _unimported_crate_path_hint(clean_prev, clean_updated, relative.as_posix())
        if scope_hint:
            notes += f"\n{scope_hint}"
        mod_fns, mod_types = _detect_modified_fn_names(replacements)
        impact_lines = []
        if mod_fns:
            for fn_name in mod_fns[:3]:
                callers_list, _ = symbols_mod.find_rust_references(
                    root, fn_name, max_results=6, callers_only=True, mask_cache=impact_mask_cache
                )
                filtered_locs = [
                    f"{c['path']}:{c['line']}"
                    for c in callers_list
                    if not (c["path"] == relative.as_posix() and any(s <= c["line"] <= e for s, e in line_ranges))
                ]
                if filtered_locs:
                    impact_lines.append(
                        f"signature modified for `{fn_name}` -> call sites: {', '.join(filtered_locs[:5])}. "
                        f"Use rust_symbols(name='{fn_name}', callers=True) or cargo_check(tests=True) to verify callers."
                    )
        if mod_types:
            for t_name, t_kind in mod_types[:2]:
                ref_list, _ = symbols_mod.find_rust_references(
                    root, t_name, max_results=6, callers_only=False, mask_cache=impact_mask_cache
                )
                other_locs = [
                    f"{c['path']}:{c['line']}"
                    for c in ref_list
                    if not (c["path"] == relative.as_posix() and any(s <= c["line"] <= e for s, e in line_ranges))
                ]
                if other_locs:
                    impact_lines.append(
                        f"{t_kind} modified for `{t_name}` -> usages/impls at: {', '.join(other_locs[:5])}. "
                        f"Verify trait bounds and pattern matches across callers."
                    )
        if impact_lines:
            notes += "\n[Impact notice: " + " | ".join(impact_lines) + "]"
        changed_lines: list[int] = []
        for start, end in line_ranges:
            changed_lines.extend(range(start, max(start, end) + 1))
        macro_callers = _macro_invocation_callers(
            clean_updated, changed_lines, root=root, rel_path=relative.as_posix(), ckg=getattr(state, "ckg", None)
        )
        if macro_callers:
            macro_parts = [
                f"`{m_name}!` invoked by {', '.join(callers[:8])}"
                for m_name, callers in macro_callers[:3]
            ]
            notes += (
                "\n[Macro-Modification Notice: " + "; ".join(macro_parts)
                + ". Verify EVERY caller variant (e.g. signed vs unsigned, le vs be) before submitting.]"
            )
        sibling_hits = find_unmodified_sibling_patterns(clean_prev, clean_updated, relative.as_posix(), max_items=3)
        if sibling_hits:
            sib_desc = "; ".join(
                f"line {h['line']}" + (f" in `{h['enclosing_fn']}`" if h.get("enclosing_fn") else "") + f": `{h['pattern']}`"
                for h in sibling_hits
            )
            notes += (
                f"\n[Sibling-Pattern Notice in {relative.as_posix()}]: replaced statement still appears untouched at {sib_desc}. "
                "Verify whether sibling match/format branches need the same fix."
            )
        for min_note in _minimal_diff_edit_notices(replacements, relative.as_posix()):
            notes += f"\n{min_note}"
        return notes, changed_lines

    @tool
    @synchronized
    def edit_file(
        path: str = "",
        old_text: str = "",
        new_text: str = "",
        edits: list[dict] | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        check: bool = False,
        check_package: str = "",
    ) -> str:
        """Replace exact text in existing UTF-8 file(s) atomically (`old_text`/`new_text` or `edits=[{path,old_text,new_text,...}]`); optional `start_line`/`end_line` anchor, or `check=True` to run `cargo check` immediately."""
        rel_key = path or "multi_file"
        try:
            grouped: dict[Path, list[tuple[str, str, int | None, int | None]]] = {}
            if edits is not None:
                if old_text or new_text:
                    raise ValueError("Provide either old_text/new_text or edits, not both")
                if not isinstance(edits, list) or not edits:
                    raise ValueError("edits must be a non-empty list of {'old_text', 'new_text'} objects")
                for item in edits:
                    if not isinstance(item, dict) or "old_text" not in item or "new_text" not in item:
                        raise ValueError("Each edit must contain 'old_text' and 'new_text'")
                    item_path = str(item.get("path") or path or "").strip()
                    if not item_path:
                        raise ValueError("Provide 'path' on edit_file or on each item in edits")
                    item_rel = resolve_path(item_path).relative_to(root)
                    rel_key = item_rel.as_posix()
                    if _contains_compression_placeholder(item["new_text"]):
                        raise ValueError(
                            "new_text contains a history-compression omission placeholder; "
                            "read the actual lines with read_file(..., start_line=..., end_line=...) instead of copying omitted markers."
                        )
                    grouped.setdefault(item_rel, []).append((
                        item["old_text"],
                        item["new_text"],
                        item.get("start_line"),
                        item.get("end_line"),
                    ))
            else:
                if not path:
                    raise ValueError("Provide 'path' for edit_file")
                item_rel = resolve_path(path).relative_to(root)
                rel_key = item_rel.as_posix()
                if _contains_compression_placeholder(new_text):
                    raise ValueError(
                        "new_text contains a history-compression omission placeholder; "
                        "read the actual lines with read_file(..., start_line=..., end_line=...) instead of copying omitted markers."
                    )
                grouped[item_rel] = [(old_text, new_text, start_line, end_line)]

            # Phase 1: apply & validate ALL target files in memory before committing any write.
            staged_entries: list[dict[str, Any]] = []
            for item_rel, file_repls in grouped.items():
                rel_key = item_rel.as_posix()
                target = resolve_path(rel_key)
                if not target.is_file():
                    raise ValueError(f"Cannot edit missing file: {rel_key}")
                content = target.read_bytes().decode("utf-8")
                updated = content
                line_ranges = []
                for old_item, new_item, s_line, e_line in file_repls:
                    updated, line_range = _apply_one_replacement(updated, old_item, new_item, s_line, e_line)
                    line_ranges.append(line_range)
                if item_rel in state.in_module_regressions:
                    if _extract_in_module_test_block(updated) != _extract_in_module_test_block(content):
                        raise ValueError(
                            "Do not modify temporary '// __TEST_REGRESSION_START' blocks via edit_file; "
                            "use write_regression_test(target_src=...) to update the in-module regression test."
                        )
                staged = _prepare_write_file(rel_key, updated)
                staged_entries.append({
                    "relative": item_rel,
                    "rel_posix": rel_key,
                    "target": target,
                    "content": content,
                    "updated": updated,
                    "line_ranges": line_ranges,
                    "replacements": file_repls,
                    "staged": staged,
                })

            # Phase 2: commit all validated writes atomically.
            state.invalidate_write()
            rs_paths: list[str] = []
            changed_map: dict[str, list[int]] = {}
            per_file_chunks: list[str] = []
            cargo_lock_notes: list[str] = []
            single_mode = len(staged_entries) == 1
            for entry in staged_entries:
                committed = _commit_prepared_write(
                    entry["staged"], invalidate=False, include_ckg_notice=False
                )
                state.record_edit_outcome(entry["rel_posix"], True)
                if committed["cargo_lock_msg"]:
                    cargo_lock_notes.append(committed["cargo_lock_msg"])
                snippet = _format_edit_snippet(entry["updated"], entry["line_ranges"], context=6)
                rel = entry["relative"]
                target = entry["target"]
                is_prod_rs = target.suffix == ".rs" and (
                    rel not in state.regression_tests or rel in state.in_module_regressions
                )
                extra_notes = ""
                if is_prod_rs:
                    extra_notes, changed_lines = _rust_post_edit_notices(
                        rel, entry["content"], entry["updated"], entry["line_ranges"], entry["replacements"]
                    )
                    rs_paths.append(entry["rel_posix"])
                    if changed_lines:
                        changed_map[entry["rel_posix"]] = changed_lines
                if single_mode:
                    chunk = committed["message"]
                    if snippet:
                        chunk += f"\n{snippet}"
                    chunk += extra_notes
                else:
                    chunk = f"[{entry['rel_posix']}]:"
                    if snippet:
                        chunk += f"\n{snippet}"
                    chunk += extra_notes
                per_file_chunks.append(chunk)

            if single_mode:
                out_text = per_file_chunks[0]
            else:
                names = ", ".join(e["rel_posix"] for e in staged_entries)
                out_text = f"Updated {len(staged_entries)} files atomically: {names}." + "".join(cargo_lock_notes)
                out_text += "\n" + "\n".join(per_file_chunks)
            if rs_paths:
                out_text += _ckg_cross_file_impact_notice(
                    root, state, rs_paths, changed_lines=changed_map or None
                )
            if check and rs_paths and cargo_check_ref[0] is not None:
                manifest_rel = "Cargo.toml" if check_package and (root / "Cargo.toml").is_file() else _nearest_manifest_rel(rs_paths)
                chk_out = cargo_check_ref[0](manifest_path=manifest_rel, package=check_package)
                out_text += f"\n\n[cargo_check ({manifest_rel})]:\n{chk_out}"
            return out_text
        except (OSError, UnicodeError, ValueError) as exc:
            err_label = path or rel_key
            return f"Error editing {err_label}: {exc}" + state.record_edit_outcome(rel_key, False)

    @tool
    @synchronized
    def verifier_probe(
        probe_type: str,
        manifest_path: str = "Cargo.toml",
        test_filter: str = "",
        assertion_code: str = "",
        package: str = "",
        test_target: str = "",
        lib: bool = False,
        features: list[str] | str | None = None,
        all_features: bool = False,
        no_default_features: bool = False,
        compare_baseline: bool = True,
        timeout: int = 120,
    ) -> str:
        """Run read-only probe (`existing_test`, temporary `assertion`, or `snapshot`); use `package`/`test_target`/`lib`/`test_filter`/`features`/`all_features` to scope, and `compare_baseline` to diff failing `existing_test`/`snapshot` runs against unpatched code."""
        try:
            probe = str(probe_type or "").strip().lower()
            if probe not in ("existing_test", "assertion", "snapshot"):
                return "Error: probe_type must be 'existing_test', 'assertion', or 'snapshot'."
            if not shutil.which("cargo"):
                return "Error: cargo is not available in this environment."
            root = state.root.resolve()
            manifest_abs = (root / manifest_path).resolve()
            if not manifest_abs.is_file():
                return f"Error: manifest not found: {manifest_path}"
            manifest_dir = manifest_abs.parent
            pkg = str(package or "").strip()
            target_name = str(test_target or "").strip()
            feat_list: list[str] = []
            if isinstance(features, str):
                feat_list = [f.strip() for f in re.split(r"[\s,]+", features) if f.strip()]
            elif isinstance(features, (list, tuple)):
                for item in features:
                    feat_list.extend(f.strip() for f in re.split(r"[\s,]+", str(item)) if f.strip())
            feat_list = [f for f in feat_list if f and not f.startswith("-")]

            # A virtual workspace root has no test targets of its own, so `cargo test
            # --test=<name>` fails with "no test target named". Point the probe at the
            # member crate that owns the tests instead.
            if probe == "assertion" and not pkg and _is_virtual_workspace_manifest(manifest_abs):
                members = _workspace_member_manifests(state, manifest_abs)
                if members:
                    manifest_abs = members[0]
                    manifest_dir = manifest_abs.parent
                    pkg = _manifest_package_name(manifest_abs) or manifest_dir.name
            probe_dir = None
            probe_file = None
            probe_created = False
            try:
                if probe == "assertion":
                    if not assertion_code.strip():
                        return "Error: assertion_code is required for probe_type='assertion'."
                    body = assertion_code.strip()
                    if not re.search(r"#\s*\[\s*test\s*\]", body) and "fn main" not in body:
                        body = (
                            "#[test]\nfn __verifier_probe__() {\n" + body + "\n}\n"
                        )
                    probe_dir = manifest_dir / "tests"
                    probe_dir.mkdir(parents=True, exist_ok=True)
                    probe_file = probe_dir / "test_verifier_probe_tmp.rs"
                    if probe_file.exists():
                        return "Error: a verifier probe is already active; run it again after cleanup."
                    probe_file.write_text(body, encoding="utf-8")
                    probe_created = True

                cmd = ["cargo", "test", "--manifest-path", str(manifest_abs)]
                if (root / "Cargo.lock").is_file() or (manifest_dir / "Cargo.lock").is_file():
                    cmd.append("--locked")
                if pkg:
                    cmd.append(f"--package={pkg}")
                explicit_feat_cfg = bool(feat_list or all_features or no_default_features)
                if explicit_feat_cfg:
                    if feat_list:
                        cmd.append("--features=" + ",".join(feat_list))
                    if all_features:
                        cmd.append("--all-features")
                    if no_default_features:
                        cmd.append("--no-default-features")
                else:
                    matching_cfgs = [
                        cfg for (m, _name), cfg in state._passed_regression_configs.items()
                        if (root / m).resolve() == manifest_abs.resolve()
                    ]
                    if matching_cfgs:
                        inherited = matching_cfgs[0]
                        if not pkg and inherited.get("package"):
                            cmd.append(f"--package={inherited['package']}")
                        _append_cargo_feature_flags(cmd, inherited)
                if probe == "existing_test" or probe == "snapshot":
                    if target_name:
                        cmd.append(f"--test={target_name}")
                        if test_filter:
                            cmd.append(test_filter)
                    elif lib:
                        cmd.append("--lib")
                        if test_filter:
                            cmd.append(test_filter)
                    elif test_filter:
                        cmd.append(test_filter)
                else:
                    cmd.append(f"--test={probe_file.stem}")

                try:
                    res = subprocess.run(
                        cmd, cwd=root, capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=max(20, min(int(timeout), 300)),
                        env=state.rust_env,
                    )
                except subprocess.TimeoutExpired:
                    return json.dumps({
                        "probe_type": probe,
                        "status": "timeout",
                        "exit_code": None,
                        "stdout_tail": "",
                        "stderr_tail": f"cargo test exceeded {timeout}s",
                    }, ensure_ascii=False)

                stdout = res.stdout or ""
                stderr = res.stderr or ""
                failed_tests = sorted(set(re.findall(
                    r"^test (.+?) \.\.\. FAILED\s*$", stdout, re.MULTILINE
                )))
                counts = re.findall(
                    r"^test result: (?:ok|FAILED)\.\s+(\d+) passed;\s+(\d+) failed", stdout, re.MULTILINE
                )
                tests_passed = sum(int(p) for p, _f in counts)
                tests_failed = sum(int(f) for _p, f in counts)
                untouched_inline_err = bool(
                    res.returncode
                    and probe in ("existing_test", "snapshot")
                    and not _smoke_environment_failure(stdout, stderr)
                    and _compile_errors_only_in_untouched_inline_tests(
                        root, f"{stdout}\n{stderr}", state.originals,
                        getattr(state, "regression_tests", None),
                        getattr(state, "in_module_regressions", None),
                        getattr(state, "_issue_contract", None) or None,
                        getattr(state, "_issue_text", ""),
                    )
                )
                probe_status = (
                    "untouched_inline_test" if untouched_inline_err
                    else "failed" if res.returncode
                    else "passed"
                )
                if probe == "assertion" and probe_status == "passed" and not (tests_passed or tests_failed):
                    probe_status = "no_tests"
                eff_manifest = (
                    state._resolve_manifest_target(manifest_path, pkg)
                    if hasattr(state, "_resolve_manifest_target")
                    else manifest_abs
                )
                try:
                    probe_manifest_rel = eff_manifest.relative_to(root).as_posix()
                except ValueError:
                    probe_manifest_rel = manifest_path
                payload = {
                    "probe_type": probe,
                    "status": probe_status,
                    "exit_code": res.returncode,
                    "tests_passed": tests_passed,
                    "tests_failed": tests_failed,
                    "failed_tests": failed_tests,
                    "targeted": bool(probe == "assertion" or target_name or test_filter),
                    "manifest_path": probe_manifest_rel,
                    "package": pkg or (_manifest_package_name(eff_manifest) if eff_manifest.is_file() else ""),
                    "test_target": target_name,
                    "stdout_tail": stdout[-3000:],
                    "stderr_tail": stderr[-2000:],
                }
                if untouched_inline_err:
                    payload["untouched_inline_test"] = True
                    payload["note"] = (
                        "E0063/E0560 occurred solely inside untouched pre-existing #[cfg(test)]/inline test struct "
                        "literals (benchmark test_patch updates inline tests). Do NOT reject or ask to modify #[cfg(test)]; "
                        "verify production behavior with probe_type='assertion' instead."
                    )
                elif probe == "assertion" and res.returncode and re.search(
                    r"\b(?:E0432|E0433|E0412|E0425)\b|unresolved import|failed to resolve",
                    f"{stdout}\n{stderr}",
                ):
                    examples = _collect_crate_test_import_examples(manifest_dir)
                    if examples:
                        payload["test_import_examples"] = examples
                        payload["note"] = (
                            "Assertion probe failed to resolve imports/types; reuse exact paths from "
                            "test_import_examples instead of guessing module paths."
                        )
                if probe == "snapshot":
                    payload["snapshot_hunks"] = _extract_snapshot_diff_hunks(stdout)
                if (
                    compare_baseline
                    and probe == "assertion"
                    and probe_status == "passed"
                    and tests_passed > 0
                    and probe_file is not None
                ):
                    probe_rel = probe_file.relative_to(root).as_posix()
                    binfo = state.compare_command_against_baseline(
                        cmd,
                        timeout=max(20, min(int(timeout), 90)),
                        strip_regressions=True,
                        preserve_paths=[probe_rel],
                    )
                    if binfo["baseline_status"] == "passed":
                        payload["baseline_status"] = "passed_on_baseline"
                        payload["baseline_confirmed_red_green"] = False
                        payload["baseline_note"] = (
                            "WARNING: assertion probe also PASSED on unpatched original code, "
                            "so it did not confirm a Red->Green fix for the bug."
                        )
                    elif binfo["baseline_status"] == "failed":
                        payload["baseline_status"] = "failed"
                        payload["baseline_confirmed_red_green"] = True
                        payload["baseline_note"] = (
                            "Assertion probe FAILED on unpatched baseline and PASSED on candidate patch "
                            "(Red->Green confirmed)."
                        )
                    else:
                        payload["baseline_status"] = binfo["baseline_status"]
                        payload["baseline_note"] = " ".join(binfo.get("details_notes") or [])
                elif (
                    compare_baseline
                    and probe in ("existing_test", "snapshot")
                    and probe_status == "failed"
                    and failed_tests
                ):
                    binfo = state.compare_command_against_baseline(
                        _narrow_smoke_baseline_command(cmd, failed_tests),
                        failed_tests,
                        details_text=stdout,
                        timeout=max(20, min(int(timeout), 90)),
                        strip_regressions=True,
                    )
                    payload["baseline_status"] = binfo["baseline_status"]
                    payload["baseline_failed_tests"] = binfo["baseline_failed_tests"]
                    payload["new_failed_tests"] = (
                        list(failed_tests)
                        if binfo["baseline_status"] == "passed"
                        else binfo["new_failed_tests"]
                    )
                    payload["baseline_classification"] = binfo["classification"]
                    if (
                        binfo["baseline_status"] == "failed"
                        and not binfo["new_failed_tests"]
                        and binfo["baseline_failed_tests"]
                    ):
                        payload["baseline_note"] = (
                            "Same test(s) fail on unpatched baseline with matching output "
                            "(candidate patch did not introduce new failure names or snapshot diff)."
                        )
                    elif binfo["details_notes"]:
                        payload["baseline_note"] = " ".join(binfo["details_notes"])
                return json.dumps(payload, ensure_ascii=False)
            finally:
                if probe_created and probe_file is not None and probe_file.exists():
                    try:
                        probe_file.unlink()
                    except OSError:
                        pass
                state._restore_non_original_git_tracked(root)
        except (OSError, UnicodeError, ValueError) as exc:
            return f"Error running verifier probe: {exc}"

    @tool
    @synchronized
    def revert_file(path: str, force: bool = False) -> str:
        """Revert a modified, created, or deleted file in the working copy back to its original state.

        Also removes temporary regression tests created with write_regression_test.
        Reverting invalidates prior test verification and submitted patches.
        """
        try:
            target = resolve_path(path)
            relative = target.relative_to(root)
            if not relative.parts:
                raise ValueError("Provide a file path")
            locked_here = [
                (key, meta) for key, meta in list(state._locked_regressions.items())
                if meta.get("path") == relative.as_posix()
            ]
            cleared_red_lock = False
            if locked_here:
                cleared_red_lock = True
                for lock_key, lock_meta in locked_here:
                    state._locked_regressions.pop(lock_key, None)
                    target_name = lock_meta.get("name", "")
                    for reg_key in [
                        k for k in list(state._reproduced_regressions)
                        if str(k[1]) == target_name
                    ]:
                        state._reproduced_regressions.pop(reg_key, None)
                        state._passed_regressions.discard(reg_key)
                        state._passed_regression_configs.pop(reg_key, None)
                        state._reproduction_notes.pop(reg_key, None)
                        state._regression_test_names.pop(reg_key, None)
                state._verified_revision = None
            recovery_name = None
            if not force and state._revert_would_drop_last_substantive_change(relative):
                recovery_name = f"__recovery_before_revert_{relative.stem}_{state._revision}"
                state._checkpoints[recovery_name] = state._capture_snapshot()
            if relative in state.in_module_regressions:
                info = state.in_module_regressions.pop(relative, None)
                state.regression_tests.discard(relative)
                had_passed_evidence = False
                if info:
                    reg_key = (info["manifest"], info["name"])
                    had_passed_evidence = reg_key in state._passed_regression_configs
                    state._reproduced_regressions.pop(reg_key, None)
                    state._passed_regression_configs.pop(reg_key, None)
                    state._reproduction_notes.pop(reg_key, None)
                if relative in state.originals:
                    original = state.originals.pop(relative, None)
                    if original is not None:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(original[0])
                        target.chmod(original[1])
                else:
                    if target.is_file():
                        c = target.read_text(encoding="utf-8")
                        target.write_text(_strip_in_module_tests(c), encoding="utf-8")
                state._consecutive_edit_failures.pop(relative.as_posix(), None)
                state.invalidate_write()
                warn_reg = " [Notice: Reverted active temporary regression test; its passing verification evidence was cleared. Temporary tests are stripped automatically on patch export.]" if had_passed_evidence else ""
                suffix = f" Preserved the prior working copy as checkpoint '{recovery_name}'." if recovery_name else ""
                return f"Reverted {relative.as_posix()} to its original state.{suffix}{warn_reg}"
            if relative not in state.originals and relative not in state.regression_tests:
                if not target.exists():
                    raise ValueError(f"File does not exist: {path}")
                if not target.is_file():
                    raise ValueError("Path is not a regular file")
                return f"No changes to revert for {relative.as_posix()}."
            original = state.originals.pop(relative, None)
            state.regression_tests.discard(relative)
            reg_key = (relative.parent.parent / "Cargo.toml", relative.stem)
            had_passed_evidence = reg_key in state._passed_regression_configs
            state._reproduced_regressions.pop(reg_key, None)
            state._passed_regression_configs.pop(reg_key, None)
            state._reproduction_notes.pop(reg_key, None)
            state._consecutive_edit_failures.pop(relative.as_posix(), None)
            state.invalidate_write()
            if original is None:
                if target.exists() or target.is_symlink():
                    target.unlink()
                warn_reg = (
                    " [Notice: Reverted active temporary regression test; write and verify a replacement regression test before submitting.]"
                    if (had_passed_evidence or cleared_red_lock) else ""
                )
                suffix = f" Preserved the prior working copy as checkpoint '{recovery_name}'." if recovery_name else ""
                return f"Reverted {relative.as_posix()} (removed newly created file).{suffix}{warn_reg}"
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
    @synchronized
    def generate_patch(paths: list[str] | None = None, submit: bool = False) -> str:
        """Preview changes or submit a patch for explicitly selected files.

        With no paths, preview all changed files and their diff without submitting.
        To submit, pass the repository-relative paths of every file needed for the
        fix, including new files and deletions. Temporary regression tests created
        with write_regression_test are automatically excluded from submission.
        Call again after any write, which invalidates the previous submission.
        """
        try:
            changed = changed_paths()
            targets = set(state.get_regression_targets().keys())
            if (submit or paths is not None) and state.require_reproduction and targets and targets <= state._passed_regressions and not state.reproduced_cleanly():
                try:
                    state.verify_pre_fix_reproduction(targets)
                except Exception as exc:
                    state._last_submit_error = f"Relaxed reproduction warning: {exc}"
            if paths is None and submit:
                source_candidates = [p.as_posix() for p in changed if (p not in state.regression_tests or p in state.in_module_regressions)]
                if not source_candidates:
                    return "No changes to submit."
                paths = source_candidates

            if paths is None:
                if not changed:
                    return "No changes to submit."
                names = "\n".join(path.as_posix() for path in changed)
                repro_notice = ""
                targets = set(state.get_regression_targets().keys())
                unrepro = [name for manifest, name in targets if (manifest, name) not in state._reproduced_regressions]
                if unrepro:
                    repro_notice = f"\nNotice: The following temporary regression test(s) have not been confirmed failing before repair: {', '.join(unrepro)}.\n"
                verification_notice = ""
                pending = state.missing_verification_steps()
                if pending:
                    verification_notice += f"\nPending verification: {pending}\n"
                if state._last_submit_error:
                    verification_notice += f"\nVerification warning: {state._last_submit_error}\n"
                source_candidates = [p.as_posix() for p in changed if (p not in state.regression_tests or p in state.in_module_regressions)]
                test_compile_warn = ""
                doctest_warns = []
                for p_rel in source_candidates:
                    p_obj = Path(p_rel)
                    cur_file = root / p_obj
                    if p_obj.suffix == ".rs" and cur_file.is_file():
                        orig_raw = state.originals.get(p_obj)
                        if orig_raw and orig_raw[0] is not None:
                            orig_c = orig_raw[0].decode("utf-8", errors="replace")
                            cur_c = cur_file.read_text(encoding="utf-8", errors="replace")
                            w = _detect_doctest_line_shift(orig_c, cur_c, p_rel)
                            if w:
                                doctest_warns.append(w)
                doctest_notice = ("\n" + "\n".join(doctest_warns) + "\n") if doctest_warns else ""
                hint = (f"Call generate_patch(paths={json.dumps(source_candidates)}) to submit."
                        if source_candidates else "Call generate_patch with paths for the final fix to submit.")
                return (f"Unsubmitted preview. Changed files:\n{names}\n{repro_notice}{verification_notice}{test_compile_warn}{doctest_notice}"
                        f"{hint}\n\n"
                        + build_patch(changed))
            state.patch = ""
            if not paths:
                raise ValueError("Provide at least one changed file path")
            selected = []
            for path in paths:
                relative = resolve_path(path).relative_to(root)
                if relative in state.regression_tests and relative not in state.in_module_regressions:
                    raise ValueError(f"Temporary regression test must not be submitted: {path}")
                if relative not in changed:
                    raise ValueError(f"Not a changed file: {path}")
                if relative not in selected:
                    selected.append(relative)
            standalone_reg = {p for p in state.regression_tests if p not in state.in_module_regressions}
            omitted = set(changed) - set(selected) - standalone_reg
            if omitted:
                names = ", ".join(sorted(path.as_posix() for path in omitted))
                raise ValueError(f"Include all other changed files or revert them and rerun tests: {names}")
            if state.post_strip_check:
                try:
                    state.run_post_strip_check(selected)
                except Exception as exc:
                    state._last_submit_error = f"Relaxed post-strip warning: {exc}"
            patch = build_patch(selected)
            state.patch = patch
            return patch or "No changes to submit."
        except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError) as exc:
            return f"Error generating patch: {exc}"

    def load_local(name):
        return _load_locate_module(f"{name}.py")

    @tool
    @synchronized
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

    rust_tools = load_local("rust_tools").make_rust_tools(root, resolve_path, rust_env)
    ckg_tool = None
    ckg_graph = None
    if enable_ckg:
        ckg_mod = load_local("rust_ckg")
        ckg_tool, ckg_graph = ckg_mod.make_rust_ckg_tool(root)
    state.ckg = ckg_graph
    impact_mask_cache = {}
    diagnostics = load_local("rust_diagnostics")
    cargo_check = diagnostics.make_cargo_check_tool(
        root, resolve_path, rust_env, on_result=state.record_check_result, ckg=ckg_graph,
        mask_cache=impact_mask_cache, is_untouched_test_only=state.is_untouched_test_only_diagnostics,
    )
    cargo_check_ref[0] = cargo_check.func
    cargo_test = load_local("cargo_testing").make_cargo_test_tool(
        root,
        resolve_path,
        diagnostics._simplify,
        state.start_test,
        state.pass_test,
        synchronized,
        state.fail_test,
        rust_env,
        compact_fn=diagnostics.compact_diagnostics,
        enrich_diagnostics=lambda diags, r, manifest_dir=None: diagnostics.attach_snippets_and_lookup(
            diags, r, manifest_dir=manifest_dir, ckg=ckg_graph, mask_cache=impact_mask_cache
        ),
        on_test_feedback=state.record_test_result,
        is_untouched_test_only=state.is_untouched_test_only_diagnostics,
        check_fn=cargo_check.func,
    )
    explain = load_local("rust_error_explain").make_rust_error_explain_tool(root, rust_env)
    symbols_mod = load_local("rust_symbols")
    symbols = symbols_mod.make_rust_symbols_tool(root, resolve_path)
    all_tools = [read_file, write_file, write_regression_test, edit_file, revert_file, checkpoint, generate_patch,
                 *rust_tools, cargo_check, cargo_test, symbols, *([ckg_tool] if ckg_tool is not None else []), explain, verifier_probe]

    def attach_budget_notice(tool_obj):
        if tool_obj.name == "read_file":
            return tool_obj
        original_func = tool_obj.func

        @wraps(original_func)
        def wrapped(*args, **kwargs):
            if tool_obj.name in ("read_lines", "search_code", "rust_symbols", "inspect_rust_neighborhood", "cargo_workspace"):
                with state._lock:
                    state._read_only_calls += 1
            elif tool_obj.name in ("write_file", "write_regression_test", "edit_file"):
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

    return [attach_budget_notice(t) for t in all_tools], state
