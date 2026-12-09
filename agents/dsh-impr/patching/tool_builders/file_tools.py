"""Builders for read_file, write_file, and edit_file tools."""

from __future__ import annotations

import importlib.util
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

_apply_one_replacement = _syntax._apply_one_replacement
_changed_line_numbers = _syntax._changed_line_numbers
_check_rust_syntax = _syntax._check_rust_syntax
_ckg_cross_file_impact_notice = _syntax._ckg_cross_file_impact_notice
_contains_compression_placeholder = _syntax._contains_compression_placeholder
_detect_modified_fn_names = _syntax._detect_modified_fn_names
_edited_inline_test_warning = _syntax._edited_inline_test_warning
_format_edit_snippet = _syntax._format_edit_snippet
_macro_invocation_callers = _syntax._macro_invocation_callers
_rust_has_substantive_code = _syntax._rust_has_substantive_code
_touch_crate_entry_mtime = _syntax._touch_crate_entry_mtime
find_unmodified_sibling_patterns = _syntax.find_unmodified_sibling_patterns


def build_file_tools(ctx) -> tuple[Any, Any, Any]:
    """Construct `(read_file, write_file, edit_file)` bound to `ctx`."""
    state = ctx.state
    root = ctx.root
    patch_cfg = ctx.cfg.patching

    @tool
    def read_file(
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        ranges: list[list[int]] | None = None,
    ) -> str:
        """Read UTF-8 file contents, a directory listing, numbered slice (`start_line`/`end_line`), or multi-range slices (`ranges=[[s, e], ...]`)."""
        try:
            if ranges:
                chunks = []
                max_ranges = patch_cfg.read_file_max_ranges
                for item in ranges[:max_ranges]:
                    if not isinstance(item, (list, tuple)) or len(item) < 1:
                        raise ValueError("Each item in ranges must be [start_line, end_line]")
                    s_val = int(item[0])
                    e_val = int(item[1]) if len(item) > 1 and item[1] is not None else None
                    chunks.append(
                        ctx.rust_tools_mod.read_numbered_lines(
                            root,
                            ctx.resolve_path,
                            path,
                            start_line=s_val,
                            end_line=e_val,
                            default_window=patch_cfg.read_file_default_window,
                        )
                    )
                out_chunks = "\n---\n".join(chunks)
                if len(ranges) > max_ranges:
                    out_chunks += f"\n[Notice: returned first {max_ranges} of {len(ranges)} requested ranges]"
                return out_chunks
            if start_line is not None or end_line is not None:
                return ctx.rust_tools_mod.read_numbered_lines(
                    root,
                    ctx.resolve_path,
                    path,
                    start_line=1 if start_line is None else start_line,
                    end_line=end_line,
                    default_window=patch_cfg.read_file_default_window,
                )
            target = ctx.resolve_path(path)
            if target.is_dir():
                return (
                    "\n".join(p.name + ("/" if p.is_dir() else "") for p in sorted(target.iterdir()) if p.name != ".git")
                    or "(empty directory)"
                )
            content = target.read_bytes().decode("utf-8")
            lines = content.splitlines()
            if (
                len(lines) > patch_cfg.read_file_preview_line_threshold
                or len(content) > patch_cfg.read_file_preview_byte_threshold
            ):
                total_lines = len(lines)
                head_cap = patch_cfg.read_file_preview_head_lines
                tail_cap = patch_cfg.read_file_preview_tail_lines
                head = "\n".join(f"{idx}: {ln}" for idx, ln in enumerate(lines[:head_cap], 1))
                tail_start = max(head_cap + 1, total_lines - (tail_cap - 1))
                tail = "\n".join(f"{idx}: {ln}" for idx, ln in enumerate(lines[tail_start - 1 :], tail_start))
                return (
                    f"[File: {target.relative_to(root).as_posix()} ({total_lines} lines total)]\n"
                    f"{head}\n"
                    f"... [File has {total_lines} lines ({len(content)} chars); displaying lines 1-{head_cap} and {tail_start}-{total_lines}. "
                    f"Use read_file('{path}', start_line=..., end_line=...) or read_file('{path}', ranges=[[s1, e1], ...]) to inspect specific ranges, "
                    f"or search_code to locate definitions] ...\n"
                    f"{tail}"
                    f"\n[Note: only lines 1-{head_cap} and {tail_start}-{total_lines} are shown above. "
                    f"To read the whole file call read_file('{path}', start_line=1, end_line={total_lines}); "
                    f"to read a specific range call read_file('{path}', start_line=..., end_line=...). "
                    f"Do not call read_file('{path}') without start_line/end_line/ranges again — it returns the same partial view.]"
                )
            return content
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            return f"Error reading {path}: {exc}"

    def _prepare_write_file(path: str, content: str | None, force: bool = False) -> dict[str, Any]:
        """Validate a write/delete target without mutating disk or ToolState."""
        target = ctx.resolve_path(path)
        relative = target.relative_to(root)
        forbidden_dirs = [part for part in relative.parts[:-1] if part in ("tests", "benches")]
        if forbidden_dirs:
            raise ValueError(
                f"Editing or creating files in {forbidden_dirs[0]}/ is prohibited to preserve test-fixture "
                "isolation. Only modify production source files."
            )
        if relative.name == "Cargo.lock":
            raise ValueError("Modifying Cargo.lock is prohibited to preserve reproducible offline dependency resolution")
        if not relative.parts or (content is not None and not isinstance(content, str)):
            raise ValueError("Provide a file path and string or null content")
        if target.exists() and not target.is_file():
            raise ValueError("Path is not a regular file")
        if content is None and not target.is_file():
            raise ValueError("Cannot delete a missing file")
        previous_text = ""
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
            ):
                orig_entry = state.originals.get(relative)
                if relative not in state.originals:
                    orig_for_inline = existing_text
                elif orig_entry and orig_entry[0] is not None:
                    orig_for_inline = orig_entry[0].decode("utf-8", errors="replace")
                else:
                    orig_for_inline = ""
                if orig_for_inline:
                    inline_block_msg = _edited_inline_test_warning(orig_for_inline, content, relative.as_posix())
                    if inline_block_msg:
                        raise ValueError(inline_block_msg)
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
            state.originals[relative] = (target.read_bytes(), st.st_mode, st.st_mtime_ns) if st else None
        if invalidate:
            state.invalidate_write(relative)
        if content is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content.encode("utf-8"))
        _touch_crate_entry_mtime(root, relative)
        cargo_lock_msg = ctx.cargo_lock_update_warning(target) if staged["check_cargo_lock"] else ""
        changed_lines = (
            _changed_line_numbers(staged["previous_text"], content or "")
            if relative.suffix == ".rs"
            else []
        )
        msg = f"Updated {relative.as_posix()} in the working copy." + cargo_lock_msg
        if include_ckg_notice and changed_lines is not None and relative.suffix == ".rs":
            msg += _ckg_cross_file_impact_notice(
                root, state, relative.as_posix(), changed_lines=changed_lines or None
            )
        return {
            "message": msg,
            "cargo_lock_msg": cargo_lock_msg,
            "changed_lines": changed_lines,
        }

    @tool
    @ctx.synchronized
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

    def _rust_post_edit_notices(
        relative: Path,
        content: str,
        updated: str,
        line_ranges: list[tuple[int, int]],
        replacements: list[tuple[str, str, int | None, int | None]],
    ) -> tuple[str, list[int]]:
        """Build static notices and changed line list for an edited production .rs file."""
        notes = ""
        mod_fns, mod_types = _detect_modified_fn_names(replacements)
        impact_lines = []
        if ctx.symbols_mod is not None:
            if mod_fns:
                for fn_name in mod_fns[:3]:
                    callers_list, _ = ctx.symbols_mod.find_rust_references(
                        root, fn_name, max_results=6, callers_only=True,
                        mask_cache=ctx.impact_mask_cache, ckg=getattr(state, "ckg", None), exact=True,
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
                    ref_list, _ = ctx.symbols_mod.find_rust_references(
                        root, t_name, max_results=6, callers_only=False, mask_cache=ctx.impact_mask_cache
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
            updated, changed_lines, root=root, rel_path=relative.as_posix(), ckg=getattr(state, "ckg", None)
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
        sibling_hits = find_unmodified_sibling_patterns(content, updated, relative.as_posix(), max_items=3)
        if sibling_hits:
            sib_desc = "; ".join(
                f"line {h['line']}" + (f" in `{h['enclosing_fn']}`" if h.get("enclosing_fn") else "") + f": `{h['pattern']}`"
                for h in sibling_hits
            )
            notes += (
                f"\n[Sibling-Pattern Notice in {relative.as_posix()}]: replaced statement still appears untouched at {sib_desc}. "
                "Verify whether sibling match/format branches need the same fix."
            )
        return notes, changed_lines

    @tool
    @ctx.synchronized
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
                    item_rel = ctx.resolve_path(item_path).relative_to(root)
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
                item_rel = ctx.resolve_path(path).relative_to(root)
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
                target = ctx.resolve_path(rel_key)
                if not target.is_file():
                    raise ValueError(f"Cannot edit missing file: {rel_key}")
                content = target.read_bytes().decode("utf-8")
                updated = content
                line_ranges = []
                for old_item, new_item, s_line, e_line in file_repls:
                    updated, line_range = _apply_one_replacement(updated, old_item, new_item, s_line, e_line)
                    line_ranges.append(line_range)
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
            state.invalidate_write([entry["relative"] for entry in staged_entries])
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
                is_prod_rs = target.suffix == ".rs"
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
            if check and rs_paths and ctx.cargo_check_ref[0] is not None:
                manifest_rel = (
                    "Cargo.toml"
                    if check_package and (root / "Cargo.toml").is_file()
                    else ctx.nearest_manifest_rel(rs_paths)
                )
                chk_out = ctx.cargo_check_ref[0](manifest_path=manifest_rel, package=check_package)
                out_text += f"\n\n[cargo_check ({manifest_rel})]:\n{chk_out}"
            return out_text
        except (OSError, UnicodeError, ValueError) as exc:
            err_label = path or rel_key
            return f"Error editing {err_label}: {exc}" + state.record_edit_outcome(rel_key, False)

    return read_file, write_file, edit_file
