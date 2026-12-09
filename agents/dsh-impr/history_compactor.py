"""Block-aligned conversation history compaction for multi-step repair loops."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


def _load_locate_module(rel_path: str) -> Any:
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parent / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)


_DEFAULT_HISTORY_CFG = _load_locate_module("config.py").DEFAULT_CONFIG.history


def normalize_rel_path(path_val: Any) -> str:
    """Normalize a repository path to strip leading `./` and Windows separators."""
    if not path_val:
        return ""
    norm = str(path_val).strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


class MessageCopyAdapter:
    """Uniform read/copy operations over LangChain message objects and plain dicts."""

    @staticmethod
    def is_tool(msg: Any) -> bool:
        return getattr(msg, "type", None) == "tool" or (isinstance(msg, dict) and msg.get("role") == "tool")

    @staticmethod
    def is_ai(msg: Any) -> bool:
        return getattr(msg, "type", None) == "ai" or (isinstance(msg, dict) and msg.get("role") == "assistant")

    @staticmethod
    def get_content(msg: Any) -> Any:
        return msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")

    @staticmethod
    def get_tool_call_id(msg: Any) -> str:
        if isinstance(msg, dict):
            return msg.get("tool_call_id", "") or ""
        return getattr(msg, "tool_call_id", "") or ""

    @staticmethod
    def get_tool_calls(msg: Any) -> Any:
        return msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)

    @staticmethod
    def get_name(msg: Any) -> Any:
        return msg.get("name") if isinstance(msg, dict) else getattr(msg, "name", None)

    @staticmethod
    def update_ai_content(msg: Any, new_content: str) -> Any:
        updates = {"content": new_content}
        if hasattr(msg, "model_copy"):
            return msg.model_copy(update=updates)
        if isinstance(msg, dict):
            copied = dict(msg)
            copied.update(updates)
            return copied
        return msg

    @staticmethod
    def with_tool_content(msg: Any, new_content: str) -> Any:
        if hasattr(msg, "model_copy"):
            return msg.model_copy(update={"content": new_content})
        if hasattr(msg, "copy"):
            return msg.copy(update={"content": new_content})
        if isinstance(msg, dict):
            new_dict = dict(msg)
            new_dict["content"] = new_content
            return new_dict
        from langchain_core.messages import ToolMessage
        return ToolMessage(
            content=new_content,
            tool_call_id=getattr(msg, "tool_call_id", ""),
            name=getattr(msg, "name", None),
        )


class MutationHistoryIndex:
    """Index AI tool calls and successful file mutations to spot invalidated reads."""

    def __init__(
        self,
        tc_map: dict[str, dict[str, Any]],
        file_modified_indices: dict[str, list[int]],
        last_restore_idx: int,
    ) -> None:
        self.tc_map = tc_map
        self.file_modified_indices = file_modified_indices
        self.last_restore_idx = last_restore_idx

    @staticmethod
    def _mutation_succeeded(res_text: str | None) -> bool:
        if res_text is None:
            return False
        head = res_text.lstrip()
        if head.startswith(("Error", "No changes to revert")):
            return False
        if head.startswith("[earlier ") and "error omitted" in head[:80]:
            return False
        return True

    @classmethod
    def build(cls, messages: list[Any], tool_indices: list[int], adapter: MessageCopyAdapter) -> MutationHistoryIndex:
        tool_results_by_id: dict[str, str] = {}
        for idx in tool_indices:
            tm = messages[idx]
            tm_id = adapter.get_tool_call_id(tm)
            if tm_id:
                tm_content = adapter.get_content(tm)
                tool_results_by_id[tm_id] = tm_content if isinstance(tm_content, str) else ""

        tc_map: dict[str, dict[str, Any]] = {}
        file_modified_indices: dict[str, list[int]] = {}
        last_restore_idx = -1
        for idx, m in enumerate(messages):
            if not adapter.is_ai(m):
                continue
            t_calls = adapter.get_tool_calls(m)
            if not isinstance(t_calls, list):
                continue
            for tc in t_calls:
                if not (isinstance(tc, dict) and tc.get("id")):
                    continue
                tc_id = tc["id"]
                tc_map[tc_id] = tc
                t_name = tc.get("name")
                t_args = tc.get("args") or {}
                if not (isinstance(t_args, dict) and cls._mutation_succeeded(tool_results_by_id.get(tc_id))):
                    continue
                if t_name in ("edit_file", "write_file", "revert_file"):
                    p = normalize_rel_path(t_args.get("target_src") or t_args.get("path"))
                    if p:
                        file_modified_indices.setdefault(p, []).append(idx)
                    if t_name == "edit_file" and isinstance(t_args.get("edits"), list):
                        for item in t_args["edits"]:
                            if isinstance(item, dict) and item.get("path"):
                                ep = normalize_rel_path(item.get("path"))
                                if ep and idx not in file_modified_indices.get(ep, ()):
                                    file_modified_indices.setdefault(ep, []).append(idx)
                elif t_name == "checkpoint" and str(t_args.get("action", "")).strip().lower() == "restore":
                    last_restore_idx = idx
        return cls(tc_map, file_modified_indices, last_restore_idx)

    def stale_read_replacement(self, msg_idx: int, tool_name: str, target_p: str) -> str | None:
        if tool_name not in ("read_lines", "read_file"):
            return None
        mod_indices = self.file_modified_indices.get(target_p, [])
        if self.last_restore_idx > msg_idx or any(mod_idx > msg_idx for mod_idx in mod_indices):
            return f"[earlier read of '{target_p}' omitted: file was modified in subsequent step; line numbers may have shifted]"
        return None


def _compact_old_ai_message(msg: Any, adapter: MessageCopyAdapter, cfg: Any) -> Any:
    ai_content = adapter.get_content(msg)
    content_changed = False
    if (
        isinstance(ai_content, str)
        and len(ai_content) > cfg.ai_content_compact_threshold
        and "[earlier thought omitted" not in ai_content
    ):
        lines = ai_content.splitlines()
        if len(lines) > cfg.ai_content_line_threshold:
            head = "\n".join(lines[:cfg.ai_content_head_lines])
            tail = "\n".join(lines[-cfg.ai_content_tail_lines:])
            omitted = len(lines) - (cfg.ai_content_head_lines + cfg.ai_content_tail_lines)
            ai_content = f"{head}\n... [earlier thought omitted ({omitted} lines)] ...\n{tail}"
        else:
            ai_content = (
                ai_content[:cfg.ai_content_head_chars]
                + "\n... [earlier thought omitted] ...\n"
                + ai_content[-cfg.ai_content_tail_chars:]
            )
        content_changed = True

    tool_calls = adapter.get_tool_calls(msg)
    if isinstance(tool_calls, list) and tool_calls:
        if content_changed:
            return adapter.update_ai_content(msg, ai_content)
    return msg


def _compact_old_test_or_check_json(content: str, cfg: Any) -> str | None:
    try:
        data = json.loads(content)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if str(data.get("note", "")).startswith("[earlier"):
        return content
    if "status" in data:
        err_codes: list[str] = []
        for d in data.get("diagnostics", []):
            if isinstance(d, dict) and d.get("level") == "error" and d.get("code"):
                if d["code"] not in err_codes:
                    err_codes.append(d["code"])
        payload: dict[str, Any] = {
            "status": data.get("status"),
            "tests_executed": data.get("tests_executed", 0),
            "tests_ignored": data.get("tests_ignored", 0),
            "failed_tests": data.get("failed_tests", [])[:cfg.failed_tests_preview_cap],
            "note": "[earlier test output compacted]",
        }
        if data.get("warning"):
            payload["warning"] = data["warning"]
        if err_codes:
            payload["compiler_errors"] = err_codes[:cfg.compiler_errors_cap]
        return json.dumps(payload, ensure_ascii=False)
    if "exit_code" in data and "diagnostics" in data:
        diags = data.get("diagnostics", [])
        errs = [d for d in diags if isinstance(d, dict) and d.get("level") == "error"]
        err_summary = []
        for d in errs[:cfg.compiler_errors_cap]:
            spans = d.get("spans") or []
            first_span = spans[0] if spans else {}
            err_summary.append({
                "code": d.get("code"),
                "category": d.get("category"),
                "file": first_span.get("file_name"),
                "line": first_span.get("line_start"),
                "msg": (d.get("message") or "")[:cfg.error_msg_preview_chars],
            })
        return json.dumps({
            "exit_code": data.get("exit_code"),
            "error_count": len(errs),
            "warning_count": len([d for d in diags if isinstance(d, dict) and d.get("level") == "warning"]),
            "top_errors": err_summary,
            "note": "[earlier cargo_check output compacted]",
        }, ensure_ascii=False)
    return None


def _compact_old_structure_json(content: str, cfg: Any) -> str | None:
    try:
        data = json.loads(content)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if str(data.get("note", "")).startswith("[earlier"):
        return content
    if "workspace_members" in data:
        members = [
            {"name": m.get("name"), "manifest_path": m.get("manifest_path")}
            for m in data.get("workspace_members", []) if isinstance(m, dict)
        ]
        return json.dumps({
            "workspace_root": data.get("workspace_root"),
            "workspace_members": members,
            "note": "[earlier cargo_workspace targets compacted]",
        }, ensure_ascii=False)
    if "results" in data or "outline" in data:
        items = data.get("results") or data.get("outline") or []
        slim = [
            {"path": x.get("path"), "line": x.get("line"), "kind": x.get("kind"), "name": x.get("name")}
            for x in items[:cfg.symbols_preview_cap] if isinstance(x, dict)
        ]
        return json.dumps({
            "count": len(items),
            "top_matches": slim,
            "truncated": data.get("truncated", False),
            "note": "[earlier rust_symbols output compacted]",
        }, ensure_ascii=False)
    return None


def _compact_old_prose_or_read_pointer(
    content: str,
    tool_name: str,
    target_p: str,
    tc_info: dict[str, Any],
    cfg: Any,
) -> str:
    if content.startswith("[earlier ") or "[omitted " in content or "[earlier output truncated]" in content:
        return content
    lines = content.splitlines()
    first_line = next((l.strip() for l in lines if l.strip()), "")[:cfg.first_line_preview_chars]
    if content.startswith(("Error editing ", "Error writing ", "Error reading ", "Error searching ")):
        return f"[earlier {tool_name} error omitted: {first_line}]"
    if tool_name in ("read_lines", "read_file") and target_p:
        t_args = tc_info.get("args") or {}
        s_l = t_args.get("start_line")
        e_l = t_args.get("end_line")
        r_l = t_args.get("ranges")
        if r_l:
            rng = f"ranges={r_l}"
        elif s_l is not None or e_l is not None:
            rng = f"[{s_l}, {e_l}]"
        else:
            rng = "(whole file)"
        return (
            f"[earlier {tool_name} of '{target_p}' {rng} elided ({len(lines)} lines); "
            f"re-read with read_file('{target_p}', start_line=..., end_line=...) if the exact lines are still needed]"
        )
    return f"[earlier {tool_name} output omitted ({len(lines)} lines): {first_line}]"


def compress_history_messages(
    messages: Any,
    keep_recent_steps: int = _DEFAULT_HISTORY_CFG.keep_recent_steps,
    test_cutoff_steps: int = _DEFAULT_HISTORY_CFG.test_cutoff_steps,
    block_size: int = _DEFAULT_HISTORY_CFG.default_block_size,
    *,
    config: Any = None,
) -> Any:
    """Compress verbose tool outputs and older reasoning turns using block-aligned retention."""
    cfg = config or _DEFAULT_HISTORY_CFG
    if not isinstance(messages, list) or len(messages) <= test_cutoff_steps * 2:
        return messages

    adapter = MessageCopyAdapter()
    tool_indices = [i for i, m in enumerate(messages) if adapter.is_tool(m)]
    if not tool_indices:
        return messages

    total_tools = len(tool_indices)
    raw_code_cutoff = max(0, total_tools - min(keep_recent_steps, total_tools))
    raw_test_cutoff = max(0, total_tools - min(test_cutoff_steps, total_tools))
    history_idx = MutationHistoryIndex.build(messages, tool_indices, adapter)

    if block_size > 1:
        code_pos = (raw_code_cutoff // block_size) * block_size
        test_pos = (raw_test_cutoff // block_size) * block_size
    else:
        code_pos = raw_code_cutoff
        test_pos = raw_test_cutoff

    code_cutoff_idx = tool_indices[code_pos] if code_pos < total_tools else len(messages)
    test_cutoff_idx = tool_indices[test_pos] if test_pos < total_tools else len(messages)

    compressed: list[Any] = []
    for i, msg in enumerate(messages):
        if adapter.is_ai(msg) and i < code_cutoff_idx:
            msg = _compact_old_ai_message(msg, adapter, cfg)

        if not adapter.is_tool(msg):
            compressed.append(msg)
            continue

        content = adapter.get_content(msg)
        if not isinstance(content, str):
            compressed.append(msg)
            continue

        stripped = content.strip()
        t_id = adapter.get_tool_call_id(msg)
        tc_info = history_idx.tc_map.get(t_id, {})
        tool_name = tc_info.get("name") or adapter.get_name(msg) or "tool"
        target_p = normalize_rel_path((tc_info.get("args") or {}).get("path")) if tool_name in ("read_lines", "read_file") else ""

        new_content = history_idx.stale_read_replacement(i, tool_name, target_p)
        if (
            new_content is None
            and len(content) <= cfg.short_tool_output_threshold
            and not (i < code_cutoff_idx and content.startswith("Error ") and "\n" in content)
        ):
            compressed.append(msg)
            continue

        is_json_obj = stripped.startswith("{") and stripped.endswith("}")
        if new_content is None and i < test_cutoff_idx and is_json_obj:
            new_content = _compact_old_test_or_check_json(content, cfg)

        if new_content is None and i < code_cutoff_idx:
            if is_json_obj:
                new_content = _compact_old_structure_json(content, cfg)
            if new_content is None:
                new_content = _compact_old_prose_or_read_pointer(content, tool_name, target_p, tc_info, cfg)

        if new_content is not None and new_content != content:
            compressed.append(adapter.with_tool_content(msg, new_content))
        else:
            compressed.append(msg)

    return compressed
