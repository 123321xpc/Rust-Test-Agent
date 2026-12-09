"""Run the OpenHands CodeActAgent baseline against one Rust benchmark instance."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

_SHARED_DIR = Path(__file__).resolve().parents[1] / "shared"


def _load_mod(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


_SUPPORT = _load_mod("shared_baseline_support", _SHARED_DIR / "baseline_support.py")
_PROMPTS = _load_mod("openhands_prompts", Path(__file__).with_name("prompts.py"))
_TOOLS = _load_mod("openhands_tools", Path(__file__).with_name("tools.py"))

TraceHTTPClient = _SUPPORT.TraceHTTPClient
IsolatedRepoWorkspace = _SUPPORT.IsolatedRepoWorkspace
resolve_llm_timeout = _SUPPORT.resolve_llm_timeout


def _compress_messages(messages: list[Any], keep_recent_tools: int = 8) -> list[Any]:
    """Condense old tool outputs while keeping the system prompt, initial task, and recent steps."""
    if len(messages) <= 4 + keep_recent_tools * 2:
        return messages
    tool_indices = [idx for idx, msg in enumerate(messages) if isinstance(msg, ToolMessage)]
    if len(tool_indices) <= keep_recent_tools:
        return messages
    cutoff = tool_indices[-keep_recent_tools]
    condensed = []
    for idx, msg in enumerate(messages):
        if idx < cutoff and isinstance(msg, ToolMessage):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            if len(content) > 600 and "[earlier observation condensed]" not in content:
                lines = content.splitlines()
                summary = "\n".join(lines[:4]) + f"\n... [earlier observation condensed: {len(lines)} lines] ..."
                condensed.append(ToolMessage(content=summary, tool_call_id=msg.tool_call_id, name=msg.name))
                continue
        condensed.append(msg)
    return condensed


def run_agent(
    repo: str | Path,
    issue: str,
    model: str,
    api_key: str,
    base_url: str | None = None,
    trace: Any = None,
    max_api_calls: int = 150,
    rust_version: str | None = None,
    instance_id: str | None = None,
) -> str:
    """Execute OpenHands CodeActAgent loop in an isolated workspace and return clean git diff."""
    workspace = IsolatedRepoWorkspace(repo, prefix="openhands", instance_id=instance_id, rust_version=rust_version)
    try:
        if trace and workspace.rust_info:
            trace.record("rust_environment", **workspace.rust_info)
        tools, state = _TOOLS.make_tools(workspace)
        tool_map = {t.name: t for t in tools}

        client = TraceHTTPClient(trace, max_calls=max_api_calls, base_url=base_url)
        state.set_budget(client)
        try:
            llm = ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=0,
                timeout=resolve_llm_timeout(base_url),
                max_retries=3,
                http_client=client,
            )
            llm_with_tools = llm.bind_tools(tools)
            system_msg = SystemMessage(content=_PROMPTS.build_system_prompt())
            user_msg = HumanMessage(content=_PROMPTS.build_initial_prompt(workspace.root, issue, workspace.rust_info))
            messages: list[Any] = [system_msg, user_msg]
            consecutive_no_tools = 0
            max_turns = max(max_api_calls, 150)

            for turn in range(max_turns):
                prompt_msgs = _compress_messages(messages)
                try:
                    ai_msg = llm_with_tools.invoke(
                        prompt_msgs,
                        config={"callbacks": [trace]} if trace else None,
                    )
                except RuntimeError as exc:
                    if "Model API call limit reached" in str(exc):
                        patch = workspace.extract_clean_patch()
                        if patch and trace:
                            trace.record("auto_submit_on_limit", patch=patch)
                        return patch
                    raise

                if not isinstance(ai_msg, AIMessage):
                    ai_msg = AIMessage(content=str(ai_msg))
                messages.append(ai_msg)

                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                if not tool_calls:
                    consecutive_no_tools += 1
                    if consecutive_no_tools >= 4:
                        break
                    messages.append(
                        HumanMessage(
                            content=(
                                "Please continue using the provided tools (`execute_bash`, `str_replace_editor`, "
                                "`think`, `finish`). If you have completed and verified the fix, call `finish`."
                            )
                        )
                    )
                    continue

                consecutive_no_tools = 0
                for tc in tool_calls:
                    t_name = tc.get("name", "")
                    t_args = tc.get("args") or {}
                    t_id = tc.get("id") or f"call_{turn}_{t_name}"
                    if t_name not in tool_map:
                        obs = f"ERROR: Unknown tool '{t_name}'."
                    else:
                        try:
                            if trace:
                                trace.record("openhands_tool_call", turn=turn, tool=t_name, args=t_args)
                            obs = tool_map[t_name].invoke(t_args)
                        except Exception as exc:
                            obs = f"ERROR in tool '{t_name}': {exc}"
                        if trace:
                            trace.record("openhands_tool_result", turn=turn, tool=t_name, output=str(obs)[:4000])
                    messages.append(ToolMessage(content=str(obs), tool_call_id=t_id, name=t_name))
                    if state.finished:
                        break

                if state.finished:
                    break

            patch = workspace.extract_clean_patch()
            return patch
        finally:
            client.close()
    finally:
        workspace.close()


def main(argv: list[str] | None = None):
    _SUPPORT.run_cli_main(
        "openhands",
        "Run the OpenHands CodeActAgent baseline against one Rust benchmark instance.",
        run_agent,
        default_api_limit=150,
        argv=argv,
    )


if __name__ == "__main__":
    main()
