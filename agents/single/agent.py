"""Standalone Vanilla Rust ReAct Single-Agent baseline runner."""

from __future__ import annotations

import functools
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

_SHARED_DIR = Path(__file__).resolve().parents[1] / "shared"


def _load_local(name: str, path: Path):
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


_SUPPORT = _load_local("shared_baseline_support", _SHARED_DIR / "baseline_support.py")
_TOOLS = _load_local("single_agent_tools", Path(__file__).with_name("tools.py"))

make_tools = _TOOLS.make_tools
TraceHTTPClient = _SUPPORT.TraceHTTPClient
TraceRecorder = _SUPPORT.TraceRecorder
resolve_llm_timeout = _SUPPORT.resolve_llm_timeout
benchmark_toolchain = _SUPPORT.benchmark_toolchain
configure_network_proxy = _SUPPORT.configure_network_proxy
configure_repair_git = _SUPPORT.configure_repair_git
run_cli_main = _SUPPORT.run_cli_main

SYSTEM_PROMPT = """You are an autonomous Rust software engineer resolving an issue in a repository.
Use the provided tools to search and inspect files, understand symbol definitions (`rust_symbols`), edit production source files minimally (`edit_file`, `write_file`), verify compilation and tests (`cargo_check`, `cargo_test`, `rust_error_explain`, or `run_command`), and call `generate_patch` to submit your final diff.

Strict constraints:
- Never create, modify, or delete existing test/bench files (e.g., under `tests/`, `test/`, `test_data/`, `benches/`, or named `test.rs`, `tests.rs`, `test_*.rs`, `*_test.rs`, `*_tests.rs`), nor edit pre-existing inline `#[cfg(test)] mod tests` blocks.
- Never modify or delete generated or lock files (`Cargo.lock`, `target/`, `.cargo/`, `*.snap`, `*.rs.bk`).
- Keep any temporary scratch test outside the repository or clean it up; submit only minimal, targeted production changes via `generate_patch(paths=[...])`."""


def _compress_history_messages(messages, keep_recent_steps: int = 12, test_cutoff_steps: int = 2, block_size: int = 2):
    """Trim old tool outputs with block-aligned cutoffs to keep context bounded."""
    if not isinstance(messages, list) or len(messages) <= test_cutoff_steps * 2:
        return messages
    tool_indices = [
        i for i, m in enumerate(messages)
        if getattr(m, "type", None) == "tool" or (isinstance(m, dict) and m.get("role") == "tool")
    ]
    if not tool_indices:
        return messages

    total_tools = len(tool_indices)
    raw_code_cutoff = max(0, total_tools - min(keep_recent_steps, total_tools))
    code_pos = (raw_code_cutoff // block_size) * block_size if block_size > 1 else raw_code_cutoff
    code_cutoff_idx = tool_indices[code_pos] if code_pos < total_tools else len(messages)

    raw_test_cutoff = max(0, total_tools - min(test_cutoff_steps, total_tools))
    test_pos = (raw_test_cutoff // block_size) * block_size if block_size > 1 else raw_test_cutoff
    test_cutoff_idx = tool_indices[test_pos] if test_pos < total_tools else len(messages)

    compressed = []
    for idx, msg in enumerate(messages):
        is_tool = getattr(msg, "type", None) == "tool" or (isinstance(msg, dict) and msg.get("role") == "tool")
        if not is_tool:
            compressed.append(msg)
            continue
        content = getattr(msg, "content", "") if not isinstance(msg, dict) else msg.get("content", "")
        name = getattr(msg, "name", None) if not isinstance(msg, dict) else msg.get("name")
        if not isinstance(content, str) or len(content) <= 500 or "[earlier " in content[:40]:
            compressed.append(msg)
            continue

        new_content = None
        if idx < test_cutoff_idx and name in ("cargo_test", "cargo_check") and content.lstrip().startswith("{"):
            try:
                parsed = json.loads(content)
                new_content = json.dumps({
                    k: parsed[k] for k in ("status", "exit_code") if k in parsed
                } | {"note": f"[earlier {name} output compacted]"}, ensure_ascii=False)
            except Exception:
                pass
        if new_content is None and idx < code_cutoff_idx:
            lines = content.splitlines()
            head = next((ln.strip() for ln in lines if ln.strip()), "")[:100]
            new_content = f"[earlier {name or 'tool'} output omitted ({len(lines)} lines): {head}]"

        if new_content is not None and new_content != content:
            if hasattr(msg, "model_copy"):
                compressed.append(msg.model_copy(update={"content": new_content}))
            elif hasattr(msg, "copy"):
                compressed.append(msg.copy(update={"content": new_content}))
            elif isinstance(msg, dict):
                copied = dict(msg)
                copied["content"] = new_content
                compressed.append(copied)
            else:
                from langchain_core.messages import ToolMessage
                compressed.append(ToolMessage(
                    content=new_content,
                    tool_call_id=getattr(msg, "tool_call_id", ""),
                    name=name,
                ))
        else:
            compressed.append(msg)
    return compressed


def _continuation_prompt(state: Any, client: Any) -> str:
    prompt = (
        "The repair patch has not been submitted yet. Continue resolving the issue "
        "and call generate_patch(paths=[...]) with the modified production files to finish."
    )
    paths = state.submittable_paths() if hasattr(state, "submittable_paths") else state.changed_paths()
    changed = [p.as_posix() for p in paths]
    if changed:
        prompt += f" Currently modified files: {changed}."
    remaining = getattr(client, "remaining_calls", None)
    if isinstance(remaining, int):
        prompt += f" Remaining API calls: {remaining}."
    return prompt


def run_agent(
    repo: str | Path,
    issue: str,
    model: str,
    api_key: str,
    base_url: str | None = None,
    trace: Any = None,
    max_api_calls: int = 150,
    rust_version: str | None = None,
    require_reproduction: bool = False,
    instance_id: str | None = None,
) -> str:
    """Execute one standalone Rust ReAct agent loop and return the submitted unified diff."""
    _ = require_reproduction
    configure_repair_git()
    kwargs: dict[str, Any] = {}
    if instance_id is not None:
        kwargs["instance_id"] = instance_id
    tools, state = (
        make_tools(Path(repo), rust_version, **kwargs)
        if rust_version is not None
        else make_tools(Path(repo), **kwargs)
    )
    try:
        if rust_version is not None and state.rust_info:
            info = state.rust_info
            if trace:
                trace.record("rust_environment", **info)
            issue = (
                f"Evaluation Rust environment: {info['rustc']}; {info['cargo']} "
                f"(source: {info['source']}).\n\n{issue}"
            )
        client = TraceHTTPClient(trace, max_calls=max_api_calls, base_url=base_url)
        if hasattr(state, "set_budget"):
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
            compress_fn = functools.partial(_compress_history_messages, keep_recent_steps=12, test_cutoff_steps=2, block_size=2)
            if hasattr(llm, "bind_tools") and callable(getattr(llm, "bind_tools")):
                orig_bind_tools = llm.bind_tools

                def _bind_tools_with_compression(*args, **kw):
                    bound = orig_bind_tools(*args, **kw)
                    return RunnableLambda(compress_fn) | bound

                object.__setattr__(llm, "bind_tools", _bind_tools_with_compression)

            agent = create_agent(model=llm, tools=tools, system_prompt=SYSTEM_PROMPT)
            config: dict[str, Any] = {"recursion_limit": sys.maxsize}
            if trace:
                config["callbacks"] = [trace]
            messages: list[dict[str, Any]] = [{"role": "user", "content": issue}]
            consecutive_no_tools = 0
            while True:
                try:
                    result = agent.invoke({"messages": messages}, config=config)
                except RuntimeError as exc:
                    if "Model API call limit reached" in str(exc):
                        fallback = state.patch or (state.extract_clean_patch() if hasattr(state, "extract_clean_patch") else "")
                        if fallback:
                            if trace:
                                trace.record("auto_submit_on_limit", patch=fallback)
                            return fallback
                    raise
                if state.patch:
                    break
                if not isinstance(result, dict) or not isinstance(result.get("messages"), list):
                    raise RuntimeError("Agent did not generate a non-empty patch")

                last_msg = result["messages"][-1]
                has_tool_call = bool(
                    getattr(last_msg, "tool_calls", None) or (isinstance(last_msg, dict) and last_msg.get("tool_calls"))
                )
                if not has_tool_call:
                    consecutive_no_tools += 1
                    if consecutive_no_tools >= 4:
                        fallback = state.extract_clean_patch() if hasattr(state, "extract_clean_patch") else ""
                        if fallback:
                            if trace:
                                trace.record("auto_submit_on_idle", patch=fallback)
                            return fallback
                        raise RuntimeError("Agent stopped calling tools without submitting a patch")
                else:
                    consecutive_no_tools = 0

                messages = compress_fn(result["messages"]) + [
                    {"role": "user", "content": _continuation_prompt(state, client)}
                ]
        finally:
            client.close()
        if not state.patch:
            raise RuntimeError("Agent did not generate a non-empty patch")
        return state.patch
    finally:
        state.close()


def main(argv: list[str] | None = None):
    run_cli_main(
        "single",
        __doc__ or "Run the standalone Vanilla Rust ReAct single-agent baseline.",
        run_agent,
        default_api_limit=150,
        argv=argv,
    )


if __name__ == "__main__":
    main()
