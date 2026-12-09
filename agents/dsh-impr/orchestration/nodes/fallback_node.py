"""Fallback graph node: degraded compiling snapshot patch recovery on exhaustion."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any


def _load_locate_module(rel_path: str) -> Any:
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[2] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)


_hooks = _load_locate_module("orchestration/facade_hooks.py")
_call_hook = _hooks.call_hook
_qa = _load_locate_module("orchestration/qa_checks.py")


def _resolve_fallback_patch(ctx: SimpleNamespace, *, error_message: str = "Model API call limit reached") -> str:
    degraded = _qa._try_degraded_patch_fallback(
        ctx.state, trace=ctx.trace, allow_unverified_compiling=True,
        issue_contract=ctx.issue_contract, blackboard=ctx.blackboard,
    )
    if degraded:
        return degraded
    if getattr(ctx.state, "_fallback_blocked_regression", False):
        if ctx.trace:
            ctx.trace.record("fallback_rejected_regression", stage="deterministic_qa_last_resort")
        return ""
    if ctx.trace:
        ctx.trace.record("fallback_no_valid_patch", reason=str(error_message or "exhausted"))
    return ""


def run_fallback_node(ctx: SimpleNamespace, transition_fn: Any, state_in: dict[str, Any], end_node: Any) -> Any:
    patch = _call_hook(
        "_resolve_fallback_patch",
        _resolve_fallback_patch,
        ctx,
        error_message=state_in.get("error_message") or "Model API call limit reached",
    )
    return transition_fn(
        state_in, "fallback", end_node, "fallback_submit", "Recovered fallback patch",
        update={"final_patch": patch},
    )
