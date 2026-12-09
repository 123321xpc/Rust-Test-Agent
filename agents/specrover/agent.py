"""Run the SpecRover (AutoCodeRover-v2) baseline against one Rust benchmark instance."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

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
_WORKFLOW = _load_mod("specrover_workflow", Path(__file__).with_name("workflow.py"))

TraceHTTPClient = _SUPPORT.TraceHTTPClient
IsolatedRepoWorkspace = _SUPPORT.IsolatedRepoWorkspace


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
    """Run SpecRover in an isolated Rust checkout and return clean unified diff."""
    workspace = IsolatedRepoWorkspace(repo, prefix="specrover", instance_id=instance_id, rust_version=rust_version)
    try:
        if trace and workspace.rust_info:
            trace.record("rust_environment", **workspace.rust_info)
        client = TraceHTTPClient(trace, max_calls=max_api_calls, base_url=base_url)
        try:
            return _WORKFLOW.run_specrover_workflow(
                workspace=workspace,
                issue=issue,
                model=model,
                api_key=api_key,
                base_url=base_url,
                client=client,
                trace=trace,
            )
        finally:
            client.close()
    finally:
        workspace.close()


def main(argv: list[str] | None = None):
    _SUPPORT.run_cli_main(
        "specrover",
        "Run the SpecRover (AutoCodeRover-v2) baseline against one Rust benchmark instance.",
        run_agent,
        default_api_limit=150,
        argv=argv,
    )


if __name__ == "__main__":
    main()
