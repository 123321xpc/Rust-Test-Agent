"""Prompt loaders and formatters adapted from OpenHands CodeActAgent (v0.62.0)."""

from __future__ import annotations

import re
from pathlib import Path

_UPSTREAM_PROMPTS = Path(__file__).resolve().parent / "upstream_ref" / "prompts"


def build_system_prompt() -> str:
    """Render the upstream OpenHands CodeAct system prompt without external Jinja2 deps."""
    raw = (_UPSTREAM_PROMPTS / "system_prompt.j2").read_text(encoding="utf-8")
    # Strip the Jinja include block for security_risk_assessment (not used in non-interactive benchmark mode).
    cleaned = re.sub(
        r"<SECURITY_RISK_ASSESSMENT>.*?</SECURITY_RISK_ASSESSMENT>\s*",
        "",
        raw,
        flags=re.DOTALL,
    )
    return cleaned.strip()


def build_initial_prompt(workspace_path: Path, issue: str, rust_info: dict | None = None) -> str:
    """Render the OpenHands SWE-bench default prompt adapted for Rust repository evaluation."""
    raw = (_UPSTREAM_PROMPTS / "swe_default.j2").read_text(encoding="utf-8")
    ws = workspace_path.resolve().as_posix()
    rendered = raw.replace("/workspace/{{ workspace_dir_name }}", ws)
    rendered = rendered.replace("{{ workspace_dir_name }}", ws)
    rendered = rendered.replace("{{ instance.problem_statement }}", issue.strip())
    rendered = rendered.replace("{{ instance.base_commit }}", "base")
    rendered = rendered.replace("python code repository", "Rust code repository")
    rendered = rendered.replace(
        "development Python environment",
        "Rust and Cargo development environment",
    )
    if rust_info:
        env_line = (
            f"Evaluation Rust environment: {rust_info.get('rustc', 'rustc')}; "
            f"{rust_info.get('cargo', 'cargo')} (source: {rust_info.get('source', 'benchmark')}).\n\n"
        )
        rendered = env_line + rendered
    return rendered.strip()
