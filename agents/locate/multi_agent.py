"""Adaptive multi-agent orchestration for Rust repository-level issue resolution.

Architecture:
  Layer 0 (Deterministic): Rust CKG, rustc diagnostics + auto-lookup
  Agent 1 (Navigator & Reproducer): Issue contract extraction, 1-3 fault chains, Red test
  Adaptive Gate (AdaCoder-inspired): Fast Path (simple single-file) vs Planned Path (complex/multi-file/trait)
  Agent 2 (Rust Architect / Suggester): Clean-context root-cause arbitration & Rust contract RepairPlan
  Agent 3 (Rust Fixer): Minimal edit_file loop + compiler/test verification + bounded failure escalation
  Agent 4 (Patch QA & Verifier): Deterministic Red-Green/post-strip/hygiene gate + independent LLM audit
"""

import functools
import hashlib
import operator
import os
import json
import re
import shutil
import time
import difflib
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

# File-based loading also supports agent.py and isolated trajectory replay.
import importlib.util
_units_spec = importlib.util.spec_from_file_location("test_repair_units", Path(__file__).with_name("repair_units.py"))
_repair_units = importlib.util.module_from_spec(_units_spec)
_units_spec.loader.exec_module(_repair_units)
RepairUnitSpec = _repair_units.RepairUnitSpec
_candidates_spec = importlib.util.spec_from_file_location("test_repair_candidates", Path(__file__).with_name("repair_candidates.py"))
_repair_candidates = importlib.util.module_from_spec(_candidates_spec)
_candidates_spec.loader.exec_module(_repair_candidates)
RepairCandidate = _repair_candidates.RepairCandidate
_impact_spec = importlib.util.spec_from_file_location("test_rust_impact", Path(__file__).with_name("rust_impact.py"))
_rust_impact = importlib.util.module_from_spec(_impact_spec)
_impact_spec.loader.exec_module(_rust_impact)
_tools_spec = importlib.util.spec_from_file_location("test_tools_helpers", Path(__file__).with_name("tools.py"))
_tools_helpers = importlib.util.module_from_spec(_tools_spec)
_tools_spec.loader.exec_module(_tools_helpers)
_slicer_spec = importlib.util.spec_from_file_location("test_rust_slicer", Path(__file__).with_name("rust_slicer.py"))
_rust_slicer = importlib.util.module_from_spec(_slicer_spec)
_slicer_spec.loader.exec_module(_rust_slicer)
_inline_test_line_ranges = _tools_helpers.inline_test_line_ranges
_touched_line_hits_inline_tests = _tools_helpers.touched_line_hits_inline_tests
_macro_invocation_callers = _tools_helpers._macro_invocation_callers
_is_env_dependency_blocker = _tools_helpers.is_env_dependency_blocker


class _StageBudgetReached(Exception):
    def __init__(self, role: str, used: int, cap: int):
        super().__init__(f"Stage '{role}' reached its budget cap ({used}/{cap})")
        self.role = role
        self.used = used
        self.cap = cap


class _StageReserveReached(Exception):
    def __init__(self, role: str, remaining: int, reserve: int):
        super().__init__(f"Global API reserve reached during '{role}' (remaining={remaining}, reserve={reserve})")
        self.role = role
        self.remaining = remaining
        self.reserve = reserve


class _AutoEscalate(Exception):
    def __init__(self, reason: str, detail: dict[str, Any]):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


_TRIVIAL_BACKTICKS = frozenset({
    "true", "false", "none", "some", "ok", "err", "self", "mut", "pub", "fn",
    "struct", "enum", "trait", "impl", "use", "mod", "crate", "super", "let",
    "cargo", "rustc", "rust", "test", "tests", "lib", "main", "src", "str",
    "u8", "u16", "u32", "u64", "usize", "i8", "i16", "i32", "i64", "isize",
    "f32", "f64", "bool", "char", "vec", "string", "option", "result",
})


def extract_issue_contract(issue: str) -> dict[str, Any]:
    """Deterministically extract requested symbols, API candidates, and Rust complexity signals."""
    backticked = re.findall(r"\x60([A-Za-z_][A-Za-z0-9_:]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)\x60", issue or "")
    requested_symbols: list[str] = []
    seen: set[str] = set()
    for item in backticked:
        clean = item.strip(":")
        if not clean or clean.lower() in _TRIVIAL_BACKTICKS:
            continue
        if clean not in seen:
            seen.add(clean)
            requested_symbols.append(clean)

    # Identify explicitly requested new API names (e.g., "Add timestamp_micros to Utc")
    new_api_candidates: list[str] = []
    add_patterns = (
        r"(?i)\b(?:add|implement|introduce|expose|provide|support)\s+(?:a\s+|an\s+|the\s+)?(?:new\s+)?(?:public\s+)?(?:method|fn|function|trait|struct|enum|type|field|variant|api)?\s*\x60([A-Za-z_][A-Za-z0-9_:]*)\x60",
        r"(?i)\x60([A-Za-z_][A-Za-z0-9_]*)\x60\s+(?:method|function|fn|trait|struct|enum)\s+(?:should|must|needs?\s+to)\s+(?:be\s+)?(?:added|implemented|exposed)",
    )
    for pat in add_patterns:
        for m in re.finditer(pat, issue or ""):
            sym = m.group(1).split("::")[-1].strip()
            if sym and sym.lower() not in _TRIVIAL_BACKTICKS and sym not in new_api_candidates:
                new_api_candidates.append(sym)

    low = (issue or "").lower()
    mentions_trait_or_lifetime = bool(
        re.search(r"\b(?:trait|lifetimes?|where\s+[a-z]:|dyn\s+[a-z_]|send\s*\+\s*sync|asref|borrow<)\b", low)
        or re.search(r"<\s*[A-Z][A-Za-z0-9_]*\s*:\s*[A-Z]", issue or "")
        or re.search(r"(?:<|&\s*(?:mut\s+)?|\blifetimes?\s+)'(?!static\b|_+\b)[a-z_][a-z0-9_]*\b(?!')", issue or "")
        or re.search(r"\x60'(?!static\b|_+\b)[a-z_][a-z0-9_]*\x60", issue or "")
        or re.search(r"(?<![A-Za-z0-9_])'(?!static\b|_+\b)[a-z_][a-z0-9_]*\s*(?::|\+)", issue or "")
    )
    mentions_macro = bool(re.search(r"\b(?:macro|proc_macro|derive\(|macro_rules)\b", low))
    mentions_new_api = bool(
        new_api_candidates
        or re.search(r"\b(?:add\s+(?:method|function|support|api|a\s+new)|feature\s+request|new\s+method|missing\s+method)\b", low)
    )
    mentions_feature_flag = bool(re.search(r"\b(?:feature\s+flag|cfg\(|--features|--all-features|no_default_features|no_std)\b", low))
    _toolchain_flags = frozenset({
        "example", "examples", "explain", "verbose", "nocapture", "no-capture",
        "show-output", "release", "debug-assertions", "features", "all-features",
        "no-default-features", "all-targets", "workspace", "offline", "frozen",
        "locked", "quiet", "color", "message-format", "target-dir", "version", "help",
    })
    _cli_flags = [
        m.group(1)
        for m in re.finditer(r"(?<!diff )(?<![A-Za-z0-9_,-])--([a-z0-9][a-z0-9_-]*)", low)
        if m.group(1) not in _toolchain_flags
    ]
    mentions_cli_or_additive_flag = bool(
        re.search(r"\b(?:another\s+(?:argument|flag|option)|new\s+(?:flag|option|argument|field))\b", low)
        or (
            _cli_flags
            and re.search(
                r"\b(?:flag|option|argument|cli|wire|introduce|clap|structopt)\b"
                r"|\badd(?:ing)?\s+(?:a\s+|an\s+|the\s+|new\s+)?(?:flag|option|argument)\b",
                low,
            )
        )
    )
    mentions_lifetime_cleanup = bool(
        mentions_trait_or_lifetime
        and re.search(
            r"\b(?:simplif(?:y|ied|ication)|unneeded|unused|redundant|elide|elision|other\s+functions?|all\s+methods?)\b",
            low,
        )
    )
    mentions_test_change = bool(
        re.search(r"\b(?:test|tests|snapshot|snapshots|fixture|fixtures|assert(?:ion)?|golden)\b", low)
        and re.search(r"\b(?:add|update|fix|change|modify|refresh|regression|expected|failing|remove|copy|clone|duplicate|rename|split)\b", low)
    )
    requests_documentation_change = bool(re.search(
        r"\b(?:add|update|fix|correct|revise|clarify|rewrite|improve)\s+"
        r"(?:(?:the|a|an|existing|project|public|relevant)\s+){0,4}"
        r"(?:documentation|docs?|readme|rustdoc|doc(?:umentation)?\s+comments?)\b"
        r"|\b(?:documentation|docs?|readme|rustdoc|doc\s+comments?)\s+"
        r"(?:should|must|needs?)\s+(?:to\s+)?(?:be\s+)?"
        r"(?:added|updated|fixed|corrected|revised|clarified|rewritten|improved)\b",
        low,
    ))
    mentions_documentation = requests_documentation_change or bool(
        re.search(r"\b(?:documentation|docs?|readme|changelog|release\s+notes?|rustdoc|doc\s+comment)\b", low)
        and re.search(r"\b(?:add|update|fix|change|modify|refresh|document|correct|write)\b", low)
    )
    expected_m = re.search(
        r"(?ims)^#{1,4}\s*(?:expected(?:\s+result|\s+behavior)?|proposed(?:\s+fix|\s+solution)?|requirements?)\b.*?(?=^#{1,4}\s|\Z)",
        issue or "",
    )
    expected_result_excerpt = expected_m.group(0).strip()[:600] if expected_m else ""

    title_line = next((ln.strip() for ln in (issue or "").splitlines() if ln.strip()), "")
    if title_line:
        for pat in (
            r"\b([A-Z][A-Za-z0-9_]*::[A-Za-z_][A-Za-z0-9_]*)\b",
            r"\b([A-Z][a-z0-9_]+[A-Z][A-Za-z0-9_]*)\b",
        ):
            for tok in re.findall(pat, title_line):
                clean = tok.strip(":")
                if (
                    clean
                    and clean.lower() not in _TRIVIAL_BACKTICKS
                    and clean not in ("GitHub", "MacOS", "macOS", "JavaScript", "TypeScript")
                    and clean not in seen
                ):
                    seen.add(clean)
                    requested_symbols.append(clean)

    ref_scan_text = re.sub(r"(?m)^[^\n]*\b(?:TRACE|DEBUG|INFO|WARN|ERROR)\|[^\n]*$", "", issue or "")
    referenced_files: list[str] = []
    seen_files: set[str] = set()
    for m in re.finditer(r"(?:blob/[0-9a-fA-F]{7,40}/|(?<![A-Za-z0-9_./-]))([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.rs)\b", ref_scan_text):
        fpath = m.group(1).lstrip("./")
        if fpath and fpath not in seen_files and not _is_non_prod_path(fpath):
            seen_files.add(fpath)
            referenced_files.append(fpath)

    companion_api_hints: list[str] = []
    if (
        "len" in new_api_candidates
        or (mentions_new_api and any(s.split("::")[-1] == "len" for s in requested_symbols))
    ):
        companion_api_hints.append(
            "When adding `pub fn len(&self)`, check whether `pub fn is_empty(&self) -> bool` is also expected by Rust/Clippy conventions."
        )

    return {
        "requested_symbols": requested_symbols[:20],
        "new_api_candidates": new_api_candidates[:10],
        "companion_api_hints": companion_api_hints,
        "referenced_files": referenced_files[:10],
        "expected_result_excerpt": expected_result_excerpt,
        "signals": {
            "mentions_trait_or_lifetime": mentions_trait_or_lifetime,
            "mentions_lifetime_cleanup": mentions_lifetime_cleanup,
            "mentions_macro": mentions_macro,
            "mentions_new_api": mentions_new_api,
            "mentions_feature_flag": mentions_feature_flag,
            "mentions_cli_or_additive_flag": mentions_cli_or_additive_flag,
            "mentions_test_change": mentions_test_change,
            "mentions_documentation": mentions_documentation,
            "requests_documentation_change": requests_documentation_change,
        },
    }


def allocate_stage_budgets(max_api_calls: int | None) -> dict[str, int | None]:
    """Allocate per-stage caps and final QA reserve from a single global API_LIMIT."""
    if max_api_calls is None:
        return {
            "total": None,
            "navigator_cap": 20,
            "suggester_cap": 8,
            "fixer_attempt_cap": 65,
            "verifier_cap": 8,
            "verifier_reserve": 5,
        }
    if max_api_calls <= 6:
        return {
            "total": max_api_calls,
            "navigator_cap": max(1, max_api_calls // 2),
            "suggester_cap": 1,
            "fixer_attempt_cap": max(1, max_api_calls - 1),
            "verifier_cap": 1,
            "verifier_reserve": 0,
        }
    if max_api_calls <= 20:
        reserve = 2
        return {
            "total": max_api_calls,
            "navigator_cap": max(4, int(max_api_calls * 0.30)),
            "suggester_cap": 3,
            "fixer_attempt_cap": max(4, int(max_api_calls * 0.45)),
            "verifier_cap": 2,
            "verifier_reserve": reserve,
        }
    reserve = max(3, min(5, max_api_calls // 25))
    return {
        "total": max_api_calls,
        "navigator_cap": max(8, min(20, int(max_api_calls * 0.12))),
        "suggester_cap": max(4, min(8, int(max_api_calls * 0.05))),
        "fixer_attempt_cap": max(16, min(70, int(max_api_calls * 0.35))),
        "verifier_cap": max(4, min(8, max(reserve + 2, int(max_api_calls * 0.05)))),
        "verifier_reserve": reserve,
    }


def _client_calls_made(client: Any) -> int:
    val = getattr(client, "stage_calls_made", None)
    if not isinstance(val, int) or isinstance(val, bool):
        val = getattr(client, "calls_made", None)
    return val if isinstance(val, int) and not isinstance(val, bool) else 0


def _client_remaining_calls(client: Any) -> int | None:
    val = getattr(client, "remaining_calls", None)
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _is_non_prod_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    return (
        norm.startswith(("tests/", "benches/", "examples/"))
        or "/tests/" in norm
        or "/benches/" in norm
        or "/examples/" in norm
    )


def _localization_signature(localization: dict[str, Any] | None) -> tuple[tuple[str, str], ...]:
    """Return a stable signature of localized production (path, symbol) pairs."""
    items: set[tuple[str, str]] = set()
    for ch in ((localization or {}).get("candidate_chains") or []):
        for node in (ch.get("nodes") or []):
            p = str(node.get("path") or "").replace("\\", "/").lstrip("./")
            if p and not _is_non_prod_path(p):
                items.add((p, str(node.get("symbol") or "").strip()))
    return tuple(sorted(items))


def _localization_impact_inputs(
    ckg: Any,
    chains: list[dict[str, Any]],
    target_files: set[str],
) -> tuple[dict[str, list[int]], bool]:
    """Derive localized line numbers and detect trait/macro targets in CKG."""
    lines_by_file: dict[str, list[int]] = {}
    symbols_by_file: dict[str, set[str]] = {}
    has_trait_or_macro = False
    for ch in chains:
        for node in ch.get("nodes", []):
            rel = str(node.get("path") or "").replace("\\", "/").lstrip("./")
            if not rel or rel not in target_files:
                continue
            explicit_line = node.get("line")
            if isinstance(explicit_line, int) and not isinstance(explicit_line, bool) and explicit_line > 0:
                lines_by_file.setdefault(rel, []).append(explicit_line)
            else:
                l_start = int(node.get("line_start") or 1)
                l_end = int(node.get("line_end") or l_start)
                if l_start > 1 or l_end > 1:
                    l_end = max(l_start, l_end)
                    sampled = list(range(l_start, min(l_end, l_start + 200) + 1, 5))
                    if l_end not in sampled:
                        sampled.append(l_end)
                    lines_by_file.setdefault(rel, []).extend(sampled)
            sym = str(node.get("symbol") or "").strip()
            if sym:
                symbols_by_file.setdefault(rel, set()).add(sym.split("::")[-1])

    if ckg is not None:
        for rel in target_files:
            if not rel.endswith(".rs"):
                continue
            try:
                parsed = ckg.get_parsed_file((ckg.root / rel).resolve())
            except Exception:
                parsed = None
            if parsed is None:
                continue
            wanted_syms = symbols_by_file.get(rel, set())
            file_lines = lines_by_file.get(rel, [])
            for item in getattr(parsed, "items", ()):
                if item.get("is_test"):
                    continue
                iname = str(item.get("name") or "")
                ikind = str(item.get("kind") or "")
                s_ln = int(item.get("line") or 0)
                e_ln = int(item.get("end_line") or s_ln)
                sym_hit = bool(iname and iname in wanted_syms)
                line_hit = bool(file_lines and any(s_ln <= ln <= e_ln for ln in file_lines))
                if sym_hit and not file_lines and s_ln > 0:
                    lines_by_file.setdefault(rel, []).append(s_ln)
                if (sym_hit or line_hit) and ikind in ("trait", "macro"):
                    has_trait_or_macro = True
    return {k: sorted(set(v)) for k, v in lines_by_file.items() if v}, has_trait_or_macro


def route_after_navigation(blackboard: dict[str, Any], state: Any) -> tuple[str, list[str]]:
    """AdaCoder-inspired adaptive gate: choose 'fast' vs 'planned' path."""
    bundle = blackboard.get("localization") or {}
    contract = blackboard.get("issue_contract") or {}
    signals = contract.get("signals") or {}
    chains = bundle.get("candidate_chains") or []
    reasons: list[str] = []

    distinct_files: set[str] = set()
    root_files: set[str] = set()
    for ch in chains:
        for node in ch.get("nodes", []):
            p = node.get("path")
            if not p or _is_non_prod_path(p):
                continue
            distinct_files.add(p)
            nrole = (node.get("role") or "").strip().lower()
            if nrole in ("root_candidate", "modify"):
                root_files.add(p)

    effective_files = root_files if root_files else distinct_files

    if bundle.get("needs_architecture_planning"):
        reasons.append("navigator requested architecture planning")
    if len(chains) > 1 and len(distinct_files) > 1:
        reasons.append(f"multiple candidate fault chains ({len(chains)})")
    if bundle.get("unresolved_chain_ids") and bundle.get("ambiguity_reason"):
        reasons.append("navigator could not distinguish root-cause chains")
    if len(effective_files) > 2:
        reasons.append(f"repair spans {len(effective_files)} candidate files")

    # Scope CKG impact checks to localized lines/symbols so unrelated items in a file do not force Planned Path.
    multi_target = len(effective_files) > 1 or len(chains) > 1
    ckg = getattr(state, "ckg", None)
    extra_consumers: list[str] = []
    localized_trait_or_macro = False
    if ckg is not None and effective_files:
        try:
            changed_lines, localized_trait_or_macro = _localization_impact_inputs(ckg, chains, effective_files)
            surface = _rust_impact.build_impact_surface(
                ckg,
                sorted(effective_files),
                changed_lines=changed_lines or None,
            )
            extra_consumers = [
                p for p in (surface.get("consumer_paths") or [])
                if p not in effective_files and not _is_non_prod_path(p)
            ]
            if extra_consumers:
                blackboard["ckg_impact_consumers"] = extra_consumers[:8]
                _preload_consumer_excerpts(blackboard, state, surface, effective_files)
        except Exception:
            pass

    ref_files = [
        p for p in (contract.get("referenced_files") or [])
        if not _is_non_prod_path(p)
    ]

    if multi_target and localized_trait_or_macro:
        reasons.append("localized target involves a Rust trait or macro")
    if multi_target and signals.get("mentions_trait_or_lifetime"):
        reasons.append("issue involves traits or lifetimes across multiple targets")
    if multi_target and signals.get("mentions_macro"):
        reasons.append("issue involves macros")

    if (multi_target or extra_consumers or len(ref_files) > 1) and signals.get("mentions_new_api"):
        reasons.append("issue requests a new public API")
    if (multi_target or len(ref_files) > 1) and signals.get("mentions_cli_or_additive_flag"):
        reasons.append("issue adds or modifies CLI/additive options")

    scope_probe_files = list(dict.fromkeys(
        list(effective_files)
        + list(distinct_files)
        + [str(k).split(":", 1)[0] for k in (blackboard.get("shared_read_excerpts") or {}).keys()]
    ))
    if ckg is not None and hasattr(ckg, "detect_scope_patterns") and scope_probe_files:
        try:
            scope_info = ckg.detect_scope_patterns(
                scope_probe_files,
                str(blackboard.get("issue_text") or ""),
                mentions_lifetime=bool(signals.get("mentions_trait_or_lifetime")),
                lifetime_cleanup_wording=bool(signals.get("mentions_lifetime_cleanup")),
            )
            if scope_info.get("cross_binary_shared_refactor"):
                reasons.append("cross-binary issue touches shared crate/sibling subcommands")
                blackboard["scope_audit_mode"] = "cross_binary"
                blackboard["horizontal_scope_text"] = ckg.summarize_horizontal_scope(
                    scope_probe_files,
                    mode="cross_binary",
                    sibling_bins=scope_info.get("sibling_bins") or (),
                )
            elif scope_info.get("crate_wide_lifetime_cleanup"):
                reasons.append("crate-wide lifetime/trait signature simplification")
                blackboard["scope_audit_mode"] = "lifetime"
                blackboard["horizontal_scope_text"] = ckg.summarize_horizontal_scope(
                    scope_probe_files,
                    mode="lifetime",
                )
        except Exception:
            pass

    # Record inter-procedural reduced test slice (T_R) on blackboard for smoke, Fixer, and Verifier.
    if ckg is not None and (effective_files or chains):
        try:
            dyn_obs = blackboard.get("dynamic_observations") or {}
            slice_files = list(dict.fromkeys(list(effective_files) + list(dyn_obs.get("files") or [])))
            slice_syms = list(dict.fromkeys(
                [str(n.get("symbol") or "") for ch in chains for n in (ch.get("nodes") or ()) if n.get("symbol")]
                + list(dyn_obs.get("symbols") or [])
                + list(contract.get("requested_symbols") or [])
            ))
            if slice_files or slice_syms:
                sel_tests = ckg.select_tests_for_slice(
                    slice_symbols=slice_syms,
                    slice_files=slice_files,
                    max_hops=2,
                    exclude_regression_tests=True,
                )
                blackboard["reduced_tests"] = {
                    "slice_symbols": (sel_tests.get("slice_symbols") or [])[:32],
                    "direct_count": len(sel_tests.get("direct_tests") or []),
                    "impact_count": len(sel_tests.get("impact_tests") or []),
                    "direct_tests": (sel_tests.get("direct_tests") or [])[:12],
                    "impact_tests": (sel_tests.get("impact_tests") or [])[:12],
                    "recommended_targets": (sel_tests.get("recommended_targets") or [])[:8],
                }
        except Exception:
            pass

    # Record downstream workspace dependents on blackboard for Fixer awareness without forcing Planned Path.
    if effective_files and getattr(state, "_find_downstream_workspace_packages", None):
        try:
            root = state.root.resolve()
            manifests = set()
            for rel_f in effective_files:
                cur = (root / rel_f).parent
                while cur != root.parent:
                    if (cur / "Cargo.toml").is_file():
                        manifests.add((cur / "Cargo.toml").resolve())
                        break
                    cur = cur.parent
            if manifests:
                deps = state._find_downstream_workspace_packages(list(manifests))
                if deps:
                    blackboard["downstream_dependents"] = deps
        except Exception:
            pass

    if reasons:
        return "planned", reasons
    return "fast", ["localized repair with at most two candidate files"]


def _build_snippet_context(
    root: Path,
    chains: list[dict[str, Any]],
    max_chars: int = 7500,
    *,
    blackboard: dict[str, Any] | None = None,
    ckg: Any = None,
) -> str:
    """Pre-load compact line-numbered Repair-Feasible Slices around candidate chain nodes."""
    text, stats = _rust_slicer.build_sliced_snippet_context(
        root,
        chains,
        blackboard=blackboard,
        ckg=ckg,
        max_chars=max_chars,
    )
    if isinstance(blackboard, dict) and stats:
        blackboard["slice_stats"] = stats
    return text


def _format_reduced_tests_block(blackboard: dict[str, Any] | None, *, limit: int = 3) -> str:
    """Format a 1-2 line Recommended Reduced Tests (T_R) summary for Fixer and Verifier."""
    if not isinstance(blackboard, dict):
        return ""
    rt = blackboard.get("reduced_tests") or {}
    recs = rt.get("recommended_targets") or []
    if not recs:
        return ""
    parts: list[str] = []
    for rec in recs[:limit]:
        m = rec.get("manifest_path") or "Cargo.toml"
        tgt = "lib=True" if rec.get("lib") else f"test_target='{rec.get('test_target', '')}'"
        tf = f", test_filter='{rec['test_filter']}'" if rec.get("test_filter") else ""
        parts.append(f"{m}: {tgt}{tf} ({rec.get('matched_count', 0)}/{rec.get('total_in_target', 0)})")
    header = f"Recommended Reduced Tests (T_R: direct={rt.get('direct_count', 0)}, impact={rt.get('impact_count', 0)}): "
    if len(parts) <= 2:
        return header + " | ".join(parts)
    return header + " | ".join(parts[:2]) + "\n  | " + " | ".join(parts[2:])


def _priority_paths_from_blackboard(blackboard: dict[str, Any] | None) -> set[str]:
    """Identify core issue-referenced, root_candidate, and CKG consumer paths to retain in shared memory."""
    if not isinstance(blackboard, dict):
        return set()
    priorities: set[str] = set()
    contract = blackboard.get("issue_contract") or {}
    for rf in contract.get("referenced_files") or []:
        if rf:
            priorities.add(str(rf).replace("\\", "/"))
    loc = blackboard.get("localization") or {}
    for ch in (loc.get("candidate_chains") or loc.get("ckg_suggested_chains") or []):
        for node in ch.get("nodes") or []:
            p = node.get("path")
            if p and (str(node.get("role") or "").strip().lower() in ("root_candidate", "modify") or not priorities):
                priorities.add(str(p).replace("\\", "/"))
    for cp in blackboard.get("ckg_impact_consumers") or []:
        if cp:
            priorities.add(str(cp).replace("\\", "/"))
    return priorities


def _preload_consumer_excerpts(
    blackboard: dict[str, Any],
    state: Any,
    surface: dict[str, Any],
    effective_files: set[str],
    *,
    limit: int = 3,
) -> None:
    """Pre-load compact numbered excerpts for top external CKG impact consumers into shared cache."""
    root_dir = getattr(state, "root", None)
    if root_dir is None or not surface:
        return
    root = Path(root_dir).resolve()
    reads = blackboard.setdefault("shared_read_excerpts", {})
    priority_paths = _priority_paths_from_blackboard(blackboard)
    loaded = 0
    seen_sites: set[tuple[str, int]] = set()
    for item in surface.get("consumers") or []:
        rel = str(item.get("path") or "").replace("\\", "/")
        if not rel or rel in effective_files or _is_non_prod_path(rel):
            continue
        ln = int(item.get("line") or 1)
        s_line = max(1, ln - 8)
        e_line = s_line + 30
        if (rel, s_line) in seen_sites:
            continue
        seen_sites.add((rel, s_line))
        fpath = (root / rel).resolve()
        if not fpath.is_file() or not fpath.is_relative_to(root):
            continue
        try:
            lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        e_line = min(len(lines), e_line)
        if s_line > e_line:
            continue
        excerpt = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s_line, e_line + 1))
        key = f"{rel}:{s_line}-{e_line}"
        _store_excerpt_with_priority(reads, key, excerpt, limit=14, priority_paths=priority_paths)
        loaded += 1
        if loaded >= limit:
            break


def _build_shared_context(
    root: Path,
    blackboard: dict[str, Any],
    chains: list[dict[str, Any]],
    max_chars: int = 12500,
    *,
    ckg: Any = None,
) -> str:
    """Combine sliced chain excerpts with CatCoder 1-hop Type Context, contracts & CKG notes."""
    parts: list[str] = []
    used = 0

    chain_ctx = _build_snippet_context(
        root,
        chains,
        max_chars=min(6500, int(max_chars * 0.65)),
        blackboard=blackboard,
        ckg=ckg,
    )
    if chain_ctx:
        parts.append(chain_ctx)
        used += len(chain_ctx)

    type_ctx_text = ""
    if ckg is not None and hasattr(ckg, "extract_type_context"):
        try:
            st = blackboard.get("slice_stats") or {}
            contract = blackboard.get("issue_contract") or {}
            dyn_obs = blackboard.get("dynamic_observations") or {}
            chain_syms = [
                str(n.get("symbol") or "")
                for ch in (chains or ())
                for n in (ch.get("nodes") or ())
                if n.get("symbol")
            ]
            seed_types = list(dict.fromkeys(
                list(st.get("active_types") or ())
                + list(contract.get("requested_symbols") or ())
                + list(dyn_obs.get("symbols") or ())
            ))
            seed_symbols = list(dict.fromkeys(
                chain_syms
                + list(st.get("active_symbols") or ())
                + list(contract.get("requested_symbols") or ())
            ))
            query_terms = list(dict.fromkeys(
                list(contract.get("requested_symbols") or ())
                + list(contract.get("new_api_candidates") or ())
                + list(dyn_obs.get("symbols") or ())
                + chain_syms
            ))
            type_budget = min(1800, max(700, max_chars // 5))
            tc = ckg.extract_type_context(
                seed_types,
                seed_symbols=seed_symbols,
                query_terms=query_terms,
                exclude_tests=True,
                max_types=5,
                max_methods_per_type=8,
                max_chars=type_budget,
                allow_1hop_neighbors=True,
            )
            type_ctx_text = str(tc.get("text") or "")
            if isinstance(blackboard, dict):
                st_mut = blackboard.setdefault("slice_stats", {})
                st_mut["type_context_types"] = len(tc.get("types") or ())
                st_mut["type_context_chars"] = len(type_ctx_text)
        except Exception:
            type_ctx_text = ""

    if type_ctx_text and used + len(type_ctx_text) <= max_chars:
        parts.append(type_ctx_text)
        used += len(type_ctx_text)

    ckg_notes = blackboard.get("shared_ckg_notes") or {}
    reserve_for_ckg = min(1500, max_chars // 4) if ckg_notes else 0

    shared_reads = blackboard.get("shared_read_excerpts") or {}
    priority_paths = _priority_paths_from_blackboard(blackboard)
    chain_paths = {
        str(n.get("path") or "").replace("\\", "/")
        for ch in (chains or ())
        for n in (ch.get("nodes") or ())
        if n.get("path")
    }
    consumer_exempt = {
        str(p).replace("\\", "/")
        for p in (blackboard.get("ckg_impact_consumers") or ())
        if p and str(p).replace("\\", "/") not in chain_paths
    }
    ordered_reads = sorted(
        shared_reads.items(),
        key=lambda kv: (0 if kv[0].split(":", 1)[0].replace("\\", "/") in priority_paths else 1),
    )
    for key, text_val in ordered_reads:
        if not text_val:
            continue
        if text_val[:80] in chain_ctx:
            continue
        ex_sliced = _rust_slicer.slice_shared_read_excerpt(
            key,
            text_val,
            blackboard=blackboard,
            chains=chains,
            exempt_paths=consumer_exempt,
            max_display_lines=56,
        )
        display_text = ex_sliced["text"]
        if ex_sliced.get("sliced") and isinstance(blackboard, dict):
            st = blackboard.setdefault("slice_stats", {})
            st["shared_sliced_excerpts"] = int(st.get("shared_sliced_excerpts", 0)) + 1
            st["omitted_lines"] = int(st.get("omitted_lines", 0)) + int(ex_sliced.get("omitted_lines", 0))
        slice_tag = " [SLICED]" if ex_sliced.get("sliced") else ""
        block = f"--- Cached Read ({key}){slice_tag} ---\n{display_text}"
        if used + len(block) > max_chars - reserve_for_ckg:
            continue
        parts.append(block)
        used += len(block)

    for tgt, note_val in ckg_notes.items():
        if not note_val:
            continue
        block = f"--- CKG Neighborhood ({tgt}) ---\n{note_val}"
        if used + len(block) > max_chars:
            continue
        parts.append(block)
        used += len(block)

    return "\n\n".join(parts)


def _compact_handoff_text(value: Any, limit: int = 320) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


def build_handoff_card(
    issue_contract: dict[str, Any],
    blackboard: dict[str, Any],
    *,
    det_qa: dict[str, Any] | None = None,
    qa_feedback: str = "",
    failure_route: str = "",
    active_unit: dict[str, Any] | None = None,
) -> str:
    """Build a compact five-line Fixer handoff from structured state.

    Scopes edits/constraints to the active repair unit when present so large plans
    never lose downstream contract obligations via fixed-index truncation.
    """
    loc = blackboard.get("localization") or {}
    plan = blackboard.get("repair_plan") or {}
    chains = loc.get("candidate_chains") or loc.get("ckg_suggested_chains") or []
    root_paths = []
    for chain in chains[:3]:
        for node in (chain.get("nodes") or [])[:3]:
            path = node.get("path")
            if path and path not in root_paths:
                root_paths.append(path)

    unit_ledger = blackboard.get("repair_units") or {}
    verified_units = [
        u.get("unit_id") for u in (unit_ledger.get("units") or [])
        if u.get("status") == "verified" and u.get("unit_id")
    ]
    all_edits = plan.get("ordered_edits") or []
    unit_work = (active_unit or {}).get("work") or []
    if unit_work:
        selected_edits = unit_work[:10]
        extra_edits = max(0, len(all_edits) - len(selected_edits))
    else:
        priority_set = _priority_paths_from_blackboard(blackboard) | set(root_paths)
        prioritized = sorted(
            all_edits,
            key=lambda e: (0 if str(e.get("file") or "").replace("\\", "/") in priority_set else 1),
        )
        selected_edits = prioritized[:8]
        extra_edits = max(0, len(all_edits) - len(selected_edits))

    edits = [
        _compact_handoff_text({
            "file": edit.get("file"),
            "symbol": edit.get("symbol"),
            "action": edit.get("action"),
            "description": edit.get("description"),
        }, 260)
        for edit in selected_edits
    ]
    if extra_edits:
        edits.append(f"(+{extra_edits} more plan edit(s) in other units)")

    api_items: list[str] = []
    for item in (
        list(issue_contract.get("requested_symbols") or [])
        + list(issue_contract.get("new_api_candidates") or [])
        + list(plan.get("api_checklist") or [])
    ):
        s = str(item).strip()
        if s and s not in api_items:
            api_items.append(s)
    contract = ", ".join(api_items) or "no named API"
    expected = _compact_handoff_text(issue_contract.get("expected_result_excerpt"), 260) or "follow the issue's stated behavior"

    unit_paths = set((active_unit or {}).get("paths") or [])
    raw_invariants = list(plan.get("rust_invariants") or [])
    for hint in issue_contract.get("companion_api_hints") or []:
        if hint not in raw_invariants:
            raw_invariants.append(hint)
    raw_forbidden = list(plan.get("forbidden_edits") or [])
    if unit_paths:
        raw_invariants.sort(key=lambda x: (0 if any(p in str(x) for p in unit_paths) else 1))
        raw_forbidden.sort(key=lambda x: (0 if any(p in str(x) for p in unit_paths) else 1))
    invariants = "; ".join(_compact_handoff_text(x, 180) for x in raw_invariants[:6]) or "preserve unrelated behavior"
    forbidden = "; ".join(_compact_handoff_text(x, 160) for x in raw_forbidden[:6]) or "none recorded"

    qa = _compact_handoff_text(qa_feedback, 420) or "none"
    if plan.get("_qa_conflicts"):
        qa += f"; plan_conflicts_superseded_by_qa={_compact_handoff_text(plan['_qa_conflicts'], 220)}"
    if det_qa:
        qa = _compact_handoff_text(
            f"deterministic_ok={det_qa.get('ok')}; missing={det_qa.get('missing_contract_apis') or []}; "
            f"doctest_shifts={(det_qa.get('hygiene') or {}).get('doctest_shifts') or []}; feedback={qa}",
            520,
        )
    unit_tag = ""
    if active_unit and active_unit.get("unit_id"):
        unit_tag = f" unit={active_unit['unit_id']}"
        if active_unit.get("expected_outcome"):
            unit_tag += f" (expect={_compact_handoff_text(active_unit['expected_outcome'], 140)})"
    if verified_units:
        unit_tag += f" verified_units={verified_units}"

    consumer_paths = [
        str(p) for p in (blackboard.get("ckg_impact_consumers") or [])
        if p and p not in root_paths
    ][:4]
    consumer_seg = f"; consumers={', '.join(consumer_paths)}" if consumer_paths else ""

    return "\n".join([
        f"1. Contract: APIs={contract}; expected={expected}",
        f"2. Root: paths={', '.join(root_paths[:6]) or 'relocalize from issue'}{consumer_seg}; summary={_compact_handoff_text(loc.get('summary'), 260)}",
        f"3. Plan: chain={plan.get('selected_chain_id') or 'direct'}{unit_tag}; edits={' | '.join(edits) or 'minimal root-cause edit'}",
        f"4. Constraints: invariants={_compact_handoff_text(invariants, 520)}; forbidden={_compact_handoff_text(forbidden, 420)}",
        f"5. QA/route: {qa}; failure_route={failure_route or 'normal'}",
    ])


def _classify_failure_route(reason: str, stuck_status: dict[str, Any] | None = None) -> str:
    """Classify a failed repair for targeted Navigator or Architect routing."""
    text = (reason or "") + " " + json.dumps(stuck_status or {}, ensure_ascii=False)
    low = text.lower()
    if "read-only exploration stalled" in low:
        return "architect"
    localization_signals = (
        "wrong file", "wrong module", "wrong symbol", "unrelated file", "out of scope",
        "localization", "mislocalized", "relocalize", "re-localize", "candidate chain", "no relevant source",
    )
    trait_signals = (
        "trait", "lifetime", "borrow", "type mismatch", "bound", "associated type",
        "method takes", "expected .* argument", "compiler error",
    )
    if any(signal in low for signal in localization_signals):
        return "navigator"
    if any(signal in low for signal in trait_signals):
        return "architect"
    return "architect"


def _resolve_escalation_target(ctx: SimpleNamespace, raw_route: str) -> tuple[str, str]:
    """Map classified failure route to target role while preventing no-op relocalization loops."""
    if raw_route == "navigator":
        reloc_cnt = int(ctx.blackboard.get("relocalize_count") or 0)
        if reloc_cnt >= 2 or (reloc_cnt >= 1 and ctx.blackboard.get("last_relocalize_unchanged")):
            return "architect", "suggester"
        return "navigator", "navigator"
    return raw_route, "suggester"


def _store_excerpt_with_priority(
    store: dict[str, str], key: str, value: str, *, limit: int, priority_paths: set[str],
) -> None:
    if len(store) >= limit and key not in store:
        evict = next(
            (rk for rk in store if rk.split(":", 1)[0].replace("\\", "/") not in priority_paths),
            next(iter(store)),
        )
        store.pop(evict, None)
    store[key] = value


def _merge_activity_into_blackboard(blackboard: dict[str, Any], activity: dict[str, Any]) -> None:
    reads = blackboard.setdefault("shared_read_excerpts", {})
    priority_paths = _priority_paths_from_blackboard(blackboard)
    for k, v in (activity.get("read_excerpts") or {}).items():
        _store_excerpt_with_priority(reads, k, v, limit=14, priority_paths=priority_paths)
    ckg = blackboard.setdefault("shared_ckg_notes", {})
    for k, v in (activity.get("ckg_notes") or {}).items():
        if len(ckg) >= 8 and k not in ckg:
            ckg.pop(next(iter(ckg)), None)
        ckg[k] = v
    if activity.get("visible_nodes"):
        blackboard["locate_visible_nodes"] = list(activity["visible_nodes"])[:12]
    if activity.get("context_nodes"):
        blackboard["locate_context_nodes"] = list(activity["context_nodes"])[:12]
    if activity.get("pruned_nodes"):
        existing_pruned = blackboard.setdefault("locate_pruned_nodes", [])
        for pn in activity["pruned_nodes"]:
            if pn and pn not in existing_pruned:
                existing_pruned.append(pn)


def _norm_locate_node(raw: str) -> str:
    return str(raw or "").strip().replace("\\", "/")


def _record_read_range(
    activity: dict[str, Any],
    path: str,
    start_line: Any,
    end_line: Any,
    revision: Any,
    seq: int,
) -> None:
    """Remember the line range a read covered so later contained ranges can be skipped."""
    norm_path = _norm_locate_node(path)
    if not norm_path:
        return
    try:
        start = int(start_line) if start_line is not None else 1
    except (TypeError, ValueError):
        start = 1
    try:
        end = int(end_line) if end_line is not None else None
    except (TypeError, ValueError):
        end = None
    ranges = activity.setdefault("_session_read_ranges", [])
    ranges.append((norm_path, start, end, revision, seq))


def _find_covering_read(
    ranges: Any,
    path: str,
    start_line: Any,
    end_line: Any,
    revision: Any,
) -> tuple[int, Any, Any, int] | None:
    """Return the most recent read whose range covers the requested one, if any.

    A prior read of ``[1, 189]`` covers a later request for ``[34, 164]``, so the
    second read only repeats content the model already has.
    """
    if not isinstance(ranges, list) or not ranges:
        return None
    norm_path = _norm_locate_node(path)
    if not norm_path:
        return None
    try:
        req_start = int(start_line) if start_line is not None else 1
    except (TypeError, ValueError):
        req_start = 1
    try:
        req_end = int(end_line) if end_line is not None else None
    except (TypeError, ValueError):
        req_end = None

    best: tuple[int, Any, Any, int] | None = None
    for entry in ranges:
        if not (isinstance(entry, tuple) and len(entry) == 5):
            continue
        p_path, p_start, p_end, p_rev, p_seq = entry
        if p_path != norm_path:
            continue
        if p_rev != revision:
            continue
        # An unbounded prior read covers everything.
        if p_end is None:
            if best is None or p_seq > best[3]:
                best = (p_start, p_end, p_rev, p_seq)
            continue
        if req_end is None:
            # Unbounded request is not fully covered by a bounded prior read.
            continue
        if p_start <= req_start and p_end >= req_end:
            if best is None or p_seq > best[3]:
                best = (p_start, p_end, p_rev, p_seq)
    return best


def _add_unique_capped(dst: list[str], val: str, *, cap: int = 12, exclude: set[str] | None = None) -> None:
    clean = _norm_locate_node(val)
    if not clean or (exclude and clean in exclude):
        return
    if clean not in dst:
        dst.append(clean)
        if len(dst) > cap:
            del dst[cap:]


def _apply_nav_discard(activity: dict[str, Any], blackboard: dict[str, Any] | None, raw_discard: str) -> None:
    """Explicit backtracking hook: prune discarded node/path from frontier and shared cache."""
    clean = _norm_locate_node(raw_discard)
    if not clean:
        return
    pruned = activity.setdefault("pruned_nodes", [])
    _add_unique_capped(pruned, clean, cap=24)
    if isinstance(blackboard, dict):
        falsified = blackboard.setdefault("locate_falsified_nodes", [])
        _add_unique_capped(falsified, clean, cap=24)
    vis = activity.get("visible_nodes")
    if isinstance(vis, list):
        activity["visible_nodes"] = [v for v in vis if clean not in v]
    ctx_nodes = activity.get("context_nodes")
    if isinstance(ctx_nodes, list):
        activity["context_nodes"] = [
            cn for cn in ctx_nodes
            if clean not in (str(cn.get("target") or ""), str(cn.get("path") or ""), str(cn.get("symbol") or ""))
        ]
    for store_key in ("read_excerpts", "ckg_notes"):
        store = activity.get(store_key)
        if isinstance(store, dict):
            for k in [k for k in store if k == clean or k.startswith(clean + ":") or clean in k]:
                store.pop(k, None)
    if isinstance(blackboard, dict):
        for store_key in ("shared_read_excerpts", "shared_ckg_notes"):
            store = blackboard.get(store_key)
            if isinstance(store, dict):
                for k in [k for k in store if k == clean or k.startswith(clean + ":") or clean in k]:
                    store.pop(k, None)


def _score_nav_observation(
    tool_name: str,
    path: str,
    target: str,
    out_text: str,
    parsed_json: dict[str, Any] | None,
    state: Any,
    activity: dict[str, Any],
    blackboard: dict[str, Any] | None,
) -> tuple[float, list[str]]:
    """CoSIL-style Soft Pruner score for Navigator reads/graph inspections."""
    score = 0.0
    reasons: list[str] = []
    norm_path = _norm_locate_node(path)
    norm_target = _norm_locate_node(target)
    if norm_path and _is_non_prod_path(norm_path):
        return -1.0, ["non_prod_path"]

    bb = blackboard if isinstance(blackboard, dict) else {}
    contract = bb.get("issue_contract") or {}
    dyn_obs = _rust_slicer.extract_dynamic_observations(state) if state is not None else (bb.get("dynamic_observations") or {})
    if isinstance(blackboard, dict) and dyn_obs.get("frames"):
        blackboard["dynamic_observations"] = dyn_obs

    dyn_files = {_norm_locate_node(f) for f in (dyn_obs.get("files") or ())}
    dyn_syms = {str(s).split("::")[-1].removeprefix("r#") for s in (dyn_obs.get("symbols") or ()) if s}
    ref_files = {_norm_locate_node(f) for f in (contract.get("referenced_files") or ())}
    contract_syms = {
        str(s).split("::")[-1].removeprefix("r#")
        for s in (
            list(contract.get("requested_symbols") or ())
            + list(contract.get("symbol_hints") or ())
            + list(contract.get("new_api_candidates") or ())
        )
        if str(s).strip()
    }
    sym_base = norm_target.split(":")[-1].split("::")[-1].removeprefix("r#")
    falsified = {_norm_locate_node(x) for x in (bb.get("locate_falsified_nodes") or ())}

    if (norm_path and norm_path in dyn_files) or (sym_base and sym_base in dyn_syms):
        score += 0.60
        reasons.append("dynamic_hit")
    if (norm_path and any(rf in norm_path or norm_path.endswith(rf) for rf in ref_files if rf)) or (
        sym_base and sym_base in contract_syms
    ):
        score += 0.45
        reasons.append("contract_hit")
    elif contract_syms and any(re.search(rf"\b{re.escape(cs)}\b", out_text[:1800]) for cs in list(contract_syms)[:6] if len(cs) >= 3):
        score += 0.30
        reasons.append("contract_text_overlap")

    visible_set = {_norm_locate_node(v) for v in (activity.get("visible_nodes") or ())}
    if norm_target in visible_set or norm_path in visible_set or any(norm_target and (norm_target in v or v in norm_target) for v in visible_set):
        score += 0.35
        reasons.append("frontier_hit")

    if tool_name == "inspect_rust_neighborhood" and isinstance(parsed_json, dict):
        if parsed_json.get("slice_text") or parsed_json.get("structure_tree"):
            score += 0.25
            reasons.append("ckg_structured")

    stopwords = getattr(getattr(_rust_slicer, "_rust_ckg", None), "_GENERIC_SLICE_STOPWORDS", frozenset())
    if sym_base and sym_base in stopwords and sym_base not in dyn_syms and sym_base not in contract_syms:
        score -= 0.35
        reasons.append("generic_stopword")
    if (norm_path and norm_path in falsified) or (norm_target and norm_target in falsified):
        score -= 0.50
        reasons.append("falsified_node")

    return round(score, 3), reasons


def _update_nav_frontier(
    activity: dict[str, Any],
    blackboard: dict[str, Any] | None,
    state: Any,
    tool_name: str,
    path: str,
    target: str,
    out_text: str,
    cache_hit: bool,
) -> tuple[bool, str]:
    """Update CoSIL visible_nodes / context_nodes / pruned_nodes and return (keep_in_shared, hint_suffix)."""
    if cache_hit or not isinstance(out_text, str) or out_text.startswith("Error") or '"error"' in out_text[:60]:
        return False, ""

    parsed_json: dict[str, Any] | None = None
    if tool_name == "inspect_rust_neighborhood" and out_text.lstrip().startswith("{"):
        try:
            obj = json.loads(out_text)
            if isinstance(obj, dict):
                parsed_json = obj
        except Exception:
            parsed_json = None

    score, reasons = _score_nav_observation(tool_name, path, target, out_text, parsed_json, state, activity, blackboard)
    norm_key = _norm_locate_node(target or path)
    visited = activity.setdefault("visited_nodes", [])
    pruned = activity.setdefault("pruned_nodes", [])
    visible = activity.setdefault("visible_nodes", [])
    ctx_nodes = activity.setdefault("context_nodes", [])

    if norm_key and norm_key not in visited:
        visited.append(norm_key)
    visible[:] = [v for v in visible if v != norm_key and v not in pruned]

    # Warm-up allowance: allow initial 2 non-penalized production reads before frontier populates.
    warm_keep = (len(ctx_nodes) < 2 and score >= 0.0 and "non_prod_path" not in reasons and "generic_stopword" not in reasons)
    keep_shared = (score >= 0.25) or warm_keep

    if not keep_shared:
        if norm_key:
            _add_unique_capped(pruned, norm_key, cap=24)
        if tool_name == "inspect_rust_neighborhood" and visible and "[Soft Pruner:" not in out_text:
            top_v = ", ".join(visible[:4])
            return False, (
                f"\n[Soft Pruner (score={score}): excluded from downstream shared cache; "
                f"refocus on visible_nodes: {top_v} or pass discard_node=\"{norm_key}\"]"
            )
        return False, ""

    resolved_path = _norm_locate_node(path)
    resolved_sym = _norm_locate_node(target)
    if isinstance(parsed_json, dict):
        defs = parsed_json.get("definitions") or parsed_json.get("items") or []
        if defs and isinstance(defs[0], dict):
            resolved_path = resolved_path or _norm_locate_node(str(defs[0].get("path") or ""))
            resolved_sym = str(defs[0].get("name") or resolved_sym)
    entry = {"target": norm_key, "path": resolved_path, "symbol": resolved_sym, "score": score}
    if not any(c.get("target") == norm_key for c in ctx_nodes):
        ctx_nodes.append(entry)
        ctx_nodes.sort(key=lambda c: -float(c.get("score") or 0.0))
        if len(ctx_nodes) > 12:
            del ctx_nodes[12:]

    if tool_name != "inspect_rust_neighborhood" or not isinstance(parsed_json, dict):
        return True, ""

    bb_falsified = {_norm_locate_node(x) for x in ((blackboard or {}).get("locate_falsified_nodes") or ())}
    excluded = set(visited) | set(pruned) | bb_falsified
    stopwords = getattr(getattr(_rust_slicer, "_rust_ckg", None), "_GENERIC_SLICE_STOPWORDS", frozenset())

    for cl in parsed_json.get("callers") or ():
        cname = str(cl.get("caller") or "").strip()
        cpath = _norm_locate_node(str(cl.get("path") or ""))
        if cname and cname not in stopwords and cpath and not _is_non_prod_path(cpath):
            _add_unique_capped(visible, f"{cpath}:{cname}", cap=10, exclude=excluded)
    for ce in parsed_json.get("callees") or ():
        d_at = [str(x) for x in (ce.get("defined_at") or ()) if not _is_non_prod_path(str(x).split(":", 1)[0])]
        cname = str(ce.get("name") or "").split("::")[-1].strip()
        if d_at:
            _add_unique_capped(visible, d_at[0], cap=10, exclude=excluded)
        elif cname and cname not in stopwords:
            _add_unique_capped(visible, cname, cap=10, exclude=excluded)
    for ti in parsed_json.get("trait_impls") or ():
        tpath = _norm_locate_node(str(ti.get("path") or ""))
        ftype = str(ti.get("for_type") or "").strip()
        if tpath and ftype and not _is_non_prod_path(tpath):
            _add_unique_capped(visible, f"{tpath}:{ftype}", cap=10, exclude=excluded)

    ckg = getattr(state, "ckg", None) if state is not None else None
    defs_for_enum = parsed_json.get("definitions") or parsed_json.get("items") or []
    if ckg is not None and defs_for_enum and isinstance(defs_for_enum[0], dict):
        d0 = defs_for_enum[0]
        if d0.get("kind") in ("enum", "fn") and d0.get("path"):
            try:
                match_hits = _rust_impact._enum_match_consumers(
                    ckg,
                    [{"path": d0["path"], "symbols": [d0]}],
                    exclude_paths=set(),
                    limit=4,
                )
                for mh in match_hits:
                    mpath = _norm_locate_node(str(mh.get("path") or ""))
                    mfn = str(mh.get("caller") or "").strip()
                    if mpath and not _is_non_prod_path(mpath):
                        _add_unique_capped(visible, f"{mpath}:{mfn or mh.get('line', 1)}", cap=10, exclude=excluded)
            except Exception:
                pass

    if visible and "[Graph Frontier (visible_nodes):" not in out_text:
        return True, f"\n[Graph Frontier (visible_nodes): {', '.join(visible[:5])}]"
    return True, ""


def _validate_and_align_chains(
    chains_dict: list[dict[str, Any]],
    state: Any,
    blackboard: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically align submitted ChainNodes with CKG definitions/spans and filter test roots."""
    ckg = getattr(state, "ckg", None) if state is not None else None
    all_files = None
    if ckg is not None and hasattr(ckg, "_all_parsed"):
        try:
            all_files = ckg._all_parsed(exclude_tests=True)
        except Exception:
            all_files = None

    def _find_unique_symbol_item(sym_base: str) -> dict[str, Any] | None:
        if not all_files or not sym_base:
            return None
        matches: list[dict[str, Any]] = []
        for pf in all_files:
            for it in pf.items:
                if not it.get("is_test") and str(it.get("name") or "").removeprefix("r#") == sym_base:
                    matches.append(it)
        if len(matches) == 1:
            return matches[0]
        ctx_paths = {str(cn.get("path") or "") for cn in ((blackboard or {}).get("locate_context_nodes") or ())}
        ctx_matches = [m for m in matches if m.get("path") in ctx_paths]
        if len(ctx_matches) == 1:
            return ctx_matches[0]
        return None

    aligned: list[dict[str, Any]] = []
    for ch in chains_dict or ():
        if not isinstance(ch, dict):
            continue
        new_nodes: list[dict[str, Any]] = []
        nodes = ch.get("nodes") or []
        has_prod_node = any(not _is_non_prod_path(str(n.get("path") or "")) for n in nodes if isinstance(n, dict))
        for raw_n in nodes:
            if not isinstance(raw_n, dict):
                continue
            n = dict(raw_n)
            p = _norm_locate_node(str(n.get("path") or ""))
            n["path"] = p
            if has_prod_node and _is_non_prod_path(p):
                if n.get("role") == "root_candidate":
                    n["role"] = "entry_or_symptom"
                continue
            if _is_non_prod_path(p) and n.get("role") == "root_candidate":
                n["role"] = "entry_or_symptom"

            if ckg is not None and p:
                sym = str(n.get("symbol") or "").strip()
                sym_base = sym.split("::")[-1].removeprefix("r#") if sym else ""
                sym_owner = sym.split("::")[-2] if "::" in sym else ""
                ln = int(n.get("line_start") or 1)
                pf = ckg.get_parsed_file((ckg.root / p).resolve())
                if pf is not None:
                    cands = [
                        it for it in pf.items
                        if not it.get("is_test")
                        and sym_base
                        and str(it.get("name") or "").removeprefix("r#") == sym_base
                        and (not sym_owner or sym_owner in (it.get("enclosing") or ""))
                    ]
                    if cands:
                        best = min(cands, key=lambda it: (0 if it.get("has_body") else 1, abs(int(it.get("line") or 0) - ln)))
                    else:
                        encl = [it for it in pf.items if not it.get("is_test") and int(it.get("line") or 0) <= ln <= int(it.get("end_line") or it.get("line") or 0)]
                        best = min(encl, key=lambda it: int(it.get("end_line") or 0) - int(it.get("line") or 0)) if encl else None
                    if best is not None:
                        n["line_start"] = int(best.get("line") or ln)
                        n["line_end"] = int(best.get("end_line") or n["line_start"])
                        if n.get("vis") in ("", "unknown", None):
                            n["vis"] = str(best.get("vis") or "unknown")
                        if not sym:
                            n["symbol"] = str(best.get("name") or "")
                elif sym_base:
                    uniq = _find_unique_symbol_item(sym_base)
                    if uniq is not None:
                        n["path"] = str(uniq.get("path") or p)
                        n["line_start"] = int(uniq.get("line") or 1)
                        n["line_end"] = int(uniq.get("end_line") or n["line_start"])
                        if n.get("vis") in ("", "unknown", None):
                            n["vis"] = str(uniq.get("vis") or "unknown")
            new_nodes.append(n)
        ch_copy = dict(ch)
        ch_copy["nodes"] = new_nodes
        aligned.append(ch_copy)
    return aligned


def _record_falsified_chains(blackboard: dict[str, Any] | None) -> None:
    if not isinstance(blackboard, dict):
        return
    falsified = blackboard.setdefault("locate_falsified_nodes", [])
    loc = blackboard.get("localization") or {}
    for ch in loc.get("candidate_chains") or ():
        for n in ch.get("nodes") or ():
            if not isinstance(n, dict):
                continue
            p = _norm_locate_node(str(n.get("path") or ""))
            s = str(n.get("symbol") or "").strip()
            if n.get("role") == "root_candidate" or s:
                if p and s:
                    _add_unique_capped(falsified, f"{p}:{s}", cap=24)
                elif p:
                    _add_unique_capped(falsified, p, cap=24)


def _extract_last_ai_text(messages: list[Any] | None, *, max_chars: int = 800) -> str:
    for m in reversed(messages or ()):
        role_type = getattr(m, "type", "") if not isinstance(m, dict) else m.get("role", "")
        if role_type in ("ai", "assistant"):
            content = getattr(m, "content", "") if not isinstance(m, dict) else m.get("content", "")
            if isinstance(content, list):
                content = " ".join(str(x.get("text") or "") for x in content if isinstance(x, dict))
            txt = str(content or "").strip()
            if txt:
                return txt[:max_chars]
    return ""


def _build_nav_wrapup_context(
    issue: str,
    issue_contract: dict[str, Any],
    state: Any,
    activity: dict[str, Any],
    blackboard: dict[str, Any],
    base_msgs: list[Any],
    wrap_msg: str,
) -> list[dict[str, str]]:
    """CoSIL clean short-context wrap-up input (replaces bloated full conversation compression)."""
    dyn_obs = _rust_slicer.extract_dynamic_observations(state) if state is not None else (blackboard.get("dynamic_observations") or {})
    repro_status = "reproduced" if (state is not None and getattr(state, "reproduced", lambda: False)()) else "not_reproduced"
    ctx_lines = [
        f"- {cn.get('path')}:{cn.get('symbol')} (score={cn.get('score')})"
        for cn in (activity.get("context_nodes") or blackboard.get("locate_context_nodes") or ())[:10]
    ]
    vis_nodes = list((activity.get("visible_nodes") or blackboard.get("locate_visible_nodes") or ())[:6])
    falsified = list((blackboard.get("locate_falsified_nodes") or ())[:8])
    last_ai = _extract_last_ai_text(base_msgs, max_chars=750)
    parts = [
        f"Issue Summary:\n{issue[:950]}",
        f"Issue Contract:\n{json.dumps(issue_contract, ensure_ascii=False)[:900]}",
        f"Dynamic Reproduction ({repro_status}): failed_tests={dyn_obs.get('failed_tests', [])[:4]}, frames={dyn_obs.get('frames', [])[:4]}",
    ]
    if ctx_lines:
        parts.append("Verified Graph Context Nodes:\n" + "\n".join(ctx_lines))
    if vis_nodes:
        parts.append(f"Unexplored Visible Frontier: {', '.join(vis_nodes)}")
    if falsified:
        parts.append(f"Falsified / Discarded Nodes (exclude from root_candidate): {', '.join(falsified)}")
    if last_ai:
        parts.append(f"Last Navigator Reasoning:\n{last_ai}")
    parts.append(wrap_msg)
    return [{"role": "user", "content": "\n\n".join(parts)}]


def _run_nav_reflective_alignment(
    ctx: SimpleNamespace,
    nav_handoff: list[Any],
    nav_holder: dict[str, Any],
    nav_payload: dict[str, Any],
    *,
    nav_auto_synthesized: bool,
    nav_outcome: str,
) -> dict[str, Any]:
    """Optional single-step CoSIL Reflective Alignment pass on clean short context."""
    chains = nav_payload.get("candidate_chains") or []
    rem = _client_remaining_calls(ctx.client)
    distinct_paths = {n.get("path") for ch in chains for n in (ch.get("nodes") or ()) if isinstance(n, dict) and n.get("path")}
    should_align = (
        len(chains) >= 2
        and (
            nav_auto_synthesized
            or nav_outcome != "completed"
            or (
                not nav_payload.get("needs_architecture_planning")
                and not nav_payload.get("unresolved_chain_ids")
                and len(distinct_paths) >= 2
            )
        )
        and (rem is None or rem >= max((ctx.budgets.get("verifier_reserve") or 3) + 8, 12))
    )
    if not should_align or not nav_handoff:
        return nav_payload

    nav_holder["done"] = False
    nav_holder["payload"] = None
    align_prompt = (
        "Reflective Localization Alignment (final single step):\n"
        "Review the candidate chains below against the Verified Graph Context Nodes and Dynamic Reproduction observations.\n"
        "- Prune bystander chains if one chain is clearly backed by direct code/backtrace evidence (set needs_architecture_planning=False if single-file root is clear).\n"
        "- If two chains remain genuinely indistinguishable, keep both in candidate_chains, set unresolved_chain_ids, and explain why.\n"
        "- Ensure every root_candidate ChainNode cites concrete evidence and accurate CKG path/symbol/spans.\n\n"
        f"Candidate Chains to Align:\n{json.dumps(chains, ensure_ascii=False)[:1800]}\n\n"
        "Call submit_localization_bundle(...) now."
    )
    align_msgs = _build_nav_wrapup_context(
        ctx.issue, ctx.issue_contract, ctx.state, ctx.nav_activity, ctx.blackboard,
        nav_holder.get("history") or [], align_prompt,
    )
    align_start = _client_calls_made(ctx.client)
    align_llm = _make_guarded_llm(
        ctx.chat_model_factory, ctx.model, ctx.api_key, ctx.base_url, ctx.client, ctx.compress_fn,
        "navigator_align", align_start, 1, ctx.budgets["verifier_reserve"],
    )
    align_agent = ctx.create_agent_fn(model=align_llm, tools=nav_handoff, system_prompt=ctx.prompts_mod.NAVIGATOR_PROMPT)
    import sys
    config: dict[str, Any] = {"recursion_limit": sys.maxsize}
    if ctx.trace:
        cb = ctx.role_callback_cls(ctx.trace, role="navigator_align", attempt=1) if ctx.role_callback_cls else ctx.trace
        config["callbacks"] = [cb]
    try:
        align_agent.invoke({"messages": align_msgs}, config=config)
    except (_StageBudgetReached, _StageReserveReached):
        pass
    except RuntimeError as exc:
        if "Model API call limit reached" not in str(exc):
            raise
    aligned_payload = nav_holder.get("payload")
    if isinstance(aligned_payload, dict) and aligned_payload.get("candidate_chains"):
        if ctx.trace:
            ctx.trace.record(
                "nav_reflective_alignment",
                before_chains=len(chains),
                after_chains=len(aligned_payload["candidate_chains"]),
            )
        return aligned_payload
    return nav_payload


def _invalidate_cached_path(blackboard: dict[str, Any], activity: dict[str, Any], rel_path: str) -> None:
    for store in (blackboard.get("shared_read_excerpts"), activity.get("read_excerpts")):
        if not isinstance(store, dict):
            continue
        for k in [k for k in store if k == rel_path or k.startswith(rel_path + ":")]:
            store.pop(k, None)


_MILESTONE_KEYS = (
    "m1_reproduced",
    "m2_compiled",
    "m3_regression_green",
    "m4_smoke_passed",
    "m5_qa_approved",
)


def _compute_milestone_state(
    state: Any,
    *,
    det_qa: dict[str, Any] | None = None,
    ver_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute deterministic MultiAgentBench milestone flags and monotonic progress score."""
    selected = _extract_selected_source_paths(state) if hasattr(state, "changed_paths") else []
    stuck = state.stuck_status() if hasattr(state, "stuck_status") else {}
    check_errs = stuck.get("last_check_errors") or []
    failed_tests = (stuck.get("last_test_failure") or {}).get("failed_tests") or []
    repro_clean = bool(state.reproduced_cleanly()) if hasattr(state, "reproduced_cleanly") else False
    repro_any = bool(state.reproduced()) if hasattr(state, "reproduced") else False
    m1 = repro_clean or (repro_any and not getattr(state, "require_reproduction", True))
    if det_qa is not None:
        m2 = bool(selected) and det_qa.get("post_strip_status") != "failed" and not check_errs
    else:
        m2 = bool(selected) and not check_errs
    m3 = bool(state.verified()) if hasattr(state, "verified") else False
    smoke_passed = sum(
        1 for item in ((det_qa or {}).get("existing_test_smoke") or [])
        if isinstance(item, dict) and item.get("status") == "passed"
    )
    m4 = bool(det_qa and det_qa.get("ok") and smoke_passed > 0)
    m5 = bool(ver_payload and str(ver_payload.get("decision") or "").upper() == "APPROVE")
    flags = {
        "m1_reproduced": m1,
        "m2_compiled": m2,
        "m3_regression_green": m3,
        "m4_smoke_passed": m4,
        "m5_qa_approved": m5,
    }
    achieved = sum(1 for k in _MILESTONE_KEYS if flags[k])
    score = (
        int(m1),
        int(m2),
        int(m3),
        int(m4),
        int(m5),
        smoke_passed,
        -len(check_errs),
        -len(failed_tests),
    )
    return {
        "flags": flags,
        "achieved": achieved,
        "total": len(_MILESTONE_KEYS),
        "progress_score": list(score),
    }


def _update_milestones_and_kpi(
    ctx: SimpleNamespace,
    role: str,
    *,
    det_qa: dict[str, Any] | None = None,
    ver_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Update milestone states and attribute newly achieved milestones to `role`."""
    cur = _compute_milestone_state(ctx.state, det_qa=det_qa, ver_payload=ver_payload)
    prev = ctx.blackboard.get("milestones") or {k: False for k in _MILESTONE_KEYS}
    credits = ctx.blackboard.setdefault("milestone_credits", {})
    newly_achieved = [k for k in _MILESTONE_KEYS if cur["flags"][k] and not prev.get(k)]
    if newly_achieved:
        credits[role] = int(credits.get(role, 0)) + len(newly_achieved)
        ctx.blackboard.setdefault("milestone_history", []).append({
            "role": role,
            "newly_achieved": newly_achieved,
            "achieved_total": cur["achieved"],
        })
    # Monotonic milestone latching for reproduction/compile/smoke history when progressing
    merged = {k: bool(prev.get(k) or cur["flags"][k]) if k == "m1_reproduced" else cur["flags"][k] for k in _MILESTONE_KEYS}
    ctx.blackboard["milestones"] = merged
    cur["flags"] = merged
    cur["achieved"] = sum(1 for k in _MILESTONE_KEYS if merged[k])
    return cur


def _should_prune_suggester_replan(ctx: SimpleNamespace, *, max_replans: int | None = None) -> tuple[bool, str]:
    """Prune redundant -> suggester edges when prior replans exceeded cap or produced zero milestone progress."""
    replan_count = int(ctx.blackboard.get("replan_count") or 0)
    if replan_count < 1:
        return False, ""
    if ctx.candidate_policy and ctx.candidate_policy.data.get("pending"):
        return False, ""
    lock_rep = ctx.state.locked_regression_report() if hasattr(ctx.state, "locked_regression_report") else {}
    if lock_rep.get("violations") and lock_rep.get("locked"):
        return False, ""
    if max_replans is not None and replan_count >= max_replans:
        return True, f"Max architect replan count ({replan_count}) reached; pruning redundant architect loop"
    last_score = ctx.blackboard.get("last_replan_score")
    if not last_score:
        return False, ""
    cur_score = _compute_milestone_state(ctx.state)["progress_score"]
    if tuple(cur_score) <= tuple(last_score):
        zero_runs = int(ctx.blackboard.get("zero_progress_replans") or 0) + 1
        ctx.blackboard["zero_progress_replans"] = zero_runs
        has_prod_edits = bool(_extract_selected_source_paths(ctx.state)) if hasattr(ctx.state, "changed_paths") else True
        threshold = 1 if has_prod_edits else 2
        if zero_runs >= threshold:
            return True, f"Zero milestone progress after {replan_count} replan(s); pruning redundant architect loop"
    else:
        ctx.blackboard["zero_progress_replans"] = 0
    return False, ""


def _append_cognitive_entry(
    ctx: SimpleNamespace,
    *,
    source: str,
    actual: str,
    expected: str = "",
    falsified: str = "",
) -> None:
    """Append an Expected vs Actual reflection record for Cognitive Evolving Planning."""
    ledger = ctx.blackboard.setdefault("cognitive_ledger", [])
    changed = [p.as_posix() for p in _extract_selected_source_paths(ctx.state)] if hasattr(ctx.state, "changed_paths") else []
    exp_text = expected or str(ctx.blackboard.get("last_plan_expectation") or "resolve root cause and pass regression/existing tests")
    entry = {
        "step": len(ledger) + 1,
        "source": source,
        "changed_files": changed[:6],
        "expected": _compact_handoff_text(exp_text, 160),
        "actual": _compact_handoff_text(actual, 220),
        "falsified": _compact_handoff_text(falsified, 160),
    }
    ledger.append(entry)
    if len(ledger) > 6:
        del ledger[:-6]


def _format_cognitive_ledger(blackboard: dict[str, Any], max_entries: int = 5) -> str:
    ledger = blackboard.get("cognitive_ledger") or []
    if not ledger:
        return ""
    lines = ["Cognitive Evolving Ledger (Expected -> Actual -> Falsified; do NOT repeat falsified attempts):"]
    for item in ledger[-max_entries:]:
        files = ",".join(item.get("changed_files") or []) or "none"
        fal = f" | falsified={item['falsified']}" if item.get("falsified") else ""
        lines.append(
            f"- #{item.get('step')} [{item.get('source')}] files=[{files}] "
            f"expected={item.get('expected')} | actual={item.get('actual')}{fal}"
        )
    return "\n".join(lines)


def _reconcile_plan_with_qa_rejection(blackboard: dict[str, Any], ver_payload: dict[str, Any] | None) -> None:
    """Annotate active RepairPlan with QA rejections so handoff card does not conflict with QA feedback."""
    plan = blackboard.get("repair_plan")
    if not isinstance(plan, dict) or not ver_payload:
        return
    if str(ver_payload.get("plan_consistency") or "").lower() == "conflict":
        plan["_qa_conflicts"] = list(ver_payload.get("plan_conflicts") or [])[:5]
    reqs = list(ver_payload.get("missing_requirements") or []) + list(ver_payload.get("objections") or [])
    if reqs:
        plan["_qa_required_fixes"] = [str(r)[:180] for r in reqs[:6]]


def _refresh_sibling_contracts(ctx: SimpleNamespace) -> str:
    """Probe sibling trait impls and existing test expectations for requested/localized symbols."""
    ckg = getattr(ctx.state, "ckg", None)
    if ckg is None:
        return ""
    loc = ctx.blackboard.get("localization") or {}
    chains = loc.get("candidate_chains") or loc.get("ckg_suggested_chains") or []
    symbols: list[str] = list(ctx.issue_contract.get("requested_symbols") or []) + list(ctx.issue_contract.get("new_api_candidates") or [])
    for ch in chains[:3]:
        for node in (ch.get("nodes") or [])[:4]:
            sym = node.get("symbol")
            if sym and sym not in symbols:
                symbols.append(sym)
    try:
        contracts = _rust_impact.collect_sibling_contracts(ckg, symbols[:10])
        text = _rust_impact.format_sibling_contracts(contracts, max_chars=1200)
    except Exception:
        contracts, text = {"sibling_impls": [], "test_contracts": []}, ""
    ctx.blackboard["sibling_contracts"] = contracts
    ctx.blackboard["sibling_contracts_text"] = text
    return text


def _emit_coordination_metrics(ctx: SimpleNamespace) -> None:
    """Emit MultiAgentBench-aligned coordination KPI, duplicate work, and efficiency metrics."""
    if not ctx.trace:
        return
    milestones = _compute_milestone_state(
        ctx.state,
        ver_payload=((ctx.blackboard.get("qa_history") or [])[-1] if ctx.blackboard.get("qa_history") else None),
    )
    merged = ctx.blackboard.get("milestones") or milestones["flags"]
    achieved = sum(1 for k in _MILESTONE_KEYS if merged.get(k))
    total_m = len(_MILESTONE_KEYS)
    credits = dict(ctx.blackboard.get("milestone_credits") or {})
    roles = ("navigator", "suggester", "fixer", "verifier")
    role_kpi = {r: round(int(credits.get(r, 0)) / total_m, 4) for r in roles}
    overall_kpi = round(sum(role_kpi.values()) / len(roles), 4)
    coord_stats = ctx.blackboard.get("coord_stats") or {}
    downstream_reads = int(coord_stats.get("downstream_reads") or 0)
    duplicate_reads = int(coord_stats.get("duplicate_reads") or 0)
    dup_rate = round(duplicate_reads / downstream_reads, 4) if downstream_reads > 0 else 0.0
    total_trans = int(coord_stats.get("total_transitions") or 0)
    zero_delta_handoffs = int(coord_stats.get("zero_delta_handoffs") or 0)
    t_metrics = ctx.trace.metrics() if hasattr(ctx.trace, "metrics") else {}
    api_calls = int(t_metrics.get("api_calls") or _client_calls_made(ctx.client) or 0)
    total_tokens = int(t_metrics.get("total_tokens") or 0)
    eff_per_call = round(achieved / max(1, api_calls), 4)
    eff_per_100k = round((achieved * 100_000) / total_tokens, 4) if total_tokens > 0 else None
    ctx.trace.record(
        "coordination_metrics",
        milestones=merged,
        milestones_achieved=achieved,
        milestones_total=total_m,
        role_kpi=role_kpi,
        overall_kpi=overall_kpi,
        downstream_reads=downstream_reads,
        duplicate_reads=duplicate_reads,
        duplicate_work_rate=dup_rate,
        total_transitions=total_trans,
        zero_delta_handoffs=zero_delta_handoffs,
        replan_count=int(ctx.blackboard.get("replan_count") or 0),
        pruned_replans=int(ctx.blackboard.get("pruned_replans") or 0),
        coordination_efficiency_per_call=eff_per_call,
        coordination_efficiency_per_100k_tokens=eff_per_100k,
    )


def _prune_unreproduced_regression_targets(state: Any, trace: Any = None) -> list[str]:
    """Remove orphaned/broken standalone regression test files if another clean Red target exists."""
    targets = state.get_regression_targets()
    if len(targets) <= 1:
        return []
    repro_keys = [
        k for k in targets
        if state._is_target_reproduced(k) and (state._reproduced_regressions.get(k) or {}).get("clean_red")
    ]
    dead_keys = [k for k in targets if k not in repro_keys]
    if not repro_keys or not dead_keys:
        return []

    pruned: list[str] = []
    root = state.root.resolve()
    with state._lock:
        for key in dead_keys:
            tinfo = targets.get(key, {})
            if tinfo.get("is_in_module"):
                continue
            rel_path = tinfo.get("path")
            if rel_path is None:
                continue
            fpath = root / rel_path
            try:
                if fpath.is_file() and state.originals.get(rel_path) is None:
                    fpath.unlink()
            except OSError:
                continue
            state.originals.pop(rel_path, None)
            state.regression_tests.discard(rel_path)
            state._reproduced_regressions.pop(key, None)
            state._passed_regressions.discard(key)
            state._passed_regression_configs.pop(key, None)
            state._regression_test_names.pop(key, None)
            state._reproduction_notes.pop(key, None)
            pruned.append(rel_path.as_posix())

    if pruned and trace:
        trace.record("pruned_dead_regression_targets", targets=pruned)
    return pruned


def _extract_selected_source_paths(state: Any) -> list[Path]:
    return [
        p for p in state.changed_paths()
        if (p not in state.regression_tests or p in state.in_module_regressions)
    ]


def _relaxed_source_patch(state: Any, selected: list[Path] | None = None) -> str:
    """Return the current source diff even when optional verification gates failed."""
    selected = selected or _extract_selected_source_paths(state)
    if not selected:
        return ""
    try:
        patch = state.diff_hygiene_report(selected).get("patch", "")
    except Exception:
        patch = ""
    if not patch:
        try:
            patch = state.build_patch(selected)
        except Exception:
            return ""
    if patch:
        state.patch = patch
    return patch


def _check_missing_contract_apis(issue_contract: dict[str, Any], patch_text: str, state: Any) -> list[str]:
    """Check if requested new APIs are missing or lack public visibility/crate exports."""
    base_candidates = list(issue_contract.get("new_api_candidates") or [])
    if not base_candidates or not patch_text:
        return []
    signals = issue_contract.get("signals") or {}
    candidates = list(base_candidates)
    if signals.get("mentions_new_api"):
        for req in issue_contract.get("requested_symbols") or ():
            parts = [p for p in str(req).split("::") if p]
            if len(parts) == 2 and parts[0][:1].isupper() and parts[1] in base_candidates and req not in candidates:
                candidates.append(req)
    non_comment_added = "\n".join(
        line[1:] for line in patch_text.splitlines()
        if line.startswith("+") and not line.startswith("+++") and not line[1:].lstrip().startswith("//")
    )
    in_trait_impl = bool(re.search(r"(?m)^\s*impl\b[^;\n]*\bfor\b", non_comment_added))

    def _is_public_ckg_def(item: dict[str, Any]) -> bool:
        if item.get("vis") == "pub" or item.get("public_paths"):
            return True
        enc = str(item.get("enclosing") or "")
        return "impl " in enc and " for " in enc

    ckg = getattr(state, "ckg", None)
    missing: list[str] = []
    for sym in candidates:
        base = sym.split("::")[-1].strip()
        if not base:
            continue
        defs: list[dict[str, Any]] = []
        if ckg is not None:
            try:
                try:
                    nb = ckg.query_neighborhood(sym, exclude_tests=True, _allow_semantic_subprocess=False)
                except TypeError:
                    nb = ckg.query_neighborhood(sym, exclude_tests=True)
                defs = list(nb.get("definitions") or [])
            except Exception:
                defs = []
        if defs and any(_is_public_ckg_def(d) for d in defs):
            continue
        if defs:
            has_pub_reexport = bool(re.search(rf"(?m)\bpub\s+use\b[^;\n]*\b{re.escape(base)}\b|\bpub\s+{re.escape(base)}\s*:", non_comment_added))
            if not has_pub_reexport:
                missing.append(f"{sym} (private/unexported)")
            continue
        if not re.search(rf"\b{re.escape(base)}\b", non_comment_added):
            missing.append(sym)
            continue
        priv_decl = re.search(
            rf"(?m)^[ \t]*(?:async\s+|unsafe\s+|const\s+)?(?:fn|struct|enum|trait|type)\s+{re.escape(base)}\b",
            non_comment_added,
        )
        has_pub_decl = re.search(
            rf"(?m)\bpub(?:\s*\([^)]*\))?\s+(?:(?:async|unsafe|const)\s+)?(?:fn|struct|enum|trait|type)\s+{re.escape(base)}\b|\bpub\s+use\b[^;\n]*\b{re.escape(base)}\b",
            non_comment_added,
        )
        if priv_decl and not has_pub_decl and not in_trait_impl:
            missing.append(f"{sym} (private/unexported)")
    return missing


def _detect_added_inline_tests(patch_text: str) -> list[str]:
    """Flag #[cfg(test)], #[test], or new test functions added directly into non-test src/ files."""
    if not patch_text:
        return []
    findings: list[str] = []
    cur_file = ""
    in_mod_tests_hunk = False
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:].strip()
            in_mod_tests_hunk = False
            continue
        if line.startswith("@@ "):
            in_mod_tests_hunk = bool(re.search(r"\bmod\s+(?:tests?|[a-z0-9_]*_tests)\b", line))
            continue
        if not cur_file.endswith(".rs") or "/tests/" in cur_file or cur_file.startswith("tests/"):
            continue
        if cur_file.endswith("_test.rs") or cur_file.endswith("tests.rs"):
            continue
        if line.startswith("+") and not line.startswith("+++"):
            body = line[1:].strip()
            if (
                body.startswith("#[cfg(test)]")
                or re.match(r"^#\[(?:[\w:]+::)?test(?:\s*\(.*\))?\]$", body)
                or (in_mod_tests_hunk and re.match(r"^(?:async\s+)?fn\s+test_[A-Za-z0-9_]+\s*\(", body))
            ):
                tag = f"{cur_file}: {body}"
                if tag not in findings:
                    findings.append(tag)
    return findings[:6]


def _detect_modified_inline_tests(patch_text: str, state: Any = None) -> list[str]:
    """Flag hunks in production src/ files that edit pre-existing inline #[cfg(test)] / mod tests functions."""
    if not patch_text:
        return []
    findings: list[str] = []
    cur_file = ""
    in_mod_tests_hunk = False
    hunk_touched: list[tuple[str, int]] = []
    hunk_old_line = 0
    hunk_has_delete = False
    hunk_mentions_test_fn = False
    ranges_cache: dict[str, list[tuple[int, int]]] = {}

    def _in_orig_test_range(fpath: str, touched: list[tuple[str, int]]) -> bool:
        if state is None or not touched:
            return False
        if fpath not in ranges_cache:
            orig_raw = getattr(state, "originals", {}).get(Path(fpath))
            if orig_raw and orig_raw[0] is not None:
                ranges_cache[fpath] = _inline_test_line_ranges(orig_raw[0].decode("utf-8", errors="replace"))
            else:
                ranges_cache[fpath] = []
        return _touched_line_hits_inline_tests(tuple(touched), ranges_cache[fpath])

    def _flush():
        if cur_file and cur_file.endswith(".rs") and not _is_non_prod_path(cur_file):
            if not (cur_file.endswith("_test.rs") or cur_file.endswith("tests.rs")):
                if hunk_has_delete and (in_mod_tests_hunk or hunk_mentions_test_fn
                                       or _in_orig_test_range(cur_file, hunk_touched)):
                    tag = f"{cur_file}: modified existing inline test hunk"
                    if tag not in findings:
                        findings.append(tag)

    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            _flush()
            cur_file = line[6:].strip()
            in_mod_tests_hunk = False
            hunk_touched = []
            hunk_old_line = 0
            hunk_has_delete = False
            hunk_mentions_test_fn = False
            continue
        if line.startswith("@@ "):
            _flush()
            in_mod_tests_hunk = bool(re.search(r"\bmod\s+(?:tests?|[a-z0-9_]*_tests)\b", line))
            m = re.match(r"^@@ -(\d+)(?:,(\d+))?", line)
            hunk_old_line = int(m.group(1)) if m else 0
            hunk_touched = []
            hunk_has_delete = False
            hunk_mentions_test_fn = False
            continue
        if line.startswith("-") and not line.startswith("---"):
            hunk_has_delete = True
            hunk_touched.append(("line", hunk_old_line))
            hunk_old_line += 1
            body = line[1:].strip()
            if "#[test]" in body or re.search(r"\bfn\s+test_[A-Za-z0-9_]+\b", body):
                hunk_mentions_test_fn = True
        elif line.startswith("+") and not line.startswith("+++"):
            gap = hunk_old_line - 1
            if ("gap", gap) not in hunk_touched:
                hunk_touched.append(("gap", gap))
        elif line.startswith(" "):
            hunk_old_line += 1
    _flush()
    return findings[:6]


def _patch_file_changes(patch_text: str) -> dict[str, dict[str, Any]]:
    """Parse changed lines from a unified diff without interpreting code tokens."""
    changes: dict[str, dict[str, Any]] = {}
    old_path = ""
    current = ""
    for line in (patch_text or "").splitlines():
        if line.startswith("--- "):
            old_path = line[4:].split("\t", 1)[0].strip()
            continue
        if line.startswith("+++ "):
            new_path = line[4:].split("\t", 1)[0].strip()
            raw = new_path if new_path != "/dev/null" else old_path
            if raw.startswith("a/") or raw.startswith("b/"):
                raw = raw[2:]
            current = raw
            changes.setdefault(current, {"added": [], "removed": [], "new": old_path == "/dev/null"})
            if current and new_path == "/dev/null":
                changes[current]["deleted"] = True
            continue
        if not current or line.startswith(("@@ ", "diff ", "index ", "new file ", "deleted file ", "old mode ", "new mode ", "Binary files")):
            if line.startswith("Binary files") and current:
                changes[current]["binary"] = True
            continue
        if line.startswith("+") and not line.startswith("+++"):
            changes[current]["added"].append(line[1:])
        elif line.startswith("-") and not line.startswith("---"):
            changes[current]["removed"].append(line[1:])
    return changes


def _patch_hunks(patch_text: str):
    """Yield (path, old_start, old_count, has_added, has_removed, touched) for each hunk.

    `touched` holds the OLD-file positions the hunk actually changes, as a tuple of
    ("line", n) for removed lines and ("gap", n) for insertion gaps (n = the old line
    the new content is inserted after). Context lines are excluded.

    Inline-test overlap checks must use this: a hunk whose context merely abuts a
    `#[cfg(test)]` block is not an edit to that block.
    """
    current = ""
    old_path = ""
    hunk: tuple[str, int, int, bool, bool, tuple[tuple[str, int], ...]] | None = None
    old_line = 0

    def flush():
        nonlocal hunk
        if hunk is not None:
            yield hunk
        hunk = None

    for line in (patch_text or "").splitlines():
        if line.startswith("--- "):
            old_path = line[4:].split("\t", 1)[0].strip()
            continue
        if line.startswith("+++ "):
            for item in flush():
                yield item
            new_path = line[4:].split("\t", 1)[0].strip()
            raw = new_path if new_path != "/dev/null" else old_path
            if raw.startswith("a/") or raw.startswith("b/"):
                raw = raw[2:]
            current = raw
            continue
        if line.startswith("@@ "):
            for item in flush():
                yield item
            match = re.match(r"^@@ -(\d+)(?:,(\d+))? \+", line)
            if match:
                old_line = int(match.group(1))
                hunk = (current, old_line, int(match.group(2) or "1"), False, False, ())
            continue
        if hunk is None:
            continue
        path, start, count, has_added, has_removed, touched = hunk
        if line.startswith("+") and not line.startswith("+++"):
            has_added = True
            gap = old_line - 1
            if ("gap", gap) not in touched:
                touched = touched + (("gap", gap),)
        elif line.startswith("-") and not line.startswith("---"):
            has_removed = True
            touched = touched + (("line", old_line),)
            old_line += 1
        elif line.startswith(" "):
            old_line += 1
        hunk = (path, start, count, has_added, has_removed, touched)
    for item in flush():
        yield item


def _is_documentation_path(path: str) -> bool:
    name = Path(path).name.lower()
    return name.startswith(("readme", "changelog", "history", "news", "contributing")) or name in {
        "license", "copying", "notice",
    } or Path(path).suffix.lower() in {".md", ".markdown", ".rst", ".txt"}


def _is_benchmark_test_path(path: str) -> bool:
    normalized = path.replace("\\", "/").lower()
    name = Path(normalized).name
    return (
        normalized.startswith("tests/")
        or "/tests/" in normalized
        or name == "tests.rs"
        or name.endswith("_test.rs")
        or name.endswith((".snap", ".snap.new"))
        or "/snapshots/" in normalized
    )


def _rust_line_is_non_substantive(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    return stripped.startswith(("//", "/*", "*", "*/", "#[doc", "#![doc", "#[cfg(test)]", "#[test]"))


def _issue_allows_test_or_doc_changes(issue_contract: dict[str, Any] | None) -> tuple[bool, bool]:
    signals = (issue_contract or {}).get("signals") or {}
    return bool(signals.get("mentions_test_change")), bool(signals.get("mentions_documentation"))


def _detect_non_substantive_patch(
    patch_text: str,
    selected: list[Path] | None = None,
    issue_contract: dict[str, Any] | None = None,
) -> list[str]:
    """Reject only docs-only or comment-only Rust diffs; preserve real non-Rust production edits."""
    changes = _patch_file_changes(patch_text)
    if not changes:
        return ["empty diff"]
    _, docs_allowed = _issue_allows_test_or_doc_changes(issue_contract)
    if docs_allowed:
        return []
    rust_paths: list[str] = []
    rust_substantive: list[str] = []
    other_substantive: list[str] = []
    documentation: list[str] = []
    for path, data in changes.items():
        if _is_documentation_path(path):
            documentation.append(path)
            continue
        if path.lower().endswith(".rs"):
            rust_paths.append(path)
            changed_lines = list(data.get("added") or []) + list(data.get("removed") or [])
            if data.get("binary") or any(not _rust_line_is_non_substantive(line) for line in changed_lines):
                rust_substantive.append(path)
        else:
            # Cargo manifests, templates, shell scripts, and other non-doc files are production edits.
            other_substantive.append(path)
    if rust_substantive or other_substantive:
        return []
    if rust_paths:
        return ["Rust changes contain only comments/blank lines: " + ", ".join(rust_paths[:6])]
    if documentation:
        return ["Documentation-only changes: " + ", ".join(documentation[:6])]
    return ["No substantive production-code changes detected"]


def _documentation_only_patch(state: Any, issue_contract: dict[str, Any]) -> bool:
    if not (issue_contract.get("signals") or {}).get("requests_documentation_change"):
        return False
    selected = _extract_selected_source_paths(state)
    if not selected:
        return False
    changes = _patch_file_changes(state.build_patch(selected))
    if not changes:
        return False
    for path, data in changes.items():
        if data.get("binary"):
            return False
        if _is_documentation_path(path):
            continue
        if not path.lower().endswith(".rs"):
            return False
        changed_lines = list(data.get("added") or []) + list(data.get("removed") or [])
        if not changed_lines or any(not _rust_line_is_non_substantive(line) for line in changed_lines):
            return False
    return True


def _unreproduced_qa_allowed(state: Any, reason: str, *, check_original: bool = False) -> bool:
    if len(reason.strip()) < 20:
        return False
    targets = set(state.get_regression_targets().keys())
    if not targets or not targets <= state._passed_regressions:
        return False
    missing_red = [
        key for key in targets
        if not (state._is_target_reproduced(key)
                and (state._reproduced_regressions.get(key) or {}).get("clean_red"))
    ]
    if not missing_red:
        return False
    for key in missing_red:
        if check_original:
            state._reproduction_notes.pop(key, None)
            try:
                state.verify_pre_fix_reproduction([key])
            except ValueError:
                pass
        if state._reproduction_notes.get(key) != "passed on unpatched original code":
            return False
    return True


def _detect_benchmark_test_conflicts(
    patch_text: str,
    state: Any,
    issue_contract: dict[str, Any] | None = None,
) -> list[str]:
    """Find pre-existing test/snapshot edits that can collide with SWE-bench test_patch."""
    allows_tests, _ = _issue_allows_test_or_doc_changes(issue_contract)
    if allows_tests or not patch_text:
        return []
    findings: list[str] = []
    changes = _patch_file_changes(patch_text)
    regression_tests = set(getattr(state, "regression_tests", set()))
    in_module = set(getattr(state, "in_module_regressions", {}))
    originals = getattr(state, "originals", {})
    for path, data in changes.items():
        rel = Path(path)
        if rel in regression_tests and rel not in in_module:
            continue
        if _is_benchmark_test_path(path):
            findings.append(f"{path}: existing test/snapshot file modified")
    for path, start, count, has_added, has_removed, touched in _patch_hunks(patch_text):
        if not path.lower().endswith(".rs") or _is_non_prod_path(path) or _is_benchmark_test_path(path):
            continue
        original = originals.get(Path(path))
        if not original or original[0] is None or not (has_added or has_removed):
            continue
        ranges = _inline_test_line_ranges(original[0].decode("utf-8", errors="replace"))
        if not touched:
            continue
        if _touched_line_hits_inline_tests(touched, ranges):
            findings.append(f"{path}: hunk overlaps a pre-existing inline #[cfg(test)]/mod tests region")
    return list(dict.fromkeys(findings))[:8]


def _classify_smoke_failure(item: dict[str, Any]) -> str:
    if item.get("_from_existing_failure_log"):
        return "unknown"
    declared = str(item.get("classification") or "").strip().lower()
    if declared in {"environment", "code"}:
        return declared
    details = json.dumps(item, ensure_ascii=False).lower()
    if any(token in details for token in (
        "network", "download", "proxy", "connection refused", "could not resolve",
        "failed to select a version", "requires rustc", "no such file or directory",
    )):
        return "environment"
    if any(token in details for token in (
        "error[e", "could not compile", "unresolved import", "mismatched types",
        "expected ", "found ", "no method named", "this function takes", "trait bound",
    )):
        return "code"
    if str(item.get("status", "")).lower() in {"timeout", "error", "no_tests"}:
        return "unknown"
    # A raw `_existing_test_failures` entry has only failure names and no paired
    # baseline; keep it inconclusive rather than attributing a pre-existing
    # failure to the current patch.  Structured smoke results include execution
    # counts (or compile diagnostics) and can be classified as code failures.
    if item.get("tests_executed", 0) or item.get("executed", 0) or item.get("compile_errors"):
        return "code"
    if any(token in details for token in ("test result: failed", "assertion failed", "panicked at", "test failed")):
        return "code"
    return "unknown"


def _smoke_gate_report(state: Any, smoke_results: list[dict[str, Any]] | None = None) -> dict[str, list[str]]:
    """Block confirmed compilation regressions and report other smoke failures."""
    items = [
        {**dict(item), "_from_existing_failure_log": True}
        for item in (getattr(state, "_existing_test_failures", []) or [])
    ]
    if smoke_results:
        items.extend(smoke_results)
    cached = getattr(state, "_existing_test_smoke_cache", None)
    if not smoke_results and cached and len(cached) > 1:
        items.extend(cached[1] or [])
    warnings: list[str] = []
    blocking: list[str] = []
    seen: set[str] = set()
    current_revision = getattr(state, "_revision", None)
    for item in items:
        status = str(item.get("status") or "failed").lower()
        if status not in {"failed", "timeout", "error", "environment_error"}:
            continue
        observed = item.get("observed_revision")
        if observed is not None and current_revision is not None and observed != current_revision:
            continue
        classification = _classify_smoke_failure(item)
        baseline = str(item.get("baseline_status") or "").lower()
        target = item.get("target") or item.get("test_target") or "existing-test-smoke"
        raw_detail = str(item.get("details") or item.get("failure_details") or "")
        detail_lines = [ln for ln in raw_detail.splitlines() if not ln.lstrip().startswith("stored new snapshot ")]
        detail = ("\n".join(detail_lines) if detail_lines else raw_detail).strip().replace("\n", " ")[:420]
        key = f"{target}:{status}:{detail}"
        if key in seen:
            continue
        seen.add(key)
        message = f"{target} status={status} classification={classification} observed_revision={observed}"
        if detail:
            message += f": {detail}"
        new_failures = item.get("new_failed_tests") or []
        if baseline == "failed" and new_failures:
            message += "; newly failing tests: " + ", ".join(new_failures[:10])
        elif classification == "code" and baseline in {"", "unknown", "none"}:
            message += " (no confirmed passing baseline)"
        baseline_label = str(item.get("baseline_label") or "")
        if baseline_label:
            message += f" [{baseline_label}]"
        compile_failure = bool(item.get("compile_errors")) or bool(re.search(
            r"error\[E\d+\]|could not compile", str(item.get("details") or ""), re.IGNORECASE
        ))
        if status == "failed" and classification == "code" and (
            baseline == "passed" or (baseline == "failed" and new_failures)
        ):
            prefix = "New compilation failure: " if compile_failure else "New existing-test regression: "
            blocking.append(prefix + message)
        else:
            warnings.append("Smoke check: " + message)
    return {"blocking": blocking, "warnings": warnings}


def _submission_gate_report(
    state: Any,
    issue_contract: dict[str, Any] | None,
    patch_text: str,
    selected: list[Path],
    smoke_results: list[dict[str, Any]] | None = None,
) -> dict[str, list[str]]:
    findings = _detect_non_substantive_patch(patch_text, selected, issue_contract)
    findings.extend(_detect_benchmark_test_conflicts(patch_text, state, issue_contract))
    if smoke_results is None and callable(getattr(state, "run_existing_test_smoke", None)):
        try:
            smoke_results = state.run_existing_test_smoke(selected)
        except Exception as exc:
            smoke_results = [{
                "target": "existing-test-smoke", "status": "error", "classification": "unknown",
                "observed_revision": getattr(state, "_revision", None), "details": str(exc),
            }]
    smoke = _smoke_gate_report(state, smoke_results)
    return {
        "blocking": list(dict.fromkeys(findings + smoke["blocking"])),
        "warnings": list(dict.fromkeys(smoke["warnings"])),
    }


def _plan_conflict_explanation_has_issue_basis(explanation: str, issue_contract: dict[str, Any] | None) -> bool:
    text = str(explanation or "").strip()
    if len(text) < 20:
        return False
    low = text.lower()
    contract = issue_contract or {}
    symbols = [str(item).lower() for item in (contract.get("requested_symbols") or []) if len(str(item)) >= 3]
    context_words = ("issue", "contract", "requirement", "expected", "behavior", "requested", "spec", "bug", "fix", "panic")
    evidence_words = ("test", "verification", "caller", "public api", "regression", "compile", "runtime", "cargo", "probe", "diff", "check", "assert", "pass", "fail", "symbol", "impl")
    has_context = any(token in low for token in context_words)
    has_evidence_or_symbol = any(token in low for token in evidence_words) or any(token in low for token in symbols)
    return has_context and has_evidence_or_symbol


def _prune_invalid_regression_targets(state: Any, trace: Any = None) -> list[str]:
    """Remove un-runnable standalone regression files (e.g. virtual-workspace root tests/) that never compile/run."""
    targets = state.get_regression_targets()
    if not targets:
        return []
    root = state.root.resolve()
    pruned: list[str] = []
    with state._lock:
        for key, tinfo in list(targets.items()):
            if tinfo.get("is_in_module"):
                continue
            rel_path = tinfo.get("path")
            if rel_path is None:
                continue
            manifest_abs = root / key[0]
            note = (state._reproduction_notes.get(key) or "").lower()
            is_virtual_ws = False
            if manifest_abs.is_file() and not (manifest_abs.parent / "src").is_dir():
                try:
                    mc = manifest_abs.read_text(encoding="utf-8", errors="replace")
                    if re.search(r"(?m)^\[workspace\]", mc) and not re.search(r"(?m)^\[package\]", mc):
                        is_virtual_ws = True
                except OSError:
                    pass
            if is_virtual_ws or "no test target named" in note:
                fpath = root / rel_path
                try:
                    if fpath.is_file() and state.originals.get(rel_path) is None:
                        fpath.unlink()
                except OSError:
                    continue
                state.originals.pop(rel_path, None)
                state.regression_tests.discard(rel_path)
                state._reproduced_regressions.pop(key, None)
                state._passed_regressions.discard(key)
                state._passed_regression_configs.pop(key, None)
                state._regression_test_names.pop(key, None)
                state._reproduction_notes.pop(key, None)
                pruned.append(rel_path.as_posix())
        remaining_targets = set(state.get_regression_targets().keys())
        if remaining_targets and remaining_targets <= state._passed_regressions:
            repro_ok = (not state.require_reproduction) or all(state._is_target_reproduced(t) for t in remaining_targets)
            if repro_ok:
                state._verified_revision = state._revision
    if pruned and trace:
        trace.record("pruned_invalid_regression_targets", targets=pruned)
    return pruned


def _synthesize_ordered_edits_from_chains(chains: list[dict[str, Any]], max_steps: int = 4) -> list[dict[str, str]]:
    edits: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ch in chains or []:
        hyp = (ch.get("hypothesis") or "").strip()[:180]
        for node in ch.get("nodes", []):
            p = (node.get("path") or "").strip()
            if not p or _is_non_prod_path(p):
                continue
            sym = (node.get("symbol") or "").strip()
            key = (p, sym)
            if key in seen:
                continue
            seen.add(key)
            l_start = node.get("line_start") or 1
            l_end = node.get("line_end") or l_start
            edits.append({
                "file": p,
                "symbol": sym,
                "line_range": f"{l_start}-{l_end}",
                "action": "modify",
                "description": f"Inspect and fix root cause in {sym or p}. {hyp}".strip(),
            })
            if len(edits) >= max_steps:
                return edits
    return edits


def _restore_inline_test_regions(orig_text: str, cur_text: str) -> str:
    """Restore pre-existing inline #[cfg(test)]/mod tests blocks from orig_text while keeping production edits."""
    import difflib
    ranges = _inline_test_line_ranges(orig_text)
    if not ranges:
        return cur_text
    orig_lines = orig_text.splitlines(keepends=True)
    cur_lines = cur_text.splitlines(keepends=True)

    def _in_ranges(idx1: int, idx2: int, is_insert: bool) -> bool:
        if is_insert:
            return any(s <= idx1 <= e - 1 for s, e in ranges)
        return any(not (idx2 < s or (idx1 + 1) > e) for s, e in ranges)

    out: list[str] = []
    matcher = difflib.SequenceMatcher(None, orig_lines, cur_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            out.extend(cur_lines[j1:j2])
        elif _in_ranges(i1, i2, tag == "insert"):
            out.extend(orig_lines[i1:i2])
        else:
            out.extend(cur_lines[j1:j2])
    return "".join(out)


def _strip_inline_test_edits_for_fallback(
    state: Any,
    issue_contract: dict[str, Any],
    selected: list[Path],
    trace: Any = None,
) -> tuple[list[Path], str]:
    """Strip conflicting test-file or inline #[cfg(test)] edits in fallback while preserving production changes."""
    allows_tests, _ = _issue_allows_test_or_doc_changes(issue_contract)
    if allows_tests or not selected:
        return selected, ""
    root = state.root.resolve()
    snap = state._capture_snapshot() if hasattr(state, "_capture_snapshot") else None
    changed_any = False
    kept: list[Path] = []
    for rel in selected:
        rel_str = rel.as_posix()
        if _is_benchmark_test_path(rel_str):
            changed_any = True
            continue
        kept.append(rel)
        if not rel_str.lower().endswith(".rs") or _is_non_prod_path(rel_str):
            continue
        orig = getattr(state, "originals", {}).get(rel)
        fpath = root / rel
        if not orig or orig[0] is None or not fpath.is_file():
            continue
        orig_text = orig[0].decode("utf-8", errors="replace")
        cur_text = fpath.read_text(encoding="utf-8", errors="replace")
        restored = _restore_inline_test_regions(orig_text, cur_text)
        if restored != cur_text:
            fpath.write_text(restored, encoding="utf-8")
            changed_any = True
    if not changed_any or not kept:
        if snap is not None and changed_any and hasattr(state, "_restore_snapshot"):
            state._restore_snapshot(snap)
        return selected, ""
    try:
        if getattr(state, "post_strip_check", False):
            state.run_post_strip_check(kept)
        new_patch = state.build_patch(kept)
    except Exception:
        if snap is not None and hasattr(state, "_restore_snapshot"):
            state._restore_snapshot(snap)
        return selected, ""
    if not new_patch:
        if snap is not None and hasattr(state, "_restore_snapshot"):
            state._restore_snapshot(snap)
        return selected, ""
    if trace:
        trace.record("stripped_inline_test_conflicts_in_fallback", files=[p.as_posix() for p in kept])
    return kept, new_patch


def _clean_and_audit_fallback_patch(state: Any, issue_contract: dict[str, Any], patch_text: str, trace: Any = None) -> str:
    """Strip leftover scratch helper scripts and enforce hygiene/inline-test/doctest checks on fallback patches."""
    if not patch_text:
        return ""
    selected = _extract_selected_source_paths(state)
    if not selected:
        return ""
    hygiene = state.diff_hygiene_report(selected)
    scratch = set(hygiene.get("scratch_files") or [])
    if scratch:
        root = state.root.resolve()
        with state._lock:
            for sf in scratch:
                sp = Path(sf)
                if state.originals.get(sp) is None:
                    fpath = root / sp
                    try:
                        if fpath.is_file() or fpath.is_symlink():
                            fpath.unlink()
                    except OSError:
                        pass
                    state.originals.pop(sp, None)
        selected = [p for p in selected if p.as_posix() not in scratch]
        if not selected:
            state.patch = ""
            return ""
        if state.post_strip_check:
            try:
                state.run_post_strip_check(selected)
            except Exception:
                state.patch = ""
                return ""
        hygiene = state.diff_hygiene_report(selected)
        patch_text = hygiene.get("patch", "")
        if trace:
            trace.record("stripped_scratch_from_fallback", scratch=sorted(scratch))
    if (
        not patch_text
        or hygiene.get("added_dbg_lines")
        or _detect_added_inline_tests(patch_text)
    ):
        state.patch = ""
        return ""
    gate = _submission_gate_report(state, issue_contract, patch_text, selected)
    if gate["blocking"] and _detect_benchmark_test_conflicts(patch_text, state, issue_contract):
        selected, stripped_patch = _strip_inline_test_edits_for_fallback(state, issue_contract, selected, trace=trace)
        if stripped_patch:
            patch_text = stripped_patch
            gate = _submission_gate_report(state, issue_contract, patch_text, selected)
    if gate["blocking"]:
        state.patch = ""
        return ""
    if trace and (gate["blocking"] or gate["warnings"]):
        trace.record("submission_gate", path="verified_fallback", blocking=[], warnings=gate["blocking"] + gate["warnings"])
    state.patch = patch_text
    return patch_text


def _detect_comment_only_doctest_shifts(patch_text: str, state: Any, selected: list[Path]) -> list[str]:
    """Flag files where hunks above existing doctests only changed comments/docs/blank lines and shifted line counts."""
    if not patch_text or not selected:
        return []
    root = state.root.resolve()
    doc_line_by_file: dict[str, int] = {}
    for rel in selected:
        if rel.suffix != ".rs":
            continue
        orig_raw = state.originals.get(rel)
        if not orig_raw or orig_raw[0] is None:
            continue
        orig_c = orig_raw[0].decode("utf-8", errors="replace")
        starts = [orig_c[:m.start()].count("\n") + 1 for m in re.finditer(r"(?m)^\s*(?:#\[doc\s*=\s*|///\s*)```", orig_c)]
        if starts:
            doc_line_by_file[rel.as_posix()] = max(starts)

    if not doc_line_by_file:
        return []

    cur_file = ""
    hunks_above: dict[str, list[list[str]]] = {}
    cur_hunk: list[str] | None = None
    cur_hunk_start = 10**9
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            if cur_hunk is not None and cur_file in doc_line_by_file and cur_hunk_start <= doc_line_by_file[cur_file]:
                hunks_above.setdefault(cur_file, []).append(cur_hunk)
            cur_file = line[6:].strip()
            cur_hunk = None
            cur_hunk_start = 10**9
            continue
        if line.startswith("@@ "):
            if cur_hunk is not None and cur_file in doc_line_by_file and cur_hunk_start <= doc_line_by_file[cur_file]:
                hunks_above.setdefault(cur_file, []).append(cur_hunk)
            m = re.match(r"^@@ -(\d+)", line)
            cur_hunk_start = int(m.group(1)) if m else 10**9
            cur_hunk = []
            continue
        if cur_hunk is not None and (line.startswith("+") or line.startswith("-")) and not line.startswith(("+++", "---")):
            cur_hunk.append(line)
    if cur_hunk is not None and cur_file in doc_line_by_file and cur_hunk_start <= doc_line_by_file[cur_file]:
        hunks_above.setdefault(cur_file, []).append(cur_hunk)

    bad: list[str] = []
    for fpath, hlist in hunks_above.items():
        for h in hlist:
            h_delta = sum(1 if ln.startswith("+") else -1 for ln in h)
            if h_delta == 0:
                continue
            all_comment_or_blank = all(
                ln[1:].strip() == "" or ln[1:].lstrip().startswith(("//", "///", "//!", "/*", "*", "*/", "#[doc"))
                for ln in h
            )
            doc_or_blank_delta = sum(
                (1 if ln.startswith("+") else -1)
                for ln in h
                if ln[1:].strip() == "" or ln[1:].lstrip().startswith(("///", "//!", "#[doc"))
            )
            if all_comment_or_blank:
                bad.append(f"{fpath} (delta={h_delta:+d} from doc/comment/blank lines above doctests)")
                break
    return bad


def _prune_secondary_unverified_regression_targets(state: Any, trace: Any = None) -> list[str]:
    """Drop extra unverified standalone regression tests (e.g. late *_tmp.rs files) when a primary test passed."""
    targets = state.get_regression_targets()
    if len(targets) <= 1 or not state._passed_regressions:
        return []
    keep_keys = [
        k for k in targets
        if k in state._passed_regressions and (not state.require_reproduction or state._is_target_reproduced(k))
    ]
    if not keep_keys:
        keep_keys = [k for k in targets if k in state._passed_regressions]
    if not keep_keys:
        return []

    drop_keys = [k for k in targets if k not in keep_keys]
    pruned: list[str] = []
    root = state.root.resolve()
    with state._lock:
        for key in drop_keys:
            tinfo = targets.get(key, {})
            rel_path = tinfo.get("path")
            if rel_path is None:
                continue
            fpath = root / rel_path
            if tinfo.get("is_in_module"):
                try:
                    if fpath.is_file():
                        cur_text = fpath.read_bytes().decode("utf-8", errors="replace")
                        stripped = re.sub(
                            r"(?ms)\r?\n// __TEST_REGRESSION_START: [^\n]+\r?\n.*?// __TEST_REGRESSION_END: [^\n]+(?:\r?\n)?",
                            "",
                            cur_text,
                        )
                        if stripped != cur_text:
                            stripped_bytes = stripped.encode("utf-8")
                            fpath.write_bytes(stripped_bytes)
                            orig_entry = state.originals.get(rel_path)
                            if orig_entry is not None and stripped_bytes == orig_entry[0]:
                                state.originals.pop(rel_path, None)
                except OSError:
                    continue
                state.in_module_regressions.pop(rel_path, None)
                state.regression_tests.discard(rel_path)
                state._reproduced_regressions.pop(key, None)
                state._passed_regressions.discard(key)
                state._passed_regression_configs.pop(key, None)
                state._regression_test_names.pop(key, None)
                state._reproduction_notes.pop(key, None)
                pruned.append(f"{rel_path.as_posix()}::{tinfo.get('name', '')}")
                continue
            try:
                if fpath.is_file() and state.originals.get(rel_path) is None:
                    fpath.unlink()
            except OSError:
                continue
            state.originals.pop(rel_path, None)
            state.regression_tests.discard(rel_path)
            state._reproduced_regressions.pop(key, None)
            state._passed_regressions.discard(key)
            state._passed_regression_configs.pop(key, None)
            state._regression_test_names.pop(key, None)
            state._reproduction_notes.pop(key, None)
            pruned.append(rel_path.as_posix())
        remaining_targets = set(state.get_regression_targets().keys())
        if remaining_targets and remaining_targets <= state._passed_regressions:
            repro_ok = (not state.require_reproduction) or all(state._is_target_reproduced(t) for t in remaining_targets)
            if repro_ok:
                state._verified_revision = state._revision
    if pruned and trace:
        trace.record("pruned_secondary_regression_targets", targets=pruned)
    return pruned


def _detect_static_manifest_tests(state: Any) -> list[str]:
    root = state.root.resolve()
    flagged: list[str] = []
    for _key, info in state.get_regression_targets().items():
        if info.get("is_in_module"):
            continue
        rel_path = info.get("path")
        if rel_path is None:
            continue
        fpath = root / rel_path
        if not fpath.is_file():
            continue
        try:
            content = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "Cargo.toml" not in content or not ("include_str!" in content or "read_to_string" in content or "fs::read" in content):
            continue
        non_manifest = re.sub(r"Cargo\.toml", "", content)
        if re.search(r"\b(?:Command|cargo_bin|cargo)\b", non_manifest, re.IGNORECASE):
            continue
        cleaned_uses = re.sub(
            r"(?m)^\s*use\s+(?:std|core|alloc|tempfile|toml|serde|anyhow|regex|assert_cmd|predicates)\b[^;]*;",
            "",
            content,
        )
        if re.search(r"(?m)^\s*(?:use|extern\s+crate)\s+[A-Za-z_]\w*", cleaned_uses):
            continue
        flagged.append(rel_path.as_posix())
    return flagged


def _find_untested_integration_targets(state: Any, selected: list[Path]) -> list[str]:
    root = state.root.resolve()
    executed = getattr(state, "_executed_test_targets", []) or []
    ran_targets = {(x.get("manifest"), x.get("target")) for x in executed}
    untested: list[str] = []
    seen_manifests: set[Path] = set()
    for sel in selected:
        cur = (root / sel).parent
        while cur != root.parent:
            mf = cur / "Cargo.toml"
            if mf.is_file():
                seen_manifests.add(mf.resolve())
                break
            cur = cur.parent
    for mf in sorted(seen_manifests):
        rel_mf = mf.relative_to(root).as_posix() if mf.is_relative_to(root) else mf.as_posix()
        if (rel_mf, "tests") in ran_targets or (rel_mf, "default") in ran_targets:
            continue
        tests_dir = mf.parent / "tests"
        if not tests_dir.is_dir():
            continue
        for tf in sorted(tests_dir.glob("*.rs")):
            if tf.name.startswith(("test_regression_", "normal_regression_")):
                continue
            if (rel_mf, tf.stem) not in ran_targets:
                untested.append(f"{rel_mf}:{tf.stem}")
    return untested[:8]


def _find_related_existing_tests(state: Any, patch_text: str, limit: int = 8) -> list[str]:
    """Return existing `tests/**/*.rs::test_fn` entries referencing modified production functions."""
    syms = {
        m for m in re.findall(r"(?m)^(?:[+-].*?|@@[^@]*@@[^\n]*)\bfn\s+([a-zA-Z_][a-zA-Z0-9_]{2,})\b", patch_text or "")
        if m not in ("new", "default", "from", "into", "drop", "clone", "fmt", "main", "tests")
    }
    if not syms or not hasattr(state, "root"):
        return []
    root = state.root.resolve()
    hits: list[str] = []
    sym_pat = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in sorted(syms)[:12]) + r")\b")
    for tf in sorted(root.rglob("tests/*.rs")) + sorted(root.rglob("tests/**/*.rs")):
        if not tf.is_file() or tf.name.startswith(("test_regression_", "normal_regression_")):
            continue
        try:
            text = tf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not sym_pat.search(text):
            continue
        rel = tf.relative_to(root).as_posix()
        parts = re.split(r"(?m)^(?=\s*#\[(?:[a-zA-Z_][a-zA-Z0-9_:]*::)?test\b)", text)
        for chunk in parts[1:]:
            m_fn = re.search(r"\bfn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", chunk)
            if m_fn and sym_pat.search(chunk):
                entry = f"{rel}::{m_fn.group(1)}"
                if entry not in hits:
                    hits.append(entry)
                    if len(hits) >= limit:
                        return hits
    return hits


def _try_degraded_patch_fallback(
    state: Any,
    trace: Any = None,
    allow_unverified_compiling: bool = False,
    issue_contract: dict[str, Any] | None = None,
    blackboard: dict[str, Any] | None = None,
) -> str:
    """Recover verified/compiling snapshots when possible, enforce hygiene, and record verification gaps."""
    if getattr(state, "_best_verified_snapshot", None) is not None and hasattr(state, "auto_submit_verified_patch"):
        try:
            verified = state.auto_submit_verified_patch(allow_snapshot_fallback=True)
            if verified:
                cleaned = _clean_and_audit_fallback_patch(state, issue_contract or {}, verified, trace=trace)
                if cleaned:
                    return cleaned
        except Exception:
            pass

    from_compiling_snapshot = False
    patch_text = _relaxed_source_patch(state)
    if (
        patch_text
        and allow_unverified_compiling
        and getattr(state, "post_strip_check", False)
        and getattr(state, "_last_compiling_prod_snapshot", None) is not None
        and shutil.which("cargo")
    ):
        cur_sel = _extract_selected_source_paths(state)
        if cur_sel:
            try:
                state.run_post_strip_check(cur_sel)
            except Exception:
                patch_text = ""
    if (
        not patch_text
        and allow_unverified_compiling
        and getattr(state, "_last_compiling_prod_snapshot", None) is not None
        and hasattr(state, "_capture_snapshot")
        and hasattr(state, "_restore_snapshot")
    ):
        cur_snap = state._capture_snapshot()
        try:
            state._restore_snapshot(state._last_compiling_prod_snapshot)
            selected = _extract_selected_source_paths(state)
            if selected:
                if getattr(state, "post_strip_check", False):
                    state.run_post_strip_check(selected)
                patch_text = _relaxed_source_patch(state, selected)
                from_compiling_snapshot = bool(patch_text)
        except Exception:
            patch_text = ""
        if not patch_text:
            state._restore_snapshot(cur_snap)

    if not patch_text:
        return ""

    selected = _extract_selected_source_paths(state)
    hygiene = state.diff_hygiene_report(selected) if selected and hasattr(state, "diff_hygiene_report") else {}
    scratch = set(hygiene.get("scratch_files") or [])
    if scratch:
        root = state.root.resolve()
        with state._lock:
            for sf in scratch:
                sp = Path(sf)
                if state.originals.get(sp) is None:
                    fpath = root / sp
                    try:
                        if fpath.is_file() or fpath.is_symlink():
                            fpath.unlink()
                    except OSError:
                        pass
                    state.originals.pop(sp, None)
        selected = [p for p in selected if p.as_posix() not in scratch]
        patch_text = _relaxed_source_patch(state, selected) if selected else ""
        if not patch_text:
            state.patch = ""
            return ""
        hygiene = state.diff_hygiene_report(selected)

    if _detect_benchmark_test_conflicts(patch_text, state, issue_contract):
        selected, stripped_patch = _strip_inline_test_edits_for_fallback(state, issue_contract or {}, selected, trace=trace)
        if stripped_patch:
            patch_text = stripped_patch
            hygiene = state.diff_hygiene_report(selected) if selected and hasattr(state, "diff_hygiene_report") else {}

    hygiene_conflicts: list[str] = []
    if hygiene.get("added_dbg_lines"):
        hygiene_conflicts.append("added_dbg_lines")
    if _detect_added_inline_tests(patch_text):
        hygiene_conflicts.append("added_inline_tests")
    if _detect_benchmark_test_conflicts(patch_text, state, issue_contract):
        hygiene_conflicts.append("benchmark_test_conflict")
    if hygiene_conflicts and _detect_non_substantive_patch(patch_text, selected, issue_contract):
        state.patch = ""
        if trace:
            trace.record("degraded_fallback_rejected", reason="hygiene_or_test_isolation_conflict")
        return ""

    passed_regs = len(getattr(state, "_passed_regressions", ()))
    qa_hist = (blackboard or {}).get("qa_history") or []
    last_qa = qa_hist[-1] if qa_hist else {}
    last_qa_decision = str(last_qa.get("decision") or "")
    verification_label = (
        "compiling_snapshot" if from_compiling_snapshot
        else "unverified_after_qa_reject" if last_qa_decision == "REJECT"
        else "unverified_no_passed_regressions" if passed_regs == 0
        else "unverified_partial"
    )
    if trace:
        trace.record(
            "auto_submit_degraded",
            patch=patch_text,
            passed_regressions=passed_regs,
            reproduced_cleanly=bool(state.reproduced_cleanly()) if hasattr(state, "reproduced_cleanly") else False,
            unverified_compiling=from_compiling_snapshot,
            last_qa_decision=last_qa_decision or None,
            last_qa_objections=list(last_qa.get("objections") or [])[:4],
            verification=verification_label,
            hygiene_conflicts=hygiene_conflicts,
        )
    return patch_text


def run_deterministic_qa_checks(
    state: Any, issue_contract: dict[str, Any], run_doctest_on_shift: bool = True,
    unreproduced_reason: str = "",
) -> dict[str, Any]:
    """Collect verification findings without blocking a non-empty source patch."""
    _prune_invalid_regression_targets(state)
    changed = state.changed_paths()
    selected = _extract_selected_source_paths(state)
    if not changed or not selected:
        return {"ok": False, "reason": "No production source changes were made."}

    warnings = []
    documentation_only = _documentation_only_patch(state, issue_contract)
    targets = set(state.get_regression_targets().keys())
    if not targets and not documentation_only:
        warnings.append("No temporary regression test was created via write_regression_test.")

    if targets and not (targets <= state._passed_regressions):
        warnings.append(f"Pending regression verification: {state.missing_verification_steps()}")

    if targets and not documentation_only and state.require_reproduction and not state.reproduced_cleanly():
        try:
            state.verify_pre_fix_reproduction(targets)
        except Exception as exc:
            warnings.append(f"Paired reproduction check failed: {exc}")

    repro_notes = getattr(state, "_reproduction_notes", {}) or {}
    repro_map = getattr(state, "_reproduced_regressions", {}) or {}
    passed_on_original = bool(targets) and any(
        repro_notes.get(k) == "passed on unpatched original code"
        or (repro_map.get(k) or {}).get("soft_fallback")
        for k in targets
    )
    unreproduced_allowed = _unreproduced_qa_allowed(state, unreproduced_reason)
    if targets and not documentation_only and not unreproduced_allowed and state.require_reproduction and not state.reproduced_cleanly():
        if "Paired reproduction was not confirmed on the original code" not in warnings:
            warnings.append("Paired reproduction was not confirmed on the original code")

    if not documentation_only and not unreproduced_allowed and not state.verified():
        warnings.append(f"Verification incomplete: {state.missing_verification_steps()}")

    hygiene = state.diff_hygiene_report(selected)
    if hygiene.get("added_dbg_lines"):
        warnings.append(f"Debug macro dbg!(...) left in patch: {hygiene['added_dbg_lines']}")
    if hygiene.get("scratch_files"):
        warnings.append(f"Temporary helper/scratch files left in repository: {hygiene['scratch_files']}")

    post_strip_status = "not_run"
    if state.post_strip_check:
        try:
            post_strip = state.run_post_strip_check(selected) or {}
            post_strip_status = post_strip.get("status", "completed_without_reported_error")
            warnings.extend(post_strip.get("warnings", []))
        except Exception as exc:
            return {"ok": False, "reason": f"Post-strip check failed: {exc}"}

    smoke_results = []
    if hasattr(state, "run_existing_test_smoke"):
        try:
            smoke_results = state.run_existing_test_smoke(selected)
        except Exception as exc:
            smoke_results = [{"target": "existing-test-smoke", "status": "error", "details": str(exc)}]

    patch_text = hygiene.get("patch", "")
    if not patch_text:
        return {"ok": False, "reason": "No non-empty source patch was generated."}
    added_inline_tests = _detect_added_inline_tests(patch_text)
    if added_inline_tests:
        warnings.append(f"Inline tests added in production source files: {added_inline_tests}")
    modified_inline_tests = _detect_modified_inline_tests(patch_text, state=state)
    signals = issue_contract.get("signals") or {}
    if modified_inline_tests and (signals.get("mentions_new_api") or signals.get("mentions_cli_or_additive_flag")):
        warnings.append(f"Modified existing inline tests in production source files: {modified_inline_tests}")

    submission_gate = _submission_gate_report(state, issue_contract, patch_text, selected, smoke_results)
    if submission_gate["blocking"]:
        return {"ok": False, "reason": "Submission gate failed: " + "; ".join(submission_gate["blocking"])}
    warnings.extend(submission_gate["warnings"])

    comment_shifts = _detect_comment_only_doctest_shifts(patch_text, state, selected) if hygiene.get("doctest_shifts") else []

    missing_apis = _check_missing_contract_apis(issue_contract, patch_text, state)
    existing_failures = [dict(x) for x in getattr(state, "_existing_test_failures", [])]
    existing_failures.extend(item for item in smoke_results if item.get("status") == "failed")
    root_res = state.root.resolve()
    selected_set = {p.as_posix() for p in selected}
    untouched_ref_files = [
        rf for rf in (issue_contract.get("referenced_files") or [])
        if rf not in selected_set and (root_res / rf).is_file()
    ]
    static_manifest_tests = _detect_static_manifest_tests(state)
    untested_integration_targets = _find_untested_integration_targets(state, selected)
    related_existing_tests = _find_related_existing_tests(state, patch_text)

    doctest_status = "not_run"
    touched_doc_lines = False
    if run_doctest_on_shift and not hygiene.get("doctest_shifts") and patch_text:
        for ln in patch_text.splitlines():
            if ln.startswith(("+++", "---")):
                continue
            if ln.startswith(("+", "-")) and re.match(r"^[+-]\s*(?://[/!]|#\[\s*doc\b)", ln):
                touched_doc_lines = True
                break
    if run_doctest_on_shift and (hygiene.get("doctest_shifts") or touched_doc_lines):
        import subprocess
        import shutil
        if shutil.which("cargo"):
            root = state.root.resolve()
            first_src = root / selected[0]
            cur = first_src.parent
            manifest = None
            while cur != root.parent:
                if (cur / "Cargo.toml").is_file():
                    manifest = cur / "Cargo.toml"
                    break
                cur = cur.parent
            if manifest is not None:
                try:
                    doc_cmd = ["cargo", "test", "--doc", "--manifest-path", str(manifest)]
                    if (root / "Cargo.lock").is_file():
                        doc_cmd.append("--locked")
                    doc_res = subprocess.run(
                        doc_cmd, cwd=root, capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=90, env=state.rust_env,
                    )
                    if doc_res.returncode == 0:
                        doctest_status = "passed"
                    else:
                        doctest_status = f"failed (exit={doc_res.returncode}): {(doc_res.stdout + doc_res.stderr)[-800:]}"
                        warnings.append(f"Doctest check failed: {doctest_status[:240]}")
                except subprocess.TimeoutExpired:
                    doctest_status = "timeout_skipped"
                except Exception as exc:
                    doctest_status = f"error: {exc}"

    return {
        "ok": True,
        "selected": selected,
        "hygiene": hygiene,
        "missing_contract_apis": missing_apis,
        "added_inline_tests": added_inline_tests,
        "modified_inline_tests": modified_inline_tests,
        "existing_test_failures": existing_failures,
        "existing_test_smoke": smoke_results,
        "existing_test_smoke_labels": [
            {
                "target": item.get("target"),
                "label": item.get("baseline_label"),
                "classification": item.get("classification"),
                "baseline_status": item.get("baseline_status"),
            }
            for item in (smoke_results or [])
            if item.get("baseline_label")
        ],
        "reproduction": ("not_applicable_documentation" if documentation_only else
                         "paired_red_green" if targets and state.reproduced_cleanly() and state.verified() else
                         "unreproduced_original_passed" if (unreproduced_allowed or passed_on_original) else "unverified"),
        "passed_on_original": passed_on_original,
        "unreproduced_reason": unreproduced_reason,
        "post_strip_status": post_strip_status,
        "submission_gate_warnings": warnings,
        "untouched_referenced_files": untouched_ref_files,
        "static_manifest_tests": static_manifest_tests,
        "untested_integration_targets": untested_integration_targets,
        "related_existing_tests": related_existing_tests,
        "executed_test_targets": list(getattr(state, "_executed_test_targets", []) or []),
        "doctest_status": doctest_status,
        "comment_doctest_shifts": comment_shifts,
    }


def _collect_regression_test_contents(state: Any, max_chars: int = 3000) -> str:
    root = state.root.resolve()
    parts: list[str] = []
    for rel, info in state.get_regression_targets().items():
        if info.get("is_in_module"):
            parts.append(f"[In-module test {info['name']} in {info['path'].as_posix()}]:\n{info.get('content', '')[:1200]}")
        else:
            fpath = root / info["path"]
            if fpath.is_file():
                try:
                    txt = fpath.read_text(encoding="utf-8", errors="replace")
                    parts.append(f"[{info['path'].as_posix()}]:\n{txt[:1500]}")
                except OSError:
                    pass
    out = "\n\n".join(parts)
    return out[:max_chars]


def _make_handoff_tools(
    role: str,
    state: Any,
    blackboard: dict[str, Any],
    activity: dict[str, Any],
    *,
    allow_escalate: bool = True,
):
    """Create role-specific structured handoff tools that populate the blackboard cleanly."""
    holder: dict[str, Any] = {"done": False, "payload": None}
    candidates = activity.get("candidate_policy")
    candidate_tools = []
    if candidates and role == "suggester":
        @tool
        def request_candidate_comparison(
            trigger: str, reason: str, evidence_ids: list[str] | None = None,
            chain_ids: list[str] | None = None,
        ) -> str:
            """Request brief mechanism comparison on ambiguous chains or verification counterevidence."""
            if trigger == "ambiguous_chains":
                error = candidates.ambiguity(chain_ids or [], reason)
            elif trigger == "verification_counterevidence":
                error = candidates.counterevidence(reason, evidence_ids or [])
            elif trigger == "scope_growth":
                pending = candidates.data["pending"]
                error = None if pending and pending["kind"] == "scope_growth" else "No sustained scope growth observed by Coordinator."
            else:
                error = "Unknown trigger; ordinary complexity/compiler errors alone do not require a second mechanism."
            if error:
                return f"Error: {error}"
            return "Comparison gate opened. Call compare_repair_candidates, then submit only the selected detailed plan."

        candidate_tools.append(request_candidate_comparison)

        @tool
        def compare_repair_candidates(candidates_brief: list[RepairCandidate], next_check: str = "") -> str:
            """Compare two short causal mechanisms before picking one plan."""
            try:
                result = candidates.compare([c.model_dump() for c in candidates_brief], next_check=next_check)
            except ValueError as exc:
                return f"Error in candidate comparison: {exc}"
            return json.dumps(result, ensure_ascii=False)

        candidate_tools.append(compare_repair_candidates)

    if role == "navigator":
        class ChainNode(BaseModel):
            path: str = Field(description="Repo-relative path")
            symbol: str = Field(default="", description="Symbol name")
            line_start: int = Field(default=1)
            line_end: int = Field(default=1)
            vis: str = Field(default="unknown", description="pub|pub(crate)|private")
            role: str = Field(default="candidate", description="entry_or_symptom|intermediate|root_candidate")
            evidence: str = Field(default="", description="Code or test evidence")

        class FaultChain(BaseModel):
            chain_id: str = Field(default="C1")
            hypothesis: str = Field(description="Root-cause explanation")
            nodes: list[ChainNode] = Field(default_factory=list)

        @tool
        def submit_localization_bundle(
            summary: str,
            candidate_chains: list[FaultChain],
            reproduction_status: str = "not_reproduced",
            requested_apis: list[str] | None = None,
            needs_architecture_planning: bool = False,
            notes: str = "",
            unresolved_chain_ids: list[str] | None = None,
            ambiguity_reason: str = "",
        ) -> str:
            """Hand off localization findings to Architect or Fixer."""
            chains_dict = [c.model_dump() for c in candidate_chains]
            if unresolved_chain_ids:
                ambiguous = [c for c in chains_dict if c["chain_id"] in unresolved_chain_ids]
                if len({c["chain_id"] for c in ambiguous}) < 2 or not ambiguity_reason.strip():
                    return "Error: unresolved_chain_ids must name two known chains with a concrete ambiguity_reason."
            if (
                not chains_dict
                and int(activity.get("calls_remaining_in_stage", 2) or 0) > 1
            ):
                return (
                    "Error: candidate_chains cannot be empty. Inspect the source code and submit at least one "
                    "concrete production FaultChain node (path + symbol); do not close as 'already satisfied'."
                )
            dyn_obs = _rust_slicer.extract_dynamic_observations(state)
            blackboard["dynamic_observations"] = dyn_obs
            if not chains_dict and getattr(state, "ckg", None) is not None:
                ic = blackboard.get("issue_contract") or {}
                issue_syms = list(ic.get("requested_symbols") or []) + list(ic.get("symbol_hints") or [])
                chains_dict = state.ckg.build_fault_chains(
                    ic.get("requested_symbols", []),
                    seed_files=activity.get("files_read", [])[:4],
                    max_chains=3,
                    dynamic_hits=dyn_obs.get("frames"),
                    issue_symbols=issue_syms,
                )
            chains_dict = _validate_and_align_chains(chains_dict, state, blackboard)
            holder["done"] = True
            holder["payload"] = {
                "summary": summary,
                "candidate_chains": chains_dict[:3],
                "reproduction_status": reproduction_status,
                "requested_apis": requested_apis or blackboard["issue_contract"].get("requested_symbols", []),
                "needs_architecture_planning": needs_architecture_planning,
                "notes": notes,
                "unresolved_chain_ids": unresolved_chain_ids or [],
                "ambiguity_reason": ambiguity_reason,
            }
            return "LocalizationBundle recorded. Handing off to next stage."

        return [submit_localization_bundle], holder

    if role == "suggester":
        class EditStep(BaseModel):
            file: str = Field(description="Repo-relative path")
            symbol: str = Field(default="", description="Target symbol")
            line_range: str = Field(default="")
            action: str = Field(default="modify", description="modify|add|preserve")
            description: str = Field(description="Change required")
            rationale: str = Field(default="")

        @tool
        def submit_repair_plan(
            selected_chain_id: str,
            arbitration_rationale: str,
            ordered_edits: list[EditStep],
            rust_invariants: list[str] | None = None,
            api_checklist: list[str] | None = None,
            verification_targets: list[str] | None = None,
            forbidden_edits: list[str] | None = None,
            repair_units: list[RepairUnitSpec] | None = None,
            candidate_id: str = "",
        ) -> str:
            """Submit the Rust RepairPlan to the Fixer."""
            concrete_edits = [
                e for e in ordered_edits
                if (e.action or "modify").strip().lower() in ("modify", "add")
                and e.file
                and not _is_non_prod_path(e.file)
            ]
            if not concrete_edits:
                return (
                    "Error: ordered_edits must include at least one concrete 'modify' or 'add' "
                    "step targeting a production source file."
                )
            if not getattr(state, "_allows_test_changes", False):
                bad_non_prod = [
                    e.file for e in ordered_edits
                    if (e.action or "modify").strip().lower() in ("modify", "add")
                    and e.file
                    and (_is_non_prod_path(e.file) or Path(str(e.file)).name == "Cargo.lock")
                ]
                if bad_non_prod:
                    return (
                        f"Error: ordered_edits/repair_units must NOT target tests/, benches/, or Cargo.lock ({bad_non_prod}). "
                        "Keep only production source files in ordered_edits; regression tests are created via write_regression_test."
                    )
            payload = {
                "action": "plan",
                "selected_chain_id": selected_chain_id,
                "arbitration_rationale": arbitration_rationale,
                "ordered_edits": [e.model_dump() for e in ordered_edits],
                "rust_invariants": rust_invariants or [],
                "api_checklist": api_checklist or [],
                "verification_targets": verification_targets or [],
                "forbidden_edits": forbidden_edits or [],
                "repair_units": [u.model_dump() for u in repair_units or []],
            }
            try:
                _repair_units.normalize_units(payload, [])
            except ValueError as exc:
                return f"Error in repair units: {exc}. Correct the plan and submit again."
            if candidates:
                error = candidates.plan_gate(payload, candidate_id)
                if error:
                    payload.setdefault("gate_warnings", []).append(error)
            holder["done"] = True
            holder["payload"] = payload
            return "RepairPlan recorded. Handing off to Fixer."

        @tool
        def request_relocalization(reason: str) -> str:
            """Request Navigator to re-explore if all candidate chains are irrelevant to the issue."""
            if int(blackboard.get("suggester_relocalize_count") or 0) >= 1 or (
                int(blackboard.get("relocalize_count") or 0) >= 1 and blackboard.get("last_relocalize_unchanged")
            ):
                return (
                    "Error: relocalization was already attempted without uncovering new candidate chains/files. "
                    "Do NOT call request_relocalization again; call submit_repair_plan(...) with the best minimal edit on the current codebase."
                )
            blackboard["suggester_relocalize_count"] = int(blackboard.get("suggester_relocalize_count") or 0) + 1
            holder["done"] = True
            holder["payload"] = {"action": "relocalize", "reason": reason}
            return "Relocalization requested."

        @tool
        def release_locked_regression(name: str, reason: str) -> str:
            """Release the Red-phase lock on a factually wrong regression test (once per test)."""
            unlock = getattr(state, "unlock_regression", None)
            if not callable(unlock):
                return "Error: unlocking a locked regression test is not available in this session."
            result = unlock(name=name, reason=reason, approved_by="architect")
            if not result.get("ok"):
                return "Error: " + str(result.get("error", "unlock refused"))
            unlock_entry = {
                "name": result.get("unlocked", name),
                "path": result.get("path", ""),
                "reason": result.get("reason", reason),
            }
            activity.setdefault("unlocked_regressions", []).append(unlock_entry)
            holder["done"] = True
            holder["payload"] = {
                "action": "unlock",
                "unlocked": unlock_entry["name"],
                "path": unlock_entry["path"],
                "reason": unlock_entry["reason"],
            }
            return (
                "Released the Red-phase lock on '" + str(result.get("unlocked", name)) + "' ("
                + str(result.get("path", "")) + "). The Fixer may now correct that test; the release "
                "and its reason are recorded and will be shown to the Verifier."
            )

        return [submit_repair_plan, request_relocalization, release_locked_regression] + candidate_tools, holder

    if role == "fixer":
        coordinator = activity.get("unit_coordinator")

        @tool
        def complete_repair_unit(summary: str) -> str:
            """Close the current dependency-closed unit for Coordinator's targeted Cargo verification."""
            if not coordinator or not coordinator.active:
                return "No active repair unit. Finish final verification and call submit_for_qa."
            holder["done"] = True
            holder["payload"] = {"action": "unit_complete", "summary": summary}
            return "Unit handed to Coordinator for verification; do not continue editing."

        @tool
        def submit_for_qa(summary: str, unreproduced_reason: str = "") -> str:
            """Submit edits to QA; explain why a passing original test cannot reproduce the issue if needed."""
            changed = state.changed_paths()
            selected = _extract_selected_source_paths(state)
            if not changed or not selected:
                attempts = activity.get("no_edit_qa_attempts", 0) + 1
                activity["no_edit_qa_attempts"] = attempts
                if allow_escalate and attempts >= 2:
                    raise _AutoEscalate(
                        f"Repeated submit_for_qa calls without production source edits ({attempts} attempts)",
                        {"no_edit_qa_attempts": attempts},
                    )
                return (
                    "Cannot submit for QA: no source code changes detected in src/. "
                    "Edit the target production file with edit_file before calling submit_for_qa."
                )
            activity["no_edit_qa_attempts"] = 0
            rec_targets = (blackboard.get("reduced_tests") or {}).get("recommended_targets") or []
            exec_targets = getattr(state, "_executed_test_targets", None) or []
            rem_calls = state.remaining_api_calls() if callable(getattr(state, "remaining_api_calls", None)) else None
            if (
                rec_targets
                and not any(t.get("status") == "passed" for t in exec_targets)
                and not activity.get("_nudged_recommended_tests")
                and (rem_calls is None or rem_calls > 5)
            ):
                activity["_nudged_recommended_tests"] = True
                return (
                    "Before submitting to QA, run at least one existing crate test target from "
                    f"recommended_targets to check real repository behavior (not only temporary tests): {rec_targets[:3]}. "
                    "If none apply, call submit_for_qa again."
                )
            holder["done"] = True
            holder["payload"] = {"action": "qa", "summary": summary,
                                 "unreproduced_reason": unreproduced_reason}
            return "Submitted to Patch QA & Verifier."

        @tool
        def escalate_for_replan(reason: str) -> str:
            """Escalate back to Architect/Suggester when stuck on trait/lifetime/design errors or wrong localization."""
            holder["done"] = True
            holder["payload"] = {"action": "escalate", "reason": reason}
            return "Escalation recorded. Handing off to Architect for replanning."

        handoffs = [submit_for_qa]
        if coordinator:
            handoffs.append(complete_repair_unit)
        if allow_escalate:
            handoffs.append(escalate_for_replan)
            handoffs.extend(candidate_tools)
        return handoffs, holder

    if role == "verifier":
        @tool
        def submit_qa_decision(
            decision: str,
            summary: str,
            missing_requirements: list[str] | None = None,
            objections: list[str] | None = None,
            plan_consistency: str = "not_checked",
            plan_conflicts: list[str] | None = None,
            explanation: str = "",
        ) -> str:
            """Finalize QA audit with 'APPROVE' or 'REJECT' (include `explanation` if `plan_consistency='conflict'`)."""
            norm = decision.strip().upper()
            if norm not in ("APPROVE", "REJECT"):
                return "Error: decision must be 'APPROVE' or 'REJECT'."
            consistency = plan_consistency.strip().lower()
            if consistency not in ("consistent", "conflict", "not_checked", "not_applicable"):
                return "Error: plan_consistency must be consistent, conflict, not_checked, or not_applicable."
            has_plan = bool(blackboard.get("repair_plan"))
            if not has_plan:
                # Without an Architect plan there is nothing to compare against, so
                # 'consistent' is meaningless. Normalize it instead of rejecting the
                # whole decision and burning a full verifier round. A 'conflict'
                # without a plan is a real reporting error and stays an error.
                if consistency == "consistent":
                    consistency = "not_applicable"
                    plan_conflicts = []
            if consistency == "conflict" and not plan_conflicts:
                return "Error: describe the observed plan_conflicts with supporting evidence."
            if plan_conflicts and consistency != "conflict":
                return "Error: set plan_consistency='conflict' when reporting plan_conflicts."
            if consistency == "conflict" and not _plan_conflict_explanation_has_issue_basis(
                explanation, blackboard.get("issue_contract")
            ):
                return (
                    "Error: explain how the conflict relates to the issue contract and concrete test, caller, "
                    "API, compile, or runtime evidence in the `explanation` parameter (not only `summary`)."
                )
            if consistency == "not_applicable" and has_plan:
                return "Error: an Architect plan exists; audit it or select not_checked."
            if consistency in ("consistent", "conflict") and not has_plan:
                return "Error: no Architect plan exists; select not_applicable or not_checked."
            if norm == "REJECT" and not (objections or missing_requirements):
                return "Error: provide concrete objections or missing_requirements when rejecting."
            if norm == "REJECT" and state is not None:
                det_qa_now = blackboard.get("_last_det_qa") or {}
                probes = activity.get("probe_results") or []
                smoke_passed_now = sum(
                    1 for item in (det_qa_now.get("existing_test_smoke") or [])
                    if item.get("status") == "passed"
                )
                has_failed_probe = any(
                    p.get("status") == "failed" or int(p.get("tests_failed") or 0) > 0
                    for p in probes
                )
                if (
                    det_qa_now.get("reproduction") == "paired_red_green"
                    and smoke_passed_now > 0
                    and not (det_qa_now.get("missing_contract_apis") or [])
                    and not (det_qa_now.get("existing_test_failures") or [])
                    and not has_failed_probe
                ):
                    return (
                        "Error: deterministic Red-Green and existing smoke tests passed cleanly. "
                        "Run verifier_probe to demonstrate a concrete failing test/assertion before calling REJECT, "
                        "or call submit_qa_decision('APPROVE', ...)."
                    )
            if norm == "APPROVE" and state is not None:
                probes = activity.get("probe_results") or []
                failing_reg_probes = [
                    p for p in probes
                    if p.get("status") == "failed" and int(p.get("tests_failed") or 0) > 0
                    and any("__test_regression_" in str(ft) or "test_regression_" in str(ft) for ft in (p.get("failed_tests") or []))
                ]
                if failing_reg_probes:
                    return (
                        "Error: cannot APPROVE while a temporary regression test is failing in verifier_probe "
                        f"({failing_reg_probes[-1].get('failed_tests')}). Call submit_qa_decision('REJECT', ...) "
                        "so Fixer fixes the bug or Architect releases/corrects the locked test."
                    )
                assertion_probes = [p for p in probes if p.get("probe_type") == "assertion"]
                if assertion_probes and assertion_probes[-1].get("status") == "failed" and int(assertion_probes[-1].get("tests_failed") or 0) > 0:
                    return (
                        "Error: cannot APPROVE when your latest assertion probe failed "
                        f"({assertion_probes[-1].get('failed_tests')}). Call submit_qa_decision('REJECT', ...) "
                        "with the failing assertion evidence, or rerun a corrected assertion probe if the probe itself was flawed."
                    )
                det_qa_now = blackboard.get("_last_det_qa") or {}
                reg_targets = set(state.get_regression_targets().keys()) if hasattr(state, "get_regression_targets") else set()
                unrepro_reason = str(det_qa_now.get("unreproduced_reason") or "")
                repro_notes_vals = " ".join(str(v) for v in (getattr(state, "_reproduction_notes", {}) or {}).values())
                env_blocked = bool(blackboard.get("environment_blocker")) or _is_env_dependency_blocker(unrepro_reason) or _is_env_dependency_blocker(repro_notes_vals)
                compile_failed_regs = getattr(state, "_compile_failed_regressions", set()) or set()
                active_compile_failed = sorted(
                    f"{k[0]}::{k[1]}" for k in reg_targets if (str(k[0]), k[1]) in compile_failed_regs
                )
                if (
                    active_compile_failed
                    and det_qa_now.get("reproduction") != "not_applicable_documentation"
                    and not env_blocked
                ):
                    return (
                        "Error: cannot APPROVE while temporary regression test(s) fail to compile: "
                        f"{active_compile_failed}. Fix the implementation or broken test so it compiles and executes, "
                        "or call submit_qa_decision('REJECT', ...)."
                    )
                missing_apis = det_qa_now.get("missing_contract_apis") or []
                passing_assertion_probe = bool(
                    assertion_probes
                    and assertion_probes[-1].get("status") == "passed"
                    and int(assertion_probes[-1].get("tests_passed") or 0) > 0
                )
                if (
                    missing_apis
                    and det_qa_now.get("reproduction") != "not_applicable_documentation"
                    and (any("private/unexported" in m for m in missing_apis) or not passing_assertion_probe)
                ):
                    return (
                        "Error: cannot APPROVE while requested new API(s) are missing or not publicly exported: "
                        f"{missing_apis}. Implement/export them as pub (or pub use) and verify externally, "
                        "or call submit_qa_decision('REJECT', ...)."
                    )
                repro_kind = str(det_qa_now.get("reproduction") or "")
                if (
                    getattr(state, "require_reproduction", False)
                    and (det_qa_now.get("passed_on_original") or repro_kind in ("unverified", "unreproduced_original_passed"))
                    and repro_kind != "not_applicable_documentation"
                    and not env_blocked
                    and not any(
                        p.get("status") == "passed" and int(p.get("tests_passed") or 0) > 0
                        for p in probes
                    )
                ):
                    return (
                        "Error: cannot APPROVE an unverified or unreproduced patch without at least one passing "
                        "verifier_probe verifying the issue contract. Run verifier_probe first or call "
                        "submit_qa_decision('REJECT', ...)."
                    )
            holder["done"] = True
            holder["payload"] = {
                "decision": norm,
                "summary": summary,
                "missing_requirements": missing_requirements or [],
                "objections": objections or [],
                "plan_consistency": consistency,
                "plan_conflicts": plan_conflicts or [],
                "explanation": explanation,
            }
            return f"QA decision recorded: {norm}"

        return [submit_qa_decision], holder

    return [], holder


def _clone_tool_with_func(t_obj: Any, new_func: Any) -> Any:
    """Create a shallow copy of a LangChain StructuredTool with wrapped func without mutating shared tools."""
    if hasattr(t_obj, "model_copy"):
        return t_obj.model_copy(update={"func": new_func})
    import copy
    cloned = copy.copy(t_obj)
    cloned.func = new_func
    return cloned


_READ_ONLY_BROWSE_TOOLS = frozenset({
    "read_file", "read_lines", "search_code", "cargo_workspace",
    "rust_symbols", "inspect_rust_neighborhood", "rust_error_explain",
})
_PROGRESS_ACTION_TOOLS = frozenset({
    "edit_file", "write_file", "write_regression_test", "revert_file",
    "checkpoint", "cargo_check", "cargo_test",
})


def _wrap_tools_for_role(
    role: str,
    tools_by_name: dict[str, Any],
    allowed_names: list[str],
    handoff_tools: list[Any],
    holder: dict[str, Any],
    state: Any,
    client: Any,
    stage_start_calls: int,
    stage_cap: int | None,
    activity: dict[str, Any],
    auto_escalate_on_stuck: bool = False,
    blackboard: dict[str, Any] | None = None,
):
    activity.setdefault("read_excerpts", {})
    activity.setdefault("ckg_notes", {})
    activity.setdefault("last_passed_reg_count", len(getattr(state, "_passed_regressions", set())))
    selected = []
    for name in allowed_names:
        t_obj = tools_by_name.get(name)
        if t_obj is None:
            continue
        orig_func = t_obj.func

        @functools.wraps(orig_func)
        def _wrapped(*args, __fn=orig_func, __tname=name, **kwargs):
            coordinator = activity.get("unit_coordinator") if role == "fixer" else None
            revision_before = getattr(state, "_revision", 0)
            if coordinator:
                if holder.get("done"):
                    raise _repair_units.UnitBoundary("Structured unit handoff already submitted")
                # StructuredTool normally passes kwargs; binding covers direct callers too.
                import inspect
                arguments = inspect.signature(__fn).bind_partial(*args, **kwargs).arguments
                blocked = coordinator.before_tool(__tname, arguments)
                if blocked:
                    return blocked
            if stage_cap is not None:
                rem_stage = max(0, stage_cap - (_client_calls_made(client) - stage_start_calls))
                activity["calls_remaining_in_stage"] = rem_stage
            if __tname in ("read_lines", "read_file"):
                p = kwargs.get("path") or (args[0] if args else "")
                if p and p not in activity["files_read"]:
                    activity["files_read"].append(str(p))
                if p and blackboard is not None and role in ("navigator", "suggester", "fixer", "verifier"):
                    s_l = kwargs.get("start_line")
                    e_l = kwargs.get("end_line")
                    r_key = f"{p}:{s_l}-{e_l}" if (s_l is not None or e_l is not None) else str(p)
                    cached_reads = blackboard.get("shared_read_excerpts") or {}
                    stats = blackboard.setdefault("coord_stats", {})
                    stats["downstream_reads"] = int(stats.get("downstream_reads", 0)) + 1
                    if r_key in cached_reads or str(p) in cached_reads:
                        stats["duplicate_reads"] = int(stats.get("duplicate_reads", 0)) + 1
            elif __tname == "inspect_rust_neighborhood":
                if role == "navigator":
                    discard_val = kwargs.pop("discard_node", "")
                    if discard_val:
                        _apply_nav_discard(activity, blackboard, str(discard_val))
                tgt = kwargs.get("target") or (args[0] if args else "")
                if tgt and tgt not in activity["symbols_queried"]:
                    activity["symbols_queried"].append(str(tgt))

            session_cache = activity.setdefault("_session_read_cache", {})
            seq_now = activity.get("_session_tool_seq", 0) + 1
            activity["_session_tool_seq"] = seq_now
            cache_hit = False
            cache_key = None
            if __tname in ("read_lines", "read_file", "cargo_workspace", "inspect_rust_neighborhood"):
                cache_key = (
                    revision_before,
                    __tname,
                    json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True, default=str),
                )
                prev_entry = session_cache.get(cache_key)
                if prev_entry is not None and (seq_now - prev_entry[0]) <= 4:
                    cache_hit = True
                    out = (
                        f"[Duplicate call skipped — identical {__tname} output from {seq_now - prev_entry[0]} "
                        f"step(s) ago at revision {revision_before} is already in your recent messages.]"
                    )
            if not cache_hit and __tname in ("read_lines", "read_file"):
                # Range-containment dedup: a previous read of the same file may already cover
                # the requested line range. Re-reading it wastes a call and context window.
                req_path = _norm_locate_node(str(kwargs.get("path") or (args[0] if args else "")))
                req_start = kwargs.get("start_line")
                req_end = kwargs.get("end_line")
                if req_path:
                    covered = _find_covering_read(
                        activity.get("_session_read_ranges"), req_path, req_start, req_end, revision_before
                    )
                    if covered is not None:
                        prev_start, prev_end, prev_rev, prev_seq = covered
                        cache_hit = True
                        out = (
                            f"[Duplicate call skipped — {req_path} range "
                            f"[{req_start if req_start is not None else 1}, {req_end if req_end is not None else 'end'}] "
                            f"was already read {seq_now - prev_seq} step(s) ago as "
                            f"[{prev_start}, {prev_end}] at revision {prev_rev}. "
                            "Use the content already in your context instead of re-reading it.]"
                        )

            if role == "verifier" and __tname == "verifier_probe" and len(activity.get("probe_results") or []) >= 6:
                return json.dumps({
                    "status": "skipped",
                    "error": "Verifier probe cap (6) reached for this QA round; call submit_qa_decision now using gathered evidence.",
                })

            if not cache_hit:
                out = __fn(*args, **kwargs)
                if cache_key is not None and isinstance(out, str) and not out.startswith("Error") and '"error"' not in out[:60]:
                    session_cache[cache_key] = (seq_now, True)
            if coordinator:
                evidence_id = coordinator.observe(__tname, arguments, out, revision_before)
                if evidence_id and isinstance(out, str):
                    if __tname in ("cargo_check", "cargo_test"):
                        result = json.loads(out)
                        result["candidate_evidence_id"] = evidence_id
                        out = json.dumps(result, ensure_ascii=False)
                    else:
                        out += f"\n[Coordinator execution evidence: {evidence_id}, revision={state._revision}]"

            if isinstance(out, str):
                if __tname in ("read_lines", "read_file"):
                    p = str(kwargs.get("path") or (args[0] if args else ""))
                    if not cache_hit and p and not out.startswith("Error"):
                        _record_read_range(
                            activity, p, kwargs.get("start_line"), kwargs.get("end_line"),
                            revision_before, seq_now,
                        )
                    if not cache_hit and p and not p.startswith("tests/") and "/tests/" not in p and not out.startswith("Error") and ("1: " in out[:40] or (":" in out[:12] and "\n" in out)):
                        keep_shared = True
                        if role == "navigator":
                            keep_shared, _ = _update_nav_frontier(
                                activity, blackboard, state, __tname, p, p, out, cache_hit,
                            )
                        if keep_shared:
                            s_l = kwargs.get("start_line")
                            e_l = kwargs.get("end_line")
                            key = f"{p}:{s_l}-{e_l}" if (s_l is not None or e_l is not None) else p
                            _store_excerpt_with_priority(
                                activity["read_excerpts"],
                                key,
                                out[:4800],
                                limit=10,
                                priority_paths=_priority_paths_from_blackboard(blackboard),
                            )
                elif __tname == "inspect_rust_neighborhood":
                    tgt = str(kwargs.get("target") or (args[0] if args else ""))
                    if not cache_hit and tgt and '"error"' not in out[:60]:
                        keep_shared = True
                        nav_hint = ""
                        if role == "navigator":
                            keep_shared, nav_hint = _update_nav_frontier(
                                activity, blackboard, state, __tname, "", tgt, out, cache_hit,
                            )
                        if keep_shared:
                            note_cap = 2200 if '"slice_text"' in out else 1200
                            activity["ckg_notes"][tgt] = out[:note_cap]
                        if nav_hint:
                            out += nav_hint
                elif __tname in ("edit_file", "write_file", "revert_file", "write_regression_test"):
                    session_cache.clear()
                    activity.pop("_session_read_ranges", None)
                    if __tname in ("edit_file", "write_file", "revert_file"):
                        p = str(kwargs.get("path") or (args[0] if args else ""))
                        if p and blackboard is not None:
                            _invalidate_cached_path(blackboard, activity, p)
                elif role == "verifier" and __tname == "verifier_probe" and out.lstrip().startswith("{"):
                    try:
                        probe_obj = json.loads(out)
                        if isinstance(probe_obj, dict):
                            activity.setdefault("probe_results", []).append(probe_obj)
                    except Exception:
                        pass
                    if len(activity.get("probe_results") or []) >= 4:
                        out += (
                            "\n[Verifier pacing notice: 4+ verifier_probe runs completed; consolidate any remaining "
                            "assertions into at most 1 final probe or call submit_qa_decision now.]"
                        )

            if isinstance(out, str) and __tname in ("cargo_check", "cargo_test", "edit_file", "write_file") and _is_env_dependency_blocker(out):
                hits = activity.get("env_blocker_hits", 0) + 1
                activity["env_blocker_hits"] = hits
                if blackboard is not None:
                    blackboard["environment_blocker"] = True
                if hits >= 2:
                    out += (
                        "\n[Environment Blocker Hint: Offline Cargo registry lacks this dependency version and Cargo.lock is read-only. "
                        "Do not keep toggling unavailable versions; revert unavailable Cargo.toml bumps and check Cargo.lock for an already-locked crate/version or code-level fix.]"
                    )
                if auto_escalate_on_stuck and hits >= 3:
                    raise _AutoEscalate(
                        "Repeated offline Cargo dependency/lockfile environment blocker (>=3 attempts)",
                        {"env_blocker_hits": hits, "last_output": out[-400:]},
                    )

            if isinstance(out, str):
                if role == "navigator":
                    used_stage = (_client_calls_made(client) - stage_start_calls) if stage_cap is not None else 0
                    if __tname == "write_regression_test":
                        activity["wrt_calls"] = activity.get("wrt_calls", 0) + 1
                        if activity["wrt_calls"] >= 2 and not state.reproduced() and "[Navigator pacing notice:" not in out:
                            out += (
                                "\n[Navigator pacing notice: 2+ write_regression_test attempts without clean reproduction. "
                                "Stop rewriting temporary tests and call submit_localization_bundle now so Fixer can start editing.]"
                            )
                    pacing_trigger = max(12, int((stage_cap or 32) * 0.60))
                    if used_stage >= pacing_trigger and not state.get_regression_targets() and "[Navigator pacing notice:" not in out:
                        out += (
                            f"\n[Navigator pacing notice: {pacing_trigger}+ calls used without write_regression_test yet. "
                            "Synthesize findings, create ONE temporary regression test, and call submit_localization_bundle soon.]"
                        )
                    elif state.reproduced() and __tname in ("read_file", "read_lines", "search_code", "rust_symbols", "inspect_rust_neighborhood"):
                        activity["post_repro_reads"] = activity.get("post_repro_reads", 0) + 1
                        if activity["post_repro_reads"] >= 2 and "[Navigator pacing notice:" not in out:
                            out += (
                                "\n[Navigator pacing notice: Red reproduction is already confirmed. "
                                "Call submit_localization_bundle now to preserve budget for Fixer.]"
                            )
                elif role == "fixer":
                    if __tname in _READ_ONLY_BROWSE_TOOLS:
                        activity["read_only_streak"] = activity.get("read_only_streak", 0) + 1
                        cur_api_call = _client_calls_made(client)
                        if cur_api_call > 0:
                            if activity.get("_last_read_only_api_call") != cur_api_call:
                                activity["_last_read_only_api_call"] = cur_api_call
                                activity["read_only_turns"] = activity.get("read_only_turns", 0) + 1
                        else:
                            activity["read_only_turns"] = (activity["read_only_streak"] + 1) // 2
                    elif __tname in _PROGRESS_ACTION_TOOLS:
                        activity["read_only_streak"] = 0
                        activity["read_only_turns"] = 0
                        activity["_last_read_only_api_call"] = None
                    if __tname in ("edit_file", "write_file") and not out.startswith("Error"):
                        if _extract_selected_source_paths(state):
                            activity["reg_write_streak"] = 0
                        if not coordinator:
                            activity["edits_since_check"] = activity.get("edits_since_check", 0) + 1
                            if activity["edits_since_check"] >= 4:
                                out += (
                                    "\n[Pacing notice: 4+ source edits made without running cargo_check or cargo_test. "
                                    "Run cargo_check or cargo_test now to catch compiler/test errors early.]"
                                )
                    elif __tname in ("cargo_check", "cargo_test"):
                        if not coordinator:
                            activity["edits_since_check"] = 0
                        if len(getattr(state, "_passed_regressions", set())) > activity.get("last_passed_reg_count", 0):
                            activity["reg_write_streak"] = 0
                            activity["last_passed_reg_count"] = len(getattr(state, "_passed_regressions", set()))
                    elif __tname == "write_regression_test":
                        prev_passed = len(getattr(state, "_passed_regressions", set()))
                        activity["reg_write_streak"] = activity.get("reg_write_streak", 0) + 1
                        activity["reg_write_total"] = activity.get("reg_write_total", 0) + 1
                        if prev_passed > activity.get("last_passed_reg_count", 0):
                            activity["reg_write_streak"] = 0
                        activity["last_passed_reg_count"] = prev_passed
                        if activity["reg_write_streak"] >= 2 or (activity["reg_write_total"] >= 3 and not state.reproduced()):
                            out += (
                                "\n[Pacing notice: multiple write_regression_test edits without passing; "
                                "stop rewriting temporary tests, proceed with production edits and existing crate tests (or record unreproduced_reason).]"
                            )
                    streak = activity.get("read_only_streak", 0)
                    ro_turns = activity.get("read_only_turns", 0)
                    if __tname in _READ_ONLY_BROWSE_TOOLS and (ro_turns >= 5 or streak >= 16):
                        out += (
                            f"\n[Pacing warning: {ro_turns} consecutive read-only turn(s) ({streak} browse calls) without edits or Cargo checks. "
                            "Apply a concrete edit, run cargo_check/cargo_test, or submit now.]"
                        )

            if auto_escalate_on_stuck and role == "fixer":
                streak = activity.get("read_only_streak", 0)
                ro_turns = activity.get("read_only_turns", 0)
                if (ro_turns >= 7 or streak >= 22) and int((blackboard or {}).get("replan_count") or 0) < 1:
                    raise _AutoEscalate(
                        f"Fixer read-only exploration stalled ({ro_turns} consecutive read-only turns, {streak} browse calls without edits or Cargo checks); synthesize a concrete minimal edit step",
                        {"read_only_turns": ro_turns, "read_only_streak": streak},
                    )
                no_src_edits = not _extract_selected_source_paths(state)
                reg_streak = activity.get("reg_write_streak", 0)
                if (not coordinator and reg_streak >= 6) or (no_src_edits and reg_streak >= 3):
                    raise _AutoEscalate(
                        f"Repeated temporary regression test rewrites without progress ({reg_streak} attempts)",
                        {"reg_write_streak": reg_streak, "has_source_edits": not no_src_edits},
                    )
            if auto_escalate_on_stuck and __tname in ("cargo_check", "cargo_test"):
                stuck = state.stuck_status()
                if stuck["compile_repeats"] >= 3 or stuck["test_repeats"] >= 3:
                    raise _AutoEscalate(
                        f"Repeated identical {'compiler' if stuck['compile_repeats'] >= 3 else 'test'} failure (>=3 revisions)",
                        stuck,
                    )
            return out

        selected.append(_clone_tool_with_func(t_obj, _wrapped))

    selected.extend(handoff_tools)
    return selected


def _make_guarded_llm(
    chat_model_factory: Any,
    model: str,
    api_key: str,
    base_url: str | None,
    client: Any,
    compress_fn: Any,
    role: str,
    start_calls: int,
    stage_cap: int | None,
    reserve_floor: int,
    latest_msgs_ref: dict[str, Any] | None = None,
    handoff_holder: dict[str, Any] | None = None,
):
    llm = chat_model_factory(
        model=model, api_key=api_key, base_url=base_url,
        temperature=0, timeout=180, max_retries=3, http_client=client,
    )
    if hasattr(llm, "bind_tools") and callable(getattr(llm, "bind_tools")):
        orig_bind = llm.bind_tools

        def _guarded_bind(*args, **kwargs):
            bound = orig_bind(*args, **kwargs)

            def _guard_and_compress(msgs):
                if latest_msgs_ref is not None:
                    latest_msgs_ref["msgs"] = msgs
                if role == "fixer" and handoff_holder and handoff_holder.get("done"):
                    raise _repair_units.UnitBoundary("Structured handoff reached")
                used = _client_calls_made(client) - start_calls
                if stage_cap is not None and used >= stage_cap:
                    raise _StageBudgetReached(role, used, stage_cap)
                rem = _client_remaining_calls(client)
                if reserve_floor > 0 and rem is not None and rem <= reserve_floor:
                    raise _StageReserveReached(role, rem, reserve_floor)
                return compress_fn(msgs)

            return RunnableLambda(_guard_and_compress) | bound

        try:
            object.__setattr__(llm, "bind_tools", _guarded_bind)
        except Exception:
            pass
    return llm


def _is_system_message(msg: Any) -> bool:
    return getattr(msg, "type", None) == "system" or (
        isinstance(msg, dict) and msg.get("role") == "system"
    )


def _strip_system_messages(msgs: Any) -> list[Any]:
    if not isinstance(msgs, list):
        return []
    return [m for m in msgs if not _is_system_message(m)]


def _bound_slice_history(msgs: Any, max_messages: int = 12) -> list[Any]:
    """Keep a bounded, tool-call-aligned tail when continuing Fixer across unit slices."""
    cleaned = _strip_system_messages(msgs)
    if not cleaned:
        return []
    if len(cleaned) > max_messages:
        start = len(cleaned) - max_messages
        while start < len(cleaned):
            m = cleaned[start]
            m_type = getattr(m, "type", None)
            m_role = m.get("role") if isinstance(m, dict) else None
            if m_type == "tool" or m_role == "tool":
                start += 1
                continue
            break
        cleaned = cleaned[start:]
    folded: list[Any] = []
    cutoff = max(0, len(cleaned) - 2)
    for idx, m in enumerate(cleaned):
        m_type = getattr(m, "type", None)
        m_role = m.get("role") if isinstance(m, dict) else None
        is_user = (m_type == "human") or (m_role == "user")
        content = getattr(m, "content", None) if not isinstance(m, dict) else m.get("content")
        if idx < cutoff and is_user and isinstance(content, str) and len(content) > 600:
            head = content.splitlines()[0][:140]
            summary = f"[earlier prompt omitted ({len(content)} chars): {head}]"
            folded.append({**m, "content": summary} if isinstance(m, dict) else {"role": "user", "content": summary})
            continue
        folded.append(m)
    return folded


def _run_role_agent(
    role: str,
    system_prompt: str,
    user_prompt: str,
    role_tools: list[Any],
    holder: dict[str, Any],
    *,
    model: str,
    api_key: str,
    base_url: str | None,
    client: Any,
    trace: Any,
    compress_fn: Any,
    create_agent_fn: Any,
    chat_model_factory: Any,
    role_callback_cls: Any,
    stage_cap: int | None,
    reserve_floor: int = 0,
    attempt: int = 1,
    max_continuations: int = 2,
    continuation_fn: Any = None,
    handoff_only_tools: list[Any] | None = None,
    wrapup_prompt: str | None = None,
    wrapup_context_builder: Any = None,
    history: list[Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Execute one bounded sub-agent role with clean context, forced handoff wrap-up, and shared TraceHTTPClient."""
    start_calls = _client_calls_made(client)
    started_at = time.perf_counter()
    if trace:
        trace.record("stage_start", agent_role=role, attempt=attempt, stage_cap=stage_cap, calls_made_start=start_calls)

    latest_msgs_ref: dict[str, Any] = {"msgs": None}
    explore_cap = (stage_cap - 1) if (handoff_only_tools and stage_cap is not None and stage_cap >= 2) else stage_cap

    llm = _make_guarded_llm(
        chat_model_factory, model, api_key, base_url, client, compress_fn,
        role, start_calls, explore_cap, reserve_floor, latest_msgs_ref=latest_msgs_ref,
        handoff_holder=holder,
    )
    agent = create_agent_fn(model=llm, tools=role_tools, system_prompt=system_prompt)
    import sys
    config: dict[str, Any] = {"recursion_limit": sys.maxsize}
    if trace:
        cb = role_callback_cls(trace, role=role, attempt=attempt) if role_callback_cls else trace
        config["callbacks"] = [cb]

    messages = (_strip_system_messages(compress_fn(history)) if history else []) + [{"role": "user", "content": user_prompt}]
    outcome = "completed"
    try:
        try:
            for step in range(max_continuations + 1):
                result = agent.invoke({"messages": messages}, config=config)
                if isinstance(result, dict) and isinstance(result.get("messages"), list):
                    latest_msgs_ref["msgs"] = result["messages"]
                if holder.get("done"):
                    break
                if step >= max_continuations or not isinstance(result, dict) or not isinstance(result.get("messages"), list):
                    outcome = "no_handoff"
                    break
                cont_msg = continuation_fn(role, step) if continuation_fn else (
                    f"Complete your role ({role}) now by calling your structured handoff tool."
                )
                messages = _strip_system_messages(compress_fn(result["messages"])) + [{"role": "user", "content": cont_msg}]
        except _StageBudgetReached as exc:
            outcome = "stage_cap_reached"
            if trace:
                trace.record("stage_cap", agent_role=role, used=exc.used, cap=exc.cap)
        except _StageReserveReached as exc:
            outcome = "reserve_reached"
            if trace:
                trace.record("stage_reserve", agent_role=role, remaining=exc.remaining, reserve=exc.reserve)
        except _AutoEscalate as exc:
            outcome = "auto_escalate"
            holder["done"] = True
            holder["payload"] = {"action": "escalate", "reason": exc.reason, "detail": exc.detail}
        except _repair_units.UnitBoundary as exc:
            outcome = "unit_boundary"
            if not holder.get("done"):
                holder["payload"] = {"action": "unit_boundary", "reason": str(exc)}

        if (
            not holder.get("done")
            and handoff_only_tools
            and outcome in ("stage_cap_reached", "no_handoff")
        ):
            base_msgs = latest_msgs_ref["msgs"] or messages
            base_wrap_msg = wrapup_prompt or f"Exploration budget reached. Call your structured handoff tool for {role} IMMEDIATELY."
            for wrap_try in range(2):
                rem = _client_remaining_calls(client)
                if rem is not None and (rem <= reserve_floor or (wrap_try > 0 and rem <= reserve_floor + 1)):
                    break
                if wrap_try > 0 and trace:
                    trace.record("wrapup_retry", agent_role=role, attempt=attempt)
                wrap_start = _client_calls_made(client)
                wrap_llm = _make_guarded_llm(
                    chat_model_factory, model, api_key, base_url, client, compress_fn,
                    role, wrap_start, 1, reserve_floor,
                )
                wrap_agent = create_agent_fn(model=wrap_llm, tools=handoff_only_tools, system_prompt=system_prompt)
                msg_now = (
                    base_wrap_msg
                    if wrap_try == 0
                    else (
                        f"Your previous handoff tool call for {role} failed JSON parsing or did not invoke the tool. "
                        "Call the handoff tool NOW with short, valid JSON (keep every description <= 200 chars, no long quotes)."
                    )
                )
                wrap_input = (
                    wrapup_context_builder(base_msgs, msg_now)
                    if callable(wrapup_context_builder)
                    else _strip_system_messages(compress_fn(base_msgs)) + [{"role": "user", "content": msg_now}]
                )
                try:
                    wrap_agent.invoke({"messages": wrap_input}, config=config)
                except (_StageBudgetReached, _StageReserveReached):
                    pass
                except RuntimeError as exc:
                    if "Model API call limit reached" not in str(exc):
                        raise
                if holder.get("done"):
                    outcome = "completed"
                    break
    finally:
        holder["history"] = _strip_system_messages(latest_msgs_ref["msgs"] or messages)
        if trace:
            trace.record(
                "stage_end",
                agent_role=role,
                attempt=attempt,
                outcome=outcome,
                calls_used=_client_calls_made(client) - start_calls,
                elapsed_seconds=round(time.perf_counter() - started_at, 3),
            )

    return holder.get("payload"), outcome


def _run_scheduled_fixer(system_prompt, user_prompt, role_tools, holder, *, coordinator,
                         allow_escalate, **kwargs):
    """Continue the repair conversation across unit checks within one attempt budget."""
    client = kwargs["client"]
    start = _client_calls_made(client)
    total_cap = kwargs.pop("stage_cap")
    history = kwargs.pop("history", None)
    slices = idle_slices = no_handoff_slices = 0
    max_slices = min(total_cap, 12) if total_cap is not None else 12
    feedback = ""
    injected_digests: dict[str, str] = {}
    last_diff_digest = ""
    while True:
        used = max(_client_calls_made(client) - start, slices)
        if total_cap is not None and used >= total_cap:
            return None, "stage_cap_reached"
        unit = coordinator.select()
        if not unit and not coordinator.all_done():
            return {"action": "escalate", "reason": "No dependency-closed repair unit is ready"}, "unit_blocked"
        holder.update(done=False, payload=None)
        remaining_cap = total_cap - used if total_cap is not None else None
        slice_cap = remaining_cap
        current_ctx = ""
        if slices:
            paths = (unit["paths"] if unit else [p.as_posix() for p in coordinator.state.changed_paths()])
            file_blocks: list[str] = []
            for path in paths[:6]:
                p = coordinator.state.root / path
                if p.is_file():
                    raw_txt = p.read_text(encoding="utf-8", errors="replace")
                    dig = hashlib.sha256(raw_txt.encode("utf-8", errors="replace")).hexdigest()[:16]
                    if injected_digests.get(path) != dig:
                        injected_digests[path] = dig
                        file_blocks.append(f"\n{path}:\n{raw_txt[:1800]}\n")
            diff_scope = set(paths) | (unit.get("touched", set()) if unit else set())
            diff_paths = [p for p in coordinator.state.changed_paths() if p.as_posix() in diff_scope]
            diff = coordinator.state.build_patch(diff_paths) if diff_paths else "(No changes in this unit yet)"
            diff_dig = hashlib.sha256(diff.encode("utf-8", errors="replace")).hexdigest()[:16]
            diff_block = ""
            if diff_dig != last_diff_digest:
                last_diff_digest = diff_dig
                diff_block = "\nCurrent unit diff:\n" + diff[:3500]
            if file_blocks or diff_block:
                current_ctx = (
                    ("\nCURRENT modified source excerpts (unchanged files omitted):\n" + "".join(file_blocks)[:5000] if file_blocks else "")
                    + diff_block
                )
            else:
                current_ctx = "\n(Unit files and diff unchanged since previous slice.)"
        policy = getattr(coordinator, "candidate_policy", None)
        base_prompt = (
            f"Continue repair on unit '{unit['unit_id']}'.\n" if unit else "Continue final repair and verification.\n"
        ) if (slices >= 1 and history) else user_prompt
        prompt = base_prompt + coordinator.prompt() + (policy.prompt() if policy else "") + current_ctx + "\nCoordinator feedback:\n" + feedback
        revision_before = coordinator.state._revision
        done_before = sum(u["status"] in {"verified", "completed_unverified"} for u in coordinator.units)
        payload, outcome = _run_role_agent(
            "fixer", system_prompt, prompt, role_tools, holder, stage_cap=slice_cap, history=history, **kwargs,
        )
        history = _bound_slice_history(holder.get("history") or history)
        slices += 1
        action = (payload or {}).get("action")
        no_handoff_slices = (no_handoff_slices + 1) if (outcome == "no_handoff" and not action) else 0
        if action == "qa":
            return payload, outcome
        if policy:
            policy.repeated_test_failure()
        if action == "escalate" or outcome == "reserve_reached":
            coordinator.state.reset_stuck_counters()
            return payload, outcome
        if coordinator.active:
            # Check at closed units and bounded exploration/edit boundaries.
            # Never mark an incomplete/coupled unit finished on compile alone.
            active = coordinator._unit(coordinator.active)
            changed = bool(coordinator.delta_paths(active))
            if changed or action in ("unit_complete", "qa"):
                ok, feedback = coordinator.verify(complete=action in ("unit_complete", "qa"),
                                                   summary=(payload or {}).get("summary", ""))
                if action == "qa" and ok and coordinator.all_done():
                    return payload, outcome
                if policy:
                    policy.repeated_test_failure()
                stuck = coordinator.state.stuck_status()
                if not ok and active.get("refuted_by") and allow_escalate:
                    return {
                        "action": "escalate",
                        "reason": f"Repair unit '{active['unit_id']}' refuted ({active['refuted_by']}): {feedback[-1200:]}",
                        "detail": stuck,
                    }, "unit_blocked"
                if not ok and action != "unit_complete" and allow_escalate and (stuck["compile_repeats"] >= 3 or stuck["test_repeats"] >= 3):
                    return {"action": "escalate", "reason": "Repeated unit verification failure: " + feedback,
                            "detail": stuck}, "unit_blocked"
            else:
                coordinator.steps = coordinator.unchecked_edits = 0
                feedback = "No edits since unit start. Implement current unit from supplied excerpts or escalate with a concrete blocker."
        else:
            feedback = "All units checked. Perform final regression/existing-test verification and call submit_for_qa."
        progressed = (coordinator.state._revision != revision_before
                      or sum(u["status"] in {"verified", "completed_unverified"} for u in coordinator.units) > done_before)
        idle_slices = 0 if progressed else idle_slices + 1
        lock_rep = (
            coordinator.state.locked_regression_report()
            if (not progressed and allow_escalate and hasattr(coordinator.state, "locked_regression_report"))
            else {}
        )
        if lock_rep.get("violations") and lock_rep.get("locked") and not coordinator.state.verified():
            reason = "Fixer hit Red-phase lock violation(s) without progress; inspect locked oracle and release/replan if wrong. " + feedback[-1200:]
            return {"action": "escalate", "reason": reason}, "unit_blocked"
        if no_handoff_slices >= 2:
            reason = "Two consecutive Fixer slices ended without a structured handoff (`no_handoff`). " + feedback[-1200:]
            if allow_escalate:
                return {"action": "escalate", "reason": reason}, "unit_blocked"
            return None, "stage_cap_reached"
        if slices >= max_slices:
            reason = f"Fixer reached {slices} slices without completing QA handoff. " + feedback[-1200:]
            if allow_escalate:
                return {"action": "escalate", "reason": reason}, "unit_blocked"
            return None, "stage_cap_reached"
        if idle_slices >= 2:
            reason = "Two bounded Fixer slices without implementation/verification progress. " + feedback[-1800:]
            if allow_escalate:
                return {"action": "escalate", "reason": reason}, "unit_blocked"
            return None, "stage_cap_reached"
        rem = _client_remaining_calls(client)
        if rem is not None and rem <= kwargs.get("reserve_floor", 0):
            return None, "reserve_reached"


def _feature_sha256(value: Any) -> tuple[bool, str | None, int]:
    if value is None:
        return False, None, 0
    if isinstance(value, str):
        present = bool(value.strip())
        raw = value
    elif isinstance(value, bool):
        present = True
        raw = "true" if value else "false"
    elif isinstance(value, (int, float)):
        present = True
        raw = str(value)
    else:
        present = bool(value)
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16] if present else None
    return present, digest, len(raw)


def _feature_meta(
    value: Any,
    *,
    consumers: list[str] | None = None,
    prompt_char_len: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    present, digest, char_len = _feature_sha256(value)
    meta: dict[str, Any] = {
        "present": present,
        "sha256": digest,
        "char_len": char_len,
    }
    if isinstance(value, (list, dict)):
        meta["count"] = len(value)
    if consumers is not None:
        meta["consumers"] = list(consumers)
    if prompt_char_len is not None:
        meta["prompt_char_len"] = int(prompt_char_len)
    if extra:
        meta.update(extra)
    return meta


def _record_handoff_snapshot(
    trace: Any,
    *,
    stage: str,
    from_role: str,
    to_role: str,
    attempt: int,
    features: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    if not trace:
        return
    payload: dict[str, Any] = {
        "stage": stage,
        "from_role": from_role,
        "to_role": to_role,
        "attempt": int(attempt),
        "features": features,
    }
    if extra:
        payload.update(extra)
    trace.record("handoff_feature_snapshot", **payload)


def _build_issue_contract_features(issue: str, issue_contract: dict[str, Any]) -> dict[str, Any]:
    req_syms = list(issue_contract.get("requested_symbols") or [])
    new_apis = list(issue_contract.get("new_api_candidates") or [])
    ref_files = list(issue_contract.get("referenced_files") or [])
    exp_excerpt = issue_contract.get("expected_result_excerpt") or ""
    signals = dict(issue_contract.get("signals") or {})
    return {
        "issue_text": _feature_meta(issue or "", consumers=["navigator", "suggester", "fixer", "verifier"], prompt_char_len=len(issue or "")),
        "requested_symbols": _feature_meta(req_syms, consumers=["navigator", "suggester", "fixer", "verifier"], extra={"items": req_syms[:20]}),
        "new_api_candidates": _feature_meta(new_apis, consumers=["navigator", "suggester", "fixer", "verifier"], extra={"items": new_apis[:10]}),
        "referenced_files": _feature_meta(ref_files, consumers=["navigator", "suggester", "fixer", "verifier"], extra={"items": ref_files[:10]}),
        "expected_result_excerpt": _feature_meta(exp_excerpt, consumers=["navigator", "suggester", "fixer", "verifier"]),
        "issue_signals": _feature_meta(signals, consumers=["router", "suggester", "verifier"], extra={"signals": signals}),
    }


def _build_localization_features(
    blackboard: dict[str, Any],
    state: Any,
    *,
    repro_contents: str = "",
) -> dict[str, Any]:
    loc = blackboard.get("localization") or {}
    chains = list(loc.get("candidate_chains") or [])
    distinct_files: list[str] = []
    root_candidates: list[dict[str, str]] = []
    node_count = 0
    for ch in chains:
        for node in ch.get("nodes") or []:
            node_count += 1
            p = str(node.get("path") or "")
            if p and p not in distinct_files:
                distinct_files.append(p)
            nrole = str(node.get("role") or "").strip().lower()
            if nrole in ("root_candidate", "modify"):
                root_candidates.append({"path": p, "symbol": str(node.get("symbol") or ""), "vis": str(node.get("vis") or "unknown")})
    repro_meta = loc.get("repro_meta") or {}
    repro_targets = list(repro_meta.get("targets") or [])
    shared_reads = blackboard.get("shared_read_excerpts") or {}
    shared_ckg = blackboard.get("shared_ckg_notes") or {}
    downstream = list(blackboard.get("downstream_dependents") or [])
    req_apis = list(loc.get("requested_apis") or [])
    repro_status = str(loc.get("reproduction_status") or "not_reproduced")
    return {
        "localization_summary": _feature_meta(loc.get("summary") or "", consumers=["suggester", "fixer"]),
        "candidate_chains": _feature_meta(
            chains,
            consumers=["router", "suggester", "fixer"],
            extra={
                "chain_count": len(chains),
                "node_count": node_count,
                "distinct_files": distinct_files[:15],
                "root_candidates": root_candidates[:10],
                "ckg_suggested_count": len(loc.get("ckg_suggested_chains") or []),
            },
        ),
        "requested_apis": _feature_meta(req_apis, consumers=["suggester", "fixer"], extra={"items": req_apis[:20]}),
        "needs_architecture_planning": _feature_meta(
            bool(loc.get("needs_architecture_planning")),
            consumers=["router"],
            extra={"value": bool(loc.get("needs_architecture_planning"))},
        ),
        "reproduction_status": _feature_meta(
            repro_status,
            consumers=["router", "suggester", "fixer"],
            extra={
                "status": repro_status,
                "target_count": len(repro_targets),
                "red_verified_count": sum(1 for t in repro_targets if t.get("red_verified")),
                "clean_red_count": sum(1 for t in repro_targets if t.get("clean_red")),
                "in_module_count": sum(1 for t in repro_targets if t.get("is_in_module")),
            },
        ),
        "repro_test_contents": _feature_meta(repro_contents, consumers=["suggester", "fixer", "verifier"]),
        "shared_read_excerpts": _feature_meta(
            shared_reads,
            consumers=["suggester", "fixer"],
            extra={"keys": list(shared_reads.keys())[:14]},
        ),
        "shared_ckg_notes": _feature_meta(
            shared_ckg,
            consumers=["suggester", "fixer"],
            extra={"targets": list(shared_ckg.keys())[:8]},
        ),
        "downstream_dependents": _feature_meta(downstream, consumers=["fixer", "verifier"], extra={"items": downstream[:15]}),
        "navigator_notes": _feature_meta(loc.get("notes") or "", consumers=["suggester", "fixer"]),
        "env_blocker": _feature_meta(
            bool(blackboard.get("environment_blocker", False)),
            consumers=["router", "suggester", "fixer"],
            extra={"value": bool(blackboard.get("environment_blocker", False))},
        ),
    }


def _build_repair_plan_features(plan: dict[str, Any] | None, escalations: list[dict[str, Any]]) -> dict[str, Any]:
    plan = plan or {}
    edits = list(plan.get("ordered_edits") or [])
    invariants = list(plan.get("rust_invariants") or [])
    api_checklist = list(plan.get("api_checklist") or [])
    ver_targets = list(plan.get("verification_targets") or [])
    forbidden = list(plan.get("forbidden_edits") or [])
    return {
        "selected_chain_id": _feature_meta(plan.get("selected_chain_id") or "", consumers=["fixer"], extra={"value": plan.get("selected_chain_id") or ""}),
        "arbitration_rationale": _feature_meta(plan.get("arbitration_rationale") or "", consumers=["fixer"]),
        "ordered_edits": _feature_meta(
            edits,
            consumers=["fixer"],
            extra={
                "files": [str(e.get("file") or "") for e in edits[:10]],
                "symbols": [str(e.get("symbol") or "") for e in edits[:10]],
                "actions": [str(e.get("action") or "") for e in edits[:10]],
            },
        ),
        "rust_invariants": _feature_meta(invariants, consumers=["fixer"]),
        "api_checklist": _feature_meta(api_checklist, consumers=["fixer"], extra={"items": api_checklist[:15]}),
        "verification_targets": _feature_meta(ver_targets, consumers=["fixer"], extra={"items": ver_targets[:15]}),
        "forbidden_edits": _feature_meta(forbidden, consumers=["fixer"]),
        "escalation_history": _feature_meta(escalations, consumers=["suggester", "fixer"]),
    }


def _build_fixer_handoff_features(
    state: Any,
    blackboard: dict[str, Any],
    *,
    det_qa: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        selected = _extract_selected_source_paths(state) if hasattr(state, "changed_paths") else []
    except Exception:
        selected = []
    selected_strs = [p.as_posix() for p in selected]
    stuck = state.stuck_status() if hasattr(state, "stuck_status") else {}
    verified_flag = bool(state.verified()) if hasattr(state, "verified") else False
    repro_clean_flag = bool(state.reproduced_cleanly()) if hasattr(state, "reproduced_cleanly") else False
    missing_steps = state.missing_verification_steps() if hasattr(state, "missing_verification_steps") else ""
    passed_regs = sorted(f"{k[0].as_posix()}::{k[1]}" for k in (getattr(state, "_passed_regressions", set()) or set()))
    exec_targets = list(getattr(state, "_executed_test_targets", []) or [])
    err_codes = [
        e.get("code")
        for e in (stuck.get("last_check_errors") or [])
        if isinstance(e, dict) and e.get("code")
    ]
    failed_tests = list((stuck.get("last_test_failure") or {}).get("failed_tests") or [])
    patch_bytes = 0
    if det_qa and isinstance(det_qa.get("hygiene"), dict):
        patch_bytes = len((det_qa["hygiene"].get("patch") or "").encode("utf-8"))

    features: dict[str, Any] = {
        "changed_files": _feature_meta(
            selected_strs,
            consumers=["qa", "verifier"],
            extra={"paths": selected_strs[:20], "patch_bytes": patch_bytes},
        ),
        "regression_verification": _feature_meta(
            {
                "verified": verified_flag,
                "reproduced_cleanly": repro_clean_flag,
                "passed_regressions": passed_regs,
                "executed_targets_count": len(exec_targets),
                "missing": missing_steps,
            },
            consumers=["qa", "verifier"],
            extra={
                "verified": verified_flag,
                "reproduced_cleanly": repro_clean_flag,
                "passed_count": len(passed_regs),
                "executed_targets_count": len(exec_targets),
            },
        ),
        "stuck_status": _feature_meta(
            stuck,
            consumers=["router", "suggester"],
            extra={
                "compile_repeats": int(stuck.get("compile_repeats", 0) or 0),
                "test_repeats": int(stuck.get("test_repeats", 0) or 0),
                "error_codes": err_codes[:5],
                "failed_tests": failed_tests[:5],
            },
        ),
        "env_blocker": _feature_meta(
            bool(blackboard.get("environment_blocker", False)),
            consumers=["router", "suggester"],
            extra={"value": bool(blackboard.get("environment_blocker", False))},
        ),
    }

    if det_qa is not None:
        hygiene = det_qa.get("hygiene") or {}
        det_summary = {
            "ok": bool(det_qa.get("ok")),
            "reason": str(det_qa.get("reason") or "")[:240],
            "missing_contract_apis": list(det_qa.get("missing_contract_apis") or [])[:10],
            "added_inline_tests_count": len(det_qa.get("added_inline_tests") or []),
            "modified_inline_tests_count": len(det_qa.get("modified_inline_tests") or []),
            "doctest_shifts": list(hygiene.get("doctest_shifts") or [])[:8],
            "doctest_status": str(det_qa.get("doctest_status") or "not_run")[:120],
            "existing_test_failures_count": len(det_qa.get("existing_test_failures") or []),
            "untouched_referenced_files": list(det_qa.get("untouched_referenced_files") or [])[:8],
            "static_manifest_tests": list(det_qa.get("static_manifest_tests") or [])[:6],
            "untested_integration_targets_count": len(det_qa.get("untested_integration_targets") or []),
            "added_dbg_lines_count": len(hygiene.get("added_dbg_lines") or []),
            "scratch_files_count": len(hygiene.get("scratch_files") or []),
        }
        features["deterministic_qa"] = _feature_meta(det_summary, consumers=["verifier", "fixer"], extra=det_summary)
    return features


def _build_verifier_handoff_features(ver_payload: dict[str, Any] | None) -> dict[str, Any]:
    ver_payload = ver_payload or {}
    missing = list(ver_payload.get("missing_requirements") or [])
    objections = list(ver_payload.get("objections") or [])
    conflicts = list(ver_payload.get("plan_conflicts") or [])
    return {
        "qa_summary": _feature_meta(ver_payload.get("summary") or "", consumers=["fixer", "submission"]),
        "missing_requirements": _feature_meta(missing, consumers=["fixer"], extra={"items": missing[:10]}),
        "objections": _feature_meta(objections, consumers=["fixer"], extra={"items": [str(x)[:160] for x in objections[:8]]}),
        "plan_consistency": _feature_meta(ver_payload.get("plan_consistency") or "not_checked", consumers=["fixer", "submission"],
                                          extra={"value": ver_payload.get("plan_consistency") or "not_checked"}),
        "plan_conflicts": _feature_meta(conflicts, consumers=["fixer"], extra={"items": conflicts[:10]}),
    }


def _record_plan_consistency_audit(trace: Any, blackboard: dict[str, Any], patch: str,
                                   payload: dict[str, Any] | None, *, attempt: int, outcome: str) -> None:
    if not trace:
        return
    payload = payload or {}
    trace.record(
        "plan_consistency_audit", attempt=attempt, outcome=outcome,
        status=payload.get("plan_consistency") or "not_checked",
        conflicts=list(payload.get("plan_conflicts") or []),
        plan=_feature_meta(blackboard.get("repair_plan")), patch=_feature_meta(patch),
    )


def _format_qa_repair_feedback(payload: dict[str, Any] | None, *, round_number: int) -> str:
    """Turn a Verifier rejection into an explicit, actionable Fixer checklist."""
    payload = payload or {}
    objections = [str(item) for item in (payload.get("objections") or [])]
    missing = [str(item) for item in (payload.get("missing_requirements") or [])]
    conflicts = [str(item) for item in (payload.get("plan_conflicts") or [])]
    lines = [
        f"Verifier rejected the candidate patch on QA round {round_number}.",
        "Do not resubmit the same diff. Inspect the current diff, repair every applicable item below, rerun the affected verification, and submit only after the repair is reflected in the diff.",
    ]
    if objections:
        lines.append("objections (actionable):")
        lines.extend(f"- {item}" for item in objections)
    if missing:
        lines.append("missing_requirements:")
        lines.extend(f"- {item}" for item in missing)
    if conflicts:
        lines.append("plan_conflicts (informational; reconcile only if they expose an issue-contract or verification defect):")
        lines.extend(f"- {item}" for item in conflicts)
    if not objections and not missing and not conflicts:
        lines.append("The Verifier returned no structured details; inspect the complete QA summary and re-audit the candidate diff before resubmitting.")
    lines.append("If a plan item is wrong, update the implementation decision in your summary and keep the patch aligned with the issue contract and visible tests.")
    return "\n".join(lines)


def _record_consistency_blocked(trace: Any, blackboard: dict[str, Any], patch: str,
                                payload: dict[str, Any] | None, *, reason: str, attempt: int,
                                decision: str | None = None) -> None:
    """Record that a patch was emitted without a completed Verifier repair cycle."""
    payload = payload or {}
    blackboard["consistency_blocked"] = True
    blackboard["consistency_block_reason"] = reason
    if trace:
        trace.record(
            "consistency_blocked",
            reason=reason,
            attempt=attempt,
            decision=decision or payload.get("decision", "REJECT"),
            plan_consistency=payload.get("plan_consistency", "not_checked"),
            conflicts=list(payload.get("plan_conflicts") or []),
            objections=list(payload.get("objections") or []),
            missing_requirements=list(payload.get("missing_requirements") or []),
            patch=_feature_meta(patch),
        )








def _format_repro_status_for_blackboard(state: Any) -> tuple[str, dict[str, Any]]:
    targets = state.get_regression_targets()
    if not targets:
        return "not_reproduced", {"targets": []}
    target_summaries = []
    status = "not_reproduced"
    for key, info in targets.items():
        rep = state._reproduced_regressions.get(key, {})
        if rep.get("runtime_failure"):
            status = "runtime_failure"
        elif rep.get("compile_reproduction") and status == "not_reproduced":
            status = "compile_reproduction"
        target_summaries.append({
            "manifest": key[0].as_posix(),
            "name": key[1],
            "is_in_module": info.get("is_in_module", False),
            "path": info["path"].as_posix(),
            "red_verified": bool(rep.get("runtime_failure") or rep.get("compile_reproduction")),
            "clean_red": bool(rep.get("clean_red", False)),
            "failures": rep.get("failures", [])[:5],
        })
    return status, {"targets": target_summaries}


def _fixer_budget_hint(st: Any, remaining: int) -> str:
    source_changes = _extract_selected_source_paths(st)
    if st.verified() and source_changes:
        return "Verification passed -> call submit_for_qa(summary=...) immediately."
    missing = st.missing_verification_steps() if hasattr(st, "missing_verification_steps") else ""
    if not source_changes:
        return "No production edits made yet. Apply the minimal fix and run required tests before budget runs out."
    return f"Verification still pending ({missing}). Run the pending cargo_test check and call submit_for_qa(summary=...)."


def _repair_progress_signature(state: Any) -> tuple:
    changes = []
    for path in sorted(_extract_selected_source_paths(state)):
        file_path = state.root / path
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest() if file_path.is_file() else None
        changes.append((path.as_posix(), digest))
    targets = []
    for key in sorted(state.get_regression_targets()):
        target_hash = state._target_sha256(key)
        reproduced = state._reproduced_regressions.get(key) or {}
        targets.append((str(key[0]), key[1], target_hash, key in state._passed_regressions,
                        bool(reproduced.get("clean_red"))))
    return (tuple(changes), tuple(targets), state.missing_verification_steps())


_VERIFIER_TOOLS = (
    "read_lines", "read_file", "search_code", "rust_symbols",
    "inspect_rust_neighborhood", "verifier_probe",
)


def _is_valid_external_unreproduced_reason(
    reason: str,
    issue_contract: dict[str, Any] | None = None,
    *,
    state: Any = None,
    blackboard: dict[str, Any] | None = None,
    issue_text: str = "",
) -> bool:
    """Allow skipping Red reproduction only when external constraints match actual runtime/issue evidence."""
    text = (reason or "").strip()
    if len(text) < 20:
        return False
    signals = (issue_contract or {}).get("signals") or {}
    if signals.get("requests_documentation_change"):
        return True
    low = text.lower()
    if state is None and blackboard is None and not issue_text:
        external_markers = (
            "documentation", "doc-only", "rustdoc", "readme", "changelog",
            "windows", "macos", "darwin", "freebsd", "aarch64", "cross-compil",
            "target triple", "platform-specific", "os-specific",
            "network", "offline", "github", "download", "internet", "proxy", "remote",
            "tty", "interactive", "terminal", "gui", "display",
        )
        return any(marker in low for marker in external_markers)

    issue_low = (issue_text or "").lower()
    diff_low = ""
    if state is not None and hasattr(state, "build_patch") and hasattr(state, "changed_paths"):
        try:
            sel = _extract_selected_source_paths(state)
            if sel:
                diff_low = (state.build_patch(sel) or "").lower()
        except Exception:
            diff_low = ""
    evidence_low = issue_low + "\n" + diff_low

    if any(m in low for m in ("documentation", "doc-only", "rustdoc", "readme", "changelog")):
        if signals.get("mentions_documentation") or (state is not None and _documentation_only_patch(state, issue_contract or {})):
            return True

    if any(m in low for m in ("network", "offline", "github", "download", "internet", "proxy", "remote")):
        if (blackboard or {}).get("environment_blocker"):
            return True
        if state is not None:
            env_texts = [
                json.dumps(getattr(state, "_existing_test_failures", []) or [], ensure_ascii=False),
                json.dumps((state.stuck_status() or {}).get("last_test_failure") or {}, ensure_ascii=False) if hasattr(state, "stuck_status") else "",
                json.dumps(list((getattr(state, "_reproduction_notes", {}) or {}).values()), ensure_ascii=False),
            ]
            combined = "\n".join(env_texts).lower()
            if _is_env_dependency_blocker(combined) or any(t in combined for t in ("network", "could not resolve", "connection refused", "timed out")):
                return True
        if any(t in issue_low for t in ("network", "offline", "http", "https", "github", "download", "registry")):
            return True

    platform_markers = ("windows", "macos", "darwin", "freebsd", "aarch64", "cross-compil", "target triple", "platform-specific", "os-specific")
    matched_plat = [m for m in platform_markers if m in low]
    if matched_plat and (any(m in evidence_low for m in matched_plat) or "target_os" in evidence_low or "target_arch" in evidence_low or "cfg(" in diff_low):
        return True

    interactive_markers = ("tty", "interactive", "terminal", "gui", "display")
    matched_ui = [m for m in interactive_markers if m in low]
    if matched_ui and any(t in evidence_low for t in (*interactive_markers, "isatty", "termios", "crossterm", "ratatui", "stdin")):
        return True

    return False


def _changed_lines_by_file(state: Any, rels: list[str]) -> dict[str, list[int]]:
    """Map each changed Rust file to the 1-based line numbers that differ from the original."""
    originals = getattr(state, "originals", None)
    root = getattr(state, "root", None)
    if not isinstance(originals, dict) or root is None:
        return {}
    out: dict[str, list[int]] = {}
    for rel in rels:
        if not rel.endswith(".rs"):
            continue
        entry = originals.get(rel)
        if not entry or entry[0] is None:
            continue
        try:
            old_text = entry[0].decode("utf-8", errors="replace")
            new_text = (Path(root) / rel).read_text(encoding="utf-8", errors="replace")
        except (OSError, UnicodeError):
            continue
        old_lines = old_text.splitlines()
        new_lines = new_text.splitlines()
        changed: list[int] = []
        matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
        for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            changed.extend(range(j1 + 1, j2 + 1))
        if changed:
            out[rel] = changed
    return out


def _build_impact_prompt_block(
    state: Any,
    selected: list[Path] | None = None,
    *,
    chains: list[dict[str, Any]] | None = None,
) -> str:
    """Build the CKG-derived producer->consumer impact surface for the current patch."""
    paths = selected if selected is not None else _extract_selected_source_paths(state)
    rels = [p.as_posix() for p in paths] if paths else []
    if not rels:
        try:
            rels = [p.as_posix() for p in state.changed_paths()]
        except Exception:
            rels = []
    changed_by_file = _changed_lines_by_file(state, rels)
    ckg = getattr(state, "ckg", None)
    impact_lines = changed_by_file
    if not impact_lines and chains and ckg is not None and rels:
        try:
            impact_lines, _ = _localization_impact_inputs(ckg, chains, set(rels))
        except Exception:
            impact_lines = {}
    macro_notes: list[str] = []
    root = getattr(state, "root", None)
    if root is not None:
        for rel, ln_nums in changed_by_file.items():
            if not rel.endswith(".rs"):
                continue
            fpath = Path(root) / rel
            if not fpath.is_file():
                continue
            try:
                txt = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for m_name, callers in _macro_invocation_callers(txt, ln_nums, root=Path(root), rel_path=rel, ckg=ckg):
                macro_notes.append(
                    f"- {rel} modified `macro_rules! {m_name}` -> verify ALL caller variants: {', '.join(callers[:10])}"
                )
    ckg_text = ""
    if ckg is not None:
        try:
            surface = _rust_impact.build_impact_surface(
                ckg, rels, changed_lines=impact_lines or None
            )
            ckg_text = _rust_impact.format_impact_surface(surface)
        except Exception:
            ckg_text = ""
    parts: list[str] = []
    if macro_notes:
        parts.append(
            "Modified Macro Callers (verify EVERY caller variant, e.g. signed/unsigned, le/be):\n"
            + "\n".join(macro_notes)
        )
    if ckg_text:
        parts.append(
            "CKG Impact Surface (auto-derived; verify these consumers before approving):\n"
            + ckg_text
        )
    return ("\n\n".join(parts) + "\n\n") if parts else ""


def _build_red_lock_prompt_block(state: Any) -> str:
    """Report the Red-phase test lock status so the Verifier knows the oracle is immutable."""
    reporter = getattr(state, "locked_regression_report", None)
    if not callable(reporter):
        return ""
    try:
        report = reporter()
    except Exception:
        return ""
    if not report.get("locked"):
        return ""
    lines = [
        "Locked Red-phase Regression Test(s) (immutable contract oracle; the Fixer cannot rewrite them):",
    ]
    for entry in report.get("locked", []):
        lines.append(
            f"  * {entry.get('path')} :: {entry.get('name')} (sha256={str(entry.get('locked_sha256'))[:12]}, status={entry.get('status')})"
        )
    if report.get("tampered"):
        lines.append(
            "WARNING: a locked regression test was modified or removed after it was confirmed Red. "
            "Treat the current test as an unreliable oracle and REJECT with the concrete tampering evidence."
        )
    for violation in report.get("violations", []) or []:
        lines.append(
            f"  * lock violation: {violation.get('action')} on {violation.get('path')} "
            f"(x{violation.get('count', 1)}) {violation.get('detail', '')}".rstrip()
        )
    unlocked = getattr(state, "_unlocked_regressions", None) or {}
    for meta in unlocked.values():
        lines.append(
            f"  * lock RELEASED by the Architect on {meta.get('path')} :: {meta.get('name')} "
            f"- reason: {meta.get('reason', '')}"
        )
        lines.append(
            "    The Architect confirmed this oracle was factually wrong; judge the replacement test on its own merits."
        )
    return "\n".join(lines) + "\n\n"


def _build_verifier_prompt(
    issue: str,
    issue_contract: dict[str, Any],
    det_qa: dict[str, Any],
    state: Any,
    blackboard: dict[str, Any],
) -> str:
    """Build a unified, evidence-rich QA prompt shared by continuous and staged repair modes."""
    selected = det_qa["selected"]
    hygiene = det_qa["hygiene"]
    missing_apis = det_qa.get("missing_contract_apis") or []
    existing_failures = det_qa.get("existing_test_failures") or []
    latest_test_failure = (state.stuck_status() or {}).get("last_test_failure") or {}
    added_inline_tests = det_qa.get("added_inline_tests") or []
    repro_contents = _collect_regression_test_contents(state)
    verifier_plan = blackboard.get("repair_plan")
    qa_history = blackboard.get("qa_history") or []
    verifier_patch = hygiene.get("patch") or state.build_patch(selected)
    passed_orig_banner = (
        " [CRITICAL: temporary regression test PASSED on the unpatched original checkout]"
        if det_qa.get("passed_on_original") else ""
    )
    qa_hist_block = (
        f"Previous Verifier Decisions (most recent 2):\n{json.dumps(qa_history[-2:], ensure_ascii=False, indent=2)}\n\n"
        if qa_history else ""
    )
    impact_block = _build_impact_prompt_block(state, selected)
    red_lock_block = _build_red_lock_prompt_block(state)
    sibling_block = (blackboard.get("sibling_contracts_text") or "").strip()
    sibling_section = f"{sibling_block}\n\n" if sibling_block else ""
    h_scope = (blackboard.get("horizontal_scope_text") or "").strip()
    h_scope_section = f"Horizontal Scope Inventory:\n{h_scope}\n\n" if h_scope else ""
    reduced_tests_block = _format_reduced_tests_block(blackboard, limit=3)
    reduced_tests_inline = (
        f"- {reduced_tests_block}\n" if reduced_tests_block else ""
    )
    return (
        f"Issue:\n{issue}\n\n"
        f"Issue Contract:\n{json.dumps(issue_contract, ensure_ascii=False, indent=2)}\n\n"
        f"Deterministic Checks:\n"
        f"- Reproduction evidence: {det_qa.get('reproduction')}{passed_orig_banner}; "
        f"passed_on_original={bool(det_qa.get('passed_on_original'))}; "
        f"reason: {det_qa.get('unreproduced_reason') or '(none)'}\n"
        f"- Post-strip cargo check (--tests + workspace dependents): {det_qa.get('post_strip_status', 'not_run')}\n"
        f"- Observed Existing Repository Test Failures (check observed_revision): {json.dumps(existing_failures, ensure_ascii=False) if existing_failures else 'None observed'}\n"
        f"- Existing Test Smoke Results (timeouts and no-tests are not passes): {json.dumps(det_qa.get('existing_test_smoke') or [], ensure_ascii=False)}\n"
        f"- Smoke Baseline Labels (BASELINE_UNCONFIRMED_NOT_PREEXISTING means the unpatched baseline failed the same "
        f"tests with the same output: the failure is UNCONFIRMED, not proven pre-existing, and cannot clear your "
        f"decision on its own): {json.dumps(det_qa.get('existing_test_smoke_labels') or [], ensure_ascii=False)}\n"
        f"- Submission Gate Warnings (non-blocking, not test passes): {json.dumps(det_qa.get('submission_gate_warnings') or [], ensure_ascii=False)}\n"
        f"- Last Observed Cargo Test Failure (observed_revision may precede current revision {getattr(state, '_revision', None)}): {json.dumps(latest_test_failure, ensure_ascii=False) if latest_test_failure else 'None observed'}\n"
        f"- Non-Regression Tests Executed After Last Edit: {json.dumps(det_qa.get('executed_test_targets') or [], ensure_ascii=False) or 'None'}\n"
        f"- Untouched Integration Test Targets in Modified Crates: {det_qa.get('untested_integration_targets') or 'None'}\n"
        f"- Existing Tests Referencing Modified Symbols (prefer verifier_probe(probe_type='existing_test', ...) over custom assertions): {det_qa.get('related_existing_tests') or 'None'}\n"
        f"{reduced_tests_inline}"
        f"- Issue-Referenced Source Files Untouched by Diff: {det_qa.get('untouched_referenced_files') or 'None'}\n"
        f"- Static Cargo.toml-Only Regression Test Warning: {det_qa.get('static_manifest_tests') or 'None'}\n"
        f"- Inline #[cfg(test)]/#[test] Blocks Added to Source Diff: {added_inline_tests or 'None'}\n"
        f"- Pre-existing Inline mod tests Modified in Source Diff: {det_qa.get('modified_inline_tests') or 'None'}\n"
        f"- Missing Requested APIs Heuristic: {missing_apis or 'None detected'}\n"
        f"- Doctest Line-Shift Warnings (WARNING: cargo test --doc passing does NOT prevent exact line-number PASS_TO_PASS benchmark failures): {hygiene.get('doctest_shifts') or 'None'}\n"
        f"- Doc-test Check Status: {det_qa.get('doctest_status')}\n\n"
        f"Temporary Regression Test(s):\n{repro_contents}\n\n"
        f"{red_lock_block}"
        f"{sibling_section}"
        f"{h_scope_section}"
        f"{impact_block}"
        f"{qa_hist_block}"
        f"Architect RepairPlan (actual plan used by Fixer):\n{json.dumps(verifier_plan, ensure_ascii=False, indent=2) if verifier_plan else 'No Architect plan: fast path.'}\n\n"
        f"Candidate Unified Diff (complete):\n{verifier_patch}\n\n"
        "Check only explicit forbidden_edits violations or omitted plan-required contract targets against the diff "
        "(ignore differing helper names, line numbers, or implementation details in ordered_edits/arbitration_rationale). "
        "If reporting plan_consistency='conflict', include an explanation grounded in the issue contract plus concrete "
        "test, caller, API, compile, or runtime evidence. "
        "If the issue contract is satisfied and deterministic/probe tests pass, APPROVE even if the implementation "
        "deviates from the advisory RepairPlan (set plan_consistency='conflict' with explanation rather than REJECT). "
        "Audit the issue and tests (using search_code/read_file/read_lines as needed to check sibling impls and consumer match arms), then call submit_qa_decision."
    )


_QA_STOPWORDS = frozenset({
    "that", "this", "with", "from", "have", "were", "been", "only", "does",
    "should", "must", "need", "needs", "issue", "when", "where", "which",
    "test", "tests", "code", "patch", "diff", "current", "still", "also",
    "regression", "existing", "check", "checks", "reported", "evidence",
})


def _qa_concern_tokens(payload: dict[str, Any]) -> set[str]:
    parts = [str(x) for x in (payload.get("missing_requirements") or [])] + [
        str(x) for x in (payload.get("objections") or [])
    ]
    blob = " ".join(parts).lower()
    return {
        tok for tok in re.findall(r"[a-z_][a-z0-9_]{3,}", blob)
        if tok not in _QA_STOPWORDS
    }


def _should_escalate_qa_to_architect(
    det_qa: dict[str, Any],
    qa_history: list[dict[str, Any]],
    qa_rounds_completed: int,
    *,
    unchanged_patch: bool = False,
) -> tuple[bool, str]:
    """Escalate stalled Fixer<->Verifier loops to Architect when contract/scope disputes repeat."""
    if qa_rounds_completed < 1 or not qa_history:
        return False, ""
    latest = qa_history[-1]
    if latest.get("decision") != "REJECT":
        return False, ""
    if det_qa.get("passed_on_original"):
        return True, "QA rejected while temporary regression test still passes on the original code."
    if unchanged_patch:
        return True, "QA rejected twice with an unchanged patch; escalate for architectural or oracle review."
    if len(qa_history) >= 2 and qa_history[-2].get("decision") == "REJECT":
        prev = qa_history[-2]
        prev_reqs = {str(x).strip().lower() for x in (prev.get("missing_requirements") or []) if str(x).strip()}
        curr_reqs = {str(x).strip().lower() for x in (latest.get("missing_requirements") or []) if str(x).strip()}
        if prev_reqs & curr_reqs:
            return True, "Repeated QA rejection on the same missing requirement(s): " + "; ".join(sorted(prev_reqs & curr_reqs))[:300]
        prev_objs = {str(x).strip().lower()[:100] for x in (prev.get("objections") or []) if str(x).strip()}
        curr_objs = {str(x).strip().lower()[:100] for x in (latest.get("objections") or []) if str(x).strip()}
        if prev_objs & curr_objs:
            return True, "Repeated QA rejection on the same objection(s): " + "; ".join(sorted(prev_objs & curr_objs))[:300]
        prev_toks = _qa_concern_tokens(prev)
        curr_toks = _qa_concern_tokens(latest)
        shared_toks = prev_toks & curr_toks
        min_len = min(len(prev_toks), len(curr_toks))
        if min_len >= 3 and len(shared_toks) >= 3 and (len(shared_toks) / min_len) >= 0.4:
            return True, "Repeated QA rejection on overlapping concerns: " + ", ".join(sorted(shared_toks)[:6])
    return False, ""


from types import SimpleNamespace

_NAV_ALLOWED = [
    "read_file", "read_lines", "search_code", "cargo_workspace",
    "rust_symbols", "inspect_rust_neighborhood", "write_regression_test",
    "revert_file", "cargo_test", "cargo_check",
]
_SUG_ALLOWED = [
    "read_file", "read_lines", "search_code",
    "cargo_workspace", "rust_symbols", "inspect_rust_neighborhood",
]
_FIX_ALLOWED = [
    "read_file", "read_lines", "search_code", "cargo_workspace",
    "rust_symbols", "inspect_rust_neighborhood", "edit_file", "write_file",
    "write_regression_test", "revert_file",
    "cargo_check", "cargo_test",
]

AGENT_GRAPH_EDGES: dict[str, tuple[str, ...]] = {
    "navigator": ("suggester", "fixer", "fallback"),
    "suggester": ("fixer", "navigator", "fallback"),
    "fixer": ("deterministic_qa", "suggester", "navigator", "fallback"),
    "deterministic_qa": ("verifier", "fixer", "suggester", "navigator", "fallback", "__end__"),
    "verifier": ("fixer", "suggester", "navigator", "__end__"),
    "fallback": ("__end__",),
}


class RepairGraphState(TypedDict):
    """LangGraph state governing dynamic transitions across repair roles."""

    current_role: str
    previous_role: str
    edge_relation: str
    edge_reason: str
    route: str
    relocalize_reason: str
    last_qa_feedback: str
    fix_payload: dict[str, Any] | None
    fix_outcome: str
    in_rescue_pass: bool
    fix_prompt_breakdown: dict[str, Any]
    det_qa: dict[str, Any] | None
    final_patch: str
    error_message: str
    transition_history: Annotated[list[dict[str, Any]], operator.add]


def _init_orchestration_ctx(
    repo: Path,
    issue: str,
    model: str,
    api_key: str,
    base_url: str | None,
    *,
    tools: list[Any],
    state: Any,
    client: Any,
    trace: Any,
    max_api_calls: int | None,
    compress_fn: Any,
    create_agent_fn: Any,
    chat_model_factory: Any,
    prompts_mod: Any,
    role_callback_cls: Any,
    topology: str = "graph",
) -> SimpleNamespace:
    tools_by_name = {t.name: t for t in tools}
    budgets = allocate_stage_budgets(max_api_calls)
    issue_contract = extract_issue_contract(issue)
    if state is not None:
        state._allows_test_changes = bool((issue_contract.get("signals") or {}).get("mentions_test_change"))
    blackboard: dict[str, Any] = {
        "issue_text": issue or "",
        "issue_contract": issue_contract,
        "localization": None,
        "repair_plan": None,
        "escalations": [],
        "cognitive_ledger": [],
        "unlocked_regressions": [],
        "qa_history": [],
        "shared_read_excerpts": {},
        "shared_ckg_notes": {},
        "sibling_contracts": {"sibling_impls": [], "test_contracts": []},
        "sibling_contracts_text": "",
        "horizontal_scope_text": "",
        "scope_audit_mode": "",
        "dynamic_observations": {"frames": [], "files": [], "symbols": [], "failed_tests": []},
        "reduced_tests": {},
        "slice_stats": {},
        "milestones": {k: False for k in _MILESTONE_KEYS},
        "milestone_credits": {},
        "milestone_history": [],
        "coord_stats": {"downstream_reads": 0, "duplicate_reads": 0, "total_transitions": 0, "zero_delta_handoffs": 0},
        "replan_count": 0,
        "zero_progress_replans": 0,
        "pruned_replans": 0,
        "replan_pruned": False,
        "relocalize_count": 0,
        "suggester_relocalize_count": 0,
        "last_relocalize_unchanged": False,
        "last_replan_score": None,
        "last_plan_expectation": "",
        "environment_blocker": False,
    }
    qa_repair_loop_enabled = os.getenv("RUSTBENCH_QA_REPAIR_LOOP", "1").strip().lower() not in (
        "0", "false", "off", "no"
    )
    if trace:
        trace.record(
            "multi_agent_start",
            topology=topology,
            budgets=budgets,
            issue_contract=issue_contract,
            qa_repair_loop_enabled=qa_repair_loop_enabled,
        )
        _record_handoff_snapshot(
            trace,
            stage="issue_contract",
            from_role="issue",
            to_role="navigator",
            attempt=1,
            features=_build_issue_contract_features(issue, issue_contract),
            extra={"budgets": budgets, "topology": topology},
        )
    return SimpleNamespace(
        repo=repo,
        issue=issue,
        issue_contract=issue_contract,
        model=model,
        api_key=api_key,
        base_url=base_url,
        tools_by_name=tools_by_name,
        state=state,
        client=client,
        trace=trace,
        max_api_calls=max_api_calls,
        budgets=budgets,
        compress_fn=compress_fn,
        create_agent_fn=create_agent_fn,
        chat_model_factory=chat_model_factory,
        prompts_mod=prompts_mod,
        role_callback_cls=role_callback_cls,
        blackboard=blackboard,
        qa_repair_loop_enabled=qa_repair_loop_enabled,
        max_escalations=min(2, max(1, (max_api_calls or 150) // 40)),
        max_qa_rounds=min(2, max(1, (max_api_calls or 150) // 35)),
        escalations_used=0,
        qa_rounds=0,
        qa_escalation_sigs=set(),
        last_qa_feedback="",
        rescue_attempted=False,
        route="planned",
        fix_session_history=None,
        nav_activity={"files_read": [], "symbols_queried": [], "calls_remaining_in_stage": budgets["navigator_cap"]},
        candidate_policy=None,
        unit_coordinator=None,
    )


def _flush_suggester_unlocks(ctx: SimpleNamespace, sug_activity: dict[str, Any], sug_payload: dict[str, Any] | None) -> list[dict[str, str]]:
    items = list(sug_activity.get("unlocked_regressions") or [])
    if sug_payload and sug_payload.get("action") == "unlock":
        items.append({
            "name": sug_payload.get("unlocked", ""),
            "path": sug_payload.get("path", ""),
            "reason": sug_payload.get("reason", ""),
        })
    added: list[dict[str, str]] = []
    existing = ctx.blackboard.setdefault("unlocked_regressions", [])
    for item in items:
        if item and item not in existing:
            existing.append(item)
            added.append(item)
            if ctx.trace:
                ctx.trace.record(
                    "red_lock_release",
                    name=item.get("name", ""),
                    path=item.get("path", ""),
                    reason=item.get("reason", ""),
                )
    return added


def _exec_navigator_initial(ctx: SimpleNamespace) -> tuple[str, list[str], str, bool]:
    nav_handoff, nav_holder = _make_handoff_tools("navigator", ctx.state, ctx.blackboard, ctx.nav_activity)
    nav_tools = _wrap_tools_for_role(
        "navigator", ctx.tools_by_name, _NAV_ALLOWED, nav_handoff, nav_holder,
        ctx.state, ctx.client, _client_calls_made(ctx.client), ctx.budgets["navigator_cap"], ctx.nav_activity,
        blackboard=ctx.blackboard,
    )
    nav_retrieval_block = ""
    ckg_obj = getattr(ctx.state, "ckg", None)
    if ckg_obj is not None and hasattr(ckg_obj, "retrieve_relevant_items"):
        try:
            hits = ckg_obj.retrieve_relevant_items(ctx.issue, top_k=5, exclude_tests=True)
            hint_lines: list[str] = []
            if hits:
                hint_lines.append("CatCoder Initial Retrieval Hints (BM25+RRF over CKG items):")
                for h in hits:
                    enc_tag = f" in {h['enclosing']}" if h.get("enclosing") else ""
                    hint_lines.append(
                        f"- {h['path']}:{h['line']}-{h['end_line']} [{h['kind']}] {h['name']}{enc_tag}: {str(h.get('context') or '')[:120]}"
                    )
            if hasattr(ckg_obj, "extract_type_context"):
                seed_t = list(ctx.issue_contract.get("requested_symbols") or ())
                for h in hits:
                    seed_t.extend(h.get("type_refs") or ())
                seed_s = list(ctx.issue_contract.get("requested_symbols") or ()) + [h["name"] for h in hits]
                tc_nav = ckg_obj.extract_type_context(
                    seed_t,
                    seed_symbols=seed_s,
                    query_terms=seed_s,
                    exclude_tests=True,
                    max_types=3,
                    max_methods_per_type=6,
                    max_chars=800,
                    allow_1hop_neighbors=True,
                )
                if tc_nav.get("text"):
                    hint_lines.append(tc_nav["text"])
            if hasattr(ckg_obj, "build_module_call_subgraph"):
                seed_mod_files = list(dict.fromkeys(
                    list(ctx.issue_contract.get("referenced_files") or ())
                    + [str(h.get("path") or "") for h in hits if h.get("path")]
                ))
                if seed_mod_files:
                    subg = ckg_obj.build_module_call_subgraph(seed_mod_files, max_neighbors=8)
                    if subg.get("summary"):
                        hint_lines.append("1-Hop Module Call Subgraph (mod/use):\n" + subg["summary"])
                    vis_seed = ctx.nav_activity.setdefault("visible_nodes", [])
                    for h in hits[:5]:
                        if h.get("path") and h.get("name"):
                            _add_unique_capped(vis_seed, f"{h['path']}:{h['name']}", cap=10)
                    for nb_list in list(subg.get("imports_from", {}).values()) + list(subg.get("imported_by", {}).values()):
                        for np in nb_list[:3]:
                            _add_unique_capped(vis_seed, np, cap=10)
            if hint_lines:
                nav_retrieval_block = "\n".join(hint_lines)[:2200] + "\n\n"
        except Exception:
            nav_retrieval_block = ""
    nav_prompt = (
        f"Issue:\n{ctx.issue}\n\n"
        f"Pre-extracted Issue Contract (verify exact names/crates):\n"
        f"{json.dumps(ctx.issue_contract, ensure_ascii=False, indent=2)}\n\n"
        f"{nav_retrieval_block}"
        "Locate root cause / candidate fault chains, reproduce the issue with write_regression_test(run_now=True), "
        "then call submit_localization_bundle."
    )
    ctx.state._submit_hint_override = "Call submit_localization_bundle(...) now to hand off findings."
    _wrapup_builder = lambda b_msgs, w_msg: _build_nav_wrapup_context(
        ctx.issue, ctx.issue_contract, ctx.state, ctx.nav_activity, ctx.blackboard, b_msgs, w_msg,
    )
    nav_payload, nav_outcome = _run_role_agent(
        "navigator", ctx.prompts_mod.NAVIGATOR_PROMPT, nav_prompt, nav_tools, nav_holder,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=ctx.budgets["navigator_cap"], reserve_floor=ctx.budgets["verifier_reserve"],
        max_continuations=1,
        continuation_fn=lambda r, s: "Wrap up exploration and call submit_localization_bundle(...) immediately.",
        handoff_only_tools=nav_handoff,
        wrapup_prompt="Exploration budget reached. Call submit_localization_bundle(...) IMMEDIATELY using the files and test outputs already observed.",
        wrapup_context_builder=_wrapup_builder,
    )
    ctx.state._submit_hint_override = None
    _merge_activity_into_blackboard(ctx.blackboard, ctx.nav_activity)
    _prune_unreproduced_regression_targets(ctx.state, trace=ctx.trace)

    repro_status, repro_meta = _format_repro_status_for_blackboard(ctx.state)
    dyn_obs = _rust_slicer.extract_dynamic_observations(ctx.state)
    ctx.blackboard["dynamic_observations"] = dyn_obs
    issue_syms = list(ctx.issue_contract.get("requested_symbols", [])) + list(ctx.issue_contract.get("symbol_hints", []))
    nav_auto_synthesized = nav_payload is None
    if nav_payload is None:
        fallback_chains = []
        if getattr(ctx.state, "ckg", None) is not None:
            try:
                fallback_chains = ctx.state.ckg.build_fault_chains(
                    ctx.issue_contract.get("requested_symbols", []),
                    seed_files=ctx.nav_activity["files_read"][:4],
                    max_chains=3,
                    dynamic_hits=dyn_obs.get("frames"),
                    issue_symbols=issue_syms,
                    issue_text=ctx.issue,
                )
            except Exception:
                fallback_chains = []
        fallback_paths = {
            n.get("path")
            for ch in fallback_chains
            for n in (ch.get("nodes") or ())
            if isinstance(n, dict) and n.get("path")
        }
        nav_payload = {
            "summary": f"Navigator budget finished. Files inspected: {ctx.nav_activity['files_read'][:6]}.",
            "candidate_chains": _validate_and_align_chains(fallback_chains, ctx.state, ctx.blackboard),
            "reproduction_status": repro_status,
            "requested_apis": ctx.issue_contract.get("requested_symbols", []),
            "needs_architecture_planning": len(fallback_paths) > 2,
            "notes": "Auto-synthesized bundle after stage cap.",
        }
    else:
        if repro_status != "not_reproduced":
            nav_payload["reproduction_status"] = repro_status
        if len(nav_payload.get("candidate_chains", [])) <= 1 and getattr(ctx.state, "ckg", None) is not None and nav_payload.get("needs_architecture_planning"):
            try:
                seeds = list(ctx.issue_contract.get("requested_symbols", [])) + ctx.nav_activity["symbols_queried"][:3]
                extra = ctx.state.ckg.build_fault_chains(
                    seeds,
                    seed_files=ctx.nav_activity["files_read"][:3],
                    max_chains=3,
                    dynamic_hits=dyn_obs.get("frames"),
                    issue_symbols=issue_syms,
                    issue_text=ctx.issue,
                )
                if len(extra) > len(nav_payload.get("candidate_chains", [])):
                    nav_payload.setdefault("ckg_suggested_chains", extra)
            except Exception:
                pass
    nav_payload = _run_nav_reflective_alignment(
        ctx, nav_handoff, nav_holder, nav_payload,
        nav_auto_synthesized=nav_auto_synthesized,
        nav_outcome=nav_outcome,
    )
    nav_payload["repro_meta"] = repro_meta
    ctx.blackboard["localization"] = nav_payload
    _refresh_sibling_contracts(ctx)
    _update_milestones_and_kpi(ctx, "navigator")

    ctx.state.save_checkpoint("pre_fix")
    route, route_reasons = route_after_navigation(ctx.blackboard, ctx.state)
    ctx.route = route
    ctx.fix_session_history = None
    if ctx.trace:
        rt = ctx.blackboard.get("reduced_tests") or {}
        ctx.trace.record(
            "slice_computed",
            dynamic_frames=len(dyn_obs.get("frames") or ()),
            dynamic_symbols=list((dyn_obs.get("symbols") or ())[:10]),
            reduced_direct=rt.get("direct_count", 0),
            reduced_impact=rt.get("impact_count", 0),
            recommended_targets=len(rt.get("recommended_targets") or ()),
        )

    ctx.candidate_policy = _repair_candidates.CandidatePolicy(ctx.blackboard, ctx.state, ctx.trace)
    if nav_payload.get("unresolved_chain_ids"):
        ctx.candidate_policy.ambiguity(nav_payload["unresolved_chain_ids"], nav_payload.get("ambiguity_reason", ""))
    ctx.unit_coordinator = _repair_units.RepairUnitCoordinator(
        ctx.state, ctx.tools_by_name, ctx.blackboard, ctx.trace, candidate_policy=ctx.candidate_policy,
    )

    if ctx.trace:
        ctx.trace.record("adaptive_route", route=route, reasons=route_reasons)
        _record_handoff_snapshot(
            ctx.trace,
            stage="navigator_handoff",
            from_role="navigator",
            to_role=("suggester" if route == "planned" else "fixer"),
            attempt=1,
            features=_build_localization_features(
                ctx.blackboard,
                ctx.state,
                repro_contents=_collect_regression_test_contents(ctx.state, max_chars=2000),
            ),
            extra={
                "outcome": nav_outcome,
                "auto_synthesized": nav_auto_synthesized,
                "route": route,
                "route_reasons": route_reasons,
                "files_read_count": len(ctx.nav_activity.get("files_read", [])),
                "symbols_queried_count": len(ctx.nav_activity.get("symbols_queried", [])),
            },
        )
    return route, route_reasons, nav_outcome, nav_auto_synthesized


def _exec_navigator_relocalize(
    ctx: SimpleNamespace,
    reason: str,
    *,
    attempt: int,
    allow_fast_return: bool = False,
) -> tuple[str, list[str], str, Any]:
    _record_falsified_chains(ctx.blackboard)
    nav_handoff2, nav_holder2 = _make_handoff_tools("navigator", ctx.state, ctx.blackboard, ctx.nav_activity)
    nav_tools2 = _wrap_tools_for_role(
        "navigator", ctx.tools_by_name, _NAV_ALLOWED, nav_handoff2, nav_holder2,
        ctx.state, ctx.client, _client_calls_made(ctx.client), max(4, ctx.budgets["navigator_cap"] // 2), ctx.nav_activity,
        blackboard=ctx.blackboard,
    )
    falsified = list((ctx.blackboard.get("locate_falsified_nodes") or ())[:8])
    rem_visible = [
        v for v in (ctx.blackboard.get("locate_visible_nodes") or ())
        if v not in set(falsified)
    ][:8]
    ctx.nav_activity["visible_nodes"] = list(rem_visible)
    reloc_hints: list[str] = []
    if falsified:
        reloc_hints.append(f"Prior falsified hypotheses/nodes (do NOT repeat): {', '.join(falsified)}")
    if rem_visible:
        reloc_hints.append(f"Remaining unexplored Graph Frontier (visible_nodes): {', '.join(rem_visible)}")
    reloc_hint_block = ("\n" + "\n".join(reloc_hints) + "\n") if reloc_hints else ""
    reloc_prompt = (
        f"Issue:\n{ctx.issue}\n\nPrevious localization was insufficient: {reason}.{reloc_hint_block}\n"
        "Search unexplored module/trait neighbors for the true implementation and call submit_localization_bundle."
    )
    _wrapup_builder2 = lambda b_msgs, w_msg: _build_nav_wrapup_context(
        ctx.issue, ctx.issue_contract, ctx.state, ctx.nav_activity, ctx.blackboard, b_msgs, w_msg,
    )
    new_nav, reloc_nav_outcome = _run_role_agent(
        "navigator", ctx.prompts_mod.NAVIGATOR_PROMPT, reloc_prompt, nav_tools2, nav_holder2,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=max(4, ctx.budgets["navigator_cap"] // 2), reserve_floor=ctx.budgets["verifier_reserve"],
        attempt=attempt, max_continuations=1,
        handoff_only_tools=nav_handoff2,
        wrapup_prompt="Relocalization budget reached. Call submit_localization_bundle(...) IMMEDIATELY.",
        wrapup_context_builder=_wrapup_builder2,
    )
    prev_loc_sig = _localization_signature(ctx.blackboard.get("localization"))
    _merge_activity_into_blackboard(ctx.blackboard, ctx.nav_activity)
    ctx.blackboard["dynamic_observations"] = _rust_slicer.extract_dynamic_observations(ctx.state)
    if new_nav:
        reloc_status, reloc_meta = _format_repro_status_for_blackboard(ctx.state)
        if reloc_status != "not_reproduced":
            new_nav["reproduction_status"] = reloc_status
        new_nav["repro_meta"] = reloc_meta
        ctx.blackboard["localization"] = new_nav
    new_loc_sig = _localization_signature(ctx.blackboard.get("localization"))
    ctx.blackboard["relocalize_count"] = int(ctx.blackboard.get("relocalize_count") or 0) + 1
    ctx.blackboard["last_relocalize_unchanged"] = (new_loc_sig == prev_loc_sig)
    reloc_route, reloc_reasons = route_after_navigation(ctx.blackboard, ctx.state)
    to_role = "fixer" if (allow_fast_return and reloc_route == "fast" and ctx.blackboard.get("repair_plan") is None) else "suggester"
    _refresh_sibling_contracts(ctx)
    _update_milestones_and_kpi(ctx, "navigator")
    if ctx.trace:
        _record_handoff_snapshot(
            ctx.trace,
            stage="navigator_handoff",
            from_role="navigator",
            to_role=to_role,
            attempt=attempt,
            features=_build_localization_features(
                ctx.blackboard,
                ctx.state,
                repro_contents=_collect_regression_test_contents(ctx.state, max_chars=2000),
            ),
            extra={
                "outcome": reloc_nav_outcome,
                "auto_synthesized": new_nav is None,
                "relocalized": True,
                "route": reloc_route,
                "route_reasons": reloc_reasons,
                "files_read_count": len(ctx.nav_activity.get("files_read", [])),
                "symbols_queried_count": len(ctx.nav_activity.get("symbols_queried", [])),
            },
        )
    ctx.candidate_policy.relocalized()
    return to_role, reloc_reasons, reloc_nav_outcome, new_nav


def _exec_suggester_step(ctx: SimpleNamespace, *, attempt: int) -> tuple[str, dict[str, Any] | None, str, dict[str, int]]:
    sug_activity: dict[str, Any] = {"files_read": [], "symbols_queried": [], "candidate_policy": ctx.candidate_policy}
    sug_handoff, sug_holder = _make_handoff_tools("suggester", ctx.state, ctx.blackboard, sug_activity)
    sug_tools = _wrap_tools_for_role(
        "suggester", ctx.tools_by_name, _SUG_ALLOWED, sug_handoff, sug_holder,
        ctx.state, ctx.client, _client_calls_made(ctx.client), ctx.budgets["suggester_cap"], sug_activity,
        blackboard=ctx.blackboard,
    )
    chains_for_ctx = ctx.blackboard["localization"].get("candidate_chains") or ctx.blackboard["localization"].get("ckg_suggested_chains") or []
    shared_ctx = _build_shared_context(
        ctx.state.root,
        ctx.blackboard,
        chains_for_ctx,
        max_chars=10000,
        ckg=getattr(ctx.state, "ckg", None),
    )
    repro_tests_txt = _collect_regression_test_contents(ctx.state, max_chars=2000)
    red_lock_txt = _build_red_lock_prompt_block(ctx.state)
    sibling_txt = (ctx.blackboard.get("sibling_contracts_text") or "").strip()
    sibling_block = f"{sibling_txt}\n\n" if sibling_txt else ""
    h_scope_txt = (ctx.blackboard.get("horizontal_scope_text") or "").strip()
    h_scope_block = f"Horizontal Scope Inventory (check all sibling traits/public APIs or shared library modules):\n{h_scope_txt}\n\n" if h_scope_txt else ""
    ledger_txt = _format_cognitive_ledger(ctx.blackboard)
    escalation_ctx = ""
    if ctx.blackboard["escalations"] or ledger_txt:
        latest_esc = (
            "\nLatest Escalation Detail:\n"
            + json.dumps(ctx.blackboard["escalations"][-1], ensure_ascii=False, indent=2)
            if ctx.blackboard["escalations"] else ""
        )
        escalation_ctx = (
            "\n\nPREVIOUS ATTEMPT FAILED & ESCALATED:\n"
            + (f"{ledger_txt}\n" if ledger_txt else "")
            + latest_esc
            + "\nDistinguish wrong implementation/test oracle/environment from evidence refuting the mechanism. "
            "If a candidate comparison is pending, compare brief mechanisms first; keep the current mechanism unless contract/execution evidence warrants another. "
            "Otherwise, if failure_route is navigator, call request_relocalization and re-map the fault before planning; if failure_route is architect, revise the trait/type/API plan."
        )
    sug_issue_contract_json = json.dumps(ctx.issue_contract, ensure_ascii=False, indent=2)
    sug_loc_json = json.dumps(ctx.blackboard["localization"], ensure_ascii=False, indent=2)
    sug_prompt = (
        f"Issue:\n{ctx.issue}\n\n"
        f"Issue Contract:\n{sug_issue_contract_json}\n\n"
        f"LocalizationBundle:\n{sug_loc_json}\n\n"
        f"Current Temporary Regression Test(s):\n{repro_tests_txt}\n\n"
        f"{red_lock_txt}"
        f"{sibling_block}"
        f"{h_scope_block}"
        f"Pre-loaded Source Excerpts & CKG Context:\n{shared_ctx}"
        f"{escalation_ctx}\n\n"
        "Use the pre-loaded excerpts first (at most 1-3 extra read/search calls if needed), verify Rust contracts & Expected Result, and call submit_repair_plan."
        " Provide repair_units with edit_indices, prerequisites, and targeted verification. "
        "Retain stable IDs and definitions of already verified units unless evidence requires changing them.\n"
        + json.dumps(ctx.blackboard.get("repair_units", {}), ensure_ascii=False)
        + ctx.candidate_policy.prompt()
    )
    sug_prompt_breakdown = {
        "issue_chars": len(ctx.issue or ""),
        "issue_contract_chars": len(sug_issue_contract_json),
        "localization_chars": len(sug_loc_json),
        "repro_tests_chars": len(repro_tests_txt),
        "shared_ctx_chars": len(shared_ctx),
        "escalation_chars": len(escalation_ctx),
        "total_chars": len(sug_prompt),
    }
    ctx.state._submit_hint_override = "Call submit_repair_plan(...) now."
    sug_payload, sug_outcome = _run_role_agent(
        "suggester", ctx.prompts_mod.SUGGESTER_PROMPT, sug_prompt, sug_tools, sug_holder,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=ctx.budgets["suggester_cap"], reserve_floor=ctx.budgets["verifier_reserve"],
        attempt=attempt, max_continuations=1,
        continuation_fn=lambda r, s: "Call submit_repair_plan(...) immediately with your best plan.",
        handoff_only_tools=sug_handoff,
        wrapup_prompt="Planning exploration complete. Call submit_repair_plan(...) (or request_relocalization if chains are wrong) IMMEDIATELY with concrete file/symbol/line edits.",
    )
    ctx.state._submit_hint_override = None
    _merge_activity_into_blackboard(ctx.blackboard, sug_activity)
    _flush_suggester_unlocks(ctx, sug_activity, sug_payload)

    if sug_payload and sug_payload.get("action") == "unlock":
        rem_after_unlock = _client_remaining_calls(ctx.client)
        if rem_after_unlock is None or rem_after_unlock > ctx.budgets["verifier_reserve"] + 1:
            sug_holder.update(done=False, payload=None)
            plan_followup = (
                "The Red-phase regression lock has been released. Now call submit_repair_plan(...) "
                "IMMEDIATELY with concrete ordered_edits and the corrected test oracle expectation for Fixer."
            )
            sug_payload2, sug_outcome2 = _run_role_agent(
                "suggester", ctx.prompts_mod.SUGGESTER_PROMPT, plan_followup, sug_tools, sug_holder,
                model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
                compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
                chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
                stage_cap=max(2, ctx.budgets["suggester_cap"] // 2), reserve_floor=ctx.budgets["verifier_reserve"],
                history=sug_holder.get("history"), attempt=attempt, max_continuations=0,
                handoff_only_tools=sug_handoff,
                wrapup_prompt="Call submit_repair_plan(...) IMMEDIATELY after unlocking the regression test.",
            )
            _merge_activity_into_blackboard(ctx.blackboard, sug_activity)
            _flush_suggester_unlocks(ctx, sug_activity, sug_payload2)
            if sug_payload2:
                sug_payload = sug_payload2
                sug_outcome = sug_outcome2

    if sug_payload and sug_payload.get("action") == "relocalize" and ctx.escalations_used < ctx.max_escalations:
        ctx.escalations_used += 1
        _append_cognitive_entry(
            ctx,
            source="suggester",
            actual=str(sug_payload.get("reason", "")),
            falsified=str((ctx.blackboard.get("repair_plan") or {}).get("selected_chain_id") or ""),
        )
        if ctx.trace:
            ctx.trace.record("escalation", from_role="suggester", to_role="navigator", reason=sug_payload.get("reason", ""))
            _record_handoff_snapshot(
                ctx.trace,
                stage="suggester_handoff",
                from_role="suggester",
                to_role="navigator",
                attempt=ctx.escalations_used,
                features=_build_repair_plan_features(ctx.blackboard.get("repair_plan"), ctx.blackboard["escalations"]),
                extra={
                    "action": "relocalize",
                    "outcome": sug_outcome,
                    "relocalize_reason": str(sug_payload.get("reason", ""))[:240],
                    "sug_prompt_breakdown": sug_prompt_breakdown,
                },
            )
        return "relocalize", sug_payload, sug_outcome, sug_prompt_breakdown

    if sug_payload and sug_payload.get("action") == "plan":
        ctx.blackboard["repair_plan"] = sug_payload
        ctx.fix_session_history = None
    elif sug_payload and sug_payload.get("action") == "unlock":
        pass
    else:
        prior_plan = ctx.candidate_policy.fallback_plan(ctx.blackboard.get("repair_plan"))
        synth_edits = _synthesize_ordered_edits_from_chains(chains_for_ctx)
        ctx.blackboard["repair_plan"] = prior_plan or {
            "action": "plan",
            "selected_chain_id": (chains_for_ctx[0].get("chain_id", "C1") if chains_for_ctx else "C1"),
            "arbitration_rationale": (
                "Architect budget ended before submitting a plan; start directly from these candidate chain files/symbols "
                "and apply minimal edits within 3-5 steps instead of re-reading the repository."
            ),
            "ordered_edits": synth_edits,
            "rust_invariants": ["Keep edits minimal and preserve unrelated doctest line counts."],
            "api_checklist": ctx.issue_contract.get("new_api_candidates", []),
            "_synthesized": True,
        }
        ctx.fix_session_history = None
    plan_now = ctx.blackboard.get("repair_plan") or {}
    if attempt > 1 or ctx.blackboard.get("escalations"):
        ctx.blackboard["replan_count"] = int(ctx.blackboard.get("replan_count") or 0) + 1
        ctx.blackboard["last_replan_score"] = _compute_milestone_state(ctx.state)["progress_score"]
    ctx.blackboard["last_plan_expectation"] = _compact_handoff_text(
        plan_now.get("arbitration_rationale") or ", ".join(str(e.get("description") or "") for e in (plan_now.get("ordered_edits") or [])[:3]),
        180,
    )
    _update_milestones_and_kpi(ctx, "suggester")
    if ctx.trace:
        plan_now = ctx.blackboard.get("repair_plan") or {}
        _record_handoff_snapshot(
            ctx.trace,
            stage="suggester_handoff",
            from_role="suggester",
            to_role="fixer",
            attempt=attempt,
            features=_build_repair_plan_features(ctx.blackboard.get("repair_plan"), ctx.blackboard["escalations"]),
            extra={
                "action": "synthesized_fallback" if plan_now.get("_synthesized") else (sug_payload or {}).get("action", "plan"),
                "outcome": sug_outcome,
                "synthesized": bool(plan_now.get("_synthesized")),
                "sug_prompt_breakdown": sug_prompt_breakdown,
            },
        )
    return "plan_ready", sug_payload, sug_outcome, sug_prompt_breakdown


def _exec_fixer_step(ctx: SimpleNamespace, *, attempt: int) -> dict[str, Any]:
    rem_for_fixer = _client_remaining_calls(ctx.client)
    in_rescue_pass = bool(
        rem_for_fixer is not None
        and rem_for_fixer <= ctx.budgets["verifier_reserve"]
        and not ctx.rescue_attempted
        and rem_for_fixer >= 2
        and _extract_selected_source_paths(ctx.state)
    )
    if in_rescue_pass:
        ctx.rescue_attempted = True
        fixer_cap_now = max(1, rem_for_fixer - 1)
        fixer_reserve_now = 0
        fixer_continuations = 0
        allow_escalate_now = False
    else:
        fixer_cap_now = ctx.budgets["fixer_attempt_cap"]
        fixer_reserve_now = ctx.budgets["verifier_reserve"]
        fixer_continuations = 2
        allow_escalate_now = (
            (ctx.escalations_used < ctx.max_escalations)
            and not ctx.blackboard.get("environment_blocker")
            and not ctx.blackboard.get("replan_pruned")
        )

    unit_paths = [e["file"] for e in _synthesize_ordered_edits_from_chains(
        ctx.blackboard["localization"].get("candidate_chains") or ctx.blackboard["localization"].get("ckg_suggested_chains") or []
    ) if e.get("file")]
    for cp in ctx.blackboard.get("ckg_impact_consumers") or []:
        if cp and cp not in unit_paths:
            unit_paths.append(cp)
    if ctx.escalations_used:
        ctx.state.reset_stuck_counters()
    ctx.unit_coordinator.configure(ctx.blackboard.get("repair_plan"), unit_paths)
    ctx.unit_coordinator.select()
    fix_activity: dict[str, Any] = {
        "files_read": [],
        "symbols_queried": [],
        "unit_coordinator": ctx.unit_coordinator,
        "candidate_policy": ctx.candidate_policy,
    }
    fix_handoff, fix_holder = _make_handoff_tools(
        "fixer", ctx.state, ctx.blackboard, fix_activity, allow_escalate=allow_escalate_now,
    )
    if "generate_patch" in ctx.tools_by_name:
        gp_orig = ctx.tools_by_name["generate_patch"].func

        @tool
        def preview_patch() -> str:
            """Preview current diff without submitting. Call submit_for_qa when verification passes."""
            return gp_orig(paths=None, submit=False)

        extra_fixer_tools = fix_handoff + [preview_patch]
    else:
        extra_fixer_tools = fix_handoff

    fix_tools = _wrap_tools_for_role(
        "fixer", ctx.tools_by_name, _FIX_ALLOWED, extra_fixer_tools, fix_holder,
        ctx.state, ctx.client, _client_calls_made(ctx.client), fixer_cap_now, fix_activity,
        auto_escalate_on_stuck=allow_escalate_now,
        blackboard=ctx.blackboard,
    )
    chains_for_fix = ctx.blackboard["localization"].get("candidate_chains") or ctx.blackboard["localization"].get("ckg_suggested_chains") or []
    shared_fix_ctx = _build_shared_context(
        ctx.state.root,
        ctx.blackboard,
        chains_for_fix,
        max_chars=8500,
        ckg=getattr(ctx.state, "ckg", None),
    )
    repro_fix_txt = _collect_regression_test_contents(ctx.state, max_chars=1800)
    impact_paths = _extract_selected_source_paths(ctx.state)
    if not impact_paths:
        impact_paths = list(dict.fromkeys(
            Path(n["path"])
            for ch in chains_for_fix
            for n in (ch.get("nodes") or [])
            if n.get("path") and not _is_non_prod_path(n["path"])
        ))[:4]
    impact_fix_txt = _build_impact_prompt_block(ctx.state, impact_paths, chains=chains_for_fix)[:1800]
    if impact_fix_txt and not impact_fix_txt.endswith("\n\n"):
        impact_fix_txt = impact_fix_txt.rstrip() + "\n\n"
    selected_for_diff = _extract_selected_source_paths(ctx.state)
    cur_diff_txt = ""
    if selected_for_diff and (ctx.last_qa_feedback or ctx.blackboard.get("escalations")):
        raw_cur_diff = ctx.state.build_patch(selected_for_diff)
        if raw_cur_diff:
            cur_diff_txt = f"Current Candidate Unified Diff (latest edits):\n{raw_cur_diff[:4500]}\n\n"
    failure_route = str(ctx.blackboard.get("last_failure_route") or "")
    handoff_card = build_handoff_card(
        ctx.issue_contract,
        ctx.blackboard,
        qa_feedback=ctx.last_qa_feedback,
        failure_route=failure_route,
        active_unit=ctx.unit_coordinator._unit(ctx.unit_coordinator.active) if ctx.unit_coordinator.active else None,
    )
    downstream_note = (
        f"Workspace Dependents (verify post-strip compilation): {ctx.blackboard['downstream_dependents']}\n\n"
        if ctx.blackboard.get("downstream_dependents")
        else ""
    )
    qa_block = f"PREVIOUS QA OBJECTIONS (MUST FIX):\n{ctx.last_qa_feedback}\n\n" if ctx.last_qa_feedback else ""
    sibling_fix = (ctx.blackboard.get("sibling_contracts_text") or "").strip()[:1000]
    sibling_fix_block = f"{sibling_fix}\n\n" if sibling_fix else ""
    rt_fix_txt = _format_reduced_tests_block(ctx.blackboard, limit=3)
    rt_fix_block = f"{rt_fix_txt}\n\n" if rt_fix_txt else ""
    ledger_fix = _format_cognitive_ledger(ctx.blackboard, max_entries=3) if (ctx.blackboard.get("escalations") or ctx.last_qa_feedback) else ""
    ledger_fix_block = f"{ledger_fix[:700]}\n\n" if ledger_fix else ""
    unlocked = ctx.blackboard.get("unlocked_regressions") or []
    unlock_block = ""
    if unlocked:
        lines = [
            "RED-PHASE LOCK RELEASED BY THE ARCHITECT (you may correct these tests):",
        ]
        for item in unlocked[-3:]:
            lines.append(
                f"  * {item.get('name')} ({item.get('path')}): {item.get('reason')}"
            )
        lines.append(
            "Correct the released test with write_regression_test and re-verify the Red->Green pair."
        )
        unlock_block = "\n".join(lines) + "\n\n"
    last_test_failure = ctx.state.stuck_status().get("last_test_failure") or {}
    observed_failures = list(getattr(ctx.state, "_existing_test_failures", []) or [])
    failure_evidence = (
        "Observed Cargo test failure evidence (check observed_revision; a later edit may have changed it):\n"
        + json.dumps({"current_revision": getattr(ctx.state, "_revision", None),
                      "last_failure": last_test_failure,
                      "existing_test_failures": observed_failures}, ensure_ascii=False, indent=2)
        + "\n\n"
    ) if last_test_failure or observed_failures else ""
    esc_note = (
        "If stuck, call escalate_for_replan WITHOUT restoring pre_fix; Coordinator preserves verified unrelated units; follow the handoff card's failure_route."
        if allow_escalate_now
        else "Final repair phase (escalation limit reached): resolve remaining test/edit issues directly and call submit_for_qa."
    )
    fix_prompt = (
        f"Issue:\n{ctx.issue}\n\n"
        f"Repair Handoff Card (compact; use targeted reads for missing details):\n{handoff_card}\n\n"
        f"Temporary Regression Test(s):\n{repro_fix_txt}\n\n"
        f"Targeted Source Excerpts:\n{shared_fix_ctx}\n\n"
        f"{impact_fix_txt}"
        f"{sibling_fix_block}"
        f"{rt_fix_block}"
        f"{cur_diff_txt}"
        f"{downstream_note}"
        f"{unlock_block}"
        f"{ledger_fix_block}"
        f"{qa_block}"
        f"{failure_evidence}"
        "Implement the fix with minimal edits, pass all temporary regression tests + relevant existing tests, "
        f"and call submit_for_qa(summary=...). {esc_note}"
    )
    fix_prompt_breakdown = {
        "issue_chars": len(ctx.issue or ""),
        "handoff_card_chars": len(handoff_card),
        "repro_tests_chars": len(repro_fix_txt),
        "shared_ctx_chars": len(shared_fix_ctx),
        "impact_chars": len(impact_fix_txt),
        "cur_diff_chars": len(cur_diff_txt),
        "downstream_chars": len(downstream_note),
        "qa_feedback_chars": len(qa_block),
        "test_failure_evidence_chars": len(failure_evidence),
        "total_chars": len(fix_prompt),
    }
    ctx.state._submit_hint_override = _fixer_budget_hint
    fix_payload, fix_outcome = _run_scheduled_fixer(
        ctx.prompts_mod.FIXER_PROMPT, fix_prompt, fix_tools, fix_holder,
        coordinator=ctx.unit_coordinator, allow_escalate=allow_escalate_now,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=fixer_cap_now, reserve_floor=fixer_reserve_now,
        history=ctx.fix_session_history,
        attempt=attempt, max_continuations=fixer_continuations,
        continuation_fn=lambda r, s: (
            "Verification passed - call submit_for_qa(summary=...) now!"
            if ctx.state.verified() and _extract_selected_source_paths(ctx.state)
            else f"Continue repair and verification ({ctx.state.missing_verification_steps()}), then call submit_for_qa."
        ),
    )
    ctx.fix_session_history = fix_holder.get("history") or ctx.fix_session_history
    ctx.state._submit_hint_override = None
    _merge_activity_into_blackboard(ctx.blackboard, fix_activity)
    return {
        "fix_payload": fix_payload,
        "fix_outcome": fix_outcome,
        "in_rescue_pass": in_rescue_pass,
        "fix_prompt_breakdown": fix_prompt_breakdown,
    }


def _record_escalation(
    ctx: SimpleNamespace,
    *,
    from_role: str,
    to_role: str,
    failure_route: str,
    reason: str,
    handoff_stage: str | None = None,
    handoff_to_role: str | None = None,
    handoff_extra: dict[str, Any] | None = None,
) -> None:
    ctx.escalations_used += 1
    ctx.blackboard["last_failure_route"] = failure_route
    ctx.blackboard["escalations"].append({
        "attempt": ctx.escalations_used,
        "reason": reason,
        "repair_units": ctx.unit_coordinator.status(),
        "failure_route": failure_route,
        "failed_plan": ctx.blackboard.get("repair_plan"),
        "stuck_status": ctx.state.stuck_status(),
        "existing_test_failures": list(getattr(ctx.state, "_existing_test_failures", [])),
    })
    _append_cognitive_entry(
        ctx,
        source=from_role,
        actual=reason,
        falsified=str((ctx.blackboard.get("repair_plan") or {}).get("selected_chain_id") or ""),
    )
    if ctx.trace:
        ctx.trace.record(
            "escalation",
            from_role=from_role,
            to_role=to_role,
            reason=reason,
            attempt=ctx.escalations_used,
            failure_route=failure_route,
        )
        if handoff_stage:
            _record_handoff_snapshot(
                ctx.trace,
                stage=handoff_stage,
                from_role=from_role,
                to_role=handoff_to_role or to_role,
                attempt=ctx.escalations_used + ctx.qa_rounds,
                features=_build_fixer_handoff_features(ctx.state, ctx.blackboard, det_qa=None),
                extra=handoff_extra or {},
            )
    ctx.state.reset_stuck_counters()
    ctx.fix_session_history = None


def _exec_det_qa_step(
    ctx: SimpleNamespace,
    *,
    fix_payload: dict[str, Any] | None,
    fix_outcome: str,
    in_rescue_pass: bool,
    fix_prompt_breakdown: dict[str, Any],
    attempt: int,
) -> dict[str, Any]:
    _prune_unreproduced_regression_targets(ctx.state, trace=ctx.trace)
    unreproduced_reason = (fix_payload or {}).get("unreproduced_reason", "")
    det_qa = run_deterministic_qa_checks(
        ctx.state, ctx.issue_contract, run_doctest_on_shift=True,
        unreproduced_reason=unreproduced_reason,
    )
    if not det_qa["ok"] and "Pending regression verification" in det_qa.get("reason", ""):
        rem_prune = _client_remaining_calls(ctx.client)
        if in_rescue_pass or fix_outcome in ("reserve_reached", "stage_cap_reached") or (rem_prune is not None and rem_prune <= ctx.budgets["verifier_reserve"] + 2):
            if _prune_secondary_unverified_regression_targets(ctx.state, trace=ctx.trace):
                det_qa = run_deterministic_qa_checks(
                    ctx.state, ctx.issue_contract, run_doctest_on_shift=True,
                    unreproduced_reason=unreproduced_reason,
                )

    if (
        det_qa.get("ok")
        and not det_qa.get("passed_on_original")
        and hasattr(ctx.state, "verified")
        and ctx.state.verified()
        and hasattr(ctx.state, "_capture_snapshot")
    ):
        ctx.state._best_verified_snapshot = ctx.state._capture_snapshot()
    _update_milestones_and_kpi(ctx, "fixer", det_qa=det_qa)

    if ctx.trace:
        _record_handoff_snapshot(
            ctx.trace,
            stage="fixer_handoff",
            from_role="fixer",
            to_role="qa",
            attempt=attempt,
            features=_build_fixer_handoff_features(ctx.state, ctx.blackboard, det_qa=det_qa),
            extra={
                "action": (fix_payload or {}).get("action", "incomplete"),
                "outcome": fix_outcome,
                "in_rescue_pass": in_rescue_pass,
                "fix_prompt_breakdown": fix_prompt_breakdown,
            },
        )
    return det_qa


def _handle_low_budget_det_qa_bypass(ctx: SimpleNamespace, det_qa: dict[str, Any]) -> str:
    selected = det_qa["selected"]
    hygiene = det_qa["hygiene"]
    missing_apis = det_qa["missing_contract_apis"]
    ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
    if ctx.trace:
        consistency_pending = bool(ctx.blackboard.get("_qa_repair_pending"))
        if consistency_pending:
            _record_consistency_blocked(
                ctx.trace, ctx.blackboard, ctx.state.patch, ctx.blackboard.get("_last_qa_payload"),
                reason="Verifier rejection was followed by budget exhaustion before a repair could be re-verified.",
                attempt=ctx.qa_rounds + 1,
                decision="REJECT",
            )
            ctx.trace.record("qa_gate", deterministic_ok=True, llm_decision="CONSISTENCY_BLOCKED", missing_apis=missing_apis)
        else:
            ctx.trace.record("qa_gate", deterministic_ok=True, llm_decision="BYPASS_LOW_BUDGET", missing_apis=missing_apis)
        _record_plan_consistency_audit(
            ctx.trace, ctx.blackboard, ctx.state.patch, None,
            attempt=ctx.qa_rounds + 1, outcome="bypassed_low_budget",
        )
        _record_handoff_snapshot(
            ctx.trace,
            stage="verifier_handoff",
            from_role="verifier",
            to_role="submission",
            attempt=ctx.qa_rounds + 1,
            features=_build_verifier_handoff_features(ctx.blackboard.get("_last_qa_payload") if consistency_pending else None),
            extra={
                "decision": "CONSISTENCY_BLOCKED" if consistency_pending else "BYPASS_LOW_BUDGET",
                "outcome": "blocked" if consistency_pending else "bypassed",
                "ver_prompt_chars": 0,
            },
        )
    return ctx.state.patch


def _exec_verifier_step(ctx: SimpleNamespace, det_qa: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    selected = det_qa["selected"]
    hygiene = det_qa["hygiene"]
    ver_activity: dict[str, Any] = {"files_read": [], "symbols_queried": []}
    ctx.blackboard["_last_det_qa"] = det_qa
    ver_handoff, ver_holder = _make_handoff_tools("verifier", ctx.state, ctx.blackboard, ver_activity)
    ver_tools = _wrap_tools_for_role(
        "verifier", ctx.tools_by_name, list(_VERIFIER_TOOLS),
        ver_handoff, ver_holder, ctx.state, ctx.client, _client_calls_made(ctx.client),
        ctx.budgets["verifier_cap"], ver_activity,
        blackboard=ctx.blackboard,
    )
    verifier_patch = hygiene.get("patch") or ctx.state.build_patch(selected)
    ver_prompt = _build_verifier_prompt(ctx.issue, ctx.issue_contract, det_qa, ctx.state, ctx.blackboard)
    ver_payload, ver_outcome = _run_role_agent(
        "verifier", ctx.prompts_mod.VERIFIER_PROMPT, ver_prompt, ver_tools, ver_holder,
        model=ctx.model, api_key=ctx.api_key, base_url=ctx.base_url, client=ctx.client, trace=ctx.trace,
        compress_fn=ctx.compress_fn, create_agent_fn=ctx.create_agent_fn,
        chat_model_factory=ctx.chat_model_factory, role_callback_cls=ctx.role_callback_cls,
        stage_cap=ctx.budgets["verifier_cap"], reserve_floor=0,
        attempt=ctx.qa_rounds + 1, max_continuations=1,
        continuation_fn=lambda r, s: "Call submit_qa_decision('APPROVE' or 'REJECT', ...); when reporting plan_consistency='conflict', populate the `explanation` parameter with issue contract and test/compile/runtime/caller evidence.",
        handoff_only_tools=ver_handoff,
        wrapup_prompt="Verification cap reached. Call submit_qa_decision('APPROVE' or 'REJECT', ...) IMMEDIATELY; if plan_consistency='conflict', set `explanation` to cite the issue contract and concrete test/compile/caller evidence.",
    )
    if not ver_payload:
        ver_payload = {
            "decision": "REJECT",
            "summary": "Verifier did not return a structured QA decision before its stage budget ended.",
            "missing_requirements": [],
            "objections": ["No structured Verifier decision was returned; the patch requires another audit before submission."],
            "plan_consistency": "not_checked",
            "plan_conflicts": [],
        }
    decision = str(ver_payload.get("decision", "REJECT")).strip().upper()
    if decision not in ("APPROVE", "REJECT"):
        decision = "REJECT"
        ver_payload["decision"] = decision
    if ver_payload:
        ctx.blackboard["qa_history"].append(dict(ver_payload))
    if ctx.trace:
        ctx.trace.record(
            "qa_gate", deterministic_ok=True, llm_decision=decision, payload=ver_payload,
            qa_round=ctx.qa_rounds + 1, reproduction=det_qa.get("reproduction"),
            unreproduced_reason=det_qa.get("unreproduced_reason"),
        )
        _record_plan_consistency_audit(
            ctx.trace, ctx.blackboard, verifier_patch, ver_payload,
            attempt=ctx.qa_rounds + 1, outcome=ver_outcome,
        )
        _record_handoff_snapshot(
            ctx.trace,
            stage="verifier_handoff",
            from_role="verifier",
            to_role=("submission" if decision == "APPROVE" else "fixer"),
            attempt=ctx.qa_rounds + 1,
            features=_build_verifier_handoff_features(ver_payload),
            extra={
                "decision": decision,
                "outcome": ver_outcome,
                "ver_prompt_chars": len(ver_prompt),
            },
        )
    return decision, ver_payload, ver_outcome


def _resolve_fallback_patch(ctx: SimpleNamespace, *, error_message: str = "Model API call limit reached") -> str:
    fallback = _clean_and_audit_fallback_patch(
        ctx.state, ctx.issue_contract, ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True), trace=ctx.trace,
    )
    if fallback:
        if ctx.trace:
            ctx.trace.record("auto_submit_verified", patch=fallback, stage="deterministic_qa_last_resort")
        return fallback
    degraded = _try_degraded_patch_fallback(
        ctx.state, trace=ctx.trace, allow_unverified_compiling=True,
        issue_contract=ctx.issue_contract, blackboard=ctx.blackboard,
    )
    if degraded:
        return degraded
    raise RuntimeError(error_message)


def run_graph_agent(
    repo: Path,
    issue: str,
    model: str,
    api_key: str,
    base_url: str | None = None,
    *,
    tools: list[Any],
    state: Any,
    client: Any,
    trace: Any = None,
    max_api_calls: int | None = 150,
    compress_fn: Any,
    create_agent_fn: Any,
    chat_model_factory: Any,
    prompts_mod: Any,
    role_callback_cls: Any = None,
) -> str:
    """Execute the dynamic Agent Graph G_t=(A, E_t) built on LangGraph StateGraph + Command."""
    ctx = _init_orchestration_ctx(
        repo, issue, model, api_key, base_url,
        tools=tools, state=state, client=client, trace=trace, max_api_calls=max_api_calls,
        compress_fn=compress_fn, create_agent_fn=create_agent_fn, chat_model_factory=chat_model_factory,
        prompts_mod=prompts_mod, role_callback_cls=role_callback_cls, topology="graph",
    )

    last_progress_sig: list[Any] = [None]

    def _transition(
        state_in: RepairGraphState,
        from_role: str,
        to_role: str,
        relation: str,
        reason: str = "",
        *,
        update: dict[str, Any] | None = None,
    ) -> Command[Any]:
        step_num = len(state_in.get("transition_history") or []) + 1
        cstats = ctx.blackboard.setdefault("coord_stats", {})
        cstats["total_transitions"] = int(cstats.get("total_transitions", 0)) + 1
        if from_role in ("fixer", "verifier") and to_role not in (END, "fallback"):
            try:
                sig_now = _repair_progress_signature(ctx.state)
                if last_progress_sig[0] is not None and sig_now == last_progress_sig[0]:
                    cstats["zero_delta_handoffs"] = int(cstats.get("zero_delta_handoffs", 0)) + 1
                last_progress_sig[0] = sig_now
            except Exception:
                pass
        if ctx.trace:
            ctx.trace.record(
                "graph_transition",
                from_role=from_role,
                to_role=to_role,
                relation=relation,
                reason=str(reason or "")[:240],
                step=step_num,
            )
        payload = {
            **(update or {}),
            "previous_role": from_role,
            "current_role": to_role if to_role != END else "submission",
            "edge_relation": relation,
            "edge_reason": str(reason or "")[:240],
            "transition_history": [{"step": step_num, "from": from_role, "to": str(to_role), "relation": relation}],
        }
        return Command(goto=to_role, update=payload)

    def navigator_node(state_in: RepairGraphState) -> Command[Literal["suggester", "fixer", "fallback"]]:
        rem = _client_remaining_calls(ctx.client)
        if rem is not None and rem <= 0:
            return _transition(state_in, "navigator", "fallback", "budget_exhausted", "Model API call limit reached")
        reloc_reason = (state_in.get("relocalize_reason") or "").strip()
        if not reloc_reason and ctx.blackboard.get("localization") is None:
            route, reasons, _outcome, _auto = _exec_navigator_initial(ctx)
            target = "suggester" if route == "planned" else "fixer"
            return _transition(
                state_in, "navigator", target, f"handoff_{route}", "; ".join(reasons),
                update={"route": route, "relocalize_reason": ""},
            )
        to_role, reasons, _outcome, _new_nav = _exec_navigator_relocalize(
            ctx, reloc_reason or "Relocalization requested",
            attempt=ctx.escalations_used + 1, allow_fast_return=True,
        )
        next_route = "planned" if to_role == "suggester" else "fast"
        ctx.route = next_route
        relation = "relocalized_to_plan" if to_role == "suggester" else "relocalized_fast"
        return _transition(
            state_in, "navigator", to_role, relation, "; ".join(reasons),
            update={"route": next_route, "relocalize_reason": ""},
        )

    def suggester_node(state_in: RepairGraphState) -> Command[Literal["fixer", "navigator", "fallback"]]:
        rem = _client_remaining_calls(ctx.client)
        if rem is not None and rem <= 0:
            return _transition(state_in, "suggester", "fallback", "budget_exhausted", "Model API call limit reached")
        if rem is not None and rem <= ctx.budgets["verifier_reserve"]:
            return _transition(state_in, "suggester", "fixer", "reserve_skip_plan", "Remaining budget reserved for verification")
        outcome_kind, sug_payload, _sug_out, _bd = _exec_suggester_step(ctx, attempt=ctx.escalations_used + 1)
        if outcome_kind == "relocalize":
            reason = str((sug_payload or {}).get("reason", ""))
            return _transition(
                state_in, "suggester", "navigator", "relocalize", reason,
                update={"relocalize_reason": reason},
            )
        return _transition(
            state_in, "suggester", "fixer", (sug_payload or {}).get("action", "plan"), "RepairPlan ready",
            update={"route": "planned"},
        )

    def fixer_node(state_in: RepairGraphState) -> Command[Literal["deterministic_qa", "suggester", "navigator", "fallback"]]:
        rem = _client_remaining_calls(ctx.client)
        if rem is not None and rem <= 0:
            return _transition(state_in, "fixer", "fallback", "budget_exhausted", "Model API call limit reached")
        fix_res = _exec_fixer_step(ctx, attempt=ctx.escalations_used + ctx.qa_rounds + 1)
        fix_payload = fix_res["fix_payload"]
        fix_outcome = fix_res["fix_outcome"]
        if fix_payload and fix_payload.get("action") == "escalate" and ctx.escalations_used < ctx.max_escalations:
            reason = str(fix_payload.get("reason", "stuck"))
            if _is_env_dependency_blocker(reason):
                ctx.blackboard["environment_blocker"] = True
            stuck = ctx.state.stuck_status()
            if fix_payload.get("candidate_comparison"):
                failure_route, to_role = "architect", "suggester"
            else:
                failure_route, to_role = _resolve_escalation_target(ctx, _classify_failure_route(reason, stuck))
            if to_role == "suggester" and not fix_payload.get("candidate_comparison"):
                prune, prune_reason = _should_prune_suggester_replan(ctx, max_replans=1)
                if prune:
                    ctx.blackboard["pruned_replans"] = int(ctx.blackboard.get("pruned_replans") or 0) + 1
                    ctx.blackboard["replan_pruned"] = True
                    if ctx.trace:
                        ctx.trace.record("graph_edge_pruned", from_role="fixer", to_role="suggester", reason=prune_reason)
                    dest = "deterministic_qa" if _extract_selected_source_paths(ctx.state) else "fallback"
                    return _transition(
                        state_in, "fixer", dest, "prune_no_progress", prune_reason,
                        update={
                            "fix_payload": fix_payload,
                            "fix_outcome": fix_outcome,
                            "in_rescue_pass": fix_res["in_rescue_pass"],
                            "fix_prompt_breakdown": fix_res["fix_prompt_breakdown"],
                            "error_message": prune_reason,
                        },
                    )
            _record_escalation(
                ctx,
                from_role="fixer",
                to_role=to_role,
                failure_route=failure_route,
                reason=reason,
                handoff_stage="fixer_handoff",
                handoff_extra={
                    "action": "escalate",
                    "outcome": fix_outcome,
                    "escalate_reason": reason[:240],
                    "failure_route": failure_route,
                    "in_rescue_pass": fix_res["in_rescue_pass"],
                    "fix_prompt_breakdown": fix_res["fix_prompt_breakdown"],
                },
            )
            ctx.last_qa_feedback = ""
            if to_role == "navigator":
                return _transition(
                    state_in, "fixer", "navigator", "relocalize_direct", reason,
                    update={"relocalize_reason": reason, "last_qa_feedback": ""},
                )
            ctx.route = "planned"
            return _transition(
                state_in, "fixer", "suggester", "replan", reason,
                update={"route": "planned", "last_qa_feedback": ""},
            )
        lock_report = ctx.state.locked_regression_report() if hasattr(ctx.state, "locked_regression_report") else {}
        rem_after_fix = _client_remaining_calls(ctx.client)
        cur_rev = getattr(ctx.state, "_revision", None)
        reg_keys_now = set(ctx.state.get_regression_targets().keys()) if hasattr(ctx.state, "get_regression_targets") else set()
        regs_all_passed = bool(reg_keys_now) and reg_keys_now <= (getattr(ctx.state, "_passed_regressions", set()) or set())
        if (
            not ctx.state.verified()
            and not regs_all_passed
            and lock_report.get("violations")
            and lock_report.get("locked")
            and ctx.blackboard.get("_red_lock_escalated_rev") != cur_rev
            and ctx.escalations_used < ctx.max_escalations
            and (rem_after_fix is None or rem_after_fix > ctx.budgets["verifier_reserve"] + 5)
        ):
            ctx.blackboard["_red_lock_escalated_rev"] = cur_rev
            v_summary = "; ".join(
                f"{v.get('path')}({v.get('action')} x{v.get('count', 1)})"
                for v in (lock_report.get("violations") or [])[:3]
            )
            reason = f"Fixer hit Red-phase lock violation(s) on {v_summary}; inspect locked oracle and release/replan if wrong"
            _record_escalation(
                ctx,
                from_role="fixer",
                to_role="suggester",
                failure_route="architect",
                reason=reason,
                handoff_stage="fixer_handoff",
                handoff_extra={
                    "action": "red_lock_escalate",
                    "outcome": fix_outcome,
                    "escalate_reason": reason[:240],
                    "failure_route": "architect",
                    "in_rescue_pass": fix_res["in_rescue_pass"],
                    "fix_prompt_breakdown": fix_res["fix_prompt_breakdown"],
                },
            )
            ctx.last_qa_feedback = ""
            ctx.route = "planned"
            return _transition(
                state_in, "fixer", "suggester", "replan_red_lock", reason,
                update={"route": "planned", "last_qa_feedback": ""},
            )
        return _transition(
            state_in, "fixer", "deterministic_qa", (fix_payload or {}).get("action", "qa"), fix_outcome,
            update={
                "fix_payload": fix_payload,
                "fix_outcome": fix_outcome,
                "in_rescue_pass": fix_res["in_rescue_pass"],
                "fix_prompt_breakdown": fix_res["fix_prompt_breakdown"],
            },
        )

    def deterministic_qa_node(
        state_in: RepairGraphState,
    ) -> Command[Literal["verifier", "fixer", "suggester", "navigator", "fallback", "__end__"]]:
        fix_payload = state_in.get("fix_payload")
        fix_outcome = state_in.get("fix_outcome", "")
        in_rescue_pass = bool(state_in.get("in_rescue_pass"))
        fix_prompt_breakdown = state_in.get("fix_prompt_breakdown") or {}
        det_qa = _exec_det_qa_step(
            ctx,
            fix_payload=fix_payload,
            fix_outcome=fix_outcome,
            in_rescue_pass=in_rescue_pass,
            fix_prompt_breakdown=fix_prompt_breakdown,
            attempt=ctx.escalations_used + ctx.qa_rounds + 1,
        )
        rem = _client_remaining_calls(ctx.client)
        if not det_qa["ok"]:
            if (rem is not None and rem <= 1) or fix_outcome in ("reserve_reached", "stage_cap_reached") or in_rescue_pass:
                raw_fallback = ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True)
                fallback = _clean_and_audit_fallback_patch(ctx.state, ctx.issue_contract, raw_fallback, trace=ctx.trace)
                if fallback:
                    if rem is not None and rem >= 3 and not in_rescue_pass:
                        det_qa = run_deterministic_qa_checks(ctx.state, ctx.issue_contract, run_doctest_on_shift=False)
                    if not det_qa["ok"] or rem is None or rem <= 2 or in_rescue_pass:
                        if ctx.trace:
                            ctx.trace.record("auto_submit_verified", patch=fallback, stage="deterministic_qa_fallback")
                        return _transition(
                            state_in, "deterministic_qa", END, "verified_snapshot_fallback", det_qa.get("reason", ""),
                            update={"final_patch": fallback, "det_qa": det_qa},
                        )

        if not det_qa["ok"]:
            if fix_outcome == "reserve_reached" or (rem is not None and rem <= ctx.budgets["verifier_reserve"]):
                if not ctx.rescue_attempted and (rem is None or rem >= 2) and _extract_selected_source_paths(ctx.state):
                    msg = (
                        f"LOW BUDGET RESCUE ({rem} API calls remaining): Deterministic QA failed with: {det_qa['reason']}. "
                        "Fix ONLY this verification blocker (e.g., run the missing cargo_test or fix/remove a broken temporary regression test) "
                        "and call submit_for_qa immediately."
                    )
                    ctx.last_qa_feedback = msg
                    ctx.fix_session_history = None
                    if ctx.trace:
                        ctx.trace.record("qa_gate", deterministic_ok=False, reason=det_qa["reason"], qa_round=ctx.qa_rounds + 1, rescue=True)
                    return _transition(
                        state_in, "deterministic_qa", "fixer", "rescue_fix", det_qa["reason"],
                        update={"last_qa_feedback": msg},
                    )
                return _transition(
                    state_in, "deterministic_qa", "fallback", "reserve_exhausted", det_qa["reason"],
                    update={"error_message": f"Agent failed deterministic QA verification: {det_qa['reason']}"},
                )

            stuck_now = ctx.state.stuck_status()
            if _is_env_dependency_blocker(det_qa.get("reason", "")):
                ctx.blackboard["environment_blocker"] = True
            should_escalate = (
                not ctx.state.verified()
                and not ctx.blackboard.get("environment_blocker")
                and not ctx.blackboard.get("replan_pruned")
                and ctx.escalations_used < ctx.max_escalations
                and (rem is None or rem > ctx.budgets["verifier_reserve"] + 6)
                and (
                    fix_outcome == "stage_cap_reached"
                    or stuck_now["compile_repeats"] >= 2
                    or stuck_now["test_repeats"] >= 2
                )
            )
            if should_escalate:
                failure_route, to_role = _resolve_escalation_target(
                    ctx, _classify_failure_route(det_qa.get("reason", ""), stuck_now)
                )
                reason = f"Fixer ended without passing verification ({fix_outcome}): {det_qa['reason']}"
                if to_role == "suggester":
                    prune, prune_reason = _should_prune_suggester_replan(ctx, max_replans=1)
                    if prune:
                        ctx.blackboard["pruned_replans"] = int(ctx.blackboard.get("pruned_replans") or 0) + 1
                        ctx.blackboard["replan_pruned"] = True
                        if ctx.trace:
                            ctx.trace.record("graph_edge_pruned", from_role="deterministic_qa", to_role="suggester", reason=prune_reason)
                        return _transition(
                            state_in, "deterministic_qa", "fallback", "prune_no_progress", prune_reason,
                            update={"error_message": f"{prune_reason}: {det_qa['reason']}"},
                        )
                _record_escalation(
                    ctx,
                    from_role="fixer",
                    to_role=to_role,
                    failure_route=failure_route,
                    reason=reason,
                )
                ctx.last_qa_feedback = ""
                if to_role == "navigator":
                    return _transition(
                        state_in, "deterministic_qa", "navigator", "escalate_relocalize", det_qa["reason"],
                        update={"relocalize_reason": reason, "last_qa_feedback": ""},
                    )
                ctx.route = "planned"
                return _transition(
                    state_in, "deterministic_qa", "suggester", "escalate_replan", det_qa["reason"],
                    update={"route": "planned", "last_qa_feedback": ""},
                )

            if ctx.qa_rounds < 1 and (rem is None or rem > ctx.budgets["verifier_reserve"] + 2):
                ctx.qa_rounds += 1
                prefix = (
                    "Architect replan was pruned (no further escalation); resolve this directly: "
                    if ctx.blackboard.get("replan_pruned")
                    else ""
                )
                msg = f"{prefix}Deterministic QA gate failed: {det_qa['reason']}"
                ctx.last_qa_feedback = msg
                ctx.fix_session_history = None
                if ctx.trace:
                    ctx.trace.record("qa_gate", deterministic_ok=False, reason=det_qa["reason"], qa_round=ctx.qa_rounds)
                return _transition(
                    state_in, "deterministic_qa", "fixer", "det_qa_retry", det_qa["reason"],
                    update={"last_qa_feedback": msg},
                )
            return _transition(
                state_in, "deterministic_qa", "fallback", "det_qa_exhausted", det_qa["reason"],
                update={"error_message": f"Agent failed deterministic QA verification: {det_qa['reason']}"},
            )

        rem = _client_remaining_calls(ctx.client)
        if rem is not None and rem <= 2:
            patch = _handle_low_budget_det_qa_bypass(ctx, det_qa)
            return _transition(
                state_in, "deterministic_qa", END, "low_budget_bypass", "Remaining API calls <= 2",
                update={"final_patch": patch, "det_qa": det_qa},
            )

        smoke_passed = sum(1 for item in (det_qa.get("existing_test_smoke") or []) if item.get("status") == "passed")
        plan_now = ctx.blackboard.get("repair_plan") or {}
        patch_now = (det_qa.get("hygiene") or {}).get("patch") or ""
        changed_files_now = set(_patch_file_changes(patch_now)) if patch_now else set()
        planned_files_now = {
            str(e.get("file") or "").replace("\\", "/")
            for e in (plan_now.get("ordered_edits") or [])
            if (e.get("action") or "modify").strip().lower() in ("modify", "add")
            and e.get("file")
            and not _is_non_prod_path(str(e.get("file")))
        }
        forbidden_tokens = {
            m.group(0).lstrip("./").replace("\\", "/")
            for entry in (plan_now.get("forbidden_edits") or [])
            for m in re.finditer(r"[A-Za-z0-9_./-]+\.(?:rs|toml|lock)\b", str(entry))
        }
        forbidden_file_touched = any(
            cf not in planned_files_now
            and (cf == tok or cf.endswith("/" + tok) or tok.endswith("/" + cf))
            for cf in changed_files_now
            for tok in forbidden_tokens
        )
        has_plan_conflict_risk = forbidden_file_touched or (
            bool(planned_files_now) and not (planned_files_now <= changed_files_now)
        )
        scope_mode_now = str(ctx.blackboard.get("scope_audit_mode") or "")
        scope_audit_required = bool(scope_mode_now) and (
            len(changed_files_now) <= 1
            or (
                scope_mode_now == "cross_binary"
                and not any(cf.endswith(("lib.rs", "metadata.rs", "manifest.rs")) for cf in changed_files_now)
            )
        )
        clean_det_qa_bypass = (
            (det_qa.get("reproduction") == "paired_red_green" or ctx.state.verified())
            and smoke_passed > 0
            and not scope_audit_required
            and not det_qa.get("passed_on_original")
            and not det_qa.get("missing_contract_apis")
            and not det_qa.get("existing_test_failures")
            and not det_qa.get("added_inline_tests")
            and not det_qa.get("modified_inline_tests")
            and not det_qa.get("static_manifest_tests")
            and not (det_qa.get("hygiene") or {}).get("doctest_shifts")
            and not has_plan_conflict_risk
        )
        if clean_det_qa_bypass:
            selected = det_qa["selected"]
            hygiene = det_qa["hygiene"]
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            if ctx.trace:
                ctx.trace.record(
                    "qa_gate", deterministic_ok=True, llm_decision="BYPASS_DET_QA_CLEAN",
                    missing_apis=[], smoke_passed=smoke_passed,
                )
            return _transition(
                state_in, "deterministic_qa", END, "det_qa_clean_bypass", "Paired Red-Green + smoke tests passed cleanly",
                update={"final_patch": ctx.state.patch, "det_qa": det_qa},
            )

        return _transition(
            state_in, "deterministic_qa", "verifier", "audit", "Deterministic checks passed",
            update={"det_qa": det_qa},
        )

    def verifier_node(state_in: RepairGraphState) -> Command[Literal["fixer", "suggester", "navigator", "__end__"]]:
        det_qa = state_in.get("det_qa") or {}
        selected = det_qa["selected"]
        hygiene = det_qa["hygiene"]
        decision, ver_payload, _ver_outcome = _exec_verifier_step(ctx, det_qa)
        _update_milestones_and_kpi(ctx, "verifier", det_qa=det_qa, ver_payload=ver_payload)

        if decision == "APPROVE":
            ctx.blackboard["_qa_repair_pending"] = False
            ctx.blackboard.pop("_last_qa_payload", None)
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            return _transition(
                state_in, "verifier", END, "approve", ver_payload.get("summary", ""),
                update={"final_patch": ctx.state.patch},
            )

        ctx.blackboard["_qa_repair_pending"] = True
        ctx.blackboard["_last_qa_payload"] = dict(ver_payload)
        _reconcile_plan_with_qa_rejection(ctx.blackboard, ver_payload)
        _append_cognitive_entry(
            ctx,
            source="verifier",
            actual="; ".join(
                [str(x) for x in (ver_payload.get("missing_requirements") or [])]
                + [str(x) for x in (ver_payload.get("objections") or [])]
            ) or str(ver_payload.get("summary") or "REJECT"),
        )
        repair_feedback = _format_qa_repair_feedback(ver_payload, round_number=ctx.qa_rounds + 1)
        rem_after_qa = _client_remaining_calls(ctx.client)
        if not ctx.qa_repair_loop_enabled:
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            if ctx.trace:
                ctx.trace.record(
                    "qa_repair_cycle",
                    outcome="bypassed",
                    reason="RUSTBENCH_QA_REPAIR_LOOP is disabled for the control arm.",
                    qa_round=ctx.qa_rounds + 1,
                    plan_consistency=ver_payload.get("plan_consistency", "not_checked"),
                    plan_conflicts=list(ver_payload.get("plan_conflicts") or []),
                    patch=_feature_meta(ctx.state.patch),
                )
            return _transition(
                state_in, "verifier", END, "qa_loop_disabled", "RUSTBENCH_QA_REPAIR_LOOP disabled",
                update={"final_patch": ctx.state.patch},
            )
        cur_sig = _repair_progress_signature(ctx.state)
        prev_qa_sig = ctx.blackboard.get("_last_qa_reject_sig")
        ctx.blackboard["_last_qa_reject_sig"] = cur_sig
        active_regs = set(ctx.state.get_regression_targets().keys()) if hasattr(ctx.state, "get_regression_targets") else set()
        compile_failed_regs = getattr(ctx.state, "_compile_failed_regressions", set()) or set()
        has_compile_failed_reg = any((str(k[0]), k[1]) in compile_failed_regs for k in active_regs)
        repro_only_stall = (
            ctx.qa_rounds >= 1
            and prev_qa_sig is not None
            and cur_sig == prev_qa_sig
            and (det_qa.get("reproduction") in ("unreproduced_original_passed", "unverified") or det_qa.get("passed_on_original"))
            and not det_qa.get("existing_test_failures")
            and not det_qa.get("missing_contract_apis")
            and not has_compile_failed_reg
            and not [
                req for req in (ver_payload.get("missing_requirements") or [])
                if not any(tok in str(req).lower() for tok in ("reproduc", "regression", "oracle", "red-phase", "probe", "unverified"))
            ]
        )
        if repro_only_stall:
            best_raw = ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True)
            best_clean = _clean_and_audit_fallback_patch(ctx.state, ctx.issue_contract, best_raw, trace=ctx.trace) if best_raw else ""
            ctx.state.patch = best_clean or hygiene["patch"] or ctx.state.build_patch(selected)
            _record_consistency_blocked(
                ctx.trace, ctx.blackboard, ctx.state.patch, ver_payload,
                reason="QA halted after unchanged patch on reproduction-only rejection.",
                attempt=ctx.qa_rounds + 1,
            )
            return _transition(
                state_in, "verifier", END, "qa_stall_stop", "Unchanged patch on reproduction-only QA rejection",
                update={"final_patch": ctx.state.patch},
            )
        escalate_qa, esc_reason = _should_escalate_qa_to_architect(
            det_qa,
            ctx.blackboard["qa_history"],
            ctx.qa_rounds,
            unchanged_patch=(prev_qa_sig is not None and cur_sig == prev_qa_sig),
        )
        if escalate_qa and cur_sig in ctx.qa_escalation_sigs:
            best_raw = ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True)
            best_clean = _clean_and_audit_fallback_patch(ctx.state, ctx.issue_contract, best_raw, trace=ctx.trace) if best_raw else ""
            ctx.state.patch = best_clean or hygiene["patch"] or ctx.state.build_patch(selected)
            _record_consistency_blocked(
                ctx.trace, ctx.blackboard, ctx.state.patch, ver_payload,
                reason=f"QA escalation halted after zero progress since previous escalation: {esc_reason}",
                attempt=ctx.qa_rounds + 1,
            )
            return _transition(
                state_in, "verifier", END, "qa_stall_stop", esc_reason,
                update={"final_patch": ctx.state.patch},
            )
        effective_max_qa = 1 if ctx.route == "fast" else ctx.max_qa_rounds
        if ctx.qa_rounds >= effective_max_qa or (rem_after_qa is not None and rem_after_qa <= 4):
            ctx.state.patch = hygiene["patch"] or ctx.state.build_patch(selected)
            _record_consistency_blocked(
                ctx.trace, ctx.blackboard, ctx.state.patch, ver_payload,
                reason=(
                    "Verifier rejected the patch but no repair cycle remained "
                    f"(qa_rounds={ctx.qa_rounds}, remaining_calls={rem_after_qa})."
                ),
                attempt=ctx.qa_rounds + 1,
            )
            return _transition(
                state_in, "verifier", END, "qa_budget_end", "QA rounds or budget exhausted",
                update={"final_patch": ctx.state.patch},
            )

        ctx.qa_rounds += 1
        ctx.last_qa_feedback = repair_feedback
        if (
            escalate_qa
            and ctx.escalations_used < ctx.max_escalations
            and (rem_after_qa is None or rem_after_qa > ctx.budgets["verifier_reserve"] + 6)
        ):
            ctx.qa_escalation_sigs.add(cur_sig)
            failure_route, to_role = _resolve_escalation_target(
                ctx, _classify_failure_route(esc_reason + " " + repair_feedback, ctx.state.stuck_status())
            )
            if to_role == "suggester":
                prune, prune_reason = _should_prune_suggester_replan(ctx)
                if prune:
                    ctx.blackboard["pruned_replans"] = int(ctx.blackboard.get("pruned_replans") or 0) + 1
                    ctx.blackboard["replan_pruned"] = True
                    if ctx.trace:
                        ctx.trace.record("graph_edge_pruned", from_role="verifier", to_role="suggester", reason=prune_reason)
                    best_raw = ctx.state.auto_submit_verified_patch(allow_snapshot_fallback=True)
                    best_clean = _clean_and_audit_fallback_patch(ctx.state, ctx.issue_contract, best_raw, trace=ctx.trace) if best_raw else ""
                    ctx.state.patch = best_clean or hygiene["patch"] or ctx.state.build_patch(selected)
                    _record_consistency_blocked(
                        ctx.trace, ctx.blackboard, ctx.state.patch, ver_payload,
                        reason=f"{prune_reason}: {esc_reason}",
                        attempt=ctx.qa_rounds + 1,
                    )
                    return _transition(
                        state_in, "verifier", END, "qa_pruned_no_progress", prune_reason,
                        update={"final_patch": ctx.state.patch},
                    )
            _record_escalation(
                ctx,
                from_role="verifier",
                to_role=to_role,
                failure_route=failure_route,
                reason=f"Repeated Verifier rejection ({esc_reason}): {repair_feedback[:600]}",
            )
            if ctx.trace:
                ctx.trace.record(
                    "qa_repair_cycle",
                    outcome="scheduled",
                    qa_round=ctx.qa_rounds,
                    plan_consistency=ver_payload.get("plan_consistency", "not_checked"),
                    plan_conflicts=list(ver_payload.get("plan_conflicts") or []),
                    feedback=_feature_meta(repair_feedback),
                )
            if to_role == "navigator":
                return _transition(
                    state_in, "verifier", "navigator", "qa_escalate_navigator", esc_reason,
                    update={"relocalize_reason": esc_reason, "last_qa_feedback": repair_feedback},
                )
            ctx.route = "planned"
            return _transition(
                state_in, "verifier", "suggester", "qa_escalate_architect", esc_reason,
                update={"route": "planned", "last_qa_feedback": repair_feedback},
            )

        if ctx.trace:
            ctx.trace.record(
                "qa_repair_cycle",
                outcome="scheduled",
                qa_round=ctx.qa_rounds,
                plan_consistency=ver_payload.get("plan_consistency", "not_checked"),
                plan_conflicts=list(ver_payload.get("plan_conflicts") or []),
                feedback=_feature_meta(repair_feedback),
            )
        ctx.fix_session_history = None
        return _transition(
            state_in, "verifier", "fixer", "qa_reject_fix", ver_payload.get("summary", ""),
            update={"last_qa_feedback": repair_feedback},
        )

    def fallback_node(state_in: RepairGraphState) -> Command[Literal["__end__"]]:
        patch = _resolve_fallback_patch(ctx, error_message=state_in.get("error_message") or "Model API call limit reached")
        return _transition(
            state_in, "fallback", END, "fallback_submit", "Recovered fallback patch",
            update={"final_patch": patch},
        )

    builder = StateGraph(RepairGraphState)
    builder.add_node("navigator", navigator_node)
    builder.add_node("suggester", suggester_node)
    builder.add_node("fixer", fixer_node)
    builder.add_node("deterministic_qa", deterministic_qa_node)
    builder.add_node("verifier", verifier_node)
    builder.add_node("fallback", fallback_node)
    builder.add_edge(START, "navigator")
    compiled = builder.compile()

    initial_state: RepairGraphState = {
        "current_role": "navigator",
        "previous_role": "issue",
        "edge_relation": "start",
        "edge_reason": "",
        "route": "planned",
        "relocalize_reason": "",
        "last_qa_feedback": "",
        "fix_payload": None,
        "fix_outcome": "",
        "in_rescue_pass": False,
        "fix_prompt_breakdown": {},
        "det_qa": None,
        "final_patch": "",
        "error_message": "",
        "transition_history": [],
    }
    try:
        final_state = compiled.invoke(initial_state, config={"recursion_limit": max(64, (max_api_calls or 150) * 2)})
        return str((final_state or {}).get("final_patch") or "")
    except Exception as exc:
        if getattr(exc, "is_api_server_error", False):
            raise
        fallback = _try_degraded_patch_fallback(
            state, trace=trace, allow_unverified_compiling=True,
            issue_contract=ctx.issue_contract, blackboard=ctx.blackboard,
        )
        if fallback:
            if trace:
                trace.record("auto_submit_after_error", error=str(exc), error_type=type(exc).__name__)
            return fallback
        raise
    finally:
        _emit_coordination_metrics(ctx)
