"""Issue contract extraction, stage budget allocation, horizontal scope, and adaptive routing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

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

_hooks = _load_locate_module("orchestration/facade_hooks.py")
_common = _load_locate_module("orchestration/common.py")
_bb_views = _load_locate_module("orchestration/blackboard_views.py")
_rust_impact = _load_locate_module("rust_impact.py")


def _ctx_mod():
    return _load_locate_module("orchestration/context_and_handoff.py")


_StageBudgetReached = _common._StageBudgetReached
_StageReserveReached = _common._StageReserveReached
_AutoEscalate = _common._AutoEscalate
_TRIVIAL_BACKTICKS = _common._TRIVIAL_BACKTICKS
_read_overlaps_cached = _common.read_overlaps_cached


def extract_issue_contract(issue: str) -> dict[str, Any]:
    """Extract lightweight lexical anchors (symbols, files, and contract signals) from issue text."""
    text = issue or ""
    backticked = re.findall(
        r"\x60([A-Za-z_][A-Za-z0-9_:]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)"
        r"(?:\s*\([^`\n]{0,60}\)|\s*<[^`\n]{1,40}>)?\x60",
        text,
    )
    requested_symbols: list[str] = []
    seen: set[str] = set()
    for item in backticked:
        clean = item.strip(":")
        if clean and clean.lower() not in _TRIVIAL_BACKTICKS and clean not in seen:
            seen.add(clean)
            requested_symbols.append(clean)

    _STD_DERIVES = frozenset({
        "debug", "clone", "copy", "default", "partialeq", "eq", "partialord", "ord", "hash", "send", "sync",
    })
    for derive_grp in re.findall(r"\x60#\[derive\(([A-Za-z_][A-Za-z0-9_,\s:]*)\)\]\x60", text):
        for raw_d in derive_grp.split(","):
            clean = raw_d.strip().strip(":")
            leaf = clean.split("::")[-1].lower()
            if clean and leaf not in _TRIVIAL_BACKTICKS and leaf not in _STD_DERIVES and clean not in seen:
                seen.add(clean)
                requested_symbols.append(clean)

    title_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if title_line:
        for pat in (
            r"\b([A-Z][A-Za-z0-9_]*::[A-Za-z_][A-Za-z0-9_]*)\b",
            r"\b([A-Z][a-z0-9_]+[A-Z][A-Za-z0-9_]*)\b",
        ):
            for tok in re.findall(pat, title_line):
                clean = tok.strip(":")
                if clean and clean.lower() not in _TRIVIAL_BACKTICKS and clean not in seen:
                    seen.add(clean)
                    requested_symbols.append(clean)

    ref_scan_text = re.sub(r"(?m)^[^\n]*\b(?:TRACE|DEBUG|INFO|WARN|ERROR)\|[^\n]*$", "", text)
    referenced_files: list[str] = []
    seen_files: set[str] = set()
    for m in re.finditer(r"(?:blob/[0-9a-fA-F]{7,40}/|(?<![A-Za-z0-9_./-]))([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.rs)\b", ref_scan_text):
        fpath = m.group(1).lstrip("./")
        if fpath and fpath not in seen_files and not _is_non_prod_path(fpath):
            seen_files.add(fpath)
            referenced_files.append(fpath)

    new_api_candidates: list[str] = []
    seen_new_apis: set[str] = set()

    def _add_new_api(raw_cand: str) -> None:
        tok = _common.normalize_api_symbol(raw_cand)
        if not tok:
            return
        leaf = tok.split("::")[-1].lower()
        if leaf in _TRIVIAL_BACKTICKS or tok in seen_new_apis:
            return
        seen_new_apis.add(tok)
        new_api_candidates.append(tok)

    for raw_pub_bt in re.findall(
        r"\x60(pub(?:\([^`\n)]*\))?\s+(?:(?:async|unsafe|const)\s+)?(?:fn|struct|enum|trait|type)\s+[A-Za-z_][^`\n]{0,80})\x60",
        text,
    ):
        _add_new_api(raw_pub_bt)
    for raw_new_bt in re.findall(
        r"\b(?:add|introduce|expose|implement)\s+(?:a\s+|an\s+|the\s+)?(?:new\s+)?(?:public|pub)\s+"
        r"(?:(?:fn|method|function|struct|enum|trait|type|const|macro|api)\s+)?\x60([A-Za-z_][A-Za-z0-9_:<>]*(?:\s*\([^`\n]{0,60}\))?)\x60",
        text,
        re.IGNORECASE,
    ):
        _add_new_api(raw_new_bt)

    mentions_new_api = bool(
        new_api_candidates
        or re.search(
            r"\b(?:add|introduce|expose|provide|export|re-?export)\s+(?:a\s+|an\s+|the\s+)?(?:new\s+)?(?:public|pub)\s+"
            r"(?:api|fn|function|method|struct|enum|trait|type|const|macro)\b",
            text,
            re.IGNORECASE,
        )
    )
    mentions_trait_or_lifetime = bool(
        re.search(
            r"\b(?:traits?|lifetimes?|impl(?:\s+<|\s+[A-Z]|\s+for\b))\b|'(?!static\b|_+\b)[A-Za-z_]\w*(?!\s*')|\brpitit\b",
            text,
            re.IGNORECASE,
        )
    )
    mentions_lifetime_cleanup = bool(
        mentions_trait_or_lifetime
        and re.search(
            r"\b(?:remove|elide|drop|simplify|unnecessary|redundant|clean\s*up)\b[^\n]{0,80}\blifetimes?\b"
            r"|\blifetimes?\b[^\n]{0,80}\b(?:remove|elide|drop|simplify|unnecessary|redundant)\b"
            r"|\brpitit\b",
            text,
            re.IGNORECASE,
        )
    )
    mentions_cli_or_additive_flag = bool(
        re.search(
            r"\b(?:add|support|introduce|new)\b[^\n]{0,50}(?:--[a-z0-9][a-z0-9-]+|\b(?:cli\s+)?(?:flag|option|subcommand)\b)",
            text,
            re.IGNORECASE,
        )
    )
    exp_m = re.search(
        r"(?ims)^(?:#+\s*)?expected(?:\s+(?:result|behavior|behaviour|output))?\s*:?\s*\n?(.+?)(?:\n\s*\n|\Z)",
        text,
    )
    expected_result_excerpt = _common.compact_text(exp_m.group(1), 260) if exp_m else ""

    return {
        "requested_symbols": requested_symbols[:20],
        "referenced_files": referenced_files[:10],
        "new_api_candidates": new_api_candidates[:10],
        "expected_result_excerpt": expected_result_excerpt,
        "signals": {
            "mentions_new_api": mentions_new_api,
            "mentions_trait_or_lifetime": mentions_trait_or_lifetime,
            "mentions_lifetime_cleanup": mentions_lifetime_cleanup,
            "mentions_cli_or_additive_flag": mentions_cli_or_additive_flag,
            "mentions_test_change": False,
            "mentions_documentation": False,
            "requests_documentation_change": False,
        },
    }


def _infer_fallback_task_kind(issue: str) -> Literal["code", "docs_only", "test_update"]:
    """Tight imperative fallback used only when Navigator hits budget without submitting."""
    low = (issue or "").lower()
    if re.search(
        r"\b(?:add|update|fix|correct|revise|clarify|rewrite|improve)\s+"
        r"(?:(?:the|a|an|existing|project|public|relevant)\s+){0,4}"
        r"(?:documentation|docs?|readme|rustdoc|doc(?:umentation)?\s+comments?)\b"
        r"|\b(?:documentation|docs?|readme|rustdoc|doc\s+comments?)\s+"
        r"(?:should|must|needs?)\s+(?:to\s+)?(?:be\s+)?"
        r"(?:added|updated|fixed|corrected|revised|clarified|rewritten|improved)\b",
        low,
    ):
        return "docs_only"
    if re.search(
        r"\b(?:update|modify|adjust|rewrite|refresh)\s+"
        r"(?:(?:the|a|an|all|existing)\s+){0,3}"
        r"(?:unit\s+|integration\s+|snapshot\s+)?(?:tests?|snapshots?|fixtures?)\b",
        low,
    ):
        return "test_update"
    return "code"


def _apply_task_kind_to_context(
    blackboard: dict[str, Any] | None,
    state: Any,
    task_kind: str,
) -> Literal["code", "docs_only", "test_update"]:
    norm = (task_kind or "code").strip().lower()
    if norm not in ("code", "docs_only", "test_update"):
        norm = "code"
    if state is not None:
        state._allows_test_changes = (norm == "test_update")
    if isinstance(blackboard, dict):
        ic = blackboard.setdefault("issue_contract", {})
        sigs = ic.setdefault("signals", {})
        sigs["mentions_test_change"] = (norm == "test_update")
        sigs["requests_documentation_change"] = (norm == "docs_only")
        sigs["mentions_documentation"] = (norm == "docs_only")
    return norm  # type: ignore[return-value]


def allocate_stage_budgets(
    max_api_calls: int | None,
    *,
    skip_initial_navigator: bool = False,
    single_agent: bool = False,
) -> dict[str, int | None]:
    """Allocate per-stage caps and final QA reserve from a single global API_LIMIT."""
    if single_agent:
        return {
            "total": max_api_calls,
            "navigator_cap": 0,
            "suggester_cap": 0,
            "fixer_attempt_cap": max_api_calls if max_api_calls is not None else 150,
            "verifier_cap": 0,
            "verifier_reserve": 0,
        }
    if max_api_calls is None:
        return {
            "total": None,
            "navigator_cap": 20,
            "suggester_cap": 8,
            "fixer_attempt_cap": 85 if skip_initial_navigator else 65,
            "verifier_cap": 4,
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
            "fixer_attempt_cap": max(6, int(max_api_calls * 0.65)) if skip_initial_navigator else max(4, int(max_api_calls * 0.45)),
            "verifier_cap": 2,
            "verifier_reserve": reserve,
        }
    reserve = max(2, min(4, max_api_calls // 40))
    return {
        "total": max_api_calls,
        "navigator_cap": max(6, min(22, int(max_api_calls * 0.11))),
        "suggester_cap": max(3, min(12, int(max_api_calls * 0.06))),
        "fixer_attempt_cap": max(24, min(85, int(max_api_calls * 0.55))) if skip_initial_navigator else max(16, min(55, int(max_api_calls * 0.30))),
        "verifier_cap": max(3, min(4, reserve + 2)),
        "verifier_reserve": reserve,
    }


_client_calls_made = _common.client_calls_made
_client_remaining_calls = _common.client_remaining_calls
_is_non_prod_path = _common.is_non_prod_path
_is_shared_lib_path = _common.is_shared_lib_path


def _localization_signature(localization: dict[str, Any] | None) -> tuple[tuple[str, str], ...]:
    """Return a stable signature of localized production (path, symbol) pairs."""
    items: set[tuple[str, str]] = set()
    for ch in ((localization or {}).get("candidate_chains") or []):
        for node in (ch.get("nodes") or []):
            p = str(node.get("path") or "").replace("\\", "/").lstrip("./")
            if p and not _is_non_prod_path(p):
                items.add((p, str(node.get("symbol") or "").strip()))
    return tuple(sorted(items))


def _extract_trait_name(enclosing: str) -> str:
    m = re.search(r"\btrait\s+([A-Za-z_]\w*)", enclosing or "")
    return m.group(1) if m else ""


def _localization_impact_inputs(
    ckg: Any,
    chains: list[dict[str, Any]],
    target_files: set[str],
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Derive localized line numbers and breaking contract-item hits in CKG."""
    lines_by_file: dict[str, list[int]] = {}
    ranges_by_file: dict[str, list[tuple[int, int]]] = {}
    symbols_by_file: dict[str, set[str]] = {}
    contract_hits: dict[str, Any] = {
        "trait_contracts": set(),
        "export_macros": set(),
        "pub_enums": set(),
        "pub_structs": set(),
    }
    for ch in chains:
        for node in ch.get("nodes", []):
            rel = str(node.get("path") or "").replace("\\", "/").lstrip("./")
            if not rel or rel not in target_files:
                continue
            explicit_line = node.get("line")
            if isinstance(explicit_line, int) and not isinstance(explicit_line, bool) and explicit_line > 0:
                lines_by_file.setdefault(rel, []).append(explicit_line)
                ranges_by_file.setdefault(rel, []).append((explicit_line, explicit_line))
            else:
                l_start = int(node.get("line_start") or 1)
                l_end = int(node.get("line_end") or l_start)
                if l_start > 1 or l_end > 1:
                    l_end = max(l_start, l_end)
                    ranges_by_file.setdefault(rel, []).append((l_start, l_end))
                    sampled = list(range(l_start, min(l_end, l_start + 200) + 1, 5))
                    if l_end not in sampled:
                        sampled.append(l_end)
                    lines_by_file.setdefault(rel, []).extend(sampled)
            sym = str(node.get("symbol") or "").strip()
            if sym:
                symbols_by_file.setdefault(rel, set()).add(sym.split("::")[-1].removeprefix("r#"))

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
            file_ranges = ranges_by_file.get(rel, [])
            for item in getattr(parsed, "items", ()):
                if item.get("is_test"):
                    continue
                iname = str(item.get("name") or "").removeprefix("r#")
                ikind = str(item.get("kind") or "")
                enc = str(item.get("enclosing") or "")
                vis = str(item.get("vis") or "")
                s_ln = int(item.get("line") or 0)
                e_ln = int(item.get("end_line") or s_ln)
                sym_hit = bool(iname and iname in wanted_syms)
                range_hit = bool(file_ranges and any(rs <= e_ln and s_ln <= re_ for rs, re_ in file_ranges))
                if sym_hit and not file_lines and s_ln > 0:
                    lines_by_file.setdefault(rel, []).append(s_ln)
                elif range_hit and s_ln > 0 and ikind != "trait":
                    # Ensure narrow declarations covered inside a line_start..line_end range aren't skipped by step=5 sampling.
                    lines_by_file.setdefault(rel, []).append(s_ln)

                is_hit = range_hit if file_ranges else sym_hit
                if not is_hit:
                    continue

                if ikind == "trait":
                    header_end = int(item.get("header_end_line") or s_ln)
                    header_hit = (
                        any(rs <= header_end and s_ln <= re_ for rs, re_ in file_ranges)
                        if file_ranges
                        else sym_hit
                    )
                    if header_hit and iname:
                        contract_hits["trait_contracts"].add(iname)
                        if s_ln > 0:
                            lines_by_file.setdefault(rel, []).append(s_ln)
                elif ikind == "fn" and "trait " in enc:
                    if not item.get("has_body", True):
                        tr_name = _extract_trait_name(enc)
                        if tr_name:
                            contract_hits["trait_contracts"].add(tr_name)
                elif ikind in ("type", "const") and "trait " in enc:
                    tr_name = _extract_trait_name(enc)
                    if tr_name:
                        contract_hits["trait_contracts"].add(tr_name)
                elif ikind == "macro" and item.get("is_macro_export"):
                    if iname:
                        contract_hits["export_macros"].add(iname)
                elif ikind == "enum" and vis.startswith("pub"):
                    if iname:
                        contract_hits["pub_enums"].add(iname)
                elif ikind == "struct" and vis.startswith("pub"):
                    if iname:
                        contract_hits["pub_structs"].add(iname)
    return {k: sorted(set(v)) for k, v in lines_by_file.items() if v}, contract_hits


def _collect_horizontal_trait_scope(
    ckg: Any,
    seed_files: list[str],
    issue_text: str,
    *,
    contract: dict[str, Any] | None = None,
    bundle: dict[str, Any] | None = None,
    max_chars: int = 1200,
) -> dict[str, Any]:
    """Identify crate-wide pub traits with lifetimes and their workspace impl sites."""
    empty = {
        "active": False,
        "scope_info": {},
        "scope_text": "",
        "trait_names": [],
        "trait_files": [],
        "impl_surfaces": [],
        "impl_files": [],
        "impl_summary": "",
    }
    clean_seeds = list(dict.fromkeys(
        _common.norm_locate_node(f.split(":", 1)[0])
        for f in (seed_files or ())
        if f and not _is_non_prod_path(f.split(":", 1)[0])
    ))
    if ckg is None or not clean_seeds or not hasattr(ckg, "detect_scope_patterns"):
        return empty

    signals = (contract or {}).get("signals") or {}
    lt_param_re = re.compile(r"'(?!static\b|_+\b)[A-Za-z_]\w*")
    localized_has_lt = False
    localized_has_pub_trait = False
    local_trait_names: list[str] = []
    for spf in clean_seeds:
        try:
            pf = ckg.get_parsed_file((ckg.root / spf).resolve())
        except Exception:
            pf = None
        if pf is None:
            continue
        for it in getattr(pf, "items", ()) or ():
            if it.get("is_test") or it.get("kind") not in ("trait", "fn"):
                continue
            ctx_s = str(it.get("context") or "")
            if lt_param_re.search(ctx_s):
                localized_has_lt = True
            if it.get("kind") == "trait" and str(it.get("vis") or "").startswith("pub"):
                localized_has_pub_trait = True
                if it.get("name") and it["name"] not in local_trait_names:
                    local_trait_names.append(str(it["name"]))

    issue_txt = str(issue_text or "")
    cleanup_wording = bool(
        signals.get("mentions_lifetime_cleanup")
        or (bundle or {}).get("is_lifetime_cleanup")
        or (
            (localized_has_lt or localized_has_pub_trait)
            and bool(
                signals.get("mentions_trait_or_lifetime")
                or re.search(r"\b(?:all|across|every|multiple|lifetimes?|trait\s+signatures?)\b", issue_txt, re.I)
            )
        )
    )
    mentions_lt = bool(signals.get("mentions_trait_or_lifetime") or localized_has_lt or localized_has_pub_trait)
    try:
        scope_info = ckg.detect_scope_patterns(
            clean_seeds,
            issue_txt,
            mentions_lifetime=mentions_lt,
            lifetime_cleanup_wording=cleanup_wording,
        ) or {}
    except Exception:
        scope_info = {}

    active = bool(scope_info.get("crate_wide_lifetime_cleanup") or (localized_has_pub_trait and cleanup_wording))
    if not active:
        return {**empty, "scope_info": scope_info}

    scope_text = ""
    if hasattr(ckg, "summarize_horizontal_scope"):
        try:
            scope_text = str(ckg.summarize_horizontal_scope(clean_seeds, mode="lifetime", max_chars=max_chars) or "")
        except Exception:
            scope_text = ""

    trait_names = list(local_trait_names)
    trait_files: list[str] = []
    if (hasattr(ckg, "iter_parsed_files") or hasattr(ckg, "_all_parsed")) and hasattr(ckg, "manifest_for_path"):
        try:
            all_prod = ckg.iter_parsed_files(exclude_tests=True) if hasattr(ckg, "iter_parsed_files") else ckg._all_parsed(exclude_tests=True)
            seed_manifests = {ckg.manifest_for_path(f) for f in clean_seeds}
            for pf in all_prod:
                if ckg.manifest_for_path(pf.rel_path) not in seed_manifests:
                    continue
                for it in getattr(pf, "items", ()) or ():
                    if it.get("is_test"):
                        continue
                    enc = str(it.get("enclosing") or "")
                    ctx_s = str(it.get("context") or "")
                    is_pub_trait_item = (
                        (it.get("kind") == "trait" and str(it.get("vis") or "").startswith("pub"))
                        or ("pub trait " in enc)
                    )
                    if not is_pub_trait_item or not lt_param_re.search(ctx_s):
                        continue
                    t_name = ""
                    if it.get("kind") == "trait":
                        t_name = str(it.get("name") or "")
                    else:
                        m_tr = re.search(r"\btrait\s+([A-Za-z_]\w*)", enc)
                        if m_tr:
                            t_name = m_tr.group(1)
                    if t_name and t_name not in trait_names:
                        trait_names.append(t_name)
                    if pf.rel_path not in trait_files:
                        trait_files.append(pf.rel_path)
        except Exception:
            pass

    impl_surfaces: list[dict[str, Any]] = []
    impl_files: list[str] = []
    impl_summary = ""
    if trait_names:
        try:
            impl_surfaces = _rust_impact._trait_impl_surfaces_many(ckg, trait_names[:12], limit=16)
            impl_lines: list[str] = []
            for surf in impl_surfaces:
                p = _common.norm_locate_node(str(surf.get("path") or ""))
                if not p or _is_non_prod_path(p):
                    continue
                if p not in impl_files:
                    impl_files.append(p)
                tr = str(surf.get("trait") or "")
                ft = str(surf.get("for_type") or "")
                ln = surf.get("line") or 0
                impl_lines.append(f"- {p}:{ln} impl {tr} for {ft}".rstrip())
            if impl_lines:
                impl_summary = "Workspace Trait Impls (inspect/update alongside trait changes):\n" + "\n".join(impl_lines[:12])
        except Exception:
            pass

    return {
        "active": True,
        "scope_info": scope_info,
        "scope_text": scope_text,
        "trait_names": trait_names[:12],
        "trait_files": trait_files[:12],
        "impl_surfaces": impl_surfaces[:16],
        "impl_files": impl_files[:12],
        "impl_summary": impl_summary[:700],
    }


def _filter_core_implementation_files(
    effective_files: set[str],
    chains: list[dict[str, Any]],
    issue_contract: dict[str, Any],
    ckg: Any = None,
) -> set[str]:
    """Exclude pure re-export facade files when core implementation files remain."""
    if len(effective_files) <= 1 or ckg is None or not hasattr(ckg, "is_facade_file"):
        return set(effective_files)
    non_facade = {p for p in effective_files if not ckg.is_facade_file(p)}
    if not non_facade:
        return set(effective_files)

    req_syms_low = {
        str(s).split("::")[-1].strip().lower()
        for s in (issue_contract.get("requested_symbols") or [])
        if str(s).strip()
    }
    nodes_by_path: dict[str, list[dict[str, Any]]] = {}
    for ch in chains:
        for node in ch.get("nodes", []):
            p = node.get("path")
            if p in effective_files:
                nodes_by_path.setdefault(p, []).append(node)

    core_files = set(non_facade)
    for p in effective_files - non_facade:
        for node in nodes_by_path.get(p, []):
            nrole = (node.get("role") or "").strip().lower()
            leaf = str(node.get("symbol") or "").split("::")[-1].strip().lower()
            if nrole in ("root_candidate", "modify", "") and leaf and leaf in req_syms_low:
                core_files.add(p)
                break
    return core_files


_PLURAL_QUANT_RE = re.compile(r"\b(?:all|every|each|both|other|multiple|across)\b", re.I)
_scope_analyzer = _load_locate_module("ckg/scope_analyzer.py")


def _collect_horizontal_sibling_candidates(
    ckg: Any,
    effective_files: set[str],
    chains: list[dict[str, Any]],
    issue_txt: str,
) -> list[str]:
    """Find same-crate isomorphic sibling files using AST/CKG graph similarity."""
    if ckg is None or not effective_files or not (hasattr(ckg, "iter_parsed_files") or hasattr(ckg, "_all_parsed")):
        return []
    chain_syms = {
        str(n.get("symbol") or "").split("::")[-1].removeprefix("r#")
        for ch in (chains or ())
        for n in (ch.get("nodes") or ())
        if isinstance(n, dict) and n.get("symbol")
    }
    has_quantifier = bool(_PLURAL_QUANT_RE.search(issue_txt or ""))
    min_group = 2 if (has_quantifier or len(effective_files) >= 2) else 3
    if hasattr(ckg, "detect_isomorphic_siblings"):
        return ckg.detect_isomorphic_siblings(
            effective_files,
            chain_symbols=chain_syms,
            issue_text=issue_txt or "",
            min_group=min_group,
        )
    return _scope_analyzer.detect_isomorphic_siblings(
        ckg,
        effective_files,
        chain_symbols=chain_syms,
        issue_text=issue_txt or "",
        min_group=min_group,
    )


def _symbol_ref_sets(contract: dict[str, Any]) -> tuple[set[str], set[str], dict[str, set[str]], set[str]]:
    req_raw = [str(s).strip().strip("`") for s in (contract.get("requested_symbols") or ()) if str(s).strip()]
    req_leaves = {s.split("::")[-1].removeprefix("r#") for s in req_raw}
    req_roots = {s.split("::")[0].removeprefix("r#") for s in req_raw if "::" in s and s.split("::")[0][:1].isupper()}
    req_bare: set[str] = set()
    req_owned: dict[str, set[str]] = {}
    for s_raw in req_raw:
        parts = [p.strip().removeprefix("r#") for p in s_raw.split("::") if p.strip()]
        if not parts:
            continue
        leaf = parts[-1]
        if len(parts) >= 2 and parts[-2][:1].isupper():
            req_owned.setdefault(leaf, set()).add(parts[-2])
            req_bare.add(parts[-2])
        else:
            req_bare.add(leaf)
    return req_leaves, req_roots, req_owned, req_bare


def apply_cached_impact_excerpts(blackboard: dict[str, Any], state: Any) -> bool:
    """Preload CKG consumer excerpts from a cached impact surface without re-running routing."""
    cached = blackboard.pop("_impact_surface_cache", None)
    if not cached:
        return False
    effective_files, surface, extra_consumers = cached
    if extra_consumers:
        blackboard["ckg_impact_consumers"] = extra_consumers[:8]
        _ctx_mod()._preload_consumer_excerpts(blackboard, state, surface, set(effective_files))
    return True


def _evaluate_trait_and_type_coupling(
    blackboard: dict[str, Any],
    state: Any,
    ckg: Any,
    effective_files: set[str],
    chains: list[dict[str, Any]],
    contract: dict[str, Any],
    issue_txt: str,
    *,
    mentions_field_or_variant: bool,
    preload_excerpts: bool,
) -> tuple[list[str], list[str]]:
    """Compute CKG structural coupling for trait impls, #[macro_export], and enum/struct consumers."""
    planning_reasons: list[str] = []
    info_reasons: list[str] = []
    changed_lines, contract_hits = _localization_impact_inputs(ckg, chains, effective_files)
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
        blackboard["_impact_surface_cache"] = (tuple(sorted(effective_files)), surface, extra_consumers)
    if preload_excerpts and extra_consumers:
        apply_cached_impact_excerpts(blackboard, state)

    try:
        all_prod = (ckg.iter_parsed_files(exclude_tests=True) if hasattr(ckg, "iter_parsed_files") else ckg._all_parsed(exclude_tests=True)) or []
    except Exception as exc:
        _common.record_internal_warning(None, "routing.iter_parsed_files", exc, blackboard=blackboard)
        all_prod = []

    req_leaves, req_roots, _, _ = _symbol_ref_sets(contract)
    trait_contracts = set(contract_hits.get("trait_contracts") or ())
    breaking_traits = set(trait_contracts)
    target_traits = set(trait_contracts)
    trait_def_files: set[str] = set()
    export_macros: set[str] = set(contract_hits.get("export_macros") or ())
    pub_enums = set(contract_hits.get("pub_enums") or ())
    pub_structs = set(contract_hits.get("pub_structs") or ())
    type_def_files: set[str] = set()
    explicit_trait_cue = bool(re.search(r"\b(?:traits?|impls?|implementations?)\b", issue_txt, re.I))

    for pf in all_prod:
        rel_pf = _common.normalize_rel_path(pf.rel_path)
        if not rel_pf or _is_non_prod_path(rel_pf):
            continue
        for it in getattr(pf, "items", ()) or ():
            if it.get("is_test"):
                continue
            ikind = it.get("kind")
            iname = str(it.get("name") or "").strip()
            if not iname:
                continue
            if ikind == "trait" and str(it.get("vis") or "").startswith("pub"):
                if (
                    iname in target_traits
                    or iname in req_leaves
                    or iname in req_roots
                    or (explicit_trait_cue and len(iname) >= 3 and re.search(rf"\b{re.escape(iname)}\b", issue_txt))
                ):
                    target_traits.add(iname)
                    trait_def_files.add(rel_pf)
            elif ikind == "macro" and it.get("is_macro_export") and not effective_files:
                export_macros.add(iname)
            elif ikind in ("enum", "struct") and iname in (pub_enums | pub_structs):
                type_def_files.add(rel_pf)

    if target_traits:
        trait_impls = _rust_impact._trait_impl_surfaces_many(ckg, sorted(target_traits), limit=32)
        def_scope = trait_def_files or effective_files
        ext_impl_files = {
            _common.normalize_rel_path(impl.get("path"))
            for impl in trait_impls
            if impl.get("path")
            and _common.normalize_rel_path(impl.get("path")) not in def_scope
            and not _is_non_prod_path(str(impl.get("path")))
            and str(impl.get("trait") or "").split("::")[-1].split("<")[0].strip() in target_traits
        }
        breaking_impl_files = {
            _common.normalize_rel_path(impl.get("path"))
            for impl in trait_impls
            if impl.get("path")
            and _common.normalize_rel_path(impl.get("path")) not in def_scope
            and not _is_non_prod_path(str(impl.get("path")))
            and str(impl.get("trait") or "").split("::")[-1].split("<")[0].strip() in breaking_traits
        }
        ext_bound_files: set[str] = set()
        if breaking_traits and len(breaking_impl_files) < 3:
            bound_pat = re.compile(
                r"(?::|\+)\s*(?:[A-Za-z_]\w*::)*(?:"
                + "|".join(re.escape(tr) for tr in sorted(breaking_traits))
                + r")\b"
            )
            for pf in all_prod:
                rel_pf = _common.normalize_rel_path(pf.rel_path)
                if not rel_pf or rel_pf in def_scope or _is_non_prod_path(rel_pf):
                    continue
                if any(
                    not it.get("is_test") and bound_pat.search(str(it.get("context") or ""))
                    for it in (getattr(pf, "items", ()) or ())
                ):
                    ext_bound_files.add(rel_pf)
                    if len(breaking_impl_files | ext_bound_files) >= 3:
                        break
        breaking_fanout = breaking_impl_files | ext_bound_files
        if len(breaking_fanout) >= 3:
            planning_reasons.append(
                f"wide-fanout trait contract ({', '.join(sorted(breaking_traits)[:3])}) with {len(breaking_fanout)} external impl/bound file(s)"
            )
        elif breaking_fanout and breaking_traits:
            info_reasons.append(
                f"breaking trait contract ({', '.join(sorted(breaking_traits)[:3])}) with {len(breaking_fanout)} external impl/bound file(s)"
            )
        elif ext_impl_files and (trait_def_files & effective_files):
            info_reasons.append(
                f"referenced trait ({', '.join(sorted(target_traits)[:3])}) has {len(ext_impl_files)} external impl file(s)"
            )

    if export_macros and hasattr(_rust_impact, "_consumer_symbols"):
        ext_macro_consumers = _rust_impact._consumer_symbols(
            ckg, sorted(export_macros), exclude_paths=set(effective_files), limit=4,
        )
        if any(c.get("path") and not _is_non_prod_path(c["path"]) for c in (ext_macro_consumers or ())):
            planning_reasons.append(f"cross-file #[macro_export] macro ({', '.join(sorted(export_macros)[:3])})")

    if pub_enums or pub_structs:
        probe_defs = sorted(type_def_files) if type_def_files else sorted(effective_files)
        probe_surface = (
            surface
            if set(probe_defs) == set(effective_files)
            else _rust_impact.build_impact_surface(ckg, probe_defs, changed_lines=changed_lines or None)
        )
        ext_data_consumers: set[str] = set()
        direct_notes: list[str] = []
        for c in probe_surface.get("consumers") or []:
            cpath = _common.normalize_rel_path(c.get("path"))
            if not cpath or cpath in (type_def_files or effective_files) or _is_non_prod_path(cpath):
                continue
            ckind = c.get("kind")
            prod_sym = c.get("producer_symbol") or ""
            if ckind == "enum_match" and not c.get("wildcard_match") and prod_sym in pub_enums:
                ext_data_consumers.add(cpath)
                if cpath not in effective_files:
                    direct_notes.append(f"pub enum/struct contract ({prod_sym}) has exhaustive external consumers")
            elif ckind == "struct_literal" and prod_sym in pub_structs:
                ext_data_consumers.add(cpath)
                if cpath not in effective_files:
                    direct_notes.append(f"pub enum/struct contract ({prod_sym}) has external struct literal consumers")
        consumer_min = 1 if (mentions_field_or_variant and (type_def_files & effective_files)) else 2
        if len(ext_data_consumers) >= consumer_min:
            planning_reasons.append(
                f"wide-fanout pub enum/struct contract across {len(ext_data_consumers)} external consumer files"
            )
        elif direct_notes:
            info_reasons.append(direct_notes[0])

    return planning_reasons, info_reasons


def _anchored_workspace_crates(
    ckg: Any,
    chains: list[dict[str, Any]],
    contract: dict[str, Any],
    core_files: set[str],
) -> list[str]:
    if not hasattr(ckg, "crate_for_path"):
        return []
    _, _, req_owned, req_bare = _symbol_ref_sets(contract)
    ref_files = {
        _common.normalize_rel_path(f)
        for f in (contract.get("referenced_files") or ())
        if f and not _is_non_prod_path(str(f))
    }
    sym_anchored_files: set[str] = set()
    for ch in chains:
        for n in ch.get("nodes") or ():
            npath = _common.normalize_rel_path(n.get("path"))
            if npath not in core_files:
                continue
            nleaf = str(n.get("symbol") or "").split("::")[-1].removeprefix("r#")
            nenc = str(n.get("enclosing") or "")
            if nleaf in req_bare or (
                nleaf in req_owned
                and any(ow == nenc or nenc.startswith(ow + "<") or ow in re.findall(r"[A-Za-z_]\w*", nenc) for ow in req_owned[nleaf])
            ):
                sym_anchored_files.add(npath)
    crates = {ckg.crate_for_path(p) for p in (ref_files | sym_anchored_files) if p} - {"", "crate"}
    return sorted(crates)


def route_after_navigation(
    blackboard: dict[str, Any],
    state: Any,
    *,
    preload_excerpts: bool = True,
) -> tuple[str, list[str]]:
    """Unified contract-driven topology gate (`Route(S_t)`): choose 'planned' (Suggester) vs 'fast' (Fixer)."""
    blackboard.pop("_impact_surface_cache", None)
    bundle = blackboard.get("localization") or {}
    contract = blackboard.get("issue_contract") or {}
    chains = bundle.get("candidate_chains") or []
    planning_reasons: list[str] = []
    info_reasons: list[str] = []

    distinct_files: set[str] = set()
    root_files: set[str] = set()
    for ch in chains:
        for node in ch.get("nodes", []):
            p = _common.normalize_rel_path(node.get("path"))
            if not p or _is_non_prod_path(p):
                continue
            distinct_files.add(p)
            if (node.get("role") or "").strip().lower() in ("root_candidate", "modify"):
                root_files.add(p)

    effective_files = root_files if root_files else distinct_files
    ckg = getattr(state, "ckg", None) if blackboard.get("ckg_enabled", True) else None
    core_files = _filter_core_implementation_files(effective_files, chains, contract, ckg=ckg)
    distinct_crates = (
        {ckg.crate_for_path(p) for p in core_files if p}
        if ckg is not None and hasattr(ckg, "crate_for_path") and core_files
        else set()
    )

    new_apis = list(dict.fromkeys(
        _common.normalize_api_symbol(x) or str(x).strip().strip("`")
        for x in (list(bundle.get("new_public_apis") or []) + list(contract.get("new_api_candidates") or []))
        if _common.normalize_api_symbol(x) or str(x).strip().strip("`")
    ))
    issue_txt = str(blackboard.get("issue_text") or "")
    has_top_level_reexport_file = len(core_files) >= 2 and any(Path(p).name == "lib.rs" for p in core_files)
    mentions_field_or_variant = bool(
        re.search(
            r"\b(?:struct\s+fields?|enum\s+variants?|add\s+(?:a\s+)?(?:new\s+)?(?:field|variant)|remove\s+(?:the\s+|a\s+)?(?:field|variant)|destructur|pattern\s+match)\b",
            issue_txt,
            re.I,
        )
    )

    if ckg is not None:
        try:
            p_reasons, i_reasons = _evaluate_trait_and_type_coupling(
                blackboard,
                state,
                ckg,
                effective_files,
                chains,
                contract,
                issue_txt,
                mentions_field_or_variant=mentions_field_or_variant,
                preload_excerpts=preload_excerpts,
            )
            planning_reasons.extend(p_reasons)
            info_reasons.extend(i_reasons)
        except Exception as exc:
            _common.record_internal_warning(None, "routing.trait_and_type_coupling", exc, blackboard=blackboard)
        anchored_crates = _anchored_workspace_crates(ckg, chains, contract, core_files)
        if len(anchored_crates) >= 2:
            planning_reasons.append(f"multi-crate anchored root cause ({', '.join(anchored_crates[:3])})")

    real_crates = sorted(c for c in distinct_crates if c and c != "crate")
    if len(core_files) >= 5 or (len(real_crates) >= 2 and len(core_files) >= 4):
        planning_reasons.append(f"multi-file localized root cause ({len(core_files)} core files)")
    if len(real_crates) >= 2:
        planning_reasons.append(f"multi-crate localized root cause ({', '.join(real_crates[:3])})")
    if bool(bundle.get("needs_architecture_planning")) and len(core_files) >= 2:
        planning_reasons.append("navigator flagged multi-file architecture planning")

    if new_apis and (has_top_level_reexport_file or len(core_files) >= 3):
        planning_reasons.append("issue requests a multi-module/re-exported new public API")

    localized_scope_files = list(dict.fromkeys(list(effective_files) + list(distinct_files)))
    scope_probe_files = localized_scope_files or list(dict.fromkeys(
        list(blackboard.get("locate_files_read") or ())
        + [str(k).split(":", 1)[0] for k in (blackboard.get("shared_read_excerpts") or {}).keys()]
    ))
    if ckg is not None and hasattr(ckg, "detect_scope_patterns") and scope_probe_files:
        try:
            h_scope = _collect_horizontal_trait_scope(
                ckg, scope_probe_files, issue_txt,
                contract=contract, bundle=bundle, max_chars=2400,
            )
            scope_info = h_scope.get("scope_info") or {}
            if scope_info.get("cross_binary_shared_refactor"):
                planning_reasons.append("cross-binary issue touches shared crate/sibling subcommands")
                blackboard["scope_audit_mode"] = "cross_binary"
                blackboard["horizontal_scope_text"] = ckg.summarize_horizontal_scope(
                    scope_probe_files,
                    mode="cross_binary",
                    sibling_bins=scope_info.get("sibling_bins") or (),
                )
            elif h_scope.get("active"):
                blackboard["scope_audit_mode"] = "lifetime"
                h_txt = h_scope.get("scope_text") or ""
                if h_scope.get("impl_summary"):
                    h_txt = (h_txt + "\n\n" + h_scope["impl_summary"]).strip()
                blackboard["horizontal_scope_text"] = h_txt[:2800]
                extra_h_paths = [
                    p for p in (list(h_scope.get("trait_files") or ()) + list(h_scope.get("impl_files") or ()))
                    if p and p not in effective_files and not _is_non_prod_path(p)
                ]
                if extra_h_paths:
                    merged_consumers = list(dict.fromkeys(
                        list(blackboard.get("ckg_impact_consumers") or ()) + extra_h_paths
                    ))
                    blackboard["ckg_impact_consumers"] = merged_consumers[:8]
                h_trait_files = [p for p in (h_scope.get("trait_files") or ()) if p and not _is_non_prod_path(p)]
                h_impl_files = [p for p in (h_scope.get("impl_files") or ()) if p and not _is_non_prod_path(p)]
                if len(h_trait_files) >= 2 or (scope_info.get("crate_wide_lifetime_cleanup") and len(h_impl_files) >= 2):
                    planning_reasons.append(f"crate-wide lifetime/trait signature ({', '.join((h_trait_files or h_impl_files)[:3])})")
                else:
                    info_reasons.append("crate-wide lifetime/trait signature")
        except Exception as exc:
            _common.record_internal_warning(None, "routing.detect_scope_patterns", exc, blackboard=blackboard)

    if ckg is not None and effective_files:
        sib_cands = _collect_horizontal_sibling_candidates(ckg, effective_files, chains, issue_txt)
        if sib_cands:
            blackboard["horizontal_sibling_candidates"] = sib_cands[:10]
            if len(sib_cands) >= 4:
                info_reasons.append(f"wide horizontal sibling sweep ({len(sib_cands)} files)")
            else:
                info_reasons.append(f"horizontal sibling group ({len(sib_cands)} files) matches category/cross-module scope")
        else:
            blackboard.pop("horizontal_sibling_candidates", None)
    else:
        blackboard.pop("horizontal_sibling_candidates", None)

    unresolved_chains = [str(cid).strip() for cid in (bundle.get("unresolved_chain_ids") or ()) if str(cid).strip()]
    if len(unresolved_chains) >= 2:
        info_reasons.append(f"unresolved chain ambiguity ({', '.join(unresolved_chains[:3])})")

    if ckg is not None and (effective_files or chains):
        try:
            slice_files = list(dict.fromkeys(list(effective_files)))
            slice_syms = list(dict.fromkeys(
                [str(n.get("symbol") or "") for ch in chains for n in (ch.get("nodes") or ()) if n.get("symbol")]
                + list(contract.get("requested_symbols") or [])
            ))
            if slice_files or slice_syms:
                sel_tests = ckg.select_tests_for_slice(
                    slice_symbols=slice_syms,
                    slice_files=slice_files,
                    max_hops=2,
                )
                _bb_views.update_reduced_tests_snapshot(blackboard, sel_tests)
        except Exception as exc:
            _common.record_internal_warning(None, "routing.select_tests_for_slice", exc, blackboard=blackboard)

    if effective_files and getattr(state, "_find_downstream_workspace_packages", None):
        try:
            root = state.root.resolve()
            manifests = _common.find_cargo_manifests_for_paths(root, effective_files)
            if manifests:
                deps = state._find_downstream_workspace_packages(manifests)
                if deps:
                    blackboard["downstream_dependents"] = deps
        except Exception as exc:
            _common.record_internal_warning(None, "routing.downstream_packages", exc, blackboard=blackboard)

    blackboard["_impact_surface_ready"] = True
    if planning_reasons:
        return "planned", planning_reasons + info_reasons
    return "fast", (info_reasons + ["localized repair within fast-path thresholds"]) if info_reasons else ["localized repair within fast-path thresholds"]


_hooks.register_layer(globals(), ["_collect_horizontal_sibling_candidates", "route_after_navigation"])
