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

_rust_impact = _load_locate_module("rust_impact.py")


def _ctx_mod():
    return _load_locate_module("orchestration/context_and_handoff.py")


def _qa_mod():
    return _load_locate_module("orchestration/qa_checks.py")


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
    "apt", "brew", "pip", "npm", "yum", "dnf", "pacman", "snap", "choco", "scoop", "winget",
})


def _read_overlaps_cached(cached: dict[str, Any], path: str, start: Any, end: Any) -> bool:
    """True when a line-range read overlaps an already cached excerpt of the same file."""
    if start is None and end is None:
        return False
    s, e = int(start or 1), int(end or 10**9)
    for key in cached:
        key_path, _, rng = str(key).partition(":")
        lo, _, hi = rng.partition("-")
        if key_path == path and lo.isdigit() and hi.isdigit() and int(lo) <= e and s <= int(hi):
            return True
    return False


def extract_issue_contract(issue: str) -> dict[str, Any]:
    """Extract lightweight lexical anchors (symbols and Rust file paths) from issue text."""
    backticked = re.findall(
        r"\x60(?:(?:lint|clippy|nursery)/)?([A-Za-z_][A-Za-z0-9_:]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)"
        r"(?:\s*\([^`\n]{0,60}\)|\s*<[^`\n]{1,40}>)?\x60",
        issue or "",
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
    for derive_grp in re.findall(r"\x60#\[derive\(([A-Za-z_][A-Za-z0-9_,\s:]*)\)\]\x60", issue or ""):
        for raw_d in derive_grp.split(","):
            clean = raw_d.strip().strip(":")
            leaf = clean.split("::")[-1].lower()
            if clean and leaf not in _TRIVIAL_BACKTICKS and leaf not in _STD_DERIVES and clean not in seen:
                seen.add(clean)
                requested_symbols.append(clean)

    for directive in re.findall(r"\x60@([A-Za-z_][A-Za-z0-9_]{2,})\x60", issue or ""):
        if directive.lower() not in _TRIVIAL_BACKTICKS and directive not in seen:
            seen.add(directive)
            requested_symbols.append(directive)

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

    return {
        "requested_symbols": requested_symbols[:20],
        "referenced_files": referenced_files[:10],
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


def allocate_stage_budgets(max_api_calls: int | None, *, skip_initial_navigator: bool = False) -> dict[str, int | None]:
    """Allocate per-stage caps and final QA reserve from a single global API_LIMIT."""
    if max_api_calls is None:
        return {
            "total": None,
            "navigator_cap": 20,
            "suggester_cap": 8,
            "fixer_attempt_cap": 85 if skip_initial_navigator else 65,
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
        "verifier_cap": max(3, min(8, reserve + 5)),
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


def _is_shared_lib_path(rel_path: str) -> bool:
    norm = str(rel_path or "").replace("\\", "/").lstrip("./")
    return (
        norm.endswith(".rs")
        and not _is_non_prod_path(norm)
        and (norm.endswith("lib.rs") or ("/src/bin/" not in norm and not norm.startswith("src/bin/")))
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


_PAIRED_SIBLING_SUFFIXES = ((".sh.j2", ".ps1.j2"), (".ps1.j2", ".sh.j2"), (".sh", ".ps1"), (".ps1", ".sh"))


def _find_paired_sibling_files(root: Path | None, paths: Any, *, exclude: Any = ()) -> list[str]:
    if root is None:
        return []
    root_p = Path(root).resolve()
    excluded = {str(p).replace("\\", "/").lstrip("./") for p in exclude if p}
    found: list[str] = []
    for raw in paths or ():
        rel = str(raw).replace("\\", "/").lstrip("./")
        if not rel:
            continue
        p_obj = Path(rel)
        for a, b in _PAIRED_SIBLING_SUFFIXES:
            if p_obj.name.endswith(a):
                sib = p_obj.with_name(p_obj.name[:-len(a)] + b).as_posix()
                if sib not in excluded and (root_p / sib).is_file() and sib not in found:
                    found.append(sib)
    return found


_WIDE_IMPACT_TESTS = 1000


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
        _ctx_mod()._norm_locate_node(f.split(":", 1)[0])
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
    pr_review_followup = bool(
        re.search(r"Originally\s+posted\s+by\s+@|#pullrequestreview-|#discussion_r", issue_txt, re.I)
        or (
            re.search(r"(?m)^\s*>", issue_txt)
            and re.search(
                r"\b(?:can\s+probably\s+be\s+simplified|other\s+functions?|also\s+has\s+unused)\b",
                issue_txt,
                re.I,
            )
        )
    )
    cleanup_wording = bool(
        signals.get("mentions_lifetime_cleanup")
        or (bundle or {}).get("is_lifetime_cleanup")
        or (
            (localized_has_lt or localized_has_pub_trait or re.search(r"\b(?:lifetimes?|pub\s+trait|trait\s+signatures?)\b", issue_txt, re.I))
            and re.search(
                r"\b(?:simplif(?:y|ied|ication)|unneeded|unused|redundant|elide|elision|other\s+functions?|all\s+methods?|cleanup|clean\s+up)\b",
                issue_txt,
                re.I,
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
    if pr_review_followup:
        scope_info = {**scope_info, "pr_review_followup": True}

    active = bool(scope_info.get("crate_wide_lifetime_cleanup") or (localized_has_pub_trait and cleanup_wording))
    if not active:
        return {**empty, "scope_info": scope_info, "pr_review_followup": pr_review_followup}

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
                p = _ctx_mod()._norm_locate_node(str(surf.get("path") or ""))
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
        "pr_review_followup": pr_review_followup,
        "scope_text": scope_text,
        "trait_names": trait_names[:12],
        "trait_files": trait_files[:12],
        "impl_surfaces": impl_surfaces[:16],
        "impl_files": impl_files[:12],
        "impl_summary": impl_summary[:700],
    }


_ENTRYPOINT_WRAPPER_NAMES = frozenset({"main.rs", "app.rs", "args.rs", "cli.rs"})
_TRIVIAL_ENTRY_SYMBOLS = frozenset({
    "", "main", "try_main", "run", "execute", "dispatch",
    "app", "args", "cli", "options", "opts", "config",
})


def _filter_core_implementation_files(
    effective_files: set[str],
    chains: list[dict[str, Any]],
    issue_contract: dict[str, Any],
) -> set[str]:
    """Exclude pure CLI/entrypoint wrapper files when core implementation files remain."""
    if len(effective_files) <= 1:
        return set(effective_files)
    non_entry = {
        p for p in effective_files
        if Path(p).name.lower() not in _ENTRYPOINT_WRAPPER_NAMES
    }
    if not non_entry:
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

    core_files = set(non_entry)
    for p in effective_files - non_entry:
        for node in nodes_by_path.get(p, []):
            nrole = (node.get("role") or "").strip().lower()
            leaf = str(node.get("symbol") or "").split("::")[-1].strip().lower()
            if (
                nrole in ("root_candidate", "modify", "")
                and leaf
                and leaf not in _TRIVIAL_ENTRY_SYMBOLS
                and leaf in req_syms_low
            ):
                core_files.add(p)
                break
    return core_files


_HORIZONTAL_PLURAL_RE = re.compile(
    r"\b(?:cross[-_\s]module|(?:all|every|each|both|other|multiple)\s+(?:[A-Za-z_]\w*\s+)?"
    r"(?:subcommands?|commands?|handlers?|widgets?|lints?|rules?|loaders?|savers?|senders?|"
    r"receivers?|streams?|codecs?|parsers?|formatters?|impls?|implementations?|modules?|"
    r"backends?|drivers?|providers?|maps?|types?|variants?|collections?|endpoints?))\b",
    re.I,
)
_BARE_IMPLS_RE = re.compile(r"\bimplementations\b", re.I)
_PLURAL_QUANT_RE = re.compile(r"\b(?:all|every|each|both|other|multiple|across)\b", re.I)


def _collect_horizontal_sibling_candidates(
    ckg: Any,
    effective_files: set[str],
    chains: list[dict[str, Any]],
    issue_txt: str,
) -> list[str]:
    """Find same-crate sibling files when the issue targets a plural/category component group."""
    if ckg is None or not effective_files or not (hasattr(ckg, "iter_parsed_files") or hasattr(ckg, "_all_parsed")):
        return []
    dir_tokens = {
        part.lower().rstrip("s")
        for f in effective_files
        for part in Path(str(f)).parent.parts
        if part and part not in ("src", "crates", ".")
    }
    dir_plural_hit = bool(
        _PLURAL_QUANT_RE.search(issue_txt or "")
        and any(re.search(rf"\b{re.escape(dt)}s?\b", issue_txt or "", re.I) for dt in dir_tokens if len(dt) >= 3)
    )
    explicit_plural = bool(_HORIZONTAL_PLURAL_RE.search(issue_txt or "")) or dir_plural_hit
    bare_impls = bool(_BARE_IMPLS_RE.search(issue_txt or ""))
    if not explicit_plural and not bare_impls:
        return []
    try:
        all_prod = ckg.iter_parsed_files(exclude_tests=True) if hasattr(ckg, "iter_parsed_files") else ckg._all_parsed(exclude_tests=True)
        seed_manifests = {ckg.manifest_for_path(f) for f in effective_files}
    except Exception:
        return []

    norm_effective = {str(f).replace("\\", "/").lstrip("./") for f in effective_files if f}
    chain_syms = {
        str(n.get("symbol") or "").split("::")[-1].removeprefix("r#")
        for ch in (chains or ())
        for n in (ch.get("nodes") or ())
        if isinstance(n, dict) and n.get("symbol")
    }
    seed_traits: set[str] = set()
    pub_fn_counts: dict[str, int] = {}
    root_dir = Path(getattr(ckg, "root", "")) if getattr(ckg, "root", None) else None
    seed_nonroot_dirs = {
        Path(f).parent.as_posix()
        for f in norm_effective
        if Path(f).parent.name not in ("src", "")
    }
    seed_cousin_roots: set[str] = set()
    for f in norm_effective:
        pp = Path(f).parent.parent
        if pp.name not in ("src", ".", "") and (root_dir is None or (root_dir / pp / "mod.rs").is_file()):
            seed_cousin_roots.add(pp.as_posix())
    dir_affixes: dict[str, tuple[set[str], set[str]]] = {}
    for f in norm_effective:
        p_obj = Path(f)
        p_dir = p_obj.parent.as_posix()
        stem = p_obj.stem
        if stem in ("lib", "mod", "main", "build"):
            continue
        prefs, suffs = dir_affixes.setdefault(p_dir, (set(), set()))
        if "_" in stem:
            pref = stem.split("_", 1)[0] + "_"
            suff = "_" + stem.rsplit("_", 1)[-1]
            if len(pref) >= 4:
                prefs.add(pref)
            if len(suff) >= 4:
                suffs.add(suff)

    crate_prod: list[Any] = []
    for pf in all_prod:
        rel = str(getattr(pf, "rel_path", "") or "").replace("\\", "/").lstrip("./")
        if not rel or _is_non_prod_path(rel) or Path(rel).name in ("lib.rs", "mod.rs", "main.rs", "build.rs"):
            continue
        if ckg.manifest_for_path(rel) not in seed_manifests:
            continue
        crate_prod.append(pf)
        if rel not in norm_effective:
            continue
        for ib in getattr(pf, "impl_blocks", ()) or ():
            if not ib.get("is_test") and ib.get("trait"):
                tr = str(ib["trait"]).split("::")[-1].split("<")[0].strip()
                if tr:
                    seed_traits.add(tr)
        seen_pf_fns: set[str] = set()
        for it in getattr(pf, "items", ()) or ():
            if not it.get("is_test") and it.get("kind") == "fn" and str(it.get("vis") or "").startswith("pub"):
                fn_name = str(it.get("name") or "").removeprefix("r#")
                if fn_name and fn_name not in seen_pf_fns:
                    seen_pf_fns.add(fn_name)
                    pub_fn_counts[fn_name] = pub_fn_counts.get(fn_name, 0) + 1

    seed_pub_fns = {
        fn_name for fn_name, cnt in pub_fn_counts.items()
        if fn_name in chain_syms or (len(norm_effective) >= 2 and cnt >= 2)
    }

    trait_dir_hits: list[str] = []
    fn_hits: list[str] = []
    for pf in crate_prod:
        rel = str(pf.rel_path).replace("\\", "/").lstrip("./")
        matched_trait = any(
            not ib.get("is_test") and ib.get("trait")
            and str(ib["trait"]).split("::")[-1].split("<")[0].strip() in seed_traits
            for ib in (getattr(pf, "impl_blocks", ()) or ())
        )
        matched_dir_affix = False
        if explicit_plural:
            p_obj = Path(rel)
            p_dir = p_obj.parent.as_posix()
            p_parent_dir = p_obj.parent.parent.as_posix()
            stem = p_obj.stem
            prefs, suffs = dir_affixes.get(p_dir, (set(), set()))
            if (
                p_dir in seed_nonroot_dirs
                or p_dir in seed_cousin_roots
                or p_parent_dir in seed_cousin_roots
                or any(stem.startswith(pr) for pr in prefs)
                or any(stem.endswith(sf) for sf in suffs)
            ):
                matched_dir_affix = True
        matched_fn = bool(seed_pub_fns) and any(
            not it.get("is_test") and it.get("kind") == "fn" and str(it.get("vis") or "").startswith("pub")
            and str(it.get("name") or "").removeprefix("r#") in seed_pub_fns
            for it in (getattr(pf, "items", ()) or ())
        )
        if matched_trait or matched_dir_affix:
            trait_dir_hits.append(rel)
        if matched_fn:
            fn_hits.append(rel)

    sibling_set = set(trait_dir_hits)
    if len(fn_hits) >= 3:
        sibling_set.update(fn_hits)
    sibling_group = sorted(sibling_set)
    threshold = 2 if explicit_plural else 3
    if len(sibling_group) < threshold:
        return []
    return [p for p in sibling_group if p not in norm_effective] + [p for p in sibling_group if p in norm_effective]


def route_after_navigation(
    blackboard: dict[str, Any],
    state: Any,
    *,
    preload_excerpts: bool = True,
) -> tuple[str, list[str]]:
    """Contract-driven adaptive gate: choose 'fast' vs 'planned' (Suggester)."""
    bundle = blackboard.get("localization") or {}
    contract = blackboard.get("issue_contract") or {}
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
    core_files = _filter_core_implementation_files(effective_files, chains, contract)
    ckg = getattr(state, "ckg", None) if blackboard.get("ckg_enabled", True) else None
    distinct_crates = (
        {ckg.crate_for_path(p) for p in core_files if p}
        if ckg is not None and hasattr(ckg, "crate_for_path") and core_files
        else set()
    )

    # Precompute Rule 3 API signals so inherent Type::method additions can also exempt Rule 2.3 literal noise.
    new_apis = list(dict.fromkeys(
        _qa_mod()._normalize_api_symbol(x) or str(x).strip().strip("`")
        for x in (
            list(bundle.get("new_public_apis") or [])
            + list(contract.get("new_api_candidates") or [])
        )
        if _qa_mod()._normalize_api_symbol(x) or str(x).strip().strip("`")
    ))
    issue_txt = str(blackboard.get("issue_text") or "")
    has_registry_or_codegen = bool(
        re.search(r"\x60(?:lint|clippy|nursery|rule)/[A-Za-z_]", issue_txt)
        or re.search(
            r"\b(?:pub\s+use|re-?export|registry|register(?:ing|ed)?\s+(?:the\s+)?(?:new\s+)?(?:lint|rule|command|plugin|pass)|code\s*gen|codegen)\b",
            issue_txt,
            re.I,
        )
    )
    has_top_level_reexport_file = len(core_files) >= 2 and any(Path(p).name == "lib.rs" for p in core_files)
    inherent_method_only = (
        bool(new_apis)
        and all("::" in api and not api.startswith("crate::") for api in new_apis)
        and len(core_files) <= 2
        and len(distinct_crates) <= 1
        and not has_registry_or_codegen
    )
    mentions_field_or_variant = bool(
        re.search(
            r"\b(?:struct\s+fields?|enum\s+variants?|add\s+(?:a\s+)?(?:new\s+)?(?:field|variant)|destructur|pattern\s+match)\b",
            issue_txt,
            re.I,
        )
    )

    # Rule 2: Breaking cross-file contract/interface coupling (default trait methods & private macros exempt).
    extra_consumers: list[str] = []
    if ckg is not None and effective_files:
        try:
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
            if preload_excerpts and extra_consumers:
                blackboard["ckg_impact_consumers"] = extra_consumers[:8]
                _ctx_mod()._preload_consumer_excerpts(blackboard, state, surface, effective_files)

            trait_contracts = contract_hits.get("trait_contracts") or set()
            if trait_contracts:
                trait_impls = _rust_impact._trait_impl_surfaces_many(ckg, sorted(trait_contracts))
                ext_impl_files = {
                    str(impl.get("path") or "")
                    for impl in trait_impls
                    if impl.get("path")
                    and impl.get("path") not in effective_files
                    and not _is_non_prod_path(str(impl.get("path")))
                    and str(impl.get("trait") or "").split("::")[-1].split("<")[0].strip() in trait_contracts
                }
                if ext_impl_files:
                    reasons.append(
                        f"breaking trait contract ({', '.join(sorted(trait_contracts)[:3])}) with {len(ext_impl_files)} external impl file(s)"
                    )

            export_macros = contract_hits.get("export_macros") or set()
            if export_macros:
                ext_macro_consumers = _rust_impact._consumer_symbols(
                    ckg, sorted(export_macros), exclude_paths=set(effective_files), limit=4
                )
                if any(c.get("path") and not _is_non_prod_path(c["path"]) for c in ext_macro_consumers):
                    reasons.append(f"cross-file #[macro_export] macro ({', '.join(sorted(export_macros)[:3])})")

            pub_enums = contract_hits.get("pub_enums") or set()
            pub_structs = contract_hits.get("pub_structs") or set()
            if (pub_enums or pub_structs) and not (inherent_method_only and not mentions_field_or_variant):
                for c in surface.get("consumers") or []:
                    cpath = c.get("path") or ""
                    if not cpath or cpath in effective_files or _is_non_prod_path(cpath):
                        continue
                    ckind = c.get("kind")
                    prod_sym = c.get("producer_symbol") or ""
                    if ckind == "enum_match" and not c.get("wildcard_match") and prod_sym in pub_enums:
                        reasons.append(f"pub enum/struct contract ({prod_sym}) has exhaustive external consumers")
                        break
                    if ckind == "struct_literal" and prod_sym in pub_structs:
                        reasons.append(f"pub enum/struct contract ({prod_sym}) has external struct literal consumers")
                        break
        except Exception:
            pass

    # Rule 3: Multi-module or registered new public API (inherent method in <=2 files stays fast).
    if new_apis and not inherent_method_only and (
        has_registry_or_codegen
        or has_top_level_reexport_file
    ):
        reasons.append("issue requests a registered/multi-module new public API")

    # Rule 1: Horizontal scope audit (cross-binary / crate-wide lifetime) & paired template siblings.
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
                reasons.append("cross-binary issue touches shared crate/sibling subcommands")
                blackboard["scope_audit_mode"] = "cross_binary"
                blackboard.pop("pr_review_scope_hint", None)
                blackboard["horizontal_scope_text"] = ckg.summarize_horizontal_scope(
                    scope_probe_files,
                    mode="cross_binary",
                    sibling_bins=scope_info.get("sibling_bins") or (),
                )
            elif h_scope.get("active"):
                reasons.append("crate-wide lifetime/trait signature simplification")
                blackboard["scope_audit_mode"] = "lifetime"
                blackboard["pr_review_scope_hint"] = bool(
                    h_scope.get("pr_review_followup") or scope_info.get("pr_review_followup")
                )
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
        except Exception:
            pass
    if ckg is not None and effective_files:
        sib_cands = _collect_horizontal_sibling_candidates(ckg, effective_files, chains, issue_txt)
        if sib_cands:
            blackboard["horizontal_sibling_candidates"] = sib_cands[:10]
            reasons.append(f"horizontal sibling group ({len(sib_cands)} files) matches category/cross-module scope")
        else:
            blackboard.pop("horizontal_sibling_candidates", None)
    else:
        blackboard.pop("horizontal_sibling_candidates", None)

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

    paired_sibs = _find_paired_sibling_files(
        getattr(state, "root", None),
        effective_files,
        exclude=effective_files,
    )
    if paired_sibs:
        blackboard["paired_template_siblings"] = paired_sibs
        reasons.append("paired template sibling exists")
    else:
        blackboard.pop("paired_template_siblings", None)

    return "fast", (reasons + ["fast-first initial routing"]) if reasons else ["localized repair within fast-path thresholds"]
