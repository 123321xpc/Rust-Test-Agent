"""Initial context setup, deterministic CKG retrieval/routing, and direct-vs-planned entry selection."""

from __future__ import annotations

import importlib.util
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
from typing import Any


def _load_locate_module(rel_path: str) -> Any:
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[1] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)


_hooks = _load_locate_module("orchestration/facade_hooks.py")
_call_hook = _hooks.call_hook
_config_mod = _load_locate_module("config.py")
_common = _load_locate_module("orchestration/common.py")
_CFG = _common.ORCHESTRATION_CFG
_bb_views = _load_locate_module("orchestration/blackboard_views.py")
_contracts = _load_locate_module("orchestration/contracts_and_routing.py")
_ws_index = _load_locate_module("ckg/workspace_index.py")
_ctx = _load_locate_module("orchestration/context_and_handoff.py")
_cosil = _load_locate_module("orchestration/cosil.py")
_pt = _load_locate_module("orchestration/prompts_and_telemetry.py")
_repair_units = _load_locate_module("repair_units.py")
_repair_candidates = _load_locate_module("repair_candidates.py")

NAV_ALLOWED = [
    "read_file", "search_code", "rust_symbols",
    "cargo_test",
]
SUG_ALLOWED = [
    "read_file", "search_code", "rust_symbols",
]
FIX_ALLOWED = [
    "read_file", "search_code", "rust_symbols",
    "edit_file", "write_file", "revert_file", "checkpoint",
    "cargo_check", "cargo_test", "rust_error_explain", "cargo_workspace",
]
SINGLE_FIX_EXTRA: list[str] = []


def navigator_allowed_tools(ctx: SimpleNamespace) -> list[str]:
    """Return allowed tools for Navigator; CKG mode unlocks inspect_rust_neighborhood."""
    allowed = list(NAV_ALLOWED)
    if getattr(ctx, "ckg_enabled", True):
        allowed.append("inspect_rust_neighborhood")
    return allowed


def suggester_allowed_tools(ctx: SimpleNamespace) -> list[str]:
    """Return allowed tools for Suggester; CKG mode unlocks inspect_rust_neighborhood."""
    allowed = list(SUG_ALLOWED)
    if getattr(ctx, "ckg_enabled", True):
        allowed.append("inspect_rust_neighborhood")
    return allowed


def fixer_allowed_tools(ctx: SimpleNamespace) -> list[str]:
    """Return allowed tools for Fixer; direct/single entries without a RepairPlan unlock CKG neighborhood queries."""
    allowed = list(FIX_ALLOWED)
    if getattr(ctx, "topology_mode", "adaptive") == "single":
        allowed.extend(SINGLE_FIX_EXTRA)
    if getattr(ctx, "ckg_enabled", True) and (
        getattr(ctx, "topology_mode", "adaptive") == "single"
        or bool(ctx.blackboard.get("_direct_fixer_entry"))
        or ctx.blackboard.get("repair_plan") is None
    ):
        allowed.append("inspect_rust_neighborhood")
    return allowed

_RUNTIME_PANIC_CUE_RE = re.compile(
    r"\b(?:panick(?:ing|ed)|panics?|overflow|underflow|crash(?:es|ed|ing)?|segfault|abort|backtrace|stack\s*trace)\b",
    re.I,
)


def _can_cross_role_bounce(ctx: SimpleNamespace) -> bool:
    """Return True when total cross-role bounce-backs remain below the unified cap."""
    limit = max(1, int(getattr(ctx, "max_cross_role_bounces", _CFG.max_cross_role_bounces) or _CFG.max_cross_role_bounces))
    used = int(getattr(ctx, "cross_role_bounces", 0) or 0)
    return used < limit


def _active_ckg(ctx: SimpleNamespace) -> Any:
    if not getattr(ctx, "ckg_enabled", True):
        return None
    return getattr(ctx.state, "ckg", None) if getattr(ctx, "state", None) is not None else None


def _count_prod_rs_files(root_dir: Path | None, *, stop_at: int = 8) -> int:
    if root_dir is None or not root_dir.is_dir():
        return 0
    skip_dirs = {".git", "target", ".cargo", "node_modules", "vendor", "tests", "benches", "examples"}
    count = 0
    for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs and not (Path(dirpath) / d).is_symlink()]
        for fn in filenames:
            if not fn.endswith(".rs"):
                continue
            rel = (Path(dirpath) / fn).relative_to(root_dir).as_posix()
            if _common.is_non_prod_path(rel):
                continue
            count += 1
            if count >= stop_at:
                return count
    return count


def _extract_preferred_crates(ckg_obj: Any, issue_text: str, seed_files: list[str]) -> set[str]:
    """Identify workspace crates explicitly named in the issue text or seed files."""
    if ckg_obj is None:
        return set()
    if hasattr(ckg_obj, "package_roots"):
        try:
            pkg_roots = ckg_obj.package_roots() or ()
        except Exception:
            return set()
    else:
        if getattr(ckg_obj, "_pkg_roots", None) is None and hasattr(ckg_obj, "_refresh_package_roots"):
            try:
                ckg_obj._refresh_package_roots()
            except Exception:
                return set()
        pkg_roots = getattr(ckg_obj, "_pkg_roots", None) or ()
    if len(pkg_roots) <= 1:
        return set()
    preferred: set[str] = set()
    text = issue_text or ""
    for pkg_dir, crate_ident in pkg_roots:
        if not crate_ident or crate_ident == "crate":
            continue
        kebab = crate_ident.replace("_", "-")
        if len(crate_ident) >= 4 and (
            re.search(rf"(?<![A-Za-z0-9_-])(?:{re.escape(kebab)}|{re.escape(crate_ident)})(?![A-Za-z0-9_-])", text, re.I)
            or (len(pkg_dir.name) >= 4 and re.search(rf'''(?:^|[/\s`'"]){re.escape(pkg_dir.name)}(?:[/\s`'"]|$)''', text, re.I))
        ):
            preferred.add(crate_ident)
    if seed_files and hasattr(ckg_obj, "crate_for_path"):
        for sf in seed_files:
            try:
                cr = ckg_obj.crate_for_path(sf)
            except Exception:
                cr = ""
            if cr and cr != "crate":
                preferred.add(cr)
    return preferred


def _build_workspace_summary(state: Any, *, issue: str = "", max_items: int = 12, max_chars: int = 900) -> str:
    """Build a compact static summary of workspace crates and manifests without an LLM tool call."""
    if state is None or not hasattr(state, "_scan_package_manifests"):
        return ""
    try:
        pkgs = state._scan_package_manifests() or {}
    except Exception:
        return ""
    if not pkgs:
        return ""
    root = Path(getattr(state, "root", ".")).resolve()
    issue_low = (issue or "").lower()

    def _pkg_rank(item: tuple[str, Path]) -> tuple[int, int, str]:
        name, mpath = item
        kebab = name.lower()
        ident = kebab.replace("-", "_")
        mentioned = 0 if (len(kebab) >= 3 and (kebab in issue_low or ident in issue_low)) else 1
        try:
            is_root = 0 if mpath.resolve().parent == root else 1
        except OSError:
            is_root = 1
        return (mentioned, is_root, name)

    lines: list[str] = []
    used = 0
    ordered = sorted(pkgs.items(), key=_pkg_rank)
    for name, mpath in ordered[:max_items]:
        try:
            rel_m = mpath.resolve().relative_to(root).as_posix()
        except Exception:
            rel_m = mpath.name
        m_dir = mpath.parent
        targets: list[str] = []
        feats: list[str] = []
        try:
            txt = mpath.read_text(encoding="utf-8", errors="replace")[:16000]
        except OSError:
            txt = ""
        is_pm = bool(re.search(r"(?m)^\s*proc[-_]macro\s*=\s*true\b", txt))
        if is_pm:
            targets.append("proc-macro")
        elif "[lib]" in txt or (m_dir / "src" / "lib.rs").is_file():
            targets.append("lib")
        if "[[bin]]" in txt or (m_dir / "src" / "main.rs").is_file():
            targets.append("bin")
        m_feat = re.search(r"(?ms)^\[features\]\s*(.*?)(?:^\[|\Z)", txt)
        if m_feat:
            for fline in m_feat.group(1).splitlines():
                fm = re.match(r"^\s*([A-Za-z0-9_-]+)\s*=", fline)
                if fm:
                    feats.append(fm.group(1))
                    if len(feats) >= 8:
                        break
        feat_txt = f", features=[{', '.join(feats)}]" if feats else ""
        tgt_txt = "/".join(targets) if targets else "pkg"
        entry = f"- {name} (import: {name.replace('-', '_')}, manifest: {rel_m}, {tgt_txt}{feat_txt})"
        if used + len(entry) + 1 > max_chars:
            break
        lines.append(entry)
        used += len(entry) + 1
    if not lines:
        return ""
    if len(ordered) > len(lines):
        lines.append(f"- ... (+{len(ordered) - len(lines)} more crate(s))")
    return "Workspace Packages (use `package`/`manifest_path` in `cargo_test`):\n" + "\n".join(lines) + "\n\n"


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
    skip_initial_navigator: bool = False,
    ckg_enabled: bool = True,
    cosil_enabled: bool = True,
    ablation: Any = None,
    defer_issue_snapshot: bool = False,
) -> SimpleNamespace:
    if ablation is None:
        ablat = _config_mod.AblationConfig(ckg_enabled=bool(ckg_enabled), cosil_enabled=bool(cosil_enabled))
    elif isinstance(ablation, dict):
        data = dict(ablation)
        data["ckg_enabled"] = bool(data.get("ckg_enabled", True) and ckg_enabled)
        data["cosil_enabled"] = bool(data.get("cosil_enabled", True) and cosil_enabled)
        ablat = _config_mod.AblationConfig(**data)
    else:
        data = asdict(ablation) if is_dataclass(ablation) else {k: getattr(ablation, k) for k in vars(ablation)}
        data["ckg_enabled"] = bool(data.get("ckg_enabled", True) and ckg_enabled)
        data["cosil_enabled"] = bool(data.get("cosil_enabled", True) and cosil_enabled)
        ablat = _config_mod.AblationConfig(**data)
    topology_mode = str(getattr(ablat, "topology", "adaptive") or "adaptive")
    if topology_mode not in _config_mod.TOPOLOGIES:
        topology_mode = "adaptive"
    is_single = topology_mode == "single"
    tools_by_name = {t.name: t for t in tools}
    budgets = _contracts.allocate_stage_budgets(
        max_api_calls,
        skip_initial_navigator=skip_initial_navigator,
        single_agent=is_single,
    )
    issue_contract = _contracts.extract_issue_contract(issue)
    ckg_baseline = getattr(state, "ckg", None) if (state is not None and ablat.ckg_enabled) else None
    if ckg_baseline is not None and issue_contract.get("new_api_candidates"):
        filtered_new_apis: list[str] = []
        for cand in issue_contract["new_api_candidates"]:
            already_pub = False
            try:
                try:
                    nb = ckg_baseline.query_neighborhood(cand, exclude_tests=True, _allow_semantic_subprocess=False)
                except TypeError:
                    nb = ckg_baseline.query_neighborhood(cand, exclude_tests=True)
                defs = nb.get("definitions") or []
                already_pub = any(
                    d.get("vis") == "pub"
                    or bool(d.get("public_paths"))
                    or ("impl " in str(d.get("enclosing") or "") and " for " in str(d.get("enclosing") or ""))
                    for d in defs
                )
            except Exception:
                already_pub = False
            if not already_pub:
                filtered_new_apis.append(cand)
        issue_contract["new_api_candidates"] = filtered_new_apis
    if state is not None:
        test_compat_mode = str(getattr(ablat, "test_compat_mode", "contract_scoped") or "contract_scoped").strip().lower()
        if test_compat_mode not in ("strict", "contract_scoped"):
            test_compat_mode = "contract_scoped"
        state._allows_test_changes = False
        state._issue_contract = issue_contract
        state._issue_text = issue or ""
        state._test_compat_mode = test_compat_mode
        if hasattr(state, "diag_enrichment_enabled"):
            state.diag_enrichment_enabled = bool(ablat.diag_enrichment_enabled)
        if getattr(state, "ckg", None) is not None and hasattr(state.ckg, "semantic_enabled"):
            state.ckg.semantic_enabled = bool(getattr(ablat, "semantic_ckg_enabled", True))
    blackboard: dict[str, Any] = {
        "issue_text": issue or "",
        "issue_contract": issue_contract,
        "test_compat_mode": str(getattr(ablat, "test_compat_mode", "contract_scoped") or "contract_scoped"),
        "ckg_enabled": bool(ablat.ckg_enabled),
        "semantic_ckg_enabled": bool(getattr(ablat, "semantic_ckg_enabled", True)),
        "cosil_enabled": bool(ablat.cosil_enabled),
        "verifier_probe_enabled": bool(ablat.verifier_probe_enabled) and not is_single,
        "repair_units_enabled": bool(ablat.repair_units_enabled) and not is_single,
        "candidate_comparison_enabled": bool(ablat.candidate_comparison_enabled) and not is_single,
        "diag_enrichment_enabled": bool(ablat.diag_enrichment_enabled),
        "localization": None,
        "repair_plan": None,
        "escalations": [],
        "cognitive_ledger": [],
        "qa_history": [],
        "shared_read_excerpts": {},
        "shared_ckg_notes": {},
        "sibling_contracts": {"sibling_impls": [], "test_contracts": []},
        "sibling_contracts_text": "",
        "horizontal_scope_text": "",
        "scope_audit_mode": "",
        "reduced_tests": {},
        "slice_stats": {},
        "milestones": {k: False for k in _ctx._MILESTONE_KEYS},
        "milestone_credits": {},
        "milestone_history": [],
        "coord_stats": {
            "downstream_reads": 0,
            "duplicate_reads": 0,
            "total_transitions": 0,
            "zero_delta_handoffs": 0,
            "tool_cache_hits": 0,
            "cosil_discards": 0,
            "guardrail_rejections": 0,
        },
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
        "_det_qa_total_retries": 0,
        "_det_qa_round_retries": 0,
        "_det_qa_api_retries": 0,
        "workspace_summary": _build_workspace_summary(state, issue=issue),
    }
    if trace:
        ckg_obj = getattr(state, "ckg", None) if ckg_enabled and state is not None else None
        trace.record(
            "multi_agent_start",
            topology=topology,
            topology_mode=topology_mode,
            ablation=asdict(ablat),
            budgets=budgets,
            issue_contract=issue_contract,
            ckg_enabled=bool(ablat.ckg_enabled),
            ckg_parser_backend=getattr(ckg_obj, "parser_backend", "disabled") if ablat.ckg_enabled else "disabled",
            cosil_enabled=bool(ablat.cosil_enabled),
        )
        if not defer_issue_snapshot:
            _pt._record_handoff_snapshot(
                trace,
                stage="issue_contract",
                from_role="issue",
                to_role=("fixer" if (skip_initial_navigator or is_single) else "navigator"),
                attempt=1,
                features=_pt._build_issue_contract_features(issue, issue_contract),
                extra={"budgets": budgets, "topology": topology, "topology_mode": topology_mode, "skip_initial_navigator": skip_initial_navigator},
            )
    effective_calls = max_api_calls or _CFG.default_max_api_calls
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
        ablation=ablat,
        topology_mode=topology_mode,
        ckg_enabled=bool(ablat.ckg_enabled),
        cosil_enabled=bool(ablat.cosil_enabled),
        verifier_probe_enabled=bool(ablat.verifier_probe_enabled) and not is_single,
        repair_units_enabled=bool(ablat.repair_units_enabled) and not is_single,
        candidate_comparison_enabled=bool(ablat.candidate_comparison_enabled) and not is_single,
        diag_enrichment_enabled=bool(ablat.diag_enrichment_enabled),
        max_escalations=0 if is_single else min(2, max(1, effective_calls // 40)),
        max_qa_rounds=0 if is_single else 1,
        max_qa_escalations=0 if is_single else 1,
        max_cross_role_bounces=_CFG.max_cross_role_bounces,
        escalations_used=0,
        qa_escalations_used=0,
        cross_role_bounces=0,
        qa_rounds=0,
        qa_escalation_sigs=set(),
        last_qa_feedback="",
        rescue_attempted=False,
        route="planned",
        fix_session_history=None,
        nav_activity={"files_read": [], "symbols_queried": [], "calls_remaining_in_stage": budgets["navigator_cap"], "cosil_enabled": bool(cosil_enabled)},
        candidate_policy=None,
        unit_coordinator=None,
        run_start_monotonic=time.monotonic(),
    )


def _is_confident_bm25_hit(hit: dict[str, Any] | None) -> bool:
    if not isinstance(hit, dict):
        return False
    if "raw_struct_score" not in hit:
        return float(hit.get("rrf_score") or 0.0) >= 0.015
    if hit.get("exact_name_match"):
        return True
    return (
        float(hit.get("raw_struct_score") or 0.0) >= 4.5
        and float(hit.get("top_margin") or 0.0) >= 1.35
    )


def _build_initial_retrieval_block(ctx: SimpleNamespace) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Build deterministic CKG/BM25 retrieval hints without consuming an LLM call."""
    retrieval_block = ""
    hits: list[dict[str, Any]] = []
    seed_mod_files: list[str] = list(dict.fromkeys(ctx.issue_contract.get("referenced_files") or ()))
    ckg_obj = _active_ckg(ctx)
    if ckg_obj is not None and hasattr(ckg_obj, "retrieve_relevant_items"):
        try:
            preferred_crates = _extract_preferred_crates(ckg_obj, ctx.issue, seed_mod_files)
            if preferred_crates:
                hits = ckg_obj.retrieve_relevant_items(
                    ctx.issue, top_k=5, exclude_tests=True, preferred_crates=preferred_crates,
                ) or []
            else:
                hits = ckg_obj.retrieve_relevant_items(ctx.issue, top_k=5, exclude_tests=True) or []
            confident_hits = [h for h in hits if _is_confident_bm25_hit(h)][:3]
            if not confident_hits and not seed_mod_files:
                return "", hits, seed_mod_files
            hint_lines: list[str] = []
            if confident_hits:
                hint_lines.append("Unverified Static Candidates (verify before editing; use search_code/rust_symbols/read_file if neighbors needed):")
                for h in confident_hits:
                    enc_tag = f" in {h['enclosing']}" if h.get("enclosing") else ""
                    hint_lines.append(
                        f"- {h['path']}:{h['line']}-{h['end_line']} [{h['kind']}] {h['name']}{enc_tag}: {str(h.get('context') or '')[:120]}"
                    )
            if hasattr(ckg_obj, "extract_type_context") and (confident_hits or ctx.issue_contract.get("requested_symbols")):
                seed_t = list(ctx.issue_contract.get("requested_symbols") or ())
                for h in confident_hits:
                    seed_t.extend(h.get("type_refs") or ())
                seed_s = list(ctx.issue_contract.get("requested_symbols") or ()) + [h["name"] for h in confident_hits]
                tc_nav = ckg_obj.extract_type_context(
                    seed_t,
                    seed_symbols=seed_s,
                    query_terms=seed_s,
                    exclude_tests=True,
                    max_types=2,
                    max_methods_per_type=4,
                    max_chars=500,
                    allow_1hop_neighbors=False,
                )
                if tc_nav.get("text"):
                    hint_lines.append(tc_nav["text"])
            seed_mod_files = list(dict.fromkeys(
                list(ctx.issue_contract.get("referenced_files") or ())
                + [str(h.get("path") or "") for h in confident_hits if h.get("path")]
            ))
            if getattr(ctx, "cosil_enabled", True):
                vis_seed = ctx.nav_activity.setdefault("visible_nodes", [])
                for h in confident_hits:
                    if h.get("path") and h.get("name"):
                        _cosil._add_unique_capped(vis_seed, f"{h['path']}:{h['name']}", cap=10)
            h_scope_nav = _contracts._collect_horizontal_trait_scope(
                ckg_obj, seed_mod_files, ctx.issue, contract=ctx.issue_contract, max_chars=1200,
            )
            if h_scope_nav.get("active"):
                if h_scope_nav.get("scope_text"):
                    hint_lines.append(h_scope_nav["scope_text"])
                if h_scope_nav.get("impl_summary"):
                    hint_lines.append(h_scope_nav["impl_summary"])
                if getattr(ctx, "cosil_enabled", True):
                    vis_seed = ctx.nav_activity.setdefault("visible_nodes", [])
                    for hp in list(h_scope_nav.get("trait_files") or ())[:4] + list(h_scope_nav.get("impl_files") or ())[:4]:
                        _cosil._add_unique_capped(vis_seed, hp, cap=12)
            nav_hint_cap = 3600 if h_scope_nav.get("active") else 1000
            if hint_lines:
                retrieval_block = "\n".join(hint_lines)[:nav_hint_cap] + "\n\n"
        except Exception as exc:
            _common.record_internal_warning(ctx.trace, "entry_routing.initial_retrieval", exc, blackboard=ctx.blackboard)
            retrieval_block = ""
    return retrieval_block, hits, seed_mod_files


def _select_initial_entry_node(
    ctx: SimpleNamespace,
    hits: list[dict[str, Any]],
    aligned_chains: list[dict[str, Any]],
    *,
    precomputed_route: tuple[str, list[str]] | None = None,
) -> tuple[str, list[str]]:
    """Select initial entry node (`'navigator' | 'fixer'`)."""
    ckg_obj = _active_ckg(ctx)
    if ckg_obj is None or not (hasattr(ckg_obj, "iter_parsed_files") or hasattr(ckg_obj, "_all_parsed")):
        if not getattr(ctx, "ckg_enabled", True):
            root_dir = Path(ctx.state.root).resolve() if getattr(ctx.state, "root", None) else None
            ref_files = [
                f for f in (ctx.issue_contract.get("referenced_files") or ())
                if f and not _common.is_non_prod_path(str(f))
                and (root_dir is None or (root_dir / _common.normalize_rel_path(f)).is_file())
            ]
            non_facade_ref_files = [
                f for f in ref_files if Path(str(f)).name not in ("lib.rs", "main.rs", "mod.rs")
            ]
            if not non_facade_ref_files and _count_prod_rs_files(root_dir, stop_at=8) >= 8:
                return "navigator", ["blind_initial_localization"]
        route, route_reasons = (
            precomputed_route
            if precomputed_route is not None
            else _contracts.route_after_navigation(ctx.blackboard, ctx.state, preload_excerpts=False)
        )
        if route == "planned":
            return "navigator", ["planned_scope_requires_navigator"] + list(route_reasons or ())
        return "fixer", ["direct_fixer_entry"]
    try:
        raw_prod = (ckg_obj.iter_parsed_files(exclude_tests=True) if hasattr(ckg_obj, "iter_parsed_files") else ckg_obj._all_parsed(exclude_tests=True)) or ()
        all_prod = [pf for pf in raw_prod if not _common.is_non_prod_path(pf.rel_path)]
    except Exception as exc:
        _common.record_internal_warning(ctx.trace, "entry_routing.all_prod_scan", exc, blackboard=ctx.blackboard)
        all_prod = []

    root_dir = Path(ctx.state.root).resolve() if getattr(ctx.state, "root", None) else None
    ref_files = [
        f for f in (ctx.issue_contract.get("referenced_files") or ())
        if f and not _common.is_non_prod_path(str(f))
        and (root_dir is None or (root_dir / _common.normalize_rel_path(f)).is_file())
    ]
    non_facade_ref_files = [
        f for f in ref_files if Path(str(f)).name not in ("lib.rs", "main.rs", "mod.rs")
    ]
    ckg_sym_names: set[str] = set()
    pf_by_rel: dict[str, Any] = {}
    for pf in all_prod:
        pf_by_rel[pf.rel_path] = pf
        for it in (getattr(pf, "items", ()) or ()):
            if it.get("is_test"):
                continue
            nm = str(it.get("name") or "").removeprefix("r#")
            if nm:
                ckg_sym_names.add(nm)
        for rx in (getattr(pf, "reexports", ()) or ()):
            if not rx.get("is_test") and rx.get("exported_name"):
                ckg_sym_names.add(str(rx["exported_name"]).removeprefix("r#"))

    raw_req = [
        str(s).strip().strip("`")
        for s in (ctx.issue_contract.get("requested_symbols") or ())
        if str(s).strip()
    ]
    # Keep symbols grounded in the CKG symbol table or explicitly Rust-shaped (`::` / `_`).
    req_raw = [
        s for s in raw_req
        if (s.split("::")[-1].removeprefix("r#") in ckg_sym_names)
        or (s.split("::")[0].removeprefix("r#") in ckg_sym_names)
        or ("::" in s or "_" in s)
    ]
    req_bare_defs = {
        s.split("::")[-1].removeprefix("r#")
        for s in req_raw
        if "::" not in s or not s.split("::")[-2][:1].isupper()
    }
    req_owned_defs: dict[str, set[str]] = {}
    for s_raw in req_raw:
        s_parts = [p.strip().removeprefix("r#") for p in s_raw.split("::") if p.strip()]
        if len(s_parts) >= 2 and s_parts[-2][:1].isupper():
            req_owned_defs.setdefault(s_parts[-1], set()).add(s_parts[-2])
    exact_def_files: set[str] = set()
    body_grounded_syms: set[str] = set()
    if req_raw:
        for pf in all_prod:
            for it in (getattr(pf, "items", ()) or ()):
                if it.get("is_test") or it.get("kind") not in ("fn", "struct", "enum", "trait", "type", "macro"):
                    continue
                iname = str(it.get("name") or "").removeprefix("r#")
                enc = str(it.get("enclosing") or "")
                if iname in req_bare_defs or (
                    iname in req_owned_defs
                    and any(ow == enc or enc.startswith(ow + "<") or ow in re.findall(r"[A-Za-z_]\w*", enc) for ow in req_owned_defs[iname])
                ):
                    exact_def_files.add(pf.rel_path)
                    if it.get("has_body"):
                        body_grounded_syms.add(iname)
    sym_blind = (not req_raw) or (len(exact_def_files) == 0)
    def _is_facade(rel_p: str) -> bool:
        pf = pf_by_rel.get(rel_p)
        if pf is not None:
            if hasattr(ckg_obj, "is_facade_file"):
                return bool(ckg_obj.is_facade_file(pf))
            return bool(_ws_index.is_facade_file(pf))
        return Path(rel_p).name in ("lib.rs", "mod.rs")
    facade_only_defs = bool(exact_def_files) and all(_is_facade(p) for p in exact_def_files)
    grounded_body_ratio = len(body_grounded_syms) / max(len(req_raw), 1)
    root_cargo = (root_dir / "Cargo.toml") if root_dir is not None else None
    is_proc_macro_root = False
    if root_cargo is not None and root_cargo.is_file():
        try:
            is_proc_macro_root = bool(re.search(r"(?m)^\s*proc[-_]macro\s*=\s*true\b", root_cargo.read_text(encoding="utf-8", errors="replace")[:4000]))
        except OSError:
            is_proc_macro_root = False
    single_exact_non_facade = (len(exact_def_files) == 1) and not facade_only_defs
    strong_top_hit = bool(hits) and (
        bool(hits[0].get("exact_name_match"))
        or float(hits[0].get("top_margin") or 0.0) >= 2.0
    )
    if len(all_prod) < 8:
        if not non_facade_ref_files and is_proc_macro_root and (sym_blind or facade_only_defs):
            return "navigator", ["proc_macro_facade_needs_navigator"]
    else:
        rt = ctx.blackboard.get("reduced_tests") or {}
        if not rt and len(exact_def_files) >= 3 and aligned_chains and hasattr(ckg_obj, "select_tests_for_slice"):
            try:
                sel_rt = ckg_obj.select_tests_for_slice(
                    slice_symbols=req_raw,
                    slice_files=sorted(exact_def_files),
                    max_hops=2,
                )
                _bb_views.update_reduced_tests_snapshot(ctx.blackboard, sel_rt)
                rt = ctx.blackboard.get("reduced_tests") or {}
            except Exception:
                rt = {}
        low_retrieval_conf = (not aligned_chains) or int(rt.get("direct_count") or 0) == 0
        if (
            not non_facade_ref_files
            and not strong_top_hit
            and not single_exact_non_facade
            and (sym_blind or (len(exact_def_files) >= 3 and low_retrieval_conf))
        ):
            return "navigator", ["blind_initial_localization"]
        if (
            not non_facade_ref_files
            and not single_exact_non_facade
            and facade_only_defs
            and (
                len(req_raw) >= 2
                or (ctx.issue_contract.get("signals") or {}).get("mentions_new_api")
                or grounded_body_ratio < 0.5
            )
        ):
            return "navigator", ["facade_anchor_needs_navigator"]
        if not non_facade_ref_files and not exact_def_files and not strong_top_hit and hits and not _is_confident_bm25_hit(hits[0]):
            return "navigator", ["low_confidence_bm25_retrieval"]

    route, route_reasons = (
        precomputed_route
        if precomputed_route is not None
        else _contracts.route_after_navigation(ctx.blackboard, ctx.state, preload_excerpts=False)
    )
    if route == "planned":
        return "navigator", ["planned_scope_requires_navigator"] + list(route_reasons or ())
    return "fixer", route_reasons or ["direct_fixer_entry"]


def _init_direct_fixer_state(ctx: SimpleNamespace) -> str:
    """Seed deterministic CKG retrieval/routing state and select initial entry (`'navigator' | 'fixer'`)."""
    retrieval_block, hits, seed_mod_files = _build_initial_retrieval_block(ctx)
    ctx.blackboard["initial_retrieval_block"] = retrieval_block
    chains: list[dict[str, Any]] = []
    ckg_obj = _active_ckg(ctx)
    confident_hits = [h for h in (hits or ()) if _is_confident_bm25_hit(h)][:3]
    req_syms = list(ctx.issue_contract.get("requested_symbols") or ())
    if ckg_obj is not None and hasattr(ckg_obj, "build_fault_chains") and (req_syms or seed_mod_files or confident_hits):
        try:
            bm25_names = [str(h.get("name") or "") for h in confident_hits if h.get("name")]
            seed_syms = req_syms if req_syms else bm25_names
            chains = ckg_obj.build_fault_chains(
                seed_syms,
                seed_files=seed_mod_files[:4],
                max_chains=2,
                issue_symbols=req_syms,
                bm25_seeds=bm25_names,
                issue_text=(ctx.issue if (req_syms or seed_mod_files) else ""),
            ) or []
        except Exception as exc:
            _common.record_internal_warning(ctx.trace, "entry_routing.build_fault_chains", exc, blackboard=ctx.blackboard)
            chains = []
    direct_kind = _contracts._apply_task_kind_to_context(
        ctx.blackboard, ctx.state, _contracts._infer_fallback_task_kind(ctx.issue),
    )
    if seed_mod_files:
        vis_read = ctx.nav_activity.setdefault("files_read", [])
        for sf in seed_mod_files[:8]:
            _cosil._add_unique_capped(vis_read, sf, cap=12)
        _ctx._merge_activity_into_blackboard(ctx.blackboard, ctx.nav_activity)
    aligned_chains = _ctx._validate_and_align_chains(chains, ctx.state, ctx.blackboard) if chains else []
    ctx.blackboard["localization"] = {
        "summary": "Direct Fixer entry with deterministic CKG retrieval hints.",
        "candidate_chains": aligned_chains,
        "requested_apis": ctx.issue_contract.get("requested_symbols", []),
        "new_public_apis": [],
        "task_kind": direct_kind,
        "needs_architecture_planning": False,
    }
    ctx.fix_session_history = None

    def _fallback_to_navigator(reasons: list[str]) -> str:
        ctx.blackboard.pop("_impact_surface_cache", None)
        ctx.blackboard.pop("_impact_surface_ready", None)
        for stale_key in (
            "scope_audit_mode",
            "horizontal_scope_text",
            "horizontal_sibling_candidates",
            "downstream_dependents",
            "reduced_tests",
        ):
            ctx.blackboard.pop(stale_key, None)
        _bb_views.reset_localization_on_navigator_fallback(ctx.blackboard, ctx.nav_activity)
        ctx.budgets = _contracts.allocate_stage_budgets(
            ctx.max_api_calls,
            skip_initial_navigator=False,
            single_agent=False,
        )
        ctx.nav_activity["calls_remaining_in_stage"] = ctx.budgets["navigator_cap"]
        ctx.route = "fast"
        if ctx.trace:
            ctx.trace.record("adaptive_route", route="navigator", reasons=reasons)
        return "navigator"

    early_entry, early_reasons = _select_initial_entry_node(
        ctx, hits, aligned_chains, precomputed_route=("fast", []),
    )
    if early_entry == "navigator":
        return _fallback_to_navigator(early_reasons)

    pre_route = _contracts.route_after_navigation(ctx.blackboard, ctx.state, preload_excerpts=False)
    entry_node, entry_reasons = _select_initial_entry_node(
        ctx, hits, aligned_chains, precomputed_route=pre_route,
    )
    if entry_node == "navigator":
        return _fallback_to_navigator(entry_reasons)

    _ctx._refresh_sibling_contracts(ctx)
    ctx.state.save_checkpoint("pre_fix")
    if ctx.blackboard.pop("_impact_surface_ready", False):
        _contracts.apply_cached_impact_excerpts(ctx.blackboard, ctx.state)
    else:
        _contracts.route_after_navigation(ctx.blackboard, ctx.state, preload_excerpts=True)
    ctx.blackboard["_direct_fixer_entry"] = True
    ctx.route = "fast"
    ctx.candidate_policy = (
        _repair_candidates.CandidatePolicy(ctx.blackboard, ctx.state, ctx.trace)
        if getattr(ctx, "candidate_comparison_enabled", True)
        else None
    )
    ctx.unit_coordinator = _repair_units.RepairUnitCoordinator(
        ctx.state, ctx.tools_by_name, ctx.blackboard, ctx.trace, candidate_policy=ctx.candidate_policy,
    )
    if ctx.trace:
        rt = ctx.blackboard.get("reduced_tests") or {}
        ctx.trace.record(
            "slice_computed",
            reduced_direct=rt.get("direct_count", 0),
            reduced_impact=rt.get("impact_count", 0),
            recommended_targets=len(rt.get("recommended_targets") or ()),
        )
        ctx.trace.record("adaptive_route", route=ctx.route, reasons=entry_reasons)
    return "fixer"


def _init_single_fixer_state(ctx: SimpleNamespace) -> str:
    """Initialize single-agent Fixer baseline with full budget and direct entry."""
    retrieval_block = ""
    if getattr(ctx, "ckg_enabled", True):
        retrieval_block, _, _ = _build_initial_retrieval_block(ctx)
    ctx.blackboard["initial_retrieval_block"] = retrieval_block
    direct_kind = _contracts._apply_task_kind_to_context(
        ctx.blackboard, ctx.state, _contracts._infer_fallback_task_kind(ctx.issue),
    )
    ctx.blackboard["localization"] = {
        "summary": "Single-agent Fixer entry without Navigator/Suggester separation.",
        "candidate_chains": [],
        "requested_apis": ctx.issue_contract.get("requested_symbols", []),
        "new_public_apis": [],
        "task_kind": direct_kind,
        "needs_architecture_planning": False,
    }
    ctx.state.save_checkpoint("pre_fix")
    ctx.fix_session_history = None
    ctx.blackboard["_direct_fixer_entry"] = True
    ctx.route = "single"
    ctx.candidate_policy = None
    ctx.unit_coordinator = _repair_units.RepairUnitCoordinator(
        ctx.state, ctx.tools_by_name, ctx.blackboard, ctx.trace, candidate_policy=None,
    )
    if ctx.trace:
        ctx.trace.record("adaptive_route", route=ctx.route, reasons=["topology_single"])
    return "fixer"
