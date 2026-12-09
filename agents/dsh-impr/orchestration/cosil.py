"""CoSIL-style navigation frontier tracking, Soft Pruner gating, and short-context alignment.

This layer owns search-state policies (`visible_nodes`, `context_nodes`, `pruned_nodes`,
Soft Pruner scoring, `discard_node` backtracking, short-context wrap-up, and optional
Reflective Alignment). It consumes an optional code-graph provider via public methods
(`expand_frontier_neighbors`, `generic_stopwords`) and degrades cleanly when CKG is disabled.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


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
_call_hook = _hooks.call_hook
_common = _load_locate_module("orchestration/common.py")
_CFG = _common.ORCHESTRATION_CFG
_StageBudgetReached = _common._StageBudgetReached
_StageReserveReached = _common._StageReserveReached
_client_calls_made = _common.client_calls_made
_client_remaining_calls = _common.client_remaining_calls
_is_non_prod_path = _common.is_non_prod_path
_rust_slicer = _load_locate_module("rust_slicer.py")
_rust_impact = _load_locate_module("rust_impact.py")


def _role_mod():
    return _load_locate_module("orchestration/role_tools_and_llm.py")


_DEFAULT_GENERIC_STOPWORDS = frozenset({
    "new", "default", "from", "into", "clone", "fmt", "eq", "ne", "partial_cmp",
    "cmp", "hash", "drop", "len", "is_empty", "as_ref", "deref", "deref_mut",
    "index", "next", "iter", "into_iter", "try_from", "try_into", "ok", "err",
    "unwrap", "expect", "map", "and_then", "to_string",
})


_norm_locate_node = _common.norm_locate_node


def _add_unique_capped(dst: list[str], val: str, *, cap: int = 12, exclude: set[str] | None = None) -> None:
    clean = _norm_locate_node(val)
    if not clean or (exclude and clean in exclude):
        return
    if clean not in dst:
        dst.append(clean)
        if len(dst) > cap:
            del dst[cap:]


def _resolve_stopwords(graph_provider: Any = None) -> frozenset[str]:
    if graph_provider is not None and hasattr(graph_provider, "generic_stopwords"):
        try:
            sw = graph_provider.generic_stopwords()
            if isinstance(sw, (frozenset, set)):
                return frozenset(sw)
        except Exception:
            pass
    return _DEFAULT_GENERIC_STOPWORDS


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
    *,
    graph_provider: Any = None,
    structured_hint: bool = False,
    focused_reread: bool = False,
) -> tuple[float, list[str]]:
    """CoSIL-style Soft Pruner score for Navigator reads/graph inspections."""
    score = 0.0
    reasons: list[str] = []
    norm_path = _norm_locate_node(path)
    norm_target = _norm_locate_node(target)
    if norm_path and _is_non_prod_path(norm_path):
        return _CFG.cosil_non_prod_penalty, ["non_prod_path"]

    bb = blackboard if isinstance(blackboard, dict) else {}
    contract = bb.get("issue_contract") or {}
    ref_files = {_norm_locate_node(f) for f in (contract.get("referenced_files") or ())}
    contract_syms = {
        str(s).split("::")[-1].removeprefix("r#")
        for s in (
            list(contract.get("requested_symbols") or ())
            + list(contract.get("new_api_candidates") or ())
        )
        if str(s).strip()
    }
    sym_base = norm_target.split(":")[-1].split("::")[-1].removeprefix("r#")
    falsified = {_norm_locate_node(x) for x in (bb.get("locate_falsified_nodes") or ())}

    if (norm_path and any(rf in norm_path or norm_path.endswith(rf) for rf in ref_files if rf)) or (
        sym_base and sym_base in contract_syms
    ):
        score += _CFG.cosil_contract_hit_weight
        reasons.append("contract_hit")
    elif contract_syms and any(re.search(rf"\b{re.escape(cs)}\b", out_text[:1800]) for cs in list(contract_syms)[:6] if len(cs) >= 3):
        score += _CFG.cosil_contract_overlap_weight
        reasons.append("contract_text_overlap")

    visible_set = {_norm_locate_node(v) for v in (activity.get("visible_nodes") or ())}
    if norm_target in visible_set or norm_path in visible_set or any(norm_target and (norm_target in v or v in norm_target) for v in visible_set):
        score += _CFG.cosil_frontier_hit_weight
        reasons.append("frontier_hit")

    if focused_reread:
        score += _CFG.cosil_focused_reread_weight
        reasons.append("focused_reread")

    if structured_hint or (
        tool_name == "inspect_rust_neighborhood"
        and isinstance(parsed_json, dict)
        and parsed_json.get("structure_tree")
    ):
        score += _CFG.cosil_ckg_structured_weight
        reasons.append("ckg_structured")

    ckg = graph_provider if graph_provider is not None else (getattr(state, "ckg", None) if state is not None else None)
    stopwords = _resolve_stopwords(ckg)
    if sym_base and sym_base in stopwords and sym_base not in contract_syms:
        score += _CFG.cosil_generic_stopword_penalty
        reasons.append("generic_stopword")
    if (norm_path and norm_path in falsified) or (norm_target and norm_target in falsified):
        score += _CFG.cosil_falsified_node_penalty
        reasons.append("falsified_node")

    if not (ref_files or contract_syms):
        reasons.append("blind_no_anchors")

    return round(score, 3), reasons


def _expand_visible_from_payload(
    visible: list[str],
    parsed_json: dict[str, Any],
    *,
    excluded: set[str],
    stopwords: frozenset[str],
) -> None:
    """Fallback frontier expansion directly from an inspect_rust_neighborhood payload."""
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
    for nb_path in list(parsed_json.get("imports_from") or ()) + list(parsed_json.get("imported_by") or ()):
        clean_nb = _norm_locate_node(str(nb_path or ""))
        if clean_nb and not _is_non_prod_path(clean_nb):
            _add_unique_capped(visible, clean_nb, cap=10, exclude=excluded)
    for cons in list(parsed_json.get("enum_match_consumers") or ()) + list(parsed_json.get("struct_literal_consumers") or ()):
        if not isinstance(cons, dict):
            continue
        cpath = _norm_locate_node(str(cons.get("path") or ""))
        cfn = str(cons.get("caller") or "").strip()
        if cpath and not _is_non_prod_path(cpath):
            _add_unique_capped(visible, f"{cpath}:{cfn or cons.get('line', 1)}", cap=10, exclude=excluded)


def _update_nav_frontier(
    activity: dict[str, Any],
    blackboard: dict[str, Any] | None,
    state: Any,
    tool_name: str,
    path: str,
    target: str,
    out_text: str,
    cache_hit: bool,
    *,
    graph_provider: Any = None,
    cosil_enabled: bool = True,
) -> tuple[bool, str]:
    """Update CoSIL visible_nodes / context_nodes / pruned_nodes and return (keep_in_shared, hint_suffix)."""
    if cache_hit or not isinstance(out_text, str) or out_text.startswith("Error") or '"error"' in out_text[:60]:
        return False, ""
    if not cosil_enabled:
        return True, ""

    parsed_json: dict[str, Any] | None = None
    if tool_name == "inspect_rust_neighborhood" and out_text.lstrip().startswith("{"):
        try:
            obj = json.loads(out_text)
            if isinstance(obj, dict):
                parsed_json = obj
        except Exception as exc:
            _common.record_internal_warning(None, "cosil.parse_neighborhood_json", exc, blackboard=blackboard)
            parsed_json = None

    ckg = graph_provider if graph_provider is not None else (getattr(state, "ckg", None) if state is not None else None)
    expansion: dict[str, Any] | None = None
    if ckg is not None and hasattr(ckg, "expand_frontier_neighbors"):
        try:
            expansion = ckg.expand_frontier_neighbors(
                target=target,
                path=path,
                parsed_payload=parsed_json,
                exclude_tests=True,
                limit=10,
            )
        except Exception as exc:
            _common.record_internal_warning(None, "cosil.expand_frontier_neighbors", exc, blackboard=blackboard)
            expansion = None

    norm_path = _norm_locate_node(path)
    focused_reread = False
    if tool_name in ("read_lines", "read_file") and norm_path.endswith(".rs"):
        read_counts = activity.setdefault("_rs_read_counts", {})
        read_counts[norm_path] = int(read_counts.get(norm_path, 0)) + 1
        focused_reread = read_counts[norm_path] >= 2

    structured_hint = bool((expansion or {}).get("structured_hint")) and tool_name == "inspect_rust_neighborhood"
    score, reasons = _score_nav_observation(
        tool_name,
        path,
        target,
        out_text,
        parsed_json,
        state,
        activity,
        blackboard,
        graph_provider=ckg,
        structured_hint=structured_hint,
        focused_reread=focused_reread,
    )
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
    blind_or_nockg_keep = (
        tool_name in ("read_lines", "read_file")
        and norm_path.endswith(".rs")
        and (ckg is None or "blind_no_anchors" in reasons)
        and "non_prod_path" not in reasons
        and "generic_stopword" not in reasons
        and "falsified_node" not in reasons
    )
    keep_shared = (score >= _CFG.cosil_keep_threshold) or warm_keep or blind_or_nockg_keep

    if not keep_shared:
        if norm_key:
            _add_unique_capped(pruned, norm_key, cap=_CFG.cosil_pruned_nodes_cap)
        if tool_name in ("inspect_rust_neighborhood", "rust_symbols") and visible and "[Soft Pruner:" not in out_text:
            top_v = ", ".join(visible[:4])
            return False, (
                f"\n[Soft Pruner (score={score}): excluded from downstream shared cache; "
                f"refocus on visible_nodes: {top_v} or pass discard_node=\"{norm_key}\"]"
            )
        return False, ""

    resolved_path = _norm_locate_node(path) or _norm_locate_node(str((expansion or {}).get("resolved_path") or ""))
    resolved_sym = _norm_locate_node(target)
    if isinstance(parsed_json, dict):
        defs = parsed_json.get("definitions") or parsed_json.get("items") or []
        if defs and isinstance(defs[0], dict):
            resolved_path = resolved_path or _norm_locate_node(str(defs[0].get("path") or ""))
            resolved_sym = str(defs[0].get("name") or resolved_sym)
    elif expansion and expansion.get("resolved_symbol"):
        resolved_sym = str(expansion["resolved_symbol"])

    entry = {"target": norm_key, "path": resolved_path, "symbol": resolved_sym, "score": score}
    if not any(c.get("target") == norm_key for c in ctx_nodes):
        ctx_nodes.append(entry)
        ctx_nodes.sort(key=lambda c: -float(c.get("score") or 0.0))
        if len(ctx_nodes) > 12:
            del ctx_nodes[12:]

    bb_falsified = {_norm_locate_node(x) for x in ((blackboard or {}).get("locate_falsified_nodes") or ())}
    excluded = set(visited) | set(pruned) | bb_falsified
    stopwords = _resolve_stopwords(ckg)

    if expansion is not None:
        for nb in expansion.get("neighbors") or ():
            nb_file = str(nb).split(":", 1)[0]
            if nb_file.endswith(".rs") and _is_non_prod_path(nb_file):
                continue
            _add_unique_capped(visible, nb, cap=10, exclude=excluded)
        defs_for_enum = expansion.get("defs_for_consumers") or ()
        if ckg is not None and defs_for_enum and hasattr(_rust_impact, "enum_match_consumers_for_defs"):
            try:
                match_hits = _rust_impact.enum_match_consumers_for_defs(ckg, list(defs_for_enum), limit=4)
                for mh in match_hits:
                    mpath = _norm_locate_node(str(mh.get("path") or ""))
                    mfn = str(mh.get("caller") or "").strip()
                    if mpath and not _is_non_prod_path(mpath):
                        _add_unique_capped(visible, f"{mpath}:{mfn or mh.get('line', 1)}", cap=10, exclude=excluded)
            except Exception as exc:
                _common.record_internal_warning(None, "cosil.enum_match_consumers", exc, blackboard=blackboard)
    elif tool_name == "inspect_rust_neighborhood" and isinstance(parsed_json, dict):
        _expand_visible_from_payload(visible, parsed_json, excluded=excluded, stopwords=stopwords)
        defs_for_enum = parsed_json.get("definitions") or parsed_json.get("items") or []
        if "enum_match_consumers" not in parsed_json and ckg is not None and defs_for_enum and isinstance(defs_for_enum[0], dict):
            try:
                match_hits = _rust_impact.enum_match_consumers_for_defs(ckg, [defs_for_enum[0]], limit=4)
                for mh in match_hits:
                    mpath = _norm_locate_node(str(mh.get("path") or ""))
                    mfn = str(mh.get("caller") or "").strip()
                    if mpath and not _is_non_prod_path(mpath):
                        _add_unique_capped(visible, f"{mpath}:{mfn or mh.get('line', 1)}", cap=10, exclude=excluded)
            except Exception as exc:
                _common.record_internal_warning(None, "cosil.enum_match_consumers", exc, blackboard=blackboard)

    if visible and "[Graph Frontier (visible_nodes):" not in out_text:
        if tool_name == "inspect_rust_neighborhood":
            return True, f"\n[Graph Frontier (visible_nodes): {', '.join(visible[:5])}]"
        surfaced = activity.setdefault("_surfaced_frontier", set())
        new_nodes = [v for v in visible[:5] if v not in surfaced]
        if new_nodes:
            surfaced.update(new_nodes)
            return True, f"\n[Graph Frontier (visible_nodes): {', '.join(new_nodes)}]"
    return True, ""


def observe_navigation_tool(
    tool_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    out_text: str,
    *,
    activity: dict[str, Any],
    blackboard: dict[str, Any] | None,
    state: Any,
    cache_hit: bool,
    graph_provider: Any = None,
    cosil_enabled: bool = True,
) -> tuple[bool, str]:
    """Unified CoSIL observation hook across Navigator read/symbol/graph tools."""
    if not cosil_enabled:
        return True, ""
    if tool_name in ("read_lines", "read_file"):
        p = str(kwargs.get("path") or (args[0] if args else ""))
        if not p or p.startswith("tests/") or "/tests/" in p:
            return False, ""
        if not p.endswith(".rs"):
            return True, ""
        return _update_nav_frontier(
            activity, blackboard, state, tool_name, p, p, out_text, cache_hit,
            graph_provider=graph_provider, cosil_enabled=cosil_enabled,
        )
    if tool_name == "rust_symbols":
        sym = str(kwargs.get("name") or (args[0] if args else "")).strip()
        raw_path = str(kwargs.get("path") or ".").strip()
        p = raw_path if raw_path.endswith(".rs") else ""
        if not sym and not p:
            return False, ""
        _, hint = _update_nav_frontier(
            activity, blackboard, state, tool_name, p, sym or p, out_text, cache_hit,
            graph_provider=graph_provider, cosil_enabled=cosil_enabled,
        )
        return False, hint
    if tool_name == "search_code":
        q = str(kwargs.get("query") or (args[0] if args else "")).strip()
        m_hit = re.search(r"(?m)^([^\s:]+\.rs):\d+[: ]", out_text or "")
        hit_path = m_hit.group(1) if m_hit else ""
        if hit_path and (hit_path.startswith("tests/") or "/tests/" in hit_path):
            return False, ""
        if not hit_path and not q:
            return False, ""
        _, hint = _update_nav_frontier(
            activity, blackboard, state, tool_name, hit_path, hit_path or q, out_text, cache_hit,
            graph_provider=graph_provider, cosil_enabled=cosil_enabled,
        )
        return False, hint
    if tool_name == "inspect_rust_neighborhood":
        tgt = str(kwargs.get("target") or (args[0] if args else "")).strip()
        if not tgt:
            return False, ""
        return _update_nav_frontier(
            activity, blackboard, state, tool_name, "", tgt, out_text, cache_hit,
            graph_provider=graph_provider, cosil_enabled=cosil_enabled,
        )
    return True, ""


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
    raw_ctx = list(activity.get("context_nodes") or blackboard.get("locate_context_nodes") or ())
    rs_ctx = [cn for cn in raw_ctx if str(cn.get("path") or "").endswith(".rs")]
    ctx_lines = [
        f"- {cn.get('path')}:{cn.get('symbol')} (score={cn.get('score')})"
        for cn in (rs_ctx or raw_ctx)[:10]
    ]
    files_read_rs = [
        str(f) for f in (activity.get("files_read") or ())
        if str(f).endswith(".rs") and not _is_non_prod_path(str(f))
    ][:10]
    vis_nodes = list((activity.get("visible_nodes") or blackboard.get("locate_visible_nodes") or ())[:6])
    falsified = list((blackboard.get("locate_falsified_nodes") or ())[:8])
    last_ai = _extract_last_ai_text(base_msgs, max_chars=750)
    last_tool_err = ""
    for msg in reversed(base_msgs[-8:]):
        m_type = str(getattr(msg, "type", "") or (msg.get("role", "") if isinstance(msg, dict) else "")).lower()
        if m_type != "tool":
            continue
        t_content = getattr(msg, "content", None) if not isinstance(msg, dict) else msg.get("content")
        if isinstance(t_content, list):
            t_content = " ".join(str(x.get("text") or "") for x in t_content if isinstance(x, dict))
        t_txt = str(t_content or "").strip()
        if t_txt.startswith("Error") or "Notice:" in t_txt or "rejected" in t_txt.lower():
            last_tool_err = t_txt[:600]
            break
    parts = [
        f"Issue Summary:\n{issue[:950]}",
        f"Issue Anchors: symbols={issue_contract.get('requested_symbols', [])[:15]}, files={issue_contract.get('referenced_files', [])[:8]}",
    ]
    if ctx_lines:
        parts.append("Verified Graph Context Nodes:\n" + "\n".join(ctx_lines))
    if files_read_rs:
        parts.append(f"Navigator Production .rs Files Read: {', '.join(files_read_rs)}")
    if vis_nodes:
        parts.append(f"Unexplored Visible Frontier: {', '.join(vis_nodes)}")
    if falsified:
        parts.append(f"Falsified / Discarded Nodes (exclude from root_candidate): {', '.join(falsified)}")
    if last_tool_err:
        parts.append(f"Latest Rejected Handoff / Tool Feedback (fix this before resubmitting):\n{last_tool_err}")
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
    suggester_locked: bool = False,
) -> dict[str, Any]:
    """Optional single-step CoSIL Reflective Alignment pass on clean short context."""
    if not getattr(ctx, "cosil_enabled", True) or suggester_locked:
        return nav_payload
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
        "Review the candidate chains below against the Verified Graph Context Nodes.\n"
        "- Prune bystander chains if one chain is clearly backed by direct code/backtrace evidence (set needs_architecture_planning=False if single-file root is clear).\n"
        "- If two chains remain genuinely indistinguishable, keep both in candidate_chains, set unresolved_chain_ids, and explain why.\n"
        "- Ensure every root_candidate ChainNode cites concrete evidence and accurate CKG path/symbol/spans.\n\n"
        f"Candidate Chains to Align:\n{json.dumps(chains, ensure_ascii=False)[:1800]}\n\n"
        "Call submit_localization_bundle(...) now."
    )
    align_msgs = _call_hook(
        "_build_nav_wrapup_context",
        _build_nav_wrapup_context,
        ctx.issue,
        ctx.issue_contract,
        ctx.state,
        ctx.nav_activity,
        ctx.blackboard,
        nav_holder.get("history") or [],
        align_prompt,
    )
    align_start = _client_calls_made(ctx.client)
    align_llm = _role_mod()._make_guarded_llm(
        ctx.chat_model_factory,
        ctx.model,
        ctx.api_key,
        ctx.base_url,
        ctx.client,
        ctx.compress_fn,
        "navigator_align",
        align_start,
        1,
        ctx.budgets["verifier_reserve"],
    )
    align_agent = ctx.create_agent_fn(model=align_llm, tools=nav_handoff, system_prompt=ctx.prompts_mod.NAVIGATOR_PROMPT)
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


_hooks.register_layer(globals(), ["observe_navigation_tool", "_run_nav_reflective_alignment"])
