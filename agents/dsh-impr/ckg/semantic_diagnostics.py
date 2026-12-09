"""Tier-2 rustc JSON semantic extraction: multi-span ownership witnesses, macro bridges, and verified edges."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

_loader = sys.modules["_dsh_impr_loader"]
_config_mod = _loader.load_locate_module("config.py")
_parser_mod = _loader.load_locate_module("ckg/ast_parser.py")

_DIAG_CFG = _config_mod.DEFAULT_CONFIG.diag_slicer
_CLEAN_TYPE_FN = _parser_mod._clean_rust_type_name

_OWNERSHIP_LIFETIME_CODES = frozenset({
    "E0382", "E0507", "E0508", "E0509",
    "E0499", "E0500", "E0501", "E0502", "E0503", "E0505", "E0506", "E0596",
    "E0106", "E0310", "E0311", "E0495", "E0515", "E0521", "E0597", "E0621", "E0716",
})

_TYPE_MENTION_RES = (
    re.compile(r"has type `([^`]+)`"),
    re.compile(r"value of type `([^`]+)`"),
    re.compile(r"argument of type `([^`]+)`"),
    re.compile(r"`([^`]+)` does not implement the `Copy` trait"),
)
_E0046_MISSING_RE = re.compile(r"missing:\s*`([^`]+)`")
_TRAIT_METHOD_RE = re.compile(r"(?:method|associated function|constant|type)\s+`([^`]+)`")
_TRAIT_NAME_RE = re.compile(r"trait\s+`([^`]+)`")
_CALL_FN_NAME_RE = re.compile(r"`(?:([A-Z]\w*)::)?([A-Za-z_]\w*)`")
_ENUM_PATTERN_RE = re.compile(r"`([A-Z]\w*)::[A-Z_]\w*`")
_ENUM_TYPE_RE = re.compile(r"type\s+`(?:[\w:]+::)?([A-Z]\w*)(?:<[^`>]*>)?`")
_DEF_FN_RE = re.compile(r"\bfn\s+([A-Za-z_]\w*)")
_DEF_TRAIT_RE = re.compile(r"\btrait\s+([A-Za-z_]\w*)")


def _rel_span_path(reader: Any, fname: str) -> str:
    if not fname or fname.startswith("<"):
        return ""
    if reader is not None and reader.root_path is not None:
        resolved = reader.resolve_span_file(fname, skip_git=True)
        if resolved is not None:
            try:
                return resolved.relative_to(reader.root_path).as_posix()
            except ValueError:
                pass
    return fname.replace("\\", "/").lstrip("./")


def _classify_span_role(span: dict[str, Any], parent_msg: str = "") -> str:
    lbl = f"{span.get('label') or ''} {parent_msg or ''}".lower()
    if any(k in lbl for k in ("dropped here", "while still borrowed", "might be used here, when", "returns from")):
        return "LIVE_RANGE_END"
    if span.get("is_primary") or any(
        k in lbl for k in ("used here after move", "cannot borrow", "cannot assign", "borrow later used", "does not live long enough")
    ):
        return "CONFLICT_USE"
    if any(k in lbl for k in ("value moved", "moved here", "borrow occurs here", "mutable borrow", "immutable borrow", "borrowed here")):
        return "LOAN_OR_MOVE"
    if any(k in lbl for k in ("move occurs because", "has type", "created here", "binding")):
        return "ORIGIN"
    return "EVIDENCE"


def _enclosing_fn_header(ckg: Any, fpath: Path, line_num: int) -> tuple[int, str] | None:
    if ckg is None or not hasattr(ckg, "get_parsed_file"):
        return None
    try:
        pf = ckg.get_parsed_file(fpath)
    except Exception:
        return None
    if pf is None:
        return None
    best: dict[str, Any] | None = None
    best_span = 10**9
    for it in getattr(pf, "items", ()):
        if it.get("kind") != "fn":
            continue
        s_ln = int(it.get("line") or 0)
        e_ln = int(it.get("end_line") or s_ln)
        if s_ln <= line_num <= e_ln and (e_ln - s_ln) < best_span:
            best_span = e_ln - s_ln
            best = it
    if best and best.get("context"):
        return int(best["line"]), str(best["context"])
    return None


def build_ownership_lifetime_witness(diag: dict[str, Any], reader: Any, ckg: Any = None) -> str:
    """Build a multi-span causal timeline and non-Clone guard for ownership/borrow/lifetime errors."""
    code = str(diag.get("code") or "")
    cat = str(diag.get("category") or "")
    if code not in _OWNERSHIP_LIFETIME_CODES and cat not in ("ownership_move", "borrow_conflict", "lifetime"):
        return ""

    raw_anchors: list[tuple[str, int, str, str]] = []
    texts_for_types: list[str] = [str(diag.get("message") or "")]

    for sp in diag.get("spans") or ():
        if not isinstance(sp, dict):
            continue
        fn = sp.get("file_name")
        ls = sp.get("line_start")
        lbl = str(sp.get("label") or "")
        if lbl:
            texts_for_types.append(lbl)
        if fn and isinstance(ls, int) and ls >= 1:
            raw_anchors.append((str(fn), ls, _classify_span_role(sp), lbl or str(diag.get("message") or "")[:90]))

    for ch in diag.get("children") or ():
        if not isinstance(ch, dict):
            continue
        c_msg = str(ch.get("message") or "")
        if c_msg:
            texts_for_types.append(c_msg)
        for sp in ch.get("spans") or ():
            if not isinstance(sp, dict):
                continue
            fn = sp.get("file_name")
            ls = sp.get("line_start")
            lbl = str(sp.get("label") or c_msg[:90])
            if fn and isinstance(ls, int) and ls >= 1:
                raw_anchors.append((str(fn), ls, _classify_span_role(sp, c_msg), lbl))

    # Deduplicate by (file, line, role) preserving order
    anchors: list[tuple[Path | None, str, int, str, str]] = []
    seen_anchor: set[tuple[str, int]] = set()
    role_prio = {"ORIGIN": 0, "LOAN_OR_MOVE": 1, "CONFLICT_USE": 2, "LIVE_RANGE_END": 3, "EVIDENCE": 4}
    for fn, ls, role, note in raw_anchors:
        resolved = reader.resolve_span_file(fn, skip_git=True) if reader is not None else None
        rel = _rel_span_path(reader, fn)
        key = (rel or fn, ls)
        if key in seen_anchor:
            continue
        seen_anchor.add(key)
        anchors.append((resolved, rel or fn, ls, role, note))

    # Detect non-Clone / non-Copy workspace type capabilities from diagnostic text
    cap_warnings: list[str] = []
    if ckg is not None and hasattr(ckg, "query_type_capabilities"):
        seen_cap_t: set[str] = set()
        blob = "\n".join(texts_for_types)
        for pat in _TYPE_MENTION_RES:
            for m in pat.finditer(blob):
                leaf = _CLEAN_TYPE_FN(m.group(1))
                if not leaf or leaf in seen_cap_t:
                    continue
                seen_cap_t.add(leaf)
                try:
                    caps = ckg.query_type_capabilities(leaf)
                except Exception:
                    continue
                if caps.get("defined_in_workspace") and not caps.get("has_clone"):
                    cap_warnings.append(
                        f"[TypeCapability] `{caps['resolved_type']}` is defined in workspace and lacks `Copy`/`Clone` "
                        "(avoid speculative `.clone()`; prefer `&`/`&mut` borrow, single move, or re-scoping)."
                    )
                elif caps.get("defined_in_workspace") and not caps.get("has_copy") and cat == "ownership_move":
                    cap_warnings.append(
                        f"[TypeCapability] `{caps['resolved_type']}` implements `Clone` but not `Copy`."
                    )

    if len(anchors) < 2 and not cap_warnings:
        return ""

    lines_out: list[str] = [f"[Ownership/Lifetime Causal Witness ({len(anchors)} anchors)]:"]
    # Render causal timeline grouped in execution/source order
    ordered = sorted(anchors, key=lambda a: (a[1], a[2], role_prio.get(a[3], 9)))
    max_lines = int(getattr(_DIAG_CFG, "ownership_witness_max_lines", 36))
    max_chars = int(getattr(_DIAG_CFG, "ownership_witness_max_chars", 1800))
    rendered_lines = 0

    by_file: dict[str, list[tuple[Path | None, str, int, str, str]]] = {}
    for anc in ordered:
        by_file.setdefault(anc[1], []).append(anc)

    for rel, group in by_file.items():
        if rendered_lines >= max_lines:
            break
        fpath = group[0][0]
        src_lines = reader.get_file_lines(fpath) if (fpath is not None and reader is not None) else None
        if ckg is not None and fpath is not None:
            sig = _enclosing_fn_header(ckg, fpath, group[0][2])
            if sig and all(sig[0] != g[2] for g in group):
                lines_out.append(f"  fn@{rel}:{sig[0]}: {sig[1][:140]}")
                rendered_lines += 1
        lines_out.append(f"  -- {rel} --")
        rendered_lines += 1
        prev_ln: int | None = None
        for _, _, ln, role, note in group:
            if rendered_lines >= max_lines:
                break
            if prev_ln is not None and ln - prev_ln > 3:
                lines_out.append("    ...")
                rendered_lines += 1
            elif prev_ln is not None and src_lines and 1 < ln - prev_ln <= 3:
                for mid in range(prev_ln + 1, ln):
                    if 1 <= mid <= len(src_lines) and rendered_lines < max_lines:
                        lines_out.append(f"    {mid:4d}: {src_lines[mid - 1][:140]}")
                        rendered_lines += 1
            code_txt = ""
            if src_lines and 1 <= ln <= len(src_lines):
                code_txt = src_lines[ln - 1][:130]
            clean_note = " ".join(note.split())[:80]
            if code_txt:
                lines_out.append(f"  > {ln:4d} [{role}]: {code_txt}  // {clean_note}")
            else:
                lines_out.append(f"  > {ln:4d} [{role}]: // {clean_note}")
            rendered_lines += 1
            prev_ln = ln

    for warn in cap_warnings[:2]:
        lines_out.append(warn)

    joined = "\n".join(lines_out)
    return joined[:max_chars] if len(joined) > max_chars else joined


def build_macro_expansion_bridge(diag: dict[str, Any], reader: Any, ckg: Any = None) -> str:
    """Reconstruct call_site <-> def_site / #[proc_macro] bridge from recursive span expansions."""
    chains: list[list[dict[str, Any]]] = []
    max_depth = int(getattr(_DIAG_CFG, "macro_expansion_max_depth", 4))

    def _collect_chain(span: dict[str, Any]) -> None:
        chain: list[dict[str, Any]] = []
        exp = span.get("expansion")
        cur_depth = 0
        while isinstance(exp, dict) and cur_depth < max_depth:
            chain.append({
                "macro": str(exp.get("macro_decl_name") or ""),
                "call_site": exp.get("span") if isinstance(exp.get("span"), dict) else None,
                "def_site": exp.get("def_site_span") if isinstance(exp.get("def_site_span"), dict) else None,
            })
            cs = exp.get("span")
            exp = cs.get("expansion") if isinstance(cs, dict) else None
            cur_depth += 1
        if chain:
            chains.append(chain)

    for sp in diag.get("spans") or ():
        if isinstance(sp, dict) and sp.get("expansion"):
            _collect_chain(sp)
    if not chains:
        for ch in diag.get("children") or ():
            for sp in ch.get("spans") or ():
                if isinstance(sp, dict) and sp.get("expansion"):
                    _collect_chain(sp)
    if not chains:
        return ""

    sem_idx = ckg.semantic_index() if (ckg is not None and hasattr(ckg, "semantic_index") and getattr(ckg, "semantic_enabled", True)) else None
    out: list[str] = ["[Macro Expansion Bridge]:"]
    seen_steps: set[tuple[str, str, int]] = set()
    max_chars = int(getattr(_DIAG_CFG, "macro_bridge_max_chars", 1200))

    for chain in chains[:2]:
        for depth_i, step in enumerate(chain):
            m_raw = step["macro"] or "<macro>"
            m_clean = m_raw.strip()
            for prefix, suffix in (("#[derive(", ")]"), ("#[", "]")):
                if m_clean.startswith(prefix) and m_clean.endswith(suffix):
                    m_clean = m_clean[len(prefix):-len(suffix)]
            m_clean = m_clean.rstrip("!").split("::")[-1].strip()

            cs = step.get("call_site")
            ds = step.get("def_site")
            if cs and cs.get("file_name") and cs.get("line_start"):
                c_rel = _rel_span_path(reader, str(cs["file_name"]))
                c_ln = int(cs["line_start"])
                skey = ("call", c_rel, c_ln)
                if skey not in seen_steps:
                    seen_steps.add(skey)
                    out.append(f"  depth={depth_i + 1} call_site {m_raw} @ {c_rel}:{c_ln}")
                    fpath = reader.resolve_span_file(str(cs["file_name"]), skip_git=True) if reader else None
                    src_lines = reader.get_file_lines(fpath) if (fpath and reader) else None
                    if src_lines and 1 <= c_ln <= len(src_lines):
                        for ln in range(max(1, c_ln - 1), min(len(src_lines), c_ln + 2) + 1):
                            mark = ">" if ln == c_ln else " "
                            out.append(f"    {mark} {ln:4d}: {src_lines[ln - 1][:140]}")

            def_resolved = None
            if ds and ds.get("file_name") and ds.get("line_start"):
                d_rel = _rel_span_path(reader, str(ds["file_name"]))
                d_ln = int(ds["line_start"])
                dfpath = reader.resolve_span_file(str(ds["file_name"]), skip_git=True) if reader else None
                if dfpath is not None:
                    def_resolved = (d_rel, d_ln, dfpath)
            if def_resolved is None and sem_idx is not None and m_clean in sem_idx.proc_macros:
                pm = sem_idx.proc_macros[m_clean]
                pm_rel = str(pm.get("path") or "")
                pm_ln = int(pm.get("line") or 0)
                pm_path = (reader.root_path / pm_rel).resolve() if (reader and reader.root_path and pm_rel) else None
                if pm_rel and pm_ln:
                    def_resolved = (pm_rel, pm_ln, pm_path if (pm_path and pm_path.is_file()) else None)
            if def_resolved is not None:
                d_rel, d_ln, dfpath = def_resolved
                dkey = ("def", d_rel, d_ln)
                if dkey not in seen_steps:
                    seen_steps.add(dkey)
                    out.append(f"  macro_def {m_raw} @ {d_rel}:{d_ln}")
                    d_lines = reader.get_file_lines(dfpath) if (dfpath and reader) else None
                    if d_lines and 1 <= d_ln <= len(d_lines):
                        for ln in range(d_ln, min(len(d_lines), d_ln + 4) + 1):
                            out.append(f"    | {ln:4d}: {d_lines[ln - 1][:140]}")

    if len(out) <= 1:
        return ""
    joined = "\n".join(out)
    return joined[:max_chars] if len(joined) > max_chars else joined


def extract_compiler_verified_edges(
    diagnostics: list[dict[str, Any]],
    root: Path,
    manifest_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Extract grounded cross-file call, trait-impl, enum-match, and macro edges from rustc JSON."""
    if not diagnostics:
        return []
    reader = None
    try:
        diag_mod = _loader.load_locate_module("rust_diagnostics.py")
        reader = diag_mod.SourceSpanReader(root, manifest_dir)
    except Exception:
        pass

    edges: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int, str, str, int]] = set()

    def _emit(
        kind: str,
        caller_path: str,
        call_line: int,
        callee: str,
        callee_owner: str,
        target_path: str,
        target_line: int,
        evidence: str,
    ) -> None:
        if not caller_path or not call_line or not (callee or callee_owner or target_path):
            return
        k = (kind, caller_path, int(call_line), callee, target_path, int(target_line))
        if k in seen_keys:
            return
        seen_keys.add(k)
        edges.append({
            "kind": kind,
            "caller_path": caller_path,
            "call_line": int(call_line),
            "callee": callee,
            "callee_owner": callee_owner,
            "target_path": target_path,
            "target_line": int(target_line),
            "evidence": evidence[:160],
            "confidence": 1.0,
        })

    def _read_def_ident(raw_fname: str, line_no: int, pattern: re.Pattern[str]) -> str:
        if reader is None or not raw_fname or line_no < 1:
            return ""
        fp = reader.resolve_span_file(raw_fname, skip_git=True)
        lines = reader.get_file_lines(fp) if fp is not None else None
        if not lines or line_no > len(lines):
            return ""
        m = pattern.search(lines[line_no - 1])
        return m.group(1) if m else ""

    def _collect_all_spans(diag: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
        out = [(sp, str(sp.get("label") or "")) for sp in (diag.get("spans") or ()) if isinstance(sp, dict)]
        for ch in diag.get("children") or ():
            if not isinstance(ch, dict):
                continue
            c_msg = str(ch.get("message") or "")
            for sp in ch.get("spans") or ():
                if isinstance(sp, dict):
                    out.append((sp, f"{sp.get('label') or ''} {c_msg}".strip()))
        return out

    for diag in diagnostics:
        if diag.get("level") != "error":
            continue
        code = str(diag.get("code") or "")
        msg = str(diag.get("message") or "")
        all_spans = _collect_all_spans(diag)
        primary = next((sp for sp, _ in all_spans if sp.get("is_primary") and sp.get("file_name") and sp.get("line_start")), None)
        if primary is None and all_spans:
            primary = next((sp for sp, _ in all_spans if sp.get("file_name") and sp.get("line_start")), None)
        p_path = _rel_span_path(reader, str(primary["file_name"])) if primary else ""
        p_line = int(primary.get("line_start") or 0) if primary else 0

        # 1. Macro expansion bridges (span.expansion call_site -> def_site)
        for sp, _ in all_spans:
            exp = sp.get("expansion")
            depth = 0
            while isinstance(exp, dict) and depth < 4:
                cs = exp.get("span") if isinstance(exp.get("span"), dict) else None
                ds = exp.get("def_site_span") if isinstance(exp.get("def_site_span"), dict) else None
                m_name = str(exp.get("macro_decl_name") or "").strip().rstrip("!")
                if cs and cs.get("file_name") and cs.get("line_start") and m_name:
                    c_p = _rel_span_path(reader, str(cs["file_name"]))
                    c_l = int(cs["line_start"])
                    d_p = _rel_span_path(reader, str(ds["file_name"])) if (ds and ds.get("file_name")) else ""
                    d_l = int(ds.get("line_start") or 0) if ds else 0
                    if reader and reader.resolve_span_file(str(cs["file_name"]), skip_git=True) is not None:
                        _emit("compiler_verified_macro_expansion", c_p, c_l, m_name, "", d_p, d_l, f"macro {m_name}")
                exp = cs.get("expansion") if isinstance(cs, dict) else None
                depth += 1

        # 2. E0061 / E0308 "defined here" call-site -> callee definition
        if code in ("E0061", "E0308") and p_path and p_line:
            for sp, note_txt in all_spans:
                if sp is primary:
                    continue
                low_n = note_txt.lower()
                if ("defined here" in low_n or "associated function defined here" in low_n) and sp.get("file_name") and sp.get("line_start"):
                    t_path = _rel_span_path(reader, str(sp["file_name"]))
                    t_line = int(sp["line_start"])
                    m_fn = _CALL_FN_NAME_RE.search(note_txt) or _CALL_FN_NAME_RE.search(msg)
                    c_owner = m_fn.group(1) or "" if m_fn else ""
                    c_leaf = m_fn.group(2) or "" if m_fn else ""
                    if not c_leaf:
                        c_leaf = _read_def_ident(str(sp["file_name"]), t_line, _DEF_FN_RE)
                    if c_leaf or t_path:
                        _emit("compiler_verified_call", p_path, p_line, c_leaf, c_owner, t_path, t_line, f"{code}: defined here")

        # 3. Trait / Impl contract mismatches (E0046, E0053, E0195, E0407)
        elif code in ("E0046", "E0053", "E0195", "E0407") and p_path and p_line:
            tr_m = _TRAIT_NAME_RE.search(msg)
            trait_nm = _CLEAN_TYPE_FN(tr_m.group(1)) if tr_m else ""
            if code == "E0046":
                miss_m = _E0046_MISSING_RE.search(msg)
                meth_nm = miss_m.group(1).split(",")[0].strip().strip("`") if miss_m else ""
            else:
                mm = _TRAIT_METHOD_RE.search(msg)
                meth_nm = mm.group(1) if mm else ""
            t_sp = next(
                (
                    sp for sp, nt in all_spans
                    if sp is not primary and sp.get("file_name") and sp.get("line_start")
                    and any(k in nt.lower() for k in ("definition in trait", "in trait", "from trait", "defined in", "item in trait", "trait"))
                ),
                None,
            )
            t_path = _rel_span_path(reader, str(t_sp["file_name"])) if t_sp else ""
            t_line = int(t_sp["line_start"]) if t_sp else 0
            if not trait_nm and t_sp:
                trait_nm = _read_def_ident(str(t_sp["file_name"]), t_line, _DEF_TRAIT_RE)
            if meth_nm or trait_nm:
                _emit("compiler_verified_trait_impl", p_path, p_line, meth_nm, trait_nm, t_path, t_line, f"{code}: {msg[:80]}")

        # 4. E0004 Exhaustive enum match edge
        elif code == "E0004" and p_path and p_line:
            enum_name = ""
            m_pat = _ENUM_PATTERN_RE.search(msg)
            if m_pat:
                enum_name = m_pat.group(1)
            else:
                m_ty = _ENUM_TYPE_RE.search(msg)
                if m_ty:
                    enum_name = m_ty.group(1)
            if not enum_name:
                for ch in diag.get("children") or ():
                    mp2 = _ENUM_PATTERN_RE.search(str(ch.get("message") or ""))
                    if mp2:
                        enum_name = mp2.group(1)
                        break
            if enum_name:
                _emit("compiler_verified_enum_match", p_path, p_line, enum_name, enum_name, "", 0, f"E0004: {msg[:80]}")

    return edges
