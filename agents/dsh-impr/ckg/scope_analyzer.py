"""Horizontal refactoring scope detection (cross-binary & crate-wide lifetime inventory)."""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_loader = sys.modules["_dsh_impr_loader"]
_regex_mod = _loader.load_locate_module("regex_catalog.py")
_parser_mod = _loader.load_locate_module("ckg/ast_parser.py")

_is_test_rel_path = _parser_mod._is_test_rel_path
_NON_STATIC_LT_RE = _regex_mod.NON_STATIC_LIFETIME_RE


def has_non_ref_param_lifetime(sig: str, lt: str) -> bool:
    """Return True when lifetime `lt` is bound inside a non-reference parameter type (e.g. Wrapper<'a, T>)."""
    m = re.search(r"\bfn\s+[A-Za-z_]\w*\s*<[^>]+>", sig or "")
    if not m:
        return False
    open_p = sig.find("(", m.end())
    if open_p < 0:
        return False
    depth = 0
    close_p = -1
    for idx in range(open_p, len(sig)):
        ch = sig[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_p = idx
                break
    params = sig[open_p + 1:close_p] if close_p > open_p else sig[open_p + 1:].split("->", 1)[0]
    stripped = re.sub(rf"&\s*{re.escape(lt)}\b(?:\s+mut\b)?", "", params)
    return bool(re.search(rf"{re.escape(lt)}\b", stripped))


def _bin_stem(rel: str) -> str:
    if "/src/bin/" in rel:
        tail = rel.split("/src/bin/", 1)[1]
    elif rel.startswith("src/bin/"):
        tail = rel[len("src/bin/"):]
    else:
        return ""
    head = tail.split("/", 1)[0]
    return head[:-3] if head.endswith(".rs") else head


def _mod_stem(rel: str) -> str:
    stem = Path(rel).stem
    return Path(rel).parent.name if stem == "mod" else stem


def detect_scope_patterns(
    graph: Any,
    rel_files: list[str],
    issue_text: str = "",
    *,
    mentions_lifetime: bool = False,
    lifetime_cleanup_wording: bool = False,
) -> dict[str, Any]:
    """Detect horizontal cross-binary or crate-wide lifetime refactoring scope."""
    norm_files = [
        str(f).split(":", 1)[0].replace("\\", "/").lstrip("./")
        for f in (rel_files or ()) if f
    ]
    norm_set = set(norm_files)
    out: dict[str, Any] = {
        "cross_binary_shared_refactor": False,
        "crate_wide_lifetime_cleanup": False,
        "sibling_bins": [],
        "lifetime_files": [],
    }
    if not norm_files:
        return out

    touches_bin = any(_bin_stem(f) for f in norm_files)
    if not touches_bin and not (mentions_lifetime and lifetime_cleanup_wording):
        return out

    all_prod = graph._all_parsed(exclude_tests=True)
    seed_manifests = {graph.manifest_for_path(f) for f in norm_files}

    if touches_bin:
        bin_names = {_bin_stem(pf.rel_path) for pf in all_prod if _bin_stem(pf.rel_path)}
        if len(bin_names) >= 2:
            touched_bins = {_bin_stem(f) for f in norm_files if _bin_stem(f)}
            sibling_bins = [
                b for b in sorted(bin_names)
                if b not in touched_bins
                and issue_text
                and re.search(
                    rf"(?<![A-Za-z0-9_])(?:cargo[-_])?{r'[-_]'.join(re.escape(p) for p in re.split(r'[-_]+', b) if p)}(?![A-Za-z0-9_])",
                    issue_text,
                    re.IGNORECASE,
                )
            ]
            touches_shared = any(
                not _bin_stem(f) and not _is_test_rel_path(f) and f.endswith(".rs")
                for f in norm_set
            )
            if sibling_bins or touches_shared or (len(touched_bins) >= 2 and not touches_shared):
                out["cross_binary_shared_refactor"] = True
                out["sibling_bins"] = sibling_bins

    if mentions_lifetime and lifetime_cleanup_wording:
        lt_files: list[str] = []
        for pf in all_prod:
            if graph.manifest_for_path(pf.rel_path) not in seed_manifests:
                continue
            if any(
                not it.get("is_test")
                and it.get("kind") in ("trait", "fn")
                and (it.get("kind") == "trait" or str(it.get("vis") or "").startswith("pub") or "trait " in str(it.get("enclosing") or ""))
                and _NON_STATIC_LT_RE.search(str(it.get("context") or ""))
                for it in pf.items
            ):
                lt_files.append(pf.rel_path)
        if len(lt_files) >= 2:
            out["crate_wide_lifetime_cleanup"] = True
            out["lifetime_files"] = lt_files[:12]

    return out


def _compute_crate_centrality(graph: Any, crate_files: list[Any]) -> tuple[Counter[str], Counter[str], set[str]]:
    use_refs_all: Counter[str] = Counter()
    bin_use_refs: Counter[str] = Counter()
    lib_reexports: set[str] = set()
    for pf in crate_files:
        rel = pf.rel_path
        is_bin = rel.startswith("src/bin/") or "/src/bin/" in rel
        crate_ident = graph.crate_for_path(rel)
        try:
            raw_head = (graph.root / rel).read_text(encoding="utf-8", errors="replace")[:8000]
        except OSError:
            raw_head = ""
        if rel.endswith("lib.rs"):
            for m in re.finditer(r"\bpub\s+(?:mod|use)\s+(?:crate::)?([A-Za-z_]\w*)", raw_head):
                lib_reexports.add(m.group(1))
        seen_mods_here: set[str] = set()
        for m in re.finditer(rf"\buse\s+(?:crate|{re.escape(crate_ident)})::([A-Za-z_]\w*)", raw_head):
            mod_tok = m.group(1)
            if mod_tok not in seen_mods_here:
                seen_mods_here.add(mod_tok)
                use_refs_all[mod_tok] += 1
                if is_bin:
                    bin_use_refs[mod_tok] += 1
    return use_refs_all, bin_use_refs, lib_reexports


def _summarize_lifetime_scope(
    crate_files: list[Any],
    norm_set: set[str],
    use_refs_all: Counter[str],
    lib_reexports: set[str],
    max_chars: int,
) -> str:
    per_file: dict[str, list[tuple[bool, int, str]]] = {}
    for pf in crate_files:
        for it in pf.items:
            if it.get("is_test") or it.get("kind") not in ("trait", "fn", "struct", "enum"):
                continue
            ctx = str(it.get("context") or "").strip()
            vis = str(it.get("vis") or "")
            enc = str(it.get("enclosing") or "")
            is_trait = it.get("kind") == "trait" or "trait " in enc
            if not (is_trait or vis.startswith("pub")) or not _NON_STATIC_LT_RE.search(ctx):
                continue
            enc_tag = f" ({enc})" if enc else ""
            line_txt = f"- {pf.rel_path}:{it['line']} [{it['kind']}] {it['name']}{enc_tag}: {ctx[:320]}"
            per_file.setdefault(pf.rel_path, []).append((is_trait, int(it["line"]), line_txt))
    if not per_file:
        return ""

    ranked_files = sorted(
        per_file.keys(),
        key=lambda r: (
            0 if any(t for t, _, _ in per_file[r]) else 1,
            0 if r not in norm_set else 1,
            0 if _mod_stem(r) in lib_reexports else 1,
            -use_refs_all[_mod_stem(r)],
            -len(per_file[r]),
            r,
        ),
    )
    lines = ["Crate-Wide Lifetime / Trait Inventory (file overview first, then prioritized signatures):"]
    used = len(lines[0])
    for rel in ranked_files[:12]:
        t_cnt = sum(1 for t, _, _ in per_file[rel] if t)
        ov = f"  * {rel}: traits/trait-fns={t_cnt}, pub-lt={len(per_file[rel])}"
        if used + len(ov) + 1 > max_chars // 2:
            break
        lines.append(ov)
        used += len(ov) + 1
    per_file_sorted = {
        rel: sorted(items, key=lambda x: (0 if x[0] else 1, x[1]))
        for rel, items in per_file.items()
    }
    for pass_slice in (slice(0, 1), slice(1, 2), slice(2, None)):
        for rel in ranked_files:
            for _is_tr, _ln, txt in per_file_sorted[rel][pass_slice]:
                if used + len(txt) + 1 > max_chars:
                    return "\n".join(lines)
                lines.append(txt)
                used += len(txt) + 1
    return "\n".join(lines)


def _summarize_cross_binary_scope(
    graph: Any,
    crate_files: list[Any],
    norm_set: set[str],
    sibling_bins: tuple[str, ...] | list[str],
    bin_use_refs: Counter[str],
    lib_reexports: set[str],
    max_chars: int,
) -> str:
    sib_set = set(sibling_bins or ())
    if not sib_set:
        target_bins: set[str] = set()
        for p in norm_set:
            parts = Path(p).parts
            if "bin" in parts and parts.index("bin") + 1 < len(parts):
                target_bins.add(parts[parts.index("bin") + 1].removesuffix(".rs"))
        for pf in crate_files:
            parts = Path(pf.rel_path).parts
            if "bin" in parts and parts.index("bin") + 1 < len(parts):
                bname = parts[parts.index("bin") + 1].removesuffix(".rs")
                if bname not in target_bins:
                    sib_set.add(bname)
    sib_entries: list[tuple[tuple[int, int, int, str], str, str]] = []
    lib_candidates: list[tuple[tuple[int, int, int, int, str], str]] = []
    for pf in crate_files:
        rel = pf.rel_path
        is_bin = rel.startswith("src/bin/") or "/src/bin/" in rel
        if not is_bin:
            pubs = [
                f"{it['name']}({it['kind']})"
                for it in pf.items
                if not it.get("is_test") and str(it.get("vis") or "").startswith("pub") and it.get("kind") in ("fn", "struct", "trait")
            ]
            if rel.endswith("lib.rs"):
                try:
                    raw_lib = (graph.root / rel).read_text(encoding="utf-8", errors="replace")
                    reexp = [ln.strip() for ln in raw_lib.splitlines() if ln.lstrip().startswith("pub use ")]
                except OSError:
                    reexp = []
                tag = "; ".join(reexp)[:180] or ", ".join(dict.fromkeys(pubs))[:160]
            else:
                tag = ", ".join(dict.fromkeys(pubs))[:160]
            if tag:
                stem = _mod_stem(rel)
                rank_key = (
                    0 if rel.endswith("lib.rs") else 1,
                    -bin_use_refs[stem],
                    0 if stem in lib_reexports else 1,
                    -len(pubs),
                    rel,
                )
                lib_candidates.append((rank_key, f"- {rel}: {tag}"))
        elif any(f"/bin/{sb}/" in rel or f"/bin/{sb}.rs" in rel or rel.startswith(f"src/bin/{sb}/") or rel == f"src/bin/{sb}.rs" for sb in sib_set):
            crate_ident = graph.crate_for_path(rel)
            try:
                raw = (graph.root / rel).read_text(encoding="utf-8", errors="replace")
                crate_uses = [
                    ln.strip() for ln in raw.splitlines()
                    if ln.lstrip().startswith(("use crate::", f"use {crate_ident}::"))
                ][:6]
            except OSError:
                crate_uses = []
            fns = [it["name"] for it in pf.items if it.get("kind") == "fn" and not it.get("is_test")][:8]
            parts = Path(rel).parts
            bkey = parts[parts.index("bin") + 1].removesuffix(".rs") if "bin" in parts and parts.index("bin") + 1 < len(parts) else rel
            is_thin_main = rel.endswith("/main.rs") and not crate_uses and len(fns) <= 2
            sib_rank = (1 if is_thin_main else 0, -len(crate_uses), -len(fns), rel)
            sib_entries.append((sib_rank, bkey, f"- {rel}: imports={crate_uses}; fns={fns}"))
    sib_entries.sort(key=lambda x: x[0])
    lib_candidates.sort(key=lambda x: x[0])

    lines: list[str] = []
    used = 0
    if sib_entries:
        lines.append("Sibling Binary Imports & Helpers:")
        used = len(lines[0])
        per_bin_seen: Counter[str] = Counter()
        for _rk, bkey, sl in sib_entries:
            if per_bin_seen[bkey] >= 2:
                continue
            if used + len(sl) + 1 > max_chars // 2:
                continue
            per_bin_seen[bkey] += 1
            lines.append(sl)
            used += len(sl) + 1
    if lib_candidates:
        hdr = "Shared Library Modules & Public Exports (ranked by lib.rs / binary import centrality):"
        lines.append(hdr)
        used += len(hdr) + 1
        for _k, lt in lib_candidates[:10]:
            if used + len(lt) + 1 > max_chars:
                break
            lines.append(lt)
            used += len(lt) + 1
    return "\n".join(lines)[:max_chars]


def summarize_horizontal_scope(
    graph: Any,
    rel_files: list[str],
    *,
    mode: str = "lifetime",
    sibling_bins: tuple[str, ...] | list[str] = (),
    max_chars: int = 1600,
) -> str:
    """Render a centrality-ranked horizontal sibling/shared-API inventory for Suggester and Verifier."""
    norm_files = [
        str(f).split(":", 1)[0].replace("\\", "/").lstrip("./")
        for f in (rel_files or ()) if f
    ]
    norm_set = set(norm_files)
    if not norm_set:
        return ""
    all_prod = graph._all_parsed(exclude_tests=True)
    seed_manifests = {graph.manifest_for_path(f) for f in norm_set}
    crate_files = [pf for pf in all_prod if graph.manifest_for_path(pf.rel_path) in seed_manifests]
    use_refs_all, bin_use_refs, lib_reexports = _compute_crate_centrality(graph, crate_files)

    if mode == "lifetime":
        return _summarize_lifetime_scope(crate_files, norm_set, use_refs_all, lib_reexports, max_chars)
    if mode == "cross_binary":
        return _summarize_cross_binary_scope(graph, crate_files, norm_set, sibling_bins, bin_use_refs, lib_reexports, max_chars)
    return ""


_GENERIC_SIBLING_TRAITS = frozenset({
    "Debug", "Display", "Clone", "Copy", "Default",
    "PartialEq", "Eq", "PartialOrd", "Ord", "Hash",
    "From", "Into", "TryFrom", "TryInto", "AsRef", "AsMut",
    "Borrow", "BorrowMut", "Deref", "DerefMut", "Drop",
    "Send", "Sync", "Unpin", "Error", "Future", "Stream",
    "Iterator", "IntoIterator", "Serialize", "Deserialize",
})
_BOILERPLATE_PUB_FNS = frozenset({"new", "default", "from", "into", "fmt", "clone", "drop"})


def _file_isomorphism_signature(pf: Any) -> tuple[set[str], set[str], str, str]:
    """Extract `(T_custom, F_pub, M_parent, M_root)` topological signature for a parsed production file."""
    rel = str(getattr(pf, "rel_path", "") or "").replace("\\", "/").lstrip("./")
    t_custom: set[str] = set()
    for ib in getattr(pf, "impl_blocks", ()) or ():
        if ib.get("is_test") or not ib.get("trait"):
            continue
        tr = str(ib["trait"]).split("::")[-1].split("<")[0].strip()
        if tr and tr not in _GENERIC_SIBLING_TRAITS:
            t_custom.add(tr)
    f_pub: set[str] = set()
    for it in getattr(pf, "items", ()) or ():
        if it.get("is_test") or it.get("kind") != "fn":
            continue
        if not str(it.get("vis") or "").startswith("pub"):
            continue
        fname = str(it.get("name") or "").removeprefix("r#")
        if fname and fname not in _BOILERPLATE_PUB_FNS:
            f_pub.add(fname)
    p = Path(rel)
    m_parent = p.parent.as_posix() if p.parent.name not in ("src", ".", "") else ""
    m_root = p.parent.parent.as_posix() if p.parent.parent.name not in ("src", ".", "") else ""
    return t_custom, f_pub, m_parent, m_root


def detect_isomorphic_siblings(
    graph: Any,
    seed_files: set[str] | list[str] | tuple[str, ...],
    *,
    chain_symbols: set[str] | list[str] | tuple[str, ...] = (),
    issue_text: str = "",
    min_similarity: float = 0.35,
    max_group: int = 15,
    min_group: int = 2,
) -> list[str]:
    """Find structurally isomorphic same-crate siblings via `(T_custom, F_pub, M_parent)` similarity."""
    if graph is None or not seed_files:
        return []
    if not (hasattr(graph, "iter_parsed_files") or hasattr(graph, "_all_parsed")):
        return []
    norm_seeds = {str(f).replace("\\", "/").lstrip("./") for f in seed_files if f}
    if not norm_seeds:
        return []
    try:
        all_prod = graph.iter_parsed_files(exclude_tests=True) if hasattr(graph, "iter_parsed_files") else graph._all_parsed(exclude_tests=True)
        seed_manifests = {graph.manifest_for_path(f) for f in norm_seeds}
    except Exception:
        return []

    crate_sigs: dict[str, tuple[set[str], set[str], str, str]] = {}
    for pf in all_prod:
        rel = str(getattr(pf, "rel_path", "") or "").replace("\\", "/").lstrip("./")
        if not rel or _is_test_rel_path(rel) or Path(rel).name in ("lib.rs", "mod.rs", "main.rs", "build.rs"):
            continue
        if graph.manifest_for_path(rel) not in seed_manifests:
            continue
        crate_sigs[rel] = _file_isomorphism_signature(pf)

    t_seed_counts: Counter[str] = Counter()
    f_seed_counts: Counter[str] = Counter()
    m_seed: set[str] = set()
    m_root_seed: set[str] = set()
    root_dir = Path(getattr(graph, "root", "")) if getattr(graph, "root", None) else None
    for sf in norm_seeds:
        sig = crate_sigs.get(sf)
        if not sig:
            continue
        t_set, f_set, m_parent, m_root = sig
        for tr in t_set:
            t_seed_counts[tr] += 1
        for fn in f_set:
            f_seed_counts[fn] += 1
        if m_parent:
            m_seed.add(m_parent)
        if m_root and (root_dir is None or (root_dir / m_root / "mod.rs").is_file()):
            m_root_seed.add(m_root)

    chain_syms = set(chain_symbols or ())
    t_seed = {
        tr for tr, cnt in t_seed_counts.items()
        if tr in chain_syms
        or re.search(rf"\b{re.escape(tr)}s?\b", issue_text or "", re.I)
        or (len(norm_seeds) >= 2 and cnt >= 2)
        or (len(t_seed_counts) == 1)
    }
    f_seed = {
        fn for fn, cnt in f_seed_counts.items()
        if fn in chain_syms or (len(norm_seeds) >= 2 and cnt >= 2) or (not t_seed and len(f_seed_counts) <= 6)
    }
    if not t_seed and not f_seed:
        return []

    matched: list[str] = []
    fn_only_hits: list[str] = []
    for rel, (t_cand, f_cand, m_parent, m_root) in sorted(crate_sigs.items()):
        t_inter = t_cand & t_seed
        f_inter = f_cand & f_seed
        if not t_inter and not f_inter:
            continue
        w_t = 0.55 if (t_seed or t_cand) else 0.0
        w_f = 0.35 if (f_seed or f_cand) else 0.0
        w_m = 0.10 if (m_seed or m_root_seed) else 0.0
        j_t = (len(t_inter) / len(t_cand | t_seed)) if w_t else 0.0
        j_f = (len(f_inter) / len(f_cand | f_seed)) if w_f else 0.0
        s_m = 1.0 if (m_parent and m_parent in m_seed) else (0.5 if (m_root and m_root in m_root_seed) else 0.0)
        total_w = w_t + w_f + w_m
        sim = ((w_t * j_t) + (w_f * j_f) + (w_m * s_m)) / total_w if total_w > 0 else 0.0
        if sim < min_similarity:
            continue
        if t_inter:
            matched.append(rel)
        elif f_inter:
            fn_only_hits.append(rel)

    sibling_set = set(matched)
    if len(fn_only_hits) >= 3:
        sibling_set.update(fn_only_hits)
    sibling_group = sorted(sibling_set)
    if len(sibling_group) < min_group or len(sibling_group) > max_group:
        return []
    return [p for p in sibling_group if p not in norm_seeds] + [p for p in sibling_group if p in norm_seeds]
