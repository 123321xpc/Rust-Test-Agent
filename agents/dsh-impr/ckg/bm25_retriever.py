"""Structure-preserving BM25 + RRF item retrieval over parsed Rust CKG items."""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from typing import Any

_loader = sys.modules["_dsh_impr_loader"]
_config_mod = _loader.load_locate_module("config.py")
_parser_mod = _loader.load_locate_module("ckg/ast_parser.py")

_CFG = _config_mod.DEFAULT_CONFIG.ckg
_CODE_TERM_STOPWORDS = _parser_mod._CODE_TERM_STOPWORDS
_split_code_terms = _parser_mod._split_code_terms


def retrieve_relevant_items(
    graph: Any,
    query: str,
    *,
    top_k: int = 8,
    exclude_tests: bool = True,
    max_chars_per_item: int = 900,
    preferred_crates: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """CatCoder-style structure-preserving BM25 + structural-type RRF retrieval over repo items."""
    q_terms = _split_code_terms(query)
    if not q_terms:
        return []
    q_term_set = set(q_terms)
    q_idents = {
        tok.removeprefix("r#")
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query or "")
        if len(tok) >= 3 and tok.lower() not in _CODE_TERM_STOPWORDS
    }
    q_code_spans = "\n".join(re.findall(r"```[\s\S]*?```|`[^`\n]+`", query or ""))
    q_strong_idents = {
        tok.removeprefix("r#")
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", q_code_spans)
        if len(tok) >= 3 and tok.lower() not in _CODE_TERM_STOPWORDS
    }
    for path_expr in re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+", query or ""):
        for seg in path_expr.split("::"):
            seg = seg.removeprefix("r#")
            if len(seg) >= 3 and seg.lower() not in _CODE_TERM_STOPWORDS:
                q_strong_idents.add(seg)
    for tok in q_idents:
        if "_" in tok or (any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok)):
            q_strong_idents.add(tok)

    all_files = graph._all_parsed(exclude_tests=exclude_tests)
    file_lines_cache: dict[str, list[str]] = {}

    def _get_lines(rel_path: str) -> list[str]:
        if rel_path not in file_lines_cache:
            try:
                file_lines_cache[rel_path] = (graph.root / rel_path).read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                file_lines_cache[rel_path] = []
        return file_lines_cache[rel_path]

    docs: list[dict[str, Any]] = []
    for pf in all_files:
        for it in pf.items:
            if exclude_tests and it.get("is_test"):
                continue
            if it.get("kind") not in ("fn", "struct", "enum", "trait", "type", "macro"):
                continue
            rel = it["path"]
            s_ln = max(1, int(it.get("line") or 1))
            e_ln = min(int(it.get("end_line") or s_ln), s_ln + 35)
            lines = _get_lines(rel)
            body_text = "\n".join(lines[s_ln - 1 : min(len(lines), e_ln)])[:max_chars_per_item]
            body_tokens = _split_code_terms(body_text)
            struct_blob = " ".join([
                str(it.get("name") or ""),
                str(it.get("context") or ""),
                str(it.get("enclosing") or ""),
                str(it.get("path") or ""),
                " ".join(str(x) for x in (it.get("callees") or ())[:12]),
                " ".join(str(x) for x in (it.get("type_refs") or ())[:12]),
                " ".join(str(x) for x in (it.get("fields") or ())[:10]),
                " ".join(str(x) for x in (it.get("variants") or ())[:10]),
            ])
            struct_tokens = _split_code_terms(struct_blob)
            if not body_tokens and not struct_tokens:
                continue
            docs.append({
                "item": it,
                "body_tf": Counter(body_tokens),
                "body_len": len(body_tokens),
                "struct_tf": Counter(struct_tokens),
                "struct_len": len(struct_tokens),
            })

    if not docs:
        return []

    def _bm25_ranks(tf_key: str, len_key: str, k1: float, b: float) -> tuple[dict[int, int], dict[int, float], dict[int, bool]]:
        n_docs = len(docs)
        avg_len = sum(d[len_key] for d in docs) / max(1, n_docs)
        df: Counter[str] = Counter()
        for d in docs:
            for term in q_term_set:
                if d[tf_key].get(term, 0) > 0:
                    df[term] += 1
        scored: list[tuple[float, int]] = []
        raw_scores: dict[int, float] = {}
        exact_hits: dict[int, bool] = {}
        for idx_d, d in enumerate(docs):
            dl = d[len_key]
            if dl <= 0:
                continue
            score = 0.0
            tf_map = d[tf_key]
            for term in q_term_set:
                tf = tf_map.get(term, 0)
                if tf <= 0:
                    continue
                idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
                denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_len)))
                score += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))
            if tf_key == "struct_tf":
                it = d["item"]
                iname = it.get("name")
                if iname in q_strong_idents:
                    score += _CFG.struct_strong_type_boost if it.get("kind") in ("struct", "enum", "trait") else _CFG.struct_strong_other_boost
                    exact_hits[idx_d] = True
                elif iname in q_idents:
                    score += _CFG.struct_ident_boost
                elif set(it.get("type_refs") or ()) & q_idents:
                    score += _CFG.struct_ident_boost
            if score > 0.0:
                raw_scores[idx_d] = score
                scored.append((-score, idx_d))
        scored.sort()
        return {idx_d: rank + 1 for rank, (_neg, idx_d) in enumerate(scored)}, raw_scores, exact_hits

    body_ranks, body_raw, _ = _bm25_ranks("body_tf", "body_len", k1=_CFG.body_bm25_k1, b=_CFG.body_bm25_b)
    struct_ranks, struct_raw, exact_name_hits = _bm25_ranks("struct_tf", "struct_len", k1=_CFG.struct_bm25_k1, b=_CFG.struct_bm25_b)
    pref_crates = {str(c) for c in (preferred_crates or ()) if c}
    fused: list[tuple[float, float, int]] = []
    for idx_d in set(body_ranks.keys()) | set(struct_ranks.keys()):
        rrf = 0.0
        if idx_d in body_ranks:
            rrf += _CFG.rrf_body_weight / (body_ranks[idx_d] + _CFG.rrf_k)
        if idx_d in struct_ranks:
            rrf += _CFG.rrf_struct_weight / (struct_ranks[idx_d] + _CFG.rrf_k)
        if pref_crates and graph.crate_for_path(docs[idx_d]["item"]["path"]) in pref_crates:
            rrf *= _CFG.preferred_crate_boost
        raw_comb = _CFG.rrf_body_weight * body_raw.get(idx_d, 0.0) + _CFG.rrf_struct_weight * struct_raw.get(idx_d, 0.0)
        fused.append((-rrf, raw_comb, idx_d))
    fused.sort()

    second_raw = fused[1][1] if len(fused) > 1 else 0.0
    results: list[dict[str, Any]] = []
    for rank_i, (neg_rrf, raw_comb, idx_d) in enumerate(fused[:top_k]):
        it = docs[idx_d]["item"]
        ref_raw = second_raw if rank_i == 0 else fused[0][1]
        results.append({
            "path": it["path"],
            "line": it["line"],
            "end_line": it.get("end_line", it["line"]),
            "kind": it["kind"],
            "name": it["name"],
            "vis": it.get("vis", ""),
            "enclosing": it.get("enclosing"),
            "context": it.get("context", ""),
            "type_refs": list(it.get("type_refs") or ())[:8],
            "rrf_score": round(-neg_rrf, 6),
            "raw_body_score": round(body_raw.get(idx_d, 0.0), 4),
            "raw_struct_score": round(struct_raw.get(idx_d, 0.0), 4),
            "exact_name_match": bool(exact_name_hits.get(idx_d, False)),
            "top_margin": round(raw_comb / max(ref_raw, 1e-6), 4) if ref_raw > 0 else (99.0 if raw_comb > 0 else 0.0),
        })
    return results
