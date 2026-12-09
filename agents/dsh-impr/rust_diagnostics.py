"""Run Cargo and classify, compact, snippet-attach, and enrich rustc diagnostics."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from langchain_core.tools import tool

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location("_dsh_impr_loader", Path(__file__).with_name("_loader.py"))
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_config_mod = _loader.load_locate_module("config.py")
_regex_mod = _loader.load_locate_module("regex_catalog.py")
_sem_diag_mod = _loader.load_locate_module("ckg/semantic_diagnostics.py")

_CFG = _config_mod.DEFAULT_CONFIG
_ERR_CFG = _CFG.errors
_DIAG_CFG = _CFG.diag_slicer

# Error codes take precedence over wording, which can change across compiler versions.
_CODES = {k: set(v) for k, v in _ERR_CFG.category_codes.items()}
_REMEDIATION_HINTS = dict(_ERR_CFG.remediation_hints)
_CODE_HINTS = dict(_ERR_CFG.code_hints)
_CASCADE_ERROR_CODES = _ERR_CFG.cascade_error_codes

_SHARED_DIAG_MASK_CACHE: dict[Path, dict] = {}
_SPAN_KEYS = (
    "file_name", "line_start", "line_end", "column_start", "column_end",
    "is_primary", "label", "suggested_replacement", "suggestion_applicability",
)
_CHILD_SPAN_KEYS = (
    "file_name", "line_start", "line_end", "column_start", "column_end",
    "label", "suggested_replacement", "suggestion_applicability",
)
_CKG_LOOKUP_CODES = frozenset({"E0425", "E0412", "E0405", "E0432", "E0433", "E0599"})
_IDENT_VALID_RE = re.compile(r"^[A-Za-z_]\w*$")
_E0599_RE = re.compile(
    r"(?:no method|no function or associated item) named `([^`]+)` found for (?:type|struct|enum|trait|reference|union) `([^`]+)`"
)
_E0308_RE = re.compile(r"expected (?:struct |enum |type )?`([^`]+)`, found (?:struct |enum |type )?`([^`]+)`")
_UNRESOLVED_PATTERNS: dict[str, tuple[re.Pattern[str], bool]] = {
    "E0425": (re.compile(r"cannot find (?:value|function|macro) `([^`]+)` in this scope"), False),
    "E0412": (re.compile(r"cannot find type `([^`]+)` in this scope"), False),
    "E0405": (re.compile(r"cannot find trait `([^`]+)` in this scope"), False),
    "E0432": (re.compile(r"unresolved import `([^`]+)`"), True),
    "E0433": (re.compile(r"failed to resolve: use of undeclared (?:crate or module|type) `([^`]+)`"), False),
}


def classify_diagnostic(message):
    """Return a category for a rustc diagnostic; leave unrelated errors as other."""
    code = (message.get("code") or {}).get("code")
    for category, codes in _CODES.items():
        if code in codes:
            return category
    text = message.get("message", "").lower()
    if "lifetime" in text or "does not live long enough" in text:
        return "lifetime"
    if "trait bound" in text or "trait is not implemented" in text:
        return "trait_bound"
    if "mismatched types" in text or "type mismatch" in text:
        return "type_mismatch"
    if "borrow" in text and ("more than once" in text or "also borrowed" in text or "already borrowed" in text):
        return "borrow_conflict"
    if "moved value" in text or "value moved" in text or "move out of" in text:
        return "ownership_move"
    return "other"


def get_remediation_hint(category: str, code: str | None, message: str | None) -> str | None:
    if code in _CODE_HINTS:
        return _CODE_HINTS[code]
    return _REMEDIATION_HINTS.get(category)


def _compact_expansion(exp, depth: int = 0):
    max_depth = int(getattr(_DIAG_CFG, "macro_expansion_max_depth", 4))
    if not isinstance(exp, dict) or depth >= max_depth:
        return None
    out = {}
    m_name = exp.get("macro_decl_name")
    if m_name:
        out["macro_decl_name"] = m_name
    cs = exp.get("span")
    if isinstance(cs, dict):
        out["span"] = _compact_span(cs, _CHILD_SPAN_KEYS, include_expansion=True, exp_depth=depth + 1)
    ds = exp.get("def_site_span")
    if isinstance(ds, dict):
        c_ds = _compact_span(ds, _CHILD_SPAN_KEYS, include_expansion=False)
        if c_ds:
            out["def_site_span"] = c_ds
    return out or None


def _compact_span(span, keys, *, include_expansion: bool = True, exp_depth: int = 0):
    out = {}
    for k in keys:
        val = span.get(k)
        if val is None or (k == "is_primary" and not val) or (k == "label" and val == ""):
            continue
        out[k] = val
    if include_expansion and isinstance(span.get("expansion"), dict):
        comp_exp = _compact_expansion(span["expansion"], depth=exp_depth)
        if comp_exp:
            out["expansion"] = comp_exp
    return out


def _is_redundant_child(child_msg: str) -> bool:
    low = (child_msg or "").lower()
    return (
        "for more information about this error, try `rustc --explain" in low
        or "some errors have detailed explanations:" in low
    )


def _simplify(message):
    spans = [_compact_span(span, _SPAN_KEYS) for span in message.get("spans", [])]
    category = classify_diagnostic(message)
    code = (message.get("code") or {}).get("code")
    level = message.get("level")
    hint = get_remediation_hint(category, code, message.get("message")) if level == "error" else None

    suggested_fix = None
    machine_applicable_fix = None
    for span in message.get("spans", []):
        rep = span.get("suggested_replacement")
        if rep is not None and rep != "":
            if span.get("is_primary") and suggested_fix is None:
                suggested_fix = rep
            if span.get("suggestion_applicability") == "MachineApplicable" and machine_applicable_fix is None:
                machine_applicable_fix = {
                    "file": span.get("file_name"),
                    "line_start": span.get("line_start"),
                    "line_end": span.get("line_end"),
                    "replacement": rep,
                }
    if suggested_fix is None or machine_applicable_fix is None:
        for child in message.get("children", []):
            for span in child.get("spans", []):
                rep = span.get("suggested_replacement")
                if rep is not None and rep != "":
                    if suggested_fix is None:
                        suggested_fix = rep
                    if span.get("suggestion_applicability") == "MachineApplicable" and machine_applicable_fix is None:
                        machine_applicable_fix = {
                            "file": span.get("file_name"),
                            "line_start": span.get("line_start"),
                            "line_end": span.get("line_end"),
                            "replacement": rep,
                        }

    children = []
    for child in message.get("children", []):
        c_msg = child.get("message") or ""
        if _is_redundant_child(c_msg) and not child.get("spans"):
            continue
        c_spans = [_compact_span(s, _CHILD_SPAN_KEYS) for s in child.get("spans", [])]
        c_entry = {"level": child.get("level"), "message": child.get("message")}
        if c_spans:
            c_entry["spans"] = c_spans
        children.append(c_entry)

    payload = {
        "category": category,
        "level": level,
        "code": code,
        "message": message.get("message"),
        "spans": spans,
        "children": children,
    }
    if hint:
        payload["remediation_hint"] = hint
    if suggested_fix:
        payload["suggested_fix"] = suggested_fix
    if machine_applicable_fix:
        payload["machine_applicable_fix"] = machine_applicable_fix
    return payload


def _is_summary_diagnostic(diag):
    if diag.get("code") or diag.get("spans"):
        return False
    text = (diag.get("message") or "").lower()
    return any(phrase in text for phrase in ("aborting due to", "warning emitted", "warnings emitted", "previous error"))


def compact_diagnostics(
    diagnostics,
    max_warnings: int = _DIAG_CFG.max_warnings,
    max_errors: int = _DIAG_CFG.max_errors,
):
    """Prioritize error diagnostics, deduplicate exact copies, cluster cascading errors,
    and cap repetitive warnings to save context."""
    non_summary = [d for d in diagnostics if not _is_summary_diagnostic(d)]
    items = non_summary if non_summary else list(diagnostics)
    has_errors = any(d.get("level") == "error" for d in items)
    if has_errors:
        items = [d for d in items if d.get("level") == "error"] + [d for d in items if d.get("level") != "error"]
    warning_budget = min(max_warnings, _DIAG_CFG.warning_budget_with_errors) if has_errors else max_warnings
    error_count = 0
    warning_count = 0
    kept = []
    omitted = 0

    seen_exact = set()
    cluster_counts = {}
    cluster_first = {}
    seen_hints = set()

    for diag in items:
        level = diag.get("level")
        code = diag.get("code")
        msg_text = diag.get("message") or ""
        spans = diag.get("spans") or []
        first_span = spans[0] if spans else {}
        file_name = first_span.get("file_name") or ""
        line_start = first_span.get("line_start")
        col_start = first_span.get("column_start")

        exact_key = (level, code, msg_text, file_name, line_start, col_start)
        if exact_key in seen_exact:
            omitted += 1
            continue
        seen_exact.add(exact_key)

        if level == "error":
            cluster_key = (code, msg_text) if (code or msg_text) else None
            if cluster_key is not None:
                cur_count = cluster_counts.get(cluster_key, 0)
                if cur_count >= _DIAG_CFG.cluster_min_count:
                    rep = cluster_first.get(cluster_key)
                    if rep is not None and file_name and line_start:
                        loc = f"{file_name}:{line_start}"
                        also_at = rep.setdefault("also_at", [])
                        if len(also_at) < _DIAG_CFG.cluster_also_at_cap and loc not in also_at:
                            also_at.append(loc)
                    omitted += 1
                    cluster_counts[cluster_key] = cur_count + 1
                    continue
                cluster_counts[cluster_key] = cur_count + 1

            if error_count < max_errors:
                entry = dict(diag)
                hint_key = (entry.get("category"), entry.get("code"))
                if hint_key in seen_hints:
                    entry.pop("remediation_hint", None)
                elif entry.get("remediation_hint"):
                    seen_hints.add(hint_key)
                kept.append(entry)
                error_count += 1
                if cluster_key is not None and cluster_key not in cluster_first:
                    cluster_first[cluster_key] = entry
            else:
                omitted += 1
        else:
            if warning_count < warning_budget:
                kept.append(dict(diag))
                warning_count += 1
            else:
                omitted += 1
    return kept, omitted


def clean_cargo_stderr(stderr: str, max_chars: int = _DIAG_CFG.clean_stderr_max_chars) -> str:
    """Strip repetitive Cargo compilation progress lines while preserving actual errors/warnings."""
    if not stderr:
        return ""
    lines = stderr.splitlines()
    filtered = [line for line in lines if not _regex_mod.CARGO_PROGRESS_LINE_RE.match(line)]
    cleaned = "\n".join(filtered).strip()
    if not cleaned:
        cleaned = "\n".join(lines[-6:]).strip()
    return cleaned[-max_chars:]


class SourceSpanReader:
    """Shared path resolver and line cache for repository diagnostic spans."""

    def __init__(self, root: Path | None, manifest_dir: Path | None = None):
        self.root_path = Path(root).resolve() if root else None
        self.manifest_dir = Path(manifest_dir).resolve() if manifest_dir is not None else None
        self._file_cache: dict[Path, list[str] | None] = {}

    def resolve_span_file(self, fname: str, *, skip_git: bool = False) -> Path | None:
        if self.root_path is None or not fname or fname.startswith("<"):
            return None
        p = Path(fname)
        candidates = [p.resolve()] if p.is_absolute() else [(self.root_path / p).resolve()]
        if not p.is_absolute() and self.manifest_dir is not None:
            candidates.append((self.manifest_dir / p).resolve())
        for candidate in candidates:
            try:
                if candidate.is_file() and candidate.is_relative_to(self.root_path):
                    if skip_git and any(part.lower() == ".git" for part in candidate.relative_to(self.root_path).parts):
                        continue
                    return candidate
            except OSError:
                continue
        return None

    def get_file_lines(self, file_path: Path) -> list[str] | None:
        if file_path not in self._file_cache:
            try:
                self._file_cache[file_path] = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                self._file_cache[file_path] = None
        return self._file_cache[file_path]


def attach_diagnostic_snippets(
    diagnostics,
    root,
    manifest_dir=None,
    context_lines: int = _DIAG_CFG.snippet_context_lines,
    max_total_chars: int = _DIAG_CFG.snippet_max_total_chars,
):
    """Inline source code snippets around primary and child spans for error diagnostics."""
    reader = SourceSpanReader(root, manifest_dir)
    total_chars = 0

    for diag in diagnostics:
        if diag.get("level") != "error" or total_chars >= max_total_chars:
            continue

        seen_windows = set()
        spans_to_enrich = []
        primary = [s for s in diag.get("spans", []) if s.get("is_primary")]
        secondary = [s for s in diag.get("spans", []) if not s.get("is_primary")]
        spans_to_enrich.extend(primary + secondary)
        child_added = 0
        for child in diag.get("children", []):
            for cs in child.get("spans", []):
                if cs.get("file_name") and cs.get("line_start"):
                    spans_to_enrich.append(cs)
                    child_added += 1
                    break
            if child_added >= 2:
                break

        for span in spans_to_enrich:
            if total_chars >= max_total_chars or "snippet" in span:
                continue
            fname = span.get("file_name")
            l_start = span.get("line_start")
            l_end = span.get("line_end") or l_start
            if not fname or not isinstance(l_start, int) or l_start < 1:
                continue
            target_file = reader.resolve_span_file(fname, skip_git=True)
            if target_file is None:
                continue
            lines = reader.get_file_lines(target_file)
            if not lines or l_start > len(lines):
                continue
            total_lines = len(lines)
            w_start = max(1, l_start - context_lines)
            w_end = min(total_lines, l_end + context_lines)
            if w_end - w_start >= _DIAG_CFG.snippet_max_window_span:
                w_end = min(total_lines, w_start + _DIAG_CFG.snippet_max_window_span - 1)

            win_key = (target_file, w_start, w_end)
            if win_key in seen_windows:
                continue
            seen_windows.add(win_key)

            snippet_lines = []
            max_line_chars = _DIAG_CFG.snippet_line_max_chars
            for ln in range(w_start, w_end + 1):
                marker = ">" if (l_start <= ln <= l_end) else " "
                text = lines[ln - 1]
                if len(text) > max_line_chars:
                    text = text[: max_line_chars - 3] + "..."
                snippet_lines.append(f"{marker} {ln:4d}: {text}")

            snippet = "\n".join(snippet_lines)
            if snippet:
                span["snippet"] = snippet
                total_chars += len(snippet)


class _EnrichmentContext:
    def __init__(
        self,
        *,
        root: Path,
        symbols_module: Any,
        ckg: Any,
        manifest_dir: Path | None,
        mask_cache: dict,
        deadline: float | None,
    ):
        self.root = root
        self.symbols_module = symbols_module
        self.ckg = ckg
        self.manifest_dir = manifest_dir
        self.mask_cache = mask_cache
        self.deadline = deadline
        self.enriched_count = 0
        self.seen_queries: set[tuple[str, ...]] = set()
        self.seen_type_ctx: set[str] = set()

    def append_type_context(
        self, raw_types: list[str], q_terms: list[str], target_info: list[str], *, max_types: int = 1, max_methods: int = 8,
    ) -> None:
        if self.ckg is None or not hasattr(self.ckg, "extract_type_context"):
            return
        candidates: list[str] = []
        for rt in raw_types:
            s = (rt or "").strip()
            while "<" in s and ">" in s:
                updated = re.sub(r"<[^<>]*>", "", s)
                if updated == s:
                    break
                s = updated
            s = re.sub(r"^\s*(?:&(?:\s*'[A-Za-z_]\w*)?(?:\s*mut)?|\*(?:const|mut)|dyn\s+|impl\s+)+", "", s)
            leaf = s.split("::")[-1].strip().strip("()[] ").removeprefix("r#")
            if leaf and _IDENT_VALID_RE.match(leaf) and leaf not in self.seen_type_ctx:
                candidates.append(leaf)
        if not candidates:
            return
        try:
            tc = self.ckg.extract_type_context(
                candidates,
                query_terms=q_terms,
                exclude_tests=True,
                max_types=max_types,
                max_methods_per_type=max_methods,
                max_chars=_DIAG_CFG.lookup_type_ctx_max_chars,
                allow_1hop_neighbors=False,
            )
        except Exception:
            return
        if tc and tc.get("text"):
            for t in tc.get("types") or ():
                if t.get("name"):
                    self.seen_type_ctx.add(t["name"])
            target_info.append(f"[Auto-Lookup Type Context:\n{tc['text']}]")


def _enrich_e0599(ctx: _EnrichmentContext, diag: dict, msg: str, lookup_info: list[str]) -> tuple[str | None, bool]:
    m = _E0599_RE.search(msg)
    if not m:
        return None, False
    fn_name, ty_name = m.group(1).strip(), m.group(2).strip()
    qkey = ("E0599", fn_name, ty_name)
    if qkey in ctx.seen_queries:
        return None, True
    ctx.seen_queries.add(qkey)
    ctx.enriched_count += 1
    matches = ctx.symbols_module.lookup_symbol_details(
        ctx.root, name=fn_name, kind="fn", exact=True, max_results=3,
        mask_cache=ctx.mask_cache, priority_dir=ctx.manifest_dir, deadline=ctx.deadline, ckg=ctx.ckg,
    )
    if matches:
        top = matches[0]
        enclosing = top.get("enclosing")
        vis = top.get("vis", "private")
        loc = f"{top['path']}:{top['line']}"
        if enclosing:
            lookup_info.append(
                f"[Auto-Lookup: Method '{fn_name}' is defined in '{enclosing}' at {loc} (vis: {vis}). "
                f"Ensure the enclosing trait/type is imported or check receiver type.]"
            )
        else:
            lookup_info.append(
                f"[Auto-Lookup: Function/method '{fn_name}' is defined at {loc} (vis: {vis}). "
                f"Check if receiver type '{ty_name}' matches the definition.]"
            )
    ctx.append_type_context([ty_name], [fn_name], lookup_info, max_types=1, max_methods=8)
    return fn_name, False


def _enrich_struct_fields(ctx: _EnrichmentContext, diag: dict, msg: str, lookup_info: list[str]) -> tuple[str | None, bool]:
    if ctx.ckg is None:
        return None, False
    code = diag.get("code")
    ty_name = ""
    q_fields: list[str] = []
    if code == "E0609":
        m = re.search(r"no field `([^`]+)` on type `([^`]+)`", msg)
        if m:
            q_fields, ty_name = [m.group(1).strip()], m.group(2).strip()
    elif code == "E0560":
        m = re.search(r"struct `([^`]+)` has no field named `([^`]+)`", msg)
        if m:
            ty_name, q_fields = m.group(1).strip(), [m.group(2).strip()]
    else:
        m = re.search(r"missing fields? (.+?) in initializer of `([^`]+)`", msg)
        if m:
            q_fields = re.findall(r"`([^`]+)`", m.group(1))
            ty_name = m.group(2).strip()
    if ty_name:
        if (code, ty_name) in ctx.seen_queries:
            return None, True
        ctx.seen_queries.add((code, ty_name))
        ctx.enriched_count += 1
        ctx.append_type_context([ty_name], q_fields, lookup_info, max_types=1, max_methods=6)
    return None, False


def _enrich_e0308(ctx: _EnrichmentContext, diag: dict, msg: str, lookup_info: list[str]) -> tuple[str | None, bool]:
    if ctx.ckg is None:
        return None, False
    text_blobs = [msg]
    for sp in diag.get("spans") or ():
        if sp.get("label"):
            text_blobs.append(str(sp["label"]))
    for ch in diag.get("children") or ():
        if ch.get("message"):
            text_blobs.append(str(ch["message"]))
    m = _E0308_RE.search("\n".join(text_blobs))
    if m:
        exp_ty, found_ty = m.group(1).strip(), m.group(2).strip()
        if ("E0308", exp_ty, found_ty) not in ctx.seen_queries:
            ctx.seen_queries.add(("E0308", exp_ty, found_ty))
            ctx.enriched_count += 1
            ctx.append_type_context(
                [exp_ty, found_ty],
                ["new", "from", "into", "as", "to"],
                lookup_info,
                max_types=2,
                max_methods=5,
            )
    return None, False


def _enrich_unresolved_symbol(ctx: _EnrichmentContext, diag: dict, msg: str, lookup_info: list[str]) -> tuple[str | None, bool]:
    code = str(diag.get("code") or "")
    pat, split_path = _UNRESOLVED_PATTERNS[code]
    m = pat.search(msg)
    sym = None
    if m:
        sym = m.group(1).strip().split("::")[-1].strip("{}") if split_path else m.group(1).strip()
    if sym and _IDENT_VALID_RE.match(sym):
        if (code, sym) in ctx.seen_queries:
            return sym, True
        ctx.seen_queries.add((code, sym))
        ctx.enriched_count += 1
        matches = ctx.symbols_module.lookup_symbol_details(
            ctx.root, name=sym, exact=True, max_results=3,
            mask_cache=ctx.mask_cache, priority_dir=ctx.manifest_dir, deadline=ctx.deadline, ckg=ctx.ckg,
        )
        if matches:
            top = matches[0]
            vis = top.get("vis", "private")
            kind = top.get("kind", "item")
            loc = f"{top['path']}:{top['line']}"
            vis_hint = (
                " Note: pub(crate) items cannot be accessed from external tests/ (use an in-module test or re-export)."
                if vis == "pub(crate)" else ""
            )
            lookup_info.append(f"[Auto-Lookup: '{sym}' ({kind}) is defined at {loc} (vis: {vis}).{vis_hint}]")
        reexports = ctx.symbols_module.find_reexports(
            ctx.root, symbol_name=sym, max_results=1,
            mask_cache=ctx.mask_cache, priority_dir=ctx.manifest_dir, deadline=ctx.deadline, ckg=ctx.ckg,
        )
        if reexports:
            r_top = reexports[0]
            lookup_info.append(
                f"[Auto-Lookup: '{sym}' is re-exported at {r_top['path']}:{r_top['line']} ('{r_top['reexport']}').]"
            )
    return sym, False


def _enrich_e0277(ctx: _EnrichmentContext, diag: dict, msg: str, lookup_info: list[str]) -> tuple[str | None, bool]:
    m = re.search(r"the trait bound `([^:]+): ([^`]+)` is not satisfied", msg)
    if m:
        ty_name, trait_name = m.group(1).strip(), m.group(2).strip()
        base_trait = trait_name.split("<")[0].split("::")[-1].strip()
        if _IDENT_VALID_RE.match(base_trait):
            if ("E0277", base_trait) in ctx.seen_queries:
                return None, True
            ctx.seen_queries.add(("E0277", base_trait))
            ctx.enriched_count += 1
            impls = ctx.symbols_module.find_trait_implementations(
                ctx.root, trait_name=base_trait, max_results=2,
                mask_cache=ctx.mask_cache, priority_dir=ctx.manifest_dir, deadline=ctx.deadline, ckg=ctx.ckg,
            )
            if impls:
                top = impls[0]
                lookup_info.append(
                    f"[Auto-Lookup: Trait '{base_trait}' has existing implementation at {top['path']}:{top['line']} ('{top['header']}'). "
                    f"Check if '{ty_name}' needs implementing '{base_trait}' or deriving it.]"
                )
    return None, False


DiagnosticEnricher = Callable[[_EnrichmentContext, dict, str, list[str]], tuple[str | None, bool]]

_ENRICHER_REGISTRY: dict[str, DiagnosticEnricher] = {
    "E0599": _enrich_e0599,
    "E0609": _enrich_struct_fields,
    "E0560": _enrich_struct_fields,
    "E0063": _enrich_struct_fields,
    "E0308": _enrich_e0308,
    "E0425": _enrich_unresolved_symbol,
    "E0412": _enrich_unresolved_symbol,
    "E0405": _enrich_unresolved_symbol,
    "E0432": _enrich_unresolved_symbol,
    "E0433": _enrich_unresolved_symbol,
    "E0277": _enrich_e0277,
}


def enrich_diagnostic_symbol_lookup(
    diagnostics: list[dict],
    root: Path,
    symbols_module=None,
    ckg=None,
    manifest_dir: Path | None = None,
    mask_cache: dict | None = None,
    time_budget_sec: float = _DIAG_CFG.lookup_time_budget_sec,
    max_diags: int = _DIAG_CFG.lookup_max_diags,
):
    """Enrich compiler error diagnostics with cached, deadline-bounded symbol lookup and guidance."""
    if not diagnostics or not root:
        return
    if time_budget_sec is not None and time_budget_sec <= 0:
        return
    if symbols_module is None:
        try:
            symbols_module = _loader.load_locate_module("rust_symbols.py")
        except Exception:
            return

    resolved_root = Path(root).resolve()
    if mask_cache is None:
        mask_cache = _SHARED_DIAG_MASK_CACHE.setdefault(resolved_root, {})
    deadline = time.monotonic() + time_budget_sec if time_budget_sec and time_budget_sec > 0 else None
    ctx = _EnrichmentContext(
        root=root,
        symbols_module=symbols_module,
        ckg=ckg,
        manifest_dir=manifest_dir,
        mask_cache=mask_cache,
        deadline=deadline,
    )

    reader = SourceSpanReader(root, manifest_dir)
    semantic_on = bool(ckg is None or getattr(ckg, "semantic_enabled", True))
    for diag in diagnostics:
        if diag.get("level") != "error":
            continue
        if ctx.enriched_count >= max_diags:
            break
        if deadline is not None and time.monotonic() >= deadline:
            break
        code = diag.get("code")
        msg = diag.get("message") or ""
        lookup_info: list[str] = []
        target_sym: str | None = None

        enricher = _ENRICHER_REGISTRY.get(code)
        if enricher is not None:
            target_sym, should_skip = enricher(ctx, diag, msg, lookup_info)
            if should_skip:
                continue

        if ckg is not None and code in _CKG_LOOKUP_CODES and (deadline is None or time.monotonic() < deadline):
            if target_sym and _IDENT_VALID_RE.match(target_sym):
                try:
                    nb = ckg.query_neighborhood(target_sym, exclude_tests=True)
                    pub_paths = []
                    for d_item in nb.get("definitions", [])[:2]:
                        for pp in d_item.get("public_paths", []):
                            if pp not in pub_paths:
                                pub_paths.append(pp)
                    if pub_paths:
                        use_hint = (
                            f"[Auto-Lookup CKG: Public import path(s) for '{target_sym}': "
                            + ", ".join(f"use {p};" for p in pub_paths[:3]) + "]"
                        )
                        if use_hint not in lookup_info:
                            lookup_info.append(use_hint)
                except Exception:
                    pass

        if semantic_on:
            witness = _sem_diag_mod.build_ownership_lifetime_witness(diag, reader, ckg=ckg)
            if witness:
                diag["causal_witness"] = witness
                lookup_info.append(witness)
            bridge = _sem_diag_mod.build_macro_expansion_bridge(diag, reader, ckg=ckg)
            if bridge:
                diag["macro_bridge"] = bridge
                lookup_info.append(bridge)

        if lookup_info:
            full_lookup = "\n".join(lookup_info)
            diag["auto_lookup"] = full_lookup
            existing_hint = diag.get("remediation_hint")
            diag["remediation_hint"] = f"{existing_hint}\n{full_lookup}" if existing_hint else full_lookup


def attach_snippets_and_lookup(diagnostics, root, manifest_dir=None, ckg=None, mask_cache=None):
    """Inline source snippets and run automated symbol/CKG lookup for compiler error diagnostics."""
    attach_diagnostic_snippets(diagnostics, root, manifest_dir=manifest_dir)
    if any(d.get("level") == "error" for d in diagnostics):
        enrich_diagnostic_symbol_lookup(
            diagnostics, Path(root), ckg=ckg, manifest_dir=manifest_dir, mask_cache=mask_cache,
        )


def build_cross_file_cascade(
    kept_diagnostics,
    all_diagnostics=None,
    root=None,
    manifest_dir=None,
    max_groups: int = _DIAG_CFG.cascade_max_groups,
):
    """Aggregate cross-file cascading compiler errors and attach compact snippets for unexpanded sites."""
    source_diags = all_diagnostics if all_diagnostics is not None else kept_diagnostics
    if not source_diags:
        return []

    snipped_locs = set()
    for diag in kept_diagnostics or ():
        for sp in diag.get("spans") or ():
            if sp.get("snippet") and sp.get("file_name") and sp.get("line_start"):
                snipped_locs.add((sp["file_name"], int(sp["line_start"])))

    by_code: dict[str, list[tuple[str, int, str]]] = {}
    for diag in source_diags:
        if diag.get("level") != "error":
            continue
        code = diag.get("code")
        if code not in _CASCADE_ERROR_CODES:
            continue
        spans = diag.get("spans") or ()
        primary = next((s for s in spans if s.get("is_primary") and s.get("file_name") and s.get("line_start")), None)
        if primary is None:
            primary = next((s for s in spans if s.get("file_name") and s.get("line_start")), None)
        if primary is None:
            continue
        fname = str(primary["file_name"])
        if fname.startswith("<"):
            continue
        by_code.setdefault(code, []).append((fname, int(primary["line_start"]), str(diag.get("message") or "")))

    reader = SourceSpanReader(root, manifest_dir)

    def _read_mini_window(fname: str, line_no: int) -> str:
        target = reader.resolve_span_file(fname)
        if target is None:
            return ""
        lines = reader.get_file_lines(target)
        if not lines or line_no < 1 or line_no > len(lines):
            return ""
        w_start = max(1, line_no - 1)
        w_end = min(len(lines), line_no + 1)
        return "\n".join(
            f"{'>' if ln == line_no else ' '} {ln:4d}: {lines[ln - 1][:160]}"
            for ln in range(w_start, w_end + 1)
        )

    cascades = []
    snippet_chars = 0
    for code, entries in by_code.items():
        unique_sites: list[tuple[str, int, str]] = []
        seen_site: set[tuple[str, int]] = set()
        for fname, line_no, msg in entries:
            if (fname, line_no) not in seen_site:
                seen_site.add((fname, line_no))
                unique_sites.append((fname, line_no, msg))
        distinct_files = sorted({fn for fn, _ln, _m in unique_sites})
        if len(distinct_files) < 2:
            continue
        entry: dict = {
            "code": code,
            "summary": unique_sites[0][2][:140],
            "files": distinct_files[:8],
            "sites": [f"{fn}:{ln}" for fn, ln, _m in unique_sites[:10]],
            "hint": "Update affected cross-file sites together via edit_file(edits=[{'path': ..., 'old_text': ..., 'new_text': ...}, ...]).",
        }
        missing_snippets = {}
        for fname, line_no, _msg in unique_sites[:10]:
            if len(missing_snippets) >= _DIAG_CFG.cascade_max_snippets or snippet_chars >= _DIAG_CFG.cascade_snippet_chars_cap:
                break
            if (fname, line_no) in snipped_locs:
                continue
            win = _read_mini_window(fname, line_no)
            if win:
                missing_snippets[f"{fname}:{line_no}"] = win
                snippet_chars += len(win)
        if missing_snippets:
            entry["site_snippets"] = missing_snippets
        cascades.append(entry)
        if len(cascades) >= max_groups:
            break
    return cascades


def make_cargo_check_tool(
    root, resolve_path, env=None, on_result=None, ckg=None, mask_cache=None, is_untouched_test_only=None,
    enable_diag_enrichment=True,
):
    """Build a Cargo check tool for the agent's isolated working copy."""
    timeout_sec = _DIAG_CFG.cargo_check_timeout_sec

    @tool
    def cargo_check(
        manifest_path: str = "Cargo.toml",
        package: str = "",
        features: list[str] | None = None,
        all_features: bool = False,
        no_default_features: bool = False,
        target: str = "",
        tests: bool = False,
        all_targets: bool = False,
    ) -> str:
        """Run `cargo check` and classify compiler diagnostics; optional `package`, `features`, `target`, `tests`, or `all_targets`."""
        try:
            if tests and all_targets:
                return "Error: tests and all_targets cannot both be selected."
            if features is not None and any(not feature.strip() or feature.startswith("-") for feature in features):
                return "Error: features must contain non-empty feature names."
            manifest = resolve_path(manifest_path)
            if not manifest.is_file() or manifest.name != "Cargo.toml":
                return "Error: manifest_path must point to a Cargo.toml file in the working copy."
            command = ["cargo", "check", "--message-format=json", "--manifest-path", str(manifest)]
            if (root / "Cargo.lock").is_file() or (manifest.parent / "Cargo.lock").is_file():
                command.append("--locked")
            if package:
                command.append(f"--package={package}")
            if features:
                command.append("--features=" + ",".join(features))
            implicit_all_features = (
                not features
                and not all_features
                and not no_default_features
                and _CFG.env.all_features_enabled()
            )
            if all_features or implicit_all_features:
                command.append("--all-features")
            if no_default_features:
                command.append("--no-default-features")
            if target:
                command.append(f"--target={target}")
            if tests:
                command.append("--tests")
            if all_targets:
                command.append("--all-targets")

            def _run_and_parse(cmd):
                res = subprocess.run(
                    cmd, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=timeout_sec, env=env,
                )
                diags = []
                for line in res.stdout.splitlines():
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get("reason") == "compiler-message" and isinstance(item.get("message"), dict):
                        diags.append(_simplify(item["message"]))
                return res, diags

            result, diagnostics = _run_and_parse(command)
            if implicit_all_features and result.returncode != 0 and any(
                d.get("level") == "error" and d.get("code") == "E0554" for d in diagnostics
            ):
                fallback_cmd = [c for c in command if c != "--all-features"]
                result, diagnostics = _run_and_parse(fallback_cmd)
                command = fallback_cmd
            if ckg is not None and getattr(ckg, "semantic_enabled", True) and hasattr(ckg, "ingest_compiler_diagnostics"):
                ckg.ingest_compiler_diagnostics(diagnostics, root=root, manifest_dir=manifest.parent)
            kept, omitted = compact_diagnostics(diagnostics)
            diag_enrichment = enable_diag_enrichment() if callable(enable_diag_enrichment) else bool(enable_diag_enrichment)
            if diag_enrichment:
                attach_snippets_and_lookup(kept, root, manifest_dir=manifest.parent, ckg=ckg, mask_cache=mask_cache)
                cascades = build_cross_file_cascade(kept, all_diagnostics=diagnostics, root=root, manifest_dir=manifest.parent)
            else:
                cascades = []

            has_errors = any(d.get("level") == "error" for d in kept)
            if result.returncode == 0:
                cargo_output = clean_cargo_stderr(result.stderr, max_chars=1000)
            elif has_errors:
                cargo_output = clean_cargo_stderr(result.stderr, max_chars=2000)
            else:
                cargo_output = result.stderr[-8000:]

            prod_ok = False
            if (
                result.returncode != 0
                and (tests or all_targets)
                and kept
                and callable(is_untouched_test_only)
                and is_untouched_test_only(diagnostics)
            ):
                prod_cmd = [c for c in command if c not in ("--tests", "--all-targets")]
                prod_res = subprocess.run(
                    prod_cmd, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=timeout_sec, env=env,
                )
                prod_ok = prod_res.returncode == 0

            compat_status = (
                "breaking_contract_isolated" if prod_ok
                else ("test_regression" if result.returncode else "full_pass")
            )
            payload = {
                "exit_code": result.returncode,
                "diagnostics": kept,
                "cargo_output": cargo_output,
                "compatibility_status": compat_status,
            }
            if prod_ok:
                payload["production_compile_ok"] = True
                payload["untouched_test_only_errors"] = True
                proof_obj = getattr(getattr(is_untouched_test_only, "__self__", None), "_last_isolation_proof", None)
                if isinstance(proof_obj, dict) and proof_obj:
                    payload["isolation_proof"] = dict(proof_obj)
                payload["untouched_test_guidance"] = (
                    "Production targets compiled cleanly (exit_code=0); remaining errors occur only inside untouched "
                    "pre-existing #[cfg(test)]/test fixtures and satisfy contract-scoped isolation. "
                    "Do NOT roll back valid production edits or edit pre-existing tests; verify via cargo_check(tests=False) or edit_file(..., check=True)."
                )
            if cascades:
                payload["cross_file_cascade"] = cascades
            if omitted:
                payload["diagnostics_omitted"] = omitted
            if on_result:
                strategy_warning = on_result(result.returncode, kept)
                if strategy_warning:
                    payload["strategy_warning"] = strategy_warning
            return json.dumps(payload, ensure_ascii=False)
        except subprocess.TimeoutExpired:
            return f"Error: cargo check timed out after {timeout_sec} seconds."
        except (OSError, ValueError) as exc:
            return f"Error running cargo check: {exc}"

    return cargo_check
