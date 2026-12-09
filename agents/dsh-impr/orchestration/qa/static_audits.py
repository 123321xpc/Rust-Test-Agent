"""Deterministic static patch audits, sibling/macro/field checks, and smoke gates."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any


def _load_locate_module(rel_path: str) -> Any:
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[2] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)


_common = _load_locate_module("orchestration/common.py")
_contracts = _load_locate_module("orchestration/contracts_and_routing.py")
_tools_helpers = _load_locate_module("tools.py")
_syntax_hygiene = _load_locate_module("patching/syntax_hygiene.py")
_sandbox_mod = _load_locate_module("patching/state/sandbox.py")

_TRIVIAL_BACKTICKS = _common._TRIVIAL_BACKTICKS
_is_non_prod_path = _common.is_non_prod_path
_inline_test_line_ranges = _tools_helpers.inline_test_line_ranges
_touched_line_hits_inline_tests = _tools_helpers.touched_line_hits_inline_tests
_is_env_dependency_blocker = _tools_helpers.is_env_dependency_blocker
_find_unmodified_sibling_patterns = _tools_helpers.find_unmodified_sibling_patterns
_contract_allows_untouched_inline_test_break = _syntax_hygiene._contract_allows_untouched_inline_test_break

_normalize_api_symbol = _common.normalize_api_symbol
_patch_file_changes = _common.patch_file_changes
_patch_hunks = _common.patch_hunks
_is_documentation_path = _common.is_documentation_path
_is_preexisting_test_path = _common.is_preexisting_test_path
_rust_line_is_non_substantive = _common.rust_line_is_non_substantive
_call_extract_selected = _common.call_extract_selected


def _relaxed_source_patch(state: Any, selected: list[Path] | None = None) -> str:
    """Return the current source diff even when optional verification gates failed."""
    selected = selected or _call_extract_selected(state)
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


def _issue_allows_test_or_doc_changes(issue_contract: dict[str, Any] | None) -> tuple[bool, bool]:
    signals = (issue_contract or {}).get("signals") or {}
    return bool(signals.get("mentions_test_change")), bool(signals.get("mentions_documentation"))


def _check_missing_contract_apis(
    issue_contract: dict[str, Any],
    patch_text: str,
    state: Any,
    repair_plan: dict[str, Any] | None = None,
) -> list[str]:
    """Check if requested new APIs are missing or lack public visibility/crate exports."""
    base_candidates: list[str] = []
    strict_pub_candidates: set[str] = set()
    for cand in issue_contract.get("new_api_candidates") or []:
        tok = _normalize_api_symbol(cand)
        if tok and tok.lower() not in _TRIVIAL_BACKTICKS and tok not in base_candidates:
            base_candidates.append(tok)
            strict_pub_candidates.add(tok)
    for chk in (repair_plan or {}).get("api_checklist") or []:
        tok = _normalize_api_symbol(chk)
        if tok:
            leaf = tok.split("::")[-1]
            if leaf.lower() not in _TRIVIAL_BACKTICKS and tok not in base_candidates:
                base_candidates.append(tok)
    if not patch_text:
        return []
    signals = issue_contract.get("signals") or {}
    candidates = list(base_candidates)
    if signals.get("mentions_new_api"):
        for req in issue_contract.get("requested_symbols") or ():
            parts = [p for p in str(req).split("::") if p]
            if len(parts) == 2 and parts[0][:1].isupper() and parts[1] in base_candidates and req not in candidates:
                candidates.append(req)
                strict_pub_candidates.add(req)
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
            if sym not in strict_pub_candidates:
                continue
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
        if priv_decl and not has_pub_decl and not in_trait_impl and sym in strict_pub_candidates:
            missing.append(f"{sym} (private/unexported)")
    return missing


def _detect_same_file_sibling_patterns(state: Any, selected: list[Path]) -> list[dict[str, Any]]:
    """Detect untouched lines in modified .rs files matching non-trivial replaced statements."""
    if not selected or not hasattr(state, "originals"):
        return []
    root = state.root.resolve()
    hits: list[dict[str, Any]] = []
    for rel in selected:
        rel_str = rel.as_posix()
        if not rel_str.endswith(".rs") or _is_non_prod_path(rel_str):
            continue
        orig_raw = state.originals.get(rel)
        fpath = root / rel
        if not orig_raw or orig_raw[0] is None or not fpath.is_file():
            continue
        orig_text = orig_raw[0].decode("utf-8", errors="replace")
        cur_text = fpath.read_text(encoding="utf-8", errors="replace")
        hits.extend(_find_unmodified_sibling_patterns(orig_text, cur_text, rel_str, max_items=3))
    return hits[:6]


def _find_macro_rules_spans(src_lines: list[str]) -> list[tuple[int, int, str]]:
    """Return 1-based (start_line, end_line, name) spans for macro_rules! definitions."""
    spans: list[tuple[int, int, str]] = []
    i = 0
    n = len(src_lines)
    while i < n:
        m = re.match(r"^\s*macro_rules!\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", src_lines[i])
        if not m:
            i += 1
            continue
        name = m.group(1)
        start_ln = i + 1
        depth = 0
        opened = False
        open_ch = close_ch = ""
        j = i
        while j < n:
            cleaned = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])\'|//.*', "", src_lines[j])
            for ch in cleaned:
                if not opened:
                    if ch in "{([":
                        opened = True
                        open_ch = ch
                        close_ch = {"{": "}", "(": ")", "[": "]"}[ch]
                        depth = 1
                else:
                    if ch == open_ch:
                        depth += 1
                    elif ch == close_ch:
                        depth -= 1
                        if depth == 0:
                            break
            if opened and depth == 0:
                break
            j += 1
        spans.append((start_ln, min(n, j + 1), name))
        i = max(i + 1, j + 1)
    return spans


def _extract_chunk_edited_lines(chunk: str) -> list[int]:
    """Return approximate 1-based target line numbers touched in a unified diff file chunk."""
    edited: list[int] = []
    cur_ln = 0
    for ln in chunk.splitlines():
        hm = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", ln)
        if hm:
            cur_ln = int(hm.group(1))
            continue
        if not cur_ln or ln.startswith(("---", "+++", "diff ", "index ")):
            continue
        if ln.startswith("+") or ln.startswith("-"):
            edited.append(cur_ln)
        if not ln.startswith("-"):
            cur_ln += 1
    return edited


def _patch_touches_macro_rules(patch_text: str, state: Any) -> bool:
    """Return True when any production Rust hunk modifies or sits inside a macro_rules! definition."""
    if not patch_text or not hasattr(state, "root"):
        return False
    root = Path(state.root).resolve()
    for chunk in re.split(r"(?m)^(?=diff --git )", patch_text):
        m_file = re.search(r"(?m)^\+\+\+ (?:b/)?([^\t\n]+)", chunk)
        if not m_file:
            continue
        path = m_file.group(1).strip()
        if not path.endswith(".rs") or _is_non_prod_path(path):
            continue
        if re.search(r"(?m)^(?:@@[^\n]*\bmacro_rules!|[+-][^\n]*\bmacro_rules!)", chunk):
            return True
        fpath = root / path
        if not fpath.is_file():
            continue
        src_txt = fpath.read_text(encoding="utf-8", errors="replace")
        if "macro_rules!" not in src_txt:
            continue
        spans = _find_macro_rules_spans(src_txt.splitlines())
        edited = _extract_chunk_edited_lines(chunk)
        if any(s_ln <= l <= e_ln for l in edited for s_ln, e_ln, _ in spans):
            return True
    return False


def _diff_adds_public_api(patch_text: str) -> bool:
    """Return True when the production Rust diff introduces new public items or re-exports."""
    if not patch_text:
        return False
    pub_item_re = re.compile(
        r"^\s*pub(?:\s*\([^)]*\))?\s+(?:async\s+|unsafe\s+|const\s+|extern\s+(?:\"[^\"]+\"\s+)?)?"
        r"(?:fn|struct|enum|trait|type|const|static|mod)\s+(?:r#)?([A-Za-z_]\w*)\b"
    )
    pub_use_re = re.compile(r"^\s*pub(?:\s*\([^)]*\))?\s+use\s+")
    for path, data in _patch_file_changes(patch_text).items():
        if not path.endswith(".rs") or _is_non_prod_path(path):
            continue
        removed_names = {m.group(1) for ln in (data.get("removed") or ()) if (m := pub_item_re.match(ln))}
        added_names = {m.group(1) for ln in (data.get("added") or ()) if (m := pub_item_re.match(ln))}
        if added_names - removed_names:
            return True
        removed_uses = {ln.strip() for ln in (data.get("removed") or ()) if pub_use_re.match(ln)}
        added_uses = {ln.strip() for ln in (data.get("added") or ()) if pub_use_re.match(ln)}
        if added_uses - removed_uses:
            return True
    return False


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


def _detect_non_substantive_patch(
    patch_text: str,
    selected: list[Path] | None = None,
    issue_contract: dict[str, Any] | None = None,
    state: Any = None,
) -> list[str]:
    """Reject docs-only, comment-only Rust, or unreferenced new scratch-artifact diffs."""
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
    unreferenced_scratch: list[str] = []
    issue_text = str(getattr(state, "_issue_text", "") or "") if state is not None else ""
    for path, data in changes.items():
        if _is_documentation_path(path):
            documentation.append(path)
            continue
        if state is not None and _sandbox_mod.is_unreferenced_new_artifact(
            state, Path(path), issue_contract=issue_contract, issue_text=issue_text,
        ):
            unreferenced_scratch.append(path)
            continue
        if path.lower().endswith(".rs"):
            rust_paths.append(path)
            changed_lines = list(data.get("added") or []) + list(data.get("removed") or [])
            if data.get("binary") or any(not _rust_line_is_non_substantive(line) for line in changed_lines):
                rust_substantive.append(path)
        else:
            other_substantive.append(path)
    if rust_substantive or other_substantive:
        return []
    if unreferenced_scratch:
        return ["Unreferenced new scratch artifact(s) only: " + ", ".join(unreferenced_scratch[:6])]
    if rust_paths:
        return ["Rust changes contain only comments/blank lines: " + ", ".join(rust_paths[:6])]
    if documentation:
        return ["Documentation-only changes: " + ", ".join(documentation[:6])]
    return ["No substantive production-code changes detected"]


def _documentation_only_patch(state: Any, issue_contract: dict[str, Any]) -> bool:
    if not (issue_contract.get("signals") or {}).get("requests_documentation_change"):
        return False
    selected = _call_extract_selected(state)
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


def _detect_preexisting_test_conflicts(
    patch_text: str,
    state: Any,
    issue_contract: dict[str, Any] | None = None,
) -> list[str]:
    """Find edits to pre-existing test/snapshot fixtures that break production/test isolation."""
    allows_tests, _ = _issue_allows_test_or_doc_changes(issue_contract)
    if allows_tests or not patch_text:
        return []
    findings: list[str] = []
    changes = _patch_file_changes(patch_text)
    originals = getattr(state, "originals", {})
    for path, _data in changes.items():
        if _is_preexisting_test_path(path):
            findings.append(f"{path}: existing test/snapshot file modified")
    for path, _start, _count, has_added, has_removed, touched in _patch_hunks(patch_text):
        if not path.lower().endswith(".rs") or _is_non_prod_path(path) or _is_preexisting_test_path(path):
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
    if declared in {"environment", "code", "untouched_inline_test", "snapshot_diff"}:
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
        cmd_hint = str(item.get("command_hint") or "").strip()
        if cmd_hint:
            message += f" [cmd: {cmd_hint}]"
        compile_failure = bool(item.get("compile_errors")) or bool(re.search(
            r"error\[E\d+\]|could not compile", str(item.get("details") or ""), re.IGNORECASE
        ))
        if status == "failed" and classification == "code" and (
            baseline == "passed" or (baseline == "failed" and new_failures)
        ):
            prefix = "New compilation failure: " if compile_failure else "New existing-test regression: "
            blocking.append(prefix + message)
        elif status == "failed" and classification == "snapshot_diff":
            warnings.append("Smoke snapshot diff (non-blocking; requires Verifier review): " + message)
        else:
            warnings.append("Smoke check: " + message)
    return {"blocking": blocking, "warnings": warnings}


def _activity_inspected_paths(activity: dict[str, Any] | None) -> set[str]:
    if not activity:
        return set()
    raw = list(activity.get("files_read") or []) + list(activity.get("files_inspected") or [])
    return {_common.normalize_rel_path(p) for p in raw if p}


def _inline_test_line_status(state: Any, text: str) -> tuple[bool, bool, bool]:
    """Return (has_inline_test_hit, has_non_inline_hit, has_dedicated_test_path)."""
    if state is None or not getattr(state, "root", None):
        return False, False, False
    originals = getattr(state, "originals", None) or {}
    root = Path(state.root).resolve()
    has_inline = False
    has_non_inline = False
    has_dedicated = False
    for raw_path, raw_line in re.findall(r"([A-Za-z0-9_./-]+\.rs):(\d+)", text or ""):
        norm = _common.normalize_rel_path(raw_path)
        if _is_preexisting_test_path(norm):
            has_dedicated = True
        rel = Path(norm)
        orig = originals.get(rel)
        src_text = ""
        if orig and orig[0] is not None:
            src_text = orig[0].decode("utf-8", errors="replace")
        elif (root / rel).is_file():
            try:
                src_text = (root / rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                src_text = ""
        if not src_text:
            continue
        ranges = _inline_test_line_ranges(src_text)
        ln = int(raw_line)
        if any(s <= ln <= e for s, e in ranges):
            has_inline = True
        else:
            has_non_inline = True
    return has_inline, has_non_inline, has_dedicated


def _cites_inline_test_line(state: Any, text: str) -> bool:
    return _inline_test_line_status(state, text)[0]


def _is_untouched_inline_assertion_failure(
    state: Any,
    item: dict[str, Any],
    raw_detail: str = "",
) -> bool:
    """Return True when a smoke test fails only at assertion lines inside untouched inline #[cfg(test)]."""
    if state is None or not getattr(state, "root", None):
        return False
    detail = str(raw_detail or item.get("details") or item.get("failure_details") or "")
    if bool(item.get("compile_errors")) or bool(re.search(
        r"error\[E\d+\]|could not compile", detail, re.IGNORECASE
    )):
        return False
    target_str = str(item.get("target") or item.get("test_target") or "").lower()
    cmd_hint = str(item.get("command_hint") or "").lower()
    if target_str.startswith("test:") or "--test " in cmd_hint:
        return False
    has_inline, has_non_inline, has_dedicated = _inline_test_line_status(state, detail)
    return has_inline and not has_non_inline and not has_dedicated


def _submission_gate_report(
    state: Any,
    issue_contract: dict[str, Any] | None,
    patch_text: str,
    selected: list[Path],
    smoke_results: list[dict[str, Any]] | None = None,
) -> dict[str, list[str]]:
    findings = _detect_non_substantive_patch(patch_text, selected, issue_contract, state=state)
    findings.extend(_detect_preexisting_test_conflicts(patch_text, state, issue_contract))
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


def _find_untested_integration_targets(
    state: Any,
    selected: list[Path],
    *,
    smoke_results: list[dict[str, Any]] | None = None,
) -> list[str]:
    root = state.root.resolve()
    executed = getattr(state, "_executed_test_targets", []) or []
    ran_targets: set[tuple[Any, Any]] = set()
    for x in executed:
        mf_x = x.get("manifest")
        tgt_x = str(x.get("target") or "")
        ran_targets.add((mf_x, tgt_x))
        if tgt_x.startswith("test:") and len(tgt_x) > 5:
            ran_targets.add((mf_x, tgt_x[5:]))
    smoke_items = (
        smoke_results
        if smoke_results is not None
        else ((getattr(state, "_existing_test_smoke_cache", None) or (None, []))[1] or [])
    )
    for item in smoke_items:
        if not isinstance(item, dict) or item.get("status") not in ("passed", "failed"):
            continue
        tgt_s = str(item.get("target") or "")
        if tgt_s.startswith("test:") and len(tgt_s) > 5:
            ran_targets.add((item.get("manifest"), tgt_s[5:]))
    untested: list[str] = []
    seen_manifests = _common.find_cargo_manifests_for_paths(root, selected)
    for mf in sorted(seen_manifests):
        rel_mf = mf.relative_to(root).as_posix() if mf.is_relative_to(root) else mf.as_posix()
        if (rel_mf, "tests") in ran_targets or (rel_mf, "default") in ran_targets:
            continue
        tests_dir = mf.parent / "tests"
        if not tests_dir.is_dir():
            continue
        for tf in sorted(tests_dir.glob("*.rs")):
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
        if not tf.is_file():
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
