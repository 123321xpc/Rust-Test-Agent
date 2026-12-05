"""Deterministic QA gate checks, patch hygiene audits, contract verification, and fallback cleaning."""

from __future__ import annotations

import difflib
import json
import re
import shutil
from pathlib import Path
from typing import Any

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
_call_hook = _hooks.call_hook
_contracts = _load_locate_module("orchestration/contracts_and_routing.py")
_TRIVIAL_BACKTICKS = _contracts._TRIVIAL_BACKTICKS
_find_paired_sibling_files = _contracts._find_paired_sibling_files
_is_non_prod_path = _contracts._is_non_prod_path
_tools_helpers = _load_locate_module("tools.py")
_inline_test_line_ranges = _tools_helpers.inline_test_line_ranges
_touched_line_hits_inline_tests = _tools_helpers.touched_line_hits_inline_tests
_is_env_dependency_blocker = _tools_helpers.is_env_dependency_blocker
_find_unmodified_sibling_patterns = _tools_helpers.find_unmodified_sibling_patterns
_syntax_hygiene = _load_locate_module("patching/syntax_hygiene.py")
_contract_allows_untouched_inline_test_break = _syntax_hygiene._contract_allows_untouched_inline_test_break
_resolve_in_module_test_target = _syntax_hygiene._resolve_in_module_test_target


def _call_extract_selected(state: Any) -> list[Path]:
    return _call_hook("_extract_selected_source_paths", _extract_selected_source_paths, state)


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


def _normalize_api_symbol(raw: Any) -> str:
    """Normalize API/signature text (e.g. `pub fn Sender::len(&self) -> usize`) to `Sender::len`."""
    txt = str(raw or "").strip().strip("`").strip()
    if not txt:
        return ""
    head = re.sub(r"\s*->.*$", "", txt).strip()
    head = re.sub(r"\([^()]*\)\s*$", "", head).strip()
    head = re.sub(r"\(.*$", "", head).strip()
    head = re.sub(r"::<[^>]*>|<[^>]*>", "", head).strip()
    head = re.sub(
        r"^(?:(?:pub(?:\([^)]*\))?)\s+)?(?:(?:async|unsafe|const|default|extern(?:\s+\"[^\"]*\")?)\s+)*(?:fn|struct|enum|trait|type|const|static|macro)\s+",
        "",
        head,
    ).strip()
    if "/" in head and " " not in head:
        head = head.rsplit("/", 1)[-1].strip()
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*$", head):
        return head
    return ""


def _check_missing_contract_apis(
    issue_contract: dict[str, Any],
    patch_text: str,
    state: Any,
    repair_plan: dict[str, Any] | None = None,
) -> list[str]:
    """Check if requested new APIs are missing or lack public visibility/crate exports."""
    base_candidates: list[str] = []
    for cand in issue_contract.get("new_api_candidates") or []:
        tok = _normalize_api_symbol(cand)
        if tok and tok.lower() not in _TRIVIAL_BACKTICKS and tok not in base_candidates:
            base_candidates.append(tok)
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
    # Rust clippy::len_without_is_empty invariant: adding `pub fn len(` requires `is_empty` on the same type.
    if (
        re.search(r"(?m)\bpub(?:\s*\([^)]*\))?\s+fn\s+len\s*\(", non_comment_added)
        and not re.search(r"(?m)\bpub(?:\s*\([^)]*\))?\s+fn\s+is_empty\s*\(", non_comment_added)
    ):
        root_dir = getattr(state, "root", None)
        checked_file = False
        for path, data in _patch_file_changes(patch_text).items():
            if not path.endswith(".rs") or _is_non_prod_path(path):
                continue
            added_txt = "\n".join(ln for ln in (data.get("added") or []) if not ln.lstrip().startswith("//"))
            if not re.search(r"(?m)\bpub(?:\s*\([^)]*\))?\s+fn\s+len\s*\(", added_txt):
                continue
            if root_dir is not None and (Path(root_dir) / path).is_file():
                checked_file = True
                src_txt = (Path(root_dir) / path).read_text(encoding="utf-8", errors="replace")
                for lm in re.finditer(r"(?m)\bpub(?:\s*\([^)]*\))?\s+fn\s+len\s*\(", src_txt):
                    prefix = src_txt[:lm.start()]
                    impls = list(re.finditer(r"(?m)^\s*impl(?:<[^>]*>)?\s+([A-Z][A-Za-z0-9_]*)\b[^{;]*\{", prefix))
                    if not impls:
                        continue
                    impl_type = impls[-1].group(1)
                    # Check all inherent impl blocks for impl_type in this file for fn is_empty(
                    has_is_empty = False
                    for im in re.finditer(rf"(?m)^\s*impl(?:<[^>]*>)?\s+{re.escape(impl_type)}\b[^{{;]*\{{", src_txt):
                        block_tail = src_txt[im.end():]
                        next_impl = re.search(r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:impl|struct|enum|trait|mod|fn)\b", block_tail)
                        body_txt = block_tail[:next_impl.start()] if next_impl else block_tail
                        if re.search(r"(?m)\bfn\s+is_empty\s*\(", body_txt):
                            has_is_empty = True
                            break
                    if not has_is_empty:
                        tag = f"{impl_type}::is_empty (companion to pub fn len)"
                        if tag not in missing:
                            missing.append(tag)
        if not checked_file:
            missing.append("is_empty (companion to pub fn len)")
    return missing


def _detect_wrapper_workarounds(patch_text: str) -> list[str]:
    """Flag newly added *With*/*Wrapper/*Adapter structs wrapping an unextended existing struct."""
    if not patch_text:
        return []
    changes = _patch_file_changes(patch_text)
    findings: list[str] = []
    _non_wrapped = frozenset({
        "String", "Path", "PathBuf", "Vec", "Option", "Result", "Box", "Arc", "Rc",
        "Cow", "OsString", "OsStr", "HashMap", "BTreeMap", "HashSet", "BTreeSet",
    })
    for path, data in changes.items():
        if not path.endswith(".rs") or _is_non_prod_path(path):
            continue
        added = "\n".join(data.get("added") or [])
        if not added:
            continue
        for m in re.finditer(
            r"(?ms)^[ \t]*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Z][A-Za-z0-9_]*(?:With[A-Z][A-Za-z0-9_]*|Wrapper|Adapter))\b[^{;]*\{(.*?)\}",
            added,
        ):
            w_name = m.group(1)
            body = m.group(2)
            field_types = re.findall(r":\s*(?:&(?:'[a-z_]+\s+)?(?:mut\s+)?)?([A-Z][A-Za-z0-9_]*)\b", body)
            prefix = re.split(r"(?:With[A-Z]|Wrapper|Adapter)", w_name, maxsplit=1)[0]
            wrapped = next(
                (t for t in field_types if t not in _non_wrapped and t != w_name and (t == prefix or prefix.startswith(t))),
                None,
            )
            if not wrapped:
                continue
            # Check if `struct <wrapped>` itself had any field added in the patch
            extended_in_place = bool(re.search(
                rf"(?ms)struct\s+{re.escape(wrapped)}\b.*?\{{[^\}}]*\+",
                patch_text,
            ))
            if not extended_in_place:
                findings.append(
                    f"{path}: added `{w_name}` wrapping `{wrapped}` instead of extending `{wrapped}` in-place"
                )
    return findings[:4]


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
        if rel in getattr(state, "in_module_regressions", {}):
            cur_text = _tools_helpers._strip_in_module_tests(cur_text)
        hits.extend(_find_unmodified_sibling_patterns(orig_text, cur_text, rel_str, max_items=3))
    return hits[:6]


def _detect_same_dir_sibling_patterns(state: Any, selected: list[Path]) -> list[dict[str, Any]]:
    """Scan untouched sibling .rs files in the same module directory for matching removed diagnostic literals."""
    if not selected or not hasattr(state, "originals") or not hasattr(state, "root"):
        return []
    root = Path(state.root).resolve()
    selected_set = {p.as_posix() for p in selected}
    findings: list[dict[str, Any]] = []
    seen_hits: set[tuple[str, int, str]] = set()
    for rel in selected:
        rel_str = rel.as_posix()
        if not rel_str.endswith(".rs") or _is_non_prod_path(rel_str):
            continue
        orig_raw = state.originals.get(rel)
        cur_path = root / rel
        if not orig_raw or orig_raw[0] is None or not cur_path.is_file():
            continue
        orig_text = orig_raw[0].decode("utf-8", errors="replace")
        cur_text = cur_path.read_text(encoding="utf-8", errors="replace")
        if rel in getattr(state, "in_module_regressions", {}):
            cur_text = _tools_helpers._strip_in_module_tests(cur_text)
        orig_lines = orig_text.splitlines()
        cur_lines = cur_text.splitlines()
        orig_test_ranges = _inline_test_line_ranges(orig_text)
        removed_phrases: list[str] = []
        wrapped_phrases: set[str] = set()
        added_blobs: list[str] = []
        matcher = difflib.SequenceMatcher(None, orig_lines, cur_lines, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            added_blobs.extend(cur_lines[j].lower() for j in range(j1, j2))
            if tag == "insert":
                ins_blob = "\n".join(cur_lines[j1:j2])
                if re.search(r"\b(?:if|else|match|return|Ok)\b", ins_blob):
                    win_lo = max(0, i1 - 2)
                    win_hi = min(len(orig_lines), i1 + 6)
                    if any("Err(" in orig_lines[k] for k in range(win_lo, win_hi)):
                        for idx in range(win_lo, win_hi):
                            if any(s <= idx + 1 <= e for s, e in orig_test_ranges):
                                continue
                            line = orig_lines[idx]
                            if line.lstrip().startswith("//"):
                                continue
                            for lit in re.findall(r'"([^"\\\n]{8,90})"', line):
                                seg = re.split(r"\s*[:\-(,]\s*", lit, maxsplit=1)[0].strip().lower()
                                phrase = seg if len(seg) >= 8 else lit.strip().lower()
                                if len(re.findall(r"[a-z]{2,}", phrase)) >= 2:
                                    if phrase not in removed_phrases:
                                        removed_phrases.append(phrase)
                                    wrapped_phrases.add(phrase)
                continue
            if tag not in ("replace", "delete"):
                continue
            is_cond_wrap = (
                tag == "replace"
                and (j2 - j1) > (i2 - i1)
                and bool(re.search(r"\b(?:match|if)\b", "\n".join(cur_lines[j1:j2])))
            )
            for idx in range(i1, i2):
                if any(s <= idx + 1 <= e for s, e in orig_test_ranges):
                    continue
                line = orig_lines[idx]
                if line.lstrip().startswith("//"):
                    continue
                for lit in re.findall(r'"([^"\\\n]{8,90})"', line):
                    seg = re.split(r"\s*[:\-(,]\s*", lit, maxsplit=1)[0].strip().lower()
                    phrase = seg if len(seg) >= 8 else lit.strip().lower()
                    if len(re.findall(r"[a-z]{2,}", phrase)) >= 2:
                        if phrase not in removed_phrases:
                            removed_phrases.append(phrase)
                        if is_cond_wrap:
                            wrapped_phrases.add(phrase)
        added_joined = "\n".join(added_blobs)
        phrases = [ph for ph in removed_phrases if ph not in added_joined or ph in wrapped_phrases][:4]
        if not phrases:
            continue
        sib_cands = list(cur_path.parent.glob("*.rs"))
        mod_parent = cur_path.parent.parent
        if mod_parent != root.parent and mod_parent.name not in ("src", "") and (mod_parent / "mod.rs").is_file():
            sib_cands.extend(mod_parent.glob("*.rs"))
            sib_cands.extend(mod_parent.glob("*/*.rs"))
        sib_files = sorted(dict.fromkeys(sib_cands))[:16]
        for sib in sib_files:
            if sib == cur_path or not sib.is_file():
                continue
            try:
                sib_rel = sib.resolve().relative_to(root).as_posix()
            except ValueError:
                continue
            if sib_rel in selected_set or _is_non_prod_path(sib_rel):
                continue
            try:
                sib_text = sib.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            sib_test_ranges = _inline_test_line_ranges(sib_text)
            for ln_no, raw_ln in enumerate(sib_text.splitlines(), 1):
                if any(s <= ln_no <= e for s, e in sib_test_ranges):
                    continue
                stripped = raw_ln.strip()
                if not stripped or stripped.startswith("//") or '"' not in stripped:
                    continue
                low_ln = stripped.lower()
                for ph in phrases:
                    if ph in low_ln:
                        key = (sib_rel, ln_no, ph)
                        if key not in seen_hits:
                            seen_hits.add(key)
                            findings.append({
                                "edited": rel_str,
                                "sibling": sib_rel,
                                "line": ln_no,
                                "pattern": ph,
                            })
                            if len(findings) >= 4:
                                return findings
    return findings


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


def _detect_untouched_paired_methods(patch_text: str, state: Any) -> list[str]:
    """Flag modified endian/paired methods or macro arms (e.g. `get_int`/`get_int_le`, `be`/`le`) when sibling is untouched."""
    if not patch_text or not hasattr(state, "root"):
        return []
    root = Path(state.root).resolve()
    findings: list[str] = []
    file_chunks = re.split(r"(?m)^(?=diff --git )", patch_text)
    for chunk in file_chunks:
        m_file = re.search(r"(?m)^\+\+\+ (?:b/)?([^\t\n]+)", chunk)
        if not m_file:
            continue
        path = m_file.group(1).strip()
        if not path.endswith(".rs") or _is_non_prod_path(path):
            continue
        fpath = root / path
        if not fpath.is_file():
            continue
        src_txt = fpath.read_text(encoding="utf-8", errors="replace")
        src_lines = src_txt.splitlines()
        changed_blob = "\n".join(
            ln[1:] for ln in chunk.splitlines()
            if (ln.startswith("+") or ln.startswith("-")) and not ln.startswith(("+++", "---"))
        )
        edited_fns = set(re.findall(r"\bfn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", changed_blob))
        cur_ln = 0
        edited_lns: list[int] = []
        for ln in chunk.splitlines():
            hm = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$", ln)
            if hm:
                cur_ln = int(hm.group(1))
                for m_fn in re.finditer(r"\bfn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", hm.group(2)):
                    edited_fns.add(m_fn.group(1))
                continue
            if not cur_ln or ln.startswith(("---", "+++", "diff ", "index ")):
                continue
            if ln.startswith("+") or ln.startswith("-"):
                edited_lns.append(cur_ln)
                for idx in range(min(len(src_lines), cur_ln) - 1, max(-1, cur_ln - 25), -1):
                    m_fn = re.search(r"\bfn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", src_lines[idx])
                    if m_fn:
                        edited_fns.add(m_fn.group(1))
                        break
            if not ln.startswith("-"):
                cur_ln += 1
        for fn_name in sorted(edited_fns):
            if fn_name.endswith("_le"):
                partners = [fn_name[:-3], f"{fn_name[:-3]}_be"]
            elif fn_name.endswith("_be"):
                partners = [fn_name[:-3], f"{fn_name[:-3]}_le"]
            else:
                partners = [f"{fn_name}_le", f"{fn_name}_be"]
            for partner in partners:
                if partner and partner not in edited_fns and re.search(rf"(?m)\bfn\s+{re.escape(partner)}\s*\(", src_txt):
                    if not re.search(rf"\b{re.escape(partner)}\s*\(", changed_blob):
                        findings.append(f"{path}: modified `{fn_name}` while paired `{partner}` is untouched")
        if "macro_rules!" in src_txt and edited_lns:
            for s_ln, e_ln, mac_name in _find_macro_rules_spans(src_lines):
                mac_edits = [l for l in edited_lns if s_ln <= l <= e_ln]
                if not mac_edits:
                    continue
                mac_body = "\n".join(src_lines[s_ln - 1 : e_ln])
                has_be = bool(re.search(r"(?:\(\s*be\s*=>|\bfrom_be_bytes\b)", mac_body))
                has_le = bool(re.search(r"(?:\(\s*le\s*=>|\bfrom_le_bytes\b)", mac_body))
                if not (has_be and has_le):
                    continue
                touched_sides: set[str] = set()
                for lno in mac_edits:
                    for idx in range(min(len(src_lines), lno) - 1, s_ln - 2, -1):
                        arm_m = re.search(r"^\s*\(\s*(be|le)\s*=>|\bfrom_(be|le)_bytes\b", src_lines[idx])
                        if arm_m:
                            touched_sides.add(arm_m.group(1) or arm_m.group(2))
                            break
                if len(touched_sides) == 1:
                    touched = next(iter(touched_sides))
                    missing = "le" if touched == "be" else "be"
                    findings.append(f"{path}: modified macro `{mac_name}` (`{touched}` arm) while paired `{missing}` arm is untouched")
        # Flag macro-invocation edits adding a modified variant (e.g. `HashMap` + `LruHashMap`) when a sibling entry has an untouched paired variant in the same file.
        added_blob = "\n".join(
            ln[1:] for ln in chunk.splitlines()
            if ln.startswith("+") and not ln.startswith("+++") and not ln[1:].lstrip().startswith("//")
        )
        if edited_lns and added_blob:
            def _camel_words(ident: str) -> tuple[str, ...]:
                return tuple(re.findall(r"[A-Z][a-z0-9]*", ident))

            def _inserted_words(short_w: tuple[str, ...], long_w: tuple[str, ...]) -> tuple[str, ...] | None:
                if len(short_w) < 2 or not (1 <= len(long_w) - len(short_w) <= 2):
                    return None
                idx = 0
                extra: list[str] = []
                for w in long_w:
                    if idx < len(short_w) and w == short_w[idx]:
                        idx += 1
                    else:
                        extra.append(w)
                return tuple(extra) if idx == len(short_w) and extra else None

            added_pascals = sorted({t for t in re.findall(r"\b[A-Z][A-Za-z0-9_]{3,}\b", added_blob) if len(_camel_words(t)) >= 2})
            src_masked = re.sub(r"//[^\n]*", "", _tools_helpers._strip_in_module_tests(src_txt))
            src_pascals = sorted({t for t in re.findall(r"\b[A-Z][A-Za-z0-9_]{3,}\b", src_masked) if len(_camel_words(t)) >= 2})
            macro_def_spans = _find_macro_rules_spans(src_lines) if "macro_rules!" in src_txt else []
            inv_spans = _syntax_hygiene._extract_brace_spans(
                src_lines, r"^\s*([a-z_][a-z0-9_]*)!\s*[\(\{\[]", header_mode="macro",
            )
            inv_spans = [
                (nm, s_ln, e_ln)
                for nm, s_ln, e_ln in inv_spans
                if not any(ds <= s_ln <= de for ds, de, _ in macro_def_spans)
            ]
            edited_set = set(edited_lns)
            for _inv_nm, inv_s, inv_e in inv_spans:
                if not any(inv_s <= ln <= inv_e for ln in edited_lns):
                    continue
                edited_inv_pascals = {
                    t for ln in edited_lns if inv_s <= ln <= inv_e
                    for t in re.findall(r"\b[A-Z][A-Za-z0-9_]{3,}\b", src_lines[ln - 1])
                    if len(_camel_words(t)) >= 2
                }
                if not edited_inv_pascals:
                    continue
                pairs_with_mods: list[tuple[str, str, tuple[str, ...]]] = []
                for eb in sorted(edited_inv_pascals):
                    ew = _camel_words(eb)
                    for ab in added_pascals:
                        ins = _inserted_words(ew, _camel_words(ab))
                        if ins is not None:
                            pairs_with_mods.append((eb, ab, ins))
                if not pairs_with_mods:
                    continue
                untouched_inv_pascals = sorted({
                    t for ln_i in range(inv_s, inv_e + 1)
                    if ln_i not in edited_set and not src_lines[ln_i - 1].lstrip().startswith("//")
                    for t in re.findall(r"\b[A-Z][A-Za-z0-9_]{3,}\b", src_lines[ln_i - 1])
                    if len(_camel_words(t)) >= 2
                })
                for ob in untouched_inv_pascals:
                    if ob in edited_inv_pascals:
                        continue
                    ow = _camel_words(ob)
                    for eb, ab, ins in pairs_with_mods:
                        if not any(w in ow for w in _camel_words(eb)):
                            continue
                        ob_mod = next(
                            (sp for sp in src_pascals if sp != ob and _inserted_words(ow, _camel_words(sp)) == ins),
                            None,
                        )
                        if ob_mod and not re.search(rf"\b{re.escape(ob_mod)}\b", added_blob):
                            findings.append(
                                f"{path}: modified `{eb}` (paired `{ab}`) while sibling macro entry `{ob}` "
                                f"(paired `{ob_mod}` declared in `{path}`) is untouched"
                            )
                            break
                    if len(findings) >= 4:
                        break
    return findings[:4]


def _detect_diff_conflict_risks(
    patch_text: str,
    issue_contract: dict[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Identify high-conflict hunk bloat and non-minimal diff patterns."""
    if not patch_text:
        return [], []
    risks: list[str] = []
    warnings: list[str] = []
    signals = (issue_contract or {}).get("signals") or {}
    existing_diff_bytes = 0
    for chunk in re.split(r"(?m)(?=^diff --git )", patch_text):
        if not chunk:
            continue
        head_m = re.match(r"^diff --git a/(\S+) b/(\S+)", chunk)
        fname = head_m.group(2) if head_m else ""
        is_new_file = "\nnew file mode " in chunk[:400] or "\n--- /dev/null\n" in chunk[:500]
        if is_new_file or fname.endswith((".json", ".snap", ".lock", ".md", ".mdx", ".astro")):
            continue
        existing_diff_bytes += len(chunk.encode("utf-8", errors="replace"))
    if existing_diff_bytes >= 10000:
        risks.append(f"oversized diff ({existing_diff_bytes} bytes >= 10KB)")

    cur_file = ""
    hunk_added = 0
    hunk_removed = 0
    hunk_removed_uses: list[str] = []
    hunk_added_uses: list[str] = []
    file_hunks = 0
    file_added_top_fn = False
    trailing_ws_count = 0

    def _flush_hunk():
        if not cur_file:
            return
        if hunk_removed >= 20 and hunk_added >= 20:
            tag = f"{cur_file}: large rewrite hunk (-{hunk_removed}/+{hunk_added} lines)"
            if tag not in risks:
                risks.append(tag)
        if (
            len(hunk_removed_uses) == 1
            and "{" not in hunk_removed_uses[0]
            and any("{" in u for u in hunk_added_uses)
        ):
            tag = f"{cur_file}: in-place `use` rewrite (`{hunk_removed_uses[0][:60]}`)"
            if tag not in warnings:
                warnings.append(tag)

    def _flush_file():
        if cur_file.endswith(".rs") and file_hunks >= 4 and file_added_top_fn:
            tag = f"{cur_file}: {file_hunks} scattered hunks with new top-level free fn (inline small helpers inside target method/impl to avoid patch conflicts)"
            if tag not in risks:
                risks.append(tag)

    for line in patch_text.splitlines():
        if line.startswith("+++ "):
            _flush_hunk()
            _flush_file()
            raw = line[4:].split("\t", 1)[0].strip()
            cur_file = raw[2:] if raw.startswith(("a/", "b/")) else raw
            hunk_added = hunk_removed = 0
            hunk_removed_uses, hunk_added_uses = [], []
            file_hunks = 0
            file_added_top_fn = False
            continue
        if line.startswith("@@ "):
            _flush_hunk()
            hunk_added = hunk_removed = 0
            hunk_removed_uses, hunk_added_uses = [], []
            file_hunks += 1
            continue
        if line.startswith("-") and not line.startswith("---"):
            hunk_removed += 1
            s = line[1:].strip()
            if s.startswith("use ") and s.endswith(";"):
                hunk_removed_uses.append(s)
        elif line.startswith("+") and not line.startswith("+++"):
            hunk_added += 1
            raw_body = line[1:]
            s = raw_body.strip()
            if re.match(r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)?fn\s+[A-Za-z_]", raw_body):
                file_added_top_fn = True
            if s.startswith("use ") and s.endswith(";"):
                hunk_added_uses.append(s)
            if s and raw_body != raw_body.rstrip(" \t"):
                trailing_ws_count += 1
    _flush_hunk()
    _flush_file()

    if trailing_ws_count >= 10:
        warnings.append(f"trailing whitespace added on {trailing_ws_count} lines")
    if signals.get("mentions_documentation"):
        risks = [r for r in risks if not r.startswith("oversized diff")]
    return risks[:5], warnings[:5]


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
            if not compile_failure:
                if "schema was not up-to-date" in detail.lower():
                    message += (
                        " (Schema/SDL snapshot changed for an existing test; inspect export_sdl/schema "
                        "filtering so existing schemas without the new feature remain unchanged.)"
                    )
                reg_targets = set(state.get_regression_targets().keys()) if hasattr(state, "get_regression_targets") else set()
                paired_rg = bool(
                    reg_targets
                    and hasattr(state, "reproduced_cleanly")
                    and state.reproduced_cleanly()
                    and reg_targets <= (getattr(state, "_passed_regressions", None) or set())
                )
                if not paired_rg:
                    message += (
                        " (If this failing existing test asserts the OLD buggy behavior targeted by the issue, "
                        "create and run a Paired Red-Green test via write_regression_test(run_now=True) confirming "
                        "failure before the fix and pass after it so QA/fallback will not discard your patch.)"
                    )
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
    return {str(p).replace("\\", "/").lstrip("./") for p in raw if p}


def _cites_inline_test_line(state: Any, text: str) -> bool:
    if state is None or not getattr(state, "root", None):
        return False
    originals = getattr(state, "originals", None) or {}
    root = Path(state.root).resolve()
    for raw_path, raw_line in re.findall(r"([A-Za-z0-9_./-]+\.rs):(\d+)", text or ""):
        rel = Path(raw_path.replace("\\", "/").lstrip("./"))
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
            return True
    return False


def _rejection_only_targets_untouched_inline_tests(
    state: Any,
    det_qa_now: dict[str, Any],
    probes: list[dict[str, Any]],
    missing_requirements: list[str] | None,
    objections: list[str] | None,
) -> bool:
    if det_qa_now.get("modified_inline_tests") or det_qa_now.get("post_strip_status") == "failed":
        return False
    if any(isinstance(p, dict) and p.get("status") == "failed" for p in probes):
        return False
    if any(
        isinstance(s, dict) and s.get("status") == "failed" and _classify_smoke_failure(s) == "code"
        for s in (det_qa_now.get("existing_test_smoke") or [])
    ):
        return False
    items = [str(x).strip() for x in list(missing_requirements or []) + list(objections or []) if str(x).strip()]
    if not items:
        return False
    dedicated_test_path_re = re.compile(
        r"((?:tests|src/tests|benches|examples)/[A-Za-z0-9_./-]+\.rs|[A-Za-z0-9_./-]*(?:_test|tests)\.rs)\b",
        re.IGNORECASE,
    )
    originals = getattr(state, "originals", None) or {}
    reg_tests = getattr(state, "regression_tests", None) or set()
    for it in items:
        for m in dedicated_test_path_re.finditer(it):
            rel = Path(m.group(1).replace("\\", "/").lstrip("./"))
            if rel in originals or rel in reg_tests or rel.name.startswith(("test_regression_", "normal_regression_")):
                return False
    inline_cue_re = re.compile(
        r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]|\bmod\s+tests\b|inline\s+test|untouched_inline_test|test\s+fixture"
        r"|(?:tests|src/tests|benches|examples)/[A-Za-z0-9_./-]+\.rs|(?:_test|tests)\.rs(?::\d+)?\b",
        re.IGNORECASE,
    )
    init_cue_re = re.compile(
        r"\binitializer\b|missing\s+field|struct\s+literal|\buncompilable\b|\bE0063\b|\bE0560\b|\bE0061\b",
        re.IGNORECASE,
    )
    has_det_inline = any(
        isinstance(s, dict) and _classify_smoke_failure(s) == "untouched_inline_test"
        for s in (det_qa_now.get("existing_test_smoke") or [])
    ) or any(isinstance(p, dict) and p.get("status") == "untouched_inline_test" for p in probes)
    any_inline_anchor = has_det_inline or any(
        bool(inline_cue_re.search(it)) or _cites_inline_test_line(state, it) for it in items
    )
    if not any_inline_anchor:
        return False
    for it in items:
        is_inline = bool(inline_cue_re.search(it)) or _cites_inline_test_line(state, it)
        is_init = bool(init_cue_re.search(it))
        if not (is_inline or is_init):
            return False
    return True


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
        clean_cur = _tools_helpers._strip_in_module_tests(cur_text)
        restored = _restore_inline_test_regions(orig_text, clean_cur)
        if restored != clean_cur:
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
    selected = _call_extract_selected(state)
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
            blank_delta = sum(
                (1 if ln.startswith("+") else -1)
                for ln in h
                if ln[1:].strip() == ""
            )
            if all_comment_or_blank:
                bad.append(f"{fpath} (delta={h_delta:+d} from doc/comment/blank lines above doctests)")
                break
            if h_delta < 0 and blank_delta < 0:
                bad.append(f"{fpath} (delta={h_delta:+d}, deleted {abs(blank_delta)} blank line(s) above doctests)")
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


def _current_revision_has_code_regression(state: Any, blackboard: dict[str, Any] | None = None) -> bool:
    rev = getattr(state, "_revision", None)
    cached = getattr(state, "_existing_test_smoke_cache", None)
    if isinstance(cached, tuple) and len(cached) >= 2:
        cache_key, items = cached[0], cached[1]
        cache_rev = cache_key[0] if isinstance(cache_key, tuple) and cache_key else None
        if cache_rev is None or rev is None or cache_rev == rev:
            if any(isinstance(s, dict) and s.get("status") == "failed" and s.get("classification") == "code" for s in (items or ())):
                return True
    last_qa = (blackboard or {}).get("last_det_qa") or {}
    for item in (last_qa.get("existing_test_smoke") or ()):
        if not isinstance(item, dict) or item.get("status") != "failed":
            continue
        obs_rev = item.get("observed_revision")
        if (obs_rev is None or rev is None or obs_rev == rev) and item.get("classification") == "code":
            return True
    return False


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

    reg_targets = set(state.get_regression_targets().keys()) if hasattr(state, "get_regression_targets") else set()
    paired_red_green = bool(
        reg_targets
        and hasattr(state, "reproduced_cleanly")
        and state.reproduced_cleanly()
        and reg_targets <= (getattr(state, "_passed_regressions", None) or set())
    )
    if _current_revision_has_code_regression(state, blackboard) and not paired_red_green:
        setattr(state, "_fallback_blocked_regression", True)
        state.patch = ""
        if trace:
            trace.record("degraded_fallback_rejected", reason="confirmed_code_regression")
        return ""

    from_compiling_snapshot = False
    patch_text = _relaxed_source_patch(state)
    if patch_text and allow_unverified_compiling and getattr(state, "_last_compiling_prod_snapshot", None) is not None:
        stuck_fb = state.stuck_status() if hasattr(state, "stuck_status") else {}
        cur_rev_fb = getattr(state, "_revision", None)
        last_t_fail = stuck_fb.get("last_test_failure") or {}
        has_rev_test_ce = bool(
            last_t_fail
            and (cur_rev_fb is None or last_t_fail.get("observed_revision") == cur_rev_fb)
            and any(
                not any("test_regression_" in str(sp.get("file_name") or "") for sp in (ce.get("spans") or ()))
                for ce in (last_t_fail.get("compile_errors") or ())
                if isinstance(ce, dict)
            )
        )
        has_rev_chk_ce = bool(
            stuck_fb.get("last_check_errors")
            and (cur_rev_fb is None or getattr(state, "_last_check_rev", None) == cur_rev_fb)
            and not (
                hasattr(state, "is_untouched_test_only_diagnostics")
                and state.is_untouched_test_only_diagnostics(stuck_fb.get("last_check_errors") or [])
            )
        )
        if has_rev_test_ce or has_rev_chk_ce:
            patch_text = ""
    if (
        patch_text
        and allow_unverified_compiling
        and getattr(state, "post_strip_check", False)
        and shutil.which("cargo")
    ):
        cur_sel = _call_extract_selected(state)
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
            selected = _call_extract_selected(state)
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

    selected = _call_extract_selected(state)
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
    passed_regs = len(getattr(state, "_passed_regressions", ()))
    if passed_regs == 0 and _detect_benchmark_test_conflicts(patch_text, state, issue_contract):
        setattr(state, "_fallback_blocked_regression", True)
        state.patch = ""
        if trace:
            trace.record("degraded_fallback_rejected", reason="unverified_benchmark_test_conflict")
        return ""
    if _detect_non_substantive_patch(patch_text, selected, issue_contract):
        if not hygiene_conflicts:
            setattr(state, "_fallback_blocked_regression", True)
        state.patch = ""
        if trace:
            trace.record(
                "degraded_fallback_rejected",
                reason="hygiene_or_test_isolation_conflict" if hygiene_conflicts else "non_substantive_patch",
            )
        return ""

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


def _detect_uncompiled_struct_field_errors(
    state: Any, selected: list[Path], patch_text: str
) -> list[str]:
    """When compilation could not succeed, check added field accesses/literals against CKG struct definitions."""
    ckg = getattr(state, "ckg", None)
    root_dir = getattr(state, "root", None)
    if ckg is None or root_dir is None or not patch_text or not selected:
        return []
    root = Path(root_dir).resolve()
    if not hasattr(ckg, "get_parsed_file"):
        return []

    def _struct_field_names(item: dict[str, Any]) -> set[str] | None:
        raw_fields = item.get("fields") or []
        if not raw_fields:
            return None
        if str(raw_fields[0]).lstrip().startswith("("):
            return None
        names: set[str] = set()
        for clause in raw_fields:
            head = str(clause).split(":", 1)[0].strip()
            if not head:
                continue
            ident = head.split()[-1].removeprefix("r#")
            if re.fullmatch(r"[a-zA-Z_][A-Za-z0-9_]*", ident):
                names.add(ident)
        return names or None

    parsed_by_rel: dict[str, Any] = {}
    for p in selected:
        if p.suffix != ".rs":
            continue
        rel = p.as_posix()
        pf = ckg.get_parsed_file(root / rel)
        if pf is not None:
            parsed_by_rel[rel] = pf
    if not parsed_by_rel:
        return []

    deref_structs: set[str] = set()
    crate_struct_defs: dict[str, list[tuple[str, set[str]]]] = {}
    all_pfs = (
        ckg.iter_parsed_files(exclude_tests=True)
        if hasattr(ckg, "iter_parsed_files")
        else (ckg._all_parsed(exclude_tests=True) if hasattr(ckg, "_all_parsed") else list(parsed_by_rel.values()))
    )
    for pf in all_pfs:
        for ib in getattr(pf, "impl_blocks", ()) or ():
            if ib.get("trait") in ("Deref", "DerefMut") and ib.get("for_type"):
                deref_structs.add(str(ib["for_type"]).strip())
        for it in getattr(pf, "items", ()) or ():
            if it.get("is_test") or it.get("kind") != "struct":
                continue
            fnames = _struct_field_names(it)
            sname = str(it.get("name") or "").strip()
            if sname and fnames:
                crate_struct_defs.setdefault(sname, []).append((pf.rel_path, fnames))

    added_by_file: dict[str, list[tuple[int, str]]] = {}
    cur_file = ""
    new_ln = 0
    for ln in patch_text.splitlines():
        if ln.startswith("+++ b/"):
            cur_file = ln[6:].strip()
            continue
        if ln.startswith("@@"):
            m_h = re.search(r"\+(\d+)(?:,\d+)?", ln)
            new_ln = int(m_h.group(1)) if m_h else 0
            continue
        if not cur_file:
            continue
        if ln.startswith("+") and not ln.startswith("+++"):
            added_by_file.setdefault(cur_file, []).append((new_ln, ln[1:]))
            new_ln += 1
        elif ln.startswith(" "):
            new_ln += 1

    issues: list[str] = []
    seen_issues: set[str] = set()
    for rel, pf in parsed_by_rel.items():
        additions = added_by_file.get(rel)
        if not additions:
            continue
        try:
            src_lines = (root / rel).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        local_structs: dict[str, list[set[str]]] = {}
        for it in getattr(pf, "items", ()) or ():
            if it.get("is_test") or it.get("kind") != "struct":
                continue
            fnames = _struct_field_names(it)
            sname = str(it.get("name") or "").strip()
            if sname and fnames:
                local_structs.setdefault(sname, []).append(fnames)

        def _resolve_fields(sname: str) -> set[str] | None:
            if sname in deref_structs:
                return None
            if sname in local_structs:
                return local_structs[sname][0] if len(local_structs[sname]) == 1 else None
            cdefs = crate_struct_defs.get(sname) or []
            return cdefs[0][1] if len(cdefs) == 1 else None

        fn_items = [it for it in (getattr(pf, "items", ()) or ()) if it.get("kind") == "fn" and not it.get("is_test")]
        for line_num, raw_line in additions:
            clean = re.sub(r"//.*", "", raw_line)
            if not clean.strip():
                continue
            enc_fn = next(
                (it for it in fn_items if int(it.get("line") or 0) <= line_num <= int(it.get("end_line") or 0)),
                None,
            )
            var_types: dict[str, str] = {}
            if enc_fn:
                enc_hdr = str(enc_fn.get("enclosing") or "")
                m_impl = re.match(r"impl(?:\s*<[^>]*>)?\s+(?:[A-Za-z0-9_:]+\s+for\s+)?([A-Z][A-Za-z0-9_]*)\b(?!\s*<\s*[A-Z])", enc_hdr)
                if m_impl:
                    var_types["self"] = m_impl.group(1)
                f_start = max(1, int(enc_fn.get("line") or 1))
                prefix_text = "\n".join(src_lines[f_start - 1 : max(f_start - 1, line_num - 1)])
                sig_slice = str(enc_fn.get("context") or "") + "\n" + prefix_text
                for vm in re.finditer(
                    r"(?:\blet\s+(?:mut\s+)?|[(,]\s*)([a-z_][a-z0-9_]*)\s*:\s*(?:&\s*(?:'[a-z_][a-z0-9_]*\s+)?(?:mut\s+)?)?(?:[a-z_][a-z0-9_]*::)*([A-Z][A-Za-z0-9_]*)\b(?!\s*<\s*[A-Z])",
                    sig_slice,
                ):
                    var_types[vm.group(1)] = vm.group(2)
                for sh in re.finditer(r"(?m)^\s*let\s+(?:mut\s+)?([a-z_][a-z0-9_]*)\s*=", prefix_text):
                    var_types.pop(sh.group(1), None)

            for fm in re.finditer(r"(?<![.\w:])([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\b(?!\s*[(!])", clean):
                vname, fld = fm.group(1), fm.group(2)
                sname = var_types.get(vname)
                if not sname:
                    continue
                allowed = _resolve_fields(sname)
                if allowed is not None and fld not in allowed:
                    msg = f"{rel}:{line_num} `{vname}.{fld}` references field `{fld}` missing from `struct {sname}`"
                    if msg not in seen_issues:
                        seen_issues.add(msg)
                        issues.append(msg)

            for lm in re.finditer(r"\b([A-Z][A-Za-z0-9_]*)\s*\{([^{}]*)\}", clean):
                sname, body_txt = lm.group(1), lm.group(2)
                allowed = _resolve_fields(sname)
                if allowed is None:
                    continue
                for fld_m in re.finditer(r"(?:^|,)\s*([a-z_][a-z0-9_]*)\s*:", body_txt):
                    fld = fld_m.group(1)
                    if fld not in allowed:
                        msg = f"{rel}:{line_num} `{sname} {{ {fld}: ... }}` sets field `{fld}` missing from `struct {sname}`"
                        if msg not in seen_issues:
                            seen_issues.add(msg)
                            issues.append(msg)
    return issues


def _detect_mod_test_import_gaps(
    state: Any,
    selected: list[Path],
    patch_text: str,
    issue_contract: dict[str, Any] | None = None,
) -> list[str]:
    """Flag files using qualified crate::/super:: paths to new public symbols without top-level `use` imports."""
    if not patch_text or not selected or not hasattr(state, "root"):
        return []
    root = Path(state.root).resolve()
    changes = _patch_file_changes(patch_text)
    added_prod_all = "\n".join(
        ln
        for fpath, data in changes.items()
        if fpath.endswith(".rs") and not _is_non_prod_path(fpath)
        for ln in (data.get("added") or ())
        if not ln.lstrip().startswith("//")
    )
    target_syms: set[str] = {
        m.group(1)
        for m in re.finditer(
            r"(?m)^\s*pub(?:\s*\([^)]*\))?\s+(?:async\s+|unsafe\s+|const\s+)?(?:struct|enum|trait|fn|type)\s+([A-Za-z_]\w*)\b",
            added_prod_all,
        )
    }
    for cand in list((issue_contract or {}).get("new_api_candidates") or ()) + list((issue_contract or {}).get("requested_symbols") or ()):
        leaf = str(cand).split("::")[-1].strip().strip("`")
        if leaf and len(leaf) >= 3:
            target_syms.add(leaf)

    reg_constructed_imports: dict[str, str] = {}
    if hasattr(state, "get_regression_targets"):
        try:
            reg_targets = state.get_regression_targets() or {}
        except Exception:
            reg_targets = {}
        for tinfo in reg_targets.values():
            r_text = str((tinfo or {}).get("content") or "")
            if not r_text and (tinfo or {}).get("path"):
                r_path = Path(str(tinfo["path"]))
                if not r_path.is_absolute():
                    r_path = root / r_path
                if r_path.is_file():
                    try:
                        r_text = r_path.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        r_text = ""
            if not r_text:
                continue
            for um in re.finditer(r"(?m)^\s*use\s+([^;]+);", r_text):
                use_body = re.sub(r"\s+", "", um.group(1))
                if use_body.startswith(("super::", "self::")):
                    continue
                if "::{" in use_body and use_body.endswith("}"):
                    prefix, _, grp = use_body.partition("::{")
                    for item in grp[:-1].split(","):
                        sym_name = item.split("as", 1)[0].strip().removeprefix("r#")
                        if sym_name and sym_name[:1].isupper() and re.search(rf"\b{re.escape(sym_name)}\s*\{{", r_text):
                            reg_constructed_imports.setdefault(sym_name, f"{prefix}::{sym_name}")
                else:
                    raw_path = use_body.split("as", 1)[0]
                    sym_name = raw_path.split("::")[-1].strip().removeprefix("r#")
                    if sym_name and sym_name[:1].isupper() and "::" in raw_path and re.search(rf"\b{re.escape(sym_name)}\s*\{{", r_text):
                        reg_constructed_imports.setdefault(sym_name, raw_path)

    struct_type_refs: dict[str, set[str]] = {}
    ckg_obj = getattr(state, "ckg", None)
    if reg_constructed_imports and ckg_obj is not None and (hasattr(ckg_obj, "iter_parsed_files") or hasattr(ckg_obj, "_all_parsed")):
        try:
            all_pfs = (
                ckg_obj.iter_parsed_files(exclude_tests=True)
                if hasattr(ckg_obj, "iter_parsed_files")
                else ckg_obj._all_parsed(exclude_tests=True)
            )
            for pf in (all_pfs or ()):
                for it in (getattr(pf, "items", ()) or ()):
                    if not it.get("is_test") and it.get("kind") in ("struct", "enum") and it.get("name"):
                        refs = {str(t).removeprefix("r#") for t in (it.get("type_refs") or ()) if str(t)[:1].isupper()}
                        if refs:
                            struct_type_refs.setdefault(str(it["name"]), set()).update(refs)
        except Exception:
            struct_type_refs = {}

    if not target_syms and not reg_constructed_imports:
        return []

    findings: list[str] = []
    for rel in selected:
        rel_str = rel.as_posix()
        if not rel_str.endswith(".rs") or _is_non_prod_path(rel_str):
            continue
        fpath = root / rel
        if not fpath.is_file():
            continue
        added_lines = [
            ln for ln in ((changes.get(rel_str) or {}).get("added") or ())
            if not ln.lstrip().startswith("//")
        ]
        if not added_lines:
            continue
        try:
            cur_text = _tools_helpers._strip_in_module_tests(fpath.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        ranges = _inline_test_line_ranges(cur_text)
        if not ranges:
            continue
        cur_lines = cur_text.splitlines()
        test_block = "\n".join(
            ln
            for s_ln, e_ln in ranges
            for ln in cur_lines[max(0, s_ln - 1) : min(len(cur_lines), e_ln)]
        )
        if not re.search(r"\buse\s+super\s*::\s*\*\s*;", test_block):
            continue
        non_test_lines = [
            ln for idx, ln in enumerate(cur_lines, 1)
            if not any(s_ln <= idx <= e_ln for s_ln, e_ln in ranges)
        ]
        non_test_text = "\n".join(non_test_lines)
        added_blob = "\n".join(added_lines)
        for q_sym in re.findall(r"\b(?:crate|super)::(?:[a-z_][a-z0-9_]*::)*([A-Z][A-Za-z0-9_]*|[a-z_][a-z0-9_]+)\b", added_blob):
            if q_sym not in target_syms:
                continue
            if re.search(rf"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?use\s+[^;]*(?:\b{re.escape(q_sym)}\b|crate::\*)", non_test_text):
                continue
            msg = f"{rel_str}: uses qualified `{q_sym}` without top-level `use` (breaks in-file `mod tests {{ use super::*; }}`)"
            if msg not in findings:
                findings.append(msg)
                if len(findings) >= 4:
                    return findings
        if reg_constructed_imports:
            touched_types = set(re.findall(r"\b([A-Z][A-Za-z0-9_]*)\b", added_blob))
            one_hop_parents: dict[str, str] = {}
            for pty in touched_types:
                for ftype in struct_type_refs.get(pty, ()):
                    one_hop_parents.setdefault(ftype, pty)
            for cand_sym, imp_path in reg_constructed_imports.items():
                if cand_sym not in touched_types and cand_sym not in one_hop_parents:
                    continue
                if re.search(rf"\b(?:struct|enum|trait|type)\s+{re.escape(cand_sym)}\b", cur_text):
                    continue
                if re.search(rf"\buse\b[^;]*(?:\b{re.escape(cand_sym)}\b|crate::\*)", non_test_text + "\n" + test_block):
                    continue
                via = one_hop_parents.get(cand_sym) or cand_sym
                msg = (
                    f"{rel_str}: add top-level `use {imp_path};` (constructed in regression test and referenced via `{via}`) "
                    f"so inline `mod tests {{ use super::*; }}` can resolve `{cand_sym}`"
                )
                if msg not in findings:
                    findings.append(msg)
                    if len(findings) >= 4:
                        return findings
    return findings


def _is_bin_only_selection(state: Any, selected: list[Path]) -> bool:
    """Return True when every edited production file belongs to a binary-only Cargo crate."""
    root_attr = getattr(state, "root", None)
    if root_attr is None or not selected:
        return False
    root = Path(root_attr).resolve()
    manifests: list[Path] = []
    for rel in selected:
        cur = (root / rel).parent
        found = None
        while cur != root.parent:
            mf = cur / "Cargo.toml"
            if mf.is_file():
                found = mf
                break
            cur = cur.parent
        if found is None:
            return False
        if found not in manifests:
            manifests.append(found)
    if not manifests:
        return False
    return all(_resolve_in_module_test_target(mf)[0] == "bin" for mf in manifests)


def _classify_tdd_waiver(
    state: Any,
    issue_contract: dict[str, Any],
    selected: list[Path],
    *,
    blackboard: dict[str, Any] | None = None,
    smoke_results: list[dict[str, Any]] | None = None,
    unreproduced_reason: str = "",
    has_runtime_red: bool = False,
    post_strip_status: str = "not_run",
) -> tuple[bool, str, str]:
    """Decide whether missing/broken temporary regression tests may be waived to Verifier."""
    if has_runtime_red or post_strip_status == "failed":
        return False, "", ""

    bb = blackboard or {}
    signals = (issue_contract or {}).get("signals") or {}
    if bb.get("scope_audit_mode") == "lifetime" or signals.get("mentions_lifetime_cleanup"):
        return (
            True,
            "not_applicable_refactor",
            "Lifetime/signature cleanup task waived from mandatory Red-Green temporary test.",
        )

    if post_strip_status not in ("passed", "not_run"):
        return False, "", ""

    smoke_passed = sum(
        1 for item in (smoke_results or ())
        if isinstance(item, dict) and item.get("status") == "passed"
    )
    if smoke_passed > 0:
        if _is_bin_only_selection(state, selected):
            return (
                True,
                "waived_existing_tests",
                "Binary-only crate changes verified by existing smoke tests; temporary test waived.",
            )
        reason_txt = str(unreproduced_reason or "").strip()
        if reason_txt:
            try:
                _pt_mod = _load_locate_module("orchestration/prompts_and_telemetry.py")
                is_valid_fn = getattr(_pt_mod, "_is_valid_external_unreproduced_reason", None)
                if callable(is_valid_fn) and is_valid_fn(
                    reason_txt,
                    issue_contract,
                    state=state,
                    blackboard=bb,
                    issue_text=str(getattr(state, "_issue_text", "") or ""),
                ):
                    return (
                        True,
                        "waived_existing_tests",
                        f"Unreproduced external/observability constraint backed by smoke tests: {reason_txt[:140]}",
                    )
            except Exception:
                pass

    compile_fails = int(getattr(state, "_regression_compile_failures", 0) or 0)
    write_attempts = int(getattr(state, "_regression_write_attempts", 0) or 0)
    targets = set(state.get_regression_targets().keys()) if hasattr(state, "get_regression_targets") else set()
    passed_regs = getattr(state, "_passed_regressions", set()) or set()
    all_targets_passed = bool(targets) and (targets <= passed_regs)
    repro_notes = getattr(state, "_reproduction_notes", {}) or {}
    has_passed_on_original = bool(targets) and any(
        repro_notes.get(k) == "passed on unpatched original code"
        for k in targets
    )
    if has_passed_on_original:
        return False, "", ""

    if compile_fails >= 2:
        return (
            True,
            "waived_tdd_cap",
            f"Temporary regression test failed to compile {compile_fails} time(s); waived to Verifier.",
        )
    if write_attempts >= 3 and compile_fails >= 1 and not all_targets_passed:
        return (
            True,
            "waived_tdd_cap",
            f"Temporary regression test authoring reached {write_attempts} attempts ({compile_fails} compile failure(s)) without passing; waived to Verifier.",
        )
    return False, "", ""


def run_deterministic_qa_checks(
    state: Any, issue_contract: dict[str, Any], run_doctest_on_shift: bool = True,
    unreproduced_reason: str = "", repair_plan: dict[str, Any] | None = None,
    blackboard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect verification findings without blocking a non-empty source patch."""
    _prune_invalid_regression_targets(state)
    changed = state.changed_paths()
    selected = _call_extract_selected(state)
    if not changed or not selected:
        return {"ok": False, "reason": "No production source changes were made."}

    warnings = []
    documentation_only = _documentation_only_patch(state, issue_contract)
    targets = set(state.get_regression_targets().keys())
    if not targets and not documentation_only:
        warnings.append("No temporary regression test was created via write_regression_test.")

    runtime_red_targets: list[str] = []

    if targets and not (targets <= state._passed_regressions):
        compile_failed_regs = getattr(state, "_compile_failed_regressions", set()) or set()
        rt_failed_regs = getattr(state, "_runtime_failed_regressions", {}) or {}
        cur_rev = getattr(state, "_revision", None)
        last_fail_info = (state.stuck_status() or {}).get("last_test_failure") or {}
        repro_notes_chk = getattr(state, "_reproduction_notes", {}) or {}
        env_blocked_qa = _is_env_dependency_blocker(unreproduced_reason) or any(
            _is_env_dependency_blocker(str(v or "")) for v in repro_notes_chk.values()
        )
        if not documentation_only and not env_blocked_qa:
            pending_regs = sorted(targets - (getattr(state, "_passed_regressions", set()) or set()))
            for k in pending_regs:
                if (str(k[0]), k[1]) in compile_failed_regs:
                    continue
                rt_entry = rt_failed_regs.get(k)
                is_rt_red = bool(
                    rt_entry
                    and (cur_rev is None or rt_entry.get("revision") is None or rt_entry.get("revision") == cur_rev)
                )
                if not is_rt_red and last_fail_info:
                    is_rt_red = (
                        (cur_rev is None or last_fail_info.get("observed_revision") == cur_rev)
                        and not last_fail_info.get("compile_errors")
                        and bool(last_fail_info.get("failures"))
                        and (
                            last_fail_info.get("test_target") == k[1]
                            or (last_fail_info.get("selection") or {}).get("test_filter") == k[1]
                        )
                    )
                if is_rt_red:
                    runtime_red_targets.append(f"{k[0]}::{k[1]}")
        rem_calls_qa = state.remaining_api_calls() if callable(getattr(state, "remaining_api_calls", None)) else None
        if runtime_red_targets and (rem_calls_qa is None or rem_calls_qa > 7):
            return {
                "ok": False,
                "reason": (
                    "Compiled temporary regression test(s) still FAILING (Red) on the current patch: "
                    + ", ".join(runtime_red_targets)
                    + ". Fix the root cause so the regression test passes (or escalate if the localization/oracle is wrong)."
                ),
                "runtime_red_targets": runtime_red_targets,
            }
        warnings.append(f"Pending regression verification: {state.missing_verification_steps()}")

    bb_now = blackboard or {}
    targets_all_passed = bool(targets) and (targets <= state._passed_regressions)
    pre_waive_repro = (
        bb_now.get("scope_audit_mode") == "lifetime"
        or ((issue_contract or {}).get("signals") or {}).get("mentions_lifetime_cleanup")
        or (not targets_all_passed and int(getattr(state, "_regression_compile_failures", 0) or 0) >= 2)
    )
    repro_exc: Exception | None = None
    if targets and not documentation_only and not pre_waive_repro and state.require_reproduction and not state.reproduced_cleanly():
        try:
            state.verify_pre_fix_reproduction(targets)
        except Exception as exc:
            repro_exc = exc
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
    if modified_inline_tests and (
        signals.get("mentions_new_api")
        or signals.get("mentions_cli_or_additive_flag")
        or issue_contract.get("new_api_candidates")
        or (repair_plan or {}).get("api_checklist")
    ):
        warnings.append(f"Modified existing inline tests in production source files: {modified_inline_tests}")

    submission_gate = _submission_gate_report(state, issue_contract, patch_text, selected, smoke_results)
    if post_strip_status not in ("passed", "not_run"):
        uncompiled_field_errors = _detect_uncompiled_struct_field_errors(state, selected, patch_text)
        if uncompiled_field_errors:
            submission_gate["blocking"].extend(uncompiled_field_errors)
            submission_gate["blocking"] = list(dict.fromkeys(submission_gate["blocking"]))
    if submission_gate["blocking"]:
        return {"ok": False, "reason": "Submission gate failed: " + "; ".join(submission_gate["blocking"])}
    warnings.extend(submission_gate["warnings"])

    rem_calls_gate = state.remaining_api_calls() if callable(getattr(state, "remaining_api_calls", None)) else None
    env_blocked_repro = _is_env_dependency_blocker(unreproduced_reason) or any(
        _is_env_dependency_blocker(str(v or "")) for v in repro_notes.values()
    )
    tdd_waived = False
    tdd_waiver_label = ""
    tdd_waiver_reason = ""
    already_paired_green = bool(
        targets
        and (targets <= state._passed_regressions)
        and (not getattr(state, "require_reproduction", False) or state.reproduced_cleanly())
    )
    if (
        bb_now.get("_det_qa_exhausted_audit")
        and post_strip_status != "failed"
        and not documentation_only
    ):
        if hasattr(state, "prune_compile_failed_regressions"):
            pruned_unpassed = state.prune_compile_failed_regressions(prune_all_unpassed=True)
            if pruned_unpassed:
                selected = _call_extract_selected(state)
                hygiene = state.diff_hygiene_report(selected)
                patch_text = hygiene.get("patch", "")
                if not selected or not patch_text:
                    return {"ok": False, "reason": "No production source changes were made."}
                targets = set(state.get_regression_targets().keys())
                warnings.append(f"Pruned unverified temporary regression test(s) for Verifier audit: {pruned_unpassed}")
        if hasattr(state, "_tdd_gate_waived_reason"):
            state._tdd_gate_waived_reason = ""
        if (
            getattr(state, "require_reproduction", False)
            and not env_blocked_repro
            and not already_paired_green
        ):
            warnings.append("Temporary regression verification exhausted retries; routed to Verifier audit.")
    if (
        getattr(state, "require_reproduction", False)
        and not documentation_only
        and not env_blocked_repro
        and not already_paired_green
        and not bb_now.get("_det_qa_exhausted_audit")
        and (rem_calls_gate is None or rem_calls_gate > 4)
    ):
        tdd_waived, tdd_waiver_label, tdd_waiver_reason = _classify_tdd_waiver(
            state,
            issue_contract,
            selected,
            blackboard=blackboard,
            smoke_results=smoke_results,
            unreproduced_reason=unreproduced_reason,
            has_runtime_red=bool(runtime_red_targets),
            post_strip_status=post_strip_status,
        )
        if tdd_waived:
            if hasattr(state, "prune_compile_failed_regressions"):
                pruned_broken = state.prune_compile_failed_regressions(
                    prune_all_unpassed=(tdd_waiver_label in ("waived_tdd_cap", "not_applicable_refactor"))
                )
                if pruned_broken:
                    selected = _call_extract_selected(state)
                    hygiene = state.diff_hygiene_report(selected)
                    patch_text = hygiene.get("patch", "")
                    if not selected or not patch_text:
                        return {"ok": False, "reason": "No production source changes were made."}
                    targets = set(state.get_regression_targets().keys())
                    warnings.append(f"Pruned broken temporary regression test(s): {pruned_broken}")
            state._tdd_gate_waived_reason = tdd_waiver_reason
            warnings.append(f"TDD gate waived ({tdd_waiver_label}): {tdd_waiver_reason}")
        else:
            if not targets:
                return {
                    "ok": False,
                    "reason": (
                        "No temporary regression test was created via write_regression_test. "
                        "Write a failing regression test reproducing the issue (or target_src='src/...' for binary/private code), "
                        "verify it passes with cargo_test after your fix, and call submit_for_qa."
                    ),
                }
            if not (targets <= state._passed_regressions):
                return {
                    "ok": False,
                    "reason": (
                        "Temporary regression test(s) must compile and pass after the final edit: "
                        f"{state.missing_verification_steps()}"
                    ),
                }
            if not unreproduced_allowed and not state.reproduced_cleanly():
                return {
                    "ok": False,
                    "reason": (
                        str(repro_exc)
                        if repro_exc is not None
                        else "Paired Red-phase reproduction was not confirmed on the unpatched original code. "
                        "Update the temporary regression test assertions so it fails on the buggy code and passes with your fix."
                    ),
                }

    comment_shifts = _detect_comment_only_doctest_shifts(patch_text, state, selected) if hygiene.get("doctest_shifts") else []

    missing_apis = _check_missing_contract_apis(issue_contract, patch_text, state, repair_plan=repair_plan)
    wrapper_workarounds = _detect_wrapper_workarounds(patch_text)
    sibling_pattern_matches = _detect_same_file_sibling_patterns(state, selected)
    sibling_dir_pattern_matches = _detect_same_dir_sibling_patterns(state, selected)
    mod_test_import_gaps = _detect_mod_test_import_gaps(state, selected, patch_text, issue_contract=issue_contract)
    diff_conflict_risks, diff_conflict_warnings = _detect_diff_conflict_risks(patch_text, issue_contract)
    for w in diff_conflict_warnings:
        warnings.append(f"Diff hygiene: {w}")
    paired_sibling_files = _find_paired_sibling_files(
        getattr(state, "root", None),
        selected,
        exclude=(p.as_posix() for p in selected),
    )
    existing_failures = [dict(x) for x in getattr(state, "_existing_test_failures", [])]
    existing_failures.extend(item for item in smoke_results if item.get("status") == "failed")
    root_res = state.root.resolve()
    selected_set = {p.as_posix() for p in selected}
    untouched_ref_files = [
        rf for rf in (issue_contract.get("referenced_files") or [])
        if rf not in selected_set and (root_res / rf).is_file()
    ]
    static_manifest_tests = _detect_static_manifest_tests(state)
    untested_integration_targets = _find_untested_integration_targets(state, selected, smoke_results=smoke_results)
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
                         tdd_waiver_label if tdd_waived and tdd_waiver_label else
                         "unreproduced_original_passed" if (unreproduced_allowed or passed_on_original) else "unverified"),
        "tdd_waived": bool(tdd_waived),
        "tdd_waiver_reason": tdd_waiver_reason,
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
        "wrapper_workarounds": wrapper_workarounds,
        "sibling_pattern_matches": sibling_pattern_matches,
        "sibling_dir_pattern_matches": sibling_dir_pattern_matches,
        "mod_test_import_gaps": mod_test_import_gaps,
        "diff_conflict_risks": diff_conflict_risks,
        "diff_conflict_warnings": diff_conflict_warnings,
        "untouched_paired_siblings": paired_sibling_files,
    }
