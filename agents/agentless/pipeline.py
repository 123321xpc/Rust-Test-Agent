"""Agentless 3-phase Rust pipeline: Localization, Sampling Repair, and Test Validation/Reranking."""

from __future__ import annotations

import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

_SHARED_DIR = Path(__file__).resolve().parents[1] / "shared"


def _load_mod(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


_CONSTRAINTS = _load_mod("shared_file_constraints", _SHARED_DIR / "file_constraints.py")
_PROXY_FALLBACK = _load_mod("shared_proxy_fallback", _SHARED_DIR / "proxy_fallback.py")
resolve_llm_timeout = _PROXY_FALLBACK.resolve_llm_timeout
_STRUCT = _load_mod("agentless_rust_structure", Path(__file__).with_name("rust_structure.py"))

FILE_LOC_PROMPT = """Please look through the following GitHub problem description and Repository structure and provide a list of files that one would need to edit to fix the problem.

### GitHub Problem Description ###
{problem_statement}

### Repository Structure ###
{structure}

Please only provide the full path and return at most 5 files.
The returned files should be separated by new lines ordered by most to least important and wrapped with ```
For example:
```
src/file1.rs
src/mod/file2.rs
```"""

IRRELEVANT_DIRS_PROMPT = """Please look through the following GitHub problem description and Repository structure and provide a list of folders that are irrelevant to fixing the problem.
Note that irrelevant folders are those that do not need to be modified and are safe to ignore when trying to solve this problem.

### GitHub Problem Description ###
{problem_statement}

### Repository Structure ###
{structure}

Please only provide the full folder path ending with `/` wrapped with ```:
```
folder1/
folder2/sub/
```"""

RELATED_ELEMENTS_PROMPT = """Please look through the following GitHub Problem Description and the Skeleton of Relevant Files.
Identify all locations that need inspection or editing to fix the problem, including directly related areas as well as any potentially related structs, traits, impls, functions, or global items.

### GitHub Problem Description ###
{problem_statement}

### Skeleton of Relevant Files ###
{file_contents}

Provide the complete set of locations wrapped with ```:
```
src/file1.rs
function: my_function_1
class: MyStruct1
function: MyStruct2.my_method
```
Return just the locations wrapped with ```."""

FINE_GRAIN_LOC_PROMPT = """Please review the following GitHub problem description and relevant files, and provide a set of locations that need to be edited to fix the issue.
The locations can be specified as struct/impl/trait (`class`), function/method names (`function`), or exact line numbers (`line`).

### GitHub Problem Description ###
{problem_statement}

### Relevant Files ###
{file_contents}

### Examples:
```
src/file1.rs
line: 10
class: MyStruct1
line: 51

src/file2.rs
function: MyStruct2.my_method
line: 12
```
Return just the location(s) wrapped with ```."""

REPAIR_PROMPT = """We are currently solving the following issue within our Rust repository. Here is the issue text:
--- BEGIN ISSUE ---
{problem_statement}
--- END ISSUE ---

Below are some code segments, each from a relevant file. One or more of these files may contain bugs.
{file_contents}

Please first localize the bug based on the issue statement, and then generate *SEARCH/REPLACE* edits to fix the issue.

Every *SEARCH/REPLACE* edit must use this format:
1. The file path
2. The start of search block: <<<<<<< SEARCH
3. A contiguous chunk of lines to search for in the existing source code
4. The dividing line: =======
5. The lines to replace into the source code
6. The end of the replace block: >>>>>>> REPLACE

Here is an example:

```rust
### src/lib.rs
<<<<<<< SEARCH
pub fn add(a: i32, b: i32) -> i32 {{
    a - b
}}
=======
pub fn add(a: i32, b: i32) -> i32 {{
    a + b
}}
>>>>>>> REPLACE
```

Please note that the *SEARCH/REPLACE* edit REQUIRES PROPER INDENTATION and exact matching (do NOT include the `N|` line-number prefixes in SEARCH or REPLACE blocks).
Do NOT modify existing test files or Cargo.lock.
Wrap the *SEARCH/REPLACE* edit in blocks ```rust...```."""

REPRO_TEST_PROMPT = """We are currently solving the following issue within our Rust repository. Here is the issue text:
--- BEGIN ISSUE ---
{problem_statement}
--- END ISSUE ---

Relevant files/context:
{file_contents}

Crate info (Cargo.toml):
{cargo_info}

Please generate a complete standalone Rust integration test file (to be placed at `tests/test_agentless_repro.rs`) that reproduces the issue.
Requirements:
1. Import the crate cleanly using its library crate name.
2. Include `#[test]` function(s) that FAIL (panic / assertion fails) when the bug is present and PASS when the issue is fixed.
3. Wrap the complete Rust test file in ```rust...```."""


def _extract_code_blocks(text: str) -> list[str]:
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\r?\n(.*?)```", text or "", flags=re.DOTALL)
    if blocks:
        return [b.strip("\r\n") for b in blocks if b.strip()]
    return [text.strip()] if (text or "").strip() else []


def _parse_locs_by_file(raw_text: str, valid_files: set[str]) -> dict[str, str]:
    blocks = _extract_code_blocks(raw_text)
    body = "\n".join(blocks) if blocks else (raw_text or "")
    by_file: dict[str, list[str]] = {}
    current_file: str | None = None
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cleaned = line.strip("`'\"")
        if cleaned in valid_files:
            current_file = cleaned
            by_file.setdefault(current_file, [])
            continue
        matched = [vf for vf in valid_files if vf.endswith("/" + cleaned) or vf == cleaned]
        if matched and ":" not in line:
            current_file = matched[0]
            by_file.setdefault(current_file, [])
            continue
        if current_file is not None:
            by_file[current_file].append(line)
    return {f: "\n".join(items) for f, items in by_file.items()}


def _parse_search_replace_edits(raw_text: str, valid_files: set[str]) -> list[tuple[str, str, str]]:
    """Parse Agentless SEARCH/REPLACE blocks into [(rel_path, search, replace), ...]."""
    edits: list[tuple[str, str, str]] = []
    blocks = _extract_code_blocks(raw_text)
    for block in blocks:
        lines = block.splitlines()
        current_file: str | None = None
        idx = 0
        while idx < len(lines):
            ln = lines[idx].strip()
            if ln.startswith("#") or ln.lower().startswith("file:"):
                cand = re.sub(r"^(?:#+|file:)\s*", "", ln, flags=re.IGNORECASE).strip("`*'\"").lstrip("./")
                if cand in valid_files:
                    current_file = cand
                else:
                    matched = [vf for vf in valid_files if vf.endswith("/" + cand)]
                    if matched:
                        current_file = matched[0]
                    elif cand.endswith(".rs") and not _CONSTRAINTS.is_prohibited_path(cand):
                        current_file = cand
                idx += 1
                continue
            if ln == "<<<<<<< SEARCH":
                # Check if previous non-empty line was a bare filename
                if current_file is None and idx > 0:
                    prev = lines[idx - 1].strip().lstrip("./")
                    if prev in valid_files:
                        current_file = prev
                idx += 1
                search_lines: list[str] = []
                while idx < len(lines) and lines[idx].strip() != "=======":
                    search_lines.append(lines[idx])
                    idx += 1
                if idx >= len(lines):
                    break
                idx += 1  # skip =======
                replace_lines: list[str] = []
                while idx < len(lines) and lines[idx].strip() != ">>>>>>> REPLACE":
                    replace_lines.append(lines[idx])
                    idx += 1
                if idx >= len(lines):
                    break
                idx += 1  # skip >>>>>>> REPLACE
                if current_file and not _CONSTRAINTS.is_prohibited_path(current_file):
                    edits.append((current_file, "\n".join(search_lines), "\n".join(replace_lines)))
                continue
            # Also accept bare file header lines right before SEARCH
            bare = ln.lstrip("./")
            if bare in valid_files:
                current_file = bare
            idx += 1
    return edits


def _apply_edits_to_map(workspace: Any, edits: list[tuple[str, str, str]]) -> dict[str, str]:
    """Apply parsed SEARCH/REPLACE edits cleanly against base repository file contents."""
    updated: dict[str, str] = {}
    for rel_path, search_txt, replace_txt in edits:
        if _CONSTRAINTS.is_prohibited_path(rel_path):
            continue
        if rel_path in updated:
            content = updated[rel_path]
        else:
            raw_bytes = workspace.read_original_bytes(Path(rel_path))
            if raw_bytes is None:
                # Fallback to reading current base disk path
                try:
                    target = workspace.resolve_path(rel_path)
                except ValueError:
                    continue
                if not target.is_file():
                    continue
                content = target.read_text(encoding="utf-8", errors="replace")
            else:
                content = raw_bytes.decode("utf-8", errors="replace")
        if not search_txt:
            continue
        if search_txt in content:
            updated[rel_path] = content.replace(search_txt, replace_txt, 1)
            continue
        # Handle CRLF mismatch
        if "\r\n" in content and search_txt.replace("\n", "\r\n") in content:
            updated[rel_path] = content.replace(
                search_txt.replace("\n", "\r\n"),
                replace_txt.replace("\r\n", "\n").replace("\n", "\r\n"),
                1,
            )
    return updated


def _normalize_patch(patch: str) -> str:
    """Normalize diff whitespace/index lines for majority-voting deduplication."""
    norm_lines = []
    for line in (patch or "").splitlines():
        if line.startswith("index "):
            continue
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            if not line[1:].strip():
                continue
        norm_lines.append(line.rstrip())
    return "\n".join(norm_lines).strip()


def _query_llm(
    *,
    model: str,
    api_key: str,
    base_url: str | None,
    client: Any,
    trace: Any,
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    system_prompt: str = "You are a helpful software engineering assistant.",
) -> str:
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=resolve_llm_timeout(base_url),
        max_retries=3,
        http_client=client,
    )
    resp = llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=prompt)],
        config={"callbacks": [trace]} if trace else None,
    )
    content = getattr(resp, "content", "")
    return content if isinstance(content, str) else str(content)


def _remaining_budget(client: Any) -> int:
    rem = getattr(client, "remaining_calls", None)
    return rem if isinstance(rem, int) else 999


def _collect_cargo_info(workspace: Any) -> str:
    chunks = []
    for p in sorted(workspace.root.rglob("Cargo.toml")):
        rel = p.relative_to(workspace.root).as_posix()
        if "target/" in rel or ".cargo/" in rel:
            continue
        try:
            chunks.append(f"--- {rel} ---\n" + "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[:40]))
        except OSError:
            pass
        if len(chunks) >= 3:
            break
    return "\n".join(chunks)


def _parse_failed_tests(output: str) -> set[str]:
    return set(re.findall(r"^test (.+?) \.\.\. FAILED\s*$", output or "", re.MULTILINE))


def run_agentless_pipeline(
    *,
    workspace: Any,
    issue: str,
    model: str,
    api_key: str,
    base_url: str | None,
    client: Any,
    trace: Any = None,
    top_n_files: int = 3,
    max_repair_samples: int = 4,
    context_window: int = 15,
) -> str:
    """Execute Agentless Localization -> Sampling Repair -> Validation & Rerank."""
    structure = _STRUCT.build_rust_repo_structure(workspace.root, exclude_tests=True)
    files, _, _ = _STRUCT.get_full_file_paths_and_classes_and_functions(structure)
    valid_file_map = {path: lines for path, lines in files}
    valid_file_set = set(valid_file_map)
    if not files:
        return ""

    tree_str = _STRUCT.show_project_structure(structure).strip()
    if len(tree_str) > 30000:
        tree_str = "\n".join(f[0] for f in files[:300])

    # Phase 1A: File-level LLM localization + Irrelevant folder filter + BM25 retrieval + combine
    llm_files: list[str] = []
    try:
        raw_fl = _query_llm(
            model=model,
            api_key=api_key,
            base_url=base_url,
            client=client,
            trace=trace,
            prompt=FILE_LOC_PROMPT.format(problem_statement=issue, structure=tree_str),
            temperature=0.0,
            max_tokens=512,
        )
        blocks = _extract_code_blocks(raw_fl)
        cand_lines = (blocks[0] if blocks else raw_fl).splitlines()
        llm_files = _STRUCT.correct_file_paths(cand_lines, files)
    except RuntimeError as exc:
        if "Model API call limit reached" in str(exc):
            return ""
        raise

    irrelevant_dirs: list[str] = []
    if _remaining_budget(client) >= 6:
        try:
            raw_irr = _query_llm(
                model=model,
                api_key=api_key,
                base_url=base_url,
                client=client,
                trace=trace,
                prompt=IRRELEVANT_DIRS_PROMPT.format(problem_statement=issue, structure=tree_str),
                temperature=0.0,
                max_tokens=512,
            )
            irr_blocks = _extract_code_blocks(raw_irr)
            irrelevant_dirs = [
                ln.strip()
                for ln in (irr_blocks[0] if irr_blocks else raw_irr).splitlines()
                if ln.strip().endswith("/")
            ]
        except RuntimeError:
            pass

    bm25_files = _STRUCT.bm25_retrieve_files(issue, files, excluded_prefixes=irrelevant_dirs, top_k=10)
    pred_files = _STRUCT.combine_file_locs(llm_files, bm25_files, top_n=top_n_files)
    if not pred_files:
        pred_files = [f[0] for f in files[:top_n_files]]
    if trace:
        trace.record("agentless_file_loc", llm_files=llm_files, bm25_files=bm25_files[:5], combined=pred_files)

    # Phase 1B: Compressed skeleton related-element localization
    skeleton_chunks = []
    for fpath in pred_files:
        if fpath in valid_file_map:
            skel = _STRUCT.compress_rust_file(valid_file_map[fpath])
            skeleton_chunks.append(f"### File: {fpath} ###\n```rust\n{skel[:16000]}\n```")

    related_locs: dict[str, str] = {}
    if _remaining_budget(client) >= 4 and skeleton_chunks:
        try:
            raw_rel = _query_llm(
                model=model,
                api_key=api_key,
                base_url=base_url,
                client=client,
                trace=trace,
                prompt=RELATED_ELEMENTS_PROMPT.format(
                    problem_statement=issue,
                    file_contents="\n\n".join(skeleton_chunks),
                ),
                temperature=0.0,
                max_tokens=1024,
            )
            related_locs = _parse_locs_by_file(raw_rel, valid_file_set)
        except RuntimeError as exc:
            if "Model API call limit reached" in str(exc):
                return ""

    # Phase 1C: Fine-grain line localization
    fine_contexts = []
    for fpath in pred_files:
        if fpath not in valid_file_map:
            continue
        file_entry = _find_file_entry(structure, fpath)
        if related_locs.get(fpath):
            intervals = _STRUCT.resolve_edit_intervals(related_locs[fpath], file_entry, context_window=context_window)
            wrapped = _STRUCT.line_wrap_content("\n".join(valid_file_map[fpath]), intervals)
        else:
            wrapped = _STRUCT.line_wrap_content("\n".join(valid_file_map[fpath]), [(1, min(len(valid_file_map[fpath]), 180))])
        fine_contexts.append(f"### File: {fpath} ###\n```rust\n{wrapped[:18000]}\n```")

    fine_locs_list: list[dict[str, str]] = []
    if _remaining_budget(client) >= 3 and fine_contexts:
        try:
            raw_fine = _query_llm(
                model=model,
                api_key=api_key,
                base_url=base_url,
                client=client,
                trace=trace,
                prompt=FINE_GRAIN_LOC_PROMPT.format(
                    problem_statement=issue,
                    file_contents="\n\n".join(fine_contexts),
                ),
                temperature=0.0,
                max_tokens=1024,
            )
            fine_locs_list.append(_parse_locs_by_file(raw_fine, valid_file_set))
        except RuntimeError as exc:
            if "Model API call limit reached" in str(exc):
                return ""
    if not fine_locs_list:
        fine_locs_list.append(related_locs or {f: "" for f in pred_files})
    if trace:
        trace.record("agentless_fine_loc", fine_locs=fine_locs_list[0])

    # Build Repair Context Windows
    repair_segments = []
    loc_map = fine_locs_list[0]
    target_files = [f for f in pred_files if f in loc_map] or pred_files
    for fpath in target_files[:top_n_files]:
        if fpath not in valid_file_map:
            continue
        file_entry = _find_file_entry(structure, fpath)
        intervals = _STRUCT.resolve_edit_intervals(loc_map.get(fpath, ""), file_entry, context_window=context_window)
        wrapped = _STRUCT.line_wrap_content("\n".join(valid_file_map[fpath]), intervals)
        repair_segments.append(f"--- BEGIN FILE: {fpath} ---\n```rust\n{wrapped[:20000]}\n```\n--- END FILE ---")

    if not repair_segments:
        return ""
    repair_prompt = REPAIR_PROMPT.format(
        problem_statement=issue,
        file_contents="\n\n".join(repair_segments),
    )

    # Phase 2: Sampling Repair (1 greedy + up to max_repair_samples - 1 temperature samples)
    budget_left = _remaining_budget(client)
    num_samples = max(1, min(max_repair_samples, max(1, budget_left - 2)))
    candidates: list[dict[str, Any]] = []
    for sample_idx in range(num_samples):
        if _remaining_budget(client) <= 0:
            break
        temp = 0.0 if sample_idx == 0 else 0.8
        try:
            raw_patch_resp = _query_llm(
                model=model,
                api_key=api_key,
                base_url=base_url,
                client=client,
                trace=trace,
                prompt=repair_prompt,
                temperature=temp,
                max_tokens=4096,
            )
        except RuntimeError as exc:
            if "Model API call limit reached" in str(exc):
                break
            raise
        edits = _parse_search_replace_edits(raw_patch_resp, valid_file_set)
        if not edits:
            continue
        mod_map = _apply_edits_to_map(workspace, edits)
        if not mod_map:
            continue
        workspace.apply_file_map(mod_map)
        patch = workspace.extract_clean_patch()
        if not patch.strip():
            continue
        norm = _normalize_patch(patch)
        if not norm:
            continue
        candidates.append(
            {
                "index": sample_idx,
                "mod_map": mod_map,
                "patch": patch,
                "normalized": norm,
                "compiles": None,
                "repro_passed": False,
                "regression_ok": False,
            }
        )

    workspace.reset_to_base()
    if not candidates:
        return ""

    # Deduplicate by normalized patch for validation while tracking votes
    votes = Counter(c["normalized"] for c in candidates)
    unique_by_norm: dict[str, dict[str, Any]] = {}
    for c in candidates:
        if c["normalized"] not in unique_by_norm:
            unique_by_norm[c["normalized"]] = c

    # Phase 3: Validation (Reproduction test + Regression check + Rerank)
    baseline_rc, baseline_out, baseline_err = workspace.run_cargo_test(lib=True, timeout=180)
    baseline_failed = _parse_failed_tests(baseline_out + "\n" + baseline_err)

    repro_code: str | None = None
    repro_rel = "tests/test_agentless_repro.rs"
    if _remaining_budget(client) >= 1 and len(unique_by_norm) > 1:
        try:
            cargo_info = _collect_cargo_info(workspace)
            repro_prompt = REPRO_TEST_PROMPT.format(
                problem_statement=issue,
                file_contents="\n\n".join(repair_segments[:2]),
                cargo_info=cargo_info or "(Cargo.toml unavailable)",
            )
            raw_repro = _query_llm(
                model=model,
                api_key=api_key,
                base_url=base_url,
                client=client,
                trace=trace,
                prompt=repro_prompt,
                temperature=0.0,
                max_tokens=2048,
            )
            blocks = _extract_code_blocks(raw_repro)
            if blocks:
                cand_repro = blocks[0]
                repro_path = workspace.resolve_path(repro_rel)
                if not repro_path.exists():
                    repro_path.parent.mkdir(parents=True, exist_ok=True)
                    repro_path.write_text(cand_repro, encoding="utf-8")
                    workspace.register_temp_test(repro_rel)
                    rc_base, out_base, err_base = workspace.run_cargo_test(test_target="test_agentless_repro", timeout=180)
                    workspace.remove_temp_tests()
                    # A valid reproducer compiles and fails on the unpatched repository.
                    combined_base = out_base + "\n" + err_base
                    if rc_base != 0 and ("test result: FAILED" in combined_base or "panicked at" in combined_base):
                        repro_code = cand_repro
        except Exception:
            workspace.remove_temp_tests()

    for cand in unique_by_norm.values():
        workspace.apply_file_map(cand["mod_map"])
        ok_compile, _ = workspace.run_cargo_check(timeout=180)
        cand["compiles"] = ok_compile
        if not ok_compile:
            continue

        rc_lib, out_lib, err_lib = workspace.run_cargo_test(lib=True, timeout=180)
        new_failures = _parse_failed_tests(out_lib + "\n" + err_lib) - baseline_failed
        cand["regression_ok"] = (rc_lib == 0 or (baseline_rc != 0 and not new_failures))

        if repro_code:
            repro_path = workspace.resolve_path(repro_rel)
            repro_path.parent.mkdir(parents=True, exist_ok=True)
            repro_path.write_text(repro_code, encoding="utf-8")
            workspace.register_temp_test(repro_rel)
            rc_rep, out_rep, _ = workspace.run_cargo_test(test_target="test_agentless_repro", timeout=180)
            workspace.remove_temp_tests()
            cand["repro_passed"] = (rc_rep == 0 and "test result: ok" in out_rep)

    workspace.reset_to_base()

    def _rank_key(cand: dict[str, Any]):
        norm = cand["normalized"]
        comp = bool(cand["compiles"])
        repro = bool(cand["repro_passed"])
        reg = bool(cand["regression_ok"])
        tier = (
            3
            if (comp and repro and reg)
            else 2
            if (comp and reg)
            else 1
            if comp
            else 0
        )
        return (tier, votes[norm], -cand["index"])

    best = max(unique_by_norm.values(), key=_rank_key)
    if trace:
        trace.record(
            "agentless_rerank",
            num_candidates=len(candidates),
            num_unique=len(unique_by_norm),
            selected_index=best["index"],
            compiles=best["compiles"],
            repro_passed=best["repro_passed"],
            regression_ok=best["regression_ok"],
            votes=votes[best["normalized"]],
        )
    return best["patch"]


def _find_file_entry(structure: dict[str, Any], rel_path: str) -> dict[str, Any]:
    cursor = structure
    for part in rel_path.split("/"):
        if isinstance(cursor, dict) and part in cursor:
            cursor = cursor[part]
        else:
            return {}
    return cursor if isinstance(cursor, dict) else {}
