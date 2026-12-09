"""SpecRover (AutoCodeRover-v2) Rust multi-agent workflow: Reproducer -> Search+Proxy -> Patch -> Reviewer -> Validation."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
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
_BACKEND = _load_mod("specrover_rust_search_backend", Path(__file__).with_name("rust_search_backend.py"))
RustSearchBackend = _BACKEND.RustSearchBackend
BugLocation = _BACKEND.BugLocation

SEARCH_SYSTEM_PROMPT = """You are a software developer maintaining a large Rust project.
You are working on an issue submitted to your project.
The issue contains a description marked between <issue> and </issue>.
Your task is to invoke search API calls to gather sufficient code context for resolving the issue.
The collected context will later be sent to your colleague for writing a patch.
Do not worry about test files or writing tests; you are only interested in crafting a patch."""

SEARCH_SELECT_PROMPT = """Based on the files, structs/traits/impls, functions, and code statements from the issue, you can use the following search APIs:
- search_class(class_name: str): Search for a struct/enum/trait/impl/mod in the codebase.
- search_class_in_file(class_name: str, file_name: str): Search for a struct/enum/trait/impl/mod in a given file.
- search_method_in_file(method_name: str, file_path: str): Search for a function/method in a given file.
- search_method_in_class(method_name: str, class_name: str): Search for a method inside a struct/trait/impl.
- search_method(method_name: str): Search for a function/method in the entire codebase.
- search_code(code_str: str): Search for a code snippet in the entire codebase.
- search_code_in_file(code_str: str, file_path: str): Search for a code snippet in a given file.
- get_code_around_line(file_path: str, line_number: int, window_size: int): Get lines around `line_number`.

You must give concrete arguments when invoking API calls. Now analyze the issue and select necessary APIs to gather context."""

SEARCH_ANALYZE_PROMPT = """Analyze the collected context:
1. What does this part of the code do?
2. What is the relationship between this part of the code and the bug?
3. Given the issue description, what would be the intended behavior of this part of the code?"""

SEARCH_DECIDE_PROMPT = """Based on your analysis, answer below:
1. do we need more context: construct search API calls. If you don't need more context, LEAVE THIS EMPTY.
2. where are bug locations: buggy files, structs/traits/impls, and functions/methods, along with the intended behavior of the code at each location in order to resolve the issue. If you still need more context, LEAVE THIS EMPTY."""

PROXY_PROMPT = """You are a helpful assistant that extracts API calls and bug locations into JSON format.
1. Extract search API calls into `"API_calls"` (empty list if none).
2. Extract bug locations into `"bug_locations"` (empty list if still searching).

Allowed API calls (exact argument counts):
search_method_in_class(method_name, class_name)
search_method_in_file(method_name, file_path)
search_method(method_name)
search_class_in_file(class_name, file_name)
search_class(class_name)
search_code_in_file(code_str, file_path)
search_code(code_str)
get_code_around_line(file_path, line_number, window_size)

Respond ONLY with valid JSON:
{
  "API_calls": ["search_method(\"foo\")"],
  "bug_locations": [
    {"file": "src/lib.rs", "class": "MyStruct", "method": "bar", "intended_behavior": "Should handle ..."}
  ]
}"""

PATCH_SYSTEM_PROMPT = """You are a software developer maintaining a large Rust project.
Another developer has already collected code context and inferred the intended behavior for the issue.
Your task is to write a minimal, idiomatic Rust patch that resolves this issue.
Do not make changes to existing test files or Cargo.lock.
In your <original> and <patched> blocks, DO NOT include leading line numbers."""

PATCH_USER_PROMPT = """Write a patch for the issue based on the relevant code context and intended behavior specifications.
First explain your reasoning, then return modifications in the exact format below:

# modification 1
```
<file>path/to/file.rs</file>
<original>exact contiguous original lines without line numbers</original>
<patched>updated lines without line numbers</patched>
```

NOTE:
- Inside `<original>` and `</original>`, provide exact contiguous code from the file without line-number prefixes.
- Do not modify test files or Cargo.lock."""

REPRODUCER_SYSTEM_PROMPT = "You are an experienced Rust software engineer responsible for reproducing given issues."

REVIEWER_SYSTEM_PROMPT = """You are an experienced software engineer responsible for maintaining a Rust project.
An issue has been submitted.
Engineer A has written a reproduction test for the issue.
Engineer B has written a patch for the issue.
Your task is to decide whether the created patch resolves the issue.
NOTE: both the test and the patch may be wrong."""

SELECTOR_SYSTEM_PROMPT = (
    "You are a pull request reviewer. Choose the one patch from multiple candidates that actually resolves the given Rust issue."
)


@dataclass
class ReproResult:
    reproduced: bool
    returncode: int
    stdout: str
    stderr: str


@dataclass
class PatchEdit:
    filename: str
    before: str
    after: str


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if raw.startswith("```"):
        m = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.DOTALL)
        if m:
            raw = m.group(1).strip()
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(0))
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _parse_api_invocation(call_str: str) -> tuple[str, list[Any]] | None:
    try:
        tree = ast.parse(call_str.strip(), mode="eval")
        if not isinstance(tree.body, ast.Call) or not isinstance(tree.body.func, ast.Name):
            return None
        args = [ast.literal_eval(a) for a in tree.body.args]
        return tree.body.func.id, args
    except Exception:
        return None


def parse_specrover_edits(chat_string: str) -> list[PatchEdit]:
    """Parse SpecRover `<file>...</file><original>...</original><patched>...</patched>` blocks."""
    edits: list[PatchEdit] = []
    # Match across whole response or inside fenced blocks
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\r?\n(.*?)```", chat_string or "", flags=re.DOTALL)
    targets = blocks if blocks else [chat_string or ""]
    file_re = re.compile(r"<file>(.*?)</file>", re.DOTALL)
    orig_re = re.compile(r"<original>(.*?)</original>", re.DOTALL)
    patch_re = re.compile(r"<patched>(.*?)</patched>", re.DOTALL)
    for chunk in targets:
        files = file_re.findall(chunk)
        origs = orig_re.findall(chunk)
        patcheds = patch_re.findall(chunk)
        for f, o, p in zip(files, origs, patcheds):
            clean_f = f.strip("`'\" \t\r\n").lstrip("./")
            edits.append(PatchEdit(clean_f, o.strip("\r\n"), p.strip("\r\n")))
    return edits


def apply_specrover_edits(workspace: Any, edits: list[PatchEdit]) -> dict[str, str]:
    """Apply SpecRover edits cleanly to base files (exact or indentation-tolerant match)."""
    updated: dict[str, str] = {}
    for edit in edits:
        rel = _CONSTRAINTS.normalize_repo_rel_path(edit.filename)
        if not rel or _CONSTRAINTS.is_prohibited_path(rel):
            continue
        if rel in updated:
            content = updated[rel]
        else:
            raw_bytes = workspace.read_original_bytes(Path(rel))
            if raw_bytes is None:
                try:
                    tpath = workspace.resolve_path(rel)
                except ValueError:
                    continue
                if not tpath.is_file():
                    continue
                content = tpath.read_text(encoding="utf-8", errors="replace")
            else:
                content = raw_bytes.decode("utf-8", errors="replace")

        if not edit.before:
            continue
        if edit.before in content:
            updated[rel] = content.replace(edit.before, edit.after, 1)
            continue
        # Stripped-whitespace line match (matching SpecRover's patch_utils tolerance)
        orig_lines = content.splitlines()
        before_lines = edit.before.splitlines()
        cleaned_orig = [ln.strip() for ln in orig_lines]
        cleaned_before = [ln.strip() for ln in before_lines]
        match_idx = -1
        for i in range(len(cleaned_orig) - len(cleaned_before) + 1):
            if cleaned_orig[i : i + len(cleaned_before)] == cleaned_before:
                match_idx = i
                break
        if match_idx < 0:
            continue
        first_orig = orig_lines[match_idx]
        first_before = before_lines[0]
        if first_before and first_before in first_orig:
            indent = first_orig[: first_orig.index(first_before)]
            after_lines = [indent + ln if ln.strip() else ln for ln in edit.after.splitlines()]
        else:
            after_lines = edit.after.splitlines()
        trailing = "\n" if content.endswith("\n") else ""
        new_lines = orig_lines[:match_idx] + after_lines + orig_lines[match_idx + len(before_lines) :]
        updated[rel] = "\n".join(new_lines) + trailing
    return updated


def _call_chat(
    *,
    model: str,
    api_key: str,
    base_url: str | None,
    client: Any,
    trace: Any,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    json_mode: bool = False,
) -> str:
    kwargs: dict[str, Any] = {}
    if json_mode:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=resolve_llm_timeout(base_url),
        max_retries=3,
        http_client=client,
        **kwargs,
    )
    lc_msgs = []
    for m in messages:
        role = m["role"]
        if role == "system":
            lc_msgs.append(SystemMessage(content=m["content"]))
        elif role == "assistant":
            lc_msgs.append(AIMessage(content=m["content"]))
        else:
            lc_msgs.append(HumanMessage(content=m["content"]))
    try:
        resp = llm.invoke(lc_msgs, config={"callbacks": [trace]} if trace else None)
    except Exception:
        if json_mode:
            # Fallback for OpenAI-compatible proxies that reject response_format
            llm_plain = ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                timeout=resolve_llm_timeout(base_url),
                max_retries=3,
                http_client=client,
            )
            resp = llm_plain.invoke(lc_msgs, config={"callbacks": [trace]} if trace else None)
        else:
            raise
    content = getattr(resp, "content", "")
    return content if isinstance(content, str) else str(content)


def _remaining(client: Any) -> int:
    rem = getattr(client, "remaining_calls", None)
    return rem if isinstance(rem, int) else 999


def _collect_cargo_header(workspace: Any) -> str:
    chunks = []
    for p in sorted(workspace.root.rglob("Cargo.toml")):
        rel = p.relative_to(workspace.root).as_posix()
        if "target/" in rel or ".cargo/" in rel:
            continue
        try:
            chunks.append(f"--- {rel} ---\n" + "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[:35]))
        except OSError:
            pass
        if len(chunks) >= 3:
            break
    return "\n".join(chunks)


def _run_reproducer_test(workspace: Any, test_code: str, *, rel_path: str = "tests/test_specrover_repro.rs") -> ReproResult:
    target_name = Path(rel_path).stem
    tpath = workspace.resolve_path(rel_path)
    tpath.parent.mkdir(parents=True, exist_ok=True)
    tpath.write_text(test_code, encoding="utf-8")
    workspace.register_temp_test(rel_path)
    try:
        rc, out, err = workspace.run_cargo_test(test_target=target_name, timeout=180)
        combined = out + "\n" + err
        reproduced = rc != 0 and ("test result: FAILED" in combined or "panicked at" in combined)
        return ReproResult(reproduced=reproduced, returncode=rc, stdout=out[-4000:], stderr=err[-4000:])
    finally:
        workspace.remove_temp_tests()


def _extract_rust_block(text: str) -> str | None:
    blocks = re.findall(r"```(?:rust)?\r?\n(.*?)```", text or "", flags=re.DOTALL)
    if len(blocks) >= 1 and blocks[0].strip():
        return blocks[0].strip()
    return None


def _parse_failed_tests(output: str) -> set[str]:
    return set(re.findall(r"^test (.+?) \.\.\. FAILED\s*$", output or "", re.MULTILINE))


def run_specrover_workflow(
    *,
    workspace: Any,
    issue: str,
    model: str,
    api_key: str,
    base_url: str | None,
    client: Any,
    trace: Any = None,
    max_search_rounds: int = 5,
    max_review_rounds: int = 3,
) -> str:
    """Execute SpecRover (Reproducer -> Search+Proxy -> Patch -> Reviewer -> Validation/Selection)."""
    backend = RustSearchBackend(workspace.root)
    cargo_header = _collect_cargo_header(workspace)
    best_patch = ""
    candidate_patches: list[dict[str, Any]] = []

    def _call(msgs, *, temp=0.2, json_mode=False):
        return _call_chat(
            model=model,
            api_key=api_key,
            base_url=base_url,
            client=client,
            trace=trace,
            messages=msgs,
            temperature=temp,
            json_mode=json_mode,
        )

    # 1. SpecRover TestAgent (Reproducer)
    repro_code: str | None = None
    orig_repro: ReproResult | None = None
    repro_feedback_msgs: list[str] = []
    if _remaining(client) >= 8:
        try:
            guard_raw = _call(
                [
                    {"role": "system", "content": REPRODUCER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Here is an issue:\n\n{issue}"},
                    {
                        "role": "user",
                        "content": (
                            'Tell me whether the issue contains enough information for a reproduction test. '
                            'Respond with JSON: {"has-reproducible-example": true/false}.'
                        ),
                    },
                ],
                temp=0.0,
                json_mode=True,
            )
            guard_data = _extract_json_obj(guard_raw) or {}
            if guard_data.get("has-reproducible-example") is True:
                for attempt in range(2):
                    if _remaining(client) < 6:
                        break
                    repro_msgs = [
                        {"role": "system", "content": REPRODUCER_SYSTEM_PROMPT},
                        {"role": "user", "content": f"Here is an issue:\n\n{issue}\n\nCrate Cargo.toml:\n{cargo_header}"},
                    ]
                    for fb in repro_feedback_msgs:
                        repro_msgs.append({"role": "user", "content": fb})
                    repro_msgs.append(
                        {
                            "role": "user",
                            "content": (
                                "Write a standalone Rust integration test file (`tests/test_specrover_repro.rs`) "
                                "with `#[test]` functions that FAIL on the buggy code and PASS once fixed. "
                                "Wrap the complete file in ```rust...```."
                            ),
                        }
                    )
                    resp = _call(repro_msgs, temp=0.2)
                    cand_code = _extract_rust_block(resp)
                    if not cand_code:
                        continue
                    res = _run_reproducer_test(workspace, cand_code)
                    if res.reproduced:
                        repro_code = cand_code
                        orig_repro = res
                        break
                    repro_feedback_msgs.append(
                        f"Attempt {attempt + 1} did not reproduce the bug (exit={res.returncode}).\n"
                        f"stdout:\n{res.stdout[-1200:]}\nstderr:\n{res.stderr[-1200:]}"
                    )
        except RuntimeError as exc:
            if "Model API call limit reached" in str(exc):
                return ""
            raise

    if trace:
        trace.record("specrover_reproducer", reproduced=bool(repro_code))

    # 2. SpecRover SearchAgent + ProxyAgent (Context Retrieval + Intent Inference)
    search_msgs = [
        {"role": "system", "content": SEARCH_SYSTEM_PROMPT},
        {"role": "user", "content": f"<issue>\n{issue}\n</issue>"},
    ]
    if orig_repro is not None:
        search_msgs.append(
            {
                "role": "user",
                "content": (
                    "A reproduction test was executed against the buggy repository with output:\n"
                    f"stdout:\n{orig_repro.stdout[-1500:]}\nstderr:\n{orig_repro.stderr[-1500:]}"
                ),
            }
        )
    search_msgs.append({"role": "user", "content": SEARCH_SELECT_PROMPT})

    bug_locations: list[BugLocation] = []
    for round_no in range(max_search_rounds):
        if _remaining(client) <= 4:
            break
        try:
            search_resp = _call(search_msgs, temp=0.2)
            search_msgs.append({"role": "assistant", "content": search_resp})

            proxy_raw = _call(
                [{"role": "system", "content": PROXY_PROMPT}, {"role": "user", "content": search_resp}],
                temp=0.0,
                json_mode=True,
            )
            proxy_data = _extract_json_obj(proxy_raw)
        except RuntimeError as exc:
            if "Model API call limit reached" in str(exc):
                return ""
            raise

        if not proxy_data:
            search_msgs.append(
                {"role": "user", "content": "The search API calls seemed invalid. Check argument counts and try again."}
            )
            continue

        api_calls = proxy_data.get("API_calls") or []
        raw_locs = proxy_data.get("bug_locations") or []

        if raw_locs and not api_calls:
            resolved = backend.resolve_bug_locations(raw_locs)
            if resolved:
                bug_locations = resolved
                break
            search_msgs.append(
                {
                    "role": "user",
                    "content": "Failed to retrieve code from those bug_locations. Check file/symbol names or issue more search API calls.",
                }
            )
            continue

        if not api_calls:
            search_msgs.append({"role": "user", "content": SEARCH_DECIDE_PROMPT})
            continue

        collated = []
        for call_str in api_calls[:8]:
            parsed = _parse_api_invocation(str(call_str))
            if not parsed:
                collated.append(f"Result of `{call_str}`: Invalid API syntax.")
                continue
            fname, fargs = parsed
            fn = getattr(backend, fname, None)
            if fn is None:
                collated.append(f"Result of `{call_str}`: Unknown search API `{fname}`.")
                continue
            try:
                res_str, _, _ = fn(*fargs)
            except Exception as exc:
                res_str = f"Error invoking {fname}: {exc}"
            collated.append(f"Result of `{call_str}`:\n{res_str}")

        search_msgs.append({"role": "user", "content": "\n\n".join(collated) + "\n\n" + SEARCH_ANALYZE_PROMPT})
        if _remaining(client) <= 4:
            break
        try:
            analysis = _call(search_msgs, temp=0.2)
            search_msgs.append({"role": "assistant", "content": analysis})
            search_msgs.append({"role": "user", "content": SEARCH_DECIDE_PROMPT})
        except RuntimeError as exc:
            if "Model API call limit reached" in str(exc):
                return ""
            raise

    if trace:
        trace.record("specrover_search", num_bug_locations=len(bug_locations))

    # 3. SpecRover PatchAgent + ReviewerAgent + Regression Validation
    baseline_rc, baseline_out, baseline_err = workspace.run_cargo_test(lib=True, timeout=180)
    baseline_failed = _parse_failed_tests(baseline_out + "\n" + baseline_err)

    def _build_patch_thread(feedback_history: list[tuple[str, str]]) -> list[dict[str, str]]:
        if bug_locations:
            loc_str = "\n\n".join(bl.to_str(workspace.root) for bl in bug_locations)
            msgs = [
                {"role": "system", "content": PATCH_SYSTEM_PROMPT},
                {"role": "user", "content": f"Here is the issue:\n<issue>\n{issue}\n</issue>"},
                {"role": "user", "content": f"Collected bug locations and intended behavior:\n{loc_str}"},
            ]
        else:
            msgs = [{"role": "system", "content": PATCH_SYSTEM_PROMPT}] + search_msgs[1:]
        for prev_resp, fb in feedback_history:
            msgs.append({"role": "assistant", "content": prev_resp})
            msgs.append({"role": "user", "content": fb})
        msgs.append({"role": "user", "content": PATCH_USER_PROMPT})
        return msgs

    patch_feedback_history: list[tuple[str, str]] = []
    reviewer_approved_patch: str | None = None

    for round_idx in range(max_review_rounds):
        if _remaining(client) <= 0:
            break
        try:
            patch_resp = _call(_build_patch_thread(patch_feedback_history), temp=0.2)
        except RuntimeError as exc:
            if "Model API call limit reached" in str(exc):
                break
            raise

        edits = parse_specrover_edits(patch_resp)
        mod_map = apply_specrover_edits(workspace, edits) if edits else {}
        if not mod_map:
            patch_feedback_history.append(
                (patch_resp, "Your edit could not be applied to the repository. Ensure `<file>`, `<original>`, and `<patched>` match verbatim.")
            )
            continue

        workspace.apply_file_map(mod_map)
        patch_diff = workspace.extract_clean_patch()
        if not patch_diff.strip():
            patch_feedback_history.append((patch_resp, "The generated diff was empty or targeted prohibited files."))
            continue
        best_patch = best_patch or patch_diff

        compiles, compile_msg = workspace.run_cargo_check(timeout=180)
        rc_lib, out_lib, err_lib = (workspace.run_cargo_test(lib=True, timeout=180) if compiles else (1, "", ""))
        new_failures = _parse_failed_tests(out_lib + "\n" + err_lib) - baseline_failed
        regression_ok = compiles and (rc_lib == 0 or (baseline_rc != 0 and not new_failures))
        candidate_patches.append(
            {
                "index": round_idx,
                "patch": patch_diff,
                "compiles": compiles,
                "regression_ok": regression_ok,
                "approved": False,
            }
        )

        # SpecRover ReviewerAgent gate when a reproducer exists
        if repro_code and orig_repro is not None and _remaining(client) >= 1:
            patched_repro = _run_reproducer_test(workspace, repro_code)
            try:
                review_raw = _call(
                    [
                        {"role": "system", "content": REVIEWER_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Issue:\n{issue}\n\n"
                                f"Reproduction test:\n```rust\n{repro_code}\n```\n"
                                f"Original test result (rc={orig_repro.returncode}):\nstdout:\n{orig_repro.stdout[-1200:]}\nstderr:\n{orig_repro.stderr[-1200:]}\n\n"
                                f"Candidate patch:\n```diff\n{patch_diff[:8000]}\n```\n"
                                f"Patched test result (rc={patched_repro.returncode}):\nstdout:\n{patched_repro.stdout[-1200:]}\nstderr:\n{patched_repro.stderr[-1200:]}\n\n"
                                'Return JSON: {"patch-correct": "yes/no", "patch-analysis": "...", "patch-advice": "...", '
                                '"test-correct": "yes/no", "test-analysis": "...", "test-advice": "..."}'
                            ),
                        },
                    ],
                    temp=0.0,
                    json_mode=True,
                )
                review = _extract_json_obj(review_raw) or {}
            except RuntimeError as exc:
                if "Model API call limit reached" in str(exc):
                    break
                raise

            patch_ok = str(review.get("patch-correct", "")).strip().lower() == "yes"
            test_ok = str(review.get("test-correct", "")).strip().lower() == "yes"
            if patch_ok and regression_ok:
                candidate_patches[-1]["approved"] = True
                reviewer_approved_patch = patch_diff
                break

            if not test_ok and review.get("test-advice") and _remaining(client) >= 3:
                try:
                    refined_resp = _call(
                        [
                            {"role": "system", "content": REPRODUCER_SYSTEM_PROMPT},
                            {"role": "user", "content": f"Issue:\n{issue}\n\nPrevious test:\n```rust\n{repro_code}\n```"},
                            {"role": "user", "content": f"Reviewer feedback on test: {review.get('test-analysis', '')}\nAdvice: {review.get('test-advice', '')}\nPlease write an improved `tests/test_specrover_repro.rs` wrapped in ```rust...```."},
                        ],
                        temp=0.2,
                    )
                    refined_code = _extract_rust_block(refined_resp)
                    if refined_code:
                        workspace.reset_to_base()
                        refined_orig = _run_reproducer_test(workspace, refined_code)
                        if refined_orig.reproduced:
                            repro_code = refined_code
                            orig_repro = refined_orig
                except Exception:
                    pass

            fb_parts = []
            if not compiles:
                fb_parts.append(f"Cargo check failed:\n{compile_msg[-1500:]}")
            elif not regression_ok:
                fb_parts.append(f"Existing unit tests regressed: {sorted(new_failures)}")
            if not patch_ok:
                fb_parts.append(
                    f"Reviewer rejected the patch:\nAnalysis: {review.get('patch-analysis', '')}\nAdvice: {review.get('patch-advice', '')}"
                )
            patch_feedback_history.append((patch_resp, "\n\n".join(fb_parts) or "Please refine the patch."))
        else:
            if regression_ok:
                reviewer_approved_patch = patch_diff
                break
            err_hint = compile_msg[-1500:] if not compiles else f"Regressed tests: {sorted(new_failures)}"
            patch_feedback_history.append((patch_resp, f"Validation failed:\n{err_hint}"))

    workspace.reset_to_base()
    if reviewer_approved_patch:
        return reviewer_approved_patch
    if not candidate_patches:
        return best_patch

    # SpecRover SelectAgent fallback over valid candidates
    pool = [c for c in candidate_patches if c["regression_ok"]] or [c for c in candidate_patches if c["compiles"]] or candidate_patches
    if len(pool) > 1 and _remaining(client) >= 1:
        try:
            choices_txt = "\n\n".join(f"Patch {i + 1}:\n```diff\n{c['patch'][:4000]}\n```" for i, c in enumerate(pool))
            sel_raw = _call(
                [
                    {"role": "system", "content": SELECTOR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Issue:\n<issue>\n{issue}\n</issue>\n\n{choices_txt}\n\n"
                            'Choose the patch number that best resolves the issue with minimal changes. '
                            'Respond with JSON: {"patch_number": 1, "reason": "..."}.'
                        ),
                    },
                ],
                temp=0.0,
                json_mode=True,
            )
            sel = _extract_json_obj(sel_raw) or {}
            idx = int(sel.get("patch_number", 1)) - 1
            if 0 <= idx < len(pool):
                return pool[idx]["patch"]
        except Exception:
            pass
    return pool[-1]["patch"]
