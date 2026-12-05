"""Run targeted Cargo tests in the isolated repair checkout."""

import json
import os
import re
import signal
import subprocess
import sys

from langchain_core.tools import tool

_ORIGINAL_SUBPROCESS_RUN = subprocess.run


def _run_test_process(command, cwd, timeout, env):
    """Execute cargo test in a dedicated process session on POSIX to kill orphaned children on timeout."""
    if subprocess.run is not _ORIGINAL_SUBPROCESS_RUN:
        return subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout, env=env)
    if sys.platform != "win32":
        proc = subprocess.Popen(
            command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", env=env,
            start_new_session=True,
        )
        try:
            stdout_text, stderr_text = proc.communicate(timeout=timeout)
            return subprocess.CompletedProcess(command, proc.returncode, stdout_text, stderr_text)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                pass
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
            raise exc
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout, env=env)




def _extract_project_backtrace(test_output: str) -> str:
    """Extract and format repository-local frames from a panic stack backtrace."""
    if "stack backtrace:" not in test_output and "panicked at" not in test_output:
        return ""
    lines = test_output.splitlines()
    in_trace = False
    project_frames = []
    current_fn = ""
    for line in lines:
        if "stack backtrace:" in line:
            in_trace = True
            continue
        if in_trace:
            if not line.strip() or line.startswith("test result:"):
                in_trace = False
                continue
            m_fn = re.match(r"^\s*\d+:\s*(.+)$", line)
            if m_fn:
                current_fn = m_fn.group(1).strip()
            elif "at " in line and ("./src/" in line or "src/" in line or "tests/" in line):
                loc = line.strip().removeprefix("at ")
                if not any(pkg in loc for pkg in ("/rustc/", "/.cargo/", "/library/core/", "/library/std/", "/library/alloc/")):
                    frame_desc = f"{loc} (in {current_fn})" if current_fn else loc
                    if frame_desc not in project_frames:
                        project_frames.append(frame_desc)
    if project_frames:
        return "\n[Panic backtrace in project code]:\n" + "\n".join(f"  -> {f}" for f in project_frames[:8])
    return ""

def _compact_test_output(test_output: str, limit: int = 16000) -> tuple[str, bool]:
    """Keep failure stdout blocks and panic lines when truncating long test output."""
    if len(test_output) <= limit:
        return test_output, False
    tail_budget = limit // 2
    head_region = test_output[:-tail_budget]
    excerpts = []
    for match in re.finditer(r"(?ms)^failures:\r?\n.*?(?=^test result:|\Z)", head_region):
        block = match.group(0).strip()
        if block and block not in excerpts:
            excerpts.append(block)
    if not excerpts:
        lines = [
            line for line in head_region.splitlines()
            if ("FAILED" in line or "panicked at" in line or line.startswith("test result:"))
        ]
        if lines:
            excerpts.append("\n".join(lines))
    if not excerpts:
        return test_output[-limit:], True
    marker = "\n...[intermediate test output omitted]...\n"
    pinned_budget = limit - tail_budget - len(marker)
    pinned = "\n\n".join(excerpts)[:pinned_budget]
    remaining = max(0, limit - len(pinned) - len(marker))
    return pinned + marker + test_output[-remaining:], True


def _extract_test_failure_details(test_output: str, stderr: str = "", failed_target: str = "") -> list[dict]:
    """Extract evidence emitted by libtest, before its output is compacted."""
    details = []
    header = re.compile(r"(?m)^---- (.+?) stdout ----\s*$")
    matches = list(header.finditer(test_output))
    for index, match in enumerate(matches[:10]):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(test_output)
        block = test_output[match.end():end]
        boundary = re.search(r"(?m)^(?:failures:|test result:|running \d+ tests?)\s*", block)
        if boundary:
            block = block[:boundary.start()]
        block = block.strip()
        actual = re.search(r"(?m)^\s*panic message:\s*(.*)$", block)
        expected = re.search(r"(?m)^\s*expected substring:\s*(.*)$", block)
        if expected:
            kind = "panic_message_mismatch"
        elif "test did not panic as expected" in block:
            kind = "expected_panic_not_observed"
        elif "panicked at" in block:
            kind = "unexpected_panic"
        else:
            kind = "test_failure"
        entry = {"test": match.group(1), "kind": kind, "output": block[:4000]}
        if len(block) > 4000:
            entry["output_truncated"] = True
        if actual:
            entry["actual_panic_message"] = actual.group(1).strip()[:2000]
        if expected:
            entry["expected_panic_substring"] = expected.group(1).strip()[:2000]
        details.append(entry)
    if not details and (stderr or test_output):
        combined = f"{test_output}\n{stderr}"
        abort_re = re.compile(
            r"(?:has overflowed its stack|fatal runtime error|SIGABRT|SIGSEGV|SIGKILL|memory allocation of \d+ bytes failed|process didn't exit successfully)",
            re.IGNORECASE,
        )
        lines = combined.splitlines()
        abort_idx = [i for i, ln in enumerate(lines) if abort_re.search(ln)]
        if abort_idx:
            start = max(0, abort_idx[0] - 2)
            end = min(len(lines), abort_idx[-1] + 4)
            excerpt = "\n".join(lines[start:end]).strip()[:2000]
            details.append({"test": failed_target or "<process>", "kind": "runtime_abort", "output": excerpt})
    return details


def _clean_cargo_stderr(stderr: str, max_chars: int = 2000) -> str:
    if not stderr:
        return ""
    lines = stderr.splitlines()
    filtered = [
        line for line in lines
        if not re.match(r"^\s*(?:Compiling|Checking|Downloading|Downloaded|Updating|Fresh|Locking)\s+", line)
    ]
    cleaned = "\n".join(filtered).strip()
    if not cleaned:
        cleaned = "\n".join(lines[-6:]).strip()
    return cleaned[-max_chars:]


def _compact_diagnostics(diagnostics, max_warnings=10, max_errors=12):
    non_summary = [
        d for d in diagnostics
        if d.get("code") or d.get("spans") or not any(
            p in (d.get("message") or "").lower()
            for p in ("aborting due to", "warning emitted", "warnings emitted", "previous error")
        )
    ]
    items = non_summary if non_summary else list(diagnostics)
    has_errors = any(d.get("level") == "error" for d in items)
    if has_errors:
        items = [d for d in items if d.get("level") == "error"] + [d for d in items if d.get("level") != "error"]
    warning_budget = min(max_warnings, 5) if has_errors else max_warnings
    error_count = 0
    warning_count = 0
    kept = []
    omitted = 0
    seen_exact = set()
    for diag in items:
        spans = diag.get("spans") or []
        first_span = spans[0] if spans else {}
        exact_key = (
            diag.get("level"),
            diag.get("code"),
            diag.get("message") or "",
            first_span.get("file_name") or "",
            first_span.get("line_start"),
            first_span.get("column_start"),
        )
        if exact_key in seen_exact:
            omitted += 1
            continue
        seen_exact.add(exact_key)
        if diag.get("level") == "error":
            if error_count < max_errors:
                kept.append(diag)
                error_count += 1
            else:
                omitted += 1
        else:
            if warning_count < warning_budget:
                kept.append(diag)
                warning_count += 1
            else:
                omitted += 1
    return kept, omitted


def make_cargo_test_tool(
    root,
    resolve_path,
    simplify_diagnostic,
    on_start=None,
    on_success=None,
    synchronize=None,
    on_failure=None,
    env=None,
    compact_fn=None,
    enrich_diagnostics=None,
    on_test_feedback=None,
    is_untouched_test_only=None,
    check_fn=None,
):
    if synchronize is None:
        synchronize = lambda function: function
    compact_diag = compact_fn or _compact_diagnostics

    def _invoke_on_success(token, **kwargs):
        if not on_success:
            return
        try:
            on_success(token, **kwargs)
        except TypeError:
            legacy_keys = (
                "manifest_path", "package", "test_target", "test_filter",
                "lib", "bin_target", "tests", "passed_tests", "ignored_tests",
            )
            try:
                on_success(token, **{k: kwargs[k] for k in legacy_keys if k in kwargs})
            except TypeError:
                on_success(
                    token,
                    kwargs["manifest_path"],
                    kwargs["package"],
                    kwargs["test_target"],
                    kwargs["test_filter"],
                    kwargs["lib"],
                    kwargs["bin_target"],
                )

    def _invoke_on_failure(token, **kwargs):
        if not on_failure:
            return
        try:
            on_failure(token, **kwargs)
        except TypeError:
            legacy_keys = (
                "manifest_path", "package", "test_target", "test_filter",
                "lib", "bin_target", "tests", "executed", "failures",
                "returncode", "failed_target", "compile_errors",
            )
            try:
                on_failure(token, **{k: kwargs[k] for k in legacy_keys if k in kwargs})
            except TypeError:
                on_failure(token)

    @tool
    @synchronize
    def cargo_test(manifest_path: str = "Cargo.toml", package: str = "",
                   test_target: str = "", test_filter: str = "", features: list[str] | None = None,
                   all_features: bool = False, no_default_features: bool = False,
                   target: str = "", timeout: int = 300, lib: bool = False,
                   bin_target: str = "", tests: bool = False, no_run: bool = False,
                   doc: bool = False, check_only: bool = False, all_targets: bool = False) -> str:
        """Run Cargo tests (`test_target`, `lib`, `bin_target`, `tests`, or `doc`) or `check_only=True` for `cargo check` diagnostics. Returns JSON."""
        if check_only:
            if check_fn is None:
                return json.dumps({"status": "error", "exit_code": None, "error": "check_only requires cargo_check support"})
            return check_fn(
                manifest_path=manifest_path,
                package=package,
                features=features,
                all_features=all_features,
                no_default_features=no_default_features,
                target=target,
                tests=tests,
                all_targets=all_targets,
            )
        token = on_start() if on_start else None
        try:
            manifest = resolve_path(manifest_path)
            if not manifest.is_file() or manifest.name != "Cargo.toml":
                raise ValueError("manifest_path must point to a Cargo.toml file in the working copy")
            if not 1 <= timeout <= 1800:
                raise ValueError("timeout must be between 1 and 1800 seconds")
            if sum(bool(value) for value in (test_target, lib, bin_target, tests, doc)) > 1:
                raise ValueError("select only one of test_target, lib, bin_target, tests, and doc")
            if any(not f or f.startswith('-') or ',' in f or any(c.isspace() for c in f) for f in (features or [])):
                raise ValueError("features must contain individual nonempty feature names")
            if test_filter.startswith('-'):
                raise ValueError("test_filter must not start with a dash")
            command = ["cargo", "test", "--message-format=json", "--manifest-path", str(manifest)]
            if (root / "Cargo.lock").is_file() or (manifest.parent / "Cargo.lock").is_file():
                command.append("--locked")
            if package:
                command.append("--package=" + package)
            if test_target:
                command.append("--test=" + test_target)
                command.append("--no-fail-fast")
            if lib:
                command.append("--lib")
            if bin_target:
                command.append("--bin=" + bin_target)
            if tests:
                command.append("--tests")
                command.append("--no-fail-fast")
            if doc:
                command.append("--doc")
            if no_run:
                command.append("--no-run")
            if features:
                command.append("--features=" + ",".join(features))
            if all_features:
                command.append("--all-features")
            if no_default_features:
                command.append("--no-default-features")
            if target:
                command.append("--target=" + target)
            if test_filter:
                command.append(test_filter)
            test_env = dict(env) if env is not None else os.environ.copy()
            test_env.setdefault("RUST_BACKTRACE", "1")
            result = _run_test_process(command, cwd=root, timeout=timeout, env=test_env)
            diagnostics, output = [], []
            for line in result.stdout.splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    output.append(line)
                    continue
                if isinstance(item, dict) and item.get("reason") == "compiler-message" and isinstance(item.get("message"), dict):
                    diagnostics.append(simplify_diagnostic(item["message"]))
                elif not isinstance(item, dict) or "reason" not in item:
                    output.append(line)
            test_output = "\n".join(output)
            failures = [re.sub(r" - should panic$", "", name) for name in
                        re.findall(r"^test (.+?) \.\.\. FAILED\s*$", test_output, re.MULTILINE)]
            passed_tests = [re.sub(r" - should panic$", "", name) for name in
                            re.findall(r"^test (.+?) \.\.\. ok\s*$", test_output, re.MULTILINE)]
            failed_target_match = re.search(r"--test(?:=|\s+)([\w-]+)", result.stderr)
            failed_target = failed_target_match.group(1) if failed_target_match else ""
            failure_details = _extract_test_failure_details(
                test_output,
                stderr=result.stderr if result.returncode != 0 else "",
                failed_target=failed_target or test_target,
            )
            started_counts = re.findall(r"^running (\d+) tests?\s*$", test_output, re.MULTILINE)
            tests_started = sum(int(c) for c in started_counts)
            summary_counts = re.findall(
                r"^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;",
                test_output,
                re.MULTILINE,
            )
            detailed_counts = re.findall(
                r"^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; "
                r"(\d+) ignored; \d+ measured; (\d+) filtered out(?:;|$)",
                test_output,
                re.MULTILINE,
            )
            executed = sum(int(passed) + int(failed) for passed, failed, ignored in summary_counts)
            ignored_tests = sum(int(ignored) for _, _, ignored in summary_counts)
            filtered_tests = (
                sum(int(filtered) for _, _, _, filtered in detailed_counts)
                if summary_counts and len(detailed_counts) == len(summary_counts)
                else None
            )
            compile_errors = [d for d in diagnostics if d.get("level") == "error"]
            proj_trace = _extract_project_backtrace(test_output)
            if no_run and result.returncode == 0:
                pass
            elif result.returncode == 0 and executed > 0:
                _invoke_on_success(
                    token,
                    manifest_path=manifest_path,
                    package=package,
                    test_target=test_target,
                    test_filter=test_filter,
                    lib=lib,
                    bin_target=bin_target,
                    tests=tests,
                    passed_tests=passed_tests,
                    ignored_tests=ignored_tests,
                    filtered_tests=filtered_tests,
                    features=features,
                    all_features=all_features,
                    no_default_features=no_default_features,
                    target=target,
                    doc=doc,
                    executed=executed,
                )
            else:
                _invoke_on_failure(
                    token,
                    manifest_path=manifest_path,
                    package=package,
                    test_target=test_target,
                    test_filter=test_filter,
                    lib=lib,
                    bin_target=bin_target,
                    tests=tests,
                    executed=executed,
                    filtered_tests=filtered_tests,
                    failures=failures,
                    returncode=result.returncode,
                    failed_target=failed_target,
                    compile_errors=compile_errors,
                    tests_started=tests_started,
                    doc=doc,
                    failure_details=failure_details,
                    project_backtrace=proj_trace,
                    cargo_output=result.stderr[-4000:],
                )
            compacted_output, output_truncated = _compact_test_output(test_output, 16000)
            if proj_trace and proj_trace not in compacted_output:
                compacted_output = compacted_output + "\n" + proj_trace
            kept_diagnostics, omitted_diagnostics = compact_diag(diagnostics)
            if enrich_diagnostics and compile_errors:
                enrich_diagnostics(kept_diagnostics, root, manifest_dir=manifest.parent)
            if result.returncode == 0:
                cargo_output = _clean_cargo_stderr(result.stderr, max_chars=1000)
                cargo_truncated = len(result.stderr) > len(cargo_output)
                if executed > 0 and not failures and len(compacted_output) > 1000:
                    summary_lines = [
                        line for line in test_output.splitlines()
                        if line.startswith("running ") or line.startswith("test result:")
                    ]
                    if summary_lines:
                        compacted_output = "\n".join(summary_lines)
                        output_truncated = True
            elif compile_errors:
                cargo_output = _clean_cargo_stderr(result.stderr, max_chars=2000)
                cargo_truncated = len(result.stderr) > len(cargo_output)
            else:
                cargo_output = result.stderr[-8000:]
                cargo_truncated = len(result.stderr) > 8000

            payload = {
                "status": "passed" if result.returncode == 0 else "failed",
                "exit_code": result.returncode,
                "diagnostics": kept_diagnostics,
                "tests_executed": executed,
                "tests_ignored": ignored_tests,
                "tests_filtered": filtered_tests,
                "failed_tests": failures,
                "failure_details": failure_details,
                "test_output": compacted_output,
                "test_output_truncated": output_truncated,
                "cargo_output": cargo_output,
                "cargo_output_truncated": cargo_truncated,
            }
            if omitted_diagnostics:
                payload["diagnostics_omitted"] = omitted_diagnostics
            if (
                result.returncode != 0
                and executed == 0
                and not no_run
                and not doc
                and compile_errors
                and callable(is_untouched_test_only)
                and is_untouched_test_only(diagnostics)
            ):
                raw_prod_args = command[2:-1] if test_filter else command[2:]
                prod_cmd = ["cargo", "check"] + [
                    arg for arg in raw_prod_args
                    if arg not in ("--tests", "--no-fail-fast") and not arg.startswith("--test=")
                ]
                try:
                    prod_res = _run_test_process(prod_cmd, cwd=root, timeout=min(timeout, 120), env=test_env)
                except subprocess.TimeoutExpired:
                    prod_res = None
                if prod_res is not None and prod_res.returncode == 0:
                    payload["production_compile_ok"] = True
                    payload["untouched_test_only_errors"] = True
                    payload["untouched_test_guidance"] = (
                        "Production targets compiled cleanly (exit_code=0); remaining errors occur only inside untouched "
                        "#[cfg(test)]/test blocks that benchmark test_patch updates. Do NOT roll back valid production "
                        "trait/struct changes or edit pre-existing tests; verify via cargo_check(tests=False) and a standalone tests/test_regression_*.rs."
                    )
            if result.returncode == 0 and not no_run and executed == 0:
                payload["warning"] = (
                    "Zero tests executed (exit_code=0). Your test_filter may have matched 0 tests, "
                    "or only doc/unit tests exist under another target."
                )
            if on_test_feedback and not no_run:
                strategy_warning = on_test_feedback(
                    manifest_path, test_target, result.returncode, failures, executed, compile_errors,
                    failure_details=failure_details,
                    selection={"package": package, "filter": test_filter, "lib": lib,
                               "bin_target": bin_target, "tests": tests, "doc": doc},
                )
                if strategy_warning:
                    payload["strategy_warning"] = strategy_warning
            return json.dumps(payload, ensure_ascii=False)
        except subprocess.TimeoutExpired:
            _invoke_on_failure(
                token,
                manifest_path=manifest_path,
                package=package,
                test_target=test_target,
                test_filter=test_filter,
                lib=lib,
                bin_target=bin_target,
                tests=tests,
                executed=0,
                failures=[],
                returncode=None,
            )
            err_msg = f"cargo test timed out after {timeout} seconds."
            if tests or not (test_target or test_filter):
                err_msg += " For large crates, avoid running all test targets at once: try no_run=True, lib=True with test_filter='...', or test_target='...'."
            return json.dumps({"status": "timeout", "exit_code": None, "error": err_msg})
        except (OSError, ValueError) as exc:
            _invoke_on_failure(
                token,
                manifest_path=manifest_path,
                package=package,
                test_target=test_target,
                test_filter=test_filter,
                lib=lib,
                bin_target=bin_target,
                tests=tests,
                executed=0,
                failures=[],
                returncode=None,
            )
            return json.dumps({"status": "error", "exit_code": None, "error": str(exc)}, ensure_ascii=False)

    return cargo_test
