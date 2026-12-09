import re
from pathlib import Path
from typing import Any

from swebench.harness.constants import (
    APPLY_PATCH_FAIL,
    APPLY_PATCH_PASS,
    FAIL_TO_FAIL,
    FAIL_TO_PASS,
    KEY_INSTANCE_ID,
    PASS_TO_FAIL,
    PASS_TO_PASS,
    RESET_FAILED,
    TESTS_ERROR,
    TESTS_TIMEOUT,
    DetailedResolvedStatus,
    ResolvedStatus,
    TestStatus,
)
from swebench.harness.test_spec import TestSpec
from swebench.harness.log_parsers import (
    MAP_REPO_TO_PARSER,
    _CARGO_SECTION_RE,
    parse_log_cargo,
    parse_log_cargo_with_diagnostics,
)


_DOCTEST_KEY_RE = re.compile(
    r"^(?P<path>.+?\.rs)\s+-\s+(?:(?P<item>.+?)\s+)?\(line\s+(?P<line>\d+)\)(?P<tail>.*)$"
)
_LIFETIME_GENERIC_RE = re.compile(r"^'[A-Za-z_][A-Za-z0-9_]*$")
_RUST_COMPILE_ERROR_RE = re.compile(
    r"(?m)^error: (?:could not compile|aborting due to (?:previous error|\d+ previous errors?)|build failed|failed to run `rustc`|failed to (?:parse|load) manifest\b|no matching package named\b|failed to download\b|failed to select a version\b)"
)
_TEST_FAILURE_STDOUT_HEADER_RE = re.compile(r"^---- (?P<name>.+?) stdout ----\s*$")
_TEST_FAILURE_STDOUT_STOP_RE = re.compile(
    r"^(?:failures:|test result:\s*(?:ok|FAILED)\.|error: test failed, to rerun pass\b)"
)


def _normalize_doctest_item(item: str) -> str:
    text = " ".join((item or "").split())
    if "<" not in text:
        return text

    def _clean(match: re.Match[str]) -> str:
        parts = [
            p.strip()
            for p in match.group(1).split(",")
            if p.strip() and not _LIFETIME_GENERIC_RE.match(p.strip())
        ]
        return f"<{','.join(parts)}>" if parts else ""

    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"<([^<>]*)>", _clean, text)
    return re.sub(r"\s*,\s*", ",", text)


def _resolve_doctest_statuses(statuses: list[str]) -> str:
    if any(st in (TestStatus.FAILED.value, TestStatus.ERROR.value) for st in statuses):
        return TestStatus.FAILED.value
    if any(st == TestStatus.PASSED.value for st in statuses) and all(
        st in (TestStatus.PASSED.value, TestStatus.SKIPPED.value) for st in statuses
    ):
        return TestStatus.PASSED.value
    return statuses[0]


def _resolve_test_status(case: str, sm: dict[str, str]) -> str | None:
    if case in sm:
        return sm[case]
    if "(line " not in case:
        return None
    case_m = _DOCTEST_KEY_RE.match(case.strip())
    if not case_m:
        return None
    case_path = case_m.group("path").replace("\\", "/").lstrip("./")
    case_item_raw = " ".join((case_m.group("item") or "").split())
    case_item_norm = _normalize_doctest_item(case_item_raw)
    case_line = case_m.group("line")
    case_tail = " ".join((case_m.group("tail") or "").split())

    exact_matches: list[tuple[tuple[bool, bool], str]] = []
    shifted_matches: list[tuple[tuple[bool, bool], str, str, str]] = []
    for k, st in sm.items():
        if "(line " not in k:
            continue
        km = _DOCTEST_KEY_RE.match(k.strip())
        if not km or " ".join((km.group("tail") or "").split()) != case_tail:
            continue
        k_path = km.group("path").replace("\\", "/").lstrip("./")
        exact_path = k_path == case_path
        if not exact_path and not (
            k_path.endswith("/" + case_path) or case_path.endswith("/" + k_path)
        ):
            continue
        k_item_raw = " ".join((km.group("item") or "").split())
        exact_item = k_item_raw == case_item_raw
        if not exact_item and _normalize_doctest_item(k_item_raw) != case_item_norm:
            continue
        tier = (exact_path, exact_item)
        k_line = km.group("line")
        if k_line == case_line:
            exact_matches.append((tier, st))
        elif case_item_raw:
            shifted_matches.append((tier, k_path, k_line, st))

    if exact_matches:
        best_tier = max(tier for tier, _st in exact_matches)
        return _resolve_doctest_statuses([st for tier, st in exact_matches if tier == best_tier])

    if not shifted_matches:
        return None
    best_tier = max(tier for tier, _k_path, _k_line, _st in shifted_matches)
    best_shifted = [entry for entry in shifted_matches if entry[0] == best_tier]
    has_active_by_path: dict[str, bool] = {}
    for _tier, k_path, _k_line, st in best_shifted:
        if st != TestStatus.SKIPPED.value:
            has_active_by_path[k_path] = True
    filtered_shifted = [
        entry for entry in best_shifted
        if not has_active_by_path.get(entry[1], False) or entry[3] != TestStatus.SKIPPED.value
    ]
    lines_by_path: dict[str, set[str]] = {}
    for _tier, k_path, k_line, _st in filtered_shifted:
        lines_by_path.setdefault(k_path, set()).add(k_line)
    if any(len(lines) > 1 for lines in lines_by_path.values()):
        return None
    return _resolve_doctest_statuses([st for _tier, _k_path, _k_line, st in filtered_shifted])


def _build_ordered_doctest_statuses(
    gold_results: dict[str, list[str]],
    eval_sm: dict[str, str],
    *,
    include_to_fail: bool = False,
) -> dict[str, str]:
    """Pair same-file doctests 1-to-1 by line order when counts match in a unique file."""
    buckets = [FAIL_TO_PASS, PASS_TO_PASS] + ([FAIL_TO_FAIL, PASS_TO_FAIL] if include_to_fail else [])
    gold_groups: dict[tuple[str, str, str], dict[str, int]] = {}
    for bucket in buckets:
        for case in gold_results.get(bucket, ()) or ():
            if "(line " not in case:
                continue
            m = _DOCTEST_KEY_RE.match(case.strip())
            if not m:
                continue
            item_raw = " ".join((m.group("item") or "").split())
            key = (
                m.group("path").replace("\\", "/").lstrip("./"),
                _normalize_doctest_item(item_raw) if item_raw else "",
                " ".join((m.group("tail") or "").split()),
            )
            gold_groups.setdefault(key, {})[case] = int(m.group("line"))

    parsed_eval: list[tuple[str, str, str, str, int, str]] = []
    for k, st in eval_sm.items():
        if "(line " not in k:
            continue
        km = _DOCTEST_KEY_RE.match(k.strip())
        if not km:
            continue
        k_item_raw = " ".join((km.group("item") or "").split())
        parsed_eval.append((
            km.group("path").replace("\\", "/").lstrip("./"),
            k_item_raw,
            _normalize_doctest_item(k_item_raw) if k_item_raw else "",
            " ".join((km.group("tail") or "").split()),
            int(km.group("line")),
            st,
        ))

    overrides: dict[str, str] = {}
    for (case_path, item_norm, tail), case_lines in gold_groups.items():
        # Single named doctests already fall back via _resolve_test_status; unnamed doctests
        # need per-file 1-to-1 pairing even when there is only one block in the file.
        if item_norm and len(case_lines) < 2:
            continue
        cands = [
            (k_path == case_path, k_path, k_line, st)
            for k_path, _raw, k_item_norm, k_tail, k_line, st in parsed_eval
            if k_tail == tail
            and k_item_norm == item_norm
            and (k_path == case_path or k_path.endswith("/" + case_path) or case_path.endswith("/" + k_path))
        ]
        if not cands:
            continue
        best_path_tier = max(c[0] for c in cands)
        cands = [c for c in cands if c[0] == best_path_tier]
        if len({c[1] for c in cands}) != 1:
            continue
        if any(c[3] != TestStatus.SKIPPED.value for c in cands):
            cands = [c for c in cands if c[3] != TestStatus.SKIPPED.value]
        if len(cands) != len(case_lines):
            cand_by_line = {c[2]: c[3] for c in cands}
            for gold_case, g_line in case_lines.items():
                overrides[gold_case] = cand_by_line.get(g_line, TestStatus.FAILED.value)
            continue
        ordered_gold = sorted(case_lines.items(), key=lambda kv: (kv[1], kv[0]))
        ordered_eval = sorted(cands, key=lambda c: c[2])
        for (gold_case, _g_line), (_tier, _kp, _el, st) in zip(ordered_gold, ordered_eval):
            overrides[gold_case] = st
    return overrides


# MARK: Utility functions
def test_passed(case: str, sm: dict[str, str]) -> bool:
    return _resolve_test_status(case, sm) == TestStatus.PASSED.value


def test_failed(case: str, sm: dict[str, str]) -> bool:
    status = _resolve_test_status(case, sm)
    return status is None or status in (TestStatus.FAILED.value, TestStatus.ERROR.value)


_ENV_BTF_SYSFS_TESTS = (
    "obj::btf::btf::tests::test_read_btf_from_sys_fs",
    "btf::btf::tests::test_read_btf_from_sys_fs",
)


def _apply_env_unavailable_overrides(
    eval_sm: dict[str, str],
    test_content: str,
    btf_available: bool | None = None,
) -> dict[str, str]:
    """Downgrade known host-kernel BTF test failures to SKIPPED when host lacks /sys/kernel/btf/vmlinux."""
    if btf_available is None:
        btf_available = Path("/sys/kernel/btf/vmlinux").is_file()
    if (
        not btf_available
        and "/sys/kernel/btf/vmlinux" in test_content
        and ("NotFound" in test_content or "No such file" in test_content)
    ):
        updated = None
        for test_name in _ENV_BTF_SYSFS_TESTS:
            if eval_sm.get(test_name) == TestStatus.FAILED.value:
                if updated is None:
                    updated = dict(eval_sm)
                updated[test_name] = TestStatus.SKIPPED.value
        if updated is not None:
            return updated
    return eval_sm


# MARK: Evaluation report functions
def _extract_cargo_eval_with_diagnostics(
    log_fp: str,
    test_output_fp: str,
    btf_available: bool | None = None,
) -> tuple[dict[str, str], bool, list[str]]:
    sample_id = str(Path(log_fp).parent.stem)
    repo = "-".join(sample_id.replace("__", "/").split("-")[:-1])
    log_parser = MAP_REPO_TO_PARSER.get(repo, parse_log_cargo)

    with open(log_fp, encoding="utf-8", errors="replace") as f, open(
        test_output_fp, encoding="utf-8", errors="replace"
    ) as f2:
        content = f.read()
        if (
            any(
                x in content
                for x in (
                    APPLY_PATCH_FAIL,
                    RESET_FAILED,
                    TESTS_ERROR,
                    TESTS_TIMEOUT,
                    "Failed to reset task environment",
                )
            )
            or APPLY_PATCH_PASS not in content
        ):
            return {}, False, []

        test_content = f2.read()
        section_errors: list[str] = []
        if log_parser is parse_log_cargo:
            eval_sm, section_errors = parse_log_cargo_with_diagnostics(test_content, use_search=False)
        elif log_parser.__name__ == "parse_log_clap":
            eval_sm, section_errors = parse_log_cargo_with_diagnostics(test_content, use_search=True)
        else:
            eval_sm = log_parser(test_content)
        return _apply_env_unavailable_overrides(eval_sm, test_content, btf_available=btf_available), True, section_errors


def get_logs_eval(
    log_fp: str,
    test_output_fp: str,
    btf_available: bool | None = None,
) -> tuple[dict[str, str], bool]:
    """
    Retrieve evaluation results for a task instance from its corresponding log file
    """
    eval_sm, found, _ = _extract_cargo_eval_with_diagnostics(log_fp, test_output_fp, btf_available=btf_available)
    return eval_sm, found


def _build_allowed_doctest_sigs(cases: set[str]) -> set[tuple[str, str, str, str]]:
    sigs: set[tuple[str, str, str, str]] = set()
    for case in cases:
        if "(line " not in case:
            continue
        m = _DOCTEST_KEY_RE.match(case.strip())
        if m:
            item_raw = " ".join((m.group("item") or "").split())
            sigs.add((
                m.group("path").replace("\\", "/").lstrip("./"),
                _normalize_doctest_item(item_raw) if item_raw else "",
                m.group("line"),
                " ".join((m.group("tail") or "").split()),
            ))
    return sigs


def _is_allowed_failure_name(
    name: str,
    allowed_exact: set[str],
    allowed_doctest_sigs: set[tuple[str, str, str, str]],
    *,
    require_line_for_unnamed: bool = False,
) -> bool:
    if name in allowed_exact:
        return True
    if "(line " not in name:
        return False
    km = _DOCTEST_KEY_RE.match(name.strip())
    if not km:
        return False
    k_path = km.group("path").replace("\\", "/").lstrip("./")
    k_item_raw = " ".join((km.group("item") or "").split())
    k_item_norm = _normalize_doctest_item(k_item_raw) if k_item_raw else ""
    k_line = km.group("line")
    k_tail = " ".join((km.group("tail") or "").split())
    return any(
        a_item == k_item_norm
        and a_tail == k_tail
        and (not require_line_for_unnamed or k_item_norm or a_line == k_line)
        and (k_path == a_path or k_path.endswith("/" + a_path) or a_path.endswith("/" + k_path))
        for a_path, a_item, a_line, a_tail in allowed_doctest_sigs
    )


def _strip_expected_failure_stdout_blocks(content: str, expected_failures: list[str] | tuple[str, ...] | set[str]) -> str:
    """Drop libtest/rustdoc failure stdout blocks belonging strictly to expected FAIL_TO_FAIL/PASS_TO_FAIL tests."""
    expected_set = set(expected_failures)
    if not expected_set:
        return content
    allowed_sigs = _build_allowed_doctest_sigs(expected_set)
    kept: list[str] = []
    skipping = False
    for line in content.splitlines(keepends=True):
        m = _TEST_FAILURE_STDOUT_HEADER_RE.match(line)
        if m:
            skipping = _is_allowed_failure_name(
                m.group("name"), expected_set, allowed_sigs, require_line_for_unnamed=True
            )
            if skipping:
                continue
        elif skipping:
            if _TEST_FAILURE_STDOUT_STOP_RE.match(line) or _CARGO_SECTION_RE.match(line):
                skipping = False
            else:
                continue
        kept.append(line)
    return "".join(kept)


def has_rust_compile_error(
    test_output_path: str | Path,
    expected_failures: list[str] | tuple[str, ...] | set[str] | None = None,
) -> bool:
    """Return True when test output contains a line-anchored Rust compilation failure."""
    try:
        content = Path(test_output_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    if expected_failures:
        content = _strip_expected_failure_stdout_blocks(content, expected_failures)
    return bool(_RUST_COMPILE_ERROR_RE.search(content))


def get_eval_tests_report(
    eval_sm: dict[str, str],
    gold_results: dict[str, str],
    calculate_to_fail: bool = False,
) -> dict[str, dict[str, list[str]]]:
    """
    Create a report based on failure/pass change from gold results to eval results.

    Args:
        eval_sm (dict): evaluation status map
        gold_results (dict): gold results
        calculate_to_fail (bool): whether to calculate metrics for "x to fail" tests
    Returns:
        report (dict): report of metrics

    Metric Definitions (Gold Result Pair + Eval Result):
    - Fail-Pass (F2P) + P: Success (Resolution)
    - Pass-Pass (P2P) + P: Success (Maintenance)
    - Fail-Pass (F2P) + F: Failure
    - Pass-Pass (P2P) + F: Failure

    Miscellaneous Definitions
    - Fail-Fail (F2F) + F: Failure Maintenance
    - Pass-Fail (P2F) + F: Not considered
    - Fail-Fail (F2F) + P: Success (Extra Credit)
    - Pass-Fail (P2F) + P: Not considered
    """
    ordered_doctest_sm = _build_ordered_doctest_statuses(
        gold_results, eval_sm, include_to_fail=calculate_to_fail,
    )
    resolved_sm = {**eval_sm, **ordered_doctest_sm} if ordered_doctest_sm else eval_sm

    # Calculate resolution metrics
    f2p_success = []
    f2p_failure = []
    for test_case in gold_results[FAIL_TO_PASS]:
        if test_passed(test_case, resolved_sm):
            # Assume silent success for now (test case not in eval_sm)
            f2p_success.append(test_case)
        elif test_failed(test_case, resolved_sm):
            f2p_failure.append(test_case)

    # Calculate maintenance metrics
    p2p_success = []
    p2p_failure = []
    for test_case in gold_results[PASS_TO_PASS]:
        if test_passed(test_case, resolved_sm):
            p2p_success.append(test_case)
        elif test_failed(test_case, resolved_sm):
            p2p_failure.append(test_case)

    results = {
        FAIL_TO_PASS: {
            "success": f2p_success,
            "failure": f2p_failure,
        },
        PASS_TO_PASS: {
            "success": p2p_success,
            "failure": p2p_failure,
        },
    }

    f2f_success = []
    f2f_failure = []
    p2f_success = []
    p2f_failure = []
    if calculate_to_fail:
        # Calculate "extra credit" metrics
        for test_case in gold_results[FAIL_TO_FAIL]:
            if test_passed(test_case, resolved_sm):
                f2f_success.append(test_case)
            elif test_failed(test_case, resolved_sm):
                f2f_failure.append(test_case)

        # Calculate not considered metrics
        for test_case in gold_results[PASS_TO_FAIL]:
            if test_passed(test_case, resolved_sm):
                p2f_success.append(test_case)
            elif test_failed(test_case, resolved_sm):
                p2f_failure.append(test_case)

    results.update(
        {
            FAIL_TO_FAIL: {
                "success": f2f_success,
                "failure": f2f_failure,
            },
            PASS_TO_FAIL: {
                "success": p2f_success,
                "failure": p2f_failure,
            },
        }
    )
    return results


def compute_fail_to_pass(report: dict[str, dict[str, Any]]) -> float:
    """
    Compute fail-to-pass metric. Accepts single report as argument.
    """
    total = len(report[FAIL_TO_PASS]["success"]) + len(report[FAIL_TO_PASS]["failure"])
    if total == 0:
        return 1
    return len(report[FAIL_TO_PASS]["success"]) / total


def compute_pass_to_pass(report: dict[str, dict[str, Any]]) -> float:
    """
    Compute pass-to-pass metric. Accepts single report as argument.
    """
    total = len(report[PASS_TO_PASS]["success"]) + len(report[PASS_TO_PASS]["failure"])
    if total == 0:
        # TODO: Don't factor in p2p metrics
        return 1
    return len(report[PASS_TO_PASS]["success"]) / total


def get_resolution_status(report: dict[str, dict[str, Any]]) -> str:
    """
    Determine resolved status of an evaluation instance

    Criteria:
        - If fail-to-pass (Resolution) = 1 and pass-to-pass (Maintenance) = 1 -> FULL
        - If (fail-to-pass (Resolution) < 1 and > 0) and pass-to-pass (Maintenance) = 1 -> PARTIAL
        - Otherwise -> NO
    """
    f2p = compute_fail_to_pass(report)
    p2p = compute_pass_to_pass(report)

    if f2p == 1 and p2p == 1:
        return ResolvedStatus.FULL.value
    elif f2p < 1 and f2p > 0 and p2p == 1:
        return ResolvedStatus.PARTIAL.value
    else:
        return ResolvedStatus.NO.value
    

def _find_unexpected_failures(
    eval_sm: dict[str, str],
    eval_ref: dict[str, list[str]],
) -> list[str]:
    """Return FAILED/ERROR test keys in eval_sm not covered by F2P/P2P or expected F2F/P2F."""
    tracked = set(eval_ref.get(FAIL_TO_PASS, ()) or ()) | set(eval_ref.get(PASS_TO_PASS, ()) or ())
    expected_failures = set(eval_ref.get(FAIL_TO_FAIL, ()) or ()) | set(eval_ref.get(PASS_TO_FAIL, ()) or ())
    allowed_exact = tracked | expected_failures
    allowed_doctest_sigs = _build_allowed_doctest_sigs(allowed_exact)

    return [
        name
        for name, status in eval_sm.items()
        if status in (TestStatus.FAILED.value, TestStatus.ERROR.value)
        and not _is_allowed_failure_name(name, allowed_exact, allowed_doctest_sigs)
    ]


def classify_detailed_status(
    tests_report: dict[str, dict[str, Any]],
    patch_successfully_applied: bool = True,
    patch_exists: bool = True,
    compile_failed: bool = False,
    has_unexpected_failures: bool = False,
) -> str:
    """
    Categorize the outcome of an evaluation run into the fine-grained classes
    defined in SWE-bench Appendix C.5 (Table 22), distinguishing pure compile
    failures and preventing false-positive Resolved when untracked tests or builds fail.
    """
    if not patch_exists:
        return DetailedResolvedStatus.EMPTY_PATCH.value
    if not patch_successfully_applied:
        return DetailedResolvedStatus.PATCH_APPLY_FAIL.value

    f2p = tests_report.get(FAIL_TO_PASS, {})
    p2p = tests_report.get(PASS_TO_PASS, {})

    f2p_succ = len(f2p.get("success", []))
    f2p_fail = len(f2p.get("failure", []))
    p2p_succ = len(p2p.get("success", []))
    p2p_fail = len(p2p.get("failure", []))

    f2p_total = f2p_succ + f2p_fail
    p2p_total = p2p_succ + p2p_fail

    if f2p_total == 0 or f2p_fail == 0:
        f2p_rate = "All"
    elif f2p_succ > 0:
        f2p_rate = "Partial"
    else:
        f2p_rate = "None"

    if p2p_total == 0 or p2p_fail == 0:
        p2p_rate = "All"
    elif p2p_succ > 0:
        p2p_rate = "Partial"
    else:
        p2p_rate = "None"

    if f2p_rate == "None" and p2p_succ == 0 and compile_failed:
        return DetailedResolvedStatus.COMPILE_ERROR.value

    if (compile_failed or has_unexpected_failures) and f2p_rate == "All" and p2p_rate == "All":
        if f2p_total == 0:
            return (
                DetailedResolvedStatus.COMPILE_ERROR.value
                if compile_failed
                else DetailedResolvedStatus.REGRESSION.value
            )
        return DetailedResolvedStatus.BREAKING_RESOLVED.value

    matrix = {
        ("All", "All"): DetailedResolvedStatus.RESOLVED.value,
        ("All", "Partial"): DetailedResolvedStatus.BREAKING_RESOLVED.value,
        ("All", "None"): DetailedResolvedStatus.BREAKING_RESOLVED.value,
        ("Partial", "All"): DetailedResolvedStatus.PARTIALLY_RESOLVED.value,
        ("Partial", "Partial"): DetailedResolvedStatus.WORK_IN_PROGRESS.value,
        ("Partial", "None"): DetailedResolvedStatus.WORK_IN_PROGRESS.value,
        ("None", "All"): DetailedResolvedStatus.NO_OP.value,
        ("None", "Partial"): DetailedResolvedStatus.REGRESSION.value,
        ("None", "None"): DetailedResolvedStatus.REGRESSION.value,
    }
    return matrix.get((f2p_rate, p2p_rate), DetailedResolvedStatus.NO_OP.value)


def get_eval_report(
    test_spec: TestSpec,
    prediction: dict[str, str],
    log_path: str,
    test_output_path: str,
    include_tests_status: bool,
    btf_available: bool | None = None,
) -> dict[str, Any]:
    report_map = {}

    instance_id = prediction[KEY_INSTANCE_ID]
    if instance_id not in report_map:
        report_map[instance_id] = {
            "patch_is_None": False,
            "patch_exists": False,
            "patch_successfully_applied": False,
            "resolved": False,
            "detailed_status": DetailedResolvedStatus.NO_OP.value,
        }

    if prediction["model_patch"] is None:
        report_map[instance_id]["none"] = True
        report_map[instance_id]["detailed_status"] = DetailedResolvedStatus.EMPTY_PATCH.value
        return report_map
    report_map[instance_id]["patch_exists"] = True

    eval_sm, found, section_errors = _extract_cargo_eval_with_diagnostics(
        log_path, test_output_path, btf_available=btf_available
    )

    if not found:
        report_map[instance_id]["detailed_status"] = DetailedResolvedStatus.PATCH_APPLY_FAIL.value
        return report_map
    report_map[instance_id]["patch_successfully_applied"] = True

    eval_ref = {
        KEY_INSTANCE_ID: test_spec.instance_id,
        FAIL_TO_PASS: test_spec.FAIL_TO_PASS,
        PASS_TO_PASS: test_spec.PASS_TO_PASS,
        FAIL_TO_FAIL: getattr(test_spec, "FAIL_TO_FAIL", []) or [],
        PASS_TO_FAIL: getattr(test_spec, "PASS_TO_FAIL", []) or [],
    }

    report = get_eval_tests_report(eval_sm, eval_ref)
    unexpected_failures = _find_unexpected_failures(eval_sm, eval_ref)
    expected_failures = list(eval_ref[FAIL_TO_FAIL]) + list(eval_ref[PASS_TO_FAIL])
    compile_failed = has_rust_compile_error(test_output_path, expected_failures=expected_failures)
    detailed_status = classify_detailed_status(
        report,
        patch_successfully_applied=True,
        patch_exists=True,
        compile_failed=compile_failed,
        has_unexpected_failures=bool(unexpected_failures or section_errors),
    )
    if detailed_status == DetailedResolvedStatus.RESOLVED.value:
        report_map[instance_id]["resolved"] = True
    report_map[instance_id]["detailed_status"] = detailed_status
    if unexpected_failures:
        report_map[instance_id]["unexpected_failures"] = unexpected_failures
    if section_errors:
        report_map[instance_id]["section_errors"] = section_errors

    if include_tests_status:
        report_map[instance_id]["tests_status"] = report  # type: ignore

    return report_map
