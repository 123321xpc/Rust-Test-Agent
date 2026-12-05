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
from swebench.harness.log_parsers import MAP_REPO_TO_PARSER, parse_log_cargo


_DOCTEST_KEY_RE = re.compile(
    r"^(?P<path>.+?\.rs)\s+-\s+(?:(?P<item>.+?)\s+)?\(line\s+(?P<line>\d+)\)(?P<tail>.*)$"
)
_LIFETIME_GENERIC_RE = re.compile(r"^'[A-Za-z_][A-Za-z0-9_]*$")
_RUST_COMPILE_ERROR_RE = re.compile(
    r"(?m)^error: (?:could not compile|aborting due to (?:previous error|\d+ previous errors?)|build failed)\b"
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
    """Pair multi-block named doctests 1-to-1 by line order when counts match in a unique file."""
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
            if not item_raw:
                continue
            key = (
                m.group("path").replace("\\", "/").lstrip("./"),
                _normalize_doctest_item(item_raw),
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
        if not k_item_raw:
            continue
        parsed_eval.append((
            km.group("path").replace("\\", "/").lstrip("./"),
            k_item_raw,
            _normalize_doctest_item(k_item_raw),
            " ".join((km.group("tail") or "").split()),
            int(km.group("line")),
            st,
        ))

    overrides: dict[str, str] = {}
    for (case_path, item_norm, tail), case_lines in gold_groups.items():
        if len(case_lines) < 2:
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
def get_logs_eval(
    log_fp: str,
    test_output_fp: str,
    btf_available: bool | None = None,
) -> tuple[dict[str, str], bool]:
    """
    Retrieve evaluation results for a task instance from its corresponding log file

    Args:
        log_fp (str): path to log file
        test_output_fp: path to test output file
    Returns:
        bool: whether the patch applied successfully
        dict: status map
    
    TODO(john-b-yang): Check this is working properly...
    """
    # Convert e.g. "logs/scikit-learn__scikit-learn-12421/test_output.txt" to "scikit-learn/scikit-learn"
    sample_id = str(Path(log_fp).parent.stem)  # e.g. scikit-learn__scikit-learn-12421
    repo = "-".join(sample_id.replace("__", "/").split("-")[:-1])  # e.g. scikit-learn/scikit-learn
    # log_parser = MAP_REPO_TO_PARSER[repo]
    log_parser = MAP_REPO_TO_PARSER.get(repo, parse_log_cargo)

    with open(log_fp) as f, open(test_output_fp) as f2:
        content = f.read()
        # TODO fix constant here
        if (
            any(
                [
                    x in content
                    for x in [
                        APPLY_PATCH_FAIL,
                        RESET_FAILED,
                        TESTS_ERROR,
                        TESTS_TIMEOUT,
                        "Failed to reset task environment",
                    ]
                ]
            )
            or APPLY_PATCH_PASS not in content
        ):
            # Eval patch was not applied successfully
            return {}, False

        # if patch is applied sucessfully, get status map of evaluation results
        test_content = f2.read()
        eval_sm = log_parser(test_content)
        return _apply_env_unavailable_overrides(eval_sm, test_content, btf_available=btf_available), True


def has_rust_compile_error(test_output_path: str | Path) -> bool:
    """Return True when test output contains a line-anchored Rust compilation failure."""
    try:
        content = Path(test_output_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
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
    

def classify_detailed_status(
    tests_report: dict[str, dict[str, Any]],
    patch_successfully_applied: bool = True,
    patch_exists: bool = True,
    compile_failed: bool = False,
) -> str:
    """
    Categorize the outcome of an evaluation run into the fine-grained classes
    defined in SWE-bench Appendix C.5 (Table 22), distinguishing pure compile
    failures when no PASS_TO_PASS baseline exists:
    - Resolved: All F2P pass, All P2P pass
    - Breaking Resolved: All F2P pass, but some or all P2P fail
    - Partially Resolved: Some F2P pass, All P2P pass
    - Work in Progress: Some F2P pass, but some or all P2P fail
    - Compile Error: No F2P pass, no P2P pass, and compilation failed
    - No-Op: No F2P pass, All P2P pass
    - Regression: No F2P pass, and some or all P2P fail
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

    eval_sm, found = get_logs_eval(log_path, test_output_path, btf_available=btf_available)

    if not found:
        report_map[instance_id]["detailed_status"] = DetailedResolvedStatus.PATCH_APPLY_FAIL.value
        return report_map
    report_map[instance_id]["patch_successfully_applied"] = True

    eval_ref = {
        KEY_INSTANCE_ID: test_spec.instance_id,
        FAIL_TO_PASS: test_spec.FAIL_TO_PASS,
        PASS_TO_PASS: test_spec.PASS_TO_PASS,
    }

    report = get_eval_tests_report(eval_sm, eval_ref)
    detailed_status = classify_detailed_status(
        report,
        patch_successfully_applied=True,
        patch_exists=True,
        compile_failed=has_rust_compile_error(test_output_path),
    )
    if detailed_status == DetailedResolvedStatus.RESOLVED.value:
        report_map[instance_id]["resolved"] = True
    report_map[instance_id]["detailed_status"] = detailed_status

    if include_tests_status:
        report_map[instance_id]["tests_status"] = report  # type: ignore
    
    return report_map
