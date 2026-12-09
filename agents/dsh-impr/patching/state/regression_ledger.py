"""Test execution and pass/fail failure bookkeeping."""

from __future__ import annotations

from typing import Any


def record_executed_target(
    state: Any,
    manifest_path: str,
    test_target: str,
    lib: bool,
    bin_target: str,
    tests: bool,
    doc: bool,
    test_filter: str,
    status: str,
    *,
    features: Any = None,
    all_features: bool = False,
    no_default_features: bool = False,
    observed_revision: int | None = None,
    executed: int = 0,
) -> None:
    label = test_target or bin_target or ("doc" if doc else ("lib" if lib else ("tests" if tests else "default")))
    entry = {
        "manifest": manifest_path,
        "target": label,
        "filter": test_filter,
        "status": status,
        "executed": int(executed or 0),
        "features": list(features) if features else [],
        "all_features": bool(all_features),
        "no_default_features": bool(no_default_features),
        "observed_revision": getattr(state, "_revision", None) if observed_revision is None else observed_revision,
    }
    state._executed_test_targets = [
        x for x in state._executed_test_targets
        if not (x.get("manifest") == manifest_path and x.get("target") == label and x.get("filter") == test_filter)
    ] + [entry]


def pass_test(
    state: Any,
    token,
    manifest_path="Cargo.toml",
    package="",
    test_target="",
    test_filter="",
    lib=False,
    bin_target="",
    tests=False,
    passed_tests=None,
    ignored_tests=0,
    features=None,
    all_features=False,
    no_default_features=False,
    target="",
    doc=False,
    executed=0,
    filtered_tests=None,
) -> None:
    with state._lock:
        if token != (state._revision, state._test_generation):
            return
        effective_manifest = state._resolve_manifest_target(manifest_path, package)
        target_label = test_target or bin_target or ("lib" if lib else "tests")
        if state._existing_test_failures and not test_filter:
            state._existing_test_failures = [
                item for item in state._existing_test_failures
                if item.get("target") != target_label
            ]
        is_suite = not test_target and not test_filter and not lib and not bin_target
        if is_suite:
            state._passed_suites.add(effective_manifest)
        if tests or doc or (not test_target and not test_filter) or test_target or test_filter or lib or bin_target:
            state._record_executed_target(
                manifest_path,
                test_target,
                lib,
                bin_target,
                tests,
                doc,
                test_filter,
                "passed",
                features=features,
                all_features=all_features,
                no_default_features=no_default_features,
                observed_revision=state._revision,
                executed=executed,
            )
        state._maybe_capture_compiling_snapshot()


def fail_test(
    state: Any,
    token,
    manifest_path="Cargo.toml",
    package="",
    test_target="",
    test_filter="",
    lib=False,
    bin_target="",
    tests=False,
    executed=0,
    failures=None,
    returncode=None,
    failed_target="",
    compile_errors=None,
    tests_started=0,
    doc=False,
    failure_details=None,
    filtered_tests=None,
    project_backtrace="",
    cargo_output="",
) -> None:
    with state._lock:
        if token != (state._revision, state._test_generation):
            return
        state._passed_suites.clear()
        if executed > 0 or tests_started > 0 or doc:
            state._record_executed_target(
                manifest_path,
                test_target,
                lib,
                bin_target,
                tests,
                doc,
                test_filter,
                "failed",
                observed_revision=state._revision,
                executed=executed,
            )
        if failures and state.changed_paths():
            target_label = test_target or failed_target or bin_target or ("lib" if lib else "tests")
            entry = {
                "target": target_label,
                "manifest": manifest_path,
                "failures": list(failures[:10]),
                "failure_details": list((failure_details or [])[:10]),
                "observed_revision": state._revision,
            }
            state._existing_test_failures = [
                item for item in state._existing_test_failures
                if item.get("target") != target_label
            ] + [entry]
        if not compile_errors and (executed > 0 or tests_started > 0):
            state._maybe_capture_compiling_snapshot()
        if not getattr(state, "_allows_test_changes", False):
            state._restore_non_original_git_tracked()
