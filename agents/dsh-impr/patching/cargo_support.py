"""Shared Cargo command builder, libtest output parser, and span/path utilities."""

from __future__ import annotations

import importlib.util
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

_loader = sys.modules.get("_dsh_impr_loader")
if _loader is None:
    _spec = importlib.util.spec_from_file_location(
        "_dsh_impr_loader", Path(__file__).resolve().parents[1] / "_loader.py"
    )
    _loader = importlib.util.module_from_spec(_spec)
    sys.modules["_dsh_impr_loader"] = _loader
    _spec.loader.exec_module(_loader)

_config_mod = _loader.load_locate_module("config.py")
_regex_mod = _loader.load_locate_module("regex_catalog.py")

_CFG = _config_mod.DEFAULT_CONFIG
LIBTEST_FAILED_TEST_RE = _regex_mod.LIBTEST_FAILED_TEST_RE
LIBTEST_RESULT_SUMMARY_RE = _regex_mod.LIBTEST_RESULT_SUMMARY_RE

# Exact line-anchored libtest patterns matching cargo_testing / patch_state contracts
_LIBTEST_OK_RE = re.compile(r"^test (.+?) \.\.\. ok\s*$", re.MULTILINE)
_LIBTEST_RUNNING_LINE_RE = re.compile(r"^running (\d+) tests?\s*$", re.MULTILINE)
_LIBTEST_SUMMARY_LINE_RE = re.compile(
    r"^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;",
    re.MULTILINE,
)
_LIBTEST_DETAILED_LINE_RE = re.compile(
    r"^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; "
    r"(\d+) ignored; \d+ measured; (\d+) filtered out(?:;|$)",
    re.MULTILINE,
)
_SHOULD_PANIC_SUFFIX_RE = re.compile(r" - should panic$")
_SNAPSHOT_ONLY_EXTS = (".snap", ".snap.new")


def normalize_rel_path(raw: Any) -> str:
    """Normalize a repository-relative path to POSIX form without leading './'."""
    norm = str(raw or "").replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def is_non_prod_or_lock_path(rel_path: Any) -> bool:
    """Return True when a path points to tests, benches, examples, snapshots, or Cargo.lock."""
    norm = normalize_rel_path(rel_path)
    return (
        norm.startswith(("tests/", "benches/", "examples/", "snapshots/"))
        or "/tests/" in norm
        or "/benches/" in norm
        or "/examples/" in norm
        or "/snapshots/" in norm
        or norm.endswith(_SNAPSHOT_ONLY_EXTS)
        or Path(norm).name == "Cargo.lock"
    )


def has_cargo_lock(root: Path, manifest: Path) -> bool:
    """Return True if a Cargo.lock exists at workspace root or next to the manifest."""
    return (root / "Cargo.lock").is_file() or (manifest.parent / "Cargo.lock").is_file()


def extract_primary_span_files(
    diag: dict[str, Any],
    *,
    root_dir: Path | None = None,
) -> list[str]:
    """Return normalized file names from primary spans (or first span fallback) of a diagnostic."""
    spans = [sp for sp in (diag.get("spans") or ()) if isinstance(sp, dict) and sp.get("file_name")]
    primary = [sp for sp in spans if sp.get("is_primary")] or spans[:1]
    files: list[str] = []
    resolved_root = root_dir.resolve() if root_dir is not None else None
    for sp in primary:
        raw_fn = sp.get("file_name")
        if not raw_fn:
            continue
        norm = normalize_rel_path(raw_fn)
        if resolved_root is not None:
            try:
                p_obj = Path(str(raw_fn))
                if p_obj.is_absolute():
                    norm = p_obj.resolve().relative_to(resolved_root).as_posix()
            except (OSError, ValueError):
                pass
        if norm:
            files.append(norm)
    return files


@dataclass(frozen=True)
class ParsedLibtestOutput:
    """Structured counts and test names extracted from libtest stdout."""

    failed_tests: list[str]
    passed_tests: list[str]
    tests_started: int
    executed: int
    ignored_tests: int
    filtered_tests: int | None


class LibtestOutputParser:
    """Parser for Cargo libtest test execution and summary lines."""

    @staticmethod
    def parse(test_output: str) -> ParsedLibtestOutput:
        """Parse full libtest output into test name lists and execution counters."""
        failed_tests = [
            _SHOULD_PANIC_SUFFIX_RE.sub("", name)
            for name in LIBTEST_FAILED_TEST_RE.findall(test_output)
        ]
        passed_tests = [
            _SHOULD_PANIC_SUFFIX_RE.sub("", name)
            for name in _LIBTEST_OK_RE.findall(test_output)
        ]
        started_counts = _LIBTEST_RUNNING_LINE_RE.findall(test_output)
        tests_started = sum(int(c) for c in started_counts)
        summary_counts = _LIBTEST_SUMMARY_LINE_RE.findall(test_output)
        detailed_counts = _LIBTEST_DETAILED_LINE_RE.findall(test_output)
        executed = sum(int(passed) + int(failed) for passed, failed, _ignored in summary_counts)
        ignored_tests = sum(int(ignored) for _, _, ignored in summary_counts)
        filtered_tests = (
            sum(int(filtered) for _, _, _, filtered in detailed_counts)
            if summary_counts and len(detailed_counts) == len(summary_counts)
            else None
        )
        return ParsedLibtestOutput(
            failed_tests=failed_tests,
            passed_tests=passed_tests,
            tests_started=tests_started,
            executed=executed,
            ignored_tests=ignored_tests,
            filtered_tests=filtered_tests,
        )

    @staticmethod
    def parse_executed_count(stdout: str) -> int:
        """Parse total executed (passed + failed) count from test summary lines."""
        summaries = LIBTEST_RESULT_SUMMARY_RE.findall(stdout or "")
        return sum(int(passed) + int(failed) for passed, failed in summaries)

    @staticmethod
    def parse_failed_tests(stdout: str) -> list[str]:
        """Extract deduplicated sorted failed test names from libtest output."""
        return sorted(set(LIBTEST_FAILED_TEST_RE.findall(stdout or "")))


class CargoCommandBuilder:
    """Fluent Builder for Cargo check/test CLI argument vectors."""

    def __init__(
        self,
        subcommand: str,
        manifest: Path,
        root: Path | None = None,
        *,
        json_format: bool = False,
    ) -> None:
        self._subcommand = subcommand
        self._manifest = manifest
        self._root = root
        self._json_format = json_format
        self._locked = False
        self._package = ""
        self._test_target = ""
        self._no_fail_fast_for_test_target = False
        self._lib = False
        self._bin_target = ""
        self._tests = False
        self._no_fail_fast_for_tests = False
        self._doc = False
        self._no_run = False
        self._all_targets = False
        self._no_fail_fast = False
        self._features: list[str] = []
        self._all_features = False
        self._no_default_features = False
        self._implicit_cfg: dict[str, Any] | None = None
        self._append_feature_fn: Callable[[list[str], dict[str, Any] | None], list[str]] | None = None
        self._target = ""
        self._test_filter = ""

    def with_json_format(self, enabled: bool = True) -> CargoCommandBuilder:
        self._json_format = enabled
        return self

    def with_lockfile(self, root: Path | None = None) -> CargoCommandBuilder:
        check_root = root if root is not None else self._root
        if check_root is not None and has_cargo_lock(check_root, self._manifest):
            self._locked = True
        elif check_root is None and (self._manifest.parent / "Cargo.lock").is_file():
            self._locked = True
        return self

    def with_package(self, package: str = "") -> CargoCommandBuilder:
        self._package = package or ""
        return self

    def with_target_selection(
        self,
        *,
        test_target: str = "",
        lib: bool = False,
        bin_target: str = "",
        tests: bool = False,
        doc: bool = False,
        no_run: bool = False,
        all_targets: bool = False,
        no_fail_fast: bool = False,
        no_fail_fast_for_targets: bool = False,
    ) -> CargoCommandBuilder:
        self._test_target = test_target or ""
        self._no_fail_fast_for_test_target = no_fail_fast_for_targets and bool(self._test_target)
        self._lib = bool(lib)
        self._bin_target = bin_target or ""
        self._tests = bool(tests)
        self._no_fail_fast_for_tests = no_fail_fast_for_targets and bool(self._tests)
        self._doc = bool(doc)
        self._no_run = bool(no_run)
        self._all_targets = bool(all_targets)
        self._no_fail_fast = bool(no_fail_fast)
        return self

    def with_features(
        self,
        features: Sequence[str] | None = None,
        *,
        all_features: bool = False,
        no_default_features: bool = False,
        implicit_cfg: dict[str, Any] | None = None,
        append_feature_fn: Callable[[list[str], dict[str, Any] | None], list[str]] | None = None,
    ) -> CargoCommandBuilder:
        self._features = list(features or ())
        self._all_features = bool(all_features)
        self._no_default_features = bool(no_default_features)
        self._implicit_cfg = implicit_cfg
        self._append_feature_fn = append_feature_fn
        return self

    def with_target(self, target: str = "") -> CargoCommandBuilder:
        self._target = target or ""
        return self

    def with_test_filter(self, test_filter: str = "") -> CargoCommandBuilder:
        self._test_filter = test_filter or ""
        return self

    def build(self) -> list[str]:
        """Assemble the Cargo CLI argument vector."""
        cmd = ["cargo", self._subcommand]
        if self._tests and self._subcommand == "check":
            cmd.append("--tests")
        if self._all_targets:
            cmd.append("--all-targets")
        if self._json_format:
            cmd.append("--message-format=json")
        cmd.extend(["--manifest-path", str(self._manifest)])
        if self._locked:
            cmd.append("--locked")
        if self._no_fail_fast:
            cmd.append("--no-fail-fast")
        if self._package:
            cmd.append(f"--package={self._package}")
        if self._test_target:
            cmd.append(f"--test={self._test_target}")
            if self._no_fail_fast_for_test_target:
                cmd.append("--no-fail-fast")
        if self._lib:
            cmd.append("--lib")
        if self._bin_target:
            cmd.append(f"--bin={self._bin_target}")
        if self._tests and self._subcommand != "check":
            cmd.append("--tests")
            if self._no_fail_fast_for_tests:
                cmd.append("--no-fail-fast")
        if self._doc:
            cmd.append("--doc")
        if self._no_run:
            cmd.append("--no-run")
        if self._append_feature_fn is not None:
            self._append_feature_fn(cmd, self._implicit_cfg)
        else:
            if self._features:
                cmd.append("--features=" + ",".join(self._features))
            if self._all_features:
                cmd.append("--all-features")
            if self._no_default_features:
                cmd.append("--no-default-features")
        if self._target:
            cmd.append(f"--target={self._target}")
        if self._test_filter:
            cmd.append(self._test_filter)
        return cmd


__all__ = [
    "CargoCommandBuilder",
    "LibtestOutputParser",
    "ParsedLibtestOutput",
    "extract_primary_span_files",
    "has_cargo_lock",
    "is_non_prod_or_lock_path",
    "normalize_rel_path",
]
