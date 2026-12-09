"""Mutable sandbox workspace, patch diff builder, baseline/smoke checks, and Red-Green lock state."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any


def _load_locate_module(rel_path: str):
    loader = sys.modules.get("_dsh_impr_loader")
    if loader is None:
        loader_path = Path(__file__).resolve().parents[1] / "_loader.py"
        spec = importlib.util.spec_from_file_location("_dsh_impr_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        sys.modules["_dsh_impr_loader"] = loader
        spec.loader.exec_module(loader)
    return loader.load_locate_module(rel_path)


_config_mod = _load_locate_module("config.py")
_syntax = _load_locate_module("patching/syntax_hygiene.py")
_sandbox = _load_locate_module("patching/state/sandbox.py")
_checkpoints = _load_locate_module("patching/state/checkpoints.py")
_ledger = _load_locate_module("patching/state/regression_ledger.py")
_baseline = _load_locate_module("patching/state/baseline_runner.py")
_watchdog = _load_locate_module("patching/state/watchdog.py")

_CFG = _config_mod.DEFAULT_CONFIG
_COMPILER_SUMMARY_MSG_RE = _syntax._COMPILER_SUMMARY_MSG_RE
_copy_checkout_tree = _sandbox._copy_checkout_tree

_append_cargo_feature_flags = _syntax._append_cargo_feature_flags
_changed_line_numbers = _syntax._changed_line_numbers
_compile_errors_only_in_untouched_inline_tests = _syntax._compile_errors_only_in_untouched_inline_tests
_extract_cargo_json_diagnostics = _syntax._extract_cargo_json_diagnostics
_extract_diff_symbol_tokens = _syntax._extract_diff_symbol_tokens
_extract_smoke_failure_details = _syntax._extract_smoke_failure_details
_extract_snapshot_diff_hunks = _syntax._extract_snapshot_diff_hunks
_format_diagnostics_summary = _syntax._format_diagnostics_summary
_is_pure_insta_snapshot_failure = _syntax._is_pure_insta_snapshot_failure
_load_rust_slicer = _syntax._load_rust_slicer
_loc_in_untouched_tests = _syntax._loc_in_untouched_tests
_manifest_declares_no_std = _syntax._manifest_declares_no_std
_manifest_has_targets = _syntax._manifest_has_targets
_narrow_smoke_baseline_command = _syntax._narrow_smoke_baseline_command
_remove_readonly = _syntax._remove_readonly
_rust_has_substantive_code = _syntax._rust_has_substantive_code
_smoke_environment_failure = _syntax._smoke_environment_failure
_snapshot_hunks_differ = _syntax._snapshot_hunks_differ
_touch_crate_entry_mtime = _syntax._touch_crate_entry_mtime
is_env_dependency_blocker = _syntax.is_env_dependency_blocker


class PatchState:
    """Facade coordinating the mutable sandbox checkout, checkpoints, test ledger, baseline checks, and watchdog."""

    _LIFETIME_ERROR_CODES = _CFG.errors.lifetime_unit_codes

    def __init__(self, repo, post_strip_check: bool = True, instance_id: str | None = None):
        _sandbox.init_sandbox_workspace(self, repo, instance_id)
        self.originals = {}
        self.patch = ""
        self._lock = threading.RLock()
        self._revision = 0
        self._file_revisions: dict[str, int] = {}
        self._test_generation = 0
        self._passed_suites = set()
        self._read_only_calls = 0
        self._last_submit_error = ""
        self._last_check_sig = None
        self._last_check_rev = -1
        self._consecutive_same_check_errors = 0
        self._last_test_fail_sig = None
        self._last_test_fail_rev = -1
        self._consecutive_same_test_failures = 0
        self._failed_prod_states: dict[tuple[str, str], dict[str, Any]] = {}
        self._check_sig_history: list[tuple[int, tuple]] = []
        self._check_error_trend: list[tuple[int, int, int]] = []
        self._oscillation_hits: int = 0
        self._compile_divergence_streak: int = 0
        self._last_oscillation_rev: int = -1
        self._checkpoints = {}
        self._workspace_deps_cache = None
        self.post_strip_check = post_strip_check
        self.rust_env = None
        self.rust_info = None
        self._budget_client = None
        self._budget_warning_threshold = _CFG.patching.budget_warning_threshold
        self._package_manifests_cache = None
        self.ckg = None
        self._submit_hint_override = None
        self._last_check_diagnostics = []
        self._lifetime_error_files: dict[str, set[str]] = {}
        self._last_test_failure_info = {}
        self._existing_test_failures = []
        self._executed_test_targets = []
        self._last_compiling_prod_snapshot = None
        self._existing_test_smoke_cache = None
        self._slow_smoke_targets: set[str] = set()
        self._slow_post_strip_batches: set[tuple[str, ...]] = set()
        self._baseline_compile_cache: dict[tuple[str, ...], dict[str, Any]] = {}
        self._last_failed_smoke_targets: list[str] = []
        self._overlaid_lockfiles: set[str] = set()
        self._consecutive_edit_failures: dict[str, int] = {}
        self._allows_test_changes: bool = False
        self._issue_contract: dict[str, Any] = {}
        self._issue_text: str = ""
        self._test_compat_mode: str = "contract_scoped"
        self._last_isolation_proof: dict[str, Any] = {}
        self.diag_enrichment_enabled: bool = True
        self._emitted_ckg_impact_sigs: set[tuple[tuple[str, ...], str]] = set()
        self._active_role: str | None = None

    def select_reduced_tests(
        self,
        selected_paths: list[str] | list[Path] | None = None,
        seed_symbols: list[str] | tuple[str, ...] = (),
        *,
        max_hops: int = 2,
    ) -> dict[str, Any]:
        return _baseline.select_reduced_tests(self, selected_paths, seed_symbols, max_hops=max_hops)

    def record_edit_outcome(self, path_key: str, success: bool) -> str:
        return _watchdog.record_edit_outcome(self, path_key, success)

    def _scan_package_manifests(self) -> dict[str, Path]:
        return _baseline.scan_package_manifests(self)

    def _get_package_manifest(self, package: str) -> Path | None:
        return _baseline.get_package_manifest(self, package)

    def _resolve_manifest_target(self, manifest_path: str = "Cargo.toml", package: str = "") -> Path:
        return _baseline.resolve_manifest_target(self, manifest_path, package)

    def set_budget(self, client, warning_threshold: int | None = None):
        _watchdog.set_budget(self, client, warning_threshold)

    def remaining_api_calls(self) -> int | None:
        return _watchdog.remaining_api_calls(self)

    def budget_notice(self) -> str | None:
        return _watchdog.budget_notice(self)

    def changed_paths(self):
        return _sandbox.changed_paths(self)

    def _substantive_changed_paths(self):
        return _sandbox.substantive_changed_paths(self)

    def _snapshot_substantive_paths(self, snap):
        return _sandbox.snapshot_substantive_paths(snap)

    def _revert_would_drop_last_substantive_change(self, relative):
        current = set(self._substantive_changed_paths())
        if relative not in current:
            return False
        return not any(path != relative for path in current)

    def _restore_would_drop_last_substantive_change(self, snap):
        current = set(self._substantive_changed_paths())
        if not current:
            return False
        return not set(self._snapshot_substantive_paths(snap))

    def build_patch(self, paths):
        return _sandbox.build_patch(self, paths)

    def _build_patch_internal(self, paths, root):
        return _sandbox.build_patch_internal(self, paths, root)

    def reset_stuck_counters(self):
        _watchdog.reset_stuck_counters(self)

    def stuck_status(self) -> dict:
        return _watchdog.stuck_status(self)

    def _prod_state_digest(self) -> str | None:
        return _watchdog.prod_state_digest(self)

    def _record_watchdog_oscillation(self, kind: str, sig: Any) -> str | None:
        return _watchdog.record_watchdog_oscillation(self, kind, sig)

    def diff_hygiene_report(self, selected_paths=None) -> dict:
        return _watchdog.diff_hygiene_report(self, selected_paths)

    def record_lifetime_error(self, paths, code: str) -> None:
        _watchdog.record_lifetime_error(self, paths, code)

    def lifetime_error_files(self) -> dict[str, list[str]]:
        return _watchdog.lifetime_error_files(self)

    def evaluate_untouched_test_isolation_proof(
        self,
        diagnostics_or_text: list[dict] | str,
        *,
        compat_mode: str | None = None,
    ) -> dict[str, Any]:
        mode = str(compat_mode or getattr(self, "_test_compat_mode", "contract_scoped") or "contract_scoped")
        with self._lock:
            proof = _syntax.evaluate_untouched_test_isolation_proof(
                self.root.resolve(),
                diagnostics_or_text,
                self.originals,
                contract=self._issue_contract or None,
                issue_text=self._issue_text,
                compat_mode=mode,
                ckg=getattr(self, "ckg", None),
            )
            self._last_isolation_proof = proof
            return proof

    def is_untouched_test_only_diagnostics(self, diagnostics: list[dict]) -> bool:
        return _watchdog.is_untouched_test_only_diagnostics(self, diagnostics)

    def record_check_result(self, exit_code: int, diagnostics: list[dict]) -> str | None:
        return _watchdog.record_check_result(self, exit_code, diagnostics)

    def record_test_result(
        self,
        manifest_path: str,
        test_target: str,
        exit_code: int,
        failures: list[str],
        executed: int,
        compile_errors: list[dict],
        failure_details=None,
        selection=None,
    ) -> str | None:
        return _watchdog.record_test_result(
            self,
            manifest_path,
            test_target,
            exit_code,
            failures,
            executed,
            compile_errors,
            failure_details=failure_details,
            selection=selection,
        )

    def _capture_snapshot(self) -> dict:
        return _checkpoints.capture_snapshot(self)

    def _maybe_capture_compiling_snapshot(self):
        _checkpoints.maybe_capture_compiling_snapshot(self)

    def _restore_snapshot(self, snap: dict):
        _checkpoints.restore_snapshot(self, snap)

    def save_checkpoint(self, name: str = "default") -> str:
        return _checkpoints.save_checkpoint(self, name)

    def restore_checkpoint(self, name: str = "default") -> str:
        return _checkpoints.restore_checkpoint(self, name)

    def restore_partial_snapshot(self, baseline: dict, paths) -> None:
        _checkpoints.restore_partial_snapshot(self, baseline, paths)

    def list_checkpoints(self) -> str:
        return _checkpoints.list_checkpoints(self)

    def dump_checkpoint_dir(self, target_dir: Path | str, snap: dict | None = None) -> dict:
        return _checkpoints.dump_checkpoint_dir(self, target_dir, snap)

    def load_checkpoint_dir(self, source_dir: Path | str) -> dict:
        return _checkpoints.load_checkpoint_dir(self, source_dir)

    def _find_downstream_workspace_packages(self, modified_manifests: list[Path]) -> list[str]:
        return _baseline.find_downstream_workspace_packages(self, modified_manifests)

    def check_existing_tests_compile_warning(self, valid_manifests: list[Path]) -> str:
        return _baseline.check_existing_tests_compile_warning(self, valid_manifests)

    def _restore_non_original_git_tracked(
        self,
        root: Path | None = None,
        *,
        preserve_paths: set[str] | tuple[str, ...] | None = None,
    ) -> list[str]:
        return _sandbox.restore_non_original_git_tracked(self, root, preserve_paths=preserve_paths)

    def compare_command_against_baseline(
        self,
        command: list[str],
        failed_tests: list[str] | None = None,
        details_text: str = "",
        timeout: float = _CFG.patching.baseline_cmd_timeout_sec,
        preserve_paths: set[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        return _baseline.compare_command_against_baseline(
            self,
            command,
            failed_tests=failed_tests,
            details_text=details_text,
            timeout=timeout,
            preserve_paths=preserve_paths,
        )

    def run_existing_test_smoke(
        self,
        selected_paths: list[Path],
        timeout: int = _CFG.patching.smoke_test_timeout_sec,
    ) -> list[dict]:
        return _baseline.run_existing_test_smoke(self, selected_paths, timeout=timeout)

    def run_post_strip_check(self, selected_paths: list[Path], *, include_tests: bool = True):
        return _baseline.run_post_strip_check(self, selected_paths, include_tests=include_tests)

    def _compare_workspace_compile_with_baseline(
        self,
        command: list[str],
        timeout: int = _CFG.patching.baseline_compile_timeout_sec,
    ) -> dict:
        return _baseline.compare_workspace_compile_with_baseline(self, command, timeout=timeout)

    def file_revision(self, path: str | Path) -> int:
        norm = _sandbox._normalize_rel_path(path)
        with self._lock:
            return self._file_revisions.get(norm, 0)

    def invalidate_write(self, changed_paths: Any = None):
        with self._lock:
            self._revision += 1
            if changed_paths is not None:
                items = [changed_paths] if isinstance(changed_paths, (str, Path)) else list(changed_paths)
                for raw_p in items:
                    norm = _sandbox._normalize_rel_path(raw_p)
                    if norm:
                        self._file_revisions[norm] = self._file_revisions.get(norm, 0) + 1
            self._passed_suites.clear()
            self._executed_test_targets.clear()
            self._last_submit_error = ""
            self.patch = ""
            if self.ckg is not None:
                if hasattr(self.ckg, "invalidate_cache"):
                    self.ckg.invalidate_cache()
                elif hasattr(self.ckg, "_rs_files_cache"):
                    self.ckg._rs_files_cache.clear()

    def start_test(self):
        with self._lock:
            self._test_generation += 1
            self.patch = ""
            return self._revision, self._test_generation

    def _record_executed_target(
        self,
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
    ):
        _ledger.record_executed_target(
            self,
            manifest_path,
            test_target,
            lib,
            bin_target,
            tests,
            doc,
            test_filter,
            status,
            features=features,
            all_features=all_features,
            no_default_features=no_default_features,
            observed_revision=observed_revision,
            executed=executed,
        )

    def pass_test(
        self,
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
    ):
        _ledger.pass_test(
            self,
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
            features=features,
            all_features=all_features,
            no_default_features=no_default_features,
            target=target,
            doc=doc,
            executed=executed,
            filtered_tests=filtered_tests,
        )

    def fail_test(
        self,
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
    ):
        _ledger.fail_test(
            self,
            token,
            manifest_path=manifest_path,
            package=package,
            test_target=test_target,
            test_filter=test_filter,
            lib=lib,
            bin_target=bin_target,
            tests=tests,
            executed=executed,
            failures=failures,
            returncode=returncode,
            failed_target=failed_target,
            compile_errors=compile_errors,
            tests_started=tests_started,
            doc=doc,
            failure_details=failure_details,
            filtered_tests=filtered_tests,
            project_backtrace=project_backtrace,
            cargo_output=cargo_output,
        )

    def close(self):
        _sandbox.close_sandbox_workspace(self)
