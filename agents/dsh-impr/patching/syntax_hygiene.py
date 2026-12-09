"""Pure Rust syntax hygiene, diagnostic parsing, diff notices, and test-isolation facade."""

from __future__ import annotations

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


def _load_rust_slicer():
    return _load_locate_module("rust_slicer.py")


_manifest = _load_locate_module("patching/hygiene/manifest_utils.py")
_text = _load_locate_module("patching/hygiene/text_editing.py")
_validator = _load_locate_module("patching/hygiene/rust_syntax_validator.py")
_rules = _load_locate_module("patching/hygiene/edit_hygiene_rules.py")
_smoke = _load_locate_module("patching/hygiene/untouched_test_and_smoke.py")

# Manifest & Cargo utilities
is_env_dependency_blocker = _manifest.is_env_dependency_blocker
_overlay_cached_lockfiles = _manifest._overlay_cached_lockfiles
_collect_crate_test_import_examples = _manifest._collect_crate_test_import_examples
_manifest_declares_no_std = _manifest._manifest_declares_no_std
_manifest_has_targets = _manifest._manifest_has_targets
_is_virtual_workspace_manifest = _manifest._is_virtual_workspace_manifest
_manifest_package_name = _manifest._manifest_package_name
_workspace_layout_globs = _manifest._workspace_layout_globs
_workspace_excluded_paths = _manifest._workspace_excluded_paths
_workspace_member_manifests = _manifest._workspace_member_manifests
_touch_crate_entry_mtime = _manifest._touch_crate_entry_mtime
_append_cargo_feature_flags = _manifest._append_cargo_feature_flags
_remove_readonly = _manifest._remove_readonly

# Text editing helpers
_contains_compression_placeholder = _text._contains_compression_placeholder
_format_edit_snippet = _text._format_edit_snippet
_changed_line_numbers = _text._changed_line_numbers
_apply_one_replacement = _text._apply_one_replacement

# Rust syntax validation
_mask_rust_noncode = _validator._mask_rust_noncode
_rust_has_substantive_code = _validator._rust_has_substantive_code
_format_line_window = _validator._format_line_window
_find_unclosed_noncode = _validator._find_unclosed_noncode
_syntax_rejection_error = _validator._syntax_rejection_error
_check_rust_syntax = _validator._check_rust_syntax

# Edit hygiene rules & AST/line helpers
_FN_SIG_RE = _rules._FN_SIG_RE
_TYPE_SIG_RE = _rules._TYPE_SIG_RE
inline_test_line_ranges = _rules.inline_test_line_ranges
touched_line_hits_inline_tests = _rules.touched_line_hits_inline_tests
_is_non_prod_rust_path = _rules._is_non_prod_rust_path
_edited_inline_test_warning = _rules._edited_inline_test_warning
find_unmodified_sibling_patterns = _rules.find_unmodified_sibling_patterns
_extract_brace_spans = _rules._extract_brace_spans
_collect_call_labels_in_src = _rules._collect_call_labels_in_src
_macro_invocation_callers = _rules._macro_invocation_callers
_detect_modified_fn_names = _rules._detect_modified_fn_names
_ckg_cross_file_impact_notice = _rules._ckg_cross_file_impact_notice

# Untouched-test exemption & smoke/snapshot diagnostics
_SMOKE_STOP_TOKENS = _smoke._SMOKE_STOP_TOKENS
_extract_diff_symbol_tokens = _smoke._extract_diff_symbol_tokens
_extract_cargo_json_diagnostics = _smoke._extract_cargo_json_diagnostics
_format_diagnostics_summary = _smoke._format_diagnostics_summary
_narrow_smoke_baseline_command = _smoke._narrow_smoke_baseline_command
_strip_snapshot_diff_noise = _smoke._strip_snapshot_diff_noise
_extract_smoke_failure_details = _smoke._extract_smoke_failure_details
_extract_snapshot_diff_hunks = _smoke._extract_snapshot_diff_hunks
_snapshot_hunks_differ = _smoke._snapshot_hunks_differ
_has_non_snapshot_panic = _smoke._has_non_snapshot_panic
_is_pure_insta_snapshot_failure = _smoke._is_pure_insta_snapshot_failure
_smoke_environment_failure = _smoke._smoke_environment_failure
_COMPILER_SUMMARY_MSG_RE = _smoke._COMPILER_SUMMARY_MSG_RE
_loc_in_untouched_tests = _smoke._loc_in_untouched_tests
_BROKEN_CONTRACT_SYM_RE = _smoke._BROKEN_CONTRACT_SYM_RE
evaluate_untouched_test_isolation_proof = _smoke.evaluate_untouched_test_isolation_proof
_contract_allows_untouched_inline_test_break = _smoke._contract_allows_untouched_inline_test_break
_compile_errors_only_in_untouched_inline_tests = _smoke._compile_errors_only_in_untouched_inline_tests
diag_is_impl_trait_mismatch = _smoke.diag_is_impl_trait_mismatch
