"""File, Rust investigation, and patch tools facade for agents/locate."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path


def _get_loader():
    mod = sys.modules.get("_dsh_impr_loader")
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location("_dsh_impr_loader", Path(__file__).with_name("_loader.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_dsh_impr_loader"] = mod
    spec.loader.exec_module(mod)
    return mod


_load_locate_module = _get_loader().load_locate_module
_syntax = _load_locate_module("patching/syntax_hygiene.py")
_patch_state = _load_locate_module("patching/patch_state.py")
_tool_defs = _load_locate_module("patching/tool_defs.py")

PatchState = _patch_state.PatchState
make_tools = _tool_defs.make_tools

is_env_dependency_blocker = _syntax.is_env_dependency_blocker
_overlay_cached_lockfiles = _syntax._overlay_cached_lockfiles
_SMOKE_STOP_TOKENS = _syntax._SMOKE_STOP_TOKENS
_extract_diff_symbol_tokens = _syntax._extract_diff_symbol_tokens
_collect_crate_test_import_examples = _syntax._collect_crate_test_import_examples
_manifest_declares_no_std = _syntax._manifest_declares_no_std
_manifest_has_targets = _syntax._manifest_has_targets
_is_virtual_workspace_manifest = _syntax._is_virtual_workspace_manifest
_manifest_package_name = _syntax._manifest_package_name
_workspace_member_manifests = _syntax._workspace_member_manifests
_touch_crate_entry_mtime = _syntax._touch_crate_entry_mtime
_strip_in_module_tests = _syntax._strip_in_module_tests
_extract_in_module_test_block = _syntax._extract_in_module_test_block
_contains_compression_placeholder = _syntax._contains_compression_placeholder
_load_rust_slicer = _syntax._load_rust_slicer
_mask_rust_noncode = _syntax._mask_rust_noncode
_extract_cargo_json_diagnostics = _syntax._extract_cargo_json_diagnostics
_format_diagnostics_summary = _syntax._format_diagnostics_summary
_narrow_smoke_baseline_command = _syntax._narrow_smoke_baseline_command
_rust_has_substantive_code = _syntax._rust_has_substantive_code
_strip_snapshot_diff_noise = _syntax._strip_snapshot_diff_noise
_extract_smoke_failure_details = _syntax._extract_smoke_failure_details
_ckg_cross_file_impact_notice = _syntax._ckg_cross_file_impact_notice
_extract_snapshot_diff_hunks = _syntax._extract_snapshot_diff_hunks
_snapshot_hunks_differ = _syntax._snapshot_hunks_differ
_has_non_snapshot_panic = _syntax._has_non_snapshot_panic
_is_pure_insta_snapshot_failure = _syntax._is_pure_insta_snapshot_failure
_smoke_environment_failure = _syntax._smoke_environment_failure
_append_cargo_feature_flags = _syntax._append_cargo_feature_flags
_resolve_in_module_test_target = _syntax._resolve_in_module_test_target
_is_static_manifest_only_test = _syntax._is_static_manifest_only_test
_format_line_window = _syntax._format_line_window
_find_unclosed_noncode = _syntax._find_unclosed_noncode
_syntax_rejection_error = _syntax._syntax_rejection_error
_check_rust_syntax = _syntax._check_rust_syntax
_format_edit_snippet = _syntax._format_edit_snippet
_changed_line_numbers = _syntax._changed_line_numbers
_apply_one_replacement = _syntax._apply_one_replacement
_FN_SIG_RE = _syntax._FN_SIG_RE
_TYPE_SIG_RE = _syntax._TYPE_SIG_RE
_detect_doctest_line_shift = _syntax._detect_doctest_line_shift
inline_test_line_ranges = _syntax.inline_test_line_ranges
touched_line_hits_inline_tests = _syntax.touched_line_hits_inline_tests
_edited_inline_test_warning = _syntax._edited_inline_test_warning
_eof_append_warning = _syntax._eof_append_warning
_top_use_rewrite_warning = _syntax._top_use_rewrite_warning
_UNTOUCHED_TEST_ADAPT_CODES = _syntax._UNTOUCHED_TEST_ADAPT_CODES
_UNTOUCHED_TRAIT_IMPL_MSG = _syntax._UNTOUCHED_TRAIT_IMPL_MSG
_COMPILER_SUMMARY_MSG_RE = _syntax._COMPILER_SUMMARY_MSG_RE
_loc_in_untouched_tests = _syntax._loc_in_untouched_tests
_compile_errors_only_in_untouched_inline_tests = _syntax._compile_errors_only_in_untouched_inline_tests
find_unmodified_sibling_patterns = _syntax.find_unmodified_sibling_patterns
_minimal_diff_edit_notices = _syntax._minimal_diff_edit_notices
_extract_brace_spans = _syntax._extract_brace_spans
_collect_call_labels_in_src = _syntax._collect_call_labels_in_src
_macro_invocation_callers = _syntax._macro_invocation_callers
_unimported_crate_path_hint = _syntax._unimported_crate_path_hint
_detect_modified_fn_names = _syntax._detect_modified_fn_names
_remove_readonly = _syntax._remove_readonly
