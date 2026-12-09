"""LangChain tool definitions assembler bound to PatchState."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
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


_config_mod = _load_locate_module("config.py")
_syntax = _load_locate_module("patching/syntax_hygiene.py")
_state_mod = _load_locate_module("patching/patch_state.py")
_rust_tools_mod = _load_locate_module("rust_tools.py")
_ctx_mod = _load_locate_module("patching/tool_builders/runtime_context.py")
_file_tools_mod = _load_locate_module("patching/tool_builders/file_tools.py")
_probe_tool_mod = _load_locate_module("patching/tool_builders/verifier_probe_tool.py")
_ckpt_tools_mod = _load_locate_module("patching/tool_builders/patch_checkpoint_tools.py")

_CFG = _config_mod.DEFAULT_CONFIG
PatchState = _state_mod.PatchState
ToolRuntimeContext = _ctx_mod.ToolRuntimeContext
BudgetNoticeDecorator = _ctx_mod.BudgetNoticeDecorator

_append_cargo_feature_flags = _syntax._append_cargo_feature_flags
_apply_one_replacement = _syntax._apply_one_replacement
_changed_line_numbers = _syntax._changed_line_numbers
_check_rust_syntax = _syntax._check_rust_syntax
_ckg_cross_file_impact_notice = _syntax._ckg_cross_file_impact_notice
_collect_crate_test_import_examples = _syntax._collect_crate_test_import_examples
_compile_errors_only_in_untouched_inline_tests = _syntax._compile_errors_only_in_untouched_inline_tests
_contains_compression_placeholder = _syntax._contains_compression_placeholder
_detect_modified_fn_names = _syntax._detect_modified_fn_names
_edited_inline_test_warning = _syntax._edited_inline_test_warning
_extract_snapshot_diff_hunks = _syntax._extract_snapshot_diff_hunks
_format_edit_snippet = _syntax._format_edit_snippet
_is_virtual_workspace_manifest = _syntax._is_virtual_workspace_manifest
_macro_invocation_callers = _syntax._macro_invocation_callers
_manifest_has_targets = _syntax._manifest_has_targets
_manifest_package_name = _syntax._manifest_package_name
_narrow_smoke_baseline_command = _syntax._narrow_smoke_baseline_command
_overlay_cached_lockfiles = _syntax._overlay_cached_lockfiles
_rust_has_substantive_code = _syntax._rust_has_substantive_code
_smoke_environment_failure = _syntax._smoke_environment_failure
_touch_crate_entry_mtime = _syntax._touch_crate_entry_mtime
_workspace_member_manifests = _syntax._workspace_member_manifests
find_unmodified_sibling_patterns = _syntax.find_unmodified_sibling_patterns


def make_tools(
    repo_path,
    benchmark_version=None,
    post_strip_check=True,
    instance_id=None,
    enable_ckg=True,
    enable_diag_enrichment=True,
    enable_semantic_ckg=True,
):
    """Return tools and state; call state.close() after the agent run."""
    repo = Path(repo_path).resolve(strict=True)
    if not repo.is_dir():
        raise ValueError(f"Not a directory: {repo}")
    state = PatchState(
        repo,
        post_strip_check=post_strip_check,
        instance_id=instance_id,
    )
    state.diag_enrichment_enabled = bool(enable_diag_enrichment)
    root = state.root.resolve()
    state._overlaid_lockfiles = set(_overlay_cached_lockfiles(root, instance_id))
    rust_env = None
    state.rust_info = None
    environment = _load_locate_module("rust_environment.py")
    if benchmark_version is not None:
        try:
            rust_env, state.rust_info = environment.prepare_rust_environment(
                root, benchmark_version, repo_path=repo, instance_id=instance_id
            )
            state.rust_env = rust_env
        except Exception:
            state.close()
            raise
    else:
        try:
            base_env = os.environ.copy()
            cache_info = environment.configure_cargo_cache(base_env, repo_path=repo, instance_id=instance_id)
            state.rust_env = base_env
            rust_env = base_env
            state.rust_info = cache_info
        except Exception:
            pass

    if isinstance(state.rust_env, dict) and (root / "Cargo.toml").is_file():
        try:
            if len(_workspace_member_manifests(state, root / "Cargo.toml")) >= _CFG.patching.large_workspace_member_threshold:
                default_jobs = _CFG.patching.default_cargo_build_jobs
                large_jobs = _CFG.patching.large_workspace_cargo_build_jobs
                cur_jobs = int(str(state.rust_env.get("CARGO_BUILD_JOBS") or default_jobs).strip() or default_jobs)
                if cur_jobs > int(large_jobs):
                    state.rust_env["CARGO_BUILD_JOBS"] = large_jobs
        except Exception:
            pass

    ctx = ToolRuntimeContext(state=state, root=root, rust_env=rust_env)

    rust_tools = _rust_tools_mod.make_rust_tools(root, ctx.resolve_path, rust_env)
    ckg_tool = None
    ckg_graph = None
    if enable_ckg:
        ckg_mod = ctx.load_local("rust_ckg")
        ckg_tool, ckg_graph = ckg_mod.make_rust_ckg_tool(root)
        ckg_graph.semantic_enabled = bool(enable_semantic_ckg)
    state.ckg = ckg_graph

    diagnostics = ctx.load_local("rust_diagnostics")
    cargo_check = diagnostics.make_cargo_check_tool(
        root,
        ctx.resolve_path,
        rust_env,
        on_result=state.record_check_result,
        ckg=ckg_graph,
        mask_cache=ctx.impact_mask_cache,
        is_untouched_test_only=state.is_untouched_test_only_diagnostics,
        enable_diag_enrichment=lambda: getattr(state, "diag_enrichment_enabled", True),
    )
    ctx.cargo_check_ref[0] = cargo_check.func
    cargo_test = ctx.load_local("cargo_testing").make_cargo_test_tool(
        root,
        ctx.resolve_path,
        diagnostics._simplify,
        state.start_test,
        state.pass_test,
        ctx.synchronized,
        state.fail_test,
        rust_env,
        compact_fn=diagnostics.compact_diagnostics,
        enrich_diagnostics=lambda diags, r, manifest_dir=None: diagnostics.attach_snippets_and_lookup(
            diags, r, manifest_dir=manifest_dir, ckg=ckg_graph, mask_cache=ctx.impact_mask_cache
        ),
        on_test_feedback=state.record_test_result,
        is_untouched_test_only=state.is_untouched_test_only_diagnostics,
        check_fn=cargo_check.func,
        enable_diag_enrichment=lambda: getattr(state, "diag_enrichment_enabled", True),
        on_diagnostics=(
            (lambda diags, r, manifest_dir=None: ckg_graph.ingest_compiler_diagnostics(diags, root=r, manifest_dir=manifest_dir))
            if (ckg_graph is not None and hasattr(ckg_graph, "ingest_compiler_diagnostics"))
            else None
        ),
    )
    ctx.cargo_test_ref[0] = cargo_test.func
    explain = ctx.load_local("rust_error_explain").make_rust_error_explain_tool(root, rust_env)
    symbols_mod = ctx.load_local("rust_symbols")
    ctx.symbols_mod = symbols_mod
    symbols = symbols_mod.make_rust_symbols_tool(root, ctx.resolve_path, ckg=ckg_graph, allow_ckg=bool(enable_ckg))

    read_file, write_file, edit_file = _file_tools_mod.build_file_tools(ctx)
    verifier_probe = _probe_tool_mod.build_verifier_probe_tool(ctx)
    revert_file, generate_patch, checkpoint = _ckpt_tools_mod.build_patch_checkpoint_tools(ctx)

    all_tools = [
        read_file, write_file, edit_file, revert_file, checkpoint, generate_patch,
        *rust_tools, cargo_check, cargo_test, symbols, *([ckg_tool] if ckg_tool is not None else []), explain, verifier_probe,
    ]
    decorator = BudgetNoticeDecorator(state)
    return [decorator.decorate(t) for t in all_tools], state
