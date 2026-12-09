"""Centralized configuration objects, scoring weights, error code catalogs, and limits for agents/dsh-impr."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType


@dataclass(frozen=True)
class EnvAndCliConfig:
    """Environment, proxy, API profile, and CLI defaults (resolved dynamically against os.environ)."""

    default_network_proxy: str = ""
    default_no_proxy: str = "localhost,127.0.0.1,::1"
    default_model_name_prefix: str = "dsh-impr"
    api_profile_prefixes: dict[str, str] = field(
        default_factory=lambda: {"yj": "YJ", "aliyun": "ALIYUN", "ollama2": "OLLAMA_2"}
    )
    default_api_limit: int = 150
    api_server_error_exit_code: int = 75
    container_task_marker: str = "/run/task"
    container_lockfiles_dir: str = "/cargo-cache/lockfiles"
    default_workspace_subdir: str = "test-agent-workspaces"
    checkout_subdir: str = "checkout"
    temp_workspace_prefix: str = "test-agent-"
    temp_patch_prefix: str = "test-patch-"
    toolchain_verify_attempts: int = 3
    toolchain_verify_timeout_sec: int = 60
    toolchain_retry_sleep_sec: float = 2.0
    ambient_cargo_timeout_sec: int = 15
    lockfile_v4_min_toolchain: tuple[int, int] = (1, 78)
    lockfile_scan_head_bytes: int = 1024
    default_rate_limit_max_wait_sec: float = 300.0
    default_retry_backoff_max_sec: float = 5.0

    def rate_limit_max_wait_sec(self) -> float:
        raw = os.environ.get("DSH_IMPR_RATE_LIMIT_MAX_WAIT_SEC", "").strip()
        if raw:
            try:
                return max(0.0, float(raw))
            except ValueError:
                pass
        return self.default_rate_limit_max_wait_sec

    def retry_backoff_max_sec(self) -> float:
        raw = os.environ.get("DSH_IMPR_RETRY_BACKOFF_MAX_SEC", "").strip()
        if raw:
            try:
                return max(5.0, float(raw))
            except ValueError:
                pass
        return self.default_retry_backoff_max_sec

    def network_proxy(self) -> str:
        return os.environ.get("DSH_IMPR_NETWORK_PROXY", self.default_network_proxy).strip()

    def repair_git_bin(self) -> str:
        return os.environ.get("DSH_IMPR_GIT_BIN", "").strip()

    def cargo_cache_root(self) -> Path:
        for env_name in ("RUSTBENCH_CARGO_CACHE_DIR", "DSH_IMPR_CARGO_CACHE_DIR"):
            explicit = os.environ.get(env_name, "").strip()
            if explicit:
                return Path(explicit)
        return Path.home() / ".cache" / "rustbench" / "cargo_target"

    def cargo_seed_dir(self) -> str:
        return os.environ.get("RUSTBENCH_CARGO_SEED_DIR", "").strip()

    def lockfiles_dir(self) -> Path | None:
        explicit = os.environ.get("RUSTBENCH_LOCKFILES_DIR", "").strip()
        if explicit:
            p = Path(explicit)
            return p if p.is_dir() else None
        cache_root = os.environ.get("RUSTBENCH_CARGO_CACHE_ROOT", "").strip()
        if cache_root:
            p = Path(cache_root) / "lockfiles"
            if p.is_dir():
                return p
        fallback = Path(self.container_lockfiles_dir)
        return fallback if fallback.is_dir() else None

    def all_features_enabled(self) -> bool:
        return os.getenv("RUSTBENCH_ALL_FEATURES", "1").lower() not in {"0", "false", "off"}

    def workspace_root(self) -> str:
        return os.environ.get("RUSTBENCH_WORKSPACE_ROOT", "").strip()

    def eval_toolchain_override(self) -> str:
        return os.environ.get("RUSTBENCH_EVAL_TOOLCHAIN_OVERRIDE", "").strip()


@dataclass(frozen=True)
class HistoryCompressionConfig:
    """Message compaction thresholds for LangChain conversation history."""

    keep_recent_steps: int = 18
    test_cutoff_steps: int = 2
    default_block_size: int = 2
    agent_block_size: int = 6
    ai_content_compact_threshold: int = 350
    ai_content_line_threshold: int = 6
    ai_content_head_lines: int = 3
    ai_content_tail_lines: int = 2
    ai_content_head_chars: int = 180
    ai_content_tail_chars: int = 80
    short_tool_output_threshold: int = 300
    failed_tests_preview_cap: int = 20
    compiler_errors_cap: int = 5
    error_msg_preview_chars: int = 120
    symbols_preview_cap: int = 8
    first_line_preview_chars: int = 100


@dataclass(frozen=True)
class RustErrorCodeCatalog:
    """Canonical Rust compiler error code sets and diagnostic remediation hints."""

    category_codes: dict[str, frozenset[str]] = field(
        default_factory=lambda: {
            "ownership_move": frozenset({"E0382", "E0507", "E0508", "E0509"}),
            "borrow_conflict": frozenset({"E0499", "E0500", "E0501", "E0502", "E0503", "E0505", "E0506", "E0596"}),
            "lifetime": frozenset({"E0106", "E0310", "E0311", "E0495", "E0515", "E0521", "E0597", "E0621", "E0716"}),
            "trait_bound": frozenset({"E0277", "E0276", "E0271"}),
            "type_mismatch": frozenset({"E0308"}),
        }
    )
    lifetime_unit_codes: frozenset[str] = frozenset({
        "E0491", "E0195", "E0106", "E0495", "E0621", "E0312", "E0759", "E0803",
    })
    cascade_error_codes: frozenset[str] = frozenset({
        "E0004", "E0061", "E0308", "E0063", "E0560", "E0046", "E0023", "E0027", "E0532", "E0599", "E0277",
    })
    remediation_hints: dict[str, str] = field(
        default_factory=lambda: {
            "ownership_move": "Value was moved. Consider borrowing (&/&mut), cloning (.clone()) if Clone is implemented, or restructuring usage before the move.",
            "borrow_conflict": "Conflicting mutable/immutable borrow. Try narrowing borrow scope, separating read/write operations, or using interior mutability if needed.",
            "lifetime": "Lifetime mismatch or reference outlives referent. Check if an owned value should be stored, or adjust lifetime annotations on the struct/function.",
            "trait_bound": "Required trait bound is unsatisfied. Check if the type needs deriving/implementing the trait, an in-scope import (`use ...`), or a where clause.",
            "type_mismatch": "Types do not match. Check expected vs found types, Result/Option unwrapping (.unwrap()/?), or conversions (.into(), as, deref).",
        }
    )
    code_hints: dict[str, str] = field(
        default_factory=lambda: {
            "E0599": "No method found on type. Check if the required trait is in scope (`use ...`), or if a deref/conversion is missing.",
            "E0425": "Unresolved name. Check `use` imports, typo, or feature flags.",
            "E0433": "Unresolved module or crate. Check `use` path, extern crate, or Cargo.toml dependencies.",
            "E0432": "Unresolved import. Verify the crate name, module path, or re-exports in src/lib.rs, and check if a feature flag is needed in Cargo.toml.",
            "E0412": "Type name not in scope. Check if `use ...` is missing or if the type requires a generic parameter.",
            "E0405": "Trait not in scope. Check if `use ...` is needed to bring the trait into scope before using or implementing it.",
            "E0753": "Inner doc comment `//!` or attribute `#![...]` used in an invalid context. Inner attributes must appear at the top of the file before other items.",
            "E0282": "Type cannot be inferred. Add an explicit type annotation (e.g. `let x: TargetType = ...` or `::<Type>`).",
            "E0061": "Mismatched number of function arguments. Inspect the function signature with rust_symbols(name=..., kind='fn').",
            "E0407": "Method definition not in trait. Verify method name spelling and check the trait definition.",
            "E0616": "Field is private. Use public accessor methods or add visibility in the defining module.",
            "E0624": "Associated item is private. Check item visibility or use public constructor/methods.",
            "E0609": "No such field on type. Check exact struct fields or accessor methods in Type Context.",
            "E0560": "Unknown struct field in literal/pattern. Check exact struct field names in Type Context.",
            "E0063": "Missing struct field(s) in initializer. Supply all required fields or use an existing constructor.",
        }
    )


@dataclass(frozen=True)
class WorkspaceScanConfig:
    """Directory exclusion sets and test path markers."""

    ckg_skip_dirs: frozenset[str] = frozenset({
        ".git", "target", ".cargo", "node_modules", "vendor",
    })
    ckg_test_dirs: frozenset[str] = frozenset({"tests", "benches", "examples"})
    search_skip_dirs: frozenset[str] = frozenset({
        ".git", "target", ".cargo", "node_modules", "vendor",
    })
    dirty_asset_dirs: frozenset[str] = frozenset({
        "tests", "snapshots", "schemas", "golden", "fixtures", "testdata",
    })
    non_prod_prefixes: tuple[str, ...] = ("tests/", "benches/", "examples/")
    max_scan_file_bytes: int = 400_000
    search_max_file_bytes: int = 1_048_576
    read_lines_default_window: int = 100
    read_lines_max_window: int = 500
    search_overflow_file_cap: int = 60


@dataclass(frozen=True)
class CkgConfig:
    """Parameters and scoring weights for Rust CKG parsing, retrieval, slicing, and fault chains."""

    norm_snippet_limit: int = 240
    max_comma_items: int = 16
    comma_item_limit: int = 90
    body_bm25_k1: float = 1.5
    body_bm25_b: float = 0.75
    struct_bm25_k1: float = 1.2
    struct_bm25_b: float = 0.5
    rrf_body_weight: float = 0.6
    rrf_struct_weight: float = 0.4
    rrf_k: float = 60.0
    preferred_crate_boost: float = 2.0
    struct_strong_type_boost: float = 4.0
    struct_strong_other_boost: float = 2.5
    struct_ident_boost: float = 1.0
    slice_max_inter_syms: int = 120
    hub_caller_degree_threshold: int = 30
    weight_issue_contract: float = 2.0
    weight_bm25_seed: float = 0.5
    weight_issue_type_overlap: float = 1.0
    weight_ochiai: float = 2.5
    weight_slice_specificity: float = 2.5
    typed_receiver_bonus: float = 1.4
    compiler_verified_edge_bonus: float = 2.2
    conflicting_receiver_penalty: float = 3.5
    hub_damp_penalty: float = 1.5
    stopword_penalty: float = 2.0
    has_body_bonus: float = 0.3
    hop_same_file_bonus: float = 1.2
    hop_same_crate_bonus: float = 0.6
    hop_imported_crate_bonus: float = 0.8
    hop_unimported_cross_crate_penalty: float = 2.0


@dataclass(frozen=True)
class DiagnosticsAndSlicerConfig:
    """Budgets and caps for rustc diagnostic formatting, enrichment, impact, and window slicing."""

    max_warnings: int = 10
    max_errors: int = 12
    warning_budget_with_errors: int = 5
    cluster_min_count: int = 2
    cluster_also_at_cap: int = 8
    clean_stderr_max_chars: int = 2000
    snippet_context_lines: int = 2
    snippet_max_total_chars: int = 4000
    snippet_max_window_span: int = 12
    snippet_line_max_chars: int = 180
    lookup_time_budget_sec: float = 5.0
    lookup_max_diags: int = 5
    lookup_type_ctx_max_chars: int = 700
    cascade_max_groups: int = 4
    cascade_max_snippets: int = 4
    cascade_snippet_chars_cap: int = 1200
    ownership_witness_max_lines: int = 36
    ownership_witness_max_chars: int = 1800
    macro_expansion_max_depth: int = 4
    macro_bridge_max_chars: int = 1200
    cargo_check_timeout_sec: int = 120
    slicer_max_chars: int = 7500
    slicer_max_display_lines: int = 56
    slicer_verbatim_root_max_lines: int = 120
    slicer_max_verbatim_roots: int = 2
    impact_max_consumers: int = 12
    impact_max_symbols_per_file: int = 8
    impact_trait_impl_limit: int = 10
    impact_format_max_chars: int = 4000
    sibling_contracts_max_entries: int = 5
    sibling_contracts_max_chars: int = 1600


@dataclass(frozen=True)
class PatchingAndTestingConfig:
    """Timeouts, bounds, and telemetry limits for PatchState, Cargo testing, tools, and repair units."""

    cargo_test_default_timeout_sec: int = 300
    cargo_test_max_timeout_sec: int = 1800
    cargo_test_compact_output_limit: int = 16000
    cargo_metadata_timeout_sec: int = 60
    existing_tests_compile_timeout_sec: int = 90
    git_diff_timeout_sec: int = 20
    git_checkout_timeout_sec: int = 30
    git_worktree_cleanup_timeout_sec: int = 30
    baseline_cmd_timeout_sec: int = 90
    smoke_test_timeout_sec: int = 90
    post_strip_check_timeout_sec: int = 120
    baseline_compile_timeout_sec: int = 300
    probe_default_timeout_sec: int = 120
    probe_min_timeout_sec: int = 20
    probe_max_timeout_sec: int = 300
    probe_baseline_max_timeout_sec: int = 90
    large_workspace_member_threshold: int = 20
    default_cargo_build_jobs: str = "8"
    large_workspace_cargo_build_jobs: str = "2"
    read_file_default_window: int = 200
    read_file_max_ranges: int = 8
    read_file_preview_line_threshold: int = 400
    read_file_preview_byte_threshold: int = 24000
    read_file_preview_head_lines: int = 120
    read_file_preview_tail_lines: int = 30
    budget_warning_threshold: int = 10
    read_only_warning_calls: int = 15
    repair_unit_unchecked_edits: int = 6
    repair_unit_output_tail_chars: int = 1800


@dataclass(frozen=True)
class OrchestrationPolicyConfig:
    """Stage budgets, retry caps, CoSIL Soft Pruner weights, watchdog pacing, and prompt caps."""

    default_max_api_calls: int = 150
    llm_temperature: int = 0
    llm_timeout_sec: int = 180
    llm_max_retries: int = 3
    gateway_max_safety_retries: int = 2
    gateway_retry_sleep_sec: float = 0.5
    max_cross_role_bounces: int = 2
    det_qa_round_cap: int = 2
    det_qa_total_cap: int = 5
    verifier_probe_hard_cap: int = 6
    verifier_probe_warn_at: int = 4
    verifier_skip_wall_clock_sec: int = 2400
    cosil_non_prod_penalty: float = -1.0
    cosil_contract_hit_weight: float = 0.45
    cosil_contract_overlap_weight: float = 0.30
    cosil_frontier_hit_weight: float = 0.35
    cosil_focused_reread_weight: float = 0.30
    cosil_ckg_structured_weight: float = 0.25
    cosil_generic_stopword_penalty: float = -0.35
    cosil_falsified_node_penalty: float = -0.50
    cosil_keep_threshold: float = 0.25
    cosil_ctx_nodes_cap: int = 12
    cosil_visible_nodes_cap: int = 10
    cosil_pruned_nodes_cap: int = 24
    cosil_enum_match_limit: int = 4


TOPOLOGIES = ("adaptive", "fixed", "single")


@dataclass(frozen=True)
class AblationConfig:
    """Explicit component ablation switches for controlled empirical evaluation."""

    topology: str = "adaptive"
    ckg_enabled: bool = True
    semantic_ckg_enabled: bool = True
    cosil_enabled: bool = True
    verifier_probe_enabled: bool = True
    repair_units_enabled: bool = True
    candidate_comparison_enabled: bool = True
    diag_enrichment_enabled: bool = True
    test_compat_mode: str = "contract_scoped"


@dataclass(frozen=True)
class DshImprConfig:
    """Root configuration bundle for agents/dsh-impr."""

    env: EnvAndCliConfig = field(default_factory=EnvAndCliConfig)
    history: HistoryCompressionConfig = field(default_factory=HistoryCompressionConfig)
    errors: RustErrorCodeCatalog = field(default_factory=RustErrorCodeCatalog)
    scan: WorkspaceScanConfig = field(default_factory=WorkspaceScanConfig)
    ckg: CkgConfig = field(default_factory=CkgConfig)
    diag_slicer: DiagnosticsAndSlicerConfig = field(default_factory=DiagnosticsAndSlicerConfig)
    patching: PatchingAndTestingConfig = field(default_factory=PatchingAndTestingConfig)
    orchestration: OrchestrationPolicyConfig = field(default_factory=OrchestrationPolicyConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)


DEFAULT_CONFIG = DshImprConfig()
