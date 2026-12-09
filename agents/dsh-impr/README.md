# dsh-impr: Contract-Driven Adaptive Multi-Agent Rust Repair Workflow

`dsh-impr` is an adaptive multi-agent Rust issue-resolution framework (`Navigator`, `Architect`/`Suggester`, `Fixer`, `Verifier`) organized into modular `ckg/`, `orchestration/`, and `patching/` packages. It combines a toolchain-free `tree-sitter-rust` AST Code Knowledge Graph (**CKG**), **CoSIL**-style code-graph exploration, deterministic adaptive entry routing, dependency-closed repair units, compiler-diagnostic enrichment, and read-only executable verification probes.

CKG (`ckg_enabled=True`) and CoSIL (`cosil_enabled=True`) are enabled by default and can be toggled independently via `--no-ckg` and `--no-cosil`.

---

## Architecture & Execution Flow

1. **Deterministic Pre-Retrieval & Two-Stage Hierarchical Routing (`orchestration/entry_routing.py`, `orchestration/contracts_and_routing.py`)**:
   - Before invoking an LLM, `agent.py` invokes `run_graph_agent(..., skip_initial_navigator=True)` and runs `_init_direct_fixer_state`:
     - Extracts lexical API/file anchors (`extract_issue_contract`) and workspace manifest summaries (`_build_workspace_summary`).
     - Runs CatCoder-style structure-preserving BM25+RRF retrieval (`ckg/bm25_retriever.py`), 1-hop Type Context extraction (`extract_type_context`), fault-chain construction (`ckg/fault_chains.py`), horizontal trait/cross-binary scope checks (`ckg/scope_analyzer.py`), and inter-procedural reduced test slice selection `T_R` (`ckg/cargo_test_selector.py`).
     - **Stage 1 — Entry Gate (`_select_initial_entry_node`)**: routes to **`fixer`** (Fast Path) only for high-confidence localized issues below cross-file fanout thresholds; routes blind/low-confidence retrieval, proc-macro/AST-facade-only anchors, or planned-scope issues to **`navigator`** for exploration first (never jumping straight to `suggester` before localization is verified).
     - **Stage 2 — Planning Gate (`route_after_navigation`)**: evaluates the verified `LocalizationBundle` after `Navigator` completes and selects **`fast`** (`fixer`) vs **`planned`** (`suggester` for wide-fanout trait contracts with `>= 3` external impl/bound files, crate-wide RPITIT lifetime/trait signatures, `>= 2` exhaustive `pub enum`/`pub struct` consumers, cross-file `#[macro_export]` macros, multi-crate anchored/localized root causes, `>= 5` core files, cross-binary refactors, or registered/multi-module new public APIs). Horizontal sibling candidates are discovered via `(T_custom, F_pub, M_parent)` graph isomorphism (`detect_isomorphic_siblings`).

2. **LangGraph Multi-Agent State Machine (`orchestration/graph_runner.py`, `orchestration/nodes/`)**:
   - **`Navigator` (`nodes/navigator_node.py`, `orchestration/cosil.py`)**: Explores the codebase via `read_file`, `search_code`, `rust_symbols`, and `inspect_rust_neighborhood` with CoSIL `visible_nodes`/`context_nodes` frontier tracking, Soft Pruner cache gating, `discard_node` backtracking, short-context wrap-up, and Reflective Alignment, and emits `LocalizationBundle`.
   - **`Architect / Suggester` (`nodes/suggester_node.py`)**: Audits Rust trait/lifetime/API contracts in a clean context, emits `RepairPlan` with dependency-aware `repair_units` and an additive `companion_checklist`, and handles demand-driven two-mechanism comparison (`repair_candidates.py`).
   - **`Fixer` (`nodes/fixer_node.py`)**: Executes dependency-closed repair units managed by `RepairUnitCoordinator` (`repair_units.py`) in a continuous session with block-aligned history compaction (`history_compactor.py`), tool interception (`orchestration/tool_interceptors.py`), write-time Rust syntax/test-fixture isolation guardrails, CKG downstream impact notices (`rust_impact.py`), and compiler-diagnostic lookups (`rust_diagnostics.py`).
   - **`Deterministic QA` (`nodes/det_qa_node.py`, `orchestration/qa_checks.py`, `orchestration/qa/`)**: Verifies compilation against the unpatched baseline, `T_R`/existing-test smoke, pre-existing test-fixture isolation, diff hygiene, and API contract completeness, with bounded retries, failure-typed escalations, and zero-progress replan pruning.
   - **`Verifier` (`nodes/verifier_node.py`)**: Runs an independent semantic audit backed by read-only `verifier_probe` (`existing_test`, `assertion`, `snapshot`), enforcing evidence-backed rejections.
   - **`Fallback` (`nodes/fallback_node.py`, `orchestration/qa/fallback_recovery.py`)**: Recovers the best compiling snapshot with hygiene and inline-test conflict stripping if API budget or retries are exhausted.

---

## Core Mechanisms

### Verifier Sandbox Probe (`patching/tool_builders/verifier_probe_tool.py`)
`verifier_probe` supplies the `Verifier` with read-only execution evidence instead of pure text reasoning:
- `probe_type='existing_test'`: runs an existing Cargo test target and reports exit code, pass/fail counts, failed test names, and output tails.
- `probe_type='assertion'`: mounts a temporary integration assertion test under `tests/`, compiles and executes it (with optional `compare_baseline=True` against the unpatched checkout), and removes the temporary file afterward.
- `probe_type='snapshot'`: runs snapshot targets and extracts `insta` snapshot diff hunks.

### CKG Impact Injection & Diagnostic Enrichment (`rust_impact.py`, `rust_diagnostics.py`)
- `rust_impact.py` computes producer → consumer impact surfaces (cross-file call sites, `trait`/`impl` surfaces, `enum` `match` sites with `_` wildcard hazard detection, and `macro_rules!` callers), preloading top consumers into `shared_read_excerpts` and surfacing live impact notices on `edit_file`/`write_file`.
- `rust_diagnostics.py` parses Cargo JSON diagnostics, clusters identical errors (`also_at`), attaches source windows, enriches `E0599`, `E0609`, `E0560`, `E0063`, `E0308`, `E0425`, `E0412`, `E0405`, `E0432`, `E0433`, and `E0277` via CKG/symbol/re-export/trait-impl lookups, and aggregates multi-file errors into `cross_file_cascade` summaries.

### Dependency-Aware Repair Units (`repair_units.py`)
`submit_repair_plan` accepts optional `repair_units` specifying `unit_id`, `description`, `edit_indices`, `depends_on`, `verification` (`cargo_check`/`cargo_test` targets), `expected_outcome`, and `refutation_signals`:
- File-overlapping units and dependency cycles are automatically merged into disjoint compilable units.
- Ready units execute sequentially; compile checks (`no_run=True` / `cargo_check`) are tracked separately from runtime test verification.
- Escalation and replanning retain unrelated verified edits and roll back only failed units and their dependents.

### Contract-Scoped Untouched-Test Isolation (`patching/hygiene/untouched_test_and_smoke.py`)
`evaluate_untouched_test_isolation_proof` enforces backward-compatible evolution while preventing unrequested API breakages from hiding behind test isolation:
- Requires `--test-compat-mode=contract_scoped` (under `--test-compat-mode=strict`, any pre-existing test compile failure fails closed), structural error codes (`E0063`, `E0560`, `E0046`, `E0053`, `E0061`, `E0195`), strictly untouched test locations, and causal production diff attribution.
- Public/external `tests/` breakages are permitted only when explicitly authorized by the issue contract; runtime assertion failures in pre-existing inline `#[cfg(test)]` blocks remain blocking regressions.

### Demand-Driven Mechanism Comparison (`repair_candidates.py`)
`CandidatePolicy` operates within existing roles and budgets without spawning fixed parallel proposers. By default, a single causal mechanism (`A`) is planned and implemented; a lightweight two-candidate comparison (`A` vs. `B`) opens only upon unresolved localization chain ambiguity, current-revision Cargo verification counterevidence, or sustained production-scope growth, ranking admissible candidates deterministically by contract completeness, execution evidence, and dependency compatibility.

---

## Modular Package Layout

- **Entry, Config & Core Facades**:
  - `agent.py`: CLI entry point, API/environment resolution, history compression hook, and runner invocation.
  - `_loader.py`: Idempotent module loader caching internal modules under `_dsh_impr_internal.*` and shared modules under `_dsh_impr_shared.*`.
  - `config.py`: Centralized immutable configuration (`DshImprConfig`: `env`, `history`, `errors`, `scan`, `ckg`, `diag_slicer`, `patching`, `orchestration`, `ablation`).
  - `regex_catalog.py`, `agent_prompts.py`, `agent_trace.py`, `history_compactor.py`, `multi_agent.py`, `repair_units.py`, `repair_candidates.py`, `tools.py`.
- **Rust Static/Dynamic Analysis & Toolchain**:
  - `rust_ckg.py` + `ckg/` (`ast_parser.py`, `workspace_index.py`, `neighborhood_queries.py`, `bm25_retriever.py`, `cargo_test_selector.py`, `scope_analyzer.py`, `fault_chains.py`).
  - `rust_lexer.py`, `rust_slicer.py`, `rust_impact.py`, `rust_diagnostics.py`, `cargo_testing.py`, `rust_tools.py`, `rust_environment.py`, `rust_symbols.py`, `rust_error_explain.py`.
- **`orchestration/`**:
  - `common.py`, `facade_hooks.py`, `blackboard_views.py`, `entry_routing.py`, `contracts_and_routing.py`, `context_and_handoff.py`, `cosil.py`, `handoff_validators.py`, `tool_interceptors.py`, `prompt_builder.py`, `prompts_and_telemetry.py`, `qa_checks.py`, `role_tools_and_llm.py`, `graph_runner.py`.
  - `nodes/`: `navigator_node.py`, `suggester_node.py`, `fixer_node.py`, `det_qa_node.py`, `verifier_node.py`, `fallback_node.py`.
  - `qa/`: `static_audits.py`, `fallback_recovery.py`.
- **`patching/`**:
  - `patch_state.py`, `syntax_hygiene.py`, `tool_defs.py`, `cargo_support.py`.
  - `hygiene/`: `manifest_utils.py`, `text_editing.py`, `rust_syntax_validator.py`, `edit_hygiene_rules.py`, `untouched_test_and_smoke.py`.
  - `state/`: `sandbox.py`, `checkpoints.py`, `regression_ledger.py`, `baseline_runner.py`, `watchdog.py`.
  - `tool_builders/`: `runtime_context.py`, `file_tools.py`, `verifier_probe_tool.py`, `patch_checkpoint_tools.py`.

---

## Installation & CLI Usage

Install dependencies:

```bash
pip install -r agents/dsh-impr/requirements.txt
```

Configure `API_KEY`, `MODEL`, and `BASE_URL` (or named profiles `YJ_*`, `ALIYUN_*`, `OLLAMA_2_*`) in the project-root `.env`, then run from the repository root against an isolated checkout:

```bash
python agents/dsh-impr/agent.py \
  --repo /path/to/checkout \
  --instance-id owner__repo-123 \
  --issue-file /path/to/issue.txt \
  --dataset data/rustbench-all.jsonl \
  --output patch/dsh-impr.jsonl
```

### Key CLI Options

- `--api {yj,aliyun,ollama2}` / `--model <name>`: Select an API profile from `.env` or override the model.
- `--api-limit <N>` / `--max-api-calls <N>`: Cap model HTTP requests (defaults to `API_LIMIT=150`).
- `--topology {adaptive,fixed,single}`: Orchestration topology (`adaptive` default dynamic router, `fixed` full pipeline without shortcuts, `single` direct single-agent ReAct baseline).
- `--no-ckg`: Disable deterministic Rust CKG retrieval, routing, `T_R` selection, and impact analysis (`inspect_rust_neighborhood` omitted).
- `--no-cosil`: Disable CoSIL frontier tracking, Soft Pruner gating, and Reflective Alignment while retaining CKG graph queries.
- `--no-verifier-probe`: Disable Verifier execution probe.
- `--no-candidate-comparison`: Disable A/B candidate mechanism comparison gate (plan/repair using mechanism A only).
- `--no-repair-units` / `--no-diag-enrichment`: Disable dependency-partitioned repair units or compiler diagnostic slicing/cascade enrichment.
- `--test-compat-mode {contract_scoped,strict}`: Compatibility policy when untouched pre-existing tests fail to compile against production edits (`contract_scoped` default; `strict` fails closed on any untouched test compile error).
- `--model-name-prefix <prefix>`: Prefix for `model_name_or_path` in output JSONL records (default: `dsh-impr`).
- `--dataset <jsonl>` or `--rust-toolchain <ver>`: Resolve or pin the Rust evaluation toolchain (`--harness-root` defaults to `Rust-bench/`).
- `--trace-dir <dir>`: Output directory for JSONL traces (defaults to `<output dir>/traces/<run-id>.jsonl`).

Environment variables:
- `DSH_IMPR_NETWORK_PROXY`: Optional HTTP(S) proxy URL (disabled by default).
- `DSH_IMPR_GIT_BIN`: Optional git executable/bin directory prepended to `PATH`.
- `RUSTBENCH_CARGO_CACHE_DIR` / `DSH_IMPR_CARGO_CACHE_DIR`: Optional shared Cargo target cache directory (defaults to `~/.cache/rustbench/cargo_target`).

Predictions are appended as JSONL records (`model_name_or_path` set to `<prefix>__<model>`, default `dsh-impr__<model>`) for evaluation with the `Rust-bench` harness or `suites/` runners (`--agent dsh-impr`).
