# Rust-SWE-bench: Evaluating and Improving Automated Repository-Level Rust Issue Resolution with LLM-based Agents

[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b.svg)](https://arxiv.org/)
[![Dataset](https://img.shields.io/badge/Dataset-user2f86%2Frustbench-blue.svg)](https://huggingface.co/datasets/user2f86/rustbench)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)]()
[![Rust](https://img.shields.io/badge/Rust-2021%20Edition-orange.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)]()

This repository contains the official dataset, evaluation harness, agent frameworks, baselines, and reproduction suites for the paper:
> **Evaluating and Improving Automated Repository-Level Rust Issue Resolution with LLM-based Agents**  
> *Jiahong Xiang, Wenxiao He, Xihua Wang, Hongliang Tian, Yuqun Zhang*

---

## 📑 Table of Contents
- [Overview](#-overview)
- [Repository Structure](#-repository-structure)
- [API & Environment Configuration](#-api--environment-configuration)
- [Rust-bench Evaluation Harness](#-rust-bench-evaluation-harness)
  - [System Requirements](#system-requirements)
  - [Installation](#installation)
  - [Building Benchmark Docker Images](#building-benchmark-docker-images)
  - [Evaluating Model Predictions](#evaluating-model-predictions)
  - [Benchmark Construction & Curation](#benchmark-construction--curation)
- [RustForger: Dynamic Tracing Agent](#-rustforger-dynamic-tracing-agent)
  - [Key Architecture & Features](#key-architecture--features)
  - [Building `rustforger-tracer`](#building-rustforger-tracer)
  - [Running RustForger](#running-rustforger)
  - [Extracting Patches](#extracting-patches)
  - [Repair Records & Traces](#repair-records--traces)
- [Agents & Baselines](#-agents--baselines)
  - [SWE-agent (`agents/swe_agent`)](#swe-agent-agentsswe_agent)
  - [Normal Baseline (`agents/normal`)](#normal-baseline-agentsnormal)
  - [DSH-IMPR Multi-Agent (`agents/dsh-impr`)](#dsh-impr-multi-agent-agentsdsh-impr)
- [Benchmark Suites (`suites/testset10`, `suites/testset` & `suites/experimentset`)](#-benchmark-suites-suitestestset10-suitestestset--suitesexperimentset)
- [Reproduction Suites](#-reproduction-suites)
  - [Trajectory Replay (`reproduce/reproduction-replay`)](#trajectory-replay-reproducereproduction-replay)
- [Study Materials & Evaluation Artifacts](#-study-materials--evaluation-artifacts)
- [Citation](#-citation)

---

## 📖 Overview

The Rust programming language enforces strict static semantics (ownership, borrowing, lifetimes, and complex trait systems), creating significant challenges for automated software engineering agents. 

To bridge the gap between LLM agents and the Rust ecosystem, this project provides:

1. **Rust-SWE-bench**: The first large-scale, repository-level benchmark dedicated to real-world Rust software engineering. It contains **500 carefully vetted, repository-level tasks** (originally 34 Rust crates on Hugging Face at [`user2f86/rustbench`](https://huggingface.co/datasets/user2f86/rustbench); updated in [`data/rustbench-all.jsonl`](data/rustbench-all.jsonl) to **43 repositories** / **500 / 500** cacheable tasks by replacing the 9 unbuildable `sharkdp/bat` instances with 9 verified 2025–2026 tasks from [`data/rustbench-2025-2026-9.jsonl`](data/rustbench-2025-2026-9.jsonl)).
2. **Comprehensive Empirical Study**: Evaluation of leading agent architectures (SWE-agent, OpenHands, Agentless, AutoCodeRover) paired with state-of-the-art LLMs (Claude-3.7-Sonnet, GPT-4o, OpenAI o4-mini, Qwen3).
3. **RustForger**: A novel agentic repair framework specifically designed for Rust. It features an isolated testing environment, AST-based macro instrumentation (`syn` / `quote`), concurrent call-stack tracking, and dynamic execution tracing via `trace_cli`. RustForger achieves a **28.6% issue resolution rate** with Claude-3.7-Sonnet on Rust-SWE-bench, outperforming existing baselines by 34.9%.

---

## 📂 Repository Structure

```text
Rust-SWE-Bench/
├── data/                        # Shared canonical datasets (neutral center)
│   ├── rustbench-all.jsonl      # 500 benchmark tasks & metadata (43 repositories; 500 / 500 cacheable)
│   ├── rustbench-2025-2026-9.jsonl  # 9 gold-verified tasks curated from 2025–2026 repositories
│   └── rb_all_bug_report.json   # Bug reports (621 entries)
│
├── Rust-bench/                  # Core evaluation harness (forked from SWE-bench for Rust)
│   ├── swebench/
│   │   ├── harness/             # Docker build, test execution, and grading harness
│   │   ├── versioning/          # Task environment & commit versioning
│   │   └── collect/             # Issue and task collection utilities
│   └── setup.py                 # Installs the `swebench` python package
│
├── agents/                      # All evaluated & developed agent systems as equal peers
│   ├── shared/                  # Deduplicated shared modules (trace, symbols, parser, baseline runtime, candidates)
│   ├── normal/                  # Generic LangChain ReAct baseline
│   ├── dsh-impr/                # Adaptive Rust multi-agent workflow with decoupled CKG & CoSIL (`--no-ckg`, `--no-cosil`)
│   ├── single/                  # Direct-entry multi-agent variant (`skip_initial_navigator=True`)
│   ├── rustforger/              # ICSE'26 RustForger dynamic tracing agent & `rustforger-tracer`
│   ├── swe_agent/               # SWE-agent adapted for Rust projects
│   ├── openhands/               # ICLR'25 OpenHands CodeActAgent adapted for Rust projects
│   ├── agentless/               # FSE'25 Agentless 3-phase pipeline adapted for Rust projects
│   └── specrover/               # ICSE'25 SpecRover (AutoCodeRover-v2) multi-agent baseline adapted for Rust projects
│
├── suites/                      # Frozen benchmark suites & shared execution orchestrator
│   ├── common/                  # Shared runner (`runner.py`), difficulty scorer (`difficulty.py`) & Cargo offline cache (`cache_cargo.py`)
│   ├── testset10/               # 10-task test set (`manifest.json`, `testbench10`; 8 Medium, 2 Hard)
│   ├── testset/                 # 50-task stratified test set & run re-aggregator (`manifest.json`, `testbench`, `reclassify_runs.py`)
│   └── experimentset/           # 100-task experiment set (`manifest.json`, `experimentbench`)
│
├── reproduce/                   # Trajectory replay suite (`reproduction-replay`)
├── material/                    # Experimental data, manual review sheets, and sample logs
├── figures/                     # Publication figures & plotting scripts
├── pyproject.toml               # Root project anchor & pytest configuration
├── .env.example                 # Environment variables template
└── .env                         # Local API credentials & model settings (keep private)
```

---

## ⚙️ API & Environment Configuration

Copy `.env.example` to `.env` in the repository root and set your API keys:

```bash
cp .env.example .env
```

Configure the following fields:

```dotenv
BASE_URL=https://api.openai.com/v1
API_KEY=your_api_key_here
MODEL=claude-3-7-sonnet-20250219
GITHUB_TOKEN=your_github_token_here
API_LIMIT=150
# Optional overrides for non-Jifang environments:
# RUSTBENCH_ROOT=
# RUSTBENCH_HOST_ROOT=
# RUSTBENCH_DATA_DIR=
# RUSTBENCH_PROXY=
```

- **`BASE_URL`**: OpenAI-compatible API endpoint URL (supports official OpenAI, Anthropic via proxy, Azure, Ollama, etc.).
- **`API_KEY`**: Your model API key.
- **`MODEL`**: Target model identifier (e.g., `claude-3-7-sonnet-20250219`, `gpt-4o-2024-05-13`, `o4-mini`).
- **`GITHUB_TOKEN`**: Personal access token used for cloning repositories and fetching metadata.
- **`API_LIMIT`**: Positive integer setting the maximum model HTTP requests allowed per repair attempt (defaults to `150`).
- **Named API Profiles**: `agents/` runners and `suites/common/runner.py` also support `--api {yj,aliyun,ollama2}` using `YJ_*`, `ALIYUN_*`, or `OLLAMA_2_*` variables (`*_BASE_URL`, `*_API_KEY`, `*_MODEL`) when generic `API_KEY`/`MODEL` are unset.

*Note: Environment variables exported in your current shell take precedence over `.env`.*

---

## 🚀 Rust-bench Evaluation Harness

`Rust-bench` is the execution and evaluation framework adapted from SWE-bench to support cargo workspaces, Rust toolchain versioning, and containerized compilation.

### System Requirements

Running benchmark evaluations involves compiling diverse Rust codebases inside Docker containers. Recommended specs:
- **OS:** Linux (Ubuntu 20.04+ recommended) or WSL2 on Windows, x86_64 architecture.
- **Docker:** Docker Engine with active daemon.
- **CPU:** 8 cores or more (configure `--max_workers <= min(0.75 * os.cpu_count(), 24)`).
- **RAM:** 16GB or more.
- **Storage:** At least 120GB free space for caching base and instance Docker images.

### Installation

```bash
# Navigate to Rust-bench directory
cd Rust-bench

# Install swebench in editable mode
pip install -e .
```

### Building Benchmark Docker Images

Pre-build instance images using the official dataset (`user2f86/rustbench` on Hugging Face):

```bash
# Run from within the Rust-bench directory
python -m swebench.harness.run_evaluation     --dataset_name user2f86/rustbench     --run_id rustbench_prebuild     --max_workers 8     --cache_level instance     --predictions_path gold     --split train     --config_path swebench/harness/logs/config.json     --build_image_only 1
```

> [!NOTE]
> **Updated 500 / 500 Cacheable Task Set (`data/rustbench-all.jsonl` & `data/rustbench-2025-2026-9.jsonl`):** The upstream `user2f86/rustbench` release contained 9 `sharkdp/bat` tasks (`sharkdp__bat-1017`, `1276`, `1398`, `1440`, `1506`, `1518`, `1522`, `1556`, `1889`) whose Docker builds fail because their third-party GitHub submodules (`sublime-hosts` and `sublime-nginx`) are no longer accessible. Those 9 broken tasks were replaced in [`data/rustbench-all.jsonl`](data/rustbench-all.jsonl) (while preserving the standalone 9-task slice in [`data/rustbench-2025-2026-9.jsonl`](data/rustbench-2025-2026-9.jsonl)) with 9 tasks curated under the paper's 5-stage protocol from distinct 2025–2026 repositories, restoring [`data/rustbench-all.jsonl`](data/rustbench-all.jsonl) to **500 / 500** cached, runnable tasks across **43 repositories**:
>
> | `instance_id` | Repository | Repo Created | Stars | Version | F2P | P2P | Gold Eval |
> | :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: |
> | `bahdotsh__wrkflw-126` | `bahdotsh/wrkflw` | 2025-03-29 | 3,358 | 0.8.0 | 3 | 16 | Resolved |
> | `domcyrus__rustnet-714` | `domcyrus/rustnet` | 2025-04-27 | 5,557 | 0.6.0 | 666 | 0 | Resolved |
> | `amir20__dtop-410` | `amir20/dtop` | 2025-06-20 | 1,512 | 0.10.5 | 1 | 276 | Resolved |
> | `unhappychoice__gitlogue-251` | `unhappychoice/gitlogue` | 2025-11-08 | 5,300 | 0.12.0 | 3 | 192 | Resolved |
> | `AlexsJones__llmfit-1258` | `AlexsJones/llmfit` | 2026-02-15 | 39,630 | 1.1.20 | 1 | 36 | Resolved |
> | `googleworkspace__cli-414` | `googleworkspace/cli` | 2026-03-02 | 32,643 | 0.11.1 | 1 | 551 | Resolved |
> | `astrid-runtime__sdk-rust-10` | `astrid-runtime/sdk-rust` | 2026-03-16 | 4,257 | 0.3.0 | 3 | 37 | Resolved |
> | `microsoft__tgrep-146` | `microsoft/tgrep` | 2026-04-03 | 3,549 | 1.0.5 | 2 | 218 | Resolved |
> | `firecrawl__anydoc-111` | `firecrawl/anydoc` | 2026-08-03 | 23,858 | 0.1.9 | 1 | 217 | Resolved |

### Evaluating Model Predictions

To evaluate candidate patches generated by any model or agent:

```bash
# Run from within the Rust-bench directory
python -m swebench.harness.run_evaluation     --dataset_name user2f86/rustbench     --predictions_path <path_to_predictions.jsonl>     --max_workers 8     --run_id <your_run_id>     --config_path swebench/harness/logs/config.json     --build_image_only 0
```

- **Predictions format:** A JSONL file where each record contains:
  ```json
  {"instance_id": "tokio-rs__bytes-253", "model_patch": "diff --git ...", "model_name_or_path": "rustforger"}
  ```
- **Outputs:**
  - Build logs: `logs/build_images/`
  - Per-instance reports: `logs/run_evaluation/<run_id>/<model>/<instance_id>/report.json`
  - Run summary: Saved under `eval_reports/` or `reports/`.

### Benchmark Construction & Curation

The 500 tasks in `user2f86/rustbench` were filtered from `user2f86/raw_dataset` through a 3-pillar quality control protocol:
1. **Solution Leakage:** Ensuring no direct or indirect exposure of the solution in the issue description.
2. **Problem Description Clarity:** Verifying the problem statement is unambiguous and reproducible.
3. **Test Validity:** Validating that test cases accurately fail before the patch and pass after it.

Each task is classified in `material/instances.xlsx` as **Selected** (500 benchmark instances), **Candidate**, or **Rejected**.

#### Dataset Construction Commands (from `Rust-bench/`)
```bash
# 1. Fetch version and task instances
python -m swebench.versioning.get_versions     --instances_path <repo>-task-instances.jsonl     --retrieval_method github     --num_workers 8     --output_dir <output_dir>     --cleanup

# 2. Update environment setup commits
python -m swebench.versioning.environment_setup_commit     --dataset_name repo_versions.json     --output_dir <output_dir>

# 3. Validate gold patches on prepared tasks
python -m swebench.harness.run_validation     --dataset repo_versions.json     --run_id repo_gold     --max_workers 8     --cache_level instance     --output_dir <output_dir>
```

---

## 🦀 RustForger: Dynamic Tracing Agent

RustForger is designed to address the specific challenges of resolving Rust repository issues: whole-repo comprehension, complex lifetime/type errors, and test reproduction.

![Average Trace Command Invocation](image.png)
*Figure: Average dynamic trace invocations per task across leading LLMs.*

### Key Architecture & Features

1. **AST-based Macro Instrumentation (`rustforger-tracer`):**
   - Built with `syn` and `quote`, inserting lightweight entry/exit hooks directly into target functions.
   - Automatically excludes closures, macros, and existing test functions to minimize overhead.
   - Preserves thread-local call stacks with `serde_json` serialization.
2. **Panic-Safe Execution:**
   - Tracing data is safely flushed and preserved even if the instrumented code panics during test execution (see example in `material/RustAgent_clap-rs__clap-2587.traj`).
3. **Automated Backup & Rollback:**
   - Automatically generates `.rs.bak` snapshots and reverts all changes during cleanup, preventing source corruption.
4. **Intelligent Error Recovery:**
   - Uses Levenshtein distance matching to suggest candidate function names if target symbols are misspelled.
5. **Agent API (`agents/rustforger/src/agent_api.py`):**
   - `api_execute_bash`: Executes arbitrary terminal commands in the container.
   - `api_str_replace` & `api_new_file`: Accurate file reading and editing tools.
   - `api_trace`: Invokes `trace_cli run-flow` to inspect runtime values and execution paths.
   - `api_test_report`: Records reproduction status and results.
   - `api_task_report`: Gathers final modified files and unified diffs.

### Building `rustforger-tracer`

Before running RustForger, compile the `trace_cli` binary:

```bash
cd agents/rustforger/rustforger-tracer
cargo build --release

# Place the binary in bin/ for the container runner
mkdir -p bin
cp target/release/trace_cli bin/
```

### Running RustForger

```bash
# 1. Create and activate a Python 3.11 environment
conda create -n rustforger python=3.11 -y
conda activate rustforger

# 2. Install dependencies
pip install langchain langchain-openai openai langchain_community loguru docker python-dotenv

# 3. Execute RustForger via the Docker handler
cd agents/rustforger
python src/docker_handler.py
```

*Tip: You can customize target instances in `agents/rustforger/src/docker_handler.py` by modifying `load_instances()`.*

### Extracting Patches

After runs finish, convert the per-instance JSON logs into a unified prediction JSONL file:

```bash
# Run from agents/rustforger/
python src/patch_extracter.py ./log ./log/rustforger_predictions.jsonl
```

The resulting `rustforger_predictions.jsonl` can be evaluated directly with the `Rust-bench` harness.

### Repair Records & Traces

- **RustForger:** Logs are saved in `agents/rustforger/log/rustforger_log_<instance_id>.json` and `agents/rustforger/log/runs/<run_id>/trace.jsonl`.
- **normal / dsh-impr / single / openhands / agentless / specrover:** Traces are saved in `traces/<run-id>.jsonl` beside the prediction file, or in `--trace-dir`.
- **SWE-agent:** Trajectories are stored in `agents/swe_agent/trajectories/<user>/<run-name>/attempts/<instance_id>/`.

---

## 🤖 Agents & Baselines

All developed and reproduced agent systems live under `agents/` as equal peers and read configuration from the root `.env` unless overridden in the shell.

### SWE-agent (`agents/swe_agent`)

Adapted [SWE-agent](https://github.com/princeton-nlp/SWE-agent) for Rust projects:

```bash
cd agents/swe_agent
conda env create -f environment.yml
conda activate swe-agent

# Run single instance or batch evaluation
python3 run.py \
  --model_name configured \
  --cache_task_images True \
  --pre_build_all_images False \
  --remove_image False \
  --pr_file ../../data/rustbench-all.jsonl \
  --config_file config/default.yaml \
  --skip_existing True \
  --print_config False \
  --max_workers_build_image 4
```

### Normal Baseline (`agents/normal`)

A generic LangChain ReAct agent (`agents/normal/agent.py`):

```bash
pip install -r agents/normal/requirements.txt

python agents/normal/agent.py \
  --repo /path/to/target_checkout \
  --instance-id owner__repo-123 \
  --issue-file /path/to/issue.txt \
  --dataset data/rustbench-all.jsonl \
  --output patch/normal.jsonl
```

*See [agents/normal/README.md](agents/normal/README.md) for full options and tool documentation.*

### DSH-IMPR Multi-Agent (`agents/dsh-impr`)

Adaptive multi-agent Rust repair workflow (`Navigator`, `Architect`/`Suggester`, `Fixer`, `Verifier`) organized into modular `ckg/`, `orchestration/`, and `patching/` packages, with decoupled **CKG** (`rust_ckg.py`) and **CoSIL** (`orchestration/cosil.py`) **enabled by default**, paired with dynamic panic/backtrace extraction and contiguous `[WINDOW]` excerpts (`rust_slicer.py`, sharing lexical tables via `rust_lexer.py`):

- **Deterministic Pre-Retrieval & Two-Stage Hierarchical Routing**: Before invoking any LLM step, pre-computes CatCoder-style structure-preserving BM25+RRF hints, 1-hop Type Context, `T_R` reduced test selection (`select_tests_for_slice`), and cross-file contract fanout (`orchestration/entry_routing.py`), routing directly to `Fixer` (high-confidence localized fast path) or `Navigator` (low-anchor, facade/proc-macro, or planned-scope localization with CoSIL frontier tracking, Soft Pruner gating, `discard_node` backtracking, and Reflective Alignment), after which `route_after_navigation` (`orchestration/contracts_and_routing.py`) dispatches verified localizations to `Fixer` or `Suggester` (wide trait/enum/struct/`#[macro_export]`/multi-crate/lifetime/cross-binary scope).
- **Decoupled Ablation Controls (enabled by default)**: `agents/dsh-impr/agent.py` supports `--no-ckg` (disables deterministic Rust CKG retrieval, routing, `T_R` test selection, and impact analysis) and `--no-cosil` (disables CoSIL frontier tracking, Soft Pruner gating, and Reflective Alignment while retaining pure CKG graph queries).
- **Dependency-Closed Units & Guarded Repair**: `Suggester` schedules dependency-aware `repair_units` (`repair_units.py`) and demand-driven mechanism comparisons (`CandidatePolicy` in `repair_candidates.py`). `Fixer` applies minimal edits with write-time Rust syntax and `#[cfg(test)]`/doctest isolation guardrails, SHA-256 Red-phase regression test locking, CKG downstream impact notices (`rust_impact.py`), and compiler-diagnostic symbol/re-export/trait lookups (`rust_diagnostics.py`).
- **Deterministic QA & Evidence-Backed Verifier**: Runs paired Red–Green checks, post-strip compilation checks (compared against the unpatched baseline), targeted `T_R`/existing-test smoke, and doctest line-shift checks; cleanly verified runs bypass LLM review or invoke `Verifier` with read-only `verifier_probe` (`existing_test`, `assertion`, `snapshot`), backed by verified-snapshot and degraded fallback recovery.

```bash
pip install -r agents/dsh-impr/requirements.txt
python agents/dsh-impr/agent.py --repo /path/to/target_checkout --instance-id owner__repo-123 --issue-file /path/to/issue.txt --dataset data/rustbench-all.jsonl --output patch/dsh-impr.jsonl
# Optional ablation flags (CKG and CoSIL are enabled by default):
# python agents/dsh-impr/agent.py ... --no-ckg --no-cosil
```

*See [agents/dsh-impr/README.md](agents/dsh-impr/README.md) for detailed mechanism and CLI documentation.*

### OpenHands (`agents/openhands`), Agentless (`agents/agentless`), and SpecRover (`agents/specrover`)

Integrated Rust-adapted external baselines sharing the standard `agent.py` CLI (`--repo`, `--instance-id`, `--issue-file`, `--dataset`/`--rust-toolchain`, `--output`) and `suites/common/runner.py` execution harness:

- **OpenHands (`agents/openhands`)**: CodeActAgent (`execute_bash`, `str_replace_editor`, `think`, `finish`) reproducing OpenHands v0.62.0 (`ICLR 2025`). See [agents/openhands/README.md](agents/openhands/README.md).
- **Agentless (`agents/agentless`)**: 3-phase non-agentic pipeline (`FSE 2025`) with Rust skeleton compression, BM25 + LLM localization, *SEARCH/REPLACE* sampling repair, and `cargo test` reproduction/regression reranking. See [agents/agentless/README.md](agents/agentless/README.md).
- **SpecRover (`agents/specrover`)**: AutoCodeRover-v2 (`ICSE 2025`) with Rust structure-aware 8-API `RustSearchBackend`, `intended_behavior` inference, `cargo test` reproducer, `ReviewerAgent`, and `SelectAgent`. See [agents/specrover/README.md](agents/specrover/README.md).

---

## 📦 Benchmark Suites (`suites/testset10`, `suites/testset` & `suites/experimentset`)

Three frozen suites share the orchestrator in [suites/common/runner.py](suites/common/runner.py), offline Cargo dependency caching in [suites/common/cache_cargo.py](suites/common/cache_cargo.py), and the unified **Rule H (`Easy / Medium / Hard`)** difficulty classifier in [suites/common/difficulty.py](suites/common/difficulty.py) (`70 Easy`, `304 Medium`, `126 Hard` across the 500 tasks in `data/rustbench-all.jsonl`):

- **`suites/testset10/` (`suites/testset10/manifest.json`)**: 10 tasks from distinct repositories (`8 Medium`, `2 Hard`; `Rust 1.50+`). See [suites/testset10/README.md](suites/testset10/README.md).
- **`suites/testset/` (`suites/testset/manifest.json`)**: 50 tasks (`16 Easy`, `23 Medium`, `11 Hard`; `Rust 1.40+`) with read-only run re-aggregator ([reclassify_runs.py](suites/testset/reclassify_runs.py)). See [suites/testset/README.md](suites/testset/README.md).
- **`suites/experimentset/` (`suites/experimentset/manifest.json`)**: 100 tasks (`28 Easy`, `53 Medium`, `19 Hard`, encompassing all 50 `testset` tasks). See [suites/experimentset/README.md](suites/experimentset/README.md).

Run the following commands **on Jifang** (from `~/xpc`, where Docker images, `~/xpc/cargo-cache/`, and `~/xpc/.env` are configured):

```bash
# Inspect tasks or verify Docker/env prerequisites without calling a model
~/xpc/suites/testset10/testbench10 --agent all --list
~/xpc/suites/testset/testbench --agent all --list
~/xpc/suites/testset/testbench --agent all --dry-run
~/xpc/envs/rustbench/bin/python ~/xpc/suites/testset/reclassify_runs.py

# Generate patches and evaluate an agent (background by default)
~/xpc/suites/testset10/testbench10 --agent dsh-impr
~/xpc/suites/testset/testbench --agent dsh-impr
~/xpc/suites/experimentset/experimentbench --agent all --max-workers 2 --timeout 1800

# Restrict a foreground run to one instance
~/xpc/suites/testset/testbench --foreground --agent dsh-impr --instance BurntSushi__ripgrep-2209
```

`--agent` accepts `swe-agent`, `RustForger`, `normal`, `dsh-impr`, `single`, `openhands`, `agentless`, `specrover`, or `all`. Runs default to background execution with direct network access (`--foreground` for interactive output, `--network proxy` for SSH reverse proxy tunnel). Results are written under `suites/<suite>/runs/<run_id>/` (predictions, logs, metadata, and `summary.json`) and evaluated via `Rust-bench/logs/run_evaluation/`. Remember to synchronize local workspace edits to `~/xpc/agents/` on Jifang before running.

---

## 🔄 Reproduction Suites

### Trajectory Replay (`reproduce/reproduction-replay`)

Replays execution trajectories recorded by SWE-agent or other agents inside Docker containers to capture command stdout, stderr, and return codes:

```bash
# 1. Environment setup
conda create -n replay python=3.12 -y
conda activate replay
cd reproduce/reproduction-replay
cd replay/dependencies/SWE-agent && pip install -r requirements.txt && cd ../..
pip install -r requirements.txt

# 2. Run replay script
bash replay.sh

# Or invoke directly with custom commands:
python -m replay.run \
  --instance-id ast-grep__ast-grep-1707 \
  --instance-method SWE-agent \
  --instance-model claude \
  --instance-traj-path data/SWE-agent/claude/ast-grep__ast-grep-1707.traj \
  --save-dir result \
  --command "cargo test"
```
*Outputs are saved under `<save-dir>/<method>/<model>/<instance-id>/`.*

---

## 📊 Study Materials & Evaluation Artifacts

All experimental annotations and qualitative study data are organized in the `material/` directory:

- **`material/instances.xlsx`**: Full audit of the 500 benchmark instances across solution leakage, description clarity, and test integrity.
- **`material/rustforger_correct_patch.xlsx`**: Detailed manual equivalence analysis of candidate patches generated by RustForger against gold developer patches.
- **`material/openhands_correct_patch.xlsx`**: Manual correctness and equivalence analysis for OpenHands patches.
- **`material/classified_rust_issues.jsonl`**: Fine-grained categorization of Rust issues (borrow checker, lifetime, trait resolution, panic handling, etc.).
- **`material/*.traj` & `*.log`**: Complete execution traces from representative repair sessions (e.g. `clap-rs__clap-2587`, `bevyengine__bevy-10627`).
- **`eval_reports/`**: Destination directory for summary reports generated by the evaluation harness.

---

## 📚 Citation

If you find Rust-SWE-bench or RustForger helpful in your research, please cite our paper:

```bibtex
@article{xiang2025rustswebench,
  title={Evaluating and Improving Automated Repository-Level Rust Issue Resolution with LLM-based Agents},
  author={Xiang, Jiahong and He, Wenxiao and Wang, Xihua and Tian, Hongliang and Zhang, Yuqun},
  journal={arXiv preprint},
  year={2025}
}
```
