# agentless: Agentless Pipeline Baseline (FSE 2025)

Integrated Rust-adapted baseline implementing the 3-phase **Agentless**
workflow (Hierarchical Localization → CoT *SEARCH/REPLACE* Sampling Repair →
Reproduction/Regression Validation & Reranking) in an isolated working copy.

## Provenance

- Upstream paper: *Agentless: Demystifying LLM-based Software Engineering Agents* (FSE 2025, `arXiv:2407.01489`).
- Upstream source preserved under `upstream/`.
- Python `ast`/`libcst` and `llama-index` components are adapted to pure-Python Rust structural skeleton parsing (`agents/shared/rust_parser.py`) and BM25 retrieval (`rust_structure.py`), with `cargo check` / `cargo test` validation.

## Usage

```bash
python agents/agentless/agent.py --repo /path/to/checkout \
  --instance-id owner__repo-123 --issue-file /path/to/issue.txt \
  --dataset data/rustbench-all.jsonl \
  --output patch/agentless.jsonl
```
