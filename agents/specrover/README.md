# specrover: SpecRover / AutoCodeRover-v2 Baseline (ICSE 2025)

Integrated Rust-adapted baseline implementing **SpecRover** (AutoCodeRover-v2):
reproduction test construction (`TestAgent`), AST/structure-aware context retrieval
via the 8 Search APIs (`SearchAgent` + `ProxyAgent` + `RustSearchBackend`) with
`intended_behavior` specification inference, minimal patch generation (`PatchAgent`),
execution-backed patch/test review (`ReviewerAgent`), and regression/selection gating.

## Provenance

- Upstream paper: *SpecRover: Code Intent Extraction via LLMs* (ICSE 2025, `arXiv:2408.02232`).
- Upstream `app/` source preserved under `upstream/`.
- Python `ast`/`pylint`/`reproducer.py` components are adapted to Rust via `agents/shared/rust_parser.py` (`RustSearchBackend`) and `cargo check`/`cargo test`.

## Usage

```bash
python agents/specrover/agent.py --repo /path/to/checkout \
  --instance-id owner__repo-123 --issue-file /path/to/issue.txt \
  --dataset data/rustbench-all.jsonl \
  --output patch/specrover.jsonl
```
