# single: Standalone Vanilla Rust ReAct Baseline

`single` is an independent single-agent Rust ReAct baseline (`create_agent` single loop) backed by `agents/shared/` (`IsolatedRepoWorkspace`, `file_constraints`, `rust_symbols`, `rust_error_explain`). Unlike `dsh-impr`, it contains no multi-agent role separation (`Navigator`/`Suggester`/`Verifier`), no deterministic `det_qa_node` retry orchestration, no CKG impact preloading/CoSIL pruning, and no Red-phase regression lock.

## Tools

- `read_file(path, start_line=1, end_line=200)`: Read 1-based numbered lines or list directories.
- `search_code(query, path=".", file_glob="*", regex=False, max_results=100)`: Search workspace files.
- `write_file(path, content)` / `edit_file(path, old_text, new_text)`: Isolated production edits with test/lockfile constraints.
- `rust_symbols`: Source-level Rust item/caller lookup.
- `rust_error_explain`: `rustc --explain <code>`.
- `cargo_check`: Structured `cargo check --message-format=json` compiler diagnostics (no CKG lookup/cascade enrichment).
- `cargo_test`: Targeted `cargo test` execution (no Red-Lock ledger).
- `run_command(command, timeout=120)`: Scoped shell execution with automatic reversion of prohibited test/lockfile edits.
- `generate_patch(paths=None)`: Preview or submit the final unified diff (`single__<model>`).

## Usage

```bash
python agents/single/agent.py \
  --repo /path/to/checkout \
  --instance-id owner__repo-123 \
  --issue-file /path/to/issue.txt \
  --dataset data/rustbench-all.jsonl \
  --output patch/single.jsonl
```
