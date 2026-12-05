# openhands: OpenHands CodeActAgent Baseline (ICLR 2025)

Integrated Rust-adapted baseline reproducing OpenHands' **CodeActAgent**
(`execute_bash`, `str_replace_editor`, `think`, `finish`) inside an isolated
working copy with benchmark Rust/Cargo toolchain setup and clean diff extraction.

## Provenance

- Upstream paper: *OpenHands: An Open Platform for AI Software Developers as Generalist Agents* (ICLR 2025, `arXiv:2407.16741`).
- Prompt and tool specifications extracted from `OpenHands/OpenHands` `v0.62.0` under `upstream_ref/`.

## Usage

```bash
python agents/openhands/agent.py --repo /path/to/checkout \
  --instance-id owner__repo-123 --issue-file /path/to/issue.txt \
  --dataset data/rustbench-all.jsonl \
  --output patch/openhands.jsonl
```
