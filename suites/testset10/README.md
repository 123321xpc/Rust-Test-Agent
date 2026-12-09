# Jifang 10任务测试集（`testset10`）

`suites/testset10/manifest.json` 从总数据集 [data/rustbench-all.jsonl](../../data/rustbench-all.jsonl) 中选取了 10 个来自不同仓库、Rust >= 1.50 且已预置本地镜像与 `offline_verified` 共享 Cargo 缓存的任务，按 **Rule H** 划分为 **8 个 Medium、2 个 Hard**：

- **8 个 Medium**：
  - `BurntSushi__ripgrep-2209`（`BurntSushi/ripgrep`，Rust `1.61.0`，66 净行 / 1 文件 / 2 hunk）
  - `async-graphql__async-graphql-1048`（`async-graphql/async-graphql`，Rust `1.63.0`，4 净行 / 1 文件 / 2 hunk）
  - `aya-rs__aya-656`（`aya-rs/aya`，Rust `1.71.0`，65 净行 / 1 文件 / 5 hunk）
  - `cargo-generate__cargo-generate-511`（`cargo-generate/cargo-generate`，Rust `1.57.0`，47 净行 / 2 文件 / 4 hunk）
  - `nushell__nushell-12901`（`nushell/nushell`，Rust `1.79.0`，1 净行 / 1 文件 / 2 hunk）
  - `tokio-rs__bytes-543`（`tokio-rs/bytes`，Rust `1.62.0`，29 净行 / 1 文件 / 1 hunk）
  - `tokio-rs__tokio-5343`（`tokio-rs/tokio`，Rust `1.66.0`，21 净行 / 1 文件 / 3 hunk）
  - `tracel-ai__burn-815`（`tracel-ai/burn`，Rust `1.72.0`，57 净行 / 5 文件 / 8 hunk）
- **2 个 Hard**：
  - `biomejs__biome-2404`（`biomejs/biome`，Rust `1.77.2`，278 净行 / 5 文件 / 14 hunk）
  - `boa-dev__boa-4047`（`boa-dev/boa`，Rust `1.83.0`，135 净行 / 4 文件 / 13 hunk）

评测阶段通过 `RUSTBENCH_CARGO_CACHE_ROOT=~/xpc/cargo-cache` 挂载共享 Cargo 缓存，使用 `--offline` 离线编译评测。

```bash
# 登录 Jifang（工作目录 ~/xpc）。以下两条命令不调用模型。
~/xpc/suites/testset10/testbench10 --agent all --list
~/xpc/suites/testset10/testbench10 --agent all --dry-run

# 默认在后台运行 10任务测试集并使用直连网络，输出 PID 和启动日志路径。
# 边修复边评测：每完成一题修复立即进入全局共享评测池（默认并发 5，可用 --eval-workers / --max-workers 或 RUSTBENCH_EVAL_WORKERS 设置）。
~/xpc/suites/testset10/testbench10 --agent dsh-impr

# 并行启动多个智能体任务（单命令逗号分隔或分开两条后台命令均可，均自动共享同一评测池）：
~/xpc/suites/testset10/testbench10 --agent single,dsh-impr
# 或分开启动，随时新加入的任务也会自动复用同一共享评测池：
~/xpc/suites/testset10/testbench10 --agent single
~/xpc/suites/testset10/testbench10 --agent dsh-impr

# 查看当前共享评测池实时占用情况：
~/xpc/envs/rustbench/bin/python ~/xpc/suites/common/eval_pool.py --status

# 前台单题执行：
~/xpc/suites/testset10/testbench10 --foreground --agent dsh-impr --instance BurntSushi__ripgrep-2209
```

启动日志位于 `~/xpc/suites/testset10/launcher-logs/`，运行目录位于 `~/xpc/suites/testset10/runs/testset10_<时间>_<随机数>/`，评测明细位于 `~/xpc/Rust-bench/logs/run_evaluation/<run_id>_<agent_id>/<agent>/<instance>/`。`select_tasks.py` 仅用于冻结清单，已有清单时拒绝覆盖。
