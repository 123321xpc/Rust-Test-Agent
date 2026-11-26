# Jifang 9任务测试集（hardtestset）

`suites/hardtestset/manifest.json` 固定了 9 个来自不同仓库且 Rust >= 1.50 的任务，全部出自 [suites/testset/manifest.json](../testset/manifest.json) 并预置本地镜像与 `offline_verified` 共享 Cargo 缓存：
- **6 个中补丁（16–150 行）**：
  - `dtolnay__async-trait-227`（`dtolnay/async-trait`，Rust `1.66.0`，21 行）
  - `tracel-ai__burn-815`（`tracel-ai/burn`，Rust `1.72.0`，62 行）
  - `BurntSushi__ripgrep-2209`（`BurntSushi/ripgrep`，Rust `1.61.0`，70 行）
  - `tokio-rs__tokio-5343`（`tokio-rs/tokio`，Rust `1.66.0`，95 行）
  - `boa-dev__boa-4047`（`boa-dev/boa`，Rust `1.83.0`，136 行）
  - `async-graphql__async-graphql-1524`（`async-graphql/async-graphql`，Rust `1.78.0`，139 行）
- **3 个大补丁（> 150 行）**：
  - `cargo-generate__cargo-generate-372`（`cargo-generate/cargo-generate`，Rust `1.53.0`，178 行）
  - `bevyengine__bevy-15546`（`bevyengine/bevy`，Rust `1.81.0`，299 行）
  - `biomejs__biome-2404`（`biomejs/biome`，Rust `1.77.2`，317 行）

评测阶段通过 `RUSTBENCH_CARGO_CACHE_ROOT=~/xpc/cargo-cache` 挂载共享 Cargo 缓存，使用 `--frozen` 离线编译评测。

```bash
# 登录 Jifang（工作目录 ~/xpc）。以下两条命令不调用模型。
~/xpc/suites/hardtestset/hardtestbench --agent all --list
~/xpc/suites/hardtestset/hardtestbench --agent all --dry-run

# 默认在后台运行 10任务测试集并使用直连网络，输出 PID 和启动日志路径。
~/xpc/suites/hardtestset/hardtestbench --agent locate
~/xpc/suites/hardtestset/hardtestbench --agent slice

# 前台单题执行：
~/xpc/suites/hardtestset/hardtestbench --foreground --agent graph --instance BurntSushi__ripgrep-2209
```

启动日志位于 `~/xpc/suites/hardtestset/launcher-logs/`，运行目录位于 `~/xpc/suites/hardtestset/runs/hardtestset_<时间>_<随机数>/`，评测明细位于 `~/xpc/Rust-bench/logs/run_evaluation/<run_id>_<agent_id>/<agent>/<instance>/`。`select_tasks.py` 仅用于冻结清单，已有清单时拒绝覆盖。
