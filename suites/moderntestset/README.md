# Jifang 5任务测试集

`suites/moderntestset/manifest.json` 固定了 5 个不同仓库且 Rust >= 1.50 的任务，全部来自 [suites/testset/manifest.json](../testset/manifest.json) 并预置 `offline_verified` 共享 Cargo 缓存：
- **1 个小补丁（<= 15 行）**：`chronotope__chrono-999`（`chronotope/chrono`，Rust `1.70.0`，2 行）
- **2 个中补丁（16–150 行）**：`BurntSushi__ripgrep-2209`（`BurntSushi/ripgrep`，Rust `1.61.0`，70 行）、`tokio-rs__tokio-5343`（`tokio-rs/tokio`，Rust `1.66.0`，95 行）
- **2 个大补丁（> 150 行）**：`bevyengine__bevy-15546`（`bevyengine/bevy`，Rust `1.81.0`，299 行）、`killercup__cargo-edit-732`（`killercup/cargo-edit`，Rust `1.62.0`，231 行）

评测阶段通过 `RUSTBENCH_CARGO_CACHE_ROOT=~/xpc/cargo-cache` 挂载共享 Cargo 缓存，使用 `--frozen` 离线编译评测。

```bash
# 登录 Jifang（工作目录 ~/xpc）。以下两条命令不调用模型。
~/xpc/suites/moderntestset/moderntestbench --agent all --list
~/xpc/suites/moderntestset/moderntestbench --agent all --dry-run

# 默认在后台运行 5任务测试集并使用直连网络，输出 PID 和启动日志路径。
~/xpc/suites/moderntestset/moderntestbench --agent locate
~/xpc/suites/moderntestset/moderntestbench --agent slice

# 前台单题执行：
~/xpc/suites/moderntestset/moderntestbench --foreground --agent graph --instance BurntSushi__ripgrep-2209
```

启动日志位于 `~/xpc/suites/moderntestset/launcher-logs/`，运行目录位于 `~/xpc/suites/moderntestset/runs/moderntestset_<时间>_<随机数>/`，评测明细位于 `~/xpc/Rust-bench/logs/run_evaluation/<run_id>_<agent_id>/<agent>/<instance>/`。`select_tasks.py` 仅用于冻结清单，已有清单时拒绝覆盖。
