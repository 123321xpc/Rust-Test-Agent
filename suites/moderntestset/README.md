# Jifang 5任务测试集

`suites/moderntestset/manifest.json` 固定了 5 个不同仓库、Rust >= 1.50 且均为 `Hard` 难度（`two_metric_v2`：`rs_src_files >= 3` 或 `clean_code_lines > 80`）的任务，全部来自 [suites/testset/manifest.json](../testset/manifest.json) 并预置 `offline_verified` 共享 Cargo 缓存：
- `async-graphql__async-graphql-1524`（`async-graphql/async-graphql`，Rust `1.78.0`，`128` 净代码行 / `2` 文件）
- `aya-rs__aya-431`（`aya-rs/aya`，Rust `1.67.0`，`104` 净代码行 / `11` 文件）
- `bevyengine__bevy-15546`（`bevyengine/bevy`，Rust `1.81.0`，`230` 净代码行 / `19` 文件）
- `biomejs__biome-2404`（`biomejs/biome`，Rust `1.77.2`，`278` 净代码行 / `5` 文件）
- `boa-dev__boa-4047`（`boa-dev/boa`，Rust `1.83.0`，`135` 净代码行 / `4` 文件）

评测阶段通过 `RUSTBENCH_CARGO_CACHE_ROOT=~/xpc/cargo-cache` 挂载共享 Cargo 缓存，使用 `--offline` 离线编译评测。

```bash
# 登录 Jifang（工作目录 ~/xpc）。以下两条命令不调用模型。
~/xpc/suites/moderntestset/moderntestbench --agent all --list
~/xpc/suites/moderntestset/moderntestbench --agent all --dry-run

# 默认在后台运行 5任务测试集并使用直连网络，输出 PID 和启动日志路径。
~/xpc/suites/moderntestset/moderntestbench --agent locate

# 前台单题执行：
~/xpc/suites/moderntestset/moderntestbench --foreground --agent locate --instance boa-dev__boa-4047
```

启动日志位于 `~/xpc/suites/moderntestset/launcher-logs/`，运行目录位于 `~/xpc/suites/moderntestset/runs/moderntestset_<时间>_<随机数>/`，评测明细位于 `~/xpc/Rust-bench/logs/run_evaluation/<run_id>_<agent_id>/<agent>/<instance>/`。`select_tasks.py` 仅用于冻结清单，已有清单时拒绝覆盖。
