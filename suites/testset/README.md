# Jifang 50任务测试集

`suites/testset/manifest.json` 固定了 50 个任务，统一按 **Rule H** 划分为 **16 个 Easy、23 个 Medium 和 11 个 Hard**（详见 [suites/common/difficulty.py](../common/difficulty.py)）；入选任务均采用 Rust 1.40 或更新的工具链。

Cargo crate 和 Git 依赖保存在服务器共享目录 `~/xpc/cargo-cache/`，评测容器按需挂载共享缓存；每个任务镜像自带的 crates 索引继续从镜像读取，不会复制或改写任务镜像。使用代理预取参考测试补丁所需依赖，并在无网络容器中核验：

```bash
~/xpc/envs/rustbench/bin/python ~/xpc/suites/common/cache_cargo.py --workers 2
```

运行测试时，Cargo 命令使用 `--offline`；仅当补丁未修改对应 `Cargo.lock` 时恢复预取缓存的锁文件，否则保留补丁内的锁文件修改。Cargo 1.35 也支持此模式。缓存状态和逐任务日志保存在 `~/xpc/cargo-cache/cache-manifest.json` 与 `~/xpc/cargo-cache/logs/`。

```bash
# 登录 Jifang（工作目录 ~/xpc）。以下两条命令不调用模型。
~/xpc/suites/testset/testbench --agent all --list
~/xpc/suites/testset/testbench --agent all --dry-run

# 默认在后台运行完整测试集并使用直连网络，输出 PID 和启动日志路径。
~/xpc/suites/testset/testbench --agent normal
~/xpc/suites/testset/testbench --agent swe-agent
~/xpc/suites/testset/testbench --agent RustForger
~/xpc/suites/testset/testbench --agent dsh-impr
~/xpc/suites/testset/testbench --agent openhands
~/xpc/suites/testset/testbench --agent agentless
~/xpc/suites/testset/testbench --agent specrover

# 也可按顺序或并行运行多智能体（默认共享评测池并发为 5，可用 --eval-workers / --max-workers 调整）
~/xpc/suites/testset/testbench --agent single,dsh-impr --eval-workers 5 --timeout 1800
~/xpc/suites/testset/testbench --agent all --max-workers 5 --timeout 1800

# 单次覆盖 .env 和 shell 环境中的 MODEL
~/xpc/suites/testset/testbench --agent dsh-impr --model deepseek-v4.1-flash

# 前台执行：指定 --foreground
~/xpc/suites/testset/testbench --foreground --agent dsh-impr --instance BurntSushi__ripgrep-2209

# 只读汇总 suites/testset/runs/ 中已完成的 50 题运行记录
~/xpc/envs/rustbench/bin/python ~/xpc/suites/testset/reclassify_runs.py

# 如需使用本地代理和反向隧道，指定 --network proxy
~/xpc/suites/testset/testbench --agent normal --network proxy
```

每次实验读取 `~/xpc/.env` 和 `~/xpc/agents/` 下的智能体代码，可能产生模型调用费用；`--model` 可单次覆盖模型名，实际模型记录在运行元数据中。默认使用直连模式，不检查反向隧道；若指定 `--network proxy`，启动前须在 Windows 端启动 11321 代理并保持 SSH 反向隧道。后台启动前先同步执行一次 dry-run。`--eval-workers` / `--max-workers` 控制全局共享评测池并发（默认 5，亦可通过 `RUSTBENCH_EVAL_WORKERS` 设置），每完成一题修复立即进入共享池边修复边评测；`--timeout` 是单任务测试超时（秒）。

启动日志位于 `~/xpc/suites/testset/launcher-logs/`。具体运行目录为 `~/xpc/suites/testset/runs/testset_<时间>_<随机数>/`，包含清单、运行元数据、智能体日志、预测及 `summary.json`。运行 `reclassify_runs.py` 会按 Rule H 对已完成运行做只读重汇总并输出至 `~/xpc/suites/testset/reports/reclassified_runs.{json,md}`。评测明细位于 `~/xpc/Rust-bench/logs/run_evaluation/<run_id>_<agent_id>/<agent>/<instance>/`。汇总状态含义如下：
- `resolved` / `unresolved`：测试补丁运行完成且通过 / 未通过；
- `no_patch`：智能体正常退出但未产生非空补丁；
- `agent_error`：智能体运行进程失败；
- `evaluation_error` / `error`：评测容器或报告解析失败。

`select_tasks.py` 仅用于最初冻结清单，已有清单时拒绝覆盖。
