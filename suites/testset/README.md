# Jifang 50任务测试集

`suites/testset/manifest.json` 固定了 50 个任务：24 个小补丁（参考补丁增删行数不超过 15）、20 个中补丁（16–150 行）和 6 个大补丁（超过 150 行）。任务难度按参考补丁 hunk 中的增删行数计算。清单从 `manifest-100.json` 中筛选并记录任务、基础提交、镜像标签、筛选说明及来源数据散列，不会随新增镜像自动变化；新增任务均采用 Rust 1.40 或更新的工具链，三个补充候选记录在 `manifest-additions.json`。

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
~/xpc/suites/testset/testbench --agent locate
~/xpc/suites/testset/testbench --agent openhands
~/xpc/suites/testset/testbench --agent agentless
~/xpc/suites/testset/testbench --agent specrover

# 也可按顺序运行全部注册智能体（默认后台、直连）
~/xpc/suites/testset/testbench --agent all --max-workers 2 --timeout 1800

# 单次覆盖 .env 和 shell 环境中的 MODEL
~/xpc/suites/testset/testbench --agent locate --model deepseek-v4.1-flash

# 前台执行：指定 --foreground
~/xpc/suites/testset/testbench --foreground --agent locate --instance BurntSushi__ripgrep-2209

# 如需使用本地代理和反向隧道，指定 --network proxy
~/xpc/suites/testset/testbench --agent normal --network proxy
```

每次实验读取 `~/xpc/.env` 和 `~/xpc/agents/` 下的智能体代码，可能产生模型调用费用；`--model` 可单次覆盖模型名，实际模型记录在运行元数据中。默认使用直连模式，不检查反向隧道；若指定 `--network proxy`，启动前须在 Windows 端启动 11321 代理并保持 SSH 反向隧道。后台启动前先同步执行一次 dry-run。`--max-workers` 控制补丁评测并发，智能体任务仍顺序运行；`--timeout` 是单任务测试超时（秒）。

启动日志位于 `~/xpc/suites/testset/launcher-logs/`。具体运行目录为 `~/xpc/suites/testset/runs/testset_<时间>_<随机数>/`，包含清单、运行元数据、智能体日志、预测及 `summary.json`。评测明细位于 `~/xpc/Rust-bench/logs/run_evaluation/<run_id>_<agent_id>/<agent>/<instance>/`。汇总状态含义如下：
- `resolved` / `unresolved`：测试补丁运行完成且通过 / 未通过；
- `no_patch`：智能体正常退出但未产生非空补丁；
- `agent_error`：智能体运行进程失败；
- `evaluation_error` / `error`：评测容器或报告解析失败。

`select_tasks.py` 仅用于最初冻结清单，已有清单时拒绝覆盖。
