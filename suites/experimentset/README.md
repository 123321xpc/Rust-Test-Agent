# Jifang 100任务测试集

`suites/experimentset/manifest.json` 固定了 100 个任务，统一按 **Rule H** 划分为 **28 个 Easy、53 个 Medium 和 19 个 Hard**（详见 [suites/common/difficulty.py](../common/difficulty.py)）。

- **覆盖度**：完整包含 50 任务测试集（`suites/testset`）中的全部 50 个任务。
- **缓存覆盖**：100 题均已预先建立共享 Cargo 缓存。
- **Cargo 缓存挂载**：评测阶段默认启用共享缓存挂载模式（`RUSTBENCH_CARGO_CACHE_ROOT=~/xpc/cargo-cache`），挂载共享依赖并进行 `--offline` 离线编译评测。

```bash
# 登录 Jifang（工作目录 ~/xpc）。以下命令不调用模型：
~/xpc/suites/experimentset/experimentbench --agent all --list
~/xpc/suites/experimentset/experimentbench --agent all --dry-run

# 默认后台执行（可用 --agent 指定 normal / swe-agent / RustForger / dsh-impr / single / openhands / agentless / specrover / all）：
~/xpc/suites/experimentset/experimentbench --agent normal

# 前台单题测试：
~/xpc/suites/experimentset/experimentbench --foreground --agent dsh-impr --instance BurntSushi__ripgrep-2209
```
