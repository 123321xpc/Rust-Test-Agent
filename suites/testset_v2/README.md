# Jifang 50任务重划分测试集（`testset_v2`）

`suites/testset_v2/manifest.json` 保留与 [suites/testset/manifest.json](../testset/manifest.json) **完全一致的 50 个任务、基础提交、镜像标签与共享离线 Cargo 缓存**，仅在独立的新套件目录中按**双指标 3 档难度体系（`Easy / Medium / Hard`）**重新划分任务难度，**不改动旧 `suites/testset/` 目录及其正在运行中的任务**。

## 难度划分规则（双指标 3 档）

由 [suites/common/difficulty.py](../common/difficulty.py) 基于去重合并后的纯 `.rs` 生产源码补丁确定性计算（自动剔除 `Cargo.lock`、`CHANGELOG.md`、`.md`、测试/示例目录、注释与空行），仅统计两项指标：
- `clean_code_lines`：纯 `.rs` 生产源码改动行数
- `rs_src_files`：涉及的唯一 `.rs` 生产源码文件数

分档规则与 50 题分布：
- **Easy（27 题）**：`rs_src_files <= 1` 且 `clean_code_lines <= 15`
- **Medium（10 题）**：其余（单文件 `16–80` 行，或 2 文件且 `<= 80` 行）
- **Hard（13 题）**：`rs_src_files >= 3` 或 `clean_code_lines > 80`

同时保留每个任务的旧 `size` 与 `patch_changed_lines` 字段以兼容既有脚本。

## 使用方式

```bash
# 查看按 Easy/Medium/Hard 重划分后的 50 题清单与预检（不调用模型，不干扰旧 testset）
~/xpc/suites/testset_v2/testbench_v2 --agent locate --list
~/xpc/suites/testset_v2/testbench_v2 --agent locate --dry-run

# 只读汇总旧 suites/testset/runs/ 中已完成的 50 题运行记录（跳过运行中的目录）
~/xpc/envs/rustbench/bin/python ~/xpc/suites/testset_v2/reclassify_runs.py

# 如需在新套件目录下独立发起新的运行（结果写入 suites/testset_v2/runs/）：
~/xpc/suites/testset_v2/testbench_v2 --agent locate
```

`select_tasks.py` 仅用于初始冻结 `manifest.json`，已有清单时拒绝覆盖。
