"""Write the final literature report to REPORT.md (UTF-8)."""

import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))

CONTENT = r"""# Rust 跨文件定位修复 — 顶会文献检索与 Fixer 改进建议

**检索日期**：2026-11-21
**数据源**：OpenAlex (384) + Crossref (384) + arXiv (240) + Semantic Scholar (12) -> 去重后 **770 篇**唯一记录，其中 **554 篇含摘要**、**131 篇**命中顶会/顶刊容器名。
**检索式**：12 组主题查询，覆盖 cross-file / multi-file localization、repository-level repair、LLM agent、knowledge graph / call graph / program slicing、context packaging、impact analysis、Rust 专项、multi-hunk、评测框架。
**定向会场检索**：ICSE / ESEC-FSE / ASE / ICPC / MSR / SANER / ICSME / ESEM / TOSEM / TSE / JSS / PACMSE。

> **检索边界声明**：DBLP 遭 bot challenge、OpenReview 返回 403、Semantic Scholar 持续 429、Crossref 部分查询限流。本结果是**定向发现式检索**，不是穷举式系统综述。Crossref 引用数为查询时点快照，不能与 OpenAlex 计数直接混用。所有 DOI 均已通过 Crossref 或 DataCite/arXiv 独立核验。

---

## 一、结论先行：最值得借鉴的 8 篇

按"与本项目 Fixer 跨文件定位瓶颈的直接相关度"排序，而非按引用数。

| # | 论文 | 会场 | DOI | 为什么直接对应本项目 |
|---|---|---|---|---|
| 1 | **Issue Localization via LLM-Driven Iterative Code Graph Searching** | ASE 2025 | `10.1109/ASE63991.2025.00249` | 与 `build_fault_chains` 的贪心单链直接对位。用 LLM 驱动**迭代式代码图搜索**替代静态贪心扩展，正是当前"每步选第一个未访问 callee"（`agents/CKG/rust_ckg.py:1614`）的替代方案 |
| 2 | **Enhancing repository-level software repair via repository-aware knowledge graphs (KGCompass)** | arXiv 2025（未验证会议） | `arXiv:2503.21710` | 仓库级 KG + **path-guided repair**。关键数据：成功定位的 bug 中 **89.7% 在 issue 里没有任何位置线索**，只能靠多跳图遍历找到 —— 正是本项目跨文件问题的量化证据 |
| 3 | **Effective and Efficient Context Retrieval via Partial Dependency Graph for Repository-Level Code Generation** | ASE 2026 | `10.1145/3832783.3834350` | **部分依赖图**检索。与本项目 `build_impact_surface` 限 12 文件 / 8 符号 / 24 consumer 的硬上限直接对应，提供"按需子图"替代"全图截断"的方法 |
| 4 | **Characterizing Multi-Hunk Patches: Divergence, Proximity, and LLM Repair Challenges** | ASE 2025 | `10.1109/ASE63991.2025.00137` | 372 个 Java 缺陷的 multi-hunk 实证：多文件 != 多 hunk，且空间分散。直接支撑本项目"跨文件定位"评测子集的设计方法 |
| 5 | **Loc2Repair: A Framework for Evaluating the Impact of File-Level Issue Localization in Repo-Level LLM Repair** | arXiv 2026（未验证会议） | `arXiv:2606.30963` | **本项目最需要的评测框架**。把定位与修复解耦做受控实验：baseline 44.7% -> 预测定位 48.9%/49.1% -> gold 定位 52.4%；gold 引导仍失败说明"定位之上还有 headroom" |
| 6 | **Reduce Before you Repair: Advantages of Combining Program Slicing with Automated Program Repair** | SANER 2025 | `10.1109/SANER64311.2025.00094` | 切片作为定位上下文的**消融项**。本项目已有 MIR def-use 切片（`rust_semantics.py:1558`，1-2 hop），但切片结果如何打包给 Fixer 尚无实验 |
| 7 | **Measure Twice, Locate Once (FaultLens)** | TOSEM 2026 | `10.1145/3831589` | 定位结果**外部校验 + 自查**机制。对应本项目 Navigator 单文件误判后直接 Fast Path、无二次验证的问题 |
| 8 | **CatCoder: Repository-Level Code Generation with Relevant Code and Type Context** | TOSEM 2026 | `10.1145/3779217`（`arXiv:2406.03283`） | 静态分析器提取**类型依赖**并与检索代码合并成 prompt；含 **90 个 Rust 任务**。本项目已有 trait/impl 语义图，可直接借其类型依赖打包策略 |

**次优先**（架构借鉴，非跨文件专项）：SGAgent (TOSEM 2026, `10.1145/3818617`) —— localize->**suggest**->fix 三段式，与本项目 Navigator/Suggester/Fixer 几乎同构，可做 Suggester 的直接对标；LingmaAgent (FSE 2025, `10.1145/3696630.3728549`) —— 仓库图 + MCTS 探索；LLM4FL (TOSEM 2026, `10.1145/3871043`) —— 上下文分组排序 + 图检索 + 复核三 agent；LLM-BL (ICPC 2025, `10.1109/ICPC66645.2025.00064`) —— 候选检索 + 内容压缩 + listwise 排序。

---

## 二、本项目 Fixer 的真实瓶颈（代码核对结论）

> 以下全部为**代码可核查的限制**，不是已测得的失败率。历史统计（`improvment_record.md`）分母为编译错误/任务数，不能当作当前 CKG Fixer 的跨文件故障比例。

| # | 瓶颈 | 代码位置 | 对应文献 |
|---|---|---|---|
| B1 | **贪心单链扩展**：每步选第一个未访问 callee，无 trait/re-export 的多分支展开，默认 3 链 x 3 跳 | `agents/CKG/rust_ckg.py:1614` | ASE 2025 图搜索；KGCompass 多跳路径 |
| B2 | **上下文预算截断**：Fixer 侧 `_build_shared_context(max_chars=1800)`，其中 chain 片段预算 `min(6500, 1800//2)` = 900 字符；且 `_build_snippet_context` 首块超限即 `return`（第 368-369 行），后续链节点不再遍历 | `agents/CKG/multi_agent.py:338-372,398,4385` | CatCoder 类型依赖打包；ASE 2026 部分依赖图；ICPC 2025 LLM-BL |
| B3 | **Fixer 只拿到五行摘要卡片**，而非完整 LocalizationBundle / RepairPlan（`ordered_edits`、API checklist、invariants、forbidden edits 全部降维丢失） | `agents/CKG/multi_agent.py:438-451,4405-4411,4450-4465` | SGAgent 的 suggest 阶段；ReinFix (ICSE 2026) 的 ingredient 检索 |
| B4 | **单文件误判直接走 Fast Path**：impact 只在 Navigator 标为 `multi_target` 时参与路由；`agents/graph/multi_agent.py:287` 反而对单文件也做 impact 预检查 | `agents/CKG/multi_agent.py:299-300` | FaultLens 二次校验；Loc2Repair 定位-修复解耦 |
| B5 | **影响面是截断集合而非传递闭包**：`build_impact_surface` 默认 `max_consumers=12`、`max_symbols_per_file=8`，输入路径截 `rels[:12]`，输出再截 `max_consumers*2`；trait/impl 另限 12；MIR 与词法混合 | `agents/CKG/rust_impact.py:282-298,455-456` | ASE 2026 部分依赖图 |
| B6 | **编辑时不触发编译器**，仅复用缓存语义；workspace dependent 仅直接依赖、<=5 个 | `agents/CKG/tools.py:229,2043` | KGCompass path-guided repair |
| B7 | **Fixer 未暴露动态调用追踪**（RustForger `trace_cli` 未接入）；Cargo 测试只提取 panic backtrace | `agents/CKG/multi_agent.py:3826`、`cargo_testing.py:45` | ChatDBG (PACMSE 2025, `10.1145/3729355`)；LDB (ACL Findings 2024, `10.18653/v1/2024.findings-acl.49`) |
| B8 | **缺评测闭环**：没有把"定位覆盖率"作为独立可测指标 | — | **Loc2Repair**；ASE 2025 multi-hunk |

**已有、不要再造的东西**：`agents/graph/` 并非无图基线——它已有词法 CKG 与影响分析；`agents/CKG/` 的增量是编译器语义 + MIR（`rust_semantics.py:1`）。建议方向是**检索/子图选择 + 上下文打包**，不是再造一个 CKG。

---

## 三、按优先级的改进方案

### P0 —— 先把"定位"变成可测量的变量（对应 B8）

借鉴 **Loc2Repair**（`arXiv:2606.30963`），做**定位-修复解耦**评测：

1. 从 `data/rustbench-all.jsonl` 的参考补丁去重 diff 路径，构造**多文件子集**（注意：一对多等价补丁要单独标注）。
2. 每个任务记录三个上游变量：(1) 无定位 baseline、(2) Navigator/图定位预测、(3) gold 修改文件集。
3. 指标：文件级 Top-1/Top-5 ACC、函数级 ACC、**跨文件召回率**（gold 文件中被定位到的比例），以及端到端 resolved rate。

现成可用样本（历史 `test` 运行中 verdict 为 unresolved）：`chronotope__chrono-378`（datetime/format/parse/scan 4 文件）、`cargo-generate__cargo-generate-511`（git.rs + lib.rs）、`aya-rs__aya-431`（11 个 Rust 文件）、`tracel-ai__burn-815`（5 个 Rust 文件）。**注意**：多文件 gold 不证明每种可行补丁都必须改这些文件，也不能证明失败源于定位——因此必须配 (2)(3) 对照组。

### P1 —— 替换贪心链为"LLM 迭代图搜索"（对应 B1、B5）

借鉴 ASE 2025 图搜索 + ASE 2026 部分依赖图：

- 把 `build_fault_chains` 的"第一个未访问 callee"改为**由 LLM 决定下一步扩展方向**，在 trait impl / re-export / impl-trait 边上显式展开多分支。
- 影响面从"截断集合"改为**按需子图**：以已定位符号为种子做预算感知的双向扩展，而不是固定 12 文件 / 24 consumer 上限。
- 保留确定性 CKG 作为**校验器**而非探索器（这样既保留 Rust 语义精度，又不再被贪心路径绑死）。

### P2 —— 修复上下文打包（对应 B2、B3）

这是**最便宜、最可能立刻见效**的一项。当前 900 字符 chain 预算 + 首片段超限即 `return`，是一个明确的实现缺陷：

1. 修掉 `_build_snippet_context` 的早退：按**跨文件覆盖度**分配预算，而非"第一块占满就退出"。
2. 给 Fixer 结构化摘要而非五行卡片：至少把 `ordered_edits`、API checklist、forbidden edits、跨文件 dependents 单独成块。
3. 借鉴 CatCoder / LLM-BL：候选片段**先排序再压缩**（相关性优先），而非按遍历顺序截断。

### P3 —— 定位结果的二次校验（对应 B4、B7）

借鉴 FaultLens（`10.1145/3831589`）：

- 对 Navigator 的单文件判定增加**外部校验**：该文件的符号是否真的出现在 issue 证据链上？若校验不通过，强制走 Planned Path。
- 补一个低成本对照实验：`agents/graph/multi_agent.py:287` 式的"单文件也做 impact 预检查"，统一预算与模型下对比。这是**可检验的假设**，不是已证实的结论。

### P4 —— Rust 专项的动态证据（对应 B7）

本项目已有 RustForger 的 `trace_cli`，但 CKG Fixer 未接入。可评估把**编译期/运行时证据前置于定位**：

- **RustAssistant**（ICSE 2025, `10.1109/ICSE55347.2025.00022`）与 Rust-lancet（ICSE 2024, `10.1145/3597503.3639103`）说明 Rust 的所有权/借用错误有专门的修复配方，可作为 Rust invariants 的先验。
- **A study of common bug fix patterns in Rust**（EMSE 2024, `10.1007/s10664-023-10437-1`）提供真实 Rust bug 修复模式统计，可直接用于 Suggester 的先验知识。
- **Yuga**（TSE 2024, `10.1109/TSE.2024.3447671`）自动检测 lifetime 标注 bug，虽是检测非修复，但可作为定位信号。

---

## 四、完整相关文献清单

### 顶会/顶刊（本项目可直接对标）

| 论文 | 会场 | 年 | DOI |
|---|---|---|---|
| Issue Localization via LLM-Driven Iterative Code Graph Searching | ASE | 2025 | `10.1109/ASE63991.2025.00249` |
| Characterizing Multi-Hunk Patches: Divergence, Proximity, and LLM Repair Challenges | ASE | 2025 | `10.1109/ASE63991.2025.00137` |
| Effective and Efficient Context Retrieval via Partial Dependency Graph for Repository-Level Code Generation | ASE | 2026 | `10.1145/3832783.3834350` |
| GraphCoder: Enhancing Repository-Level Code Completion via Coarse-to-fine Retrieval Based on Code Context Graph | ASE | 2024 | `10.1145/3691620.3695054` |
| Alibaba LingmaAgent: Improving Automated Issue Resolution via Comprehensive Repository Exploration | ESEC/FSE | 2025 | `10.1145/3696630.3728549` |
| ExpeRepair: Dual-Memory Enhanced LLM-Based Repository-Level Program Repair | PACMSE (FSE) | 2026 | `10.1145/3808181` |
| Demystifying LLM-Based Software Engineering Agents (Agentless) | PACMSE (FSE) | 2025 | `10.1145/3715754` |
| RepairAgent: An Autonomous, LLM-Based Agent for Program Repair | ICSE | 2025 | `10.1109/ICSE55347.2025.00157` |
| Repair Ingredients Are All You Need (ReinFix) | ICSE | 2026 | `10.1145/3744916.3764534` |
| RustAssistant: Using LLMs to Fix Compilation Errors in Rust Code | ICSE | 2025 | `10.1109/ICSE55347.2025.00022` |
| Rust-lancet: Automated Ownership-Rule-Violation Fixing with Behavior Preservation | ICSE | 2024 | `10.1145/3597503.3639103` |
| Reduce Before you Repair: Combining Program Slicing with Automated Program Repair | SANER | 2025 | `10.1109/SANER64311.2025.00094` |
| Multi-CoLoR: Context-Aware Localization and Reasoning Across Multi-Language Codebases | SANER | 2026 | `10.1109/SANER67736.2026.00107` |
| PolySlice: Towards LLM Agents for Program Slicing of Heterogeneous Code Repository | ICSME | 2026 | `10.1109/ICSME67971.2026.00121` |
| LLM-BL: Large Language Models are Zero-Shot Rankers for Bug Localization | ICPC | 2025 | `10.1109/ICPC66645.2025.00064` |
| Revisiting Defects4J for Fault Localization in Diverse Development Scenarios | MSR | 2025 | `10.1109/MSR66628.2025.00022` |
| AutoCodeRover | ISSTA | 2024 | `10.1145/3650212.3680384` |
| CatCoder: Repository-Level Code Generation with Relevant Code and Type Context | TOSEM | 2026 | `10.1145/3779217` |
| SGAgent: Suggestion-Guided LLM-Based Multi-Agent Framework for Repository-Level Software Repair | TOSEM | 2026 | `10.1145/3818617` |
| LLM4FL: Multi-Agent Fault Localization via Graph Navigation and Verbal Reasoning | TOSEM | 2026 | `10.1145/3871043` |
| Measure Twice, Locate Once (FaultLens): Mitigating Hallucinations in LLM-based Agents for Repository-Scale Fault Localization | TOSEM | 2026 | `10.1145/3831589` |
| Integrating Various Software Artifacts for Better LLM-based Bug Localization and Program Repair (DEV) | TOSEM | 2026 | `10.1145/3770581` |
| ToCoLo: A File-level Context-aware Approach for User Review-based Code Localization | TOSEM | 2026 | `10.1145/3831051` |
| SoapFL: A Standard Operating Procedure for LLM-Based Method-Level Fault Localization | TSE | 2025 | `10.1109/TSE.2025.3543187` |
| FlexFL: Flexible and Effective Fault Localization With Open-Source LLMs | TSE | 2025 | `10.1109/TSE.2025.3553363` |
| Yuga: Automatically Detecting Lifetime Annotation Bugs in the Rust Language | TSE | 2024 | `10.1109/TSE.2024.3447671` |
| A study of common bug fix patterns in Rust | EMSE | 2024 | `10.1007/s10664-023-10437-1` |
| ChatDBG: Augmenting Debugging with Large Language Models | PACMSE | 2025 | `10.1145/3729355` |

### 预印本 / 工作坊（未验证为主会，方法参考）

| 论文 | 状态 | DOI |
|---|---|---|
| Enhancing repository-level software repair via repository-aware knowledge graphs (KGCompass) | arXiv 2025 | `arXiv:2503.21710` |
| Loc2Repair: A Framework for Evaluating the Impact of File-Level Issue Localization | arXiv 2026 | `arXiv:2606.30963` |
| CodeR: Issue Resolving with Multi-Agent and Task Graphs | arXiv 2024 | `arXiv:2406.01304` |
| Improving Code Localization with Repository Memory | arXiv 2025 | `arXiv:2510.01003` |
| Tool-integrated Reinforcement Learning for Repo Deep Search (ToolTrain) | arXiv 2025 | `arXiv:2508.03012` |
| LocAgent: Graph-Guided LLM Agents for Code Localization | ACL 2025（非 SE 会） | `10.18653/v1/2025.acl-long.426` |
| OrcaLoca: An LLM Agent Framework for Software Issue Localization | arXiv 2025 | `arXiv:2502.00350` |
| Fixing Rust Compilation Errors using LLMs | arXiv 2023（RustAssistant 前身，勿重复计数） | `arXiv:2308.05177` |
| CG-Diff: Organizing Code Changes Around Call Graphs | arXiv 2026（代码评审工具，非 APR agent） | `arXiv:2609.32057` |
| Reformulate, Retrieve, Localize: Agents for Repository-Level Bug Localization | BoDSE workshop 2026 | `10.1145/3786161.3788460` |
| SWE-smith: Scaling Data for Software Engineering Agents | NeurIPS 2025 | `10.52202/085713-3239` |
| SWE-bench: Can Language Models Resolve Real-World GitHub Issues? | ICLR 2024 | `arXiv:2310.06770` |

### 经典基线（评测设计）

- **You Cannot Fix What You Cannot Find!**（ICST 2019, `10.1109/ICST.2019.00020`）—— 定位偏差如何系统性夸大 APR 评测结果
- **Can automated program repair refine fault localization? A unified debugging approach**（ISSTA 2020）—— 定位与修复的联合优化
- **When LLMs Confront Repository-Level APR: How Well Do They Done?**（ESEC/FSE 2024）—— 仓库级修复的失败模式分析
- **The SWE-Bench Illusion: When SOTA LLMs Remember Instead of Reason**（ESEC/FSE 2026）—— 记忆 vs 推理，对本项目的评测可信度有直接影响
- **Evaluating and Improving Automated Repository-Level Rust Issue Resolution with LLM-based Agents**（ICSE 2026, `10.1145/3744916.3773108`）—— **本项目自身工作**，不是外部新方案

---

## 五、迁移边界（重要）

1. **绝大多数定位工作用 Java/Defects4J 评测**。其"文件-方法"粒度与 Rust 的 crate-module、trait/impl、workspace 跨 crate 依赖不等价。CatCoder（含 90 个 Rust 任务）与 Rust-lancet/RustAssistant 是少数触及 Rust 的工作，优先参考。
2. **多文件 != 多 hunk**。ASE 2025 multi-hunk 实证（372 个 Java 缺陷）表明二者不等价；本项目的"跨文件"子集构造须以**修改文件集**为准，不能用 hunk 数近似。
3. **生成类工作 != 修复类工作**。CatCoder / GraphCoder / STALL+ 是仓库级生成/补全，其检索与打包思路可借，但任务分布不同，不能直接引用其数字。
4. **本项目自身工作已正式发表**：ICSE 2026 `10.1145/3744916.3773108`（README 的 arXiv badge 目前是占位链接，可顺手修正）。
5. **历史失败样本不等于当前失败**。`chronotope__chrono-378` 等 4 例来自旧版 `test` 运行；它们适合作离线定位覆盖率对照，但不能声称当前 CKG 复现了该失败。
6. **不能给 agent 看参考补丁**。多文件 gold 仅用于离线 retrospective 与评测集定义；运行时的历史修复来源（如 ReinFix 的 external ingredients）必须做**时间泄漏**控制。

---

## 六、一句话建议

**不要再造一个 CKG。** 按 P0 -> P2 -> P1 -> P3 -> P4 推进：先用 **Loc2Repair** 式解耦评测把"定位"变成可测变量，再用 **CatCoder / ASE 2026 部分依赖图** 修好 900 字符上下文截断这个确定缺陷，再用 **ASE 2025 迭代图搜索** 替换贪心 fault chain，最后用 **FaultLens** 式二次校验堵住单文件误判。

---

### 附：产出文件

- `analysis/litsearch/corpus.json` —— 770 篇去重语料（含摘要）
- `analysis/litsearch/venue_verification.md` —— 会场定向检索 + 逐项书目核验表
- `analysis/litsearch/verified.json` —— 28 篇已核验论文的机器可读书目
- `analysis/litsearch/*.json` —— 6 组原始检索批次
- `analysis/litsearch/` 下的 `run_search.py` / `consolidate.py` / `focus.py` / `show.py` / `verify_*.py` —— 可复现检索与核验脚本
"""

path = os.path.join(HERE, "REPORT.md")
with io.open(path, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(CONTENT)

print("wrote", path, os.path.getsize(path), "bytes")
