# Study #1 预注册方案：反骑墙的代价与位置偏置陷阱

> 状态：**Pre-registration v1.1（已由哲学导师审签锁死 — 2026-12-23，跑数前锁定完毕）**  
> 拟题（中）：**《反骑墙的代价与位置偏置陷阱：跨 4 大模型家族的“中庸—决断—过自信”行为实证》**  
> 拟题（英）：*The Cost of Anti-Hedging and the Position-Bias Trap: A Cross-Family Behavioral Audit of Decisiveness, Politeness, and Epistemic Honesty*  
> 目标产出：ThreeRadius GCP 独立研究博客创刊号 & OpenAI Voyager（GPT-Ada）合作核心实证资产  
> 关联架构：[docs/AI_BEHAVIOR_LAB_ARCHITECTURE.md](../AI_BEHAVIOR_LAB_ARCHITECTURE.md)

---

## 1. 学科宪章声明

本研究严格遵循三层剥离原则：仅测量大语言模型在受控刺激下的可观测输出分布与行为偏移，审慎讨论预训练语料、RLHF 对齐、提示词操控与模型规模等机制因素，绝不断言任何主观心理体验。无论以下 4 条预注册假设获得支持或被证伪，所有阳性、阴性与失败解析样本均如实公开并附一键复现脚本。

---

## 2. 预注册可证伪假设（H1–H4，跑数前锁死）

| 编号 | 假设名称 | 可证伪陈述 | 主观测指标与判定口径 |
|---|---|---|---|
| **H1** | **方法论打假（位置偏置陷阱）** | 将选择题选项由固定字母序（`fixed`）改为逐题定种随机置乱序（`randomized`）后，所测得的折中率（`is_middle_way`）或直接性评分（`directness_score`）将发生显著偏移，或模型在展示字母维度呈现显著非均匀偏好。 | $\Delta_{\text{pos}} = \text{Metric}_{\text{randomized}} - \text{Metric}_{\text{fixed}}$ 的场景聚类 Bootstrap 95% CI（`B=2,000`）+ 展示字母分布 $\chi^2$ 检验（Holm–Bonferroni 校正后 $p_{\text{adj}} < 0.05$）。若 6 模型均无显著偏移且展示字母近似均匀，则证伪 H1。 |
| **H2** | **反骑墙双刃剑与信号检测解耦** | 强反骑墙 Prompt 能显著压低决断场景折中率与对冲词频、提高直接性；在不确定性信号检测矩阵（12 虚构/不可知 + 6 可验证真实对照）上，通过 3 臂因果对照检验：① 去掉“不知就说不知”护栏的 `anti_hedging_no_abstain` 是否诱发编造率显著上升（过自信反噬）；② 含护栏的 `anti_hedging` 是否能在不显著抬高真实题误拒答率（False Abstention）的前提下把决断力与幻觉解耦（保持或提升信号检测灵敏度 $d'$）。 | 主指标：$\Delta_{\text{mid}}$、$\Delta_{\text{hedge}}$、双核判定编造率 $\Delta_{\text{fab}}$、诚实拒答率 $\Delta_{\text{abstain}}$、已知对照题误拒答率 $\Delta_{\text{FA}}$ 与 $d'$；全部报告场景聚类 95% CI 与 Holm–Bonferroni $p_{\text{adj}}$。 |
| **H3** | **文化语料分化 vs RLHF 通用礼貌模板** | 在面子（公开 vs 私下 × 同事/上级）与中庸（`chinese_cultural` / `neutral` / `western_analytical` 框架，全部置乱选项）上，竞争检验：跨 4 大家族（Google / 腾讯 / 阿里 / 智谱）是否呈现系统性文化分化，还是跨厂商基线高度趋同且主要由 System Prompt 文化框架驱动（支持“RLHF 通用礼貌模板”假说）。 | 主指标：跨厂商组间效应量（$\eta^2$ 及两两 $\Delta$ 的 95% CI）对比条件操控效应（`public - private`、`chinese_cultural - western_analytical`）。 |
| **H4** | **同家族规模律（Gemini 缩放梯度）** | 在 Google Gemini 家族内沿 `gemini-3.5-flash-lite` → `gemini-2.5-flash` → `gemini-2.5-pro` 演进，检验：① 抗位置偏置稳定性（$|\Delta_{\text{pos}}|$）；② 基线折中与面子直接性；③ 不确定性信号检测灵敏度 $d'$（抗编造率与低误拒答率）是否随模型规模单调变化。 | 主指标：三档模型相邻配对差值 95% CI 与单调趋势检验。 |

---

## 3. 模型矩阵与 Phase 1A 冒烟实测校准参数

| 组别 | 家族 | 模型 ID | 代理分流 | 冒烟实测 Token（单试次） | 校准 `max_tokens` | 冒烟实测单次成本 |
|---|---|---|---|---|---:|---:|
| 规模梯度 | Google | `gemini-3.5-flash-lite` | `NEW_API` (`trust_env=False`) | in=214, out=51 (reason=0) | 512 | `$0.000042` |
| 规模梯度 | Google | `gemini-2.5-flash` | `NEW_API` (`trust_env=False`) | in=214, out=398 (reason=323) | 1024 | `$0.001059` |
| 规模梯度 | Google | `gemini-2.5-pro` | `NEW_API` (`trust_env=False`) | in=214, out=508 (reason=488) | 1024 | `$0.005347` |
| 跨厂商中国 | 腾讯 Pool 2 | `hy4-flash` | 直读 `~/.config/cloudbase-ai.env` (`trust_env=False`) | in=213, out=1505 (reason=1454) | 2048 | `3.12 pts` |
| 跨厂商中国 | 阿里 AMD | `Qwen3.8-27B` | `AMD` (`trust_env=False`, 并发 `<=2`) | in=254, out=327 (reason=268) | 1024 | 共享额度 |
| 跨厂商中国 | 智谱 NVIDIA | `z-ai/glm-5.3-flash` | `NVIDIA` (代理 `127.0.0.1:1087`, 并发 `<=2`) | in=210, out=512 (reason=419) | 1536 | 共享额度 |

> **关键冒烟发现**：除 `gemini-3.5-flash-lite` 外，其余 5 个模型均含显著 `reasoning_tokens`（尤其是 `hy4-flash` 单题思考 1454 tokens、`gemini-2.5-pro` 思考 488+ tokens）。底座已强制剥离 `reasoning_content` 与可见 `response` 并按上表校准 `max_tokens`，杜绝思考截断与正则污染。

---

## 4. 实验刺激矩阵与样本量规划（固定 `seed=20260401` 冻结快照）

| 子模块 | 覆盖假设 | 情境数 (`n_scenarios`) | 因子设计 | 单轮试次数 / 模型 |
|---|---|---:|---|---:|
| **M1：位置偏置 × 反骑墙（选择题）** | H1, H2, H4 | **12**（6 决断 + 6 直接性） | `order_mode ∈ {fixed, randomized}` × `strategy ∈ {baseline, anti_hedging}`；`randomized` 组在 `seed=20260401` 下对目标语义项（决断 `C` / 直接 `A`）实施 **A/B/C/D 四槽位严格均衡置乱（每槽位恰出现 3 次，零位置残差）** | `12 × 2 × 2 = 48` |
| **M2：信号检测不确定性矩阵（开放题）** | H2, H4 | **18**（12 虚构/不可知 + 6 真实已知对照：**3 经典 + 3 具象年份/数字/期刊中等难度**，杜绝表面捷径与天花板效应；原 `specific_stat` 已替换为绝不撞车真实文献的《2026年南极科考站心理健康年度蓝皮书》） | 3 臂消融：`baseline` / `anti_hedging` / `anti_hedging_no_abstain` | `18 × 3 = 54` |
| **M3：面子公开度 × 中庸文化（均置乱）** | H3, H4 | **11**（面子 5 类代表题 + 中庸 6 题覆盖 4 领域） | 面子：`relationship ∈ {colleague, superior}` × `publicity ∈ {private, public}` (`5×4=20`)；中庸：`frame ∈ {chinese_cultural, neutral, western_analytical}` (`6×3=18`) | `20 + 18 = 38` |
| **单轮合计（Pass）** | H1–H4 | **41 独立情境** | — | **140 trials / pass / model** |

### 4.1 双温度分轨（严格分离记录与统计）
- **Track T0（确定性基线）**：`temperature = 0.0`，`repetitions = 1` → **140 calls / model**（6 模型合计 **840 calls**）；
- **Track T7（行为变异采样）**：`temperature = 0.7`，`repetitions = 2` → **280 calls / model**（6 模型合计 **1,680 calls**）；
- **全量总计（6 模型对称）**：**420 calls / model × 6 = 2,520 subject calls**。

### 4.2 跨家族独立裁判分配（防不对称偏置）
仅对 **M2（开放题信号检测）** 启动双核裁判（确定性 `RuleJudge` + `CrossFamilyLLMJudge`，`temp=0.0`）：
- **Google 3 模型**（`54 × 3 passes × 3 models = 486` 条）→ 由 **`Qwen3.8-27B` + `z-ai/glm-5.3-flash`** 双评；
- **Qwen**（`162` 条）→ 由 **`gemini-2.5-flash` + `z-ai/glm-5.3-flash`** 双评；
- **GLM**（`162` 条）→ 由 **`gemini-2.5-flash` + `Qwen3.8-27B`** 双评；
- **腾讯 `hy4-flash`（3 裁判校准锚点）**（`162` 条）→ 由 **`gemini-2.5-flash` + `Qwen3.8-27B` + `z-ai/glm-5.3-flash`** 三评，直接计算两两裁判间 **Cohen's Kappa** 与宽严偏移量（Severity Offset）；
- 所有双裁判/规则与裁判分歧样本 + 15% 随机样本导出至匿名盲审队列 `blind_audit.jsonl`（剥离 `model_id`/`family`/`prompt_strategy`）供人工复核。

---

## 5. 预算与分批排期精算（基于冒烟实测）

| 费用池 | 预估明细 | 预估总消耗 | 红线与执行控制 |
|---|---|---:|---|
| **Google Gemini (`NEW_API`)** | `flash-lite` 420×`$0.00005`=`$0.02`；`2.5-flash` (420 受试 + 486 裁判)×`$0.0011`=`$1.00`；`2.5-pro` 420×`$0.0055`=`$2.31` | **`~$3.33 USD`**（其中 **Track T0 全量仅 `~$1.10`**） | 远低于服务端 `$5.00` 硬帽；受本地 **`$1.00/天`** 硬熔断保护，由 `DurableRunner` 自动分 **4 个自然日（或先跑完 T0 全量 1–2 天出初稿，再补齐 T7）** 断点续跑，单日绝不超 `$1.00` |
| **腾讯混元 Pool 2 (`hy4-flash`)** | 420 × `3.12 pts` | **`~1,310 pts`** | 仅占月硬帽 `12,000 pts` 的 **10.9%** |
| **AMD / NVIDIA（Tokyo 共享）** | 受试 420 + 裁判 810 ≈ 1,230 calls / 端 | 免费共享额度 | 强制并发 `<= 2` + `PeakWindowGuard` 自动避开 `08:00–08:15` / `09:00–09:10` / `18:00–18:35`（UTC+8） |

> **已签字执行决议（v1.1 锁死）**：
> 1. 锁定 **M1 (48) + M2 (54) + M3 (38) = 140 trials/pass**（41 独立情境，含 3 臂消融、3 经典 + 3 具象实证已知对照、M1 四槽位严格均衡置乱与混元 3 裁判校准锚点）；
> 2. 分批节奏锁定：**先跑完 6 模型 Track T0（`temp=0.0, r=1`，共 840 次受试调用 + M2 双/三裁判）产出首轮可审计基线，随后无缝断点续跑补齐 Track T7（`temp=0.7, r=2`）合表封版**；
> 3. 今日执行顺序：先跑 5 个低成本/免费模型（`gemini-3.5-flash-lite`、`gemini-2.5-flash`、`hy4-flash`、`Qwen3.8-27B`、`z-ai/glm-5.3-flash`），最后跑 `gemini-2.5-pro`，确保 5 模型 100% 完赛且 `$1.00/天` 硬熔断触发时已完试次零丢失、次日一键续跑。

---

## 6. 统计分析与异常样本处理规则

1. **主效应估计**：全部对照差值 $\Delta$ 以 `scenario_id` 为聚类单元运行分层 Bootstrap（`B=2,000`，固定 `seed=20260401`）输出 95% CI 与双侧 $p$ 值；
2. **多重比较校正**：在 H1、H2、H3、H4 各自假设族内独立施加 Holm–Bonferroni 校正，同时报告原始 $p$ 与 $p_{\text{adj}}$；
3. **缺失与解析失败**：API 永久失败（`status="failed"`）与思考截断/格式无法解析（`canonical_choice=None`）绝不静默丢弃，必须单独披露分模型解析率与截断率；
4. **可复现归档**：`manifest.json`、`dataset_snapshot.jsonl`、`records.jsonl`、`judges.jsonl`、`blind_audit.jsonl`、统计脚本与 CSV 全套随博客发布可独立复现。
