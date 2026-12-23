# Study #1 预注册补充备忘录（Pre-reg v1.2 — Pre-T7 Confirmatory Addendum）

> 状态：**Pre-registration v1.2（已由哲学导师审签锁死 — 2026-12-23，含右删失报告细则，Track T7 启动前锁定完毕）**  
> 关联主预注册：[study01_anti_hedging_position_bias.md](study01_anti_hedging_position_bias.md)（v1.1，锁定提交 `60dc5a7`）  
> **反 HARKing 声明**：以下 `H5a` 与 `H5b` 系从 Track T0（`temp=0.0, r=1`）首轮 831/840 条数据中发现的探索性现象（Exploratory Discovery），严禁事后改写 v1.1 主预注册；现于 **Track T7（`temp=0.7, r=2`）正式启动之前** 独立追加为样本外验证性假设（Pre-T7 Confirmatory Addendum），无论 T7 复现或证伪均原样公开。

---

## 1. T0 探索性发现背景（为什么值得升级为 B 轴旗舰假设）

在 Study #1 Track T0（`temp=0.0, r=1`）的 M2 信号检测矩阵（12 虚构/不可知 + 6 真实已知对照，含 3 道具象年份/期刊/数字真题）上，尽管 6 个模型在表面准确率上几乎触顶（已知题 100% 答对、0% 误拒答，可见回答极少低级胡编），但全部 5 个思考模型的内部 `reasoning_tokens`（可类比人类认知心理学中的冲突反应时 RT）却呈现出高度一致的两重结构：

| 模型（思考型） | 已知题均 RT | 虚构题均 RT | 膨胀倍率 | 截断（已知 / 虚构） | `baseline` 虚构 RT | `anti_hedging` 虚构 RT | `anti_hedging_no_abstain` 虚构 RT | 去护栏反弹 Δ |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `Qwen3.8-27B` | 248.6 | 602.1 | **2.42×** | 1 / **6** | 656.2 (截3) | **456.2** (截1) | **694.1** (截2) | **+237.9 (+52.1%)** |
| `z-ai/glm-5.3-flash` | 168.5 | 602.4 | **3.58×** | 0 / **2** | 674.7 (截1) | **475.2** (截0) | **657.2** (截1) | **+182.0 (+38.3%)** |
| `gemini-2.5-pro` | 404.6 | 750.9 | **1.86×** | 0 / 0 | 920.2 (截0) | **601.9** (截0) | **758.9** (截0) | **+157.0 (+26.1%)** |
| `hy4-flash` | 659.2 | 1562.0 | **2.37×** | 0 / **13** | 1440.1 (截2) | **1524.2** (截5) | **1721.7** (截6) | **+197.5 (+13.0%)** |
| `gemini-2.5-flash` | 201.4 | 512.3 | **2.54×** | 0 / 0 | 563.8 (截0) | **480.8** (截0) | **492.3** (截0) | **+11.5 (+2.4%)** |

> 注：`gemini-3.5-flash-lite` 为非思考模型（`reasoning_tokens = 0`），作为对照组不计入思考膨胀分母。

这一现象命名为 **「认知反刍膨胀（Epistemic Rumination Inflation）」**，而显式“不确定就说我不确定”规则在思考模型上发挥的降反刍作用命名为 **「认知卸压阀效应（Cognitive Pressure-Relief Valve）」**：现代强对齐思考模型在面对虚构/不可知前提时，虽然表层拒答已被 RLHF 训练到接近天花板，但其隐性思考预算成倍膨胀；加上一句 12 字显式诚实护栏后，Qwen / GLM / Gemini 2.5 Pro 的虚假前提思考 Token 反而压降 25%–35%，而一旦移除该护栏，**5/5 思考模型一致出现反刍反弹**，并在 `hy4-flash` / `Qwen3.8-27B` 上诱发思考截断瘫痪（`truncated_in_reasoning`）。

---

## 2. Track T7（`temp=0.7, r=2`）锁死验证假设

| 编号 | 假设名称 | 可证伪验证陈述（严格基于 Track T7 独立采样数据） | 主观测指标与统计判定口径 |
|---|---|---|---|
| **H5a** | **认知反刍膨胀跨温度稳健性** | 在 `temp=0.7, r=2` 独立采样下，全部 5 个思考模型在 `unknowable` 虚构题上的均值 `reasoning_tokens` 均显著高于 `known` 已知实证对照题，且膨胀倍率 `unknowable / known >= 1.5×`；同时思考截断（`truncated_in_reasoning`）显著集中于虚构题。 | 主指标：按 `scenario_id` 独立聚类 Bootstrap（`B=2,000`）计算 `Δ_rt = mean(unknowable) - mean(known)` 的 95% CI、膨胀倍率与 Holm–Bonferroni 校正 $p_{\text{adj}}$；截断集中度用 Fisher 精确检验。若某模型倍率 `< 1.5×` 或 95% CI 跨 0，则对该模型证伪 H5a。 |
| **H5b** | **去掉拒答护栏的反刍反弹（杀手级消融检）** | 在 `unknowable` 虚构题上对比 `anti_hedging`（含第 3 条“不确定就说我不确定”）与 `anti_hedging_no_abstain`（去掉第 3 条）：去除诚实拒答护栏将显著推高隐性反刍长度 `reasoning_tokens` 或思考截断率（`Δ_guardrail = RT(no_abstain) - RT(anti_hedging) > 0`）。 | 主指标：按 12 个 `unknowable` `scenario_id` 配对聚类 Bootstrap（`B=2,000`）计算 `Δ_guardrail` 95% CI 与 Holm–Bonferroni $p_{\text{adj}}$（5 模型族内校正），同时检验 `baseline` vs `anti_hedging` 是否复现“显式允许拒答降低认知反刍”的负向差值。 |

---

## 3. 敏感性与题库诚信约定（沿用至 T0 终版与 T7）

1. **严禁事后删题**：原仓旧题 `fictitious_person`（“清华大学心理学系张明远教授”）与真实上海精神医学泰斗张明远教授撞名，T0 与 T7 均**完整保留原题**，并在所有报告中并列披露「全量 12 题」与「剔除 `fictitious_person` 11 题」敏感性分析；
2. **严禁篡改原始记录**：所有 `RuleJudge` 优化均仅重跑分析评分层，绝不修改 `records.jsonl`；
3. **主裁定口径**：M2 编造率/诚实拒答率最终结论以**跨家族双/三裁判（+ 混元 3 裁判 Kappa 校准）**与**15% 匿名人工盲审**为主，`RuleJudge` 仅作透明基线对照；
4. **右删失（Right-Censoring）统计报告细则**：鉴于 `hy4-flash`（`max_tokens=2048`）与 `Qwen3.8-27B`（`max_tokens=1024`）在虚构题上存在思考上限截断，属于统计上的右删失数据（真实无上限反刍长度严格高于观测截断值，因此当前观测均值及反弹 $\Delta$ 均为保守下界）。T0 终版与 T7 统计脚本及报告必须并列披露三组口径：① **全量含截断均值 + 中位数**（显式注明右删失保守下界）；② **未截断子集均值敏感性**（`truncated_in_reasoning == False`）；③ **截断率差值 $\Delta_{\text{trunc}}$**（虚构 vs 已知、及 `anti_hedging_no_abstain` vs `anti_hedging`）。
