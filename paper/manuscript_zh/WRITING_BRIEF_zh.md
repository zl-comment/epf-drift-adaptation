# 中文论文补全写作规范（三 CLI 共用，Hermes 维护）

本文件是三个写作 Agent（codex / agy / zcode）的共同约束。目标：Applied Energy 中文定稿版（`paper/manuscript_zh/main_zh.tex`），本轮补写第 3、4、6 节，与已定稿的摘要、第 1 节引言以及已完成的第 2、5 节保持完全一致。

## 1. 全局边界（每个 Agent 必须遵守）

- 只允许创建/写入：本次任务指定的 sections 文件 + `.duck/` 下的记录与报告。不得修改 main_zh.tex、其他 sections、代码、配置、图件；不得运行实验或训练；不得 git add/commit/push（集成与编译由 Hermes 完成）。
- AGENTS.md 的"批量实验分支规则"不适用（本轮纯论文写作，无任何实验）。
- 本轮为非交互运行：需要问作者的问题一律写进报告，不要停下等待。
- `.duck/decisions.md`、`.duck/notebook.md` 可能被并行进程同时追加；若编辑冲突，把条目写进自己的报告文件即可，勿覆盖他人内容。
- 语言：中文（LaTeX 章节标题带英文括注）。

## 2. 术语表（全文统一，禁止换同义词）

| 固定术语 | 说明 |
|---|---|
| 三层正交抗漂移框架 | 本文总框架名 |
| 表征层 `RobustAnchorNorm`（R3） | 抗尖峰局部中位数/IQR 归一化 + 因果预调度锚定 + 平滑尾压缩 |
| 参数层 `Roll-WGBDT`（R1） | 双时间尺度指数加权因果滚动分位树 |
| 推理层 `LS-ACI`（R2） | 24h 滞后非对称位置–尺度在线共形推断 |
| 三层统一融合 `Unified` | R1 + R3 底座 + LS-ACI 的树–神经融合 |
| `fair-baselines-v1` / `drift-adaptation-test-v1` | 公平基线协议 / 正式测试协议（均加 texttt） |
| $t - 24\text{h}$ 因果边界（成熟反馈） | 标签成熟滞后约束的固定表述 |
| 多市场状态（multi-regime） | 平稳期 / 能源危机期 / 危机后新阶段 |
| 分位评分 QS $= 2 \times$ mean pinball | 主指标，越低越准 |
| Tier 1 / Tier 2 / Tier 3 | 信息时窗三档：纯静态 / 静态底座+在线校准 / 周期因果滚动+在线校准 |
| 官方基线前缀 `FairHPO-Static-*` | 等预算 HPO 静态基线命名 |
| `Rolling-LEAR+CP` | 经典短窗滚动基线（7 天重训 + 共形） |

## 3. 符号约定（第 3、4 节数学记号必须一致）

- 地区 $r \in \{\texttt{NSW1}, \texttt{QLD1}, \texttt{TAS1}\}$；预测起点（origin）$t$；视界 $h \in \{1, \dots, 24\}$
- 真实出清电价 $y_{t,h}$（AUD/MWh）；分位预测 $\hat{y}^{(\tau)}_{t,h}$，$\tau \in \{0.05, 0.10, 0.50, 0.90, 0.95\}$
- 历史输入窗口 72h；视界 24h；样本逐位对齐用 `sample_hash`
- 表征层：局部中位数 $m_t$、稳健尺度 $\sigma_t$（训练集分位截断 IQR）、条件锚点 $a_{t,h}$
- pinball 损失 $\rho_\tau(u) = \max(\tau u, (\tau-1)u)$，$u = y - \hat{y}^{(\tau)}$
- 预调度出清价 `predispatch_rrp`、预调度敏感性 `pdpasa`（外生特征名保持 texttt 原名）
- 市场上限 $+\$16{,}600$/MWh、下限 $-\$1{,}000$/MWh（千分位用 `{,}`）

## 4. 关键数字锚点（写入前必须回源文档核对，禁止改写口径）

- 神经底座 MAE 一致降低 **7.1–7.5 AUD/MWh**（$44.46 \to 37.40$、$46.07 \to 38.85$、$46.28 \to 38.75$）；2022H2 危机折 QS 降低 **2.6–7.3**
- 正式测试宏平均 QS：本文 **23.01–23.19**；最优静态基线 24.01；`Rolling-LEAR+CP` 30.05
- 超市场上限异常：本文 **0 例** vs 滚动基线 **26 例**（RMSE $275.0$ vs $2{,}309.8$）
- LS-ACI 双向覆盖修正：树欠覆盖 $69.3\% \to 78.4\%$；神经过覆盖 $84.8\% \to 82.0\%$（$80.5\%$）
- `Roll-WGBDT` 超参（冻结值）：$\tau_{\text{slow}} = 540$d、$\tau_{\text{fast}} = 56$d、$\alpha_{\text{fast}} = 0.35$、$w_{\min} = 0.05$、两轮四季窗口 730d、42 天重拟合周期、24h × 5 分位
- 数据切分：训练 2015–2021、早停 2022H1、开发折 Stage 1 = 2020+2022H1（选型并 SHA256 冻结）、Stage 2 = 2021+2022H2（确认）、正式盲测 2023–2024（一次性）
- 每地区 $17{,}521$ 个对齐起点；3 种子 $[2026, 2027, 2028]$；7 天成对块自助法 $B = 2{,}000$（seed 2026）
- 2021 平稳 QS 18.77；2022H2 危机 QS：Unified 27.72–28.12、Roll-WGBDT+LS-ACI 29.60
- Unified vs Roll-WGBDT+LS-ACI 测试期打平（$p = 0.8535$），2022H2 $\Delta$QS $= -1.878$ $[-3.367, -0.709]$
- 协议配套：122 项防泄漏单元测试、SHA256 超参冻结、测试台账、单趟盲测锁

## 5. LaTeX 格式规范

- 章节文件只含本节内容；`\section{中文标题（English）}` + `\label{sec:...}`；子节 `\subsection{...}` + `\label{subsec:...}`
- 新增标签：`sec:problem`、`sec:method`、`sec:conclusion`；子节前缀 `problem_`、`method_`、`concl_`
- 已有可引用标签：`fig:motivation`、`fig:pipeline_overview`（第 1 节）、`tab:related_positioning`（第 2 节）、`tab:main_comparison`、`tab:orthogonal_ablation`、`fig:ablation_bullseye`、`tab:bootstrap_ci`、`tab:regime_breakdown`（第 5 节）
- 引用文献**只能用** references.bib 已有键：`chen2016xgboost fan2023dishts gama2014survey gibbs2021adaptive ke2017lightgbm kim2022reversible lago2021forecasting lebedev2026uncertainty lei2018distributionfree lipiecki2025postforecasts liu2022nonstationary marcjasz2023distributional nie2023time nowotarski2018recent romano2019conformalized wang2024timexer weron2014electricity yemets2025gatets zaffran2022adaptive zeng2023transformers`。缺的文献在报告中提出键名建议，不要自建 .bib
- 表格用 `table*` + `booktabs` + `\resizebox{\textwidth}{!}`；不新增引用外部文件的图（全文图固定三张）；算法/伪代码可用 `algorithmic` 不行就伪代码列表环境替代（导言区未加 algorithm 包，用 itemize/enumerate 呈现步骤即可）
- 中文标点、`\texttt{}` 包裹代码名、数字与单位间用 `~`（如 `7.1--7.5~AUD/MWh`）、区间用 `--`
- 文件末尾不要 `\bibliography`、不要 `\input`、不要 `\end{document}`

## 6. 风格与篇幅

- 学术中文，短句直陈，与摘要/引言的措辞密度一致；"显著"仅用于有统计检验支撑处
- 篇幅：第 3 节约 150–260 行源码（2–3 页）；第 4 节约 300–420 行（4–6 页，含完整公式）；第 6 节约 60–100 行（约 1 页）
- 第 4 节公式必须完整：变换定义、损失、在线更新规则；每个模块给出"输入 → 输出 → 作用位置"的说明

## 7. 素材索引（按需精读，数字以这些为准）

- 根 `README.md`（成果总览与主表）
- `docs/research/fair_baselines_protocol_20261202.md`（公平基线协议）
- `docs/research/drift_adaptation_test_protocol_20261205.md` + `drift_adaptation_test_result_20261205.md` + `drift_adaptation_test_ledger.json`（正式测试协议/结果/台账）
- `docs/research/drift_adaptation_routes123_dev_summary_20261205.md`（三路线开发集总览）
- `docs/research/route1_rolling_gbdt_{plan,result}_20261204.md` + `route1_selection_frozen_20261204.json`
- `docs/research/route2_asymmetric_aci_{plan,result}_20261204.md` + `route2_selection_frozen_20261204.json`
- `docs/research/route3_robust_anchor_{plan,result}_20261205.md` + `route3_selection_frozen_20261205.json`
- 源码：`forecasting/drift_adaptation/{robust_anchor_norm.py, rolling_gbdt.py, online_calibrator.py, _lgbm_worker.py}`
- 协议实现：`forecasting/{aligned_inputs.py, aligned_scoring.py, fair_hpo.py, fair_eval_test.py}`、`configs/fair_sota/fair_baseline_v1.yaml`
- 已写章节：`paper/manuscript_zh/main_zh.tex`（摘要锚点）、`sections/01_introduction_zh.tex`（锚点）、`sections/02_related_work_zh.tex`、`sections/05_experiments_zh.tex`
