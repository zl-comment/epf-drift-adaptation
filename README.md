# Orthogonal Multi-Layer Drift Adaptation for Multi-Regime Probabilistic Electricity Price Forecasting

> **Repository**: `epf-drift-adaptation` *(方法正式缩略名待定 / Method Acronym TBD)*  
> 面向高波动、多制度迁移电力市场（澳大利亚国家电力市场 AEMO `NSW1` / `QLD1` / `TAS1`，`2015–2024` 十年小时级滚动日前预测）的**三层正交抗漂移概率电价预测框架**代码库。

[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-zhangsanshi%2Faemo--epf--2015--2024-yellow)](https://huggingface.co/datasets/zhangsanshi/aemo-epf-2015-2024)
[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-zhangsanshi%2Fepf--drift--adaptation--v1-blue)](https://huggingface.co/zhangsanshi/epf-drift-adaptation-v1)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## 1. 研究痛点与三大核心创新

电力现货市场同时存在**剧烈跨年度中枢迁移**（如 2021 平稳期 → 2022 能源危机 → 2023 回落期 → 2024 光伏负电价与高波动扩张期）、**极端重尾非对称尖峰**（`-$1,000` 至 `+$16,600 AUD/MWh`）以及**预测时点 24 小时标签成熟滞后（`t - 24h`）**三重挑战：
- **静态模型存在“跨制度排名大反转”**：全局 `Z-score` 神经模型在跨年度均值/方差漂移下严重失准，而均值/标准差 `RevIN` 只要 72h 窗口出现单个万元级尖峰就会撑爆局部标准差、压扁其余 71 小时正常波形；静态树模型则在危机期分裂阈值老化且区间严重欠覆盖。
- **传统短窗滚动模型存在“稀缺尾部爆炸”**：如 `Rolling-LEAR+CP` 因丢弃长期罕见尖峰支撑，在 `2023–2024` 测试期出现 26 次超市场上限的百万澳元级预测爆炸（`RMSE = 2309.8`）。

针对上述耦合难题，本工作提出一套**模型无关、机制正交的三层自适应概率预测框架**：

### 创新一（参数层自适应 — 路线 1）：双时间尺度指数加权因果滚动分位树（`Roll-WGBDT`）
- 保留完整两轮四季历史窗口（`730` 天）并设定样本最小底权（`w_min = 0.05`），确保 5%/95% 极端分位树分裂始终具备历史罕见尖峰支撑，彻底杜绝短窗滚动外推爆炸（测试集超市场上限格数 = **`0`**）；
- 引入快慢双指数混合衰减核（`tau_slow = 540d`, `tau_fast = 56d`, `alpha_fast = 0.35`）配合严格 `t - 24h` 因果边界的 42 天周期滚动重拟合（及直方图零差跨步长复用引擎），快速追踪近期供需与报价结构迁移。

### 创新二（表征层自适应 — 路线 3）：抗尖峰局部中位数/IQR 归一化与因果预调度锚定（`RobustAnchorNorm`）
- 面向任意深度时序预测架构的**即插即用无参数膨胀表征层**：用 72h 历史滚动中位数 $m_t$ 与训练集分位截断四分位距尺度 $\sigma_t$ 替代脆弱的均值/标准差，彻底免疫孤立电价尖峰污染；
- 提取无泄露市场预调度出清价 `predispatch_rrp` 与局部中位数构建动态条件锚点 $a_{t,h}$，让神经网络仅学习无量纲局部残差 $(y_{t,h} - a_{t,h})/\sigma_t$，并对非二值极端输入施加分段线性–`arcsinh` 平滑尾部压缩；
- 在**线性分解（`DLinear`）、分块 Transformer（`PatchTST`）与连续时间神经场（外部基线 `DualTimesField`）**三类异构神经底座上均取得统计显著跃升（`2023–2024` 测试集 MAE 一致降低 **`7.1–7.5 AUD/MWh`**，`2022H2` 危机折 QS 降低 **`2.6–7.3`**）。

### 创新三（推理层校准与跨范式融合 — 路线 2 + 统一融合）：24h 滞后非对称位置–尺度在线共形推断（`LS-ACI`）与树–神经融合
- 严格遵循 `t - 24h` 已成熟残差因果约束，解耦在线滚动位置偏移修正与上下分位非对称指数尺度自适应更新，无需重训底座即可**双向修复滚动树欠覆盖（`69.3% → 78.4%`）与局部归一化神经底座过覆盖（`84.8% → 80.5%–82.0%`）**；
- 将参数层滚动树（路线 1）与表征层鲁棒神经底座（路线 3）经推理层 `LS-ACI`（路线 2）正交融合，打破树模型与神经网络在不同市场制度下的跷跷板效应，在 **2021 平稳期、2022H2 极端危机期、2023–2024 正式测试期** 全周期稳居第一梯队。

---

## 2. 核心实验结果总览（`NSW1` / `QLD1` / `TAS1` 三地区 × 3 种子宏平均）

所有超参数均在 **2023 年前开发折**（Stage 1 `2020 + 2022H1` 选型并记录 SHA256 硬锁，Stage 2 `2021 + 2022H2` 确认）上一次性冻结；`2023–2024` 测试集严格按 `fair-baselines-v1` 协议单趟盲测评估一次。

### 2.1 与 `fair-baselines-v1` 官方 10 大基线同台对比
| 分组（信息时窗口径） | 方法 | `2021` 平稳折 QS | `2022H2` 危机折 QS | **`2023–2024` 测试 QS ± SD** | **测试 MAE ± SD** | **测试 RMSE** | **测试 80%/90% 覆盖** | 超上限爆炸格数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 官方静态基线（最优树） | `FairHPO-Static-LGBM` | 20.28* | 38.59 ± 0.05 | 24.01 ± 0.01 | 37.06 ± 0.01 | 276.9 | 72.4% / 84.9% | 0 |
| 官方静态基线（次优树） | `FairHPO-Static-XGBoost` | — | 39.51 ± 0.14 | 25.31 ± 0.03 | 38.42 ± 0.06 | 276.9 | 73.0% / 85.9% | 0 |
| 官方静态基线（测试最优神经） | `FairHPO-Static-DLinear` | — | 36.57 ± 0.43 | 26.11 ± 0.21 | 44.46 ± 0.51 | 275.4 | 78.2% / 90.2% | 0 |
| 官方静态基线（Transformer） | `FairHPO-Static-PatchTST` | — | 34.38 ± 0.42 | 28.27 ± 0.41 | 46.07 ± 0.98 | 273.7 | 75.5% / 87.7% | 0 |
| 官方静态基线（危机期最优神经） | `FairHPO-Static-TimeXer` | — | 34.16 ± 0.37 | 29.30 ± 0.18 | 46.33 ± 0.43 | 278.0 | 74.0% / 86.2% | 0 |
| 官方滚动再校准基线 | `Rolling-LEAR+CP` *(7d重训+CP)* | — | 34.38 ± 0.00 | 30.05 ± 0.00 | 45.07 ± 0.00 | 2309.8 | 80.3% / 89.8% | 26 *(爆炸)* |
| **本文 Tier 1（纯静态 + 路线 3）** | **`DLinear + R3`** | 19.87 | 31.83 ± 0.29 | **25.85 ± 0.28** | **37.40 ± 0.26** | **272.7** | **82.1% / 90.0%** | **0** |
| **本文 Tier 1（纯静态 + 路线 3）** | **`PatchTST + R3`** | 20.89 | 32.11 ± 0.39 | **25.99 ± 0.36** | **38.85 ± 0.19** | **273.2** | **80.1% / 90.0%** | **0** |
| **本文 Tier 1（纯静态 + 路线 3）** | **`DualField(full) + R3`** | 20.24 | **31.79 ± 0.30** | **26.11 ± 0.10** | **38.75 ± 0.17** | **271.8** | 84.8% / 93.2% | **0** |
| **本文 Tier 2（路线 3 + 路线 2）** | **`DLinear + R3 + LS-ACI`** | 19.66 | 30.73 ± 0.31 | **25.07 ± 0.12** | **37.11 ± 0.23** | 272.5 | **81.5% / 90.5%** | **0** |
| **本文 Tier 2（路线 3 + 路线 2）** | **`DualField(full) + R3 + LS-ACI`** | 20.09 | **30.25 ± 0.20** | **25.46 ± 0.03** | 38.47 ± 0.16 | **271.8** | **82.0% / 91.4%** | **0** |
| **本文 Tier 2（路线 3 + 路线 2）** | **`PatchTST + R3 + LS-ACI`** | 20.63 | 30.99 ± 0.23 | **25.50 ± 0.13** | 38.40 ± 0.11 | 273.1 | **80.5% / 90.3%** | **0** |
| **本文 Tier 3（路线 1 + 路线 2）** | **`Route1_RollLGBM + LS-ACI`** | 19.69 | 29.60 ± 0.03 | **23.01 ± 0.01** | **34.50 ± 0.01** | 275.0 | **78.4% / 88.9%** | **0** |
| **本文 Tier 3（三路线统一融合）** | **`Unified (R1 + DLinear_R3) + LS-ACI`** | **18.77** | 28.12 ± 0.14 | **23.11 ± 0.04** | **34.77 ± 0.05** | 273.5 | **80.7% / 90.5%** | **0** |
| **本文 Tier 3（三路线统一融合）** | **`Unified (R1 + DualField_R3) + LS-ACI`** | **18.95** | **27.72 ± 0.06** | **23.19 ± 0.02** | 35.15 ± 0.06 | **273.0** | **81.2% / 91.1%** | **0** |
| **本文 Tier 3（三路线统一融合）** | **`Unified (R1 + PatchTST_R3) + LS-ACI`** | 19.14 | 28.11 ± 0.15 | **23.22 ± 0.07** | 35.23 ± 0.05 | 273.7 | **80.3% / 90.4%** | **0** |

> *(注：其余官方静态基线 `Linear 26.29`、`GateTS 27.12`、`MLP 28.92`、`DDNN-JSU 31.74` 完整明细及成对 7 天块自助法置信区间见 [`docs/research/drift_adaptation_test_result_20261205.md`](docs/research/drift_adaptation_test_result_20261205.md)。)*

---

## 3. Hugging Face 数据集与预训练模型权重

清洗对齐后的十年无泄露数据集与全部预训练模型权重已托管至 Hugging Face Hub（默认 **Private**，需使用已授权账号登录 `hf auth login` 或配置 `HF_TOKEN` 后拉取）：

| 资源类型 | Hugging Face 仓库 | 内容概览 |
|---|---|---|
| **Dataset（清洗后数据集）** | [`zhangsanshi/aemo-epf-2015-2024`](https://huggingface.co/datasets/zhangsanshi/aemo-epf-2015-2024) | `NSW1` / `QLD1` / `TAS1` `2015–2024` 小时级真实电价负荷 CSV + 严格 `origin <= t` 无未来泄露拼装的 `predispatch`、`interconnector`、`pdpasa` 与 `dwgm` 燃气外生特征（`~253 MB`） |
| **Models & Checkpoints（模型与测试预测）** | [`zhangsanshi/epf-drift-adaptation-v1`](https://huggingface.co/zhangsanshi/epf-drift-adaptation-v1) | ① `36` 个神经网络 `.pt` 权重（`DLinear_R3` / `PatchTST_R3` / `DualTimesField_R3` / `DualTimesField_GlobalZ` × 3 地区 × 3 种子，内含 `RobustAnchorTransform` 局部归一化状态，与盲测输出逐位误差 `0.00`）；② 路线 1 双窗加权 `LightGBM` 24h×5 分位树模型（`.json.gz`）；③ Stage-1 冻结配置 JSON；④ `2023–2024` 正式测试集全方法五分位预测归档（`predictions_2023_2024/*.npz`） |

### 一键下载数据集与模型到本仓库

```bash
pip install -r requirements.txt huggingface_hub

# 1. 下载清洗后的 AEMO 2015–2024 数据集至 ./data/（与 configs/*.yaml 默认路径直接对齐）
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='zhangsanshi/aemo-epf-2015-2024',
    repo_type='dataset',
    local_dir='./data',
)
"

# 2. 下载全部预训练模型权重、冻结配置与 2023–2024 测试集预测归档
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='zhangsanshi/epf-drift-adaptation-v1',
    repo_type='model',
    local_dir='./outputs/hf_packages/epf-drift-adaptation-v1',
)
"
```

### 加载路线 3 神经网络权重与局部归一化器示例

```python
import torch
from forecasting.drift_adaptation import RobustAnchorTransform

ckpt = torch.load(
    "outputs/hf_packages/epf-drift-adaptation-v1/checkpoints/neural/DLinear_R3/NSW1/seed2026.pt",
    map_location="cpu",
    weights_only=False,
)
normalizer = RobustAnchorTransform.from_dict(ckpt["transform_state"])
model_state_dict = ckpt["model_state_dict"]
print(ckpt["kind"], ckpt["mode"], "best_epoch=", ckpt["best_epoch"])
```

---

## 4. 代码结构与文档导航

```text
epf-drift-adaptation/
├── forecasting/
│   ├── drift_adaptation/           # 本文三大核心创新模块
│   │   ├── rolling_gbdt.py         # 路线 1：双时间尺度指数加权 42d 因果滚动 LightGBM
│   │   ├── _lgbm_worker.py         # LightGBM 直方图跨步长零差复用并行工作核
│   │   ├── online_calibrator.py    # 路线 2：严格 24h 滞后非对称位置–尺度在线共形校准 (LS-ACI/LS-CQR)
│   │   └── robust_anchor_norm.py   # 路线 3：局部中位数/IQR 归一化 + 因果 predispatch 锚定 + 平滑尾压缩
│   ├── {dlinear,patchtst,timexer,gatets,mlp,linear,ddnn_jsu,lightgbm,xgboost,lear,lasso,full,no_fields}/
│   │                               # 10 个 fair-baselines-v1 对比基线与外部神经场验证底座
│   ├── aligned_inputs.py           # 统一无泄露 72h→24h 时序特征构造与样本哈希对齐
│   ├── aligned_scoring.py          # 统一五分位 [0.05,0.10,0.50,0.90,0.95] 评分契约
│   ├── fair_hpo.py                 # 三地区独立等预算 HPO 框架
│   └── fair_eval_test.py           # 基线一次性受控测试评估器
├── src/dualfield/                  # 外部连续神经场底座（full）依赖的底层算子
├── configs/                        # 公平协议主配置（fair_sota/fair_baseline_v1.yaml）与各底座配置
├── scripts/                        # 路线 1/2/3 开发集选型验证与 2023–2024 正式盲测执行脚本
├── docs/research/                  # 预注册协议、Stage-1 冻结 JSON（SHA256 锁）、测试台账与完整报告
├── logs/forecasting/               # fair-baselines-v1 官方 10 基线对照表与核验快照
└── tests/                          # 122 项因果遮断、测试集防泄露、断点逐位等价与端到端单元测试
```

### 研究报告与协议索引
- **`2023–2024` 正式测试集完整评估报告**：[`docs/research/drift_adaptation_test_result_20261205.md`](docs/research/drift_adaptation_test_result_20261205.md) · [预注册协议](docs/research/drift_adaptation_test_protocol_20261205.md) · [测试台账](docs/research/drift_adaptation_test_ledger.json)
- **`2020–2022` 开发集三路线验证总览**：[`docs/research/drift_adaptation_routes123_dev_summary_20261205.md`](docs/research/drift_adaptation_routes123_dev_summary_20261205.md)
  - 路线 1：[方案](docs/research/route1_rolling_gbdt_plan_20261204.md) · [冻结参数](docs/research/route1_selection_frozen_20261204.json) · [开发集结果](docs/research/route1_rolling_gbdt_result_20261204.md)
  - 路线 2：[方案](docs/research/route2_asymmetric_aci_plan_20261204.md) · [冻结参数](docs/research/route2_selection_frozen_20261204.json) · [开发集结果](docs/research/route2_asymmetric_aci_result_20261204.md)
  - 路线 3：[方案](docs/research/route3_robust_anchor_plan_20261205.md) · [冻结参数](docs/research/route3_selection_frozen_20261205.json) · [开发集结果](docs/research/route3_robust_anchor_result_20261205.md)
- **`fair-baselines-v1` 基线主表**：[`logs/forecasting/main_comparison_20261204/README.md`](logs/forecasting/main_comparison_20261204/README.md) · [协议](docs/research/fair_baselines_protocol_20261202.md)

---

## 5. 快速测试与复现

```bash
# 1. 运行全部单元测试
PYTHONPATH=. .venv/bin/python -m pytest -v

# 2. 开发集验证（严格仅限 2023 年前切分）
PYTHONPATH=. .venv/bin/python scripts/run_route2_dev_validation.py
PYTHONPATH=. .venv/bin/python scripts/run_route1_dev_validation.py --workers 24 --threads-per-worker 4
PYTHONPATH=. .venv/bin/python scripts/run_route3_dev_validation.py --backbones dlinear patchtst full --stage dry-run

# 3. 2023–2024 正式测试集受控评估预检（含冻结 SHA256 强校验与防重跑锁）
PYTHONPATH=. .venv/bin/python scripts/run_drift_adaptation_test_eval.py --dry-run

# 4. 重新导出并校验 Hugging Face 数据集与模型归档包
PYTHONPATH=. .venv/bin/python scripts/export_hf_packages.py --gpus 0 1 2 4 5 7
```

## License

MIT License
