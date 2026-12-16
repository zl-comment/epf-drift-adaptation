# Applied Energy v2 审稿问题复核

研究分支为 `research/ae-v2-server93-20261216`。仓库起点为 `c0dcf9d877dc5790c745ddf18cd75121a8c1484d`，本轮修改前的双语稿快照为 `0313d2022592900bbb1c5d30aaeffe49c0d73f2f`。仅在 server93 执行计算。独立运行目录为 `/root/ae_v2_20261216_0313d20`。本轮未更改澳洲原始数据、已冻结预测、既有测试台账或历史评分。

## 资料和复核口径

| 编号 | 可直接利用的证据 | 需要补充的工作 |
| --- | --- | --- |
| 02 | [首份诊断](../../../logs/forecasting/fair_baselines_test_20261203/verification.json)和[终评代码](../../../scripts/run_drift_adaptation_test_eval.py)支持 84/365 日窗口、变换、双侧截断敏感性。终评按同一起点和提前期的最大分位数超过 16,600 计一次。 | 原始 LEAR 数组缺失。早期 26 与终评 18 不能据汇总逆推。优先恢复历史预测及当时的计数程序。新拟合不能证明旧文件的内容。 |
| 08 | [历史锚定对照](../route3_robust_anchor_result_20261205.md)可固定阈值比较锚定系数。 | 三个神经网络在 2021 和 2022 下半年做六组对照。全局标准化、外层无仿射可逆均值标准差归一化、固定中位数和四分位距下锚定开关与压缩开关的四种组合。预调度变量仍可作为输入。 |
| 09 | [历史重估对照](../route1_rolling_gbdt_result_20261204.md)及权重下界。730 日内下限 0.05 不起作用。 | 同一批 42 日重估时点比较 180 日双衰减、730 日等权、730 日单衰减及双衰减。各组沿用首次选择的轮数，校准从空记录开始。 |
| 10 | 冻结的未校准预测足以复算，含树和神经网络。 | 同一冷启动历史下重放 LS-CQR、Sym-ACI、LS-ACI 和固定倍数对照。考察 QS、覆盖率、区间宽度及两端越界率。 |
| 11 | 2021 年 DLinear 和 PatchTST 的原始 QS 分别为 19.3555 和 20.9001。 | TimeXer 和 XGBoost 复用冻结参数，滚动 LEAR 重新拟合。Linear、MLP、DDNN-JSU 和 GateTS 缺失分区选优配置，单列固定默认值。2021 年使用后续选定的超参数只能作为回溯。 |
| 13 | 20 组原始区间齐全。原来未居中的重采样比例不能直接作为零假设下的 p 值。 | 能匹配原 2,000 次抽样结果的对照才做居中双侧检验。Holm 保留 20 个比较的分母，无法核验的比较仅在排序时置于末尾，不报告其显著性。 |
| 15 | 331.8 分钟是原评估总耗时。 | 单独测量每地区 120 个分位模型的重估耗时及单起点推理延迟，记录硬件。计时包括预先构造特征后的建模和推理，分开报告校准开销。共享服务器负载会影响计时。 |
| 19 | 冻结的零时预测和真实电价足够。 | 重建 731 个完整日的调度。按各策略分别选最差 37 日，逐次重新选取尾部。检查统一剔除一天能否重现旧表，不能据此推定原作者的缺失日期。 |
| 20 | 澳洲三区无法独立检验跨市场表现。 | 五市场实价训练同一单变量 DLinear。另用公开 LEAR 和 DNN 点预测单独复核校准。市场之间不汇总不同货币金额。 |

## 复现说明

脚本在 [scripts/ae_revision](../../../scripts/ae_revision) 中。运行时从 Git 导出源文件，目录中没有用户凭据。每组运行的源码指纹记录在输出 JSON 或队列日志中。澳洲数据和预测包的清单 SHA-256 分别为 `881382c474e02aec7f50e309d83bb7775e4afc580038bf5f1b78f46daed80a0c` 和 `7abacac6d4201b69efc335f3b55c341d11a240c80d0079fa5bfb91ea643bbb25`。队列检查 15 个输入文件与 25 个模型包文件。大文件及逐日交易明细保留在服务器，Git 仅记录程序、指纹和统计汇总。

运行目录中 `repo` 为源码，`verified/data` 存放经校验的澳洲输入，`verified/archive` 存放逐小时预测，`archive` 包含清单、评估记录和冻结配置，`markets` 存放按 NP、PJM、DE、FR、BE 命名的 [epftoolbox 文件](https://github.com/jeslago/epftoolbox/tree/47d6e0629f65ebd19d3c12cb5689dbad0c2ea078/forecasts)。启动文件为 `server_queue.py`，参数分别为 `frozen`、`neural`、`lear` 和 `trees`。固定默认配置用 `defaults2021.py`，XGBoost 用 `neural.py --models xgboost --folds 2021 --arms global`。重放请使用独立输出目录，逐项比对日志和指纹。

五市场主对照见 [DLinear 汇总](dlinear/summary.csv)、[差值与逐项区间](dlinear/paired.csv)和[输入与训练记录](dlinear/summary.json)。仅使用实价，按日推进，使用三个种子。作为补充，[点预测校准](markets/markets.csv)取前 364 天同小时预测残差的经验分位数，逐日滚动生成下一天的五个分位预测。使用后 364 天打分，详见[复现参数](markets/markets.json)。两个试验都用未来标签扰动检查因果顺序。覆盖率更接近目标不等于 QS 必然降低。两个实验均未验证其他市场的完整融合系统。

## 可核实的结果与限制

- **02** 最终记录中的 18 次按每个预测起点和提前期的最大分位数计算。早期记录中的 26 次缺少逐点明细，暂不归因于负价。塔斯马尼亚州最低点预测为 −61,386 AUD/MWh，因此把所有预测截断至 [−1,000, 16,600] 只衡量双侧截断的综合影响。
- **10** [审计记录](calibration/calibration_audit.json)和[旧表核对](calibration/calibration_table_D_check.csv)覆盖 63 个地区、种子和预测方法组合。旧表 140 项在原精度下均相符。新版附录 D 列出[七种预测和五种规则](calibration/calibration_summary.csv)，保留[315 条分地区与种子结果](calibration/calibration_runs.csv)及[七日、十四日分块的逐项区间](calibration/calibration_paired.csv)。以滚动树为例，LS-ACI 减 Sym-ACI 的 QS 为 −0.07464 AUD/MWh。七日分块区间为 [−0.17729, 0.01942]，十四日为 [−0.18609, 0.02637]。七种预测在两种分块下的逐项区间都包含零。主测试的 78.4% 使用历史误差初始化，冷启动的 78.3% 属于另一项比较。Git 中四份校准 CSV 统一为 LF 换行，已逐字段核对与服务器输出相同。
- **11** [TimeXer](timexer/summary_7aac56c358ad.json)沿用按地区选定的配置，2021 年三区等权 QS 为 24.05 AUD/MWh。[固定默认参数](defaults/summary_ddnn_jsu_linear_mlp.json)下 Linear、MLP 和 DDNN-JSU 分别为 19.59、23.56 和 22.87。固定配置实验未经分地区筛选，均以种子 2026 和每区 8,737 个起点计算。所有新评分都来自回溯性对照。原始未完成的 defaults/summary.json 保留在服务器，完整的三模型汇总以文件名为准。
- **13** [重采样结果](pairs/audit_pairs.json)中 7 组与存档的原 2,000 次重采样结果相符。再次使用 20,000 次居中重采样并保留 20 组校正范围后，5 组通过 5% 阈值。模型 25 对 24、28 对 25 均未通过。其余 13 组缺少原始基线预测。缺项列在 JSON 的 `method_checks`，需要静态 LightGBM、DLinear、PatchTST、TimeXer 原始及校准预测和滚动 LEAR 预测。未来如恢复原件，先核对区域评分与样本时间，再重新计算。
- **15** [首轮计时](trees/NSW1_timing.json)和[配置](trees/run.json)仅代表共享服务器上新南威尔士州的 2022 年下半年首轮。LightGBM 4.6.0 使用 16 个 CPU 线程，120 个模型的重估耗时 255.3 秒。预热 5 次后计时 100 次，单起点推理中位数为 7.54 毫秒，加上校准为 7.93 毫秒，后者第 95 百分位数为 9.41 毫秒。未含特征提取和超参数选择。
- **19** [汇总结果](storage/storage_summary.csv)、[收益差与区间](storage/storage_paired.csv)、[删日检验](storage/storage_730_check.csv)和[独立复核](storage/storage_check.json)取代缺少逐日证据的旧表。独立核对 94,299 条日现金流，逐小时价格由原始 CSV 核实，前向与后向最优值吻合。完全预知价格时年化净收益为 1,866.7 千澳元。任意删去一个共同日期后的范围为 1,767.3 至 1,869.0 千澳元，无法还原旧值 1,270.9。不能单独归因于多算一天，也无法确认旧实现为何不同。风险系数为 0.25 时，只有 PatchTST 融合相对校准树的收益增量逐项区间完全高于零。三个尾部均值差的区间均包含零。
- **20** 价格单变量的 DLinear 共 5 个市场、2 种输入方案、3 个种子，30 次拟合。校准后，局部缩放与压缩相对全局标准化的 QS 差值在北欧、法国和比利时为负，在 PJM 和德国为正。后两者区间含零。没有测试预调度锚定在国外的效果。

## GateTS 故障定位与复现

修复分支为 `research/ae-v2-gatets-20261216`，起点为 `1335401eaf4aed4b2f07197cb8f01683f6b97a93`。原版运行目录 `repo` 继续供其他模型使用。修订后的独立源码目录为 `repo_gate`。Git 导出目录没有 .git，因此原始运行记录中的 checkout 字段为空。下列提交、摘要内逐文件 SHA-256 和训练记录中的 source_fingerprint 共同标识实验。

1. 在 server93 的 RTX 4090、PyTorch 2.1.2+cu121 上用 `0e65780` [重放 NSW1](gate_trace/nsw.json)。第 5,975 次更新前，输入、预测和损失（0.0222855）均有限。首层自注意力的输出梯度有限，输入端反传出现 3,456 个非有限值。五组参数的梯度受影响。原训练器直到下一批前向传播才报告损失非有限。
2. 在修订后代码中临时恢复旧注意力路径，用提交 `fe912e0` [独立重放算子](gate_trace/kernel.json)，再次定位到第 31 轮第 95 批。固定查询、键、值和输出端梯度，四者均有限。默认路径 `ScaledDotProductEfficientAttentionBackward0` 的查询、键、值梯度分别有 12、864、864 个非有限元素。数学实现的三项均为零。该对照定位到此环境下的计算路径，不能据此断定所有版本均有同一问题。
3. `0b64770` 在 Adam 更新前检查梯度范数，`fd82648` 只为 GateTS 的 CUDA 主干启用数学注意力实现。保留原始上游源码、模型结构、批量 256、种子 2026、学习率 0.001、早停规则和原数据。未跳过批次，未用零替换非有限值。不同后端可能采用不同的 dropout 掩码。server93 的训练器和 GateTS 测试共 21 项通过。
4. 三区均从头拟合。主进程用 `defaults2021.py --models gatets_adapter` 汇总，`f7baeda` 的 `gate_worker.py` 预先拟合 QLD1 和 TAS1，文件 SHA-256 为 `0c908f06895651380e915debf462c00e78782668a56f32f93de4147728b0bf18`。主进程逐项验证配置、代码指纹和预测校验值，已完成地区无需重复训练。为减轻内存整理阻塞，仅对新进程关闭透明大页并使用有可用内存的处理器节点。

[GateTS 的 2021 年回测](gatefix/summary_gatets_adapter.json)在 23:53 完成。NSW1、QLD1、TAS1 分别训练 27、25、45 轮，QS 为 16.23590、31.87535、9.66048 AUD/MWh，等权平均为 19.25724。三区训练源码指纹一致，均为 `7027ed7d31848f298847a483f8c880098930efbb04ece651d7cd99c4ace481e7`。原测试期结果保持不变。

用 [check_2021.py](../../../scripts/ae_revision/check_2021.py) 在 server93 核验五种模型共 15 份预测的哈希、时间范围、价格一致性、分位数顺序、各地区评分及均值。核验脚本 SHA-256 为 `0dd2a752407be1199185f0fa27147418f428a97ae95fbc2f41ba16e0a608d01d`。TimeXer 和三种旧默认参数对照的 69、70 个文件逐项匹配 `1335401`。两次诊断各 71 个文件和修复后拟合 70 个文件分别匹配 `0e65780`、`fe912e0` 和 `f7baeda`。以下命令从 `repo_gate` 运行，只读结果。

```sh
python scripts/ae_revision/check_2021.py ../out/timexer/summary_7aac56c358ad.json ../out/defaults/summary_ddnn_jsu_linear_mlp.json ../out/gatefix/summary_gatets_adapter.json
```

## 后台计算

截至 2026 年 12 月 16 日 23:54（北京时间），server93 的 `logs` 存放运行记录，`out` 存放输出。校准重放已完成 63/63。三种网络的消融共完成 26/108 项，其中 DLinear 10、PatchTST 8、DualTimesField 8。新南威尔士州的树模型在首轮计时之外完成了 13/19 个任务，另两地尚无完整评分。XGBoost 完成 1/3 个地区，滚动 LEAR 已保存 4/183 个周度结果（含预热），日志多次出现 Lasso 未收敛警告。保留原协议与后台进程，未建自动跟进任务。未将未完成的地区或周次作为三区结果写入稿件，未重启原始一次性测试。

| 问题 | 服务器输出子目录 | 完成后核验 |
| --- | --- | --- |
| 08 | `out/dlinear/2021`、`out/patchtst`、`out/full` 及相应 2022H2 结果 | 各模型两折、三区、六个对照。分折报告，外层无仿射归一化与完整可学习 RevIN 有别。DLinear 目录根部的 summary.json 是五市场实验，澳洲汇总名为 summary_*.json。 |
| 09、15 | `out/trees` 及 `out/trees_other` | 队列参数 trees 对应 NSW1，trees_other 对应 QLD1、TAS1。合并时对三区等权，不能对两个组均值直接平均。 |
| 11 | `out/timexer`、`out/xgb`、`out/lear`、`out/defaults`、`out/gatefix` | 只有全部区域结束才报告各模型的汇总。初次 LEAR 子进程无法反序列化周度拟合函数，提交 e93e2c9 修复入口后继续运行，恢复记录为 logs/lear_resume.queue。 |
| 10 | `out/calibration` | 已全部核对。新表按 35 个组合展示均值，原表标准差按总体分母复核。 |
