# V5 实验复核

这批工作从 `87849055cd108f7f077b8e4cd348940c84cad02e` 开始，使用 `research/ae-v5-mechanisms-20261222`。工作计划、[跨市场设计](nyiso.md)和[汇总核验](verified.json)与稿件分开。所有对照均为回溯分析，不重复开启原来的终评流程。

## 复算方法

服务器采用权限 700 的独立目录，子目录 repo、logs、out、nyiso 分别存放代码、运行信息、计算产物和纽约公开输入。只导出 Git 中的 scripts、src、configs 和 forecasting。Mac 外置硬盘的 GEMINI/server93 目录保存运行副本。不要向 GitHub 上传预测数组、原始数据、凭据、环境或模型权重。

在 server93 的独立目录中准备 [原澳洲输入](../ae_v2_server93/README.md) 和 [V4 对齐缓存](../ae_v4/README.md)。需要三个区域的原始对齐窗口及 JSON、既有 fits 和 economics 文件。沿用 Python 3.11、PyTorch 2.1.2+cu121、LightGBM 4.6.0。首次复算在空输出目录进行。在 repo 目录运行以下命令，令 AE_COMMIT 为该导出对应的完整 Git 提交号。各实验的实际提交与文件摘要见单项 source.json。公开数据可先在有网络的机器上取得，再同步到服务器同名目录。

```sh
export AE_INPUT=/root/ae_v2_20261216_0313d20
export V4=/root/ae_v4_20261222_33fcfa4
export PYTHON=/root/miniconda3/envs/gcbd3/bin/python
export AE_COMMIT="$(git rev-parse HEAD)"  # 无 .git 的导出目录用导出时的提交号
python3 scripts/ae_v5/nyiso_download.py ../nyiso
bash scripts/ae_v5/run.sh selfcheck
bash scripts/ae_v5/run.sh fit
bash scripts/ae_v5/run.sh dispatch
bash scripts/ae_v5/run.sh feedback
bash scripts/ae_v5/run.sh states
bash scripts/ae_v5/run.sh regional
bash scripts/ae_v5/run.sh anchor
bash scripts/ae_v5/run.sh nyiso
bash scripts/ae_v5/run.sh nyiso_check
```

服务器实际进行了并行调度。fit 使用四张卡，空闲卡按相同的训练代码和参数预先计算排队项。balance 只为当次运行分配任务，顺序复算不需要它。相同地区、种子、网络和设定只计一次。分析程序不修改 V4 文件或主测试配置。最后同步全部文件并在 Mac 的版本库执行以下操作。默认只校验，传入 --export 后才会导出汇总。

```sh
python3 -m scripts.ae_v5.verify ../server93/ae_v5_20261222_8784905 --export
```

## 如何读数据

- `dlinear`、`full`、`patchtst` 分别指 DLinear、DualTimesField 和 PatchTST。区域顺序为新南威尔士、昆士兰和塔斯马尼亚。区间数据列 block=0 是点估计，7、14 分别为两种日块长。low95 和 high95 是各自的百分位端点。共用同一组抽样索引，保留尾块。风险分组先在地区内取分子和分母之比，再对地区等权。若重采样时分母为空则不提供该组区间。区间未作多重校正。
- QS 为五个分位数的平均检查损失乘二。MAE 按中位数计算。两者与预测区间宽度以当地货币/MWh 计，越低的评分越好。c80、low、high 分别是 80% 区间覆盖率、低于下限和高于上限的百分数。相减后以百分点计。
- [调度](dispatch/effects.csv)的 clock=0 对应 731 天，4 对应 730 天，paired 使用相同的 730 个计划起始日。paired 的 shift 为 04 时收益差减零时收益差。plan 编号各位分别以 1、2、4 表示采用融合的中位数、上端距离和下端距离，其余取校准滚动树。0 和 7 是两端的完整计划。effect 为相对全树组合的单项和交互项，shap 为六种替换顺序的平均边际贡献。total 为 7 减 0。annual、purchases、sales、wear、peak_sales、other_sales、peak_purchases 为年化万澳元。购电成本和折旧用正费用记账。电量和时数是每日平均值。loss_pct 以百分数计。每个计划起止均为 10 MWh。04 时与零时虽然日期匹配，覆盖的成交小时也随之改变。
- [分时行为](dispatch/hours.csv)按当地小时报告平均电量和年化现金流差。[高价表现](dispatch/high.csv)只计算相应计划实际使用的预测。[地区与交易日](region/contributions.csv)以澳元/日计，各天在指定组内取平均。prior 表示零时预调度至少一小时达到 300，actual 表示至少一个实际小时达到 300。两小时可以不同。各区组内天数见 [groups.csv](region/groups.csv)。
- [分组校准](feedback/results.csv)中 1、3、24 表示分别共享全部端点反馈、分为三个连续八小时组和逐提前期更新。组别只影响同一侧同一分位的反馈汇总。相同冷启动、位置修正和超参数。prior 一项单独复核 V4 主预测的事前高价格组，使用原初始化。[提前期结果](feedback/lead.csv)中 lead=0 为各提前期平均。abs_error_pp 先分别计算每个地区、种子、提前期对 80% 的绝对偏差。cc_not_rejected_pct 为零时序列条件覆盖联合检验未拒绝率，不能视作正确覆盖的概率。
- [市场状态](states/states.csv)按训练期各区 75 分位数划分。wide 为过去 72 小时四分位距除以 1.349 超出相应阈值。shift 为最近 24 小时中位数与此前 48 小时中位数之差的绝对值超出相应阈值。反组分别为 narrow、stable。二者均在发布预测时确定。使用三个种子的单路径与融合对照统一从空历史开始，交叉拟合对照沿用 2026。interaction 是局部表征下滚动树相对固定树的评分差减全局标准化下的对应差。正值对应额外降幅减小。[errors.csv](states/errors.csv)计算同一实价减两条单独校准路径的中位数后，两组误差的皮尔逊相关及异号占比。尖峰和共同实价会抬高相关性。
- [锚定](anchor/effects.csv)使用相同种子 2026。noprice 关闭显式参照，并将局部变换后的网络预调度价格通道设为常数零。compress 只保留该输入。uncapped 在相同比例下让截断界限远大于所有偏移。bounded 使用原八倍尺度。network 为各网络的未校准结果，blend 为等权融合后共同冷启动。所有融合的树分支始终使用原市场信息。excess 仅含可用且偏移超过八倍尺度的样本，bad_price 按事后绝对偏差至少 300 划分。actual 和 prior 同样阈值仅作用于对应时段，区别于地区日分组。[收益](anchor/money.csv)使用同一电池。
- [纽约](nyiso/results.csv)按 364 个常规交付日评估。2024 年的两次夏令时变更日不作为目标。历史保留变更日实际小时序列，按当地日保留至少一个整日的信息间隔，以日历索引进行 48 小时反馈。2023 年上半年最后一天不用于早停。三个分区各训练两个 DLinear 设定与三个种子，采用相同的日前价格输入，比较显式锚定开关。树按提前期与分位水平分别训练，60 棵树、15 叶、学习率 0.05，每 42 天在 730 日窗内按原双时间尺度加权重估。当地价格和协变量是简化版本，网络和树均在当地拟合。原始日前价格只评价点误差。[补充基准](nyiso/spread.csv)在首次看到纽约结果后增加，用同一小时最近 28 个已可用常规日的实时价减日前价所得经验分位数修正日前价。
