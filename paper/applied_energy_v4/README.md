# Applied Energy 中文 v4

当前稿件《面向储能调度的市场锚定与双路径自适应电价概率预测》在中文 v4 存档 `f10572d` 上修订。v3 和已有批注稿保持原样。2023–2024 年主测试预测与模型选择规则沿用原存档。

## 阅读与编译

- `main_zh.pdf` 是当前阅读稿。`main_zh.tex` 是编译入口。
- `Applied_Energy_v4_zh.zip` 含可独立编译的 LaTeX 源文件、文献、图表和主要结果图的绘图代码与汇总输入。解压后在包含入口文件的目录编译。
- `authors.tex` 中的作者、单位、通讯信息、资助及确认项由作者填写。批注 PDF 保留在本地，不进入源码包。
- `REVISION.md` 记录 v3 到早期 v4 的编辑过程，其中的题目、页数和未决问题对应当时的稿件。`WRITING_GUIDE.md`、`SOURCES.md` 和 `SOURCE_MANIFEST.json` 是写作参考与历史来源清单。

使用含 XeLaTeX、BibTeX、elsarticle、Fandol 中文字体、newtx 和 PGFPlots 的 TeX 发行版。

```sh
latexmk -xelatex -halt-on-error -interaction=nonstopmode main_zh.tex
```

## 结果与复核

正文第 5.2 节分别按实际和预调度电价确定高电价时段。第 5.3 节依次检验局部价格变换、分位树更新和误差反馈。第 5.4 节比较不同预测与调度规则的收益和风险。第 5.5 节区分澳大利亚的完整方法跨期检验与其他五个市场的局部变换检验。

主测试使用三个种子和 2022 年下半年累积的校准误差。新拟合的表征与树模型交叉对照采用单个种子，从空误差记录开始。2025 年第一季度在同一批地区按原配置进行跨期检验，收益按日均值报告。各组结果的初始化条件不同。

- 重绘正文图 2、图 3 可运行 `python3 figures/generate_results.py`，需要 Matplotlib 和中文字体。图 1、附录中的权重和提前期图由 LaTeX 直接绘制。
- [本轮验证说明](../../docs/research/ae_v4/README.md)与[计算程序](../../scripts/ae_v4/)在仓库内另存。仓库根目录运行 `python3 scripts/ae_v4/render.py` 可由归档汇总生成本轮新增表格及绘图用 CSV。
- 源码包可在没有训练数据或模型权重的情况下生成论文。复现实验所需的逐次预测和早期市场数据受访问权限限制。
