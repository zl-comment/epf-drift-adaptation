# Applied Energy v4 中文稿

以 v3 提交 `2e98d31df427227aeae045f1abfa96ddac287763` 为基础修订，并在首轮 v4 提交 `705b5c3` 上依据新增原文继续完善。仅更新中文叙述与内容安排，v3 保持不变。

- `main_zh.pdf` 是按批注修订后的阅读稿，`main_zh.tex` 是编译入口。
- `main_zh_批注原稿.pdf` 保留本轮修改前的全部 PDF 批注，供对照。
- `Applied_Energy_v4_zh.zip` 包含 LaTeX 源文件、参考文献、图表及结果绘图代码和输入汇总，可独立解压编译。
- `WRITING_GUIDE.md` 是本轮写作指导；与 `/Volumes/AI_WORKSPACE/paper指导/paper写作指导.md` 内容一致。
- `REVISION.md` 说明 v3 审阅结果、v4 调整及证据边界；与外置硬盘根目录的对应文件一致。
- `SOURCES.md` 和 `SOURCE_MANIFEST.json` 提供原文下载清单、链接及校验值。10份原文PDF保存于 `/Volumes/AI_WORKSPACE/paper指导/原文/`，不含于论文源码包。
- 作者、单位、资助和确认项沿用待填状态。

编译需要 XeLaTeX 与 latexmk。运行 `latexmk -xelatex -halt-on-error -interaction=nonstopmode main_zh.tex`。

重绘核心结果图时运行 `python3 figures/generate_results.py`。图像及调度表直接读取 `figures/data` 的冻结汇总，不重新运行实验。
