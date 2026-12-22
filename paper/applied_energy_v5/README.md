# Applied Energy 中文 V5

[阅读稿](main_zh.pdf) · [引言](zh/introduction.tex) · [相关工作](zh/related.tex) · [参考文献](references.bib) · [独立源码包](Applied_Energy_v5_zh.zip)

本版题为《基于有界市场参照的电价分位数预测及其储能调度价值》。按本轮写作范围，只含标题、两节中文正文和所引文献，未加入摘要、其他章节或附录。期刊模板沿用 elsarticle 的 3p、11pt、单栏格式。两节稿隐藏了空作者栏的部分留白和空摘要上方的横线。

## 本地编译

解压源码包进入含 main_zh.tex 的目录。需要安装 XeLaTeX、BibTeX、latexmk、elsarticle、ctex、Fandol、newtx 和 etoolbox。

```sh
latexmk -xelatex -interaction=nonstopmode -halt-on-error main_zh.tex
```

[实验比较和核验说明](../../docs/research/ae_v5/README.md)与稿件分开存放，编译时无需实验数据。
