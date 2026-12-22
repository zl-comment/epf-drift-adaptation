"""Render supplementary tables from summaries, without taking new model decisions."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"paper/applied_energy_v4/tables"
DOC = ROOT/"docs/research/ae_v4"
NET = {"dlinear":"DLinear","full":"DualTimesField","patchtst":"PatchTST"}


def read(name):
    folder=DOC/name
    v=json.loads((folder/"values.json").read_text())
    with (folder/"paired.csv").open() as f:
        p={(x["days"],x["model"],x.get("reference",""),x["metric"]):
           tuple(float(x[k]) for k in ("estimate","low95","high95")) for x in csv.DictReader(f)}
    return v,p


def table(name,title,cols,rows,note):
    head=r"\begin{table}[!htbp]\centering\small\setlength{\tabcolsep}{2pt}"
    fmt="l"+"r"*(len(cols)-1)
    lines=[head,r"\caption{"+title+r"}\label{tab:"+name+"}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+fmt+r"@{}}\toprule",
           " & ".join(cols)+r" \\",r"\midrule"]
    for row in rows:
        if isinstance(row,str):
            lines.append(row)
        else:
            if len(row)!=len(cols):
                raise ValueError((name,row))
            lines.append(" & ".join(row)+r" \\")
    lines.extend([r"\bottomrule\end{tabular*}",r"\par\smallskip\raggedright\footnotesize "+note,
                  r"\end{table}",""])
    (OUT/(name+".tex")).write_text("\n".join(lines))


def ci(tup,k=2):
    d,l,h=tup
    return f"${d:+.{k}f}$",f"$[{l:.{k}f},{h:.{k}f}]$"


def money():
    v,p=read("economics")
    rows=[]
    for key,label in {"aemo":"预调度价格","adjusted_median":"误差修正（中位数）",
                      "adjusted":"误差修正（区间）","raw":"未校准滚动树",
                      "tree":"校准滚动树",**NET}.items():
        a=v["base__"+key]
        rows.append([label]+[f"{a[k]:.2f}" for k in ("peak_sales","other_sales","purchases","wear","annual","loss_pct")])
    table("cash","不同价格信息下的储能套利现金流与亏损日占比",
          ["价格来源","高电价售电","其余售电","购电支出","折旧","净收益",r"亏损日（\%）"],rows,
          r"金额均为年化值（万澳元）。按实际电价是否达到 300 AUD/MWh 拆分售电收入。网络名称代表校准后的融合方案。预调度价格直接用于买卖，其余除标注中位数者外均采用 $\lambda=0.25$。各项独立舍入。")
    rows=[]
    for g,label in {"base":"基准","10MWh":"10 MWh","40MWh":"40 MWh","eff88":"效率 0.88",
                    "eff96":"效率 0.96","cost0":"折旧 0","cost10":"折旧 10"}.items():
        row=[label]
        for name in NET:
            row.extend(ci(p["7",g+"__"+name,g+"__tree","annual"]))
        rows.append(row)
    cols=["参数"]+[label for name in NET.values() for label in (name,r"95\% 区间")]
    table("sensitivity",r"改变电池参数后，各融合方案相对校准滚动树的年化净收益差（万澳元）",cols,rows,
          r"保持 $\lambda=0.25$ 和 10 MW 功率不变，每次仅改变一项。容量变化时，初末能量均为额定容量的 50\%，运行范围为 10\% 至 90\%。效率为充、放电各自的效率。折旧按每兆瓦时放电量计，单位为澳元。七天分块的逐项区间未作多重校正。")


if __name__ == "__main__":
    money()
