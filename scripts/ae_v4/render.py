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



def tails():
    v,p=read("frozen")
    rows=[]
    for n,label in {"tree":"滚动树",**NET}.items():
        allv,prior=(v[n+"__"+g] for g in ("all","prior"))
        rows.append([label,f"{allv['p90']:.3f}",f"{allv['p95']:.3f}"]+
                    [f"{prior[k]:.2f}" for k in ("c80","low","high","w80","qs")])
    table("tails","全时段上尾分位数损失与预调度高电价组的区间表现",
          ["预测方法","全样本 $L_{0.90}$","全样本 $L_{0.95}$","$C_{80}$","低于下限","高于上限","$W_{80}$","QS"],rows,
          r"前两项损失按全样本计算。其余各列只计发布预测时有完整预调度价格且该价格不低于 300 AUD/MWh 的时段。覆盖率与越界率以百分数表示，其余指标以 AUD/MWh 计。滚动树和三种融合均已校准。")
    rows=[]
    for group,metric,label in [("all","p90","全样本 $L_{0.90}$"),("all","p95","全样本 $L_{0.95}$"),
                               ("actual","w80","实际高电价 $W_{80}$"),("prior","w80","预调度高电价 $W_{80}$"),
                               ("prior","c80","预调度高电价 $C_{80}$")]:
        row=[label]
        for name in NET:
            k=3 if metric.startswith("p") else 1 if metric=="w80" else 2
            diff,span=ci(p["7",name+"__"+group,"tree__"+group,metric],k)
            row.append(diff+" "+span)
        rows.append(row)
    table("tailci","融合方案相对校准滚动树的差值与七天分块逐项区间",
          ["指标",*NET.values()],rows,
          r"覆盖率差以百分点计，损失和区间宽度差以 AUD/MWh 计。每次按同一组日历块重抽样，对两个分组分别重新计算各地区分母。区间为逐项 95\% 置信区间，未纳入原 12 项校正。")
    rows=[]
    for n,label in NET.items():
        for key,method in (("first","先校准各分支"),("sym","融合后共同缩放"),("50","融合后分端缩放")):
            a=v[n+"_"+key+"__all"]
            rows.append([label if key=="first" else "",method,f"{a['qs']:.3f}"]+
                        [f"{a[k]:.2f}" for k in ("c80","low","high","gap80","w80")])
        rows.append(r"\midrule")
    table("order","校准顺序与两端越界率的差异",
          ["网络","校准方法","QS","$C_{80}$","低于下限","高于上限","绝对差","$W_{80}$"],rows[:-1],
          r"采用同一组未校准预测，自空记录起算。先校准各分支指先分别实施 LS-ACI 后等权融合。后两行分别对融合分位数实施 Sym-ACI 或 LS-ACI。覆盖率与越界率以百分数表示，绝对差为地区及种子等权平均后的两端越界率之差的绝对值（百分点）。QS 与宽度以 AUD/MWh 计。")
    folder=OUT.parent/"figures/data"
    with (DOC/"frozen/lead.csv").open() as stream:
        data=list(csv.DictReader(stream))
    with (folder/"horizon.csv").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["h","tree",*NET])
        for h in range(1,25):
            writer.writerow([h]+[next(x["c80"] for x in data if x["model"]==m and int(x["lead"])==h)
                                  for m in ("tree",*NET)])
    with (folder/"weights.csv").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["weight",*[n+i for n in NET for i in ("qs","cov")]])
        for w in (0,25,50,65,75,85,100):
            row=[w/100]
            for n in NET:
                key=n+"_"+str(w) if w<100 else "cold"
                row.extend([v[key+"__all"]["qs"],v[key+"__actual"]["c80"]])
            writer.writerow(row)


if __name__ == "__main__":
    money()
    tails()
