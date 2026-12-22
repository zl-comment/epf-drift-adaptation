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
          r"采用同一组未校准预测，从空误差记录开始校准。先校准各分支指先分别实施 LS-ACI 后等权融合。后两行分别对融合分位数实施 Sym-ACI 或 LS-ACI。覆盖率与越界率以百分数表示，绝对差为地区及种子等权平均后的两端越界率之差的绝对值（百分点）。QS 与宽度以 AUD/MWh 计。")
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



def factors():
    v,p=read("fitted")
    def row(k):
        a,h,c=[v[k+"__"+g] for g in ("all","actual","cash")]
        return [f"{a['qs']:.2f}",f"{a['mae']:.2f}",f"{h['c80']:.2f}",f"{h['w80']:.1f}",f"{c['annual']:.2f}"]
    rows=[]
    for key,tree in (("fixed","固定树"),("roll","滚动树")):
        rows.append([tree,"单独使用","--",*row(key)])
        for n,label in NET.items():
            for arm,method in [("global","全局"),("both","完整")]:
                rows.append(["",label if arm=="global" else "",method,*row(n+"_"+arm+"_"+key)])
        rows.append(r"\midrule")
    table("crossed","2023--2024 年分位树更新方式与网络价格表征的交叉对照",
          ["树模型","网络","表征","QS","MAE","高电价 $C_{80}$","高电价 $W_{80}$","净收益"],rows[:-1],
          r"各组均从空误差记录开始校准。含网络的方案先将网络与对应分位树等权融合，再实施 LS-ACI。全局指训练期全局标准化，完整指市场锚定的局部残差表征。实际高电价组覆盖率以百分数表示，QS、MAE 与宽度以 AUD/MWh 计。净收益为 $\lambda=0.25$ 时的年化值（万澳元）。三地等权，随机种子为 2026。文中差值均由未舍入值计算。")
    rows=[]
    for n,label in NET.items():
        for key,method in (("global","全局标准化"),("plain","仅局部缩放"),("anchor","缩放与参照"),
                           ("compress","缩放与压缩"),("both","完整表征")):
            pre=n+"_"+key
            rows.append([label if key=="global" else "",method,f"{v[pre+'_net__all']['qs']:.2f}",
                         *row(pre+"_roll")])
        rows.append(r"\midrule")
    table("factors","2023--2024 年局部价格变换对网络及其与滚动分位树融合结果的影响",
          ["网络","变换","网络 QS","融合 QS","MAE","高电价 $C_{80}$","高电价 $W_{80}$","净收益"],rows[:-1],
          r"网络 QS 取未经校准的单网络预测，其余指标均取等权融合后从空误差记录开始校准的预测。各组沿用同一网络的超参数。量纲与\tabref{crossed} 一致。改变参照系数时保留预调度输入。压缩同时涉及电价和指定的连续协变量。")
    rows=[]
    for n,label in NET.items():
        for j,(a,b,effect) in enumerate((("both_roll","compress_roll","加入参照"),
                                       ("both_roll","global_roll","完整减全局"),
                                       ("both_roll","both_fixed","滚动树减固定树"),
                                       ("both_roll",None,"交互差值"))):
            x=n+"_"+a+"__"
            y=n+"_"+b+"__" if b else None
            rowx=[label if not j else "",effect]
            for g,m in [("all","qs"),("actual","c80"),("cash","annual")]:
                d,h=ci(p["7",x+g,y+g if y else "interaction",m], 3 if m=="qs" else 2)
                rowx.append(d+" "+h)
            rows.append(rowx)
        rows.append(r"\midrule")
    table("interaction","交叉对照中预测与收益的配对差值",["网络","比较","总体 QS","高电价覆盖率","净收益"],rows[:-1],
          r"每种网络的前两行固定滚动树。加入参照指在局部缩放和压缩的基础上增加预调度参照项，完整减全局指完整表征减全局标准化。第三行固定完整表征。交互差值为完整表征下滚动树相对固定树的差值减去全局标准化下的相应差值。各项为估计值及七天分块逐项 95\% 区间。三列单位依次为 AUD/MWh、百分点和万澳元。")


def period():
    v,p=read("q1")
    rows=[]
    for n,label in {"tree":"校准滚动树",**NET}.items():
        a=v[n]
        rows.append([label]+[f"{a[k]:.2f}" for k in ("qs","mae","p90","p95","coverage","high_cov","high_width","daily")])
    table("periodcheck",r"2025 年第一季度的跨期检验。三种融合均沿用原树权重 0.50。",
          ["预测方法","QS","MAE","$L_{0.90}$","$L_{0.95}$","$C_{80}$","高电价 $C_{80}$","高电价 $W_{80}$","日均净收益"],
          rows,r"每区 2,137 个预测起点，使用种子 2026。覆盖率以百分数表示，收益以澳元计，其余指标以 AUD/MWh 计。网络名称代表相应融合。储能结果基于 90 个零时起点，$\lambda=0.25$，电池为 10 MW / 20 MWh。")


if __name__ == "__main__":
    money()
    tails()
    period()
    factors()
