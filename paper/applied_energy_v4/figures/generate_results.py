"""Render the two main result figures and monetary tables from archived summaries.

Run with Python 3 and Matplotlib from any directory. No fitting or new experiment
is performed. The adjacent data files are copies or extracts of
  paper/applied_energy_v2/analysis/coverage_check.json (macro metrics), and
  docs/research/ae_v2_server93/storage/storage_{summary,paired}.csv.
All figures show region/seed means. Paired uncertainty remains in the tables.
Annual amounts are converted from thousand AUD to ten thousand AUD by / 10.
"""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MODELS = (25, 27, 28, 29)
LABELS = {25: "滚动树", 27: "融合 (DLinear)",
          28: "融合 (DualTimesField)", 29: "融合 (PatchTST)"}
COLORS = {25: "#45586A", 27: "#007F73", 28: "#6C65A8", 29: "#BF6526"}


def read_csv(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A3AAB1")
    ax.tick_params(color="#A3AAB1", labelsize=8)
    ax.grid(axis="both", color="#E8EBEF", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(HERE / name, bbox_inches="tight", pad_inches=0.06,
                metadata={"Creator": "Matplotlib", "CreationDate": None})
    plt.close(fig)


def render_figures(predictions, storage):
    available = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ("Noto Sans CJK SC", "Source Han Sans SC", "Hei",
                         "STHeiti", "Songti SC", "SimHei") if f in available]
    if not fonts:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC.")
    plt.rcParams.update({"font.family": fonts + ["DejaVu Sans"],
                         "font.size": 9, "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "axes.titlesize": 10,
                         "axes.labelsize": 9})

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), sharey=True)
    offsets = {25: (7, 7), 27: (7, -13), 28: (-8, -15), 29: (-8, 8)}
    for ax, metric, title, xlabel in zip(
            axes, ("mae", "high_width80"),
            ("(a) 中位数误差与高电价覆盖", "(b) 高电价区间宽度与覆盖"),
            ("全时段 MAE（AUD/MWh，越小越好）",
             "高电价区间宽度（AUD/MWh）")):
        style_axes(ax)
        for model in MODELS:
            row = predictions[model]
            ax.scatter(float(row[metric]), float(row["high_coverage_pct"]),
                       s=40, marker="D" if model == 25 else "o",
                       color=COLORS[model], edgecolor="white", linewidth=0.6,
                       zorder=3)
            xy = offsets[model] if metric == "mae" else {
                25: (-7, 7), 27: (7, 7), 28: (7, -14), 29: (7, -15)}[model]
            label = "滚动树" if model == 25 else LABELS[model][4:-1]
            ax.annotate(label, (float(row[metric]), float(row["high_coverage_pct"])),
                        xytext=xy, textcoords="offset points",
                        ha="left" if xy[0] > 0 else "right",
                        fontsize=8, color=COLORS[model])
        ax.set_title(title, loc="left", pad=10)
        ax.set_xlabel(xlabel)
        ax.set_ylim(47, 60)
        ax.set_yticks([48, 51, 54, 57, 60])
    axes[0].set_xlim(34.40, 35.38)
    axes[0].set_xticks([34.5, 34.75, 35.0, 35.25])
    axes[0].set_ylabel("高电价 80% 区间覆盖率（%）")
    axes[1].set_xlim(420, 630)
    axes[1].set_xticks([450, 500, 550, 600])
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.19, top=0.85, wspace=0.20)
    save(fig, "Figure_2_zh.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True)
    for ax, metric, title, xlabel in zip(
            axes, ("annual_kAUD", "loss_days_pct"),
            ("(a) 年化净收益", "(b) 亏损日占比"),
            ("万澳元", "%")):
        style_axes(ax)
        ax.grid(axis="y", visible=False)
        for y, model in enumerate(MODELS):
            values = [float(storage[f"{model}@{rule}"][metric]) /
                      (10 if metric == "annual_kAUD" else 1)
                      for rule in ("0", "0.25")]
            ax.plot(values, [y, y], color=COLORS[model], linewidth=1.5)
            for value, marker, offset in zip(values, ("o", "s"), (9, -14)):
                ax.scatter(value, y, s=33, marker=marker, zorder=3,
                           facecolor="white" if marker == "o" else COLORS[model],
                           edgecolor=COLORS[model], linewidth=1.3)
                ax.annotate(f"{value:.2f}", (value, y),
                            xytext=(0, offset), textcoords="offset points",
                            ha="center", fontsize=8, color=COLORS[model])
        ax.set_title(title, loc="left", pad=9)
        ax.set_xlabel(xlabel)
        ax.set_yticks(range(4), [LABELS[i] for i in MODELS])
        ax.set_ylim(3.55, -0.55)
    axes[0].set_xlim(125.3, 133.5)
    axes[0].set_xticks([126, 128, 130, 132])
    axes[1].set_xlim(4.6, 9.0)
    axes[1].set_xticks([5, 6, 7, 8, 9])
    handles = [Line2D([], [], marker="o", linestyle="none", color="#45586A",
                      markerfacecolor="white", label="中位数调度（λ = 0）"),
               Line2D([], [], marker="s", linestyle="none", color="#45586A",
                      label="区间调度（λ = 0.25）")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.59, 1.03), fontsize=9)
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.15, top=0.77, wspace=0.17)
    save(fig, "Figure_3_zh.pdf")


def write_tables(storage):
    pairs = {(r["candidate"], r["reference"]): r
             for r in read_csv("storage_paired.csv")
             if r["metric"] == "annual_kAUD" and r["block_days"] == "7"}
    path = HERE.parent / "tables" / "dispatch.tex"
    text = path.read_text()
    lines = text.splitlines()
    for model in MODELS:
        cells = [LABELS[model]]
        for rule in ("0", "0.25"):
            cells.append(f'{float(storage[f"{model}@{rule}"]["annual_kAUD"])/10:.2f}')
            if model == 25:
                cells += ["--", "--"]
            else:
                p = pairs[f"{model}@{rule}", f"25@{rule}"]
                cells += [f'${float(p["estimate"])/10:+.2f}$',
                          f'$[{float(p["low95"])/10:.2f},{float(p["high95"])/10:.2f}]$']
        index = next(i for i, line in enumerate(lines) if line.startswith(LABELS[model]+" &"))
        lines[index] = " & ".join(cells) + r" \\"
    text = "\n".join(lines).replace("单位为千澳元。", "单位为万澳元，保留两位小数。")
    path.write_text(text+"\n")

    path = HERE.parent / "tables" / "battery.tex"
    lines = path.read_text().splitlines()
    model = None
    for index, line in enumerate(lines):
        if " & " not in line:
            continue
        cells = [c.strip() for c in line.removesuffix(r" \\").split("&")]
        if len(cells) != 8 or cells[0] == "编号":
            continue
        if cells[1] == "完全预知电价":
            row = storage["oracle"]
        else:
            if cells[0]:
                model = int(cells[0])
            row = storage[f"{model}@{cells[3]}"]
        cells[4:] = [f'{float(row["annual_kAUD"])/10:.2f}',
                     f'{float(row["capture_pct"]):.1f}'+r"\%",
                     f'${float(row["tail_AUD"]):+,.1f}$'.replace(",", "{,}"),
                     f'{float(row["loss_days_pct"]):.2f}'+r"\%"]
        lines[index] = " & ".join(cells)+r" \\"
    text = "\n".join(lines).replace("年化净收益以千澳元计。", "年化净收益以万澳元计。")
    note = r"\par\smallskip\raggedright 年化净收益和亏损日占比保留两位小数，尾部均值保留一位小数。正文与表内差值均按未舍入值计算，可能与已舍入数值相减的结果略有差异。"
    if note not in text:
        text = text.replace(r"\end{minipage}", note+"\n"+r"\end{minipage}")
    path.write_text(text+"\n")


if __name__ == "__main__":
    predictions = {int(r["scenario_id"]): r for r in read_csv("prediction_summary.csv")}
    storage = {r["scenario"]: r for r in read_csv("storage_summary.csv")}
    render_figures(predictions, storage)
    write_tables(storage)
