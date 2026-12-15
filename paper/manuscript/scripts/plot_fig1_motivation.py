"""Generate publication-grade Figure 1 (Motivation: Regime Rank Reversal & Accuracy-Coverage Bullseye).

All numbers are verbatim from:
- logs/forecasting/fair_baselines_test_20261203/README.md
- docs/research/drift_adaptation_test_result_20261205.md
- docs/research/drift_adaptation_routes123_dev_summary_20261205.md

Usage:
    python paper/manuscript/scripts/plot_fig1_motivation.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # =========================================================================
    # Panel (a): Cross-Regime Rank Reversal Slopegraph (2022H2 vs 2023-2024)
    # =========================================================================
    models_a = [
        ("Unified (R1+R3)+LS-ACI", 27.72, 23.11, "ours"),
        ("TimeXer", 34.16, 29.30, "neural_drop"),
        ("PatchTST", 34.38, 28.27, "neural_drop"),
        ("Rolling-LEAR+CP", 34.38, 30.05, "rolling_explode"),
        ("Linear", 36.24, 26.29, "muted"),
        ("DLinear", 36.57, 26.11, "muted"),
        ("LightGBM", 38.59, 24.01, "tree_rise"),
        ("XGBoost", 39.51, 25.31, "tree_rise"),
        ("GateTS", 40.83, 27.12, "muted"),
        ("MLP", 40.96, 28.92, "muted"),
        ("DDNN-JSU", 42.33, 31.74, "muted"),
    ]

    order_22 = sorted(range(len(models_a)), key=lambda i: (models_a[i][1], i))
    order_24 = sorted(range(len(models_a)), key=lambda i: (models_a[i][2], i))
    rank_22 = {idx: r + 1 for r, idx in enumerate(order_22)}
    rank_24 = {idx: r + 1 for r, idx in enumerate(order_24)}

    style_map = {
        "ours": dict(color="#0B7A3E", lw=2.8, ls="-", zorder=6, alpha=1.0),
        "tree_rise": dict(color="#C62828", lw=2.1, ls="-", zorder=5, alpha=0.95),
        "neural_drop": dict(color="#1565C0", lw=2.1, ls="-", zorder=5, alpha=0.95),
        "rolling_explode": dict(color="#E65100", lw=2.1, ls="--", zorder=5, alpha=0.95),
        "muted": dict(color="#9E9E9E", lw=1.0, ls="-", zorder=2, alpha=0.55),
    }

    x0, x1 = 0.0, 1.0
    for i, (name, q22, q24, grp) in enumerate(models_a):
        r22, r24 = rank_22[i], rank_24[i]
        st = style_map[grp]
        ax1.plot([x0, x1], [r22, r24], **st)
        ax1.scatter([x0, x1], [r22, r24], color=st["color"], s=34 if grp != "muted" else 18, zorder=st["zorder"] + 1)

        fw = "bold" if grp != "muted" else "normal"
        col = st["color"] if grp != "muted" else "#616161"
        ax1.text(x0 - 0.04, r22, f"{name} ({q22:.2f})", ha="right", va="center", fontsize=8.0, fontweight=fw, color=col)
        ax1.text(x1 + 0.04, r24, f"({q24:.2f}) {name}", ha="left", va="center", fontsize=8.0, fontweight=fw, color=col)

    ax1.annotate(
        "26 spikes > $16.6k\nRMSE = 2,309.8",
        xy=(0.76, rank_22[3] + 0.76 * (rank_24[3] - rank_22[3])),
        xytext=(0.45, 9.8),
        fontsize=7.6,
        color="#BF360C",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF3E0", ec="#E65100", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#E65100", lw=0.9),
        zorder=7,
    )

    ax1.set_xlim(-0.88, 1.88)
    ax1.set_ylim(len(models_a) + 0.6, 0.4)
    ax1.set_xticks([x0, x1])
    ax1.set_xticklabels(["2022H2 Crisis Fold\n(QS Rank)", "2023–2024 Blind Test\n(QS Rank)"], fontweight="bold")
    ax1.set_yticks([])
    ax1.spines["left"].set_visible(False)
    ax1.spines["bottom"].set_visible(False)
    ax1.set_title("(a) Cross-Regime Rank Reversal & Rolling Tail Explosion", pad=10, fontweight="bold")

    # =========================================================================
    # Panel (b): 2023-2024 Test QS vs 80% Coverage (Orthogonal Trajectory)
    # =========================================================================
    ax2.axvline(80.0, color="#2E7D32", ls="--", lw=1.3, alpha=0.85, zorder=1)
    ax2.axvspan(78.5, 81.5, color="#E8F5E9", alpha=0.6, zorder=0)
    ax2.text(79.6, 31.8, "Under-covered", ha="right", va="top", fontsize=7.8, color="#8E24AA", style="italic")
    ax2.text(80.4, 31.8, "Over-covered", ha="left", va="top", fontsize=7.8, color="#00695C", style="italic")

    static_pts = [
        ("Static LGBM", 72.4, 24.01),
        ("Static XGB", 73.0, 25.31),
        ("Static DLinear", 78.2, 26.11),
        ("Static PatchTST", 75.5, 28.27),
        ("Static TimeXer", 74.0, 29.30),
        ("Static MLP", 69.7, 28.92),
        ("DualField (GlobalZ)", 73.6, 27.14),
    ]
    for name, cov, qs in static_pts:
        ax2.scatter(cov, qs, c="#757575", s=40, marker="o", alpha=0.8, zorder=3)
        dx, dy = (-0.5, 0.25) if name != "Static LGBM" else (-0.4, -0.45)
        ha = "right" if dx < 0 else "left"
        ax2.text(cov + dx, qs + dy, name, fontsize=7.4, color="#424242", ha=ha, va="center")

    key_pts = [
        ("R1 only: RollLGBM", 69.3, 23.02, "#D84315", "s", (0.5, -0.35), "left"),
        ("R1+R2: RollLGBM+LS-ACI", 78.4, 23.01, "#EF6C00", "D", (-0.5, -0.35), "right"),
        ("R3 only: DualField+R3", 84.8, 26.11, "#1565C0", "^", (-0.3, 0.45), "center"),
        ("R3+R2: DualField+R3+LS-ACI", 82.0, 25.46, "#1E88E5", "v", (0.4, -0.35), "left"),
        ("Unified (R1+R3)+LS-ACI", 80.7, 23.11, "#0B7A3E", "*", (0.6, 0.25), "left"),
    ]
    for name, cov, qs, col, mk, (dx, dy), ha in key_pts:
        sz = 150 if mk == "*" else 68
        ax2.scatter(cov, qs, c=col, s=sz, marker=mk, edgecolors="white", linewidths=0.7, zorder=5)
        ax2.text(cov + dx, qs + dy, name, fontsize=7.8, fontweight="bold", color=col, ha=ha, va="center")

    ax2.annotate("", xy=(78.1, 23.01), xytext=(69.8, 23.02), arrowprops=dict(arrowstyle="->", color="#EF6C00", lw=1.4))
    ax2.annotate("", xy=(82.2, 25.55), xytext=(84.6, 26.05), arrowprops=dict(arrowstyle="->", color="#1E88E5", lw=1.4))

    ax2.set_xlim(66.5, 86.8)
    ax2.set_ylim(22.2, 32.3)
    ax2.set_xlabel("2023–2024 Test 80% Coverage (%)  [Nominal = 80%]", fontweight="bold")
    ax2.set_ylabel("2023–2024 Test Macro QS  (Lower is Better)", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.set_title("(b) Bidirectional Calibration & Orthogonal Convergence", pad=10, fontweight="bold")

    plt.tight_layout(w_pad=2.0)
    pdf_path = out_dir / "fig1_motivation.pdf"
    png_path = out_dir / "fig1_motivation.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
