from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = ROOT / "plots"

# Clean academic typography & palette
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180

PALETTE = {
    "DP": "#1B365D",
    "BranchAndBound": "#2B6CB0",
    "Greedy": "#718096",
    "HillClimbing": "#805AD5",
    "SA": "#DD6B20",
    "GA_Repair": "#2F855A",
    "GA_Penalty": "#C53030",
    "BPSO": "#008080",
    "Neural_Attention": "#D69E2E",
}


def plot_exp1_scale_n() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp1_scale_n.csv")
    agg = df.groupby(["n", "algorithm"], as_index=False).agg(
        elapsed_ms=("elapsed_ms", "mean"),
        gap_pct=("gap_pct", "mean"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for alg, grp in agg.groupby("algorithm"):
        grp = grp.sort_values("n")
        color = PALETTE.get(alg, "#333333")
        axes[0].plot(grp["n"], grp["elapsed_ms"], marker="o", linewidth=2, label=alg, color=color)
        axes[1].plot(grp["n"], grp["gap_pct"], marker="s", linewidth=2, label=alg, color=color)

    axes[0].set_yscale("log")
    axes[0].set_title("实验 1a：物品数量 n 变化时的运行时间（对数轴）", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("物品数量 n")
    axes[0].set_ylabel("平均耗时 (ms)")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].set_title("实验 1b：物品数量 n 变化时的相对最优间隙 (Gap%)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("物品数量 n")
    axes[1].set_ylabel("相对最优间隙 Gap (%)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp1_scale_n.png", bbox_inches="tight")
    plt.close(fig)


def plot_exp2_capacity() -> None:
    df_s = pd.read_csv(RESULTS_DIR / "exp2a_capacity_scale.csv")
    agg_s = df_s.groupby(["weight_scale", "algorithm"], as_index=False).agg(
        capacity=("capacity", "mean"),
        elapsed_ms=("elapsed_ms", "mean"),
    )

    df_r = pd.read_csv(RESULTS_DIR / "exp2b_capacity_ratio.csv")
    agg_r = df_r.groupby(["capacity_ratio", "algorithm"], as_index=False).agg(
        gap_pct=("gap_pct", "mean"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for alg, grp in agg_s.groupby("algorithm"):
        grp = grp.sort_values("capacity")
        axes[0].plot(grp["capacity"], grp["elapsed_ms"], marker="o", linewidth=2, label=alg, color=PALETTE.get(alg))
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("实验 2a：背包容量 C 数值放大对耗时的影响 (n=100)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("背包容量 C（对数轴）")
    axes[0].set_ylabel("平均耗时 (ms，对数轴)")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8, ncol=2)

    for alg, grp in agg_r.groupby("algorithm"):
        if alg in ("DP", "BranchAndBound"):
            continue
        grp = grp.sort_values("capacity_ratio")
        axes[1].plot(grp["capacity_ratio"], grp["gap_pct"], marker="s", linewidth=2, label=alg, color=PALETTE.get(alg))
    axes[1].set_title("实验 2b：容量松紧比 C/Σw 对近似算法精度的影响 (n=100)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("容量占比 C / Σw")
    axes[1].set_ylabel("相对最优间隙 Gap (%)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp2_capacity.png", bbox_inches="tight")
    plt.close(fig)


def plot_exp3_distributions() -> None:
    df = pd.read_csv(RESULTS_DIR / "exp3_distributions.csv")
    df = df[~df["algorithm"].isin(["DP", "BranchAndBound"])]
    agg = df.groupby(["dist_type", "algorithm"], as_index=False)["gap_pct"].mean()

    dist_order = ["uncorrelated", "weakly_correlated", "strongly_correlated"]
    dist_labels = ["随机不相关", "弱相关", "强相关难例 (v=w+R)"]
    algs = ["Greedy", "HillClimbing", "SA", "GA_Repair", "BPSO", "Neural_Attention"]

    x = np.arange(len(dist_order))
    width = 0.13
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for i, alg in enumerate(algs):
        vals = []
        for d in dist_order:
            sub = agg[(agg["dist_type"] == d) & (agg["algorithm"] == alg)]
            vals.append(float(sub["gap_pct"].iloc[0]) if len(sub) else 0.0)
        ax.bar(x + (i - len(algs) / 2 + 0.5) * width, vals, width, label=alg, color=PALETTE.get(alg))

    ax.set_xticks(x)
    ax.set_xticklabels(dist_labels, fontsize=10)
    ax.set_ylabel("平均相对最优间隙 Gap (%)")
    ax.set_title("实验 3：三类经典分布下的求解质量对比 (n=100)", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, ncol=3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp3_distributions.png", bbox_inches="tight")
    plt.close(fig)


def plot_exp4_mechanism() -> None:
    df_c = pd.read_csv(RESULTS_DIR / "exp4a_convergence.csv")
    df_a = pd.read_csv(RESULTS_DIR / "exp4b_ga_ablation.csv")
    df_g = pd.read_csv(RESULTS_DIR / "exp4c_neural_generalization.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # 4a: Convergence
    for alg, grp in df_c.groupby("algorithm"):
        grp = grp.sort_values("step")
        axes[0].plot(grp["step"], grp["ratio_pct"], linewidth=2, label=alg, color=PALETTE.get(alg))
    axes[0].axhline(100.0, color="#111111", linestyle="--", linewidth=1, label="DP 最优 (100%)")
    axes[0].set_title("实验 4a：迭代收敛曲线 (n=100)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("迭代步数")
    axes[0].set_ylabel("达到最优值比例 (%)")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    # 4b: GA Ablation
    abl_agg = df_a.groupby("mode", as_index=False).agg(
        gap_mean=("gap_pct", "mean"),
        gap_std=("gap_pct", "std"),
        feas=("avg_pop_feasible_rate", "mean"),
    )
    modes = ["repair", "penalty"]
    labels = ["GA 贪心修复", "GA 罚函数"]
    gaps = [float(abl_agg[abl_agg["mode"] == m]["gap_mean"].iloc[0]) for m in modes]
    stds = [float(abl_agg[abl_agg["mode"] == m]["gap_std"].iloc[0]) for m in modes]
    colors = [PALETTE["GA_Repair"], PALETTE["GA_Penalty"]]
    bars = axes[1].bar(labels, gaps, yerr=stds, capsize=5, width=0.45, color=colors)
    for bar, m in zip(bars, modes):
        feas_val = float(abl_agg[abl_agg["mode"] == m]["feas"].iloc[0]) * 100
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            f"Gap={bar.get_height():.2f}%\n种群可行率={feas_val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[1].set_title("实验 4b：GA 约束处理消融实验 (n=100)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("相对最优间隙 Gap (%)")
    axes[1].set_ylim(0, max(gaps) * 1.45 + 0.8)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)

    # 4c: Neural generalization
    agg_g = df_g.groupby(["setting", "algorithm"], as_index=False)["gap_pct"].mean()
    settings = list(df_g["setting"].drop_duplicates())
    x = np.arange(len(settings))
    w = 0.25
    for idx, alg in enumerate(["Neural_Attention", "Greedy", "GA_Repair"]):
        vals = [
            float(agg_g[(agg_g["setting"] == s) & (agg_g["algorithm"] == alg)]["gap_pct"].iloc[0])
            for s in settings
        ]
        axes[2].bar(x + (idx - 1) * w, vals, w, label=alg, color=PALETTE.get(alg))
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([s.replace(" ", "\n") for s in settings], fontsize=7.5)
    axes[2].set_title("实验 4c：神经求解器分布内与跨分布泛化对比", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("平均 Gap (%)")
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp4_mechanism_and_neural.png", bbox_inches="tight")
    plt.close(fig)


def generate_all_plots() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_exp1_scale_n()
    plot_exp2_capacity()
    plot_exp3_distributions()
    plot_exp4_mechanism()
    print("All plots saved to:", PLOTS_DIR)


if __name__ == "__main__":
    generate_all_plots()
