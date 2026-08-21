"""
Plot Spearman Rank Correlation
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_spearman():
    csv_path = "./Result/metrics/spearman_gap_period_avg.csv"
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}. Skipping plot.")
        return

    df = pd.read_csv(csv_path)

    period_order = ["Early", "Middle", "Late"]
    methods = ["KP", "PKP"]

    # Method colors & markers
    method_colors = {"KP": "#1f77b4", "PKP": "#ff7f0e"}
    method_marker = {"KP": "o", "PKP": "^"}
    period_linestyle = {"Early": "-", "Middle": "-.", "Late": ":"}

    # ---------- Spearman ----------
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(8,5))
    fig.patch.set_facecolor("white")

    for method in methods:
        for period in period_order:
            sub = df[(df["Method"] == method) & (df["period"] == period)].sort_values("gap")
            if sub.empty:
                continue
            plt.plot(sub["gap"], sub["mean_spearman"],
                label=f"{method}-{period}",
                color=method_colors[method],
                linewidth=2.5,
                linestyle=period_linestyle[period],
                marker=method_marker[method],
                markersize=6)

    plt.xlabel("Gap (years)", fontsize=14)
    plt.ylabel("Spearman Rank Correlation (ρ)", fontsize=14)
    plt.ylim(0.5, 1.0)
    plt.yticks(np.arange(0.5, 1.01, 0.05))
    plt.xlim(1, df["gap"].max())
    plt.grid(alpha=0.3)

    handles, labels = plt.gca().get_legend_handles_labels()
    # Safely sort legend
    try:
        order = [labels.index(f"{m}-{p}") for m in methods for p in period_order if f"{m}-{p}" in labels]
        plt.legend([handles[i] for i in order],
                   [labels[i] for i in order],
                   title="Method–Period",
                   fontsize=11,
                   ncol=2, frameon=True, facecolor="white")
    except Exception as e:
        plt.legend(title="Method-Period")

    plt.tight_layout()
    os.makedirs("./Fig", exist_ok=True)
    plt.savefig("./Fig/fig_lab2_spearman_gap_by_method_period.png", dpi=600)
    print("Saved Spearman plot to ./Fig/fig_lab2_spearman_gap_by_method_period.png")

if __name__ == "__main__":
    plot_spearman()

