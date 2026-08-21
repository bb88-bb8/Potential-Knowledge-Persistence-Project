import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_eigenvector_gap():
    csv_path = "./Result/metrics/top10_centrality_gap_avg.csv"
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}. Make sure it is copied from Lab2 results.")
        return

    # Read the summarized data
    df = pd.read_csv(csv_path)

    # Filter for the needed conditions
    plot_df = df[
        (df["Period"] == "Middle+Late") &
        (df["Top%"] == 0.1)             # Top-10%
    ]

    if plot_df.empty:
        print("No matching data found for 'Middle+Late' and 'Top-10%'.")
        return

    # Metric to plot
    metric = "avg_mean_eigen"
    
    # Sort by gap
    plot_df = plot_df.sort_values("Gap")

    # Set up plot
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(10,6))
    fig.patch.set_facecolor("white")

    gap_vals = sorted(plot_df["Gap"].unique())
    x = np.arange(len(gap_vals))
    width = 0.35

    kp_vals  = plot_df[plot_df["Method"]=="KP"][metric].values
    pkp_vals = plot_df[plot_df["Method"]=="PKP"][metric].values

    # It's possible some gaps are missing for a method, ensure aligned arrays
    kp_aligned = []
    pkp_aligned = []
    for gap in gap_vals:
        k_val = plot_df[(plot_df["Method"]=="KP") & (plot_df["Gap"]==gap)][metric]
        p_val = plot_df[(plot_df["Method"]=="PKP") & (plot_df["Gap"]==gap)][metric]
        kp_aligned.append(k_val.values[0] if not k_val.empty else 0)
        pkp_aligned.append(p_val.values[0] if not p_val.empty else 0)

    bars1 = ax.bar(x - width/2, kp_aligned,  width, label="KP",  color="#1f77b4")
    bars2 = ax.bar(x + width/2, pkp_aligned, width, label="PKP", color="#ff7f0e")

    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(
                    bar.get_x() + bar.get_width()/2,
                    height + 0.00003,
                    f"{height:.6f}",
                    ha="center", va="bottom", fontsize=8
                )

    add_labels(bars1)
    add_labels(bars2)

    ax.set_xlabel("Gap (years)", fontsize=14)
    ax.set_ylabel("Average Eigenvector Centrality", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(gap_vals)

    ax.set_ylim(0, 0.028)
    ax.set_yticks(np.arange(0, 0.026, 0.005))
    ax.grid(axis="y", alpha=0.3)

    ax.legend(title="Method", fontsize=11, frameon=True, facecolor="white")

    plt.tight_layout()
    os.makedirs("./Fig", exist_ok=True)
    plt.savefig("./Fig/eigenvector_gap_middlelate_top10.png", dpi=600)
    print("Saved plot to ./Fig/eigenvector_gap_middlelate_top10.png")
    
if __name__ == "__main__":
    plot_eigenvector_gap()
