import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os

from main_functions import build_graph_from_dataset

def load_node_set(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Trajectory file not found: {csv_path}. Run generate_trajectories.py first.")
    df = pd.read_csv(csv_path)
    return set(df['Node'].astype(str))

def compute_average_metric(node_set, metric_dict):
    values = [metric_dict[n] for n in node_set if n in metric_dict]
    return sum(values) / len(values) if values else 0

def load_centrality_dict(csv_path, col_name):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Centrality file not found: {csv_path}. Run generate_centralities.py first.")
    df = pd.read_csv(csv_path)
    return dict(zip(df['Node'].astype(str), df[col_name]))

# ---------- Label formats for plots ----------
def format_int(v): return f"{int(round(v))}"
def format_fixed4(v): return f"{v:.4f}"
def sci_fmt_math(v, decimals=4):
    if v == 0: return r"$0$"
    exp = int(np.floor(np.log10(abs(v))))
    mant = v / (10 ** exp)
    return rf"${mant:.{decimals}f}\times10^{{{exp}}}$"

def draw_bar(ax, x, methods, values, colors, subtitle, ylabel, label_formatter, use_sci_axis=False):
    bars = ax.bar(x, values, color=colors, width=0.65)
    ax.set_xticks(x, methods)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.35)

    labels = [label_formatter(v) for v in values]
    ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 1.15)

    if use_sci_axis:
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

    ax.set_title(subtitle, fontsize=12, pad=6)

def evaluate_metrics(dataset_name):
    # 1. Load Data
    G_largest = build_graph_from_dataset(dataset_name)
    traj_dir = f"./Result/{dataset_name}/trajectories"
    cent_dir = f"./Result/{dataset_name}/centralities"
    fig_dir = f"./Fig/{dataset_name}"
    os.makedirs(fig_dir, exist_ok=True)

    splc_ratio = 0.0035 if dataset_name == "TDMA" else 0.002
    lp_threshold_pkp = 0.75 if dataset_name == "TDMA" else 0.8
    
    kp_nodes = load_node_set(os.path.join(traj_dir, "KP_trajectory_38.csv"))
    pkp_nodes = load_node_set(os.path.join(traj_dir, f"PKP_trajectory_{str(lp_threshold_pkp).replace('.', '')}.csv"))
    splc_nodes = load_node_set(os.path.join(traj_dir, f"SPLC_trajectory_{str(splc_ratio).replace('.', '')}.csv"))

    # Print basic counts
    print(f"[{dataset_name}] KP strategy node count: {len(kp_nodes)}")
    print(f"[{dataset_name}] PKP strategy node count: {len(pkp_nodes)}")
    print(f"[{dataset_name}] SPLC strategy node count: {len(splc_nodes)}")
    
    from main_functions import compute_kp_features
    
    # Compute KP Features to find HPP seeds
    print(f"[{dataset_name}] Computing KP Features to determine number of seeds...")
    attr_df = compute_kp_features(G_largest, dataset_name)
    gp_threshold_kp, lp_threshold_kp = 0.3, 0.8
    hpp_df_kp = attr_df[(attr_df['GKP'] >= gp_threshold_kp) | (attr_df['LKP'] >= lp_threshold_kp)]
    num_seeds_kp = len(hpp_df_kp)
    
    gp_threshold_pkp = 0.3
    # Use the same lp_threshold_pkp defined earlier (0.75 for TDMA, 0.8 for PubMed)
    hpp_df_pkp = attr_df[(attr_df['GPKP'] > gp_threshold_pkp) | (attr_df['LPKP'] > lp_threshold_pkp)]
    num_seeds_pkp = len(hpp_df_pkp)
    
    # For SPLC seeds
    splc_df = pd.read_csv(f"./Result/{dataset_name}/trajectories/G_largest_splc_output.csv")
    top_k = int(len(splc_df) * splc_ratio)
    splc_df_sorted = splc_df.sort_values(by="SPLC", ascending=False)
    top_edges_set = set([tuple(e) for e in splc_df_sorted.head(top_k)[["Source", "Target"]].values.tolist()])
    start_nodes = set([u for u,v in top_edges_set] + [v for u,v in top_edges_set])
    num_seeds_splc = len(start_nodes)
    
    print(f"[{dataset_name}] Number of seeds -> KP: {num_seeds_kp}, PKP: {num_seeds_pkp}, SPLC: {num_seeds_splc}")

    # 2. Compute Cited Frequency (Out-degree)
    def compute_out_degree(node_set):
        degrees = [G_largest.out_degree(node) for node in node_set if node in G_largest]
        return sum(degrees) / len(degrees) if degrees else 0

    avg_cited_kp = compute_out_degree(kp_nodes)
    avg_cited_pkp = compute_out_degree(pkp_nodes)
    avg_cited_splc = compute_out_degree(splc_nodes)
    print(f"[{dataset_name}] Average Cited Freq -> KP: {avg_cited_kp:.4f}, PKP: {avg_cited_pkp:.4f}, SPLC: {avg_cited_splc:.4f}")

    # 3. Compute Knowledge Persistence
    kp_dict = load_centrality_dict(os.path.join(traj_dir, "ALL_KP_result.csv"), "KP_nor")
    avg_kp_kp = compute_average_metric(kp_nodes, kp_dict)
    avg_kp_pkp = compute_average_metric(pkp_nodes, kp_dict)
    avg_kp_splc = compute_average_metric(splc_nodes, kp_dict)
    print(f"[{dataset_name}] Average KP -> KP: {avg_kp_kp:.4f}, PKP: {avg_kp_pkp:.4f}, SPLC: {avg_kp_splc:.4f}")

    # 4. Compute Potential Knowledge Persistence
    pkp_dict = load_centrality_dict(os.path.join(traj_dir, "ALL_KP_result.csv"), "PKP_nor")
    avg_pkp_kp = compute_average_metric(kp_nodes, pkp_dict)
    avg_pkp_pkp = compute_average_metric(pkp_nodes, pkp_dict)
    avg_pkp_splc = compute_average_metric(splc_nodes, pkp_dict)
    print(f"[{dataset_name}] Average PKP -> KP: {avg_pkp_kp:.4f}, PKP: {avg_pkp_pkp:.4f}, SPLC: {avg_pkp_splc:.4f}")

    # 5. Centralities
    btw_dict = load_centrality_dict(os.path.join(cent_dir, "betweenness_centrality.csv"), "Betweenness")
    avg_btw_kp = compute_average_metric(kp_nodes, btw_dict)
    avg_btw_pkp = compute_average_metric(pkp_nodes, btw_dict)
    avg_btw_splc = compute_average_metric(splc_nodes, btw_dict)
    print(f"[{dataset_name}] Average Betweenness -> KP: {avg_btw_kp:.8f}, PKP: {avg_btw_pkp:.8f}, SPLC: {avg_btw_splc:.8f}")

    close_dict = load_centrality_dict(os.path.join(cent_dir, "closeness_centrality.csv"), "Closeness")
    avg_close_kp = compute_average_metric(kp_nodes, close_dict)
    avg_close_pkp = compute_average_metric(pkp_nodes, close_dict)
    avg_close_splc = compute_average_metric(splc_nodes, close_dict)
    print(f"[{dataset_name}] Average Closeness -> KP: {avg_close_kp:.6f}, PKP: {avg_close_pkp:.6f}, SPLC: {avg_close_splc:.6f}")

    eig_dict = load_centrality_dict(os.path.join(cent_dir, "eigenvector_centrality.csv"), "Eigenvector")
    avg_eig_kp = compute_average_metric(kp_nodes, eig_dict)
    avg_eig_pkp = compute_average_metric(pkp_nodes, eig_dict)
    avg_eig_splc = compute_average_metric(splc_nodes, eig_dict)
    print(f"[{dataset_name}] Average Eigenvector -> KP: {avg_eig_kp:.8f}, PKP: {avg_eig_pkp:.8f}, SPLC: {avg_eig_splc:.8f}")

    out_deg_dict = load_centrality_dict(os.path.join(cent_dir, "out_degree_centrality.csv"), "OutDegree")
    avg_outdeg_kp = compute_average_metric(kp_nodes, out_deg_dict)
    avg_outdeg_pkp = compute_average_metric(pkp_nodes, out_deg_dict)
    avg_outdeg_splc = compute_average_metric(splc_nodes, out_deg_dict)
    print(f"[{dataset_name}] Average Out-Degree Cen -> KP: {avg_outdeg_kp:.8f}, PKP: {avg_outdeg_pkp:.8f}, SPLC: {avg_outdeg_splc:.8f}")

    in_deg_dict = load_centrality_dict(os.path.join(cent_dir, "in_degree_centrality.csv"), "InDegree")
    avg_indeg_kp = compute_average_metric(kp_nodes, in_deg_dict)
    avg_indeg_pkp = compute_average_metric(pkp_nodes, in_deg_dict)
    avg_indeg_splc = compute_average_metric(splc_nodes, in_deg_dict)
    print(f"[{dataset_name}] Average In-Degree Cen -> KP: {avg_indeg_kp:.8f}, PKP: {avg_indeg_pkp:.8f}, SPLC: {avg_indeg_splc:.8f}")

    # 6. Plot 2x5 Subplot
    print(f"[{dataset_name}] Generating 2x5 subplot...")
    methods = ["KP", "PKP", "SPLC"]
    colors = ["#5DA5DA", "#FAA43A", "#60BD68"]
    x = np.arange(len(methods))

    node_counts = [len(kp_nodes), len(pkp_nodes), len(splc_nodes)]
    num_seeds = [num_seeds_kp, num_seeds_pkp, num_seeds_splc]
    cited_freq = [avg_cited_kp, avg_cited_pkp, avg_cited_splc]
    kp_avg = [avg_kp_kp, avg_kp_pkp, avg_kp_splc]
    pkp_avg = [avg_pkp_kp, avg_pkp_pkp, avg_pkp_splc]
    outdeg_avg = [avg_outdeg_kp, avg_outdeg_pkp, avg_outdeg_splc]
    indeg_avg = [avg_indeg_kp, avg_indeg_pkp, avg_indeg_splc]
    eigen_avg = [avg_eig_kp, avg_eig_pkp, avg_eig_splc]
    btw_avg = [avg_btw_kp, avg_btw_pkp, avg_btw_splc]
    close_avg = [avg_close_kp, avg_close_pkp, avg_close_splc]

    plt.style.use("default")
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 600,
        "axes.edgecolor": "#333",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(2, 5, figsize=(20, 8), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8, ax9, ax10 = axes.flatten()

    draw_bar(ax1, x, methods, node_counts, colors, "Node Count", "Count", format_int)
    draw_bar(ax2, x, methods, num_seeds, colors, "Number of Seeds", "Count", format_int)
    draw_bar(ax3, x, methods, cited_freq, colors, "Avg. Cited Frequency", "Average", format_fixed4)
    draw_bar(ax4, x, methods, kp_avg, colors, "Avg. Norm. KP", "Average", format_fixed4)
    draw_bar(ax5, x, methods, pkp_avg, colors, "Avg. Norm. PKP", "Average", format_fixed4)
    draw_bar(ax6, x, methods, outdeg_avg, colors, "Avg. Out-Degree Cen.", "Average", lambda v: sci_fmt_math(v, 4), use_sci_axis=True)
    draw_bar(ax7, x, methods, indeg_avg, colors, "Avg. In-Degree Cen.", "Average", lambda v: sci_fmt_math(v, 4), use_sci_axis=True)
    draw_bar(ax8, x, methods, eigen_avg, colors, "Avg. Eigenvector Cen.", "Average", lambda v: sci_fmt_math(v, 4), use_sci_axis=True)
    draw_bar(ax9, x, methods, btw_avg, colors, "Avg. Betweenness Cen.", "Average", lambda v: sci_fmt_math(v, 4), use_sci_axis=True)
    draw_bar(ax10, x, methods, close_avg, colors, "Avg. Closeness Cen.", "Average", lambda v: sci_fmt_math(v, 4), use_sci_axis=True)
    
    fig.suptitle(f"Performance Comparison ({dataset_name})", fontsize=16, fontweight="bold")
    
    plot_path = os.path.join(fig_dir, "2x5_metrics_subplot.png")
    plt.savefig(plot_path, dpi=600)
    print(f"[{dataset_name}] Saved subplot to {plot_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Metrics and Generate 2x2 Plot.")
    parser.add_argument("--dataset", type=str, required=True, choices=["TDMA", "PubMed"], help="Dataset to process (TDMA or PubMed)")
    args = parser.parse_args()
    evaluate_metrics(args.dataset)
