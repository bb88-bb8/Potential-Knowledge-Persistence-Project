import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
import networkx as nx

from main_functions import (
    build_graph_from_dataset,
    compute_kp_features,
    trace_all_main_paths,
    ensure_weakly_connected_subgraph
)

def compute_average_metric(node_set, metric_dict):
    values = [metric_dict[n] for n in node_set if n in metric_dict]
    return sum(values) / len(values) if values else 0

def sci_fmt_math(v, decimals=4):
    if v == 0: return r"$0$"
    exp = int(np.floor(np.log10(abs(v))))
    mant = v / (10 ** exp)
    return rf"${mant:.{decimals}f}\times10^{{{exp}}}$"

def generate_sensitivity_data(dataset_name):
    lp_threshold = 0.75 if dataset_name == "TDMA" else 0.8
    csv_path = f"./Result/metrics/{dataset_name}_gp_sensitivity_v2_lp{str(lp_threshold).replace('.','')}.csv"
    if os.path.exists(csv_path):
        print(f"[{dataset_name}] Found existing sensitivity data: {csv_path}")
        return pd.read_csv(csv_path)
    
    print(f"[{dataset_name}] Generating GP sensitivity data (this may take a minute)...")
    G_largest = build_graph_from_dataset(dataset_name)
    attr_df = compute_kp_features(G_largest, dataset_name)
    attr_df['Node'] = attr_df['Node'].astype(str)
    
    node_attr = attr_df.set_index('Node')[['GKP', 'LKP', 'GPKP', 'LPKP', 'lvl']].to_dict('index')
    nx.set_node_attributes(G_largest, node_attr)

    cent_dir = f"./Result/{dataset_name}/centralities"

    def load_cent(name):
        path = os.path.join(cent_dir, name)
        df = pd.read_csv(path)
        col = df.columns[-1]
        return dict(zip(df['Node'].astype(str), df[col]))

    kp_nor_dict = dict(zip(attr_df['Node'].astype(str), attr_df['KP_nor']))
    pkp_nor_dict = dict(zip(attr_df['Node'].astype(str), attr_df['PKP_nor']))
    
    btw_dict = load_cent("betweenness_centrality.csv")
    close_dict = load_cent("closeness_centrality.csv")
    eig_dict = load_cent("eigenvector_centrality.csv")
    outdeg_dict = load_cent("out_degree_centrality.csv")
    indeg_dict = load_cent("in_degree_centrality.csv")

    gp_values = np.arange(0.1, 1.0, 0.1)

    records = []

    for gp in gp_values:
        gp = round(gp, 1)
        print(f"Processing GP = {gp}...")
        
        # --- KP ---
        hpp_df_kp = attr_df[(attr_df['GKP'] >= gp) | (attr_df['LKP'] >= lp_threshold)]
        hpp_list_kp = hpp_df_kp['Node'].astype(str).tolist()
        main_path_nodes_kp, _ = trace_all_main_paths(G_largest, hpp_list_kp)
        final_nodes_kp = ensure_weakly_connected_subgraph(G_largest, main_path_nodes_kp)
        kp_nodes = set(final_nodes_kp)
        
        # --- PKP ---
        hpp_df_pkp = attr_df[(attr_df['GPKP'] >= gp) | (attr_df['LPKP'] >= lp_threshold)]
        hpp_list_pkp = hpp_df_pkp['Node'].astype(str).tolist()
        main_path_nodes_pkp, _ = trace_all_main_paths(G_largest, hpp_list_pkp)
        final_nodes_pkp = ensure_weakly_connected_subgraph(G_largest, main_path_nodes_pkp)
        pkp_nodes = set(final_nodes_pkp)

        def eval_nodes(nodes, method, seed_count):
            cited = [G_largest.out_degree(n) for n in nodes if n in G_largest]
            avg_cited = sum(cited)/len(cited) if cited else 0
            records.append({
                "GP": gp,
                "Method": method,
                "SeedCount": seed_count,
                "NodeCount": len(nodes),
                "CitedFreq": avg_cited,
                "KP_nor": compute_average_metric(nodes, kp_nor_dict),
                "PKP_nor": compute_average_metric(nodes, pkp_nor_dict),
                "OutDegree": compute_average_metric(nodes, outdeg_dict),
                "InDegree": compute_average_metric(nodes, indeg_dict),
                "Eigenvector": compute_average_metric(nodes, eig_dict),
                "Betweenness": compute_average_metric(nodes, btw_dict),
                "Closeness": compute_average_metric(nodes, close_dict),
            })
            
        eval_nodes(kp_nodes, "KP", len(hpp_df_kp))
        eval_nodes(pkp_nodes, "PKP", len(hpp_df_pkp))
        
    df = pd.DataFrame(records)
    os.makedirs("./Result/metrics", exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df

def plot_sensitivity(dataset_name):
    df = generate_sensitivity_data(dataset_name)
    
    # Filter GP to be between 0.2 and 0.8
    df = df[(df['GP'] >= 0.19) & (df['GP'] <= 0.81)]
    gp_vals = df['GP'].unique()
    
    methods = ["KP", "PKP"]
    
    metrics = [
        ("Eigenvector", "Eigenvector Centrality"),
        ("SeedCount", "Number of Seeds"),
        ("NodeCount", "Node Count"),
        ("CitedFreq", "Average Citation Frequency"),
        ("PKP_nor", "Average Normalized PKP"),
    ]
    
    method_styles = {
        "KP": {"linestyle": "-", "color": "black"},
        "PKP": {"linestyle": "--", "color": "dimgray"}
    }
    
    metric_markers = {
        "Eigenvector": "^",
        "SeedCount": "o",
        "NodeCount": "s",
        "CitedFreq": "D",
        "PKP_nor": "v"
    }
    
    plt.style.use("default")
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 600,
        "axes.edgecolor": "#333",
        "axes.linewidth": 0.8,
    })

    out_dir = f"./Fig/{dataset_name}/gp_sensitivity"
    os.makedirs(out_dir, exist_ok=True)

    for metric_col, y_label in metrics:
        fig, ax = plt.subplots(figsize=(5, 5))
        fig.patch.set_facecolor("white")
        
        for method in methods:
            sub = df[df["Method"] == method].sort_values("GP")
            ax.plot(sub["GP"], sub[metric_col], 
                    label=method,
                    color=method_styles[method]["color"],
                    linestyle=method_styles[method]["linestyle"],
                    marker=metric_markers[metric_col],
                    linewidth=2.5, markersize=8)
                    
        ax.set_xlabel("Global Persistence Threshold", fontsize=18)
        ax.set_ylabel(y_label, fontsize=18)
        ax.grid(axis='y', linestyle='--', alpha=0.35)
        ax.set_xticks(gp_vals)
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.legend(loc='best', fontsize=14, frameon=True)

        if metric_col == "Eigenvector":
            ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
            ax.yaxis.get_offset_text().set_fontsize(14)

        plt.tight_layout()
        
        # Save as EPS and PNG
        eps_path = os.path.join(out_dir, f"{metric_col}.eps")
        png_path = os.path.join(out_dir, f"{metric_col}.png")
        plt.savefig(eps_path, format='eps', bbox_inches="tight")
        plt.savefig(png_path, format='png', bbox_inches="tight", dpi=600)
        plt.close(fig)

    print(f"[{dataset_name}] Saved independent GP sensitivity charts (EPS & PNG) to {out_dir}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot GP Sensitivity Analysis.")
    parser.add_argument("--dataset", type=str, required=True, choices=["TDMA", "PubMed"], help="Dataset to process (TDMA or PubMed)")
    args = parser.parse_args()
    plot_sensitivity(args.dataset)
