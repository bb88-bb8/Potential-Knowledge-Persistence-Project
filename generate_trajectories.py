import argparse
import pandas as pd
import networkx as nx
import os

from main_functions import (
    compute_ALL_KP,
    compute_kp_features,
    compute_splc_dp,
    trace_all_main_paths,
    trace_splc_main_paths,
    ensure_weakly_connected_subgraph,
    build_graph_from_dataset
)




def generate_trajectories(dataset_name):
    G_largest = build_graph_from_dataset(dataset_name)
    attr_df = compute_kp_features(G_largest, dataset_name)
    attr_df['Node'] = attr_df['Node'].astype(str)

    out_dir = f"./Result/{dataset_name}/trajectories"
    
    # 1. SPLC Trajectory
    splc_output = os.path.join(out_dir, "G_largest_splc_output.csv")
    splc_df = compute_splc_dp(G_largest, output_csv=splc_output)
    
    # SPLC threshold differs by dataset
    splc_ratio = 0.0035 if dataset_name == "TDMA" else 0.002
    splc_traj = os.path.join(out_dir, f"SPLC_trajectory_{str(splc_ratio).replace('.', '')}.csv")
    trace_splc_main_paths(G_largest, splc_df, splc_ratio, output_csv=splc_traj)

    # 2. KP Trajectory
    node_attr = attr_df.set_index('Node')[['GKP', 'LKP', 'lvl']].to_dict('index')
    nx.set_node_attributes(G_largest, node_attr)
    gp_threshold_kp = 0.3
    lp_threshold_kp = 0.8
    hpp_df_kp = attr_df[(attr_df['GKP'] >= gp_threshold_kp) | (attr_df['LKP'] >= lp_threshold_kp)]
    hpp_list_kp = hpp_df_kp['Node'].astype(str).tolist()
    main_path_nodes_kp, _ = trace_all_main_paths(G_largest, hpp_list_kp)
    final_nodes_kp = ensure_weakly_connected_subgraph(G_largest, main_path_nodes_kp)
    kp_traj = os.path.join(out_dir, "KP_trajectory_38.csv")
    pd.DataFrame({'Node': list(final_nodes_kp)}).to_csv(kp_traj, index=False)
    print(f"[{dataset_name}] KP trajectory saved to {kp_traj}")

    # 3. PKP Trajectory
    node_attr_pkp = attr_df.set_index('Node')[['GPKP', 'LPKP', 'lvl']].to_dict('index')
    nx.set_node_attributes(G_largest, node_attr_pkp)
    gp_threshold_pkp = 0.3
    lp_threshold_pkp = 0.75 if dataset_name == "TDMA" else 0.8
    hpp_df_pkp = attr_df[(attr_df['GPKP'] > gp_threshold_pkp) | (attr_df['LPKP'] > lp_threshold_pkp)]
    hpp_list_pkp = hpp_df_pkp['Node'].astype(str).tolist()
    main_path_nodes_pkp, _ = trace_all_main_paths(G_largest, hpp_list_pkp)
    final_nodes_pkp = ensure_weakly_connected_subgraph(G_largest, main_path_nodes_pkp)
    pkp_traj = os.path.join(out_dir, f"PKP_trajectory_{str(lp_threshold_pkp).replace('.', '')}.csv")
    pd.DataFrame({'Node': list(final_nodes_pkp)}).to_csv(pkp_traj, index=False)
    print(f"[{dataset_name}] PKP trajectory saved to {pkp_traj}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate KP, PKP, and SPLC trajectories.")
    parser.add_argument("--dataset", type=str, required=True, choices=["TDMA", "PubMed"], help="Dataset to process (TDMA or PubMed)")
    args = parser.parse_args()
    generate_trajectories(args.dataset)
