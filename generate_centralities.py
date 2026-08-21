import argparse
import pandas as pd
import networkx as nx
import os

from main_functions import build_graph_from_dataset

def generate_centralities(dataset_name):
    G_largest = build_graph_from_dataset(dataset_name)

    out_dir = f"./Result/{dataset_name}/centralities"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Betweenness Centrality
    print(f"[{dataset_name}] Calculating Betweenness Centrality...")
    btw_dict = nx.betweenness_centrality(G_largest, normalized=True)
    btw_df = pd.DataFrame.from_dict(btw_dict, orient='index', columns=['Betweenness'])
    btw_df.index.name = 'Node'
    btw_df.reset_index(inplace=True)
    btw_path = os.path.join(out_dir, "betweenness_centrality.csv")
    btw_df.to_csv(btw_path, index=False)
    print(f"[{dataset_name}] Betweenness centrality saved to {btw_path}")

    # 2. Closeness Centrality
    print(f"[{dataset_name}] Calculating Closeness Centrality...")
    closeness_dict = nx.closeness_centrality(G_largest)
    closeness_df = pd.DataFrame.from_dict(closeness_dict, orient='index', columns=['Closeness'])
    closeness_df.index.name = 'Node'
    closeness_df.reset_index(inplace=True)
    closeness_path = os.path.join(out_dir, "closeness_centrality.csv")
    closeness_df.to_csv(closeness_path, index=False)
    print(f"[{dataset_name}] Closeness centrality saved to {closeness_path}")

    # 3. Eigenvector Centrality
    print(f"[{dataset_name}] Calculating Eigenvector Centrality...")
    eig_dict = nx.eigenvector_centrality(G_largest.to_undirected(), max_iter=1000, tol=1e-06)
    eig_df = pd.DataFrame.from_dict(eig_dict, orient='index', columns=['Eigenvector'])
    eig_df.index.name = 'Node'
    eig_df.reset_index(inplace=True)
    eig_path = os.path.join(out_dir, "eigenvector_centrality.csv")
    eig_df.to_csv(eig_path, index=False)
    print(f"[{dataset_name}] Eigenvector centrality saved to {eig_path}")
    # 4. Out-Degree Centrality
    print(f"[{dataset_name}] Calculating Out-Degree Centrality...")
    out_degree_dict = nx.out_degree_centrality(G_largest)
    out_degree_df = pd.DataFrame.from_dict(out_degree_dict, orient='index', columns=['OutDegree'])
    out_degree_df.index.name = 'Node'
    out_degree_df.reset_index(inplace=True)
    out_degree_path = os.path.join(out_dir, "out_degree_centrality.csv")
    out_degree_df.to_csv(out_degree_path, index=False)
    print(f"[{dataset_name}] Out-Degree centrality saved to {out_degree_path}")

    # 5. In-Degree Centrality
    print(f"[{dataset_name}] Calculating In-Degree Centrality...")
    in_degree_dict = nx.in_degree_centrality(G_largest)
    in_degree_df = pd.DataFrame.from_dict(in_degree_dict, orient='index', columns=['InDegree'])
    in_degree_df.index.name = 'Node'
    in_degree_df.reset_index(inplace=True)
    in_degree_path = os.path.join(out_dir, "in_degree_centrality.csv")
    in_degree_df.to_csv(in_degree_path, index=False)
    print(f"[{dataset_name}] In-Degree centrality saved to {in_degree_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Centralities (Betweenness, Closeness, Eigenvector).")
    parser.add_argument("--dataset", type=str, required=True, choices=["TDMA", "PubMed"], help="Dataset to process (TDMA or PubMed)")
    args = parser.parse_args()
    generate_centralities(args.dataset)
