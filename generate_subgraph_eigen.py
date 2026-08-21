import pandas as pd
import numpy as np
import networkx as nx
import os
from tqdm import tqdm

from main_functions import (
    build_graph_from_dataset,
    get_subgraph_by_year
)

def generate_subgraph_eigen(dataset="TDMA"):
    if dataset != "TDMA":
        print("Subgraph Eigen generation currently configured for TDMA dataset.")
        return
        
    print(f"[{dataset}] Loading full graph...")
    G = build_graph_from_dataset(dataset)
    G_largest = G.subgraph(max(nx.weakly_connected_components(G), key=len)).copy()
    
    df_raw = pd.read_csv(f"../Dataset/TDMA_ALL.csv") if not os.path.exists(f"./Dataset/TDMA_ALL.csv") else pd.read_csv(f"./Dataset/TDMA_ALL.csv")
    df_raw = df_raw.dropna(subset=['DocID', 'Abs', 'PubData'])
    df_raw['DocID'] = df_raw['DocID'].astype(str)
    docid_to_year = dict(zip(df_raw['DocID'], df_raw['PubData'].astype(int)))
    
    OUT_BASE = f"./Result/{dataset}/subgraph_eigen"
    os.makedirs(OUT_BASE, exist_ok=True)
    
    EIGEN_MAX_ITER = 1000
    EIGEN_TOL = 1e-6
    
    print(f"[{dataset}] Generating subgraph eigenvectors (undirected)...")
    for year in tqdm(range(2000, 2025), desc="Per-year centrality"):
        idx = f"{year - 2000:02d}"
        
        subG = get_subgraph_by_year(G_largest, year, docid_to_year)
        if subG.number_of_nodes() == 0:
            pd.DataFrame(columns=["Node", "eigenvector"]).to_csv(
                os.path.join(OUT_BASE, f"{idx}_eigenvector.csv"), index=False
            )
            continue
            
        subG_U = subG.to_undirected()
        
        try:
            eig = nx.eigenvector_centrality(subG_U, max_iter=EIGEN_MAX_ITER, tol=EIGEN_TOL)
        except Exception:
            eig = nx.eigenvector_centrality_numpy(subG_U)
            
        pd.DataFrame(list(eig.items()), columns=["Node", "eigenvector"]).to_csv(
            os.path.join(OUT_BASE, f"{idx}_eigenvector.csv"), index=False
        )

if __name__ == "__main__":
    generate_subgraph_eigen()
