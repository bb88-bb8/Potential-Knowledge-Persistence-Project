import pandas as pd
import numpy as np
import networkx as nx
from scipy.stats import spearmanr
import os

from main_functions import (
    build_graph_from_dataset, 
    get_subgraph_by_year, 
    normalize, 
    split_by_depth_quantiles
)

def generate_spearman(dataset="TDMA"):
    if dataset != "TDMA":
        print(f"Spearman generation currently configured for TDMA dataset.")
        return
        
    print(f"[{dataset}] Loading full graph to compute year-by-year rank stability...")
    G = build_graph_from_dataset(dataset)
    
    # Load dataset to map DocID to PubData (year)
    df_raw = pd.read_csv(f"../Dataset/TDMA_ALL.csv") if not os.path.exists(f"./Dataset/TDMA_ALL.csv") else pd.read_csv(f"./Dataset/TDMA_ALL.csv")
    df_raw = df_raw.dropna(subset=['DocID', 'Abs', 'PubData'])
    df_raw['DocID'] = df_raw['DocID'].astype(str)
    docid_to_year = dict(zip(df_raw['DocID'], df_raw['PubData'].astype(int)))
    
    # We will compute or load subgraph KP and PKP for each year from 2000 to 2024
    nor_kp_by_year = {}
    nor_pkp_by_year = {}
    early_nodes_by_year = {}
    middle_nodes_by_year = {}
    late_nodes_by_year = {}
    
    subgraph_kp_dir = f"./Result/{dataset}/subgraph_KP"
    
    for year in range(2000, 2025):
        idx = f"{year-2000:02d}"
        kp_csv = os.path.join(subgraph_kp_dir, f"{idx}_KP_result.csv")
        
        if not os.path.exists(kp_csv):
            print(f"Warning: Precomputed year {year} KP results not found at {kp_csv}. Skipping year {year}.")
            continue
            
        df = pd.read_csv(kp_csv)
        df["Node"] = df["Node"].astype(str)
        
        kp_dict  = dict(zip(df["Node"], df["KP"]))
        pkp_dict = dict(zip(df["Node"], df["PKP"]))
        
        nor_kp_by_year[year]  = normalize(kp_dict)
        nor_pkp_by_year[year] = normalize(pkp_dict)
        
        # Partition the subgraph nodes into Early/Middle/Late
        subG = get_subgraph_by_year(G, year, docid_to_year)
        if not kp_dict:
            continue
            
        early, middle, late, _, _, _ = split_by_depth_quantiles(subG, nor_kp_by_year[year])
        
        early_nodes_by_year[year] = early
        middle_nodes_by_year[year] = middle
        late_nodes_by_year[year] = late
        
    print(f"[{dataset}] Loaded precomputed subgraph KP metrics. Calculating Spearman Rank Correlation across gaps...")
    
    rows = []
    for gap in range(1, 11):
        for base_year in range(2000, 2024):
            fut_year = base_year + gap
            if fut_year > 2024:
                continue
                
            base_kp   = nor_kp_by_year.get(base_year, {})
            fut_kp    = nor_kp_by_year.get(fut_year, {})
            base_pkp  = nor_pkp_by_year.get(base_year, {})
            fut_pkp   = nor_pkp_by_year.get(fut_year, {})
            
            if not base_kp or not fut_kp:
                continue
                
            for period, node_map in [
                ("Early", early_nodes_by_year),
                ("Middle", middle_nodes_by_year),
                ("Late", late_nodes_by_year)
            ]:
                nodes = node_map.get(base_year, set())
                if not nodes:
                    continue
                    
                # Keep nodes that exist in both years
                valid_nodes = [n for n in nodes if n in base_kp and n in fut_kp]
                if len(valid_nodes) < 3:
                    continue
                    
                # Extract values
                x_kp = [base_kp[n] for n in valid_nodes]
                y_kp = [fut_kp[n]  for n in valid_nodes]
                x_pkp = [base_pkp[n] for n in valid_nodes]
                y_pkp = [fut_pkp[n]  for n in valid_nodes]
                
                # Calculate KP correlation
                rho, p_spear = spearmanr(x_kp, y_kp)
                rows.append({
                    "Method": "KP",
                    "gap": gap,
                    "period": period,
                    "base_year": base_year,
                    "n_nodes": len(valid_nodes),
                    "spearman_rho": rho,
                    "spearman_p": p_spear
                })
                
                # Calculate PKP correlation
                rho, p_spear = spearmanr(x_pkp, y_pkp)
                rows.append({
                    "Method": "PKP",
                    "gap": gap,
                    "period": period,
                    "base_year": base_year,
                    "n_nodes": len(valid_nodes),
                    "spearman_rho": rho,
                    "spearman_p": p_spear
                })
                
    df_rank = pd.DataFrame(rows)
    print(f"[{dataset}] Computed Spearman Rank correlations. Total pairs analyzed: {len(df_rank)}")
    
    cols = ["Method", "gap", "period", "spearman_rho"]
    df = df_rank[cols]
    
    # Calculate the mean across all base years for a specific gap and period
    summary = (
        df.groupby(["Method", "gap", "period"], as_index=False)
          .agg(mean_spearman=("spearman_rho", "mean"))
          .sort_values(["Method", "gap", "period"])
    )
    
    out_dir = f"./Result/metrics"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "spearman_gap_period_avg.csv")
    summary.to_csv(out_path, index=False)
    print(f"[{dataset}] Successfully saved Spearman Rank Correlation averages to {out_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate Spearman Rank Correlation.")
    parser.add_argument("--dataset", type=str, default="TDMA", help="Dataset name (e.g. TDMA)")
    args = parser.parse_args()
    generate_spearman(args.dataset)
