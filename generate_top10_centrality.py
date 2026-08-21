import pandas as pd
import numpy as np
import networkx as nx
import os
import random
import math
from tqdm import tqdm

from main_functions import (
    build_graph_from_dataset, 
    get_subgraph_by_year, 
    normalize, 
    split_by_depth_quantiles,
    load_centrality,
    select_top_k,
    cohort_centrality_stats
)


def generate_top10(dataset="TDMA"):
    if dataset != "TDMA":
        print("Top-10% Centrality generation currently configured for TDMA dataset.")
        return
        
    print(f"[{dataset}] Loading full graph...")
    G = build_graph_from_dataset(dataset)
    
    # Load dataset to map DocID to PubData (year)
    df_raw = pd.read_csv(f"../Dataset/TDMA_ALL.csv") if not os.path.exists(f"./Dataset/TDMA_ALL.csv") else pd.read_csv(f"./Dataset/TDMA_ALL.csv")
    df_raw = df_raw.dropna(subset=['DocID', 'Abs', 'PubData'])
    df_raw['DocID'] = df_raw['DocID'].astype(str)
    docid_to_year = dict(zip(df_raw['DocID'], df_raw['PubData'].astype(int)))
    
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
            continue
            
        df = pd.read_csv(kp_csv)
        df["Node"] = df["Node"].astype(str)
        
        kp_dict  = dict(zip(df["Node"], df["KP"]))
        pkp_dict = dict(zip(df["Node"], df["PKP"]))
        
        nor_kp_by_year[year]  = normalize(kp_dict)
        nor_pkp_by_year[year] = normalize(pkp_dict)
        
        subG = get_subgraph_by_year(G, year, docid_to_year)
        if not kp_dict:
            continue
            
        early, middle, late, _, _, _ = split_by_depth_quantiles(subG, nor_kp_by_year[year])
        
        early_nodes_by_year[year] = early
        middle_nodes_by_year[year] = middle
        late_nodes_by_year[year] = late
        
    YEAR_MIN, YEAR_MAX = 2000, 2024
    GAPS = list(range(1, 11))
    TOP_PCTS = [0.1]
    PERIODS = ["ALL", "Early", "Middle", "Late", "Middle+Late"]
    N_RANDOM = 50
    
    METHODS = {
        "KP":  nor_kp_by_year,
        "PKP": nor_pkp_by_year,
    }
    
    PERIOD_MAP = {
        "ALL": {
            y: (early_nodes_by_year.get(y, set()) | middle_nodes_by_year.get(y, set()) | late_nodes_by_year.get(y, set()))
            for y in range(YEAR_MIN, YEAR_MAX + 1)
        },
        "Early": early_nodes_by_year,
        "Middle": middle_nodes_by_year,
        "Late": late_nodes_by_year,
        "Middle+Late": {
            y: (middle_nodes_by_year.get(y, set()) | late_nodes_by_year.get(y, set()))
            for y in range(YEAR_MIN, YEAR_MAX + 1)
        }
    }
    
    total_iters = 0
    for gap in GAPS:
        total_iters += (YEAR_MAX - YEAR_MIN + 1 - gap)
    total_iters *= len(METHODS) * len(PERIODS) * len(TOP_PCTS)
    
    pbar = tqdm(total=total_iters, desc="Computing centrality stats", ncols=100)
    
    rows = []
    
    for method_name, score_by_year in METHODS.items():
        for period in PERIODS:
            node_map = PERIOD_MAP[period]
            for k_pct in TOP_PCTS:
                for gap in GAPS:
                    for base_year in range(YEAR_MIN, YEAR_MAX - gap + 1):
                        future_year = base_year + gap
                        
                        cand_nodes = node_map.get(base_year, set())
                        if not cand_nodes:
                            pbar.update(1)
                            continue
                            
                        base_scores = score_by_year.get(base_year, {})
                        if not base_scores:
                            pbar.update(1)
                            continue
                            
                        cohort = select_top_k(base_scores, cand_nodes, k_pct)
                        if len(cohort) == 0:
                            pbar.update(1)
                            continue
                            
                        fut_stats = cohort_centrality_stats(dataset, cohort, future_year)
                        base_stats = cohort_centrality_stats(dataset, cohort, base_year)
                        
                        delta_stats = {
                            f"delta_{k}": (fut_stats[k] - base_stats[k]) if (not np.isnan(fut_stats[k]) and not np.isnan(base_stats[k])) else np.nan
                            for k in ["mean_eigen","median_eigen"]
                        }
                        
                        rand_means = {"mean_eigen": [], "median_eigen": []}
                        cand_list = list(cand_nodes)
                        if len(cand_list) >= len(cohort):
                            for _ in range(N_RANDOM):
                                rnd = random.sample(cand_list, len(cohort))
                                rnd_stats = cohort_centrality_stats(dataset, rnd, future_year)
                                for k in rand_means:
                                    rand_means[k].append(rnd_stats[k])
                                    
                            rand_agg = {f"rand_{k}": (float(np.mean(v)) if len(v) else np.nan) for k, v in rand_means.items()}
                        else:
                            rand_agg = {f"rand_{k}": np.nan for k in ["mean_eigen","median_eigen"]}
                            
                        row = {
                            "Method": method_name,
                            "Period": period,
                            "Base_Year": base_year,
                            "Future_Year": future_year,
                            "Gap": gap,
                            "Top%": k_pct,
                            "CohortSize": len(cohort),
                            **fut_stats,
                            **delta_stats,
                            **rand_agg
                        }
                        rows.append(row)
                        pbar.update(1)
                        
    pbar.close()
    
    out_dir = f"./Result/metrics"
    os.makedirs(out_dir, exist_ok=True)
    raw_out = os.path.join(out_dir, "top10_future_eigen_centrality.csv")
    df_raw_out = pd.DataFrame(rows)
    df_raw_out.to_csv(raw_out, index=False)
    
    # Calculate group averages and generate top10_centrality_gap_avg.csv
    df_gap_avg = (
        df_raw_out.groupby(["Method", "Period", "Gap", "Top%"], as_index=False)["mean_eigen"]
          .mean()
          .rename(columns={"mean_eigen": "avg_mean_eigen"})
    )
    
    avg_out = os.path.join(out_dir, "top10_centrality_gap_avg.csv")
    df_gap_avg.to_csv(avg_out, index=False)
    
    print(f"[{dataset}] Successfully generated {avg_out}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate Top-10% Future Centrality.")
    parser.add_argument("--dataset", type=str, default="TDMA", help="Dataset name (e.g. TDMA)")
    args = parser.parse_args()
    generate_top10(args.dataset)
