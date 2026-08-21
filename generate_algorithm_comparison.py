import numpy as np
import pandas as pd
import networkx as nx
import time
import random
import os

from main_functions import (
    compute_kp,
    compute_backpropagation_kp,
    normalize,
    build_graph_from_dataset
)

# -------------------------
# Function: Generate Random DAGs
# -------------------------
def generate_dag_source_heavy(n_nodes, n_levels, bias=2.0, min_edges=None, max_edges=None, seed=None):
    """
    Generate a source-heavy random DAG
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # -------------------------
    # Step 1: Allocate sizes for each level
    # -------------------------
    weights = np.array([bias ** (n_levels - i - 1) for i in range(n_levels)], dtype=float)
    weights = weights / weights.sum()
    sizes = [max(1, int(round(w * n_nodes))) for w in weights]

    # Adjust to ensure sum equals n_nodes
    diff = sum(sizes) - n_nodes
    if diff > 0: # If total is larger, subtract from the last levels
        i = n_levels - 1
        while diff > 0 and i >= 0:
            if sizes[i] > 1:
                sizes[i] -= 1
                diff -= 1
            i -= 1
    elif diff < 0: # If total is smaller, add to the first levels
        i = 0
        while diff < 0 and i < n_levels:
            sizes[i] += 1
            diff += 1
            i += 1

    assert sum(sizes) == n_nodes, "[Error] Incorrect level size allocation"

    # -------------------------
    # Step 2: Assign nodes to levels
    # -------------------------
    nodes = list(range(n_nodes))
    random.shuffle(nodes)
    levels, idx = [], 0
    for s in sizes:
        levels.append(nodes[idx: idx + s])
        idx += s

    G = nx.DiGraph()
    G.add_nodes_from(nodes)

    # -------------------------
    # Step 3: Create backbone to ensure complete paths
    # -------------------------
    backbone = [random.choice(levels[i]) for i in range(n_levels)]
    for i in range(n_levels - 1):
        G.add_edge(backbone[i], backbone[i + 1])

    # Ensure every level (except the first) has at least one incoming edge
    for i in range(1, n_levels):
        prev_level = levels[i - 1]
        for v in levels[i]:
            if not any(G.has_edge(u, v) for u in prev_level):
                G.add_edge(random.choice(prev_level), v)

    # -------------------------
    # Step 4: Add edges until reaching the target count
    # -------------------------
    if min_edges is None:
        min_edges = n_nodes
    if max_edges is None:
        max_edges = 2 * n_nodes
    target_edges = random.randint(min_edges, max_edges)

    candidates = []
    for i in range(n_levels - 1):
        for u in levels[i]:
            for v in levels[i + 1]:
                if not G.has_edge(u, v):
                    candidates.append((u, v))

    random.shuffle(candidates)
    need = max(0, target_edges - G.number_of_edges())
    G.add_edges_from(candidates[:need])

    # -------------------------
    # Step 5: Ensure a single Weakly Connected Component (WCC)
    # -------------------------
    comps = list(nx.weakly_connected_components(G))
    while len(comps) > 1:
        u = random.choice(list(comps[0]))
        v = random.choice(list(comps[1]))
        if G.has_edge(u, v): # Avoid duplicate edges
            continue
        G.add_edge(u, v)
        comps = list(nx.weakly_connected_components(G))

    # -------------------------
    # Step 6: Validation
    # -------------------------
    assert nx.is_directed_acyclic_graph(G), "[Error] Generated graph is not a DAG"
    assert nx.number_weakly_connected_components(G) == 1, "[Error] WCC is not equal to 1"

    return G

# -------------------------
# Function: Experiment Runner
# -------------------------
def run_experiment(G, graph_name, graph_type, runs=5):
    n = G.number_of_nodes()
    e = G.number_of_edges()
    density = e / (n * (n - 1)) if n > 1 else 0 # Graph density

    print(f"node = {n}, edge = {e}, density = {density}")

    # sources (in-degree=0), sinks (out-degree=0)
    sources = sum(1 for node in G.nodes if G.in_degree(node) == 0)
    sinks = sum(1 for node in G.nodes if G.out_degree(node) == 0)

    # Largest weakly connected component ratio
    wccs = list(nx.weakly_connected_components(G))
    largest_wcc = max(wccs, key=len) if wccs else set()
    lcc_ratio = len(largest_wcc) / n if n > 0 else 0
    G_largest = G.subgraph(largest_wcc).copy() # Extract subgraph

    n = G_largest.number_of_nodes()
    e = G_largest.number_of_edges()
    density = e / (n * (n - 1)) if n > 1 else 0 # Graph density

    print(f"G_largest: node = {n}, edge = {e}, density = {density}")

    # Longest path length (only defined for DAGs)
    try:
        longest_path_length = nx.dag_longest_path_length(G)
    except nx.NetworkXError:
        longest_path_length = -1 # If not a DAG, mark as -1

    orig_times, opt_times, abs_errors, rel_errors = [], [], [], []

    for _ in range(runs):
        print(f"times : {_}")
        # Original GKPM algorithm
        start_time = time.time()
        kp_results = compute_kp(G_largest)
        nor_kp = normalize(kp_results)
        orig_times.append(time.time() - start_time)

        # Optimized BPKP algorithm
        start_time = time.time()
        back_kp_results = compute_backpropagation_kp(G_largest)
        nor_back_kp = normalize(back_kp_results)
        opt_times.append(time.time() - start_time)

        # Compute errors
        common_nodes = set(nor_kp.keys()) & set(nor_back_kp.keys())
        abs_error = max(abs(nor_kp[node] - nor_back_kp[node]) for node in common_nodes) if common_nodes else 0
        rel_error = np.mean([
            abs(nor_kp[node] - nor_back_kp[node]) / (abs(nor_kp[node]) + 1e-12) * 100
            for node in common_nodes
        ]) if common_nodes else 0
        
        abs_errors.append(abs_error)
        rel_errors.append(rel_error)

    return {
        "Graph": graph_name,
        "Type": graph_type,
        "N": n,
        "E": e,
        "Density": f"{density:.6e}",
        "Sources": sources,
        "Sinks": sinks,
        "LCC Ratio": f"{lcc_ratio:.6e}",
        "Longest Path Length": longest_path_length,
        "Original Time (sec)": f"{np.mean(orig_times):.6e} ± {np.std(orig_times):.6e}",
        "Optimized Time (sec)": f"{np.mean(opt_times):.6e} ± {np.std(opt_times):.6e}",
        "Speedup": f"{(np.mean(orig_times) / np.mean(opt_times)):.2f}x",
        "Max Absolute Error": f"{np.mean(abs_errors):.6e}",
        "Relative Error (%)": f"{np.mean(rel_errors):.6e}",
        "Runs": runs,
    }

def get_subgraph_by_year(G, year_threshold, docid_to_year):
    # Keep only matching DocIDs
    selected_docids = {n for n in G.nodes if n in docid_to_year and docid_to_year[n] <= year_threshold}
    
    # Add Abs nodes (predecessors) connected to these DocIDs
    selected_nodes = set(selected_docids)
    for doc in selected_docids:
        selected_nodes.update(G.predecessors(doc))
    
    subG = G.subgraph(selected_nodes).copy()
    return subG

def main():
    out_dir = "./Result/metrics"
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "algorithm_comparison_results.csv")
    
    if os.path.exists(save_path):
        df_results = pd.read_csv(save_path)
        finished_graphs = set(df_results["Graph"].tolist())
    else:
        df_results = pd.DataFrame()
        finished_graphs = set()

    # -------------------------
    # 1. Real dataset: TDMA Patent Network (up to 2010)
    # -------------------------
    if "TDMA Patent Network" not in finished_graphs:
        print("[TDMA] Loading full graph...")
        df = pd.read_csv("./Dataset/TDMA_ALL.csv") if os.path.exists("./Dataset/TDMA_ALL.csv") else pd.read_csv("../Dataset/TDMA_ALL.csv")
        df = df.dropna(subset=['DocID', 'Abs', 'PubData'])
        df['DocID'] = df['DocID'].astype(str)
        df['Abs'] = df['Abs'].astype(str)
        df['PubData'] = df['PubData'].astype(int)

        G = nx.DiGraph()
        for _, row in df.iterrows():
            G.add_edge(row['Abs'], row['DocID'])

        largest_wcc = max(nx.weakly_connected_components(G), key=len)
        G_largest = G.subgraph(largest_wcc).copy()

        docid_to_year = dict(zip(df['DocID'], df['PubData']))
        sub10 = get_subgraph_by_year(G_largest, 2010, docid_to_year)

        print("Running experiment on TDMA Patent Network (sub10)...")
        res = run_experiment(sub10, "TDMA Patent Network", "Real", runs=3)
        df_results = pd.concat([df_results, pd.DataFrame([res])], ignore_index=True)
        df_results.to_csv(save_path, index=False)
    else:
        print("TDMA Patent Network experiment already finished.")

    # -------------------------
    # 2. Random DAGs of different scales
    # -------------------------
    scales = [(15000, 9, 24), (10000, 11, 37), (5000, 13, 32), (3000, 12, 60), (1000, 12, 42)]
    for n_node, n_lvl, seeds in scales:
        graph_name = f"Random DAG (n={n_node})"
        if graph_name in finished_graphs:
            print(f"{graph_name} experiment already finished.")
            continue
            
        print(f"Generating {graph_name}...")
        G_random = generate_dag_source_heavy(n_nodes=n_node, n_levels=n_lvl, bias=2.5, min_edges=None, max_edges=None, seed=seeds)
        
        print(f"Running experiment on {graph_name}...")
        res = run_experiment(G_random, graph_name, "Synthetic", runs=3)
        df_results = pd.concat([df_results, pd.DataFrame([res])], ignore_index=True)
        df_results.to_csv(save_path, index=False)

    print("\n--- Final Results ---")
    print(df_results)

if __name__ == "__main__":
    main()
