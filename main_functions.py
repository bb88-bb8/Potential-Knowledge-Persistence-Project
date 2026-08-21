import networkx as nx
import pandas as pd
import numpy as np
import math
import time
import os
import random
from collections import Counter
from functools import reduce
from scipy.stats import spearmanr


def compute_layers(G):
    """Calculate the level of each node in the DAG. Root nodes (in-degree 0) are level 0"""
    layers = {}
    topo_sort = list(nx.topological_sort(G))
    for node in topo_sort:
        if G.in_degree(node) == 0:
            layers[node] = 0
        else:
            layers[node] = max(layers[pred] for pred in G.predecessors(node)) + 1
    return layers

def compute_kp(G): # GKPM
    """
    Computes genetic knowledge persistence measurement (KP) for the network.
    
    Reference:
    H. Park and C. L. Magee, "Tracing technological development trajectories: 
    A genetic knowledge persistence-based main path approach," 
    PLOS One, vol. 12, no. 1, pp. 1-18, January 2017.
    """
    """ Calculate Knowledge Persistence (KP) for each node layer by layer and remove nodes """
    kp_scores = {}  # Store KP values for each node
    G_copy = G.copy()

    while True:
        # Find nodes in current layer (in-degree 0, but out-degree != 0)
        layer_nodes = [node for node in G_copy.nodes if G_copy.in_degree(node) == 0 and G_copy.out_degree(node) > 0]

        # If no nodes match (only sink nodes left), stop
        if not layer_nodes:
            break

        # Find all paths starting from layer_nodes
        end_nodes = [node for node in G_copy.nodes if G_copy.out_degree(node) == 0]  # sink node
        all_paths = []
        for start in layer_nodes:
            for end in end_nodes:
                paths = list(nx.all_simple_paths(G_copy, source=start, target=end))
                all_paths.extend(paths)

        # Calculate KP values for current layer
        for node in layer_nodes:
            node_kp = 0
            for path in all_paths:
                if node in path:
                    path_score = 1
                    for n in path:
                        if n != node and n in G_copy.nodes and G_copy.in_degree(n) > 0:
                            path_score *= 1 / G_copy.in_degree(n)
                    node_kp += path_score
            kp_scores[node] = node_kp  # Store KP value

        # Remove all nodes in current layer and their connecting edges
        G_copy.remove_nodes_from(layer_nodes)

    return kp_scores

def normalize(dict):
    """
    Normalize values to [0, 1] range
    """
    if not dict:
        return {}
    values = list(dict.values())
    max_val = max(values)
    norm_dict = {node: (val / max_val) for node, val in dict.items()}
    return norm_dict

def compute_backpropagation_kp(G):
    """
    Computes backward-propagation knowledge persistence (BPKP) algorithm for the network.
    Calculate BPKP layer by layer until only end_nodes remain:
      1. Sink nodes (out-degree == 0) have BPKP = 1
      2. Other nodes accumulate contributions backwards from successors
    """
    G_copy = G.copy()
    kp = {}

    # Record sink nodes in the original graph (out-degree 0)
    end_nodes = {n for n in G.nodes if G.out_degree(n) == 0}

    while True:
        # Stop if only end_nodes remain
        remaining_nodes = set(G_copy.nodes)
        if remaining_nodes <= end_nodes:
            break

        # Find nodes with in-degree 0 in G_copy (start nodes)
        zero_ind_nodes = [n for n in G_copy.nodes if G_copy.in_degree(n) == 0]

        topo_nodes = list(nx.topological_sort(G_copy))

        for node in reversed(topo_nodes):
            succs = list(G_copy.successors(node))
            if G_copy.out_degree(node) == 0:
                kp[node] = 1.0  # Sink node, QKP = 1
            else:
                val = 0.0
                for succ in succs:
                    indeg = G_copy.in_degree(succ)  # Note: still use in-degree from the original graph
                    if indeg > 0 and succ in kp:
                        val += kp[succ] / indeg
                kp[node] = val

        # Remove processed nodes of this layer from G_copy
        G_copy.remove_nodes_from(zero_ind_nodes)

    # Finally add remaining end_nodes (which might not have successors)
    for n in end_nodes:
        if n not in kp:
            kp[n] = 1.0

    return kp

def generate_dag_source_heavy(n_nodes, n_levels, bias=2.0, min_edges=None, max_edges=None, seed=None):
    """
    Generate a source-heavy random DAG
    Conditions:
    - Node count = n_nodes
    - Fixed depth = n_levels - 1
    - Edge count in [min_edges, max_edges] (default [n_nodes, 2*n_nodes])
    - Single WCC
    - Only allow edges between adjacent layers
    - Source nodes >> sink nodes (controlled by bias)
    bias > 1 means more nodes in earlier layers, fewer in later layers
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # -------------------------
    # Step 1: Allocate layer sizes
    # -------------------------
    weights = np.array([bias ** (n_levels - i - 1) for i in range(n_levels)], dtype=float)
    weights = weights / weights.sum()
    sizes = [max(1, int(round(w * n_nodes))) for w in weights]

    # Adjust sum = n_nodes
    diff = sum(sizes) - n_nodes
    if diff > 0: # Too many, subtract from last layer
        i = n_levels - 1
        while diff > 0 and i >= 0:
            if sizes[i] > 1:
                sizes[i] -= 1
                diff -= 1
            i -= 1
    elif diff < 0: # Too few, add to first layer
        i = 0
        while diff < 0 and i < n_levels:
            sizes[i] += 1
            diff += 1
            i += 1

    assert sum(sizes) == n_nodes, "[Error] Layer allocation incorrect"

    # -------------------------
        # Step 2: Assign nodes to layers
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
    # Step 3: Backbone (ensure complete paths)
    # -------------------------
    backbone = [random.choice(levels[i]) for i in range(n_levels)]
    for i in range(n_levels - 1):
        G.add_edge(backbone[i], backbone[i + 1])

    # Ensure each layer (except first) has at least one incoming edge
    for i in range(1, n_levels):
        prev_level = levels[i - 1]
        for v in levels[i]:
            if not any(G.has_edge(u, v) for u in prev_level):
                G.add_edge(random.choice(prev_level), v)

    # -------------------------
    # Step 4: Add edges until target count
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
    # Step 5: Ensure single WCC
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
    # Step 6: Verify
    # -------------------------
    assert nx.is_directed_acyclic_graph(G), "[Error] Generated result is not a DAG"
    assert nx.number_weakly_connected_components(G) == 1, "[Error] WCC != 1"

    return G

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
    G = G.subgraph(largest_wcc).copy() # Extract subgraph

    n = G.number_of_nodes()
    e = G.number_of_edges()
    density = e / (n * (n - 1)) if n > 1 else 0 # Graph density

    print(f"G: node = {n}, edge = {e}, density = {density}")

    # Longest path length (only defined for DAG)
    try:
        longest_path_length = nx.dag_longest_path_length(G)
    except nx.NetworkXError:
        longest_path_length = -1 # If not DAG, marked as -1

    orig_times, opt_times, abs_errors, rel_errors = [], [], [], []

    for _ in range(runs):
        print(f"times : {_}")
        # Original GKPM algorithm
        start_time = time.time()
        kp_results = compute_kp(G)
        nor_kp = normalize(kp_results)
        orig_times.append(time.time() - start_time)

        # Optimized BPKP algorithm
        start_time = time.time()
        back_kp_results = compute_backpropagation_kp(G)
        nor_back_kp = normalize(back_kp_results)
        opt_times.append(time.time() - start_time)

        # Compute errors
        common_nodes = set(nor_kp.keys()) & set(nor_back_kp.keys())
        abs_error = max(abs(nor_kp[node] - nor_back_kp[node]) for node in common_nodes)
        rel_error = np.mean([
            abs(nor_kp[node] - nor_back_kp[node]) / (abs(nor_kp[node]) + 1e-12) * 100
            for node in common_nodes
        ])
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
    # Only keep matching DocIDs
    selected_docids = {n for n in G.nodes if n in docid_to_year and docid_to_year[n] <= year_threshold}
    
    # Add Abs nodes (predecessors) connected to these DocIDs
    selected_nodes = set(selected_docids)
    for doc in selected_docids:
        selected_nodes.update(G.predecessors(doc))
    
    subG = G.subgraph(selected_nodes).copy()
    return subG

def split_pm(s):
    if "±" in s:
        mean, std = s.split("±")
        return float(mean), float(std)
    else:
        return float(s), 0.0

def split_by_depth_quantiles(subG, kp_dict):
    """
    Split Early/Middle/Late by level quantiles (1/3, 2/3) of nodes with KP in that year.
    Returns: early_set, middle_set, late_set, b1, b2, n_considered
    Where b1/b2 are the actual cut points used (quantiles or equal width).
    """
    # Only consider nodes with KP in that year
    nodes_with_kp = set(kp_dict.keys())
    if not nodes_with_kp:
        return set(), set(), set(), np.nan, np.nan, 0

    # Calculate levels (for the whole subgraph), and intersect
    layers = compute_layers(subG)
    depths = {n: layers[n] for n in nodes_with_kp if n in layers}
    if not depths:
        return set(), set(), set(), np.nan, np.nan, 0

    vals = np.array(list(depths.values()))
    q1, q2 = np.quantile(vals, [1/3, 2/3])

    # If quantiles overlap, use equal width bins
    if q1 == q2:
        dmin, dmax = vals.min(), vals.max()
        if dmin == dmax:
            # Only one level: treat all as Middle
            early, middle, late = set(), set(depths.keys()), set()
            return early, middle, late, np.nan, np.nan, len(depths)
        w = (dmax - dmin) / 3.0
        b1, b2 = dmin + w, dmin + 2*w
    else:
        b1, b2 = q1, q2

    early  = {n for n, d in depths.items() if d <= b1}
    middle = {n for n, d in depths.items() if (d > b1 and d <= b2)}
    late   = {n for n, d in depths.items() if d > b2}

    # Fallback: if any group is empty, borrow boundary nodes from adjacent groups
    if not middle and (early or late):
        e_sorted = sorted(early, key=lambda n: depths[n], reverse=True)
        l_sorted = sorted(late,  key=lambda n: depths[n])
        take_e = e_sorted[:max(1, len(e_sorted)//3)] if e_sorted else []
        take_l = l_sorted[:max(1, len(l_sorted)//3)] if l_sorted else []
        middle = set(take_e) | set(take_l)
        early  = early - set(take_e)
        late   = late  - set(take_l)

    return early, middle, late, b1, b2, len(depths)

def compute_potential_kp(G, kp_results):
    """
    Based on first layer KP values (kp_results) and graph G level info,
    Calculate potential knowledge persistence (PKP) for each node.
    
    Process:
      1. First layer (in-degree 0) nodes: PKP = KP value
      2. Propagate top-down by layer: each node's PKP is equally divided among all outgoing edges,
         Successors accumulate all contributions from predecessors.
    """
    layers = compute_layers(G)
    potential_kp = {node: 0.0 for node in G.nodes()}
    
    # First layer nodes get kp_results values directly
    for node, layer in layers.items():
        if layer == 0:
            potential_kp[node] = kp_results.get(node, 0.0)
    
    max_layer = max(layers.values())
    for l in range(0, max_layer + 1):
        for node, layer in layers.items():
            if layer == l:
                out_edges = list(G.out_edges(node))
                if out_edges:
                    contrib = potential_kp[node] / len(out_edges)
                    for (_, succ) in out_edges:
                        potential_kp[succ] += contrib
    return potential_kp

def evaluate_error(kp, qkp, G):
    """
    Compare KP error for non-sink nodes (out-degree != 0).
    kp_exact, kp_dp: two dicts mapping nodes to KP values
    G: original graph, to check node out-degrees
    Returns dict with absolute/relative errors, MAE, MRE, and RMSE
    """
    abs_errors = {}
    rel_errors = {}
    error_list = []
    
    for node, kp_val_exact in kp.items():
        # Skip if node is a sink (out-degree 0)
        if G.out_degree(node) == 0:
            continue

        kp_val_dp = qkp.get(node, 0.0)
        abs_err = abs(kp_val_dp - kp_val_exact)
        abs_errors[node] = abs_err
        error_list.append(abs_err)
        if kp_val_exact != 0:
            rel_errors[node] = abs_err / kp_val_exact
        else:
            rel_errors[node] = 0.0

    mean_abs_error = np.mean(list(abs_errors.values()))
    mean_rel_error = np.mean(list(rel_errors.values()))
    rmse = np.sqrt(np.mean(np.square(list(error_list))))
    
    return {
        'abs_errors': abs_errors,
        'rel_errors': rel_errors,
        'mean_abs_error': mean_abs_error,
        'mean_rel_error': mean_rel_error,
        'rmse': rmse
    }

def load_centrality(dataset, year):
    import os
    import pandas as pd
    idx = year - 2000
    path = f"./Result/{dataset}/subgraph_eigen/{idx:02d}_eigenvector.csv"
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    val_col = "eigen"
    if val_col not in df.columns:
        val_col = df.columns[1]
    df["Node"] = df["Node"].astype(str)
    return dict(zip(df["Node"], df[val_col]))

def select_top_k(base_scores_dict, candidate_nodes, k_pct):
    import math
    pairs = [(n, base_scores_dict[n]) for n in candidate_nodes if n in base_scores_dict]
    if not pairs:
        return []
    pairs.sort(key=lambda x: x[1], reverse=True)
    k = max(1, int(math.ceil(len(pairs) * k_pct)))
    top_nodes = [n for n, _ in pairs[:k]]
    return top_nodes

def cohort_centrality_stats(dataset, nodes, year):
    import numpy as np
    if not nodes:
        return {"mean_eigen": np.nan, "median_eigen": np.nan}
    eig = load_centrality(dataset, year)
    e_vals = [eig[n] for n in nodes if n in eig]
    if len(e_vals) == 0:
        return {"mean_eigen": np.nan, "median_eigen": np.nan}
    return {"mean_eigen": float(np.mean(e_vals)), "median_eigen": float(np.median(e_vals))}


def add_labels(bars):
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2,
            height + 0.00003,                 # Text slightly above bar
            f"{height:.6f}",
            ha="center", va="bottom", fontsize=8
        )

def compute_ALL_KP(G, output_file='KP_ALL_result.csv'):
    """
    Calculate KP, PKP, nor_KP, nor_PKP
    """
    # === Calculate KP, PKP ===
    back_kp = compute_backpropagation_kp(G)
    kp_nor = normalize(back_kp)

    # === Calculate PKP ===
    pkp = compute_potential_kp(G, back_kp)
    pkp_nor = normalize(pkp)

    # Calculate level for each node
    layers = compute_layers(G)

    # === Record ===
    result = []

    for v in G.nodes:
        lvl = layers.get(v, 0)

        result.append({
            'Node': v,
            'lvl': lvl,
            'KP': back_kp.get(v, 0),
            'KP_nor': kp_nor.get(v, 0),
            'PKP': pkp.get(v, 0),
            'PKP_nor': pkp_nor.get(v, 0),
        })
  
    df = pd.DataFrame(result)
    df.to_csv(output_file, index=False)
    print(f"KP_ALL results saved to {output_file}")
    return df

def compute_kp_features(G_largest, dataset_name):
    """
    Computes KP and PKP features, including Global KP (GKP), Local KP (LKP), 
    Global PKP (GPKP), and Local PKP (LPKP), and saves to ALL_KP_GLP_result.csv.
    """
    import os
    out_dir = f"./Result/{dataset_name}/trajectories"
    os.makedirs(out_dir, exist_ok=True)
    
    # Get KP, PKP values
    all_kp_path = os.path.join(out_dir, "ALL_KP_result.csv")
    df_result = compute_ALL_KP(G_largest, output_file=all_kp_path)

    # Calculate Local and Global normalized values
    df = pd.read_csv(all_kp_path)
    df['GKP'] = df['KP_nor']
    df['GPKP'] = df['PKP_nor']
    df['LKP'] = 0.0
    df['LPKP'] = 0.0

    for lvl in df['lvl'].unique():
        mask = df['lvl'] == lvl
        max_gkp = df.loc[mask, 'GKP'].max()
        max_gpkp = df.loc[mask, 'GPKP'].max()

        if max_gkp > 0:
            df.loc[mask, 'LKP'] = df.loc[mask, 'GKP'] / max_gkp
        if max_gpkp > 0:
            df.loc[mask, 'LPKP'] = df.loc[mask, 'GPKP'] / max_gpkp

    df = df[['Node', 'lvl', 'KP', 'KP_nor', 'PKP', 'PKP_nor', 'GKP', 'LKP', 'GPKP', 'LPKP']]
    
    glp_path = os.path.join(out_dir, "ALL_KP_GLP_result.csv")
    df.to_csv(glp_path, index=False)
    print(f"[{dataset_name}] GP, LP results saved to {glp_path}")
    return df


def ensure_weakly_connected_subgraph(G, node_set):
    """
    Ensure subgraph is weakly connected.
    This implements the "shortest-extra-path connected subgraph augmentation" algorithm mentioned in the paper.
    Method: calculate shortest paths between connected components, picking global shortest path to connect each time,
    until all components merge into a single connected graph, minimizing extra edges introduced.
    """
    G_undirected = G.to_undirected()
    current_node_set = set(node_set)
    
    while True:
        # 1. Get current subgraph and connected components
        subgraph = G.subgraph(current_node_set)
        # If using directed graph, use nx.weakly_connected_components; if undirected use nx.connected_components
        # To be safe and match original logic, convert to undirected graph to determine components
        components = list(nx.connected_components(subgraph.to_undirected()))
        
        # If only one component left (or empty graph), it's connected, break loop
        if len(components) <= 1:
            print("Main path node subgraph is fully connected.")
            break
            
        print(f"Currently there are {len(components)} connected components, finding global shortest cross-component paths...")
        
        global_min_path = None
        global_min_dist = float('inf')
        
        # 2. Calculate shortest distances between all pairs of components
        for i in range(len(components)):
            comp_source = components[i]
            
            try:
                # [Fix] Use multi_source_dijkstra
                # Radiate outwards from all nodes in comp_source simultaneously
                # Returns two dicts: distances, paths
                distances, paths = nx.multi_source_dijkstra(G_undirected, sources=comp_source)
            except Exception as e:
                print(f"Error calculating shortest path for component {i} : {e}")
                continue
                
            for j in range(i + 1, len(components)):
                comp_target = components[j]
                
                # Find the node in comp_target closest to comp_source
                local_min_dist = float('inf')
                local_best_path = None
                
                for target_node in comp_target:
                    if target_node in distances:
                        dist = distances[target_node]
                        if dist < local_min_dist:
                            local_min_dist = dist
                            local_best_path = paths[target_node]
                
                # 3. Update global shortest distance and path
                if local_best_path is not None and local_min_dist < global_min_dist:
                    global_min_dist = local_min_dist
                    global_min_path = local_best_path
                    
        # 4. Check if a connectable path was found
        if global_min_path is None:
            print("Warning: Cannot connect all components (original graph might have disconnected islands).")
            break
            
        # 5. Add nodes from shortest path to the set
        print(f"  -> Found shortest connection! Added {int(global_min_dist)} edges, path: {global_min_path}")
        current_node_set.update(global_min_path)

    print(f"Reinforcement complete -> final main path node count:{len(current_node_set)}")
    return current_node_set

def compute_splc(G, output_csv="splc_output.csv"):
    """
    Computes Search Path Link Count (SPLC) for the network edges.
    
    Reference:
    N. P. Hummon and P. Dereian, "Connectivity in a citation network: 
    The development of DNA theory," 
    Social Networks, vol. 11, no. 1, pp. 39-63, March 1989.
    """
    if os.path.exists(output_csv):
        print(f"Read existing SPLC results from:{output_csv}")
        splc_df = pd.read_csv(output_csv)
    else:
        print("Starting SPLC calculation...")
        edge_count = {edge: 0 for edge in G.edges}
        
        start_nodes = [n for n in G.nodes if G.in_degree(n) == 0]
        end_nodes = [n for n in G.nodes if G.out_degree(n) == 0]
        
        for start in start_nodes:
            for end in end_nodes:
                try:
                    all_paths = nx.all_simple_paths(G, source=start, target=end)
                    for path in all_paths:
                        for i in range(len(path) - 1):
                            u, v = path[i], path[i+1]
                            if (u, v) in edge_count:
                                edge_count[(u, v)] += 1
                except nx.NetworkXNoPath:
                    continue
        
        splc_df = pd.DataFrame([(u, v, count) for (u, v), count in edge_count.items()],
                               columns=['Source', 'Target', 'SPLC'])
        splc_df.to_csv(output_csv, index=False)
        print(f"SPLC calculation complete and saved to:{output_csv}")
    
    return splc_df

def compute_splc_dp(G, output_csv="splc_dp_output.csv"):
    # Perform topological sort first
    topo_order = list(nx.topological_sort(G))

    # Initialize count_to
    count_to = {node: 0 for node in G.nodes}
    for node in G.nodes:
        if G.in_degree(node) == 0:  # source node
            count_to[node] = 1

    # Forward DP
    for u in topo_order:
        for v in G.successors(u):
            count_to[v] += count_to[u]

    # Initialize count_from
    count_from = {node: 0 for node in G.nodes}
    for node in G.nodes:
        if G.out_degree(node) == 0:  # sink node
            count_from[node] = 1

    # Backward DP
    for v in reversed(topo_order):
        for u in G.predecessors(v):
            count_from[u] += count_from[v]

    # Calculate SPLC
    edge_splc = []
    for u, v in G.edges:
        splc_value = count_to[u] * count_from[v]
        edge_splc.append((u, v, splc_value))

    splc_df = pd.DataFrame(edge_splc, columns=['Source', 'Target', 'SPLC'])
    splc_df.to_csv(output_csv, index=False)
    print(f"SPLC calculation complete and saved to:{output_csv}")

    return splc_df

def recursive_trace(G_undirected, G_directed, current, hpp_set, direction, visited=None):
    """
    Find paths in undirected graph G_undirected, but use original directed graph G_directed for out-degree.
    direction: 'forward' or 'backward'
    """
    # df = pd.read_csv('betweenness_centrality.csv')
    # betweenness_dict = pd.Series(df.Betweenness.values, index=df.Node).to_dict()

    if visited is None:
        visited = set()
    visited.add(current)
    path = [current]

    # Get neighbor nodes (neighbors in undirected graph)
    neighbors = list(G_undirected.neighbors(current))
    neighbors = [n for n in neighbors if n not in visited]

    if not neighbors:
        return path

    # Check if neighbors are HPP
    hpp_neighbors = [n for n in neighbors if n in hpp_set]
    non_hpp_neighbors = [n for n in neighbors if n not in hpp_set]

    # Direction check: out-degree based on directed graph G_directed
    # Find second-to-last layer (only forward)
    if direction == 'forward':
        if all(G_directed.out_degree(n) == 0 for n in neighbors):
            for n in neighbors:
                visited.add(n)
            path.extend(neighbors)
            return path

    if hpp_neighbors:
        for hpp_n in hpp_neighbors:
            path.extend(recursive_trace(G_undirected, G_directed, hpp_n, hpp_set, direction, visited))
    elif non_hpp_neighbors:
        # (no use) Sort by LP -> out-degree -> betweenness
        best_n = max(non_hpp_neighbors, key=lambda n: G_directed.nodes[n].get('LP', 0))
        # best_n = max(
        #     non_hpp_neighbors,
        #     key=lambda n: (
        #         G_directed.nodes[n].get('LP', 0),
        #         G_directed.out_degree(n),
        #         betweenness_dict.get(n, 0)
        #     )
        # )
        path.extend(recursive_trace(G_undirected, G_directed, best_n, hpp_set, direction, visited))

    return path

def trace_all_main_paths(G_directed, hpp_list):
    G_undirected = G_directed.to_undirected()
    hpp_set = set(hpp_list)
    main_paths = []

    for hpp in hpp_list:
        visited_backward = set()
        backward = recursive_trace(G_undirected, G_directed, hpp, hpp_set, 'backward', visited_backward)
        backward = backward[::-1][:-1]

        visited_forward = set()
        forward = recursive_trace(G_undirected, G_directed, hpp, hpp_set, 'forward', visited_forward)

        full_path = backward + [hpp] + forward[1:]
        main_paths.append(full_path)

    # Merge all main path nodes
    all_nodes = set()
    for path in main_paths:
        all_nodes.update(path)

    return all_nodes, main_paths

def compute_average_cited_frequency(G, node_set, label):
    degrees = []
    for node in node_set:
        if node in G:
            degrees.append(G.out_degree(node))
    avg = sum(degrees) / len(degrees) if degrees else 0
    print(f"{label}: Total {len(degrees)} nodes, Average Cited Freq (Out-degree):{avg:.5f}")
    return avg

def compute_average_kp(node_set, kp_dict, label):
    kp_values = [kp_dict[n] for n in node_set if n in kp_dict]
    avg = sum(kp_values) / len(kp_values) if kp_values else 0
    print(f"{label}: Total {len(kp_values)} nodes, Average Normalized Knowledge Persistence:{avg:.5f}")
    return avg

def compute_average_pkp(node_set, pkp_dict, label):
    pkp_values = [pkp_dict[n] for n in node_set if n in pkp_dict]
    avg = sum(pkp_values) / len(pkp_values) if pkp_values else 0
    print(f"{label}: Total {len(pkp_values)} nodes, Average Normalized Potential Knowledge Persistence:{avg:.5f}")
    return avg

def compute_avg_centrality(node_set, centrality_dict, label, name):
    values = [centrality_dict[n] for n in node_set if n in centrality_dict]
    avg = sum(values) / len(values) if values else 0
    print(f"{label}: Total {len(values)} nodes, Average {name}:{avg:.10f}") 
    return avg

def compute_average_eigenvector(node_set, eig_dict, label):
    values = [eig_dict[n] for n in node_set if n in eig_dict]
    avg = sum(values) / len(values) if values else 0
    print(f"{label}: Total {len(values)} nodes, Average Eigenvector Centrality:{avg:.10f}") 
    return avg

def compute_average_betweenness(node_set, btw_dict, label):
    values = [btw_dict[n] for n in node_set if n in btw_dict]
    avg = sum(values) / len(values) if values else 0
    print(f"{label}: Total {len(values)} nodes, Average Betweenness: {avg:.12f}")
    return avg

def compute_average_closeness(node_set, closeness_dict, label):
    values = [closeness_dict[n] for n in node_set if n in closeness_dict]
    avg = sum(values) / len(values) if values else 0
    print(f"{label}: Total {len(values)} nodes, Average Closeness: {avg:.12f}") 
    return avg

def format_int(v): return f"{int(round(v))}"

def format_fixed4(v): return f"{v:.4f}"

def sci_fmt_math(v, decimals=4):
    if v == 0: return r"$0$"
    exp = int(np.floor(np.log10(abs(v))))
    mant = v / (10 ** exp)
    return rf"${mant:.{decimals}f}\times10^{{{exp}}}$"

def draw_bar(ax, values, subtitle, ylabel, label_formatter, use_sci_axis=False):
    bars = ax.bar(x, values, color=colors, width=0.65)
    ax.set_xticks(x, methods)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.35)

    # Numeric labels
    labels = [label_formatter(v) for v in values]
    ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 1.15)

    # Scientific notation
    if use_sci_axis:
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

    # Subplot titles (centered at top)
    ax.set_title(subtitle, fontsize=12, pad=6)


def build_graph_from_dataset(dataset_name):
    """
    Reads the dataset and builds the G network.
    Returns G.
    """
    import pandas as pd
    import networkx as nx
    
    if dataset_name == "TDMA":
        csv_path = "./Dataset/TDMA_ALL.csv" if os.path.exists("./Dataset/TDMA_ALL.csv") else "./Dataset/TDMA_synthetic.csv"
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=['DocID', 'Abs', 'PubData'])
        df['DocID'] = df['DocID'].astype(str)
        df['Abs'] = df['Abs'].astype(str)
        df['PubData'] = df['PubData'].astype(int)

        G = nx.DiGraph()
        for _, row in df.iterrows():
            G.add_edge(row['Abs'], row['DocID'])

    elif dataset_name == "PubMed":
        csv_path = "./Dataset/Pubmed-Diabetes.csv" if os.path.exists("./Dataset/Pubmed-Diabetes.csv") else "./Dataset/Pubmed-Diabetes_synthetic.csv"
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=['Source', 'Target'])
        df['Source'] = df['Source'].astype(str)
        df['Target'] = df['Target'].astype(str)

        G = nx.DiGraph()
        for _, row in df.iterrows():
            G.add_edge(row['Target'], row['Source']) # Reversed for Citer -> Cited

        # Remove cycles to ensure DAG
        while not nx.is_directed_acyclic_graph(G):
            cycle = nx.find_cycle(G, orientation="original")
            edge_to_remove = None
            for u, v, _ in cycle:
                if u == v or int(u) > int(v):
                    edge_to_remove = (u, v)
                    break
            if edge_to_remove is None:
                edge_to_remove = cycle[0][:2]
            G.remove_edge(*edge_to_remove)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    wcc = list(nx.weakly_connected_components(G))
    largest_wcc = max(wcc, key=len)
    G = G.subgraph(largest_wcc).copy()
    print(f"[{dataset_name}] Built G: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def recursive_trace_splc(G_undirected, G_directed, current, top_edges_set, splc_dict, direction, visited=None):
    if visited is None:
        visited = set()
    visited.add(current)
    path = [current]

    neighbors = [n for n in G_undirected.neighbors(current) if n not in visited]

    if not neighbors:
        return path

    top_neighbors = []
    other_neighbors = []
    for n in neighbors:
        edge = (current, n)
        edge_rev = (n, current)
        if edge in top_edges_set or edge_rev in top_edges_set:
            top_neighbors.append(n)
        else:
            other_neighbors.append(n)

    if direction == "forward":
        if all(G_directed.out_degree(n) == 0 for n in neighbors):
            path.extend(neighbors)
            return path

    if top_neighbors:
        for n in top_neighbors:
            path.extend(recursive_trace_splc(G_undirected, G_directed, n, top_edges_set, splc_dict, direction, visited))
    elif other_neighbors:
        best_n = max(other_neighbors, key=lambda n: max(
            splc_dict.get((current, n), 0),
            splc_dict.get((n, current), 0)
        ))
        path.extend(recursive_trace_splc(G_undirected, G_directed, best_n, top_edges_set, splc_dict, direction, visited))

    return path

def trace_splc_main_paths(G_directed, splc_df, threshold_ratio, output_csv="SPLC_result.csv"):
    import pandas as pd
    import networkx as nx
    G_undirected = G_directed.to_undirected()

    top_k = int(len(splc_df) * threshold_ratio)
    splc_df_sorted = splc_df.sort_values(by="SPLC", ascending=False)
    top_edges_set = set([tuple(e) for e in splc_df_sorted.head(top_k)[["Source", "Target"]].values.tolist()])

    splc_dict = {(row["Source"], row["Target"]): row["SPLC"] for _, row in splc_df.iterrows()}

    main_paths = []
    all_nodes = set()

    start_nodes = set([u for u,v in top_edges_set] + [v for u,v in top_edges_set])

    for start in start_nodes:
        visited_b = set()
        backward = recursive_trace_splc(G_undirected, G_directed, start, top_edges_set, splc_dict, "backward", visited_b)
        backward = backward[::-1][:-1]

        visited_f = set()
        forward = recursive_trace_splc(G_undirected, G_directed, start, top_edges_set, splc_dict, "forward", visited_f)

        full_path = backward + [start] + forward[1:]
        main_paths.append(full_path)
        all_nodes.update(full_path)

    final_main_subgraph = G_directed.subgraph(all_nodes)
    
    df_nodes = pd.DataFrame({"Node": list(all_nodes)})
    df_nodes.to_csv(output_csv, index=False)
    
    return start_nodes, all_nodes, final_main_subgraph, start_nodes
