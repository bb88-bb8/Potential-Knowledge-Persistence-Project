"""
Synthetic Demonstration Dataset Generator for Potential Knowledge Persistence (PKP)

This script generates synthetic demonstration citation networks (TDMA and PubMed)
with guaranteed Directed Acyclic Graph (DAG) topology and single Weakly Connected Component (WCC).

Topological Guarantee:
By indexing nodes 0, 1, ..., N-1 and strictly restricting all citation edges to flow
from smaller indices to larger indices (j -> i where j < i), the existence of directed cycles
is mathematically impossible, ensuring a valid DAG.
"""

import networkx as nx
import pandas as pd
import numpy as np
import random
import os

def generate_synthetic_tdma(n_nodes=1500, seed=42, output_dir="./Dataset"):
    """
    Generates synthetic TDMA patent citation network.
    Schema: DocID (citing patent), Abs (cited patent), PubData (publication year).
    Topological edge in DAG: Abs -> DocID (cited -> citer).
    """
    random.seed(seed)
    np.random.seed(seed)
    
    nodes = [f'{10000000 + i}' for i in range(n_nodes)]
    years = np.linspace(1995, 2024, n_nodes).astype(int)
    node_year = dict(zip(nodes, years))
    
    edges = []
    # 1. Backbone: ensure single WCC by connecting each node i to an earlier node
    for i in range(1, n_nodes):
        pred_idx = max(0, i - random.randint(1, min(10, i)))
        edges.append({
            'DocID': nodes[i],
            'Abs': nodes[pred_idx],
            'PubData': node_year[nodes[i]]
        })
    
    # 2. Dense citation citations backwards in topological index (j < i)
    for i in range(15, n_nodes):
        citer = nodes[i]
        citer_yr = node_year[citer]
        candidates = [nodes[j] for j in range(max(0, i - 120), i) if node_year[nodes[j]] <= citer_yr]
        if candidates:
            n_cites = random.randint(1, 3)
            for cited in random.sample(candidates, min(len(candidates), n_cites)):
                edges.append({
                    'DocID': citer,
                    'Abs': cited,
                    'PubData': citer_yr
                })
                
    df = pd.DataFrame(edges).drop_duplicates()
    
    # Verification
    G = nx.DiGraph()
    for _, r in df.iterrows():
        G.add_edge(r['Abs'], r['DocID'])
    assert nx.is_directed_acyclic_graph(G), "Validation Error: Graph must be a DAG"
    assert nx.number_weakly_connected_components(G) == 1, "Validation Error: Graph must have single WCC"
    
    # Save files
    os.makedirs(output_dir, exist_ok=True)
    syn_path = os.path.join(output_dir, "TDMA_synthetic.csv")
    all_path = os.path.join(output_dir, "TDMA_ALL.csv")
    df.to_csv(syn_path, index=False)
    df.to_csv(all_path, index=False)
    print(f"[TDMA] Successfully generated synthetic DAG: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges -> {syn_path}")
    return df

def generate_synthetic_pubmed(n_nodes=1500, seed=42, output_dir="./Dataset"):
    """
    Generates synthetic PubMed publication citation network.
    Schema: Source (citing publication), Target (cited publication).
    Topological edge in DAG: Target -> Source (cited -> citer).
    """
    random.seed(seed)
    np.random.seed(seed)
    
    nodes = [f'{20000000 + i}' for i in range(n_nodes)]
    
    edges = []
    # 1. Backbone: ensure single WCC
    for i in range(1, n_nodes):
        pred_idx = max(0, i - random.randint(1, min(10, i)))
        edges.append({
            'Source': nodes[i],
            'Target': nodes[pred_idx]
        })
        
    # 2. Additional citation citations backwards in topological index (j < i)
    for i in range(15, n_nodes):
        src = nodes[i]
        candidates = [nodes[j] for j in range(max(0, i - 120), i)]
        if candidates:
            n_cites = random.randint(1, 3)
            for tgt in random.sample(candidates, min(len(candidates), n_cites)):
                edges.append({
                    'Source': src,
                    'Target': tgt
                })
                
    df = pd.DataFrame(edges).drop_duplicates()
    
    # Verification
    G = nx.DiGraph()
    for _, r in df.iterrows():
        G.add_edge(r['Target'], r['Source'])
    assert nx.is_directed_acyclic_graph(G), "Validation Error: Graph must be a DAG"
    assert nx.number_weakly_connected_components(G) == 1, "Validation Error: Graph must have single WCC"
    
    # Save files
    os.makedirs(output_dir, exist_ok=True)
    syn_path = os.path.join(output_dir, "Pubmed-Diabetes_synthetic.csv")
    all_path = os.path.join(output_dir, "Pubmed-Diabetes.csv")
    df.to_csv(syn_path, index=False)
    df.to_csv(all_path, index=False)
    print(f"[PubMed] Successfully generated synthetic DAG: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges -> {syn_path}")
    return df

if __name__ == "__main__":
    generate_synthetic_tdma()
    generate_synthetic_pubmed()
