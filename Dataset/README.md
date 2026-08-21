# Dataset Notice, Topological Guarantee, & Generation Methodology

## 1. Intellectual Property Rights (IPR) Notice

Due to licensing, copyright, and intellectual property restrictions associated with the proprietary United States Patent and Trademark Office (USPTO) databases and the PubMed publication datasets, the raw, authentic real-world datasets cannot be publicly redistributed in this repository.

To enable full reproducibility, code verification, and methodology demonstration, this directory provides **synthetic demonstration datasets** created with the identical data schema, columnar formatting, and graph topological properties as the authentic datasets.

> **Important**: All precomputed experimental results, trajectories, benchmark metrics, and figures under `./Result/` and `./Fig/` were generated using the authentic full datasets described in the paper.

---

## 2. Mathematical Guarantee of Directed Acyclic Graph (DAG) Topology

All analysis algorithms in this project (KP, BPKP, PKP, and SPLC) strictly require the citation network to be a **Directed Acyclic Graph (DAG)** without any directed cycles.

The synthetic datasets provided in this directory are **mathematically guaranteed to be valid DAGs** by construction, following the same fundamental acyclic design principles implemented in `generate_dag_source_heavy` (in `generate_algorithm_comparison.py`):

### Theoretical Principle (Strict Topological Ordering):
1. **Monotonic Index Ordering**: Every node is assigned an integer index $i \in \{0, 1, \dots, N-1\}$.
2. **Directional Invariant**: In citation networks, an edge flows from the cited document to the citing document:
   - **TDMA network**: Directed edge flows from `Abs` (cited patent) to `DocID` (citing patent).
   - **PubMed network**: Directed edge flows from `Target` (cited paper) to `Source` (citing paper).
3. **No-Backward-Edge Guarantee**: Every citation edge connects an earlier node $j$ to a later node $i$, strictly satisfying:
   $$j < i$$
4. **Acyclicity Proof**: Because every directed edge increases the topological index ($j \to i$ with $j < i$), any directed path $v_1 \to v_2 \to \cdots \to v_k$ must satisfy:
   $$\text{index}(v_1) < \text{index}(v_2) < \cdots < \text{index}(v_k)$$
   For a cycle to exist, a node would have to reach itself ($v_k = v_1$), implying $\text{index}(v_1) < \text{index}(v_1)$, which is a logical contradiction. Hence, **directed cycles are strictly impossible**.

---

## 3. Dataset Schemas & Properties

| Dataset File | Primary Role | Schema Columns | Topological Nodes | Topological Edges | WCC Count |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`TDMA_synthetic.csv`**<br>(and `TDMA_ALL.csv`) | USPTO Patent Citation Network Demo | `DocID`, `Abs`, `PubData` | 1,500 | 4,468 | 1 |
| **`Pubmed-Diabetes_synthetic.csv`**<br>(and `Pubmed-Diabetes.csv`) | PubMed Scientific Citation Network Demo | `Source`, `Target` | 1,500 | 4,483 | 1 |

- **`DocID` / `Source`**: Identifier of the citing patent or publication.
- **`Abs` / `Target`**: Identifier of the cited predecessor.
- **`PubData`**: Publication year of `DocID` (spans 1995 to 2024, monotonically non-decreasing with respect to topological index to reflect temporal causality).
- **Single Weakly Connected Component (WCC = 1)**: Guaranteed by connecting every node $i \ge 1$ to an earlier predecessor, eliminating disconnected isolated components.

---

## 4. How the Synthetic Datasets Were Generated

The synthetic datasets were generated using the companion script `generate_synthetic_datasets.py` located in this directory:

```bash
# Re-generate synthetic datasets and verify DAG / WCC properties
python3 Dataset/generate_synthetic_datasets.py
```

### Generation Algorithm:
1. **Node & Chronological Assignment**: 
   - Assign $N = 1,500$ nodes with formatted identifier strings.
   - For TDMA, assign publication years linearly spanning 1995 to 2024.
2. **Backbone Construction (Ensuring Single WCC)**:
   - For every node $i \in \{1, \dots, N-1\}$, sample a predecessor $j \in \{\max(0, i-10), \dots, i-1\}$ and add a directed edge $j \to i$.
   - This ensures the entire graph is weakly connected ($\text{WCC} = 1$) without isolated subgraphs.
3. **Citation Density Augmentation**:
   - For each node $i$, sample 1 to 3 additional citations from candidates in an earlier temporal/index window $[i-120, i-1]$ published on or before the citing node's year.
4. **Automated Verification**:
   - Automated assertions verify `nx.is_directed_acyclic_graph(G) == True` and `nx.number_weakly_connected_components(G) == 1` before writing output CSVs.
