# Potential Knowledge Persistence

This is the official open-source repository for the paper:  
**"Potential knowledge persistence: Fast algorithm and its applications."**  
*Zhi-Chong Peng, Hao-Yu Tsai, Scott C.-H. Huang, Hsiao-Chun Wu and Chi-Yo Huang.* (IEEE Transactions on Knowledge and Data Engineering)

This project contains tools and algorithms for analyzing patent citation networks, particularly focusing on calculating genetic knowledge persistence measurement (KP), potential knowledge persistence (PKP), backward-propagation knowledge persistence (BPKP), and Search Path Link Count (SPLC).

## Datasets

This project utilizes two primary datasets for evaluating the algorithms:

1. **TDMA Patent-Citation Network (Real-World Technological Data)**  
   Obtained by searching the United States Patent and Trademark Office (USPTO) database for granted patents containing the keyword "TDMA" up to 2010. The Largest Connected Component (LCC) is retained as a Directed Acyclic Graph (DAG) for topological analysis. The final network consists of 14,681 nodes and 41,721 edges.

2. **PubMed Publications (Scientific Data)**  
   Based on the LINQS diabetes dataset, comprising 19,717 publications. To ensure a valid DAG for Main Path Analysis (MPA), a tiny fraction (<0.04%) of cyclic edges were removed. The final network consists of 19,717 nodes and 44,324 edges.

> [!IMPORTANT]
> **Notice regarding Dataset Availability and Intellectual Property (IP):**  
> Due to intellectual property, copyright, and licensing restrictions associated with the proprietary patent and publication databases, the raw, full real-world datasets cannot be publicly distributed in this repository.  
> To demonstrate the methodology and verify code execution, the `./Dataset/` directory provides **synthetic demonstration datasets** (`TDMA_synthetic.csv` and `Pubmed-Diabetes_synthetic.csv`) created with the exact schema and topological characteristics of the original networks.  
> **Please note that all experimental results, metrics, and trajectories reported in this repository (under `./Result/` and `./Fig/`) were precomputed and generated using the authentic full datasets described in the paper.**

## Project Structure

- **`main_functions.py`**  
  Contains the core algorithms and utility functions for the project. This includes graph layer computation (`compute_layers`), genetic knowledge persistence measurement (`compute_kp`), backward-propagation knowledge persistence algorithm (`compute_backpropagation_kp`), potential knowledge persistence algorithm (`compute_potential_kp`), subgraph extraction (`get_subgraph_by_year`), shortest-extra-path connected subgraph augmentation (`ensure_weakly_connected_subgraph`), SPLC algorithms (`compute_splc`, `compute_splc_dp`), and various other network evaluation functions.

- **`generate_algorithm_comparison.py`** (Table I)
  A script that generates synthetic random DAGs of varying scales and extracts the 2010 TDMA sub-network to benchmark the execution speed and numerical differences (absolute and relative error) between the original GKPM algorithm and the optimized Backward-Propagation KP (BPKP) algorithm.
  *Output: `./Result/metrics/algorithm_comparison_results.csv`*

- **`generate_spearman.py`** & **`plot_spearman.py`** (Fig 6)
  Scripts to compute and visualize the Spearman Rank Correlation across different gaps and time periods.
  *Output: `./Result/metrics/spearman_gap_period_avg.csv` & `./Fig/{Dataset}/spearman_gap_period_avg.png`*

- **`generate_subgraph_eigen.py`**, **`generate_top10_centrality.py`**, & **`plot_eigenvector_gap.py`** (Fig 7)
  Scripts dedicated to computing subgraph eigenvector centralities across periods, identifying the Top-10% future central nodes, and plotting the centrality gap comparisons (Middle vs. Late period).
  *Output: `./Result/{Dataset}/subgraph_eigen/`, `./Result/metrics/top10_future_eigen_centrality.csv`, & `./Fig/eigenvector_gap_middlelate_top10.png`*

- **`generate_trajectories.py`**, **`generate_centralities.py`**, & **`evaluate_metrics.py`** (Table II)
  Scripts to trace the main path trajectories, calculate the major network centralities, and evaluate and plot a 2x5 performance subplot of average metrics (Node Count, Number of Seeds, Avg Cited Freq, etc.).
  *Output: `./Result/{Dataset}/trajectories/`, `./Result/{Dataset}/centralities/`, & `./Fig/{Dataset}/2x5_metrics_subplot.png`*

- **`plot_gp_sensitivity.py`** (Fig 8)
  Dedicated script to plot the sensitivity analysis of the GP (Genetic Knowledge Persistence) threshold parameter across multiple network metrics.
  *Output: `./Fig/{Dataset}/Sensitivity/GP/`*

- **`plot_lp_sensitivity.py`** (Fig 9)
  Dedicated script to plot the sensitivity analysis of the LP (Potential Knowledge Persistence) threshold parameter across multiple network metrics.
  *Output: `./Fig/{Dataset}/Sensitivity/LP/`*

## Setup & Requirements

- Python 3.8+
- [NetworkX](https://networkx.org/)
- [Pandas](https://pandas.pydata.org/)
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)
- [SciPy](https://scipy.org/)

You can install dependencies using pip:
```bash
pip install networkx pandas numpy matplotlib scipy
```

## Dataset Directory Structure

The scripts expect datasets and results to be stored in the `./Dataset/` and `./Result/` directories respectively. 
The synthetic demonstration datasets are provided at:
- **TDMA Synthetic Dataset**: `./Dataset/TDMA_synthetic.csv` (and `./Dataset/TDMA_ALL.csv`)
- **PubMed Synthetic Dataset**: `./Dataset/Pubmed-Diabetes_synthetic.csv` (and `./Dataset/Pubmed-Diabetes.csv`)

## Usage

You can run the individual analysis and plotting scripts directly from the terminal. 
Be sure to specify the `--dataset` argument (either `TDMA` or `PubMed`) when executing the main pipeline.

```bash
# 1. Benchmark GKPM and BPKP Algorithm Speed and Numerical Difference (Table I)
python3 generate_algorithm_comparison.py

# 2. Generate and Plot Spearman Rank Correlation (Fig 6)
python3 generate_spearman.py --dataset TDMA
python3 plot_spearman.py

# 3. Compute Subgraph Eigenvectors and Plot Top-10% Centrality Gap (Fig 7)
python3 generate_subgraph_eigen.py --dataset TDMA
python3 generate_top10_centrality.py --dataset TDMA
python3 plot_eigenvector_gap.py

# 4. Generate Trajectories, Centralities, and Evaluate Metrics (Table II)
python3 generate_trajectories.py --dataset TDMA
python3 generate_centralities.py --dataset TDMA
python3 evaluate_metrics.py --dataset TDMA

# 5. Plot GP Threshold Sensitivity Analysis (Fig 8)
python3 plot_gp_sensitivity.py --dataset TDMA

# 6. Plot LP Threshold Sensitivity Analysis (Fig 9)
python3 plot_lp_sensitivity.py --dataset TDMA
```

## Note on Randomness (Non-determinism)
This project preserves the original behavior of the algorithms, which includes **unstable sorting and random tie-breaking** during graph traversal and metric calculations (e.g. Pandas `quicksort` during SPLC edge thresholding, and NetworkX dictionary traversal for shortest cross-component paths). 
As a result, if you run `generate_trajectories.py` again, your generated node subsets and metrics may fluctuate slightly. 

## References
The baseline algorithms (KP and SPLC) are derived from:
- **KP (Knowledge Persistence):** H. Park and C. L. Magee, "Tracing technological development trajectories: A genetic knowledge persistence-based main path approach," *PLOS One*, vol. 12, no. 1, pp. 1–18, January 2017.
- **SPLC (Search Path Link Count):** N. P. Hummon and P. Dereian, "Connectivity in a citation network: The development of DNA theory," *Social Networks*, vol. 11, no. 1, pp. 39–63, March 1989.

