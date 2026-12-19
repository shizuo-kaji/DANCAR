# Curated Public Benchmark Datasets

All datasets in this directory consist exclusively of synthetic mathematical graphs, public historical genealogy indices, or anonymized integer node IDs from established open benchmarks used in the ICML 2020 paper:

| File | Nodes $\|V\|$ | Directed Edges $\|E\|$ | Description |
|---|---:|---:|---|
| `uk.csv` | 8 | 10 | Small directed acyclic graph (DAG) used in the original toy example comparing DANCAR and Disk Embedding. |
| `circle.csv` | 8 | 8 | Directed 8-cycle ($0 \to 1 \to \dots \to 7 \to 0$). |
| `path_plus_cycle.csv` | 9 | 9 | Directed 5-cycle with an outgoing 4-edge path (Paper Figure 10, top). |
| `cycle_plus_cycle.csv` | 9 | 10 | Same 9-node graph with the single feedback edge $(8, 2)$ added (Paper Figure 10, bottom). |
| `tokugawa.csv` | 73 | 73 | Historical lineage DAG (integer node indices `0..72`). |
| `a5.csv` | 718 | 5,370 | Algebraic subgroup/coset relation digraph (`node IDs 2..719`). |
| `twitter_1000.csv` | 1,000 | 1,972 | Weakly connected 1,000-node anonymized subgraph sampled from SNAP `twitter-2010` (Paper Section 4 / Figure 11). |
| `wordnet_noun_closure.csv.gz` | 82,076 | 660,846 | Largest weakly connected component of the transitive noun closure of Princeton WordNet 3.0 with root removed (Paper Section 5 / Table 2, 100% reconstruction benchmark). |
| `wordnet_noun_closure_train50.csv.gz` | 82,076 | 330,424 | Random 50% edge subset of `wordnet_noun_closure.csv.gz` for the link prediction benchmark (Paper Section 5 / Table 2). |

## Input File Format

`dancar.load_graph` accepts plain or `.gz`-compressed CSV / whitespace text files (both directed chains `v0,v1,v2,...` and edge pairs `u,v`), as well as Pajek `.net` files.
