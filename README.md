# DANCAR: Disk-ANChor ARrangement for Directed Graph Embedding

PyTorch companion package and interactive web demo for:

> **Nested Subspace Arrangement for Representation of Relational Data**  
> Nozomi Hata\*, Shizuo Kaji\*, Akihiro Yoshida, and Katsuki Fujisawa (\*Equal contribution)  
> *Proceedings of the 37th International Conference on Machine Learning (ICML 2020)*, PMLR **119**, pp. 4127–4137, 2020.  
> Paper: https://proceedings.mlr.press/v119/hata20a.html

### Interactive Web Demo (GitHub Pages)

**[https://shizuo-kaji.github.io/DANCAR/](https://shizuo-kaji.github.io/DANCAR/)**

---

## Method Overview

![DANCAR End-to-End Scheme](docs/assets/scheme.svg)

A **Nested Subspace (NSS) arrangement** of depth $n$ in a metric space $(X, d)$ maps each entity $v \in V$ to an ascending chain of subspaces $A_1^v \subset A_2^v \subset \dots \subset A_n^v \subset X$, unifying distance-based embeddings, inner-product models, TransE, Poincaré embeddings, and Disk Embedding.

**DANCAR (Disk-ANChor ARrangement)** specializes the NSS framework to depth $n = 2$ in Euclidean space $X = \mathbb{R}^d$:
- Each vertex $v \in V$ is represented by an **anchor point** $x_v \in \mathbb{R}^d$ contained inside a **closed Euclidean ball** $D(c_v, r_v) \subset \mathbb{R}^d$ ($c_v \in \mathbb{R}^d, r_v > 0$).
- A directed edge $(u, v) \in E$ ($u \neq v$) is reconstructed if and only if $x_v \in D(c_u, r_u)$, i.e., $\|c_u - x_v\|_2 < r_u$.
- Because point-in-ball membership is **neither symmetric nor transitive**, DANCAR faithfully represents directed cycles ($0 \to 1 \to 2 \to 0$) and distinguishes non-transitive paths ($A \to B \to C$ without $A \to C$), whereas ball-inclusion methods such as Disk Embedding ($D(c_v, r_v) \subset D(c_u, r_u)$) can only represent partial orders (DAGs).
- By **Proposition 2**, every hyperbolic ball in the Poincaré ball $\mathbb{B}^d$ is an off-center Euclidean ball, so DANCAR emulates hyperbolic geometry using standard Euclidean norms.

### Improvements in v2.0 (PyTorch Modernization)

*(The original 2020 Chainer + MPI implementation is preserved on the `legacy-chainer` git branch.)*

- **PyTorch Core (`Python >= 3.10`)**: Replaces discontinued Chainer / ChainerUI / ChainerMN with a vectorized PyTorch module supporting automatic `cuda` / `mps` / `cpu` execution and smooth `softplus` radius parametrization (eliminating dead-ReLU radius clipping).
- **Exact GPU/CPU Non-Edge Sampling**: Samples negative pairs strictly from $E^c = \{(u, v) \in V \times V \mid u \neq v, (u, v) \notin E\}$ via device-resident lookup tables (small graphs) or `torch.searchsorted` rejection (large sparse graphs such as WordNet), avoiding false repulsive gradients on true edges and self-loops.
- **Scalable Exact Reconstruction**: Combines `scipy.spatial.cKDTree` ball queries ($d \le 8$) and blocked BLAS matrix norms with exact boundary refinement ($d > 8$), accelerating edge reconstruction by orders of magnitude over $O(|V|^2 d)$ Python loops.
- **Closed-Form Constructive Algorithms**: Implements both **Algorithm 1** (`embed_tree_exact`) and **Proposition 2** (`poincare_to_dancar`), which were theoretical results in the paper without reference code in v1.
- **Corrected Evaluation & Ranking Metrics**: Fixes an F1 denominator clamping bug in v1 `graphUtil.py` (`max(recall + precision, 1)`) and adds threshold-free link-prediction ranking metrics (`ROC-AUC` and `Average Precision / mAP`) via continuous signed containment margins $s(u, v) = r_u - \|c_u - x_v\|_2$.

---

## Installation

```bash
pip install -e .
# With pytest for running the test suite:
pip install -e ".[dev]"
```

---

## Command-Line Quickstart

```bash
# List bundled public benchmark datasets
dancar datasets

# 1. Fit 2D DANCAR on Paper Figure 10 (9 nodes, 10 edges) and save plots
dancar fit cycle_plus_cycle -d 2 -e 400 --margin 0.05 --plot -o outputs/fig10

# 2. Compare with Disk Embedding (DAG baseline) on the UK toy DAG
dancar fit uk --mode disk -d 2 -e 400 --margin 0.05 --plot -o outputs/uk_disk

# 3. Embed the 1,000-node Twitter subgraph in R^10 (reconstructs with F1 = 1.000 in ~3s on GPU)
dancar fit twitter_1000 -d 10 -e 900 --lambda-neg 80 --margin 0.02 -o outputs/twitter_10d

# 4. Visualize highest out-degree and in-degree hub neighborhoods (Paper Fig. 11 C & D)
dancar fit twitter_1000 -d 2 -e 900 --lambda-neg 60 --margin 0.05 --plot -o outputs/twitter_2d

# 5. WordNet noun closure reconstruction (82,076 nodes, 660,846 edges) & 50% link prediction
dancar fit wordnet -d 20 -e 300 --batch-pos 10000 --batch-neg 100000 --lambda-neg 20 -o outputs/wordnet_20d
dancar fit wordnet_train50 -val wordnet -d 10 -e 300 --batch-pos 10000 --batch-neg 100000 --lambda-neg 100 -o outputs/wordnet_lp10d

# 6. Exact O(|V|) R^2 tree embedding (Algorithm 1) & local interactive web demo server
dancar tree my_tree.csv --plot -o outputs/tree
dancar serve --port 8765
```

---

## Python API Quickstart

```python
import dancar

# Load a bundled dataset or any .csv / .csv.gz / .net file (arbitrary int or string node labels)
graph = dancar.load_dataset("cycle_plus_cycle")

# Train a 2D DANCAR arrangement
result = dancar.fit_dancar(
    graph,
    dancar.DANCARConfig(dim=2, epochs=400, margin=0.05, learning_rate=0.05, seed=7),
)
print(f"F1 = {result.metrics.f1:.4f} (FP={result.metrics.fp}, FN={result.metrics.fn})")

# Reconstruct directed graph & save figures / coordinates
rec_graph = result.arrangement.reconstruct_graph()
result.arrangement.save_csv("outputs/arrangement.csv")
dancar.plot_arrangement(result.arrangement, graph, out_path="outputs/arrangement.png", show_edges=True)

# Constructive Proposition 1 (Algorithm 1): Exact R^2 embedding of a perfect ternary tree (depth 5, 364 nodes)
tree = dancar.balanced_tree_graph(branching=3, depth=5)
tree_arr = dancar.embed_tree_exact(tree)
assert dancar.evaluate_reconstruction(tree, tree_arr).f1 == 1.0
```

---

## Open Data Guarantee

All datasets distributed in [`data/`](data/README.md) are public or synthetic benchmarks containing integer or symbolic vertex labels only:
- Synthetic and mathematical digraphs: `uk.csv`, `circle.csv`, `path_plus_cycle.csv` and `cycle_plus_cycle.csv` (Paper Figure 10), and `a5.csv`.
- Public historical genealogy DAG: `tokugawa.csv`.
- Established open research benchmarks cited in the ICML 2020 paper: `twitter_1000.csv` (anonymized 1,000-node subgraph sampled from SNAP `twitter-2010`) and `wordnet_noun_closure.csv.gz` / `wordnet_noun_closure_train50.csv.gz` (integer-indexed transitive noun closure of Princeton WordNet 3.0).

---

## Citation

Hata, N., Kaji, S., Yoshida, A., & Fujisawa, K. (2020). Nested Subspace Arrangement for Representation of Relational Data. *Proceedings of the 37th International Conference on Machine Learning (ICML 2020)*, *Proceedings of Machine Learning Research* (PMLR), **119**, 4127–4137. https://proceedings.mlr.press/v119/hata20a.html

```bibtex
@inproceedings{hata2020nested,
  title     = {Nested Subspace Arrangement for Representation of Relational Data},
  author    = {Hata, Nozomi and Kaji, Shizuo and Yoshida, Akihiro and Fujisawa, Katsuki},
  booktitle = {Proceedings of the 37th International Conference on Machine Learning},
  pages     = {4127--4137},
  year      = {2020},
  volume    = {119},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v119/hata20a.html}
}
```

---

## Acknowledgments & License

This research was supported by the Japan Science and Technology Agency (JST) Core Research for Evolutionary Science and Technology (CREST), the JST Center of Innovation Science and Technology based Radical Innovation and Entrepreneurship Program (COI Program), and JSPS KAKENHI Grant No. JP16H01707.

Consolidation and PyTorch modernization of the research codebase, documentation, and interactive GitHub Pages visualization were carried out with the assistance of Google Gemini. Released under the [MIT License](LICENSE).
