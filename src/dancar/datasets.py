"""Curated public benchmark loaders and deterministic synthetic directed graph generators."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .graph import DirectedGraph, load_graph


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    filename: str
    n_nodes: int
    n_edges: int
    description: str


_DATASETS: dict[str, DatasetInfo] = {
    "uk": DatasetInfo(
        name="uk",
        filename="uk.csv",
        n_nodes=8,
        n_edges=10,
        description="8-node toy DAG comparing DANCAR and Disk Embedding.",
    ),
    "circle": DatasetInfo(
        name="circle",
        filename="circle.csv",
        n_nodes=8,
        n_edges=8,
        description="Directed 8-cycle (0 -> 1 -> ... -> 7 -> 0).",
    ),
    "path_plus_cycle": DatasetInfo(
        name="path_plus_cycle",
        filename="path_plus_cycle.csv",
        n_nodes=9,
        n_edges=9,
        description="5-cycle with outgoing 4-node path (Paper Figure 10, top).",
    ),
    "cycle_plus_cycle": DatasetInfo(
        name="cycle_plus_cycle",
        filename="cycle_plus_cycle.csv",
        n_nodes=9,
        n_edges=10,
        description="path_plus_cycle plus feedback edge (8, 2) (Paper Figure 10, bottom).",
    ),
    "tokugawa": DatasetInfo(
        name="tokugawa",
        filename="tokugawa.csv",
        n_nodes=73,
        n_edges=73,
        description="73-node historical lineage DAG.",
    ),
    "a5": DatasetInfo(
        name="a5",
        filename="a5.csv",
        n_nodes=718,
        n_edges=5370,
        description="718-node algebraic relation digraph (vertex IDs 2..719).",
    ),
    "twitter_1000": DatasetInfo(
        name="twitter_1000",
        filename="twitter_1000.csv",
        n_nodes=1000,
        n_edges=1972,
        description="1,000-node anonymized SNAP Twitter subgraph (Paper Section 4 / Figure 11).",
    ),
    "wordnet": DatasetInfo(
        name="wordnet",
        filename="wordnet_noun_closure.csv.gz",
        n_nodes=82076,
        n_edges=660846,
        description="WordNet 3.0 noun transitive closure without root (Paper Section 5 / Table 2).",
    ),
    "wordnet_train50": DatasetInfo(
        name="wordnet_train50",
        filename="wordnet_noun_closure_train50.csv.gz",
        n_nodes=82076,
        n_edges=330424,
        description="WordNet 50% training edge split for link prediction (Paper Section 5 / Table 2).",
    ),
}


def _repo_data_dir() -> Path:
    # Look relative to repository layout: <repo>/src/dancar/datasets.py -> <repo>/data
    cand = Path(__file__).resolve().parents[2] / "data"
    if cand.is_dir():
        return cand
    cwd_cand = Path.cwd() / "data"
    if cwd_cand.is_dir():
        return cwd_cand
    raise FileNotFoundError(
        "Could not locate repository 'data/' directory. Pass an explicit file path to load_graph()."
    )


def list_datasets() -> list[DatasetInfo]:
    """Return metadata for all bundled public benchmark datasets."""
    return list(_DATASETS.values())


def dataset_path(name: str, data_dir: str | Path | None = None) -> Path:
    key = name.strip().lower()
    if key not in _DATASETS:
        valid = ", ".join(sorted(_DATASETS))
        raise KeyError(f"Unknown dataset {name!r}. Available datasets: {valid}")
    base = Path(data_dir) if data_dir is not None else _repo_data_dir()
    p = base / _DATASETS[key].filename
    if not p.is_file():
        raise FileNotFoundError(f"Dataset file not found at {p}.")
    return p


def load_dataset(name: str, data_dir: str | Path | None = None) -> DirectedGraph:
    """Load a named benchmark dataset into a ``DirectedGraph``."""
    key = name.strip().lower()
    p = dataset_path(key, data_dir=data_dir)
    if key == "wordnet_train50":
        return load_graph(p, nodes=tuple(range(82076)))
    return load_graph(p)


def directed_cycle_graph(n_nodes: int = 3) -> DirectedGraph:
    """Generate a simple directed cycle :math:`0 \\to 1 \\to \\dots \\to (n-1) \\to 0` (Paper Fig. 6)."""
    if n_nodes < 2:
        raise ValueError("directed_cycle_graph requires n_nodes >= 2.")
    edges = [(i, (i + 1) % n_nodes) for i in range(n_nodes)]
    return DirectedGraph.from_edgelist(edges, nodes=tuple(range(n_nodes)))


def non_transitive_triplet_graph(variant: str = "chain") -> DirectedGraph:
    """Generate the 3-node relational structures from Paper Figure 4.

    Parameters
    ----------
    variant :
        ``"chain"`` (:math:`A \\to B \\to C` without :math:`A \\to C`),
        ``"transitive"`` (:math:`A \\to B \\to C` and :math:`A \\to C`),
        or ``"cycle"`` (:math:`A \\to B \\to C \\to A`).
    """
    nodes = ("A", "B", "C")
    if variant == "chain":
        return DirectedGraph.from_edgelist([("A", "B"), ("B", "C")], nodes=nodes)
    if variant == "transitive":
        return DirectedGraph.from_edgelist([("A", "B"), ("B", "C"), ("A", "C")], nodes=nodes)
    if variant == "cycle":
        return DirectedGraph.from_edgelist([("A", "B"), ("B", "C"), ("C", "A")], nodes=nodes)
    raise ValueError(f"Unknown variant {variant!r}; choose 'chain', 'transitive', or 'cycle'.")


def balanced_tree_graph(branching: int = 3, depth: int = 3) -> DirectedGraph:
    """Generate a perfect rooted directed ``branching``-ary out-tree of given ``depth`` (Paper Fig. 7)."""
    if branching < 1 or depth < 0:
        raise ValueError("Require branching >= 1 and depth >= 0.")
    edges: list[tuple[int, int]] = []
    nxt = 1
    frontier = [0]
    for _ in range(depth):
        next_frontier: list[int] = []
        for u in frontier:
            for _ in range(branching):
                v = nxt
                nxt += 1
                edges.append((u, v))
                next_frontier.append(v)
        frontier = next_frontier
    return DirectedGraph.from_edgelist(edges, nodes=tuple(range(nxt)))


def figure10_pair() -> tuple[DirectedGraph, DirectedGraph]:
    """Return ``(path_plus_cycle, cycle_plus_cycle)`` from Paper Figure 10 deterministically."""
    base_edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 8),
    ]
    nodes = tuple(range(9))
    g1 = DirectedGraph.from_edgelist(base_edges, nodes=nodes)
    g2 = DirectedGraph.from_edgelist(base_edges + [(8, 2)], nodes=nodes)
    return g1, g2


def random_dag(
    n_nodes: int = 20,
    edge_prob: float = 0.25,
    *,
    ensure_weakly_connected: bool = True,
    seed: int = 42,
) -> DirectedGraph:
    """Generate a deterministic random directed acyclic graph on ``0..n_nodes-1``."""
    if n_nodes < 2:
        raise ValueError("random_dag requires n_nodes >= 2.")
    if not (0.0 <= edge_prob <= 1.0):
        raise ValueError("edge_prob must lie in [0, 1].")
    rng = np.random.default_rng(seed)
    iu, iv = np.triu_indices(n_nodes, k=1)
    keep = rng.random(iu.size) < edge_prob
    pairs = set(zip(iu[keep].tolist(), iv[keep].tolist()))

    if ensure_weakly_connected:
        deg = np.zeros(n_nodes, dtype=np.int64)
        for u, v in pairs:
            deg[u] += 1
            deg[v] += 1
        for i in range(n_nodes):
            if deg[i] == 0:
                other = int(rng.choice([j for j in range(n_nodes) if j != i]))
                a, b = (i, other) if i < other else (other, i)
                pairs.add((a, b))
                deg[a] += 1
                deg[b] += 1

    return DirectedGraph.from_edgelist(sorted(pairs), nodes=tuple(range(n_nodes)))
