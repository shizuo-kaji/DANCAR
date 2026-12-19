"""Directed graph container and flexible file I/O (CSV chains, edge lists, Pajek .net)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import gzip
from pathlib import Path
from typing import Iterable, Sequence, TextIO

import networkx as nx
import numpy as np

NodeLabel = int | str


def _open_text(path: str | Path, mode: str = "rt") -> TextIO:
    p = Path(path)
    if p.suffix.lower() == ".gz":
        return gzip.open(p, mode, encoding="utf-8")
    return open(p, mode, encoding="utf-8")


def _parse_token(tok: str) -> NodeLabel:
    t = tok.strip().strip('"').strip("'")
    try:
        return int(t)
    except ValueError:
        return t


def _sort_key(node: NodeLabel) -> tuple[int, int | str]:
    if isinstance(node, int):
        return (0, node)
    return (1, node)


@dataclass(frozen=True)
class DirectedGraph:
    """Simple directed graph with deterministic contiguous indexing ``0..n_nodes-1``.

    Parameters
    ----------
    nodes :
        Ordered tuple of unique original node labels (length ``N``).
    edges :
        Integer array of shape ``(E, 2)`` and dtype ``int64`` containing
        contiguous 0-based vertex indices ``(u_idx, v_idx)`` with ``u_idx != v_idx``,
        sorted lexicographically and deduplicated.
    """

    nodes: tuple[NodeLabel, ...]
    edges: np.ndarray
    node_to_idx: dict[NodeLabel, int] = field(init=False, repr=False)
    _edge_keys: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("Node labels in DirectedGraph.nodes must be unique.")

        n = len(self.nodes)
        mapping = {label: i for i, label in enumerate(self.nodes)}
        object.__setattr__(self, "node_to_idx", mapping)

        arr = np.asarray(self.edges, dtype=np.int64)
        if arr.size == 0:
            arr = np.empty((0, 2), dtype=np.int64)
        else:
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError(f"edges must have shape (E, 2), got {arr.shape}.")
            if np.any(arr < 0) or np.any(arr >= n):
                raise ValueError(f"Edge indices out of bounds for n_nodes={n}.")
            non_self = arr[:, 0] != arr[:, 1]
            arr = arr[non_self]
            if arr.shape[0] > 0:
                keys = arr[:, 0] * max(n, 1) + arr[:, 1]
                _, unique_idx = np.unique(keys, return_index=True)
                arr = arr[unique_idx]
            else:
                arr = np.empty((0, 2), dtype=np.int64)

        arr.flags.writeable = False
        edge_keys = (
            arr[:, 0] * max(n, 1) + arr[:, 1]
            if arr.shape[0] > 0
            else np.empty((0,), dtype=np.int64)
        )
        edge_keys.flags.writeable = False
        object.__setattr__(self, "edges", arr)
        object.__setattr__(self, "_edge_keys", edge_keys)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])

    @property
    def density(self) -> float:
        n = self.n_nodes
        denom = n * (n - 1)
        return float(self.n_edges / denom) if denom > 0 else 0.0

    @property
    def edge_keys(self) -> np.ndarray:
        """Sorted 1D int64 keys ``u * n_nodes + v`` for fast vectorized lookup."""
        return self._edge_keys

    def has_edges_indexed(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Vectorized membership query for index arrays ``u`` and ``v``."""
        u_arr = np.asarray(u, dtype=np.int64)
        v_arr = np.asarray(v, dtype=np.int64)
        if self.n_edges == 0:
            return np.zeros(np.broadcast_shapes(u_arr.shape, v_arr.shape), dtype=bool)
        keys = u_arr * self.n_nodes + v_arr
        pos = np.searchsorted(self._edge_keys, keys)
        pos_clipped = np.clip(pos, 0, self.n_edges - 1)
        return (pos < self.n_edges) & (self._edge_keys[pos_clipped] == keys)

    def out_degrees(self) -> np.ndarray:
        if self.n_nodes == 0:
            return np.empty((0,), dtype=np.int64)
        if self.n_edges == 0:
            return np.zeros(self.n_nodes, dtype=np.int64)
        return np.bincount(self.edges[:, 0], minlength=self.n_nodes).astype(np.int64)

    def in_degrees(self) -> np.ndarray:
        if self.n_nodes == 0:
            return np.empty((0,), dtype=np.int64)
        if self.n_edges == 0:
            return np.zeros(self.n_nodes, dtype=np.int64)
        return np.bincount(self.edges[:, 1], minlength=self.n_nodes).astype(np.int64)

    def adjacency_lists(self) -> list[list[int]]:
        adj: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for u, v in self.edges.tolist():
            adj[u].append(v)
        return adj

    def predecessor_lists(self) -> list[list[int]]:
        pred: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for u, v in self.edges.tolist():
            pred[v].append(u)
        return pred

    def labeled_edges(self) -> list[tuple[NodeLabel, NodeLabel]]:
        return [(self.nodes[u], self.nodes[v]) for u, v in self.edges.tolist()]

    def transitive_closure(self) -> DirectedGraph:
        """Compute the strict reachability (transitive closure) digraph."""
        adj = self.adjacency_lists()
        closure_pairs: list[tuple[int, int]] = []
        for src in range(self.n_nodes):
            visited = bytearray(self.n_nodes)
            visited[src] = 1
            q = deque(adj[src])
            for nxt in adj[src]:
                visited[nxt] = 1
            while q:
                curr = q.popleft()
                closure_pairs.append((src, curr))
                for nxt in adj[curr]:
                    if not visited[nxt]:
                        visited[nxt] = 1
                        q.append(nxt)
        edge_arr = (
            np.asarray(closure_pairs, dtype=np.int64)
            if closure_pairs
            else np.empty((0, 2), dtype=np.int64)
        )
        return DirectedGraph(nodes=self.nodes, edges=edge_arr)

    def train_test_split(
        self,
        test_fraction: float = 0.5,
        seed: int = 42,
    ) -> tuple[DirectedGraph, np.ndarray]:
        """Split edges into a training ``DirectedGraph`` (preserving all nodes) and ``test_edges``."""
        if not (0.0 < test_fraction < 1.0):
            raise ValueError("test_fraction must lie strictly between 0 and 1.")
        rng = np.random.default_rng(seed)
        m = self.n_edges
        perm = rng.permutation(m)
        n_test = int(round(m * test_fraction))
        n_test = min(max(n_test, 1), max(m - 1, 0)) if m >= 2 else 0
        test_idx = np.sort(perm[:n_test])
        train_idx = np.sort(perm[n_test:])
        train_graph = DirectedGraph(nodes=self.nodes, edges=self.edges[train_idx])
        return train_graph, self.edges[test_idx].copy()

    def to_networkx(self, use_labels: bool = False) -> nx.DiGraph:
        g = nx.DiGraph()
        if use_labels:
            g.add_nodes_from(self.nodes)
            g.add_edges_from(self.labeled_edges())
        else:
            g.add_nodes_from(range(self.n_nodes))
            g.add_edges_from(self.edges.tolist())
        return g

    @classmethod
    def from_edgelist(
        cls,
        edges: Iterable[Sequence[NodeLabel]],
        nodes: Sequence[NodeLabel] | None = None,
    ) -> DirectedGraph:
        raw_pairs: list[tuple[NodeLabel, NodeLabel]] = []
        discovered: set[NodeLabel] = set()
        for pair in edges:
            if len(pair) != 2:
                raise ValueError(f"Expected 2-tuple edge, got {pair!r}.")
            u, v = pair[0], pair[1]
            discovered.add(u)
            discovered.add(v)
            if u != v:
                raw_pairs.append((u, v))

        if nodes is not None:
            ordered_nodes = tuple(nodes)
            missing = discovered - set(ordered_nodes)
            if missing:
                ordered_nodes = ordered_nodes + tuple(sorted(missing, key=_sort_key))
        else:
            ordered_nodes = tuple(sorted(discovered, key=_sort_key))

        idx_map = {n: i for i, n in enumerate(ordered_nodes)}
        idx_edges = (
            np.asarray([(idx_map[u], idx_map[v]) for u, v in raw_pairs], dtype=np.int64)
            if raw_pairs
            else np.empty((0, 2), dtype=np.int64)
        )
        return cls(nodes=ordered_nodes, edges=idx_edges)

    @classmethod
    def from_networkx(cls, graph: nx.DiGraph) -> DirectedGraph:
        if not graph.is_directed():
            raise ValueError("Expected a directed NetworkX DiGraph.")
        ordered_nodes = tuple(sorted(graph.nodes(), key=_sort_key))
        return cls.from_edgelist(graph.edges(), nodes=ordered_nodes)


def _load_pajek(lines: Iterable[str]) -> DirectedGraph:
    section: str | None = None
    id_to_label: dict[int, NodeLabel] = {}
    ordered_labels: list[NodeLabel] = []
    raw_pairs: list[tuple[NodeLabel, NodeLabel]] = []

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("%") or line.startswith("#"):
            continue
        low = line.lower()
        if low.startswith("*vertices"):
            section = "vertices"
            continue
        if low.startswith("*arcs"):
            section = "arcs"
            continue
        if low.startswith("*edges"):
            section = "edges"
            continue

        parts = line.split()
        if section == "vertices":
            vid = int(parts[0])
            label: NodeLabel = _parse_token(parts[1]) if len(parts) >= 2 else vid
            if label in id_to_label.values():
                label = vid
            id_to_label[vid] = label
            ordered_labels.append(label)
        elif section in ("arcs", "edges") and len(parts) >= 2:
            u_id, v_id = int(parts[0]), int(parts[1])
            u = id_to_label.get(u_id, u_id)
            v = id_to_label.get(v_id, v_id)
            if u != v:
                raw_pairs.append((u, v))
                if section == "edges":
                    raw_pairs.append((v, u))

    return DirectedGraph.from_edgelist(raw_pairs, nodes=ordered_labels or None)


def load_graph(
    path: str | Path,
    nodes: Sequence[NodeLabel] | None = None,
) -> DirectedGraph:
    """Load a directed graph from CSV chain/edge list (`.csv`, `.txt`, `.gz`) or Pajek `.net`.

    Each non-empty line in CSV/text format represents either a single directed edge ``u,v``
    or a directed chain ``v_0,v_1,...,v_k`` expanding to edges ``(v_0, v_1), ..., (v_{k-1}, v_k)``.
    Isolated vertices on single-token lines are preserved.
    """
    p = Path(path)
    name_lower = p.name.lower()
    is_net = name_lower.endswith(".net") or name_lower.endswith(".net.gz")

    with _open_text(p, "rt") as fh:
        if is_net:
            return _load_pajek(fh)

        first_peek: list[str] = []
        for raw in fh:
            s = raw.strip()
            if not s or s.startswith("#") or s.startswith("%"):
                continue
            first_peek.append(s)
            break

        if first_peek and first_peek[0].lower().startswith("*vertices"):
            def _chained() -> Iterable[str]:
                yield from first_peek
                yield from fh
            return _load_pajek(_chained())

        discovered: set[NodeLabel] = set()
        raw_pairs: list[tuple[NodeLabel, NodeLabel]] = []

        def _process_line(s: str, is_first: bool = False) -> None:
            sep = "," if "," in s else None
            tokens = [tok.strip() for tok in (s.split(",") if sep else s.split()) if tok.strip()]
            if not tokens:
                return
            if is_first and len(tokens) >= 2:
                low_pair = (tokens[0].lower(), tokens[1].lower())
                if low_pair in {("source", "target"), ("src", "dst"), ("u", "v"), ("from", "to"), ("head", "tail")}:
                    return
            parsed = [_parse_token(t) for t in tokens]
            for item in parsed:
                discovered.add(item)
            for a, b in zip(parsed, parsed[1:]):
                if a != b:
                    raw_pairs.append((a, b))

        if first_peek:
            _process_line(first_peek[0], is_first=True)
        for raw in fh:
            s = raw.strip()
            if not s or s.startswith("#") or s.startswith("%"):
                continue
            _process_line(s, is_first=False)

    all_nodes = tuple(nodes) if nodes is not None else tuple(sorted(discovered, key=_sort_key))
    return DirectedGraph.from_edgelist(raw_pairs, nodes=all_nodes)


def save_graph(
    graph: DirectedGraph,
    path: str | Path,
    use_labels: bool = True,
) -> None:
    """Save directed graph edges as ``u,v`` CSV (or ``.csv.gz``)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _open_text(p, "wt") as fh:
        if use_labels:
            for u, v in graph.edges.tolist():
                fh.write(f"{graph.nodes[u]},{graph.nodes[v]}\n")
        else:
            for u, v in graph.edges.tolist():
                fh.write(f"{u},{v}\n")
