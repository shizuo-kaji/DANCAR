"""Arrangement dataclass representing DANCAR and Disk Embedding geometries."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from .graph import DirectedGraph, NodeLabel
from .reconstruct import reconstruct_edges


@dataclass
class Arrangement:
    """Euclidean Nested Subspace Arrangement of depth 2 (DANCAR) or depth 1 (Disk Embedding).

    Each node :math:`v \\in V` is mapped to an anchor point :math:`x_v \\in \\mathbb{R}^d`
    and a closed Euclidean ball :math:`D(c_v, r_v) \\subset \\mathbb{R}^d`.
    """

    centers: np.ndarray
    radii: np.ndarray
    anchors: np.ndarray
    dag_factor: float = 0.0
    nodes: tuple[NodeLabel, ...] | None = None

    def __post_init__(self) -> None:
        c = np.asarray(self.centers, dtype=np.float64)
        r = np.asarray(self.radii, dtype=np.float64)
        x = np.asarray(self.anchors, dtype=np.float64)

        if c.ndim != 2:
            raise ValueError(f"centers must be a 2D array (N, d), got shape {c.shape}.")
        n, _ = c.shape
        if x.shape != c.shape:
            raise ValueError(f"anchors shape {x.shape} does not match centers shape {c.shape}.")
        if r.shape != (n,):
            raise ValueError(f"radii must have shape ({n},), got {r.shape}.")
        if np.any(r <= 0):
            raise ValueError("All disk radii in Arrangement must be strictly positive.")

        if self.nodes is None:
            nodes_tuple: tuple[NodeLabel, ...] = tuple(range(n))
        else:
            nodes_tuple = tuple(self.nodes)
            if len(nodes_tuple) != n:
                raise ValueError(f"len(nodes)={len(nodes_tuple)} does not match n_nodes={n}.")

        self.centers = c
        self.radii = r
        self.anchors = x
        self.dag_factor = float(self.dag_factor)
        self.nodes = nodes_tuple

    @property
    def n_nodes(self) -> int:
        return int(self.centers.shape[0])

    @property
    def dim(self) -> int:
        return int(self.centers.shape[1])

    @property
    def is_disk_embedding(self) -> bool:
        return self.dag_factor > 0.0 and np.allclose(self.centers, self.anchors, atol=1e-12)

    def anchor_distances(self) -> np.ndarray:
        """Euclidean distance :math:`\\|c_v - x_v\\|_2` for each vertex :math:`v`."""
        return np.linalg.norm(self.centers - self.anchors, axis=1)

    def anchor_violations(self, tol: float = 1e-9) -> tuple[int, float, np.ndarray]:
        """Check anchor containment :math:`x_v \\in D(c_v, r_v)`.

        Returns ``(num_violations, violation_ratio, boolean_mask)``.
        """
        if self.n_nodes == 0:
            return 0, 0.0, np.empty((0,), dtype=bool)
        mask = self.anchor_distances() > (self.radii + tol)
        count = int(np.sum(mask))
        return count, float(count / self.n_nodes), mask

    def score_pairs(self, u: np.ndarray | Sequence[int], v: np.ndarray | Sequence[int]) -> np.ndarray:
        """Signed containment score :math:`r_u - (\\|c_u - x_v\\|_2 + \\alpha r_v)`.

        Positive values correspond to reconstructed directed edges :math:`(u, v)`.
        """
        u_arr = np.asarray(u, dtype=np.int64)
        v_arr = np.asarray(v, dtype=np.int64)
        dists = np.linalg.norm(self.centers[u_arr] - self.anchors[v_arr], axis=-1)
        return self.radii[u_arr] - (dists + self.dag_factor * self.radii[v_arr])

    def reconstruct_edges(
        self,
        *,
        strict: bool = True,
        tol: float = 0.0,
        method: Literal["auto", "kdtree", "chunked"] = "auto",
    ) -> np.ndarray:
        """Reconstruct 0-based edge index array of shape ``(E, 2)``."""
        return reconstruct_edges(
            self.centers,
            self.radii,
            self.anchors,
            dag_factor=self.dag_factor,
            strict=strict,
            tol=tol,
            method=method,
        )

    def reconstruct_graph(
        self,
        *,
        strict: bool = True,
        tol: float = 0.0,
        method: Literal["auto", "kdtree", "chunked"] = "auto",
    ) -> DirectedGraph:
        """Reconstruct a ``DirectedGraph`` preserving the full node sequence."""
        edge_arr = self.reconstruct_edges(strict=strict, tol=tol, method=method)
        return DirectedGraph(nodes=self.nodes or tuple(range(self.n_nodes)), edges=edge_arr)

    def save_csv(self, path: str | Path, float_fmt: str = "%.6f") -> None:
        """Save arrangement to a self-describing CSV file with explicit column headers."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        d = self.dim
        cols = (
            ["node", "radius"]
            + [f"center_{j}" for j in range(d)]
            + [f"anchor_{j}" for j in range(d)]
        )
        labels = self.nodes or tuple(range(self.n_nodes))
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f"# dag_factor={self.dag_factor}\n")
            fh.write(",".join(cols) + "\n")
            for i in range(self.n_nodes):
                r_str = float_fmt % self.radii[i]
                c_str = ",".join(float_fmt % val for val in self.centers[i])
                x_str = ",".join(float_fmt % val for val in self.anchors[i])
                fh.write(f"{labels[i]},{r_str},{c_str},{x_str}\n")

    @classmethod
    def load_csv(
        cls,
        path: str | Path,
        *,
        dag_factor: float | None = None,
        legacy_layout: Literal["anchor_first", "center_first", "disk"] = "anchor_first",
    ) -> Arrangement:
        """Load an ``Arrangement`` from a modern headered CSV or legacy headerless CSV."""
        p = Path(path)
        inferred_dag = 0.0
        header_cols: list[str] | None = None
        data_rows: list[list[str]] = []

        with open(p, "r", encoding="utf-8") as fh:
            for raw in fh:
                s = raw.strip()
                if not s:
                    continue
                if s.startswith("#"):
                    if "dag_factor=" in s:
                        try:
                            inferred_dag = float(s.split("dag_factor=", 1)[1].strip())
                        except ValueError:
                            pass
                    continue
                tokens = [t.strip() for t in s.split(",")]
                if header_cols is None and not data_rows and tokens[0].lower() == "node":
                    header_cols = [t.lower() for t in tokens]
                    continue
                data_rows.append(tokens)

        if not data_rows:
            raise ValueError(f"No coordinate rows found in {p}.")

        if header_cols is not None:
            # Modern format: node, radius, center_0..d-1, anchor_0..d-1
            d = (len(header_cols) - 2) // 2
            nodes: list[NodeLabel] = []
            radii = np.empty(len(data_rows), dtype=np.float64)
            centers = np.empty((len(data_rows), d), dtype=np.float64)
            anchors = np.empty((len(data_rows), d), dtype=np.float64)
            for idx, row in enumerate(data_rows):
                tok = row[0]
                try:
                    nodes.append(int(tok))
                except ValueError:
                    nodes.append(tok)
                vals = [float(v) for v in row[1:]]
                radii[idx] = vals[0]
                centers[idx] = vals[1 : 1 + d]
                anchors[idx] = vals[1 + d : 1 + 2 * d]
            eff_dag = inferred_dag if dag_factor is None else dag_factor
            return cls(centers=centers, radii=radii, anchors=anchors, dag_factor=eff_dag, nodes=tuple(nodes))

        # Legacy headerless numeric matrix
        mat = np.asarray([[float(v) for v in row] for row in data_rows], dtype=np.float64)
        if mat.ndim == 1:
            mat = mat[None, :]
        ncols = mat.shape[1]
        radii = mat[:, 0]
        if legacy_layout == "disk" or (ncols - 1) % 2 != 0:
            centers = mat[:, 1:]
            anchors = centers.copy()
            eff_dag = 1.0 if dag_factor is None else dag_factor
        else:
            d = (ncols - 1) // 2
            if legacy_layout == "anchor_first":
                anchors = mat[:, 1 : 1 + d]
                centers = mat[:, 1 + d :]
            else:
                centers = mat[:, 1 : 1 + d]
                anchors = mat[:, 1 + d :]
            eff_dag = 0.0 if dag_factor is None else dag_factor
        return cls(centers=centers, radii=radii, anchors=anchors, dag_factor=eff_dag)

    def save_npz(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            centers=self.centers,
            radii=self.radii,
            anchors=self.anchors,
            dag_factor=np.array(self.dag_factor, dtype=np.float64),
            nodes=np.array([str(n) for n in (self.nodes or ())], dtype="U"),
            nodes_are_int=np.array(all(isinstance(n, int) for n in (self.nodes or ()))),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> Arrangement:
        with np.load(Path(path), allow_pickle=False) as z:
            raw_nodes = z["nodes"].tolist()
            are_int = bool(z["nodes_are_int"])
            nodes: tuple[NodeLabel, ...] = tuple(int(v) if are_int else str(v) for v in raw_nodes)
            return cls(
                centers=z["centers"],
                radii=z["radii"],
                anchors=z["anchors"],
                dag_factor=float(z["dag_factor"]),
                nodes=nodes,
            )

    def to_dict(self, decimals: int | None = None) -> dict[str, Any]:
        c = np.round(self.centers, decimals) if decimals is not None else self.centers
        r = np.round(self.radii, decimals) if decimals is not None else self.radii
        x = np.round(self.anchors, decimals) if decimals is not None else self.anchors
        return {
            "n_nodes": self.n_nodes,
            "dim": self.dim,
            "dag_factor": self.dag_factor,
            "nodes": list(self.nodes or range(self.n_nodes)),
            "radii": r.tolist(),
            "centers": c.tolist(),
            "anchors": x.tolist(),
        }

    def save_json(self, path: str | Path, decimals: int | None = 5) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(self.to_dict(decimals=decimals), fh, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def load_json(cls, path: str | Path) -> Arrangement:
        with open(Path(path), "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        nodes = tuple(
            int(n) if isinstance(n, int) else n
            for n in obj.get("nodes", range(len(obj["radii"])))
        )
        return cls(
            centers=np.asarray(obj["centers"], dtype=np.float64),
            radii=np.asarray(obj["radii"], dtype=np.float64),
            anchors=np.asarray(obj["anchors"], dtype=np.float64),
            dag_factor=float(obj.get("dag_factor", 0.0)),
            nodes=nodes,
        )


def load_arrangement(path: str | Path) -> Arrangement:
    """Auto-detect and load an ``Arrangement`` from ``.csv``, ``.npz``, or ``.json``."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".npz":
        return Arrangement.load_npz(p)
    if suf == ".json":
        return Arrangement.load_json(p)
    return Arrangement.load_csv(p)
