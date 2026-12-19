"""Exact constructive embeddings from Propositions 1 & 2 of Hata et al. (ICML 2020)."""

from __future__ import annotations

from collections import deque
import math
from typing import Sequence

import numpy as np

from .arrangement import Arrangement
from .graph import DirectedGraph, NodeLabel


def embed_tree_exact(
    graph: DirectedGraph,
    *,
    root: NodeLabel | None = None,
    root_radius: float = 1.0,
) -> Arrangement:
    """Deterministically embed a rooted directed out-tree (or forest) into :math:`\\mathbb{R}^2`.

    Implements **Proposition 1 / Algorithm 1** of Hata et al. (ICML 2020), producing an exact
    2D DANCAR arrangement with :math:`F_1 = 1.0` and zero anchor violations in :math:`O(|V|)` time.

    Parameters
    ----------
    graph :
        A directed tree (arborescence) or disjoint forest of arborescences where every vertex
        has in-degree at most 1 and there are no directed cycles.
    root :
        Optional explicit root node label (for a single arborescence). If ``None``, all vertices
        with in-degree 0 are used as component roots.
    root_radius :
        Radius assigned to each root disk (default ``1.0``).
    """
    if root_radius <= 0:
        raise ValueError("root_radius must be strictly positive.")

    v_count = graph.n_nodes
    if v_count == 0:
        raise ValueError("Cannot embed an empty graph.")

    in_deg = graph.in_degrees()
    if np.any(in_deg > 1):
        bad_idx = int(np.flatnonzero(in_deg > 1)[0])
        raise ValueError(
            f"Node {graph.nodes[bad_idx]!r} has in-degree {int(in_deg[bad_idx])} > 1; "
            "embed_tree_exact requires a directed out-tree (arborescence) or forest."
        )

    if root is not None:
        if root not in graph.node_to_idx:
            raise ValueError(f"Specified root {root!r} not found in graph.")
        root_idx = graph.node_to_idx[root]
        if in_deg[root_idx] != 0:
            raise ValueError(f"Specified root {root!r} has incoming edges (in-degree {int(in_deg[root_idx])}).")
        roots = [root_idx]
    else:
        roots = np.flatnonzero(in_deg == 0).tolist()

    if not roots:
        raise ValueError("Graph contains no root with in-degree 0 (cyclic graph).")

    adj = graph.adjacency_lists()
    out_deg = graph.out_degrees()
    max_children = int(np.max(out_deg)) if v_count > 0 else 0

    centers = np.zeros((v_count, 2), dtype=np.float64)
    radii = np.full(v_count, float(root_radius), dtype=np.float64)
    thetas = np.zeros(v_count, dtype=np.float64)
    visited = np.zeros(v_count, dtype=bool)

    if max_children > 0:
        n_branch = max_children
        alpha = -(n_branch - 1) * math.pi / (2.0 * n_branch)
        p = math.cos(alpha)
        q = math.cos(2.0 * alpha)
        t = (math.sqrt((p + q) ** 2 + 4.0 * p) - p + q) / (2.0 * (q + 1.0))
        k = 1.0 / math.sqrt(1.0 + t * t)
        step_angle = math.pi / n_branch
    else:
        alpha = 0.0
        t = 0.5
        k = 0.5
        step_angle = 0.0

    # Space disjoint tree components apart by 4 * root_radius so no cross-component containment occurs
    spacing = 4.0 * float(root_radius)
    for comp_i, r_idx in enumerate(roots):
        centers[r_idx] = np.array([comp_i * spacing, 0.0], dtype=np.float64)
        radii[r_idx] = float(root_radius)
        thetas[r_idx] = 0.0
        visited[r_idx] = True

        q_bfs: deque[int] = deque([r_idx])
        while q_bfs:
            u = q_bfs.popleft()
            phi = alpha
            for v in adj[u]:
                if visited[v]:
                    raise ValueError("Graph contains a cycle or shared descendant; not a valid tree.")
                visited[v] = True
                theta_v = thetas[u] + phi
                thetas[v] = theta_v
                centers[v] = centers[u] + radii[u] * k * np.array(
                    [math.cos(theta_v), math.sin(theta_v)], dtype=np.float64
                )
                radii[v] = t * radii[u]
                q_bfs.append(v)
                phi += step_angle

    if not np.all(visited):
        raise ValueError(
            "Not all vertices are reachable from roots (graph contains a disconnected directed cycle)."
        )

    return Arrangement(
        centers=centers,
        radii=radii,
        anchors=centers.copy(),
        dag_factor=0.0,
        nodes=graph.nodes,
    )


def poincare_distance(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Hyperbolic distance on the open Poincaré unit ball :math:`\\mathbb{B}^d`.

    .. math::
        d_{\\mathbb{B}}(x, y) = \\operatorname{arcosh}\\!\\left(
            1 + \\frac{2\\,\\|x - y\\|_2^2}{(1 - \\|x\\|_2^2)(1 - \\|y\\|_2^2)}
        \\right)
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    nx2 = np.sum(x_arr * x_arr, axis=-1)
    ny2 = np.sum(y_arr * y_arr, axis=-1)
    if np.any(nx2 >= 1.0) or np.any(ny2 >= 1.0):
        raise ValueError("All Poincaré ball points must satisfy ||x||_2 < 1.")
    diff2 = np.sum((x_arr - y_arr) ** 2, axis=-1)
    denom = np.maximum((1.0 - nx2) * (1.0 - ny2), eps)
    arg = np.maximum(1.0 + 2.0 * diff2 / denom, 1.0)
    return np.arccosh(arg)


def poincare_to_dancar(
    poincare_points: np.ndarray,
    hyperbolic_radius: float | np.ndarray,
    *,
    nodes: Sequence[NodeLabel] | None = None,
) -> Arrangement:
    """Analytically convert a Poincaré ball embedding into an exact Euclidean DANCAR arrangement.

    Implements **Proposition 2** (and its Appendix proof) of Hata et al. (ICML 2020):
    every closed hyperbolic ball :math:`D_P(x_v, r_v) \\subset \\mathbb{B}^d` equals the closed
    Euclidean ball :math:`D_E(c_v, R_v) \\subset \\mathbb{R}^d` with anchor :math:`x_v`, where

    .. math::
        K_v = \\frac{\\cosh r_v - 1}{2}(1 - \\|x_v\\|_2^2), \\quad
        c_v = \\frac{x_v}{K_v + 1}, \\quad
        R_v = \\sqrt{\\frac{K_v}{K_v + 1}\\left(1 - \\frac{\\|x_v\\|_2^2}{K_v + 1}\\right)}.

    Consequently, :math:`d_{\\mathbb{B}}(x_w, x_v) \\le r_v \\iff \\|x_w - c_v\\|_2 \\le R_v`.
    Supports either a scalar threshold :math:`r > 0` (symmetric undirected threshold graph)
    or per-vertex hyperbolic radii :math:`r_v > 0` (asymmetric directed graph).
    """
    pts = np.asarray(poincare_points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"poincare_points must be a 2D array (N, d), got shape {pts.shape}.")
    n = pts.shape[0]
    norm2 = np.sum(pts * pts, axis=1)
    if np.any(norm2 >= 1.0):
        raise ValueError("All points in poincare_points must lie strictly inside the unit ball (||x||_2 < 1).")

    r_hyp = np.broadcast_to(np.asarray(hyperbolic_radius, dtype=np.float64), (n,))
    if np.any(r_hyp <= 0.0):
        raise ValueError("hyperbolic_radius must be strictly positive.")

    k_val = 0.5 * (np.cosh(r_hyp) - 1.0) * (1.0 - norm2)
    kp1 = k_val + 1.0
    centers = pts / kp1[:, None]
    euclid_radii = np.sqrt((k_val / kp1) * (1.0 - norm2 / kp1))

    return Arrangement(
        centers=centers,
        radii=euclid_radii,
        anchors=pts.copy(),
        dag_factor=0.0,
        nodes=tuple(nodes) if nodes is not None else tuple(range(n)),
    )
