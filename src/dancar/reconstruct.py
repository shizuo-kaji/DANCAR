"""Fast, exact directed edge reconstruction from NSS / DANCAR / Disk arrangements."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.spatial import cKDTree


def reconstruct_edges(
    centers: np.ndarray,
    radii: np.ndarray,
    anchors: np.ndarray | None = None,
    *,
    dag_factor: float = 0.0,
    strict: bool = True,
    tol: float = 0.0,
    method: Literal["auto", "kdtree", "chunked"] = "auto",
    chunk_size: int = 1024,
    workers: int = -1,
) -> np.ndarray:
    """Reconstruct directed edges ``(u, v)`` with ``u != v`` from disk-anchor geometry.

    An edge ``(u, v)`` is reconstructed when
    ``||centers[u] - anchors[v]||_2 + dag_factor * radii[v] < radii[u] - tol``
    (if ``strict=True``) or ``<= radii[u] + tol`` (if ``strict=False``).

    Parameters
    ----------
    centers :
        Array of shape ``(N, d)`` containing ball centers :math:`c_u`.
    radii :
        Array of shape ``(N,)`` containing positive radii :math:`r_u`.
    anchors :
        Array of shape ``(N, d)`` containing anchor points :math:`x_v`.
        Defaults to ``centers`` (Disk Embedding when ``dag_factor=1.0``).
    dag_factor :
        ``0.0`` for DANCAR (:math:`x_v \\in D(c_u, r_u)`),
        ``1.0`` for Disk Embedding (:math:`D(c_v, r_v) \\subset D(c_u, r_u)`).
    strict :
        Use strict inequality ``<`` (default, matching the paper code) or ``<=``.
    tol :
        Optional boundary tolerance.
    method :
        ``"kdtree"`` uses ``scipy.spatial.cKDTree`` (optimal in low dimensions ``d <= 8``);
        ``"chunked"`` uses blocked BLAS matrix norms with exact boundary refinement
        (optimal for ``N < 256`` or higher dimensions ``d > 8``);
        ``"auto"`` selects automatically.
    """
    c = np.asarray(centers, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    x = c if anchors is None else np.asarray(anchors, dtype=np.float64)

    if c.ndim != 2 or x.shape != c.shape:
        raise ValueError(f"centers and anchors must have identical 2D shape, got {c.shape} vs {x.shape}.")
    n, dim = c.shape
    if r.shape != (n,):
        raise ValueError(f"radii must have shape ({n},), got {r.shape}.")
    if n <= 1:
        return np.empty((0, 2), dtype=np.int64)

    chosen = method
    if chosen == "auto":
        chosen = "kdtree" if (dim <= 8 and n >= 256) else "chunked"

    if chosen == "kdtree":
        return _reconstruct_kdtree(c, r, x, dag_factor=dag_factor, strict=strict, tol=tol, workers=workers)
    if chosen == "chunked":
        return _reconstruct_chunked(c, r, x, dag_factor=dag_factor, strict=strict, tol=tol, chunk_size=chunk_size)
    raise ValueError(f"Unknown reconstruction method {method!r}.")


def _filter_exact(
    c: np.ndarray,
    r: np.ndarray,
    x: np.ndarray,
    u_idx: np.ndarray,
    v_idx: np.ndarray,
    *,
    dag_factor: float,
    strict: bool,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    if u_idx.size == 0:
        return u_idx, v_idx
    non_self = u_idx != v_idx
    u_idx = u_idx[non_self]
    v_idx = v_idx[non_self]
    if u_idx.size == 0:
        return u_idx, v_idx

    dists = np.linalg.norm(c[u_idx] - x[v_idx], axis=1)
    lhs = dists + dag_factor * r[v_idx]
    if strict:
        keep = lhs < (r[u_idx] - tol)
    else:
        keep = lhs <= (r[u_idx] + tol)
    return u_idx[keep], v_idx[keep]


def _reconstruct_kdtree(
    c: np.ndarray,
    r: np.ndarray,
    x: np.ndarray,
    *,
    dag_factor: float,
    strict: bool,
    tol: float,
    workers: int,
) -> np.ndarray:
    tree = cKDTree(x)
    min_r = float(np.min(r)) if r.size > 0 else 0.0
    # Superset query radius ensuring cKDTree (which checks <= q_u) never misses valid targets
    safety = max(abs(tol), 0.0) + 1e-12
    query_radii = r - dag_factor * min_r + safety
    active_u = np.flatnonzero(query_radii >= 0.0)
    if active_u.size == 0:
        return np.empty((0, 2), dtype=np.int64)

    neighbors_list = tree.query_ball_point(
        c[active_u],
        query_radii[active_u],
        workers=workers,
    )

    u_chunks: list[np.ndarray] = []
    v_chunks: list[np.ndarray] = []
    batch_u: list[np.ndarray] = []
    batch_v: list[np.ndarray] = []
    accum = 0

    for u_val, nbrs in zip(active_u.tolist(), neighbors_list):
        k = len(nbrs)
        if k == 0:
            continue
        batch_u.append(np.full(k, u_val, dtype=np.int64))
        batch_v.append(np.asarray(nbrs, dtype=np.int64))
        accum += k
        if accum >= 250_000:
            bu = np.concatenate(batch_u)
            bv = np.concatenate(batch_v)
            fu, fv = _filter_exact(c, r, x, bu, bv, dag_factor=dag_factor, strict=strict, tol=tol)
            if fu.size > 0:
                u_chunks.append(fu)
                v_chunks.append(fv)
            batch_u.clear()
            batch_v.clear()
            accum = 0

    if batch_u:
        bu = np.concatenate(batch_u)
        bv = np.concatenate(batch_v)
        fu, fv = _filter_exact(c, r, x, bu, bv, dag_factor=dag_factor, strict=strict, tol=tol)
        if fu.size > 0:
            u_chunks.append(fu)
            v_chunks.append(fv)

    if not u_chunks:
        return np.empty((0, 2), dtype=np.int64)

    edges = np.column_stack((np.concatenate(u_chunks), np.concatenate(v_chunks)))
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    return edges[order]


def _reconstruct_chunked(
    c: np.ndarray,
    r: np.ndarray,
    x: np.ndarray,
    *,
    dag_factor: float,
    strict: bool,
    tol: float,
    chunk_size: int,
) -> np.ndarray:
    n = c.shape[0]
    x_norm2 = np.sum(x * x, axis=1)
    u_out: list[np.ndarray] = []
    v_out: list[np.ndarray] = []

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        c_blk = c[start:stop]
        r_blk = r[start:stop]

        c_norm2 = np.sum(c_blk * c_blk, axis=1)[:, None]
        d2 = c_norm2 + x_norm2[None, :] - 2.0 * (c_blk @ x.T)
        np.maximum(d2, 0.0, out=d2)

        rhs = (r_blk[:, None] - tol) if strict else (r_blk[:, None] + tol)
        if dag_factor != 0.0:
            rhs = rhs - dag_factor * r[None, :]

        # Generous prefilter band around rhs^2 to absorb BLAS dot-product cancellation,
        # followed by exact Euclidean norm check on surviving candidates.
        scale_band = 1e-6 * np.maximum(1.0, np.sqrt(c_norm2 + x_norm2[None, :]))
        upper = rhs + scale_band
        cand_mask = (upper >= 0.0) & (d2 <= upper * upper)

        local_u, v_idx = np.nonzero(cand_mask)
        if local_u.size == 0:
            continue
        u_idx = local_u.astype(np.int64) + start
        v_idx = v_idx.astype(np.int64)
        fu, fv = _filter_exact(c, r, x, u_idx, v_idx, dag_factor=dag_factor, strict=strict, tol=tol)
        if fu.size > 0:
            u_out.append(fu)
            v_out.append(fv)

    if not u_out:
        return np.empty((0, 2), dtype=np.int64)

    edges = np.column_stack((np.concatenate(u_out), np.concatenate(v_out)))
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    return edges[order]
