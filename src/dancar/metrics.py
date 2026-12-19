"""Evaluation metrics for directed graph reconstruction, link prediction, and degree correlation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import rankdata, spearmanr

from .arrangement import Arrangement
from .graph import DirectedGraph


@dataclass(frozen=True)
class ReconstructionMetrics:
    """Exact edge reconstruction confusion matrix and summary metrics over ``N * (N - 1)`` pairs."""

    n_nodes: int
    n_true_edges: int
    n_pred_edges: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    jaccard: float
    anchor_violations: int | None = None
    anchor_violation_rate: float | None = None
    radius_outdegree_spearman: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LinkPredictionMetrics:
    """Metrics for link prediction (both full-graph binary reconstruction and held-out ranking)."""

    full_reconstruction: ReconstructionMetrics
    n_train_edges: int
    n_test_edges: int
    test_tp: int
    test_recall: float
    roc_auc: float
    average_precision: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["full_reconstruction"] = self.full_reconstruction.to_dict()
        return d


def radius_outdegree_correlation(arrangement: Arrangement, graph: DirectedGraph) -> float:
    """Spearman rank correlation between learned disk radii and vertex out-degrees (Paper §4)."""
    if arrangement.n_nodes != graph.n_nodes or graph.n_nodes < 2:
        return 0.0
    out_deg = graph.out_degrees()
    if np.all(out_deg == out_deg[0]) or np.allclose(arrangement.radii, arrangement.radii[0]):
        return 0.0
    res = spearmanr(arrangement.radii, out_deg)
    val = float(res.statistic)
    return 0.0 if np.isnan(val) else val


def evaluate_reconstruction(
    target_graph: DirectedGraph,
    predicted: Arrangement | DirectedGraph | np.ndarray,
    *,
    strict: bool = True,
) -> ReconstructionMetrics:
    """Evaluate reconstructed directed edges against ``target_graph``.

    Fixes the legacy ``graphUtil.py`` bug ``max(recall + precision, 1)`` which artificially
    deflated F1 whenever ``recall + precision < 1``.
    """
    n = target_graph.n_nodes
    total_pairs = n * (n - 1)

    anc_viol: int | None = None
    anc_rate: float | None = None
    spearman_rho: float | None = None

    if isinstance(predicted, Arrangement):
        if predicted.n_nodes != n:
            raise ValueError(
                f"Arrangement n_nodes ({predicted.n_nodes}) != target_graph n_nodes ({n})."
            )
        pred_graph = predicted.reconstruct_graph(strict=strict)
        anc_viol, anc_rate, _ = predicted.anchor_violations()
        spearman_rho = radius_outdegree_correlation(predicted, target_graph)
    elif isinstance(predicted, DirectedGraph):
        if predicted.nodes != target_graph.nodes:
            # Align by node labels onto target_graph's universe
            valid_pairs = [
                (u_lbl, v_lbl)
                for u_lbl, v_lbl in predicted.labeled_edges()
                if u_lbl in target_graph.node_to_idx and v_lbl in target_graph.node_to_idx
            ]
            pred_graph = DirectedGraph.from_edgelist(valid_pairs, nodes=target_graph.nodes)
        else:
            pred_graph = predicted
    else:
        arr = np.asarray(predicted, dtype=np.int64)
        pred_graph = DirectedGraph(nodes=target_graph.nodes, edges=arr)

    true_keys = target_graph.edge_keys
    pred_keys = pred_graph.edge_keys
    tp = int(np.intersect1d(true_keys, pred_keys, assume_unique=True).size)
    fp = pred_graph.n_edges - tp
    fn = target_graph.n_edges - tp
    tn = max(total_pairs - tp - fp - fn, 0)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if target_graph.n_edges == 0 else 0.0)
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    denom_f1 = 2 * tp + fp + fn
    f1 = float((2 * tp) / denom_f1) if denom_f1 > 0 else 1.0
    accuracy = float((tp + tn) / total_pairs) if total_pairs > 0 else 1.0
    union = tp + fp + fn
    jaccard = float(tp / union) if union > 0 else 1.0

    return ReconstructionMetrics(
        n_nodes=n,
        n_true_edges=target_graph.n_edges,
        n_pred_edges=pred_graph.n_edges,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        accuracy=accuracy,
        jaccard=jaccard,
        anchor_violations=anc_viol,
        anchor_violation_rate=anc_rate,
        radius_outdegree_spearman=spearman_rho,
    )


def _binary_roc_auc_and_ap(pos_scores: np.ndarray, neg_scores: np.ndarray) -> tuple[float, float]:
    """Exact ROC-AUC (Mann-Whitney U with tie handling) and Average Precision in pure NumPy/SciPy."""
    n_pos = int(pos_scores.size)
    n_neg = int(neg_scores.size)
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.0

    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])

    ranks = rankdata(scores, method="average")
    pos_rank_sum = float(np.sum(ranks[:n_pos]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    # Sort descending by score for precision-recall curve (tie-aware group aggregation)
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    distinct_idx = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), sorted_scores.size - 1]
    cum_tp = np.cumsum(sorted_labels)[distinct_idx].astype(np.float64)
    cum_total = (distinct_idx + 1).astype(np.float64)
    precisions = cum_tp / cum_total
    recalls = cum_tp / float(n_pos)
    prev_recalls = np.r_[0.0, recalls[:-1]]
    ap = float(np.sum((recalls - prev_recalls) * precisions))
    return float(np.clip(auc, 0.0, 1.0)), float(np.clip(ap, 0.0, 1.0))


def sample_true_non_edges(
    graph: DirectedGraph,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample ``(u, v)`` pairs uniformly from true non-edges ``E^c = {(u, v) : u != v, (u, v) not in E}``."""
    n = graph.n_nodes
    max_non_edges = n * (n - 1) - graph.n_edges
    if n <= 1 or max_non_edges <= 0 or n_samples <= 0:
        return np.empty((0, 2), dtype=np.int64)

    # Small graph exact enumeration when total pairs <= 250,000 and sample count is large
    if n * (n - 1) <= 250_000 and (n_samples >= max_non_edges // 2 or graph.density > 0.5):
        u_all, v_all = np.nonzero(~np.eye(n, dtype=bool))
        mask = ~graph.has_edges_indexed(u_all, v_all)
        cand = np.column_stack((u_all[mask], v_all[mask]))
        if n_samples >= cand.shape[0]:
            return cand
        pick = rng.choice(cand.shape[0], size=n_samples, replace=False)
        return cand[pick]

    # Fast vectorized rejection sampling for sparse / large graphs
    target = min(n_samples, max_non_edges)
    collected_keys: list[np.ndarray] = []
    seen = 0
    while seen < target:
        batch = max((target - seen) * 2, 1024)
        u = rng.integers(0, n, size=batch, dtype=np.int64)
        v = rng.integers(0, n - 1, size=batch, dtype=np.int64)
        v = v + (v >= u)
        keep = ~graph.has_edges_indexed(u, v)
        if np.any(keep):
            keys = u[keep] * n + v[keep]
            collected_keys.append(keys)
            seen += int(keys.size)

    all_keys = np.unique(np.concatenate(collected_keys))
    if all_keys.size > target:
        all_keys = rng.choice(all_keys, size=target, replace=False)
    u_out = all_keys // n
    v_out = all_keys % n
    return np.column_stack((u_out, v_out))


def evaluate_link_prediction(
    full_graph: DirectedGraph,
    train_graph: DirectedGraph,
    arrangement: Arrangement,
    *,
    strict: bool = True,
    max_neg_eval: int = 100_000,
    seed: int = 0,
) -> LinkPredictionMetrics:
    """Evaluate link prediction under both Paper Table 2 binary reconstruction and mAP/ROC-AUC."""
    if train_graph.nodes != full_graph.nodes:
        train_aligned = DirectedGraph.from_edgelist(
            train_graph.labeled_edges(), nodes=full_graph.nodes
        )
    else:
        train_aligned = train_graph

    full_metrics = evaluate_reconstruction(full_graph, arrangement, strict=strict)

    # Held-out positive edges = E_full \ E_train
    is_in_train = train_aligned.has_edges_indexed(full_graph.edges[:, 0], full_graph.edges[:, 1])
    test_edges = full_graph.edges[~is_in_train]
    n_test = int(test_edges.shape[0])

    if n_test == 0:
        return LinkPredictionMetrics(
            full_reconstruction=full_metrics,
            n_train_edges=train_aligned.n_edges,
            n_test_edges=0,
            test_tp=0,
            test_recall=1.0,
            roc_auc=1.0,
            average_precision=1.0,
        )

    pos_scores = arrangement.score_pairs(test_edges[:, 0], test_edges[:, 1])
    if strict:
        test_tp = int(np.sum(pos_scores > 0.0))
    else:
        test_tp = int(np.sum(pos_scores >= 0.0))
    test_recall = float(test_tp / n_test)

    rng = np.random.default_rng(seed)
    neg_pairs = sample_true_non_edges(full_graph, max(n_test, min(max_neg_eval, full_graph.n_nodes * (full_graph.n_nodes - 1))), rng)
    neg_scores = arrangement.score_pairs(neg_pairs[:, 0], neg_pairs[:, 1])
    auc, ap = _binary_roc_auc_and_ap(pos_scores, neg_scores)

    return LinkPredictionMetrics(
        full_reconstruction=full_metrics,
        n_train_edges=train_aligned.n_edges,
        n_test_edges=n_test,
        test_tp=test_tp,
        test_recall=test_recall,
        roc_auc=auc,
        average_precision=ap,
    )
