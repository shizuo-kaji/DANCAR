"""Publication-quality 2D visualization for DANCAR arrangements and hub neighborhoods."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from .arrangement import Arrangement
from .graph import DirectedGraph
from .metrics import evaluate_reconstruction
from .trainer import EpochRecord


_PALETTE = (
    "#2b5c8f",
    "#c95d3f",
    "#2e8b6e",
    "#7a4e9e",
    "#c48f2b",
    "#3a87ad",
    "#b84a62",
    "#5b7c3a",
    "#8c564b",
    "#4a6572",
)


def _compute_bounds(centers: np.ndarray, radii: np.ndarray, anchors: np.ndarray) -> tuple[float, float, float, float]:
    xmin = float(min(np.min(centers[:, 0] - radii), np.min(anchors[:, 0])))
    xmax = float(max(np.max(centers[:, 0] + radii), np.max(anchors[:, 0])))
    ymin = float(min(np.min(centers[:, 1] - radii), np.min(anchors[:, 1])))
    ymax = float(max(np.max(centers[:, 1] + radii), np.max(anchors[:, 1])))
    span = max(xmax - xmin, ymax - ymin, 1e-3)
    pad = 0.08 * span
    return xmin - pad, xmax + pad, ymin - pad, ymax + pad


def plot_arrangement(
    arrangement: Arrangement,
    graph: DirectedGraph | None = None,
    *,
    out_path: str | Path | None = None,
    ax: matplotlib.axes.Axes | None = None,
    show_labels: bool | None = None,
    show_connectors: bool = True,
    show_edges: bool = False,
    title: str | None = None,
    dpi: int = 200,
) -> matplotlib.figure.Figure:
    """Plot a 2D DANCAR or Disk Embedding arrangement."""
    if arrangement.dim < 2:
        raise ValueError("plot_arrangement requires embedding dimension >= 2.")

    created_fig = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 6.5))
    else:
        fig = ax.figure

    n = arrangement.n_nodes
    c = arrangement.centers[:, :2]
    x = arrangement.anchors[:, :2]
    r = arrangement.radii
    if show_labels is None:
        show_labels = n <= 35

    # Draw larger disks first so small interior disks remain clearly visible
    draw_order = np.argsort(-r)
    fill_alpha = 0.20 if n <= 40 else (0.10 if n <= 250 else 0.05)
    lw = 1.1 if n <= 50 else 0.55

    for idx in draw_order.tolist():
        col = _PALETTE[idx % len(_PALETTE)]
        disk_fill = patches.Circle(
            (c[idx, 0], c[idx, 1]),
            radius=float(r[idx]),
            facecolor=col,
            edgecolor=col,
            alpha=fill_alpha,
            linewidth=0.0,
        )
        ax.add_patch(disk_fill)
        disk_edge = patches.Circle(
            (c[idx, 0], c[idx, 1]),
            radius=float(r[idx]),
            facecolor="none",
            edgecolor=col,
            alpha=min(fill_alpha * 3.5, 0.85),
            linewidth=lw,
        )
        ax.add_patch(disk_edge)

    if show_connectors and not arrangement.is_disk_embedding and n <= 120:
        dists = np.linalg.norm(c - x, axis=1)
        for idx in range(n):
            if dists[idx] > 1e-4:
                col = _PALETTE[idx % len(_PALETTE)]
                ax.plot(
                    [c[idx, 0], x[idx, 0]],
                    [c[idx, 1], x[idx, 1]],
                    linestyle=":",
                    linewidth=0.8,
                    color=col,
                    alpha=0.55,
                )

    if show_edges and graph is not None and n <= 80:
        pred_g = arrangement.reconstruct_graph()
        gt_set = set(map(tuple, graph.edges.tolist()))
        pr_set = set(map(tuple, pred_g.edges.tolist()))
        for u, v in sorted(gt_set | pr_set):
            if (u, v) in gt_set and (u, v) in pr_set:
                ecol, ls, al = "#1f2937", "-", 0.45
            elif (u, v) in pr_set:
                ecol, ls, al = "#dc2626", "--", 0.70
            else:
                ecol, ls, al = "#d97706", ":", 0.70
            ax.annotate(
                "",
                xy=(x[v, 0], x[v, 1]),
                xytext=(x[u, 0], x[u, 1]),
                arrowprops={"arrowstyle": "->", "color": ecol, "lw": 1.0, "ls": ls, "alpha": al, "shrinkA": 4, "shrinkB": 4},
            )

    pt_size = 28 if n <= 40 else (12 if n <= 250 else 5)
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(n)]
    ax.scatter(x[:, 0], x[:, 1], s=pt_size, c=colors, edgecolors="#111827", linewidths=0.5, zorder=5)

    if show_labels:
        labels = arrangement.nodes or tuple(range(n))
        for idx in range(n):
            ax.annotate(
                str(labels[idx]),
                (x[idx, 0], x[idx, 1]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=9,
                fontweight="semibold",
                color="#111827",
                zorder=6,
            )

    xmin, xmax, ymin, ymax = _compute_bounds(c, r, x)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)

    if title is not None:
        ax.set_title(title, fontsize=11)
    elif graph is not None:
        m = evaluate_reconstruction(graph, arrangement)
        mode_lbl = "Disk Embedding" if arrangement.is_disk_embedding else "DANCAR"
        ax.set_title(f"{mode_lbl} (F1={m.f1:.3f}, P={m.precision:.3f}, R={m.recall:.3f})", fontsize=11)

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        if created_fig:
            plt.close(fig)
    return fig


def plot_hub_neighborhoods(
    arrangement: Arrangement,
    graph: DirectedGraph,
    *,
    out_path: str | Path | None = None,
    dpi: int = 200,
) -> matplotlib.figure.Figure:
    """Plot highest out-degree and highest in-degree neighborhoods (Paper Figure 11 C & D)."""
    if arrangement.dim < 2:
        raise ValueError("plot_hub_neighborhoods requires embedding dimension >= 2.")

    c = arrangement.centers[:, :2]
    x = arrangement.anchors[:, :2]
    r = arrangement.radii
    out_deg = graph.out_degrees()
    in_deg = graph.in_degrees()
    v_out = int(np.argmax(out_deg))
    v_in = int(np.argmax(in_deg))
    succ = graph.adjacency_lists()[v_out]
    pred = graph.predecessor_lists()[v_in]

    fig, (ax_out, ax_in) = plt.subplots(1, 2, figsize=(12.5, 5.8))

    # Panel C: Out-hub disk containing follower anchors
    hub_disk = patches.Circle(
        (c[v_out, 0], c[v_out, 1]),
        radius=float(r[v_out]),
        facecolor="#9ca3af",
        edgecolor="#111827",
        alpha=0.28,
        linewidth=1.6,
    )
    ax_out.add_patch(hub_disk)
    for idx in succ:
        col = _PALETTE[idx % len(_PALETTE)]
        ax_out.add_patch(
            patches.Circle(
                (c[idx, 0], c[idx, 1]),
                radius=float(r[idx]),
                facecolor=col,
                edgecolor="#374151",
                alpha=0.25,
                linewidth=0.6,
            )
        )
    if succ:
        ax_out.scatter(
            x[succ, 0],
            x[succ, 1],
            s=18,
            c=[_PALETTE[i % len(_PALETTE)] for i in succ],
            edgecolors="#111827",
            linewidths=0.4,
            zorder=5,
            label="Out-neighbor anchors",
        )
    ax_out.scatter([x[v_out, 0]], [x[v_out, 1]], s=65, c="#dc2626", marker="*", zorder=6, label=f"Hub v_out ({graph.nodes[v_out]})")
    sub_out = [v_out] + succ
    xmin, xmax, ymin, ymax = _compute_bounds(c[sub_out], r[sub_out], x[sub_out])
    ax_out.set_xlim(xmin, xmax)
    ax_out.set_ylim(ymin, ymax)
    ax_out.set_aspect("equal", adjustable="box")
    ax_out.set_title(f"Highest Out-Degree Hub (deg+={int(out_deg[v_out])}, r={r[v_out]:.3f})", fontsize=11)
    ax_out.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)

    # Panel D: In-hub anchor inside intersection of predecessor disks
    for idx in pred:
        ax_in.add_patch(
            patches.Circle(
                (c[idx, 0], c[idx, 1]),
                radius=float(r[idx]),
                facecolor="none",
                edgecolor="#1f2937",
                alpha=0.45,
                linewidth=0.65,
            )
        )
    ax_in.add_patch(
        patches.Circle(
            (c[v_in, 0], c[v_in, 1]),
            radius=float(r[v_in]),
            facecolor="#f59e0b",
            edgecolor="#b45309",
            alpha=0.55,
            linewidth=1.2,
            zorder=5,
        )
    )
    ax_in.scatter([x[v_in, 0]], [x[v_in, 1]], s=55, c="#f59e0b", edgecolors="#111827", linewidths=0.8, zorder=6)
    sub_in = [v_in] + pred
    xmin, xmax, ymin, ymax = _compute_bounds(c[sub_in], r[sub_in], x[sub_in])
    ax_in.set_xlim(xmin, xmax)
    ax_in.set_ylim(ymin, ymax)
    ax_in.set_aspect("equal", adjustable="box")
    ax_in.set_title(f"Highest In-Degree Hub (deg-={int(in_deg[v_in])}, r={r[v_in]:.3f})", fontsize=11)
    ax_in.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)

    fig.tight_layout()
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_comparison(
    graph: DirectedGraph,
    dancar_arrangement: Arrangement,
    disk_arrangement: Arrangement,
    *,
    out_path: str | Path | None = None,
    dpi: int = 200,
) -> matplotlib.figure.Figure:
    """Plot graph topology side by side with DANCAR and Disk Embedding."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    g_nx = graph.to_networkx(use_labels=True)
    pos = nx.kamada_kawai_layout(g_nx) if graph.n_nodes <= 100 else nx.spring_layout(g_nx, seed=42)
    nx.draw_networkx(
        g_nx,
        pos=pos,
        ax=axes[0],
        node_color="#dbeafe",
        edgecolors="#1e40af",
        node_size=360 if graph.n_nodes <= 30 else 80,
        with_labels=graph.n_nodes <= 35,
        font_size=9,
        edge_color="#374151",
        arrows=True,
    )
    axes[0].set_title(f"Target Digraph (|V|={graph.n_nodes}, |E|={graph.n_edges})", fontsize=11)
    axes[0].set_aspect("equal", adjustable="datalim")

    m_dan = evaluate_reconstruction(graph, dancar_arrangement)
    plot_arrangement(
        dancar_arrangement,
        graph,
        ax=axes[1],
        show_edges=graph.n_nodes <= 30,
        title=f"DANCAR (F1={m_dan.f1:.3f}, FP={m_dan.fp}, FN={m_dan.fn})",
    )

    m_dsk = evaluate_reconstruction(graph, disk_arrangement)
    plot_arrangement(
        disk_arrangement,
        graph,
        ax=axes[2],
        show_edges=graph.n_nodes <= 30,
        title=f"Disk Embedding (F1={m_dsk.f1:.3f}, FP={m_dsk.fp}, FN={m_dsk.fn})",
    )

    fig.tight_layout()
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_training_history(
    history: Sequence[EpochRecord],
    *,
    out_path: str | Path | None = None,
    dpi: int = 180,
) -> matplotlib.figure.Figure:
    """Plot optimization loss terms and validation F1 / Precision / Recall over epochs."""
    epochs = [h.epoch for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.plot(epochs, [max(h.loss_total, 1e-8) for h in history], label="Total", linewidth=1.6, color="#111827")
    ax1.plot(epochs, [max(h.loss_pos, 1e-8) for h in history], label="Positive", linewidth=1.2, color="#2b5c8f")
    ax1.plot(epochs, [max(h.loss_neg, 1e-8) for h in history], label="Negative", linewidth=1.2, color="#c95d3f")
    ax1.plot(epochs, [max(h.loss_anc, 1e-8) for h in history], label="Anchor", linewidth=1.2, color="#2e8b6e")
    ax1.set_yscale("log")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (log scale)")
    ax1.set_title("Optimization Losses")
    ax1.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)
    ax1.legend(frameon=False, fontsize=9)

    eval_pts = [h for h in history if h.val_f1 is not None]
    if eval_pts:
        ev_ep = [h.epoch for h in eval_pts]
        ax2.plot(ev_ep, [h.val_f1 for h in eval_pts], marker="o", markersize=4, label="F1", color="#111827", linewidth=1.6)
        ax2.plot(ev_ep, [h.val_precision for h in eval_pts], linestyle="--", label="Precision", color="#2b5c8f")
        ax2.plot(ev_ep, [h.val_recall for h in eval_pts], linestyle=":", label="Recall", color="#2e8b6e")
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_title("Reconstruction Quality")
    ax2.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)
    ax2.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    return fig
