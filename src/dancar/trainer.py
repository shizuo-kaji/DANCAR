"""Vectorized PyTorch training loop for DANCAR and Disk Embedding."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Callable, Literal

import numpy as np
import torch

from .arrangement import Arrangement
from .graph import DirectedGraph
from .metrics import ReconstructionMetrics, evaluate_reconstruction
from .model import DANCARModel


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


@dataclass
class DANCARConfig:
    """Hyperparameters and optimization configuration for DANCAR / Disk Embedding."""

    dim: int = 2
    mode: Literal["dancar", "disk"] = "dancar"
    dag_factor: float | None = None
    epochs: int = 400
    batch_size_pos: int = 4096
    batch_size_neg: int | None = None
    batch_size_anc: int | None = None
    margin: float = 0.02
    learning_rate: float = 5e-2
    lr_schedule: Literal["cosine", "step", "constant"] = "cosine"
    lr_drops: int = 5
    weight_decay: float = 0.0
    lambda_pos: float = 1.0
    lambda_neg: float = 1.0
    lambda_anchor: float = 1.0
    lambda_uniform_radius: float = 0.0
    init_radius: float = 0.1
    init_scale: float = 1.0
    neg_sampling: Literal["exact", "approx"] = "exact"
    eval_every: int = 50
    restore_best: bool = True
    device: str = "auto"
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpochRecord:
    epoch: int
    elapsed_sec: float
    lr: float
    loss_total: float
    loss_pos: float
    loss_neg: float
    loss_anc: float
    val_f1: float | None = None
    val_precision: float | None = None
    val_recall: float | None = None
    anchor_violation_rate: float | None = None


@dataclass
class TrainingResult:
    arrangement: Arrangement
    metrics: ReconstructionMetrics
    history: list[EpochRecord] = field(default_factory=list)
    config: DANCARConfig = field(default_factory=DANCARConfig)
    device_used: str = "cpu"
    best_epoch: int = 0


class _DeviceNegativeSampler:
    """Fast GPU/CPU negative edge sampler using exact non-edge tables or searchsorted rejection."""

    def __init__(
        self,
        graph: DirectedGraph,
        device: torch.device,
        mode: Literal["exact", "approx"],
        generator: torch.Generator,
    ) -> None:
        self.n = graph.n_nodes
        self.device = device
        self.mode = mode
        self.generator = generator
        self.exact_table: torch.Tensor | None = None
        self.edge_keys: torch.Tensor | None = None

        total_non_self = self.n * (self.n - 1)
        max_non_edges = total_non_self - graph.n_edges
        self.has_non_edges = max_non_edges > 0

        if not self.has_non_edges or self.n <= 1:
            return

        if mode == "exact":
            if self.n <= 1500:
                # Precompute exact non-edge index table (<= ~17 MB for N=1500) directly on device
                mat = ~np.eye(self.n, dtype=bool)
                if graph.n_edges > 0:
                    mat[graph.edges[:, 0], graph.edges[:, 1]] = False
                u_np, v_np = np.nonzero(mat)
                pairs = np.column_stack((u_np, v_np)).astype(np.int64)
                self.exact_table = torch.as_tensor(pairs, dtype=torch.long, device=device)
            elif graph.n_edges > 0:
                self.edge_keys = torch.tensor(graph.edge_keys, dtype=torch.long, device=device)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.has_non_edges or batch_size <= 0 or self.n <= 1:
            empty = torch.empty((0,), dtype=torch.long, device=self.device)
            return empty, empty

        if self.exact_table is not None:
            m = self.exact_table.shape[0]
            if batch_size >= m:
                return self.exact_table[:, 0], self.exact_table[:, 1]
            idx = torch.randint(0, m, (batch_size,), generator=self.generator, device=self.device)
            picked = self.exact_table[idx]
            return picked[:, 0], picked[:, 1]

        u = torch.randint(0, self.n, (batch_size,), generator=self.generator, device=self.device)
        v = torch.randint(0, self.n - 1, (batch_size,), generator=self.generator, device=self.device)
        v = v + (v >= u).long()

        if self.mode == "exact" and self.edge_keys is not None and self.edge_keys.numel() > 0:
            keys = u * self.n + v
            pos = torch.searchsorted(self.edge_keys, keys)
            pos_clamped = torch.clamp(pos, 0, self.edge_keys.numel() - 1)
            is_pos_edge = (pos < self.edge_keys.numel()) & (self.edge_keys[pos_clamped] == keys)
            keep = ~is_pos_edge
            return u[keep], v[keep]

        return u, v


def fit_dancar(
    graph: DirectedGraph,
    config: DANCARConfig | None = None,
    *,
    val_graph: DirectedGraph | None = None,
    init_arrangement: Arrangement | None = None,
    callback: Callable[[EpochRecord], None] | None = None,
) -> TrainingResult:
    """Fit a DANCAR (or Disk Embedding) arrangement on ``graph`` using PyTorch."""
    cfg = config if config is not None else DANCARConfig()
    dev = resolve_device(cfg.device)
    eval_target = val_graph if val_graph is not None else graph

    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=dev if dev.type == "cuda" else "cpu")
    gen.manual_seed(cfg.seed)

    model = DANCARModel(
        n_nodes=graph.n_nodes,
        dim=cfg.dim,
        mode=cfg.mode,
        dag_factor=cfg.dag_factor,
        init_radius=cfg.init_radius,
        min_radius=max(cfg.margin * 0.25, 1e-4),
        init_scale=cfg.init_scale,
        seed=cfg.seed,
    ).to(dev)

    if init_arrangement is not None:
        model.load_from_arrangement(init_arrangement)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    ) if cfg.weight_decay > 0.0 else torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
    )

    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    if cfg.lr_schedule == "cosine" and cfg.epochs > 1:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs, eta_min=cfg.learning_rate * 0.02
        )
    elif cfg.lr_schedule == "step" and cfg.lr_drops > 0 and cfg.epochs >= cfg.lr_drops:
        step_sz = max(cfg.epochs // cfg.lr_drops, 1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_sz, gamma=0.5)

    edges_t = torch.tensor(graph.edges, dtype=torch.long, device=dev)
    n_edges = graph.n_edges
    n_nodes = graph.n_nodes
    all_verts_t = torch.arange(n_nodes, dtype=torch.long, device=dev)

    eff_bs_pos = min(cfg.batch_size_pos, max(n_edges, 1))
    eff_bs_neg = (
        cfg.batch_size_neg
        if cfg.batch_size_neg is not None
        else min(max(eff_bs_pos * 10, n_nodes * 4), max(n_nodes * (n_nodes - 1), 1))
    )
    eff_bs_anc = (
        cfg.batch_size_anc
        if cfg.batch_size_anc is not None
        else min(max(eff_bs_pos * 2, n_nodes), n_nodes)
    )

    steps_per_epoch = max((n_edges + eff_bs_pos - 1) // eff_bs_pos, 1)
    neg_sampler = _DeviceNegativeSampler(graph, dev, cfg.neg_sampling, gen)

    history: list[EpochRecord] = []
    best_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if n_edges > eff_bs_pos:
            perm = torch.randperm(n_edges, generator=gen, device=dev)
            shuffled_edges = edges_t[perm]
        else:
            shuffled_edges = edges_t

        sum_tot = 0.0
        sum_pos = 0.0
        sum_neg = 0.0
        sum_anc = 0.0

        for step_i in range(steps_per_epoch):
            if n_edges > 0:
                s = step_i * eff_bs_pos
                e = min(s + eff_bs_pos, n_edges)
                pos_batch = shuffled_edges[s:e]
                pos_u, pos_v = pos_batch[:, 0], pos_batch[:, 1]
            else:
                pos_u = torch.empty((0,), dtype=torch.long, device=dev)
                pos_v = torch.empty((0,), dtype=torch.long, device=dev)

            neg_u, neg_v = neg_sampler.sample(eff_bs_neg)

            if cfg.mode == "dancar" and cfg.lambda_anchor > 0.0:
                if eff_bs_anc >= n_nodes:
                    anc_v = all_verts_t
                else:
                    anc_v = torch.randint(0, n_nodes, (eff_bs_anc,), generator=gen, device=dev)
            else:
                anc_v = None

            optimizer.zero_grad(set_to_none=True)
            loss, batch_m = model.compute_losses(
                pos_u,
                pos_v,
                neg_u,
                neg_v,
                anc_v,
                margin=cfg.margin,
                lambda_pos=cfg.lambda_pos,
                lambda_neg=cfg.lambda_neg,
                lambda_anchor=cfg.lambda_anchor,
                lambda_uniform_radius=cfg.lambda_uniform_radius,
            )
            if loss.requires_grad:
                loss.backward()
                optimizer.step()

            sum_tot += batch_m["loss_total"]
            sum_pos += batch_m["loss_pos"]
            sum_neg += batch_m["loss_neg"]
            sum_anc += batch_m["loss_anc"]

        curr_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        do_eval = (cfg.eval_every > 0 and epoch % cfg.eval_every == 0) or (epoch == cfg.epochs)
        val_f1: float | None = None
        val_prc: float | None = None
        val_rec: float | None = None
        anc_rate: float | None = None

        if do_eval:
            arr_snap = model.to_arrangement(nodes=graph.nodes)
            eval_m = evaluate_reconstruction(eval_target, arr_snap)
            val_f1 = eval_m.f1
            val_prc = eval_m.precision
            val_rec = eval_m.recall
            anc_rate = eval_m.anchor_violation_rate
            # Prefer zero anchor violation ties and higher F1
            score_key = val_f1 - 0.05 * (anc_rate or 0.0)
            if score_key >= best_f1:
                best_f1 = score_key
                best_epoch = epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        rec = EpochRecord(
            epoch=epoch,
            elapsed_sec=time.perf_counter() - t0,
            lr=curr_lr,
            loss_total=sum_tot / steps_per_epoch,
            loss_pos=sum_pos / steps_per_epoch,
            loss_neg=sum_neg / steps_per_epoch,
            loss_anc=sum_anc / steps_per_epoch,
            val_f1=val_f1,
            val_precision=val_prc,
            val_recall=val_rec,
            anchor_violation_rate=anc_rate,
        )
        history.append(rec)
        if callback is not None:
            callback(rec)

    if cfg.restore_best and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = cfg.epochs

    final_arr = model.to_arrangement(nodes=graph.nodes)
    final_metrics = evaluate_reconstruction(eval_target, final_arr)
    return TrainingResult(
        arrangement=final_arr,
        metrics=final_metrics,
        history=history,
        config=cfg,
        device_used=str(dev),
        best_epoch=best_epoch,
    )


def fit_disk_embedding(
    graph: DirectedGraph,
    *,
    dim: int = 2,
    epochs: int = 400,
    margin: float = 0.02,
    learning_rate: float = 5e-2,
    lambda_neg: float = 1.0,
    lambda_uniform_radius: float = 0.0,
    device: str = "auto",
    seed: int = 42,
) -> TrainingResult:
    """Convenience wrapper fitting Disk Embedding (anchors tied to centers, ``dag_factor=1.0``)."""
    cfg = DANCARConfig(
        dim=dim,
        mode="disk",
        dag_factor=1.0,
        epochs=epochs,
        margin=margin,
        learning_rate=learning_rate,
        lambda_neg=lambda_neg,
        lambda_anchor=0.0,
        lambda_uniform_radius=lambda_uniform_radius,
        device=device,
        seed=seed,
    )
    return fit_dancar(graph, cfg)
