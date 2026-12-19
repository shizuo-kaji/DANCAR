"""PyTorch DANCAR and Disk Embedding module with smooth radius parametrization."""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .arrangement import Arrangement
from .graph import NodeLabel


def _inv_softplus(y: float) -> float:
    if y <= 0.0:
        raise ValueError("_inv_softplus requires y > 0.")
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


class DANCARModel(nn.Module):
    """Differentiable Nested Subspace Arrangement in :math:`\\mathbb{R}^d`.

    Parameters
    ----------
    n_nodes :
        Number of vertices :math:`|V|`.
    dim :
        Euclidean embedding dimension :math:`d`.
    mode :
        ``"dancar"`` learns independent centers :math:`c_v`, anchors :math:`x_v`, and radii :math:`r_v`;
        ``"disk"`` ties :math:`x_v \\equiv c_v` and uses ``dag_factor=1.0`` (Disk Embedding for DAGs).
    dag_factor :
        Optional override for :math:`\\alpha_{\\text{dag}}`. Defaults to ``0.0`` for ``"dancar"``
        and ``1.0`` for ``"disk"``.
    init_radius :
        Initial disk radius :math:`r_v(0)` (Paper §5 uses ``0.1``).
    min_radius :
        Strict lower bound on disk radii :math:`r_{\\min} > 0`.
    init_scale :
        Centers are initialized uniformly on :math:`[-\\text{init\\_scale}, +\\text{init\\_scale}]^d`
        with :math:`x_v(0) = c_v(0)` (Paper §5 uses ``1.0``).
    seed :
        Optional seed for reproducible parameter initialization.
    """

    def __init__(
        self,
        n_nodes: int,
        dim: int = 2,
        *,
        mode: Literal["dancar", "disk"] = "dancar",
        dag_factor: float | None = None,
        init_radius: float = 0.1,
        min_radius: float = 1e-4,
        init_scale: float = 1.0,
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        if n_nodes < 1 or dim < 1:
            raise ValueError(f"Expected n_nodes >= 1 and dim >= 1, got ({n_nodes}, {dim}).")
        if mode not in ("dancar", "disk"):
            raise ValueError(f"Unknown mode {mode!r}; choose 'dancar' or 'disk'.")
        if init_radius <= min_radius:
            min_radius = init_radius * 0.1

        self.n_nodes = int(n_nodes)
        self.dim = int(dim)
        self.mode = mode
        self.dag_factor = float((1.0 if mode == "disk" else 0.0) if dag_factor is None else dag_factor)
        self.min_radius = float(min_radius)

        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(int(seed))

        init_c = (2.0 * torch.rand((n_nodes, dim), generator=gen, dtype=torch.float32) - 1.0) * float(init_scale)
        raw_r0 = _inv_softplus(float(init_radius) - self.min_radius)

        self.centers = nn.Parameter(init_c)
        self.raw_radii = nn.Parameter(torch.full((n_nodes,), raw_r0, dtype=torch.float32))
        if mode == "dancar":
            self.anchors: nn.Parameter | None = nn.Parameter(init_c.clone())
        else:
            self.register_parameter("anchors", None)

    @property
    def radii(self) -> torch.Tensor:
        return self.min_radius + F.softplus(self.raw_radii)

    @property
    def effective_anchors(self) -> torch.Tensor:
        return self.centers if self.anchors is None else self.anchors

    def compute_losses(
        self,
        pos_u: torch.Tensor,
        pos_v: torch.Tensor,
        neg_u: torch.Tensor,
        neg_v: torch.Tensor,
        anc_v: torch.Tensor | None,
        *,
        margin: float = 0.01,
        lambda_pos: float = 1.0,
        lambda_neg: float = 1.0,
        lambda_anchor: float = 1.0,
        lambda_uniform_radius: float = 0.0,
        eps: float = 1e-10,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total loss and component dictionary for a mini-batch (Paper Eqs. 1–4)."""
        r = self.radii
        c = self.centers
        x = self.effective_anchors

        total = c.new_zeros(())
        metrics: dict[str, float] = {}

        if lambda_pos > 0.0 and pos_u.numel() > 0:
            d_pos = torch.sqrt(torch.sum((c[pos_u] - x[pos_v]) ** 2, dim=1) + eps)
            lhs_pos = d_pos + self.dag_factor * r[pos_v] - r[pos_u] + margin
            loss_pos = torch.mean(F.relu(lhs_pos))
            total = total + lambda_pos * loss_pos
            metrics["loss_pos"] = float(loss_pos.detach().item())
        else:
            metrics["loss_pos"] = 0.0

        if lambda_neg > 0.0 and neg_u.numel() > 0:
            d_neg = torch.sqrt(torch.sum((c[neg_u] - x[neg_v]) ** 2, dim=1) + eps)
            # Matches exact reconstruction boundary: d(c_u, x_v) + dag_factor * r_v >= r_u + margin
            lhs_neg = r[neg_u] - self.dag_factor * r[neg_v] - d_neg + margin
            loss_neg = torch.mean(F.relu(lhs_neg))
            total = total + lambda_neg * loss_neg
            metrics["loss_neg"] = float(loss_neg.detach().item())
        else:
            metrics["loss_neg"] = 0.0

        if self.mode == "dancar" and lambda_anchor > 0.0 and anc_v is not None and anc_v.numel() > 0:
            d_anc = torch.sqrt(torch.sum((c[anc_v] - x[anc_v]) ** 2, dim=1) + eps)
            loss_anc = torch.mean(F.relu(d_anc - r[anc_v] + margin))
            total = total + lambda_anchor * loss_anc
            metrics["loss_anc"] = float(loss_anc.detach().item())
        else:
            metrics["loss_anc"] = 0.0

        if lambda_uniform_radius > 0.0:
            loss_rad = (torch.max(r) - torch.min(r)) ** 2
            total = total + lambda_uniform_radius * loss_rad
            metrics["loss_rad"] = float(loss_rad.detach().item())

        metrics["loss_total"] = float(total.detach().item())
        return total, metrics

    @torch.no_grad()
    def load_from_arrangement(self, arrangement: Arrangement) -> None:
        if arrangement.n_nodes != self.n_nodes or arrangement.dim != self.dim:
            raise ValueError("Arrangement shape does not match model dimensions.")
        device = self.centers.device
        self.centers.copy_(torch.as_tensor(arrangement.centers, dtype=torch.float32, device=device))
        if self.anchors is not None:
            self.anchors.copy_(torch.as_tensor(arrangement.anchors, dtype=torch.float32, device=device))
        clamped_r = np.maximum(arrangement.radii - self.min_radius, 1e-6)
        raw_r = np.where(clamped_r > 20.0, clamped_r, np.log(np.expm1(clamped_r)))
        self.raw_radii.copy_(torch.as_tensor(raw_r, dtype=torch.float32, device=device))

    @torch.no_grad()
    def to_arrangement(self, nodes: Sequence[NodeLabel] | None = None) -> Arrangement:
        c = self.centers.detach().cpu().numpy().astype(np.float64)
        r = self.radii.detach().cpu().numpy().astype(np.float64)
        x = self.effective_anchors.detach().cpu().numpy().astype(np.float64)
        return Arrangement(
            centers=c,
            radii=r,
            anchors=x,
            dag_factor=self.dag_factor,
            nodes=tuple(nodes) if nodes is not None else tuple(range(self.n_nodes)),
        )
