#!/usr/bin/env python3
"""Core FiLM Conditioning, Scatter Reductions, Residual Decoders, and Ranking Losses for R2G2.0-PPA."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def stable_signed_log1p(x: torch.Tensor) -> torch.Tensor:
    """Scale-robust cross-magnitude compression: sign(x) * log1p(|x|) with NaN/Inf sanitization."""
    x_f = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
    return torch.sign(x_f) * torch.log1p(x_f.abs())


def scatter_mean_1d(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Pure-PyTorch segment mean reduction (no external torch_scatter binary required)."""
    out = torch.zeros((dim_size, src.size(1)), device=src.device, dtype=src.dtype)
    cnt = torch.zeros((dim_size, 1), device=src.device, dtype=src.dtype)
    out.index_add_(0, index, src)
    cnt.index_add_(0, index, torch.ones((src.size(0), 1), device=src.device, dtype=src.dtype))
    return out / cnt.clamp_min(1.0)


def scatter_max_1d(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Pure-PyTorch segment max reduction compatible with fp32/bf16 autograd."""
    out = torch.full((dim_size, src.size(1)), float("-inf"), device=src.device, dtype=src.dtype)
    out = out.index_reduce(0, index, src, "amax", include_self=False)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


class FiLMGenerator(nn.Module):
    """Maps a normalized configuration conditioning vector [B, cond_dim] into per-layer (gamma, beta)."""

    def __init__(self, cond_dim: int, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_layers * 2 * hidden_dim),
        )
        # Zero-init final projection so initial modulation is identity: (1 + 0) * h + 0
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_cond: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        bsz = x_cond.size(0)
        raw = self.net(x_cond).view(bsz, self.num_layers, 2, self.hidden_dim)
        return [(raw[:, l, 0, :], raw[:, l, 1, :]) for l in range(self.num_layers)]


class DeepResidualDecoder(nn.Module):
    """Conditioned residual FiLM decoder supporting single-graph and disjoint multi-graph mini-batches."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        cond_dim: int = 10,
        out_dim: int = 1,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.num_blocks = int(num_blocks)
        self.in_proj = nn.Sequential(nn.Linear(in_dim + cond_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(self.num_blocks)
        ])
        self.film = FiLMGenerator(cond_dim, hidden_dim, num_layers=self.num_blocks)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, out_dim))

    def forward(
        self,
        h: torch.Tensor,
        x_cond: torch.Tensor,
        entity_batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = x_cond.size(0)
        if bsz == 1:
            cond_exp = x_cond.expand(h.size(0), -1)
        elif entity_batch is not None:
            cond_exp = x_cond[entity_batch]
        else:
            cond_exp = x_cond
        z = self.in_proj(torch.cat([h, cond_exp], dim=-1))
        gammas_betas = self.film(x_cond)
        for blk, (gamma, beta) in zip(self.blocks, gammas_betas):
            if bsz == 1:
                gm, bm = gamma, beta
            elif entity_batch is not None:
                gm, bm = gamma[entity_batch], beta[entity_batch]
            else:
                gm, bm = gamma, beta
            z = z + (1.0 + gm) * blk(z) + bm
        return self.head(z).squeeze(-1)


def composite_ranking_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    lower_is_better: bool = True,
    huber_delta: float = 0.20,
    lambda_rank: float = 0.35,
    lambda_asym: float = 0.08,
) -> torch.Tensor:
    """Scale-calibrated Huber + within-design pairwise ranking + asymmetric tail loss.

    Args:
      preds, targets: [K] predictions and ground-truth targets for K configurations of one design.
    """
    p = preds.reshape(-1)
    y = targets.reshape(-1)
    loss_reg = F.huber_loss(p, y, delta=huber_delta)

    # Asymmetric tail penalty discourages overly optimistic predictions
    err = (y - p) if lower_is_better else (p - y)
    loss_asym = F.relu(err).mean()

    loss_rank = p.new_tensor(0.0)
    k = p.numel()
    if k >= 2:
        dy = y.unsqueeze(1) - y.unsqueeze(0)
        dp = p.unsqueeze(1) - p.unsqueeze(0)
        mask = dy.abs() > 1e-4
        if mask.any():
            sgn = torch.sign(dy[mask])
            scale = dy[mask].abs().clamp(min=0.05, max=2.0)
            loss_rank = (F.softplus(-sgn * dp[mask] * 4.0) * scale).mean()

    return loss_reg + lambda_rank * loss_rank + lambda_asym * loss_asym
