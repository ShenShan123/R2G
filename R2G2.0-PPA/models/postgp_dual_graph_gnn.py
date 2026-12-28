#!/usr/bin/env python3
"""Dual-Graph Pure GNN for Post-Synthesis & Post-Global-Placement Gate Congestion Prediction.

Combines:
  1. Bipartite logic-hypergraph message passing (gate <-> signal net, DE-HNN style)
  2. Gated physical spatial k-NN message passing (k=8, from Post-GP feature pack or virtual layout)
  3. Mean-variance decoupled local readout predicting both global chip congestion level (mu, sigma)
     and zero-mean intra-chip spatial hotspot residuals (z_hat)
  4. Hypergraph random-walk label smoothing utilities supporting L0_Raw, L1_2Hop, and L2_4Hop targets:
       y^(k) = (D_v^{-1} H D_e^{-1} H^T)^k y^(0)  over signal nets with deg <= 16.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLMMod(nn.Module):
    """Lightweight single-layer FiLM modulation from chip/config conditioning vector."""

    def __init__(self, cond_dim: int, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden * 2))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor, batch_idx: torch.Tensor) -> torch.Tensor:
        gb = self.proj(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        return h * (1.0 + gamma[batch_idx]) + beta[batch_idx]


class SpatialKNNLayerFlex(nn.Module):
    """Gated spatial k-NN message passing layer supporting 3D virtual or 4D Post-GP edge attributes."""

    def __init__(self, hidden: int, edge_dim: int) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(nn.Linear(hidden + edge_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.gate_proj = nn.Linear(hidden * 2, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        h_g: torch.Tensor,
        knn_src: torch.Tensor,
        knn_dst: torch.Tensor,
        knn_attr: torch.Tensor,
    ) -> torch.Tensor:
        if len(knn_src) == 0:
            return h_g
        ng, d = h_g.size(0), h_g.size(1)
        m = self.edge_mlp(torch.cat([h_g[knn_src], knn_attr], dim=-1))
        acc = torch.zeros(ng, d, device=h_g.device, dtype=m.dtype)
        cnt = torch.zeros(ng, 1, device=h_g.device, dtype=m.dtype)
        acc.index_add_(0, knn_dst, m)
        cnt.index_add_(0, knn_dst, torch.ones(len(knn_dst), 1, device=h_g.device, dtype=m.dtype))
        sp_msg = acc / cnt.clamp_min(1.0)
        g_coef = torch.sigmoid(self.gate_proj(torch.cat([h_g, sp_msg], dim=-1)))
        return self.norm(h_g + g_coef * sp_msg)


class DEHNNLayerFlex(nn.Module):
    """Bipartite gate-net hypergraph convolution layer supporting 2D (Post-Synth) or 6D (Post-GP) net features."""

    def __init__(self, hidden: int, net_dim: int, cond_dim: int) -> None:
        super().__init__()
        self.net_msg = nn.Sequential(nn.Linear(hidden + net_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.gate_msg = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.norm_n = nn.LayerNorm(hidden)
        self.norm_g = nn.LayerNorm(hidden)
        self.film = FiLMMod(cond_dim, hidden)

    def forward(
        self,
        h_g: torch.Tensor,
        h_n: torch.Tensor,
        g_sig: torch.Tensor,
        n_sig: torch.Tensor,
        net_feat: torch.Tensor,
        cond: torch.Tensor,
        batch_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ng, mn, d = h_g.size(0), h_n.size(0), h_g.size(1)
        n_sum = torch.zeros(mn, d, device=h_g.device, dtype=h_g.dtype)
        n_cnt = torch.zeros(mn, 1, device=h_g.device, dtype=h_g.dtype)
        n_sum.index_add_(0, n_sig, h_g[g_sig])
        n_cnt.index_add_(0, n_sig, torch.ones(len(n_sig), 1, device=h_g.device, dtype=h_g.dtype))
        h_n_new = self.norm_n(h_n + self.net_msg(torch.cat([n_sum / n_cnt.clamp_min(1.0), net_feat], dim=-1)))

        g_sum = torch.zeros(ng, d, device=h_g.device, dtype=h_g.dtype)
        g_cnt = torch.zeros(ng, 1, device=h_g.device, dtype=h_g.dtype)
        g_sum.index_add_(0, g_sig, h_n_new[n_sig])
        g_cnt.index_add_(0, g_sig, torch.ones(len(g_sig), 1, device=h_g.device, dtype=h_g.dtype))
        g_upd = self.gate_msg(torch.cat([h_g, g_sum / g_cnt.clamp_min(1.0)], dim=-1))
        h_g_new = self.norm_g(h_g + self.film(g_upd, cond, batch_idx))
        return h_g_new, h_n_new


class DecoupledDualGraphGNN(nn.Module):
    """Unified Dual-Graph Pure GNN (Logic Hypergraph + Spatial k-NN) with optional No-Graph MLP ablation."""

    def __init__(
        self,
        in_dim: int,
        net_dim: int,
        knn_edge_dim: int,
        cond_dim: int = 24,
        hidden: int = 128,
        num_layers: int = 5,
        use_graph: bool = True,
    ) -> None:
        super().__init__()
        self.use_graph = use_graph
        self.in_gate = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        if use_graph:
            self.in_net = nn.Sequential(nn.Linear(net_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
            self.layers = nn.ModuleList([DEHNNLayerFlex(hidden, net_dim, cond_dim) for _ in range(num_layers)])
            self.sp_layers = nn.ModuleList([SpatialKNNLayerFlex(hidden, knn_edge_dim) for _ in range(num_layers)])
        else:
            self.mlp_layers = nn.ModuleList([
                nn.Sequential(nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Linear(hidden * 2, hidden))
                for _ in range(num_layers)
            ])
            self.mlp_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])
            self.mlp_films = nn.ModuleList([FiLMMod(cond_dim, hidden) for _ in range(num_layers)])

        self.global_head = nn.Sequential(nn.Linear(hidden * 2 + cond_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 2))
        self.local_head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.rudy_aux_head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1))

    def forward(
        self,
        gx: torch.Tensor,
        net_feat: torch.Tensor,
        cond: torch.Tensor,
        batch_idx: torch.Tensor,
        g_sig: torch.Tensor,
        n_sig: torch.Tensor,
        knn_src: torch.Tensor,
        knn_dst: torch.Tensor,
        knn_attr: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h_g = self.in_gate(gx)
        if self.use_graph:
            h_n = self.in_net(net_feat)
            for li, layer in enumerate(self.layers):
                h_g, h_n = layer(h_g, h_n, g_sig, n_sig, net_feat, cond, batch_idx)
                h_g = self.sp_layers[li](h_g, knn_src, knn_dst, knn_attr)
        else:
            for li in range(len(self.mlp_layers)):
                h_g = self.mlp_norms[li](h_g + self.mlp_films[li](self.mlp_layers[li](h_g), cond, batch_idx))

        B, d = cond.size(0), h_g.size(1)
        g_sum = torch.zeros(B, d, device=h_g.device, dtype=h_g.dtype)
        g_cnt = torch.zeros(B, 1, device=h_g.device, dtype=h_g.dtype)
        g_sum.index_add_(0, batch_idx, h_g)
        g_cnt.index_add_(0, batch_idx, torch.ones(h_g.size(0), 1, device=h_g.device, dtype=h_g.dtype))
        g_mean = g_sum / g_cnt.clamp_min(1.0)

        g_max = torch.full((B, d), -1e4, device=h_g.device, dtype=h_g.dtype)
        g_max.scatter_reduce_(0, batch_idx.unsqueeze(-1).expand(-1, d), h_g, reduce="amax", include_self=True)

        glob_out = self.global_head(torch.cat([g_mean, g_max, cond], dim=-1))
        mu_hat = F.softplus(glob_out[:, 0])
        sig_hat = F.softplus(glob_out[:, 1]) + 1e-3

        z_raw = self.local_head(torch.cat([h_g, h_g - g_mean[batch_idx]], dim=-1)).squeeze(-1)
        z_sum = torch.zeros(B, device=h_g.device, dtype=z_raw.dtype)
        z_sum.index_add_(0, batch_idx, z_raw)
        z_hat = z_raw - (z_sum / g_cnt.squeeze(-1).clamp_min(1.0))[batch_idx]

        y_hat = (mu_hat[batch_idx] + sig_hat[batch_idx] * z_hat).clamp_min(0.0)
        rudy_hat = F.softplus(self.rudy_aux_head(h_g).squeeze(-1))
        return {"y_hat": y_hat, "mu_hat": mu_hat, "sig_hat": sig_hat, "z_hat": z_hat, "rudy_hat": rudy_hat}


def smooth_hypergraph_congestion(
    y_raw: np.ndarray,
    g_sig: np.ndarray,
    n_sig: np.ndarray,
    num_gates: int,
    num_nets: int,
    k_hops: int = 2,
    max_net_deg: int = 16,
) -> np.ndarray:
    """Apply k-step hypergraph random-walk label smoothing: y^(k) = (D_v^-1 H D_e^-1 H^T)^k y^(0).

    Filters out high-fanout global nets (deg > max_net_deg) before smoothing:
      - k_hops=0: L0_Raw (original 2.1 um GCell congestion)
      - k_hops=2: L1_2Hop (2-hop local circuit neighborhood smoothing)
      - k_hops=4: L2_4Hop (4-hop mesoscopic block-level congestion trend)
    """
    y = y_raw.astype(np.float64).copy()
    if k_hops <= 0 or len(g_sig) == 0:
        return y.astype(np.float32)

    deg_e = np.bincount(n_sig, minlength=num_nets)
    keep = (deg_e[n_sig] >= 2) & (deg_e[n_sig] <= max_net_deg)
    g_f, n_f = g_sig[keep], n_sig[keep]
    if len(g_f) == 0:
        return y.astype(np.float32)

    de = np.bincount(n_f, minlength=num_nets).astype(np.float64)
    dv = np.bincount(g_f, minlength=num_gates).astype(np.float64)
    has_nbr = dv > 0
    for _ in range(k_hops):
        net_avg = np.zeros(num_nets, dtype=np.float64)
        np.add.at(net_avg, n_f, y[g_f])
        net_avg = np.divide(net_avg, np.maximum(de, 1.0))

        gate_avg = np.zeros(num_gates, dtype=np.float64)
        np.add.at(gate_avg, g_f, net_avg[n_f])
        y = np.where(has_nbr, gate_avg / np.maximum(dv, 1.0), y)
    return y.astype(np.float32)
