#!/usr/bin/env python3
"""Decoupled Physics-Informed Multi-View GNN Predictor for R2G2.0-PPA.

Key architectural components:
  1. Decoupled Multi-Hop Topology Encoder (L=4 + Jumping Knowledge): runs the GNN ONCE per
     circuit netlist and reuses node embeddings across arbitrary batches of K physical configs.
  2. Analytical Post-Synth x 10D-Config Physics Module: computes vectorized area/utilization/
     routing pressure, shifted timing slack proxies (WNS/TNS), and 35D power decompositions.
  3. Multi-Head Config-Queried Cross-Attention + Physics-Weighted Dynamic Node Readouts.
  4. Exact Zero-Anchored Siamese Differential Head (`DeltaZeroAnchoredHead`) for log-ratio
     tasks (`total_power`, `total_wirelength`, `total_area`), guaranteeing y_hat(G, x_0) === 0.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.data import HeteroData
from torch_geometric.nn import (
    GATv2Conv,
    GINEConv,
    HGTConv,
    HeteroConv,
    RGCNConv,
    ResGatedGraphConv,
)

REPO_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_PKG_ROOT / "data_pipeline") not in sys.path:
    sys.path.insert(0, str(REPO_PKG_ROOT / "data_pipeline"))

from config_sampler import ConfigSpace10D  # noqa: E402
from film_blocks import DeepResidualDecoder, scatter_mean_1d, stable_signed_log1p  # noqa: E402
from gnn_12_unified import BASE_MODELS  # noqa: E402

LOG_RATIO_TASKS = {"total_power", "total_wirelength", "total_area"}


def compute_design_config_physics(g: HeteroData, x_cond: torch.Tensor) -> dict[str, torch.Tensor]:
    """Vectorized zero-leakage post-synthesis x 10D-config analytical physics for one design x K configs."""
    xc = x_cond.float()
    K = int(xc.size(0))
    u = g.u.float()
    if u.dim() == 1:
        u = u.unsqueeze(0)
    u_k = u.expand(K, -1)

    util = 20.0 + 50.0 * xc[:, 0]
    ar = torch.exp(math.log(0.5) + xc[:, 1] * math.log(4.0))
    log_ar = torch.log(ar.clamp_min(0.1))
    alpha = 0.80 + 0.45 * xc[:, 2]
    d_alpha = alpha - 1.0
    log_alpha = torch.log(alpha.clamp_min(0.2))
    addon = 0.30 * xc[:, 3]
    gp_pad = 4.0 * xc[:, 4]
    dp_pad = 4.0 * xc[:, 5]
    tns_frac = xc[:, 6]
    cts_sz = 10.0 + 30.0 * xc[:, 7]
    cts_dia = 50.0 + 100.0 * xc[:, 8]
    rtg_adj = 0.10 + 0.60 * xc[:, 9]

    inf_util = (util / 100.0) * (1.0 + 2.0 * torch.maximum(gp_pad, dp_pad) / 5.5)
    eff_pd = torch.clamp(torch.maximum(util / 100.0 + addon, inf_util + 0.03), 0.20, 0.92)

    synth_area = torch.expm1(u_k[:, 6].clamp(0.0, 20.0))
    n_io = torch.expm1(u_k[:, 3].clamp(0.0, 15.0))

    def _target_area(u_pct: torch.Tensor, ar_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ar_max = torch.maximum(ar_v, 1.0 / ar_v.clamp_min(0.1))
        min_area_pdn = (38.0 ** 2) * ar_max
        min_perim = n_io * 0.70
        sq_ar = torch.sqrt(ar_v.clamp_min(0.1))
        min_area_io = (min_perim / (2.0 * (sq_ar + 1.0 / sq_ar))) ** 2
        min_req = torch.maximum(min_area_pdn, min_area_io)
        nom_area = synth_area / (u_pct / 100.0).clamp_min(0.1)
        is_guard = nom_area < min_req
        scale_f = 1.0 + F.relu((70.0 - u_pct) / 50.0) * 0.45
        return torch.where(is_guard, min_req * scale_f, nom_area), is_guard.float()

    area_x, guarded_x = _target_area(util, ar)
    area_ref, _ = _target_area(torch.full_like(util, 45.0), torch.ones_like(ar))
    log_area_ratio = torch.log((area_x + 1.0) / (area_ref + 1.0))
    sqrt_area_ratio = torch.sqrt((area_x + 1.0) / (area_ref + 1.0)) - 1.0

    cts_buf_scale = 10.0 / cts_sz.clamp_min(5.0) - 0.5
    cts_dia_scale = 100.0 / cts_dia.clamp_min(20.0) - 1.0
    inf_excess = F.relu(inf_util - 0.72)
    pd_excess = F.relu(eff_pd - 0.78)
    rtg_stress = rtg_adj * eff_pd

    real_util = (synth_area / area_x.clamp_min(1.0)).clamp(0.0, 2.0)
    real_inf_util = (real_util * (1.0 + 2.0 * torch.maximum(gp_pad, dp_pad) / 5.5)).clamp(0.0, 4.0)
    cong_pressure = (real_inf_util / (1.0 - rtg_adj).clamp_min(0.15)).clamp(0.0, 10.0)
    log_pin_density = (u_k[:, 2] - torch.log1p(area_x.clamp_min(0.0))).clamp(-10.0, 10.0)
    log_gate_density = (u_k[:, 0] - torch.log1p(area_x.clamp_min(0.0))).clamp(-10.0, 10.0)
    aspect_dist = log_ar.abs()
    wl_rent_proxy = sqrt_area_ratio * torch.log1p(u_k[:, 7].clamp_min(0.0))
    cts_seq_proxy = cts_buf_scale * u_k[:, 4].clamp(0.0, 1.0)
    t_ratio = (u_k[:, 10] / u_k[:, 11].clamp_min(1e-3)).clamp(0.0, 5.0)

    base_u_phys = torch.stack([
        xc[:, 0], log_ar, aspect_dist, d_alpha, log_alpha, addon,
        gp_pad / 4.0, dp_pad / 4.0, tns_frac, cts_buf_scale, cts_dia_scale,
        rtg_adj, inf_util, eff_pd, real_util, real_inf_util, cong_pressure,
        log_pin_density, log_gate_density, log_area_ratio, sqrt_area_ratio,
        wl_rent_proxy, cts_seq_proxy, t_ratio, guarded_x, inf_excess,
        pd_excess, rtg_stress, d_alpha * tns_frac,
    ], dim=-1)

    out: dict[str, torch.Tensor] = {}
    u_chunks: list[torch.Tensor] = [base_u_phys]

    if "gate" in g.node_types:
        gx = g["gate"].x.float()
        n_g = gx.size(0)
        if n_g > 0:
            is_seq = gx[:, 3].clamp(0.0, 1.0)
            slk, arr = gx[:, 23], gx[:, 21]
            has_t = ((slk < 0.999) | (arr > 1e-4)).float()
            eff_slk = (slk.unsqueeze(0) + d_alpha.unsqueeze(1)).clamp(-5.0, 5.0)
            has_t_2d = has_t.unsqueeze(0)

            viol_0 = F.relu(-eff_slk) * has_t_2d
            viol_10 = F.relu(0.10 - eff_slk) * has_t_2d
            viol_20 = F.relu(0.20 - eff_slk) * has_t_2d
            nc_0 = torch.sigmoid(-12.0 * eff_slk) * has_t_2d
            nc_15 = torch.sigmoid(-12.0 * (eff_slk - 0.15)) * has_t_2d
            tns_stress = viol_20 * tns_frac.unsqueeze(1)
            wire_s = torch.log1p(gx[:, 9].clamp_min(0.0)).unsqueeze(0) * sqrt_area_ratio.unsqueeze(1)
            cts_s = (is_seq + gx[:, 24]).clamp_max(1.0).unsqueeze(0) * cts_buf_scale.unsqueeze(1)

            if has_t.sum() > 0.5:
                masked_slk = torch.where(has_t_2d > 0.5, eff_slk, torch.full_like(eff_slk, 10.0))
                min_eff_slk = masked_slk.min(dim=1).values.clamp(-5.0, 5.0)
            else:
                min_eff_slk = torch.zeros(K, device=xc.device, dtype=torch.float32)

            seq_2d = is_seq.unsqueeze(0)
            g_log_sum = torch.log1p(torch.stack([
                viol_0.sum(dim=1), viol_10.sum(dim=1), viol_20.sum(dim=1),
                (viol_0 * seq_2d).sum(dim=1), (viol_10 * seq_2d).sum(dim=1), (viol_20 * seq_2d).sum(dim=1),
                nc_0.sum(dim=1), nc_15.sum(dim=1),
            ], dim=-1).clamp_min(0.0))
            g_mean = torch.stack([
                viol_0.mean(dim=1), viol_10.mean(dim=1), viol_20.mean(dim=1),
                nc_0.mean(dim=1), nc_15.mean(dim=1), tns_stress.mean(dim=1),
                wire_s.mean(dim=1), cts_s.mean(dim=1),
            ], dim=-1)
            g_max_v = torch.stack([viol_0.max(dim=1).values, viol_20.max(dim=1).values], dim=-1)
            u_chunks.extend([min_eff_slk.unsqueeze(-1), g_log_sum, g_mean, g_max_v])

            crit_logits = (-8.0 * eff_slk.clamp(-3.0, 3.0)) - 20.0 * (1.0 - has_t_2d)
            out["gate_crit_w"] = torch.softmax(crit_logits, dim=-1)
            out["gate_viol_w"] = viol_20 / viol_20.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            if gx.size(1) >= 35:
                p_int = torch.expm1(gx[:, 25].clamp(0.0, 18.0)).sum()
                p_sw = torch.expm1(gx[:, 26].clamp(0.0, 18.0)).sum()
                p_lkg = torch.expm1(gx[:, 27].clamp(0.0, 18.0)).sum()
                p_tot = torch.expm1(gx[:, 28].clamp(0.0, 18.0)).sum().clamp_min(1e-6)
                dyn_f = ((p_int + p_sw) / p_tot).clamp(0.0, 1.5).expand(K)
                sw_f = (p_sw / p_tot).clamp(0.0, 1.5).expand(K)
                lkg_f = (p_lkg / p_tot).clamp(0.0, 1.5).expand(K)

                w_pwr = torch.softmax(gx[:, 34].clamp(-20.0, 0.0), dim=0)
                out["gate_pwr_w"] = w_pwr
                w_p_2d = w_pwr.unsqueeze(0)
                blow_2d = gx[:, 33].clamp(0.0, 10.0).unsqueeze(0)

                pw_sum = torch.stack([
                    (viol_0 * w_p_2d).sum(dim=1), (viol_10 * w_p_2d).sum(dim=1), (viol_20 * w_p_2d).sum(dim=1),
                    (nc_0 * w_p_2d).sum(dim=1), (nc_15 * w_p_2d).sum(dim=1), (tns_stress * w_p_2d).sum(dim=1),
                    (wire_s * w_p_2d).sum(dim=1), (cts_s * w_p_2d).sum(dim=1),
                    (blow_2d * viol_20 * w_p_2d).sum(dim=1), (blow_2d * nc_15 * w_p_2d).sum(dim=1),
                ], dim=-1)
                p_analytic = torch.stack([
                    dyn_f, sw_f, lkg_f, -log_alpha * dyn_f, sqrt_area_ratio * sw_f, log_area_ratio * sw_f,
                ], dim=-1)
                u_chunks.extend([pw_sum, p_analytic])
                pw_cliff_raw = w_p_2d * nc_15
                out["gate_pw_cliff_w"] = pw_cliff_raw / pw_cliff_raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            extra_d = 19 + (16 if gx.size(1) >= 35 else 0)
            u_chunks.append(torch.zeros((K, extra_d), device=xc.device, dtype=torch.float32))

    elif "pin" in g.node_types:
        px = g["pin"].x.float()
        if px.size(0) > 0:
            p_arr, p_slk = px[:, 7], px[:, 9]
            p_has_t = ((p_slk < 0.999) | (p_arr > 1e-4)).float()
            p_eff = (p_slk.unsqueeze(0) + d_alpha.unsqueeze(1)).clamp(-5.0, 5.0)
            p_ht_2d = p_has_t.unsqueeze(0)
            p_v0 = F.relu(-p_eff) * p_ht_2d
            p_v15 = F.relu(0.15 - p_eff) * p_ht_2d
            p_nc0 = torch.sigmoid(-12.0 * p_eff) * p_ht_2d
            p_nc15 = torch.sigmoid(-12.0 * (p_eff - 0.15)) * p_ht_2d

            if p_has_t.sum() > 0.5:
                p_min = torch.where(p_ht_2d > 0.5, p_eff, torch.full_like(p_eff, 10.0)).min(dim=1).values.clamp(-5.0, 5.0)
            else:
                p_min = torch.zeros(K, device=xc.device, dtype=torch.float32)

            p_log_sum = torch.log1p(torch.stack([p_v0.sum(dim=1), p_v15.sum(dim=1), p_nc0.sum(dim=1), p_nc15.sum(dim=1)], dim=-1).clamp_min(0.0))
            p_mean = torch.stack([p_v0.mean(dim=1), p_v15.mean(dim=1), p_nc0.mean(dim=1), p_nc15.mean(dim=1)], dim=-1)
            p_max = torch.stack([p_v0.max(dim=1).values, p_v15.max(dim=1).values], dim=-1)
            u_chunks.extend([p_min.unsqueeze(-1), p_log_sum, p_mean, p_max])
            out["pin_crit_w"] = torch.softmax((-8.0 * p_eff.clamp(-3.0, 3.0)) - 20.0 * (1.0 - p_ht_2d), dim=-1)
            out["pin_viol_w"] = p_v15 / p_v15.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            u_chunks.append(torch.zeros((K, 11), device=xc.device, dtype=torch.float32))

    out["u_phys"] = torch.nan_to_num(torch.cat(u_chunks, dim=-1), nan=0.0, posinf=10.0, neginf=-10.0)
    return out


class ConfigCrossAttentionPool(nn.Module):
    """Multi-head config-queried cross-attention over static node embeddings h_nt: [N, H]."""

    def __init__(self, hidden_dim: int, cond_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Sequential(nn.Linear(cond_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h_nt: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        K, N = cond.size(0), h_nt.size(0)
        if N == 0:
            return cond.new_zeros((K, self.hidden_dim))
        q = self.q_proj(cond).view(K, self.num_heads, self.head_dim).permute(1, 0, 2)
        k = self.k_proj(h_nt).view(N, self.num_heads, self.head_dim).permute(1, 2, 0)
        v = self.v_proj(h_nt).view(N, self.num_heads, self.head_dim).permute(1, 0, 2)
        attn = torch.softmax(torch.bmm(q, k) * self.scale, dim=-1)
        ctx = torch.bmm(attn, v).permute(1, 0, 2).reshape(K, self.hidden_dim)
        return self.out_proj(ctx)


class DeltaZeroAnchoredHead(nn.Module):
    """Exact zero-anchored Siamese differential head guaranteeing y_hat(G, x_0) === 0."""

    def __init__(self, rep_dim: int, phys_dim: int, hidden_dim: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.sens_net = nn.Sequential(
            nn.LayerNorm(rep_dim), nn.Linear(rep_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, phys_dim)
        )
        nn.init.normal_(self.sens_net[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.sens_net[-1].bias)
        self.base_phys_lin = nn.Linear(phys_dim, 1, bias=False)
        nn.init.normal_(self.base_phys_lin.weight, mean=0.0, std=0.01)
        self.nl_net = nn.Sequential(
            nn.Linear(rep_dim * 2 + phys_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1),
        )
        nn.init.normal_(self.nl_net[-1].weight, mean=0.0, std=0.005)
        nn.init.zeros_(self.nl_net[-1].bias)

    def forward(self, h0: torch.Tensor, dh: torch.Tensor, d_phys: torch.Tensor) -> torch.Tensor:
        d_phys_b = 5.0 * torch.tanh(d_phys / 5.0)
        bilin = (self.sens_net(h0) * d_phys_b).sum(dim=-1) + self.base_phys_lin(d_phys_b).squeeze(-1)
        nl_x = self.nl_net(torch.cat([h0, dh, d_phys_b], dim=-1)).squeeze(-1)
        nl_0 = self.nl_net(torch.cat([h0, torch.zeros_like(dh), torch.zeros_like(d_phys_b)], dim=-1)).squeeze(-1)
        return bilin + (nl_x - nl_0)


class DecoupledPhysicsSurrogate(nn.Module):
    """Decoupled 4-Layer Multi-View GNN + Config Cross-Attention + Analytical Physics Readout."""

    def __init__(
        self,
        base_arch: str,
        sample_graph: HeteroData,
        task_name: str,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.08,
        x0_vec: list[float] | None = None,
        force_no_diff: bool = False,
    ) -> None:
        super().__init__()
        assert base_arch in BASE_MODELS and hidden_dim % num_heads == 0
        self.base_arch = base_arch
        self.task_name = task_name
        self.use_diff_head = (task_name in LOG_RATIO_TASKS) and (not force_no_diff)
        self.is_hetero = base_arch in ("HAN", "HGT")
        self.use_edge_pre_inject = base_arch in ("HGT", "RGCN")
        self.view_name = str(sample_graph.view_name)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        self.node_types_sorted = sorted(sample_graph.node_types)
        self.edge_types_sorted = sorted(sample_graph.edge_types)

        if x0_vec is None:
            cs = ConfigSpace10D()
            x0_vec = cs.normalize(cs.baseline_cfg0)
        self.register_buffer("x0_buf", torch.tensor(x0_vec, dtype=torch.float32).view(1, 10))

        with torch.no_grad():
            probe_p = compute_design_config_physics(sample_graph, torch.zeros((1, 10), device=sample_graph.u.device))
        self.u_phys_dim = int(probe_p["u_phys"].size(-1))
        self.has_gate_pwr_w = "gate_pwr_w" in probe_p
        self.cond_dim = 10 + self.u_phys_dim

        self.node_encoders = nn.ModuleDict({
            nt: nn.Sequential(nn.Linear(int(sample_graph[nt].x.size(-1)), hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            for nt in self.node_types_sorted
        })
        self.edge_encoders = nn.ModuleDict({
            "|".join(et): nn.Sequential(nn.Linear(int(sample_graph[et].edge_attr.size(-1)), hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            for et in self.edge_types_sorted
        })
        self.edge_inject_norms = (
            nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types_sorted})
            if self.use_edge_pre_inject else None
        )
        self.u_encoder = nn.Sequential(nn.Linear(int(sample_graph.u.size(-1)) + self.u_phys_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.num_relations = max(1, len(self.edge_types_sorted) * 2)
        bi_metadata = (
            self.node_types_sorted,
            [et for et in self.edge_types_sorted] + [(et[2], f"rev_{et[1]}", et[0]) for et in self.edge_types_sorted],
        )

        for _ in range(num_layers):
            if base_arch == "GINE":
                self.convs.append(GINEConv(
                    nn=nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)),
                    edge_dim=hidden_dim,
                ))
            elif base_arch == "GAT":
                self.convs.append(GATv2Conv(hidden_dim, hidden_dim // num_heads, heads=num_heads, edge_dim=hidden_dim, add_self_loops=False))
            elif base_arch == "ResGatedGCN":
                self.convs.append(ResGatedGraphConv(hidden_dim, hidden_dim, edge_dim=hidden_dim))
            elif base_arch == "RGCN":
                self.convs.append(RGCNConv(hidden_dim, hidden_dim, num_relations=self.num_relations, num_bases=min(4, self.num_relations)))
            elif base_arch == "HGT":
                self.convs.append(HGTConv(hidden_dim, hidden_dim, metadata=bi_metadata, heads=num_heads))
            elif base_arch == "HAN":
                conv_dict = {}
                for et in self.edge_types_sorted:
                    rev_et = (et[2], f"rev_{et[1]}", et[0])
                    conv_dict[et] = GATv2Conv(hidden_dim, hidden_dim // num_heads, heads=num_heads, edge_dim=hidden_dim, add_self_loops=False)
                    conv_dict[rev_et] = GATv2Conv(hidden_dim, hidden_dim // num_heads, heads=num_heads, edge_dim=hidden_dim, add_self_loops=False)
                self.convs.append(HeteroConv(conv_dict, aggr="mean"))

            if self.is_hetero:
                self.norms.append(nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types_sorted}))
            else:
                self.norms.append(nn.LayerNorm(hidden_dim))

        self.jk_logits = nn.ParameterDict({nt: nn.Parameter(torch.zeros(num_layers)) for nt in self.node_types_sorted})
        self.static_att = nn.ModuleDict({
            nt: nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))
            for nt in self.node_types_sorted
        })
        self.cfg_cross_att = nn.ModuleDict({
            nt: ConfigCrossAttentionPool(hidden_dim, self.cond_dim, num_heads=num_heads)
            for nt in self.node_types_sorted
        })

        n_pool_slots = 4 * len(self.node_types_sorted) + 1
        if "gate" in self.node_types_sorted:
            n_pool_slots += 4 if self.has_gate_pwr_w else 2
        elif "pin" in self.node_types_sorted:
            n_pool_slots += 2

        self.rep_dim = hidden_dim * 2
        self.readout_proj = nn.Sequential(nn.Linear(n_pool_slots * hidden_dim, self.rep_dim), nn.LayerNorm(self.rep_dim), nn.GELU())

        if self.use_diff_head:
            self.diff_head = DeltaZeroAnchoredHead(self.rep_dim, self.u_phys_dim, hidden_dim, dropout=dropout)
            self.decoder, self.phys_skip = None, None
        else:
            self.diff_head = None
            self.decoder = DeepResidualDecoder(in_dim=self.rep_dim, hidden_dim=hidden_dim, cond_dim=self.cond_dim, out_dim=1, num_blocks=3)
            self.phys_skip = nn.Linear(self.u_phys_dim, 1)
            nn.init.normal_(self.phys_skip.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.phys_skip.bias)

    def _inject_edge_features(self, g: HeteroData, x_dict: dict[str, torch.Tensor], edge_embs: dict[tuple[str, str, str], torch.Tensor]):
        assert self.edge_inject_norms is not None
        out = {nt: x_dict[nt] for nt in self.node_types_sorted}
        for et in self.edge_types_sorted:
            ei = g[et].edge_index
            if ei.size(1) == 0:
                continue
            ea = edge_embs[et]
            s_nt, _, d_nt = et
            out[s_nt] = out[s_nt] + scatter_mean_1d(ea, ei[0], out[s_nt].size(0))
            out[d_nt] = out[d_nt] + scatter_mean_1d(ea, ei[1], out[d_nt].size(0))
        return {nt: self.edge_inject_norms[nt](out[nt]) for nt in self.node_types_sorted}

    def encode_topology(self, g: HeteroData) -> dict[str, torch.Tensor]:
        """Encode static circuit topology ONCE per design."""
        x_dict = {nt: self.node_encoders[nt](stable_signed_log1p(g[nt].x)) for nt in self.node_types_sorted}
        edge_embs = {
            et: (self.edge_encoders["|".join(et)](stable_signed_log1p(g[et].edge_attr)) if g[et].edge_index.size(1) > 0 else x_dict[et[0]].new_empty((0, self.hidden_dim)))
            for et in self.edge_types_sorted
        }
        if self.use_edge_pre_inject:
            x_dict = self._inject_edge_features(g, x_dict, edge_embs)

        layer_outs: dict[str, list[torch.Tensor]] = {nt: [] for nt in self.node_types_sorted}
        drop_p = self.dropout if self.training else 0.0

        if self.is_hetero:
            bi_ei, bi_ea = {}, {}
            for et in self.edge_types_sorted:
                bi_ei[et] = g[et].edge_index
                bi_ea[et] = edge_embs[et]
            for et in self.edge_types_sorted:
                rev_et = (et[2], f"rev_{et[1]}", et[0])
                bi_ei[rev_et] = g[et].edge_index.flip(0)
                bi_ea[rev_et] = edge_embs[et]

            total_nodes = sum(x_dict[nt].size(0) for nt in self.node_types_sorted)
            use_ckpt = self.training and total_nodes > 50000 and self.base_arch != "HGT"
            for conv, norm_dict in zip(self.convs, self.norms):
                def _hstep(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
                    cur_x = {nt: args[i] for i, nt in enumerate(self.node_types_sorted)}
                    msg_dict = conv(cur_x, bi_ei) if self.base_arch == "HGT" else conv(cur_x, bi_ei, edge_attr_dict=bi_ea)
                    res_list = []
                    for nt in self.node_types_sorted:
                        m = msg_dict.get(nt)
                        if m is None:
                            res_list.append(cur_x[nt])
                        else:
                            if drop_p > 0.0:
                                m = F.dropout(m, p=drop_p, training=True)
                            res_list.append(norm_dict[nt](cur_x[nt] + m))
                    return tuple(res_list)

                step_in = tuple(x_dict[nt] for nt in self.node_types_sorted)
                out_t = grad_checkpoint(_hstep, *step_in, use_reentrant=False) if use_ckpt else _hstep(*step_in)
                x_dict = {nt: out_t[i] for i, nt in enumerate(self.node_types_sorted)}
                for nt in self.node_types_sorted:
                    layer_outs[nt].append(x_dict[nt])
        else:
            offsets, x_parts, cur = {}, [], 0
            for nt in self.node_types_sorted:
                offsets[nt] = cur
                x_parts.append(x_dict[nt])
                cur += x_dict[nt].size(0)
            h_all = torch.cat(x_parts, dim=0)

            ei_parts, ea_parts, etype_parts = [], [], []
            for r_idx, et in enumerate(self.edge_types_sorted):
                ei = g[et].edge_index
                if ei.size(1) == 0:
                    continue
                ea = edge_embs[et]
                src, dst = ei[0] + offsets[et[0]], ei[1] + offsets[et[2]]
                m = ei.size(1)
                ei_parts.extend([torch.stack([src, dst], dim=0), torch.stack([dst, src], dim=0)])
                ea_parts.extend([ea, ea])
                etype_parts.extend([
                    torch.full((m,), 2 * r_idx, dtype=torch.long, device=h_all.device),
                    torch.full((m,), 2 * r_idx + 1, dtype=torch.long, device=h_all.device),
                ])
            edge_index = torch.cat(ei_parts, dim=1) if ei_parts else torch.empty((2, 0), dtype=torch.long, device=h_all.device)
            edge_attr = torch.cat(ea_parts, dim=0) if ea_parts else h_all.new_empty((0, self.hidden_dim))
            edge_type = torch.cat(etype_parts, dim=0) if etype_parts else torch.empty((0,), dtype=torch.long, device=h_all.device)

            use_ckpt = self.training and h_all.size(0) > 50000
            for conv, norm in zip(self.convs, self.norms):
                def _step(h_in: torch.Tensor) -> torch.Tensor:
                    msg = conv(h_in, edge_index, edge_type) if self.base_arch == "RGCN" else conv(h_in, edge_index, edge_attr)
                    if drop_p > 0.0:
                        msg = F.dropout(msg, p=drop_p, training=True)
                    return norm(h_in + msg)

                h_all = grad_checkpoint(_step, h_all, use_reentrant=False) if use_ckpt else _step(h_all)
                for nt in self.node_types_sorted:
                    layer_outs[nt].append(h_all[offsets[nt] : offsets[nt] + g[nt].x.size(0)])

        return {
            nt: sum(torch.softmax(self.jk_logits[nt], dim=0)[i] * layer_outs[nt][i] for i in range(self.num_layers))
            for nt in self.node_types_sorted
        }

    def _readout_configs(self, g_single: HeteroData, node_embs: dict[str, torch.Tensor], x_cond: torch.Tensor):
        K = int(x_cond.size(0))
        phys = compute_design_config_physics(g_single, x_cond)
        u_phys = phys["u_phys"]
        cond_full = torch.cat([x_cond.float(), u_phys], dim=-1)

        pool_chunks: list[torch.Tensor] = []
        for nt in self.node_types_sorted:
            h_nt = node_embs[nt]
            n_nt = h_nt.size(0)
            if n_nt > 0:
                p_mean = h_nt.mean(dim=0, keepdim=True).expand(K, -1)
                p_max = h_nt.max(dim=0, keepdim=True).values.expand(K, -1)
                s_w = torch.softmax(self.static_att[nt](h_nt).squeeze(-1), dim=0)
                p_satt = torch.matmul(s_w.unsqueeze(0), h_nt).expand(K, -1)
                p_catt = self.cfg_cross_att[nt](h_nt, cond_full)
            else:
                z = cond_full.new_zeros((K, self.hidden_dim), dtype=h_nt.dtype)
                p_mean = p_max = p_satt = p_catt = z
            pool_chunks.extend([p_mean, p_max, p_satt, p_catt])

            if nt == "gate":
                if n_nt > 0:
                    pool_chunks.append(torch.matmul(phys["gate_crit_w"].to(h_nt.dtype), h_nt))
                    pool_chunks.append(torch.matmul(phys["gate_viol_w"].to(h_nt.dtype), h_nt))
                    if self.has_gate_pwr_w:
                        pool_chunks.append(torch.matmul(phys["gate_pwr_w"].to(h_nt.dtype).unsqueeze(0), h_nt).expand(K, -1))
                        pool_chunks.append(torch.matmul(phys["gate_pw_cliff_w"].to(h_nt.dtype), h_nt))
                else:
                    for _ in range(4 if self.has_gate_pwr_w else 2):
                        pool_chunks.append(cond_full.new_zeros((K, self.hidden_dim), dtype=h_nt.dtype))
            elif nt == "pin" and "gate" not in self.node_types_sorted:
                if n_nt > 0:
                    pool_chunks.append(torch.matmul(phys["pin_crit_w"].to(h_nt.dtype), h_nt))
                    pool_chunks.append(torch.matmul(phys["pin_viol_w"].to(h_nt.dtype), h_nt))
                else:
                    for _ in range(2):
                        pool_chunks.append(cond_full.new_zeros((K, self.hidden_dim), dtype=h_nt.dtype))

        u_raw = stable_signed_log1p(g_single.u)
        if u_raw.dim() == 1:
            u_raw = u_raw.unsqueeze(0)
        pool_chunks.append(self.u_encoder(torch.cat([u_raw.expand(K, -1), u_phys.to(u_raw.dtype)], dim=-1)))
        return self.readout_proj(torch.cat(pool_chunks, dim=-1)), u_phys

    def predict_from_topology(self, g_single: HeteroData, node_embs: dict[str, torch.Tensor], x_cond: torch.Tensor) -> torch.Tensor:
        """Score K physical configurations [K, 10] reusing precomputed static node_embs."""
        if not self.use_diff_head:
            assert self.decoder is not None and self.phys_skip is not None
            rep_x, u_phys_x = self._readout_configs(g_single, node_embs, x_cond)
            cond_full = torch.cat([x_cond.float(), u_phys_x], dim=-1)
            return self.decoder(rep_x, cond_full) + self.phys_skip(10.0 * torch.tanh(u_phys_x / 10.0)).squeeze(-1)

        assert self.diff_head is not None
        K = int(x_cond.size(0))
        x_aug = torch.cat([self.x0_buf.to(x_cond.device), x_cond.float()], dim=0)
        rep_all, u_phys_all = self._readout_configs(g_single, node_embs, x_aug)
        return self.diff_head(rep_all[0:1].expand(K, -1), rep_all[1:] - rep_all[0:1], u_phys_all[1:] - u_phys_all[0:1])

    def forward(self, g_single: HeteroData, x_cond: torch.Tensor) -> torch.Tensor:
        return self.predict_from_topology(g_single, self.encode_topology(g_single), x_cond)
