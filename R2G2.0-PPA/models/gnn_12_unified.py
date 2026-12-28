#!/usr/bin/env python3
"""Unified 12-Model Multi-View GNN (+Graph Transformer) Predictor Suite for R2G2.0-PPA.

Covers 12 architectures under equal-parameter budgeting (300K +/- 5%):
  - 3 Homogeneous Base GNNs: GINE, GAT (GATv2), ResGatedGCN
  - 3 Heterogeneous Base GNNs: HAN, HGT, RGCN
  - 6 Linear-Attention Graph Transformer (+GT) Variants:
    GINE+GT, GAT+GT, ResGatedGCN+GT, HAN+GT, HGT+GT, RGCN+GT

Key design features:
  1. signed_log1p cross-scale input compression spanning 50-gate to 1M+-gate circuits.
  2. Edge-to-Node Pre-Injection for HGT and RGCN so rich multi-view edge attributes
     (16D-42D across Views C/D/E/F) participate in message passing.
  3. Native disjoint multi-graph batching mathematically identical to single-graph forward,
     with per-graph FiLM conditioning and zero cross-graph attention leakage.
  4. Backward-compatible feature dimension slicing (25D/29D checkpoints on 35D/39D graphs).
"""
from __future__ import annotations

import math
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

from film_blocks import (
    DeepResidualDecoder,
    FiLMGenerator,
    scatter_max_1d,
    scatter_mean_1d,
    stable_signed_log1p,
)

BASE_MODELS = ("GINE", "GAT", "ResGatedGCN", "HAN", "HGT", "RGCN")
ALL_12_MODELS = (
    "GINE", "GAT", "ResGatedGCN", "HAN", "HGT", "RGCN",
    "GINE+GT", "GAT+GT", "ResGatedGCN+GT", "HAN+GT", "HGT+GT", "RGCN+GT",
)


def collate_hetero_batch(
    graph_list: list[HeteroData],
    node_types: list[str],
    edge_types: list[tuple[str, str, str]],
    device: torch.device,
) -> HeteroData:
    """Collate same-view HeteroData instances into one disjoint mini-batch graph."""
    bsz = len(graph_list)
    if bsz == 1:
        g0 = graph_list[0]
        return g0 if g0.u.device == device else g0.to(device, non_blocking=True)

    batch_g = HeteroData()
    batch_g.view_name = str(graph_list[0].view_name)
    batch_g.num_graphs = bsz

    gate_counts = [int(g.num_base_gates) for g in graph_list]
    net_counts = [int(g.num_base_nets) for g in graph_list]
    wlg_counts = [int(g.num_wl_groups) for g in graph_list]

    gate_offsets, net_offsets, wlg_offsets = [], [], []
    cg = cn = cw = 0
    for gc, nc, wc in zip(gate_counts, net_counts, wlg_counts):
        gate_offsets.append(cg)
        net_offsets.append(cn)
        wlg_offsets.append(cw)
        cg += gc
        cn += nc
        cw += wc

    batch_g.num_base_gates = cg
    batch_g.num_base_nets = cn
    batch_g.num_wl_groups = cw

    arange_b = torch.arange(bsz, device=device, dtype=torch.long)
    batch_g.gate_batch = torch.repeat_interleave(arange_b, torch.tensor(gate_counts, device=device, dtype=torch.long))
    batch_g.wl_group_batch = torch.repeat_interleave(arange_b, torch.tensor(wlg_counts, device=device, dtype=torch.long))
    batch_g.u = torch.cat(
        [g.u if g.u.device == device else g.u.to(device, non_blocking=True) for g in graph_list], dim=0
    )

    node_offsets: dict[str, list[int]] = {}
    for nt in node_types:
        xs, cnts, offs = [], [], []
        cur = 0
        for g in graph_list:
            x = g[nt].x if g[nt].x.device == device else g[nt].x.to(device, non_blocking=True)
            xs.append(x)
            n = int(x.size(0))
            offs.append(cur)
            cnts.append(n)
            cur += n
        node_offsets[nt] = offs
        batch_g[nt].x = torch.cat(xs, dim=0)
        batch_g[nt].batch = torch.repeat_interleave(arange_b, torch.tensor(cnts, device=device, dtype=torch.long))
        if nt == "net" and hasattr(graph_list[0]["net"], "wl_group_id"):
            wlg_parts = [
                (g["net"].wl_group_id if g["net"].wl_group_id.device == device else g["net"].wl_group_id.to(device, non_blocking=True))
                + wlg_offsets[b_i]
                for b_i, g in enumerate(graph_list)
            ]
            batch_g["net"].wl_group_id = torch.cat(wlg_parts, dim=0)

    for et in edge_types:
        s_t, _, d_t = et
        s_offs, d_offs = node_offsets[s_t], node_offsets[d_t]
        has_sgate = hasattr(graph_list[0][et], "source_gate_id")
        has_snet = hasattr(graph_list[0][et], "source_net_id")
        has_wlg = hasattr(graph_list[0][et], "wl_group_id")
        ea_dim = int(graph_list[0][et].edge_attr.size(-1))

        ei_parts, ea_parts, sg_parts, sn_parts, wl_parts = [], [], [], [], []
        for b_i, g in enumerate(graph_list):
            store = g[et]
            ei = store.edge_index
            if ei.size(1) == 0:
                continue
            if ei.device != device:
                ei = ei.to(device, non_blocking=True)
            ea = store.edge_attr if store.edge_attr.device == device else store.edge_attr.to(device, non_blocking=True)
            ei_parts.append(torch.stack([ei[0] + s_offs[b_i], ei[1] + d_offs[b_i]], dim=0))
            ea_parts.append(ea)
            if has_sgate:
                sg = store.source_gate_id if store.source_gate_id.device == device else store.source_gate_id.to(device, non_blocking=True)
                sg_parts.append(sg + gate_offsets[b_i])
            if has_snet:
                sn = store.source_net_id if store.source_net_id.device == device else store.source_net_id.to(device, non_blocking=True)
                sn_parts.append(sn + net_offsets[b_i])
            if has_wlg:
                wl = store.wl_group_id if store.wl_group_id.device == device else store.wl_group_id.to(device, non_blocking=True)
                wl_parts.append(wl + wlg_offsets[b_i])

        if ei_parts:
            batch_g[et].edge_index = torch.cat(ei_parts, dim=1)
            batch_g[et].edge_attr = torch.cat(ea_parts, dim=0)
            if has_sgate:
                batch_g[et].source_gate_id = torch.cat(sg_parts, dim=0)
            if has_snet:
                batch_g[et].source_net_id = torch.cat(sn_parts, dim=0)
            if has_wlg:
                batch_g[et].wl_group_id = torch.cat(wl_parts, dim=0)
        else:
            batch_g[et].edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
            batch_g[et].edge_attr = torch.empty((0, ea_dim), dtype=torch.float32, device=device)
            if has_sgate:
                batch_g[et].source_gate_id = torch.empty((0,), dtype=torch.long, device=device)
            if has_snet:
                batch_g[et].source_net_id = torch.empty((0,), dtype=torch.long, device=device)
            if has_wlg:
                batch_g[et].wl_group_id = torch.empty((0,), dtype=torch.long, device=device)

    return batch_g


class LinearGlobalAttentionLayer(nn.Module):
    """O(N) kernelized linear multi-head global attention with per-graph isolation."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, batch_idx: torch.Tensor | None = None, num_graphs: int = 1) -> torch.Tensor:
        N = h.size(0)
        if N == 0:
            return h
        H, d = self.num_heads, self.head_dim
        scale = 1.0 / math.sqrt(d)
        q = F.elu(self.q_proj(h).view(N, H, d) * scale) + 1.0
        k = F.elu(self.k_proj(h).view(N, H, d) * scale) + 1.0
        v = self.v_proj(h).view(N, H, d)

        if num_graphs <= 1 or batch_idx is None:
            kv = torch.einsum("nhd,nhe->hde", k, v)
            k_sum = k.sum(dim=0)
            num = torch.einsum("nhd,hde->nhe", q, kv)
            den = torch.einsum("nhd,hd->nh", q, k_sum).unsqueeze(-1).clamp_min(1e-6)
        else:
            kv_node = torch.einsum("nhd,nhe->nhde", k, v)
            kv = kv_node.new_zeros((num_graphs, H, d, d))
            kv.index_add_(0, batch_idx, kv_node)
            k_sum = k.new_zeros((num_graphs, H, d))
            k_sum.index_add_(0, batch_idx, k)
            num = torch.einsum("nhd,nhde->nhe", q, kv[batch_idx])
            den = (q * k_sum[batch_idx]).sum(dim=-1, keepdim=True).clamp_min(1e-6)

        out = (num / den).reshape(N, self.hidden_dim)
        return self.norm(h + self.drop(self.o_proj(out)))


class SemanticAttentionHeteroLayer(nn.Module):
    """HAN-style heterogeneous message passing: per-relation GATv2Conv + semantic mean aggregation."""

    def __init__(self, edge_types: list[tuple[str, str, str]], hidden_dim: int, heads: int = 2) -> None:
        super().__init__()
        convs = {}
        for et in edge_types:
            s, r, d = et
            fwd = (s, r, d)
            rev = (d, f"rev_{r}", s)
            convs[fwd] = GATv2Conv((hidden_dim, hidden_dim), hidden_dim // heads, heads=heads, edge_dim=hidden_dim, add_self_loops=False)
            convs[rev] = GATv2Conv((hidden_dim, hidden_dim), hidden_dim // heads, heads=heads, edge_dim=hidden_dim, add_self_loops=False)
        self.hetero_conv = HeteroConv(convs, aggr="mean")

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        bi_ei: dict[tuple[str, str, str], torch.Tensor],
        bi_ea: dict[tuple[str, str, str], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        out = self.hetero_conv(x_dict, bi_ei, edge_attr_dict=bi_ea)
        return {nt: out.get(nt, x_dict[nt]) for nt in x_dict}


class Unified12ModelSurrogate(nn.Module):
    """Unified interface for all 12 FiLM-conditioned multi-view circuit predictors."""

    def __init__(
        self,
        model_name: str,
        sample_graph: HeteroData,
        task_level: str,
        hidden_dim: int = 96,
        num_layers: int = 3,
        cond_dim: int = 10,
        num_heads: int = 4,
        decoder_layers: int = 2,
        node_in_dims: dict[str, int] | None = None,
        edge_in_dims: dict[str, int] | None = None,
        residual_gate_col: int | None = None,
    ) -> None:
        super().__init__()
        assert model_name in ALL_12_MODELS, f"Unsupported model: {model_name}"
        assert hidden_dim % num_heads == 0
        self.model_name = model_name
        self.use_gt = model_name.endswith("+GT")
        self.base_arch = model_name[:-3] if self.use_gt else model_name
        self.is_hetero = self.base_arch in ("HAN", "HGT")
        self.use_edge_pre_inject = self.base_arch in ("HGT", "RGCN")
        self.view_name = str(sample_graph.view_name)
        self.task_level = task_level
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.decoder_layers = decoder_layers
        self.node_types_sorted = sorted(sample_graph.node_types)
        self.edge_types_sorted = sorted(sample_graph.edge_types)
        self.residual_gate_col = residual_gate_col
        u_dim = int(sample_graph.u.size(-1))

        self.expected_node_in_dims = {
            nt: int(node_in_dims[nt]) if (node_in_dims and nt in node_in_dims) else int(sample_graph[nt].x.size(-1))
            for nt in self.node_types_sorted
        }
        self.expected_edge_in_dims = {
            "|".join(et): int(edge_in_dims["|".join(et)])
            if (edge_in_dims and "|".join(et) in edge_in_dims)
            else int(sample_graph[et].edge_attr.size(-1))
            for et in self.edge_types_sorted
        }

        self.node_encoders = nn.ModuleDict({
            nt: nn.Sequential(nn.Linear(self.expected_node_in_dims[nt], hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            for nt in self.node_types_sorted
        })
        self.edge_encoders = nn.ModuleDict({
            "|".join(et): nn.Sequential(nn.Linear(self.expected_edge_in_dims["|".join(et)], hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            for et in self.edge_types_sorted
        })
        self.edge_inject_norms = (
            nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types_sorted})
            if self.use_edge_pre_inject else None
        )
        self.u_encoder = nn.Sequential(nn.Linear(u_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.num_relations = max(1, len(self.edge_types_sorted) * 2)
        bi_metadata = (
            self.node_types_sorted,
            [et for et in self.edge_types_sorted] + [(et[2], f"rev_{et[1]}", et[0]) for et in self.edge_types_sorted],
        )

        for _ in range(num_layers):
            if self.base_arch == "GINE":
                self.convs.append(GINEConv(
                    nn=nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)),
                    edge_dim=hidden_dim,
                ))
            elif self.base_arch == "GAT":
                self.convs.append(GATv2Conv(hidden_dim, hidden_dim // num_heads, heads=num_heads, edge_dim=hidden_dim, add_self_loops=False))
            elif self.base_arch == "ResGatedGCN":
                self.convs.append(ResGatedGraphConv(hidden_dim, hidden_dim, edge_dim=hidden_dim))
            elif self.base_arch == "RGCN":
                self.convs.append(RGCNConv(hidden_dim, hidden_dim, num_relations=self.num_relations, num_bases=min(4, self.num_relations)))
            elif self.base_arch == "HAN":
                self.convs.append(SemanticAttentionHeteroLayer(self.edge_types_sorted, hidden_dim, heads=num_heads))
            elif self.base_arch == "HGT":
                self.convs.append(HGTConv(hidden_dim, hidden_dim, metadata=bi_metadata, heads=num_heads))

            if self.is_hetero:
                self.norms.append(nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types_sorted}))
            else:
                self.norms.append(nn.LayerNorm(hidden_dim))

        self.gt_layers = (
            nn.ModuleList([LinearGlobalAttentionLayer(hidden_dim, num_heads=num_heads) for _ in range(num_layers)])
            if self.use_gt else None
        )
        self.mpnn_film = FiLMGenerator(cond_dim, hidden_dim, num_layers=num_layers)
        self.edge_readout_proj = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        dec_in = hidden_dim * 3 if task_level == "graph" else hidden_dim * 2
        self.decoder = DeepResidualDecoder(dec_in, hidden_dim, cond_dim=cond_dim, out_dim=1, num_blocks=decoder_layers)

        if self.residual_gate_col is not None and self.task_level == "gate":
            head = getattr(self.decoder, "head", None)
            lin = head[-1] if isinstance(head, nn.Sequential) and len(head) > 0 else None
            if isinstance(lin, nn.Linear):
                nn.init.normal_(lin.weight, mean=0.0, std=0.01)
                nn.init.constant_(lin.bias, 0.05)

    def _slice_node_x(self, nt: str, x: torch.Tensor) -> torch.Tensor:
        exp = self.expected_node_in_dims[nt]
        return x[:, :exp] if x.size(-1) > exp else x

    def _slice_edge_attr(self, ek: str, ea: torch.Tensor) -> torch.Tensor:
        exp = self.expected_edge_in_dims[ek]
        return ea[:, :exp] if ea.size(-1) > exp else ea

    def _inject_edge_features(
        self, g: HeteroData, x_dict: dict[str, torch.Tensor], edge_embs: dict[tuple[str, str, str], torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        assert self.edge_inject_norms is not None
        edge_sum = {nt: x_dict[nt].new_zeros(x_dict[nt].shape) for nt in self.node_types_sorted}
        edge_cnt = {nt: x_dict[nt].new_zeros((x_dict[nt].size(0), 1)) for nt in self.node_types_sorted}
        for et in self.edge_types_sorted:
            ei = g[et].edge_index
            if ei.size(1) == 0:
                continue
            ea = edge_embs[et]
            s_t, _, d_t = et
            edge_sum[s_t].index_add_(0, ei[0], ea.to(edge_sum[s_t].dtype))
            edge_sum[d_t].index_add_(0, ei[1], ea.to(edge_sum[d_t].dtype))
            edge_cnt[s_t].index_add_(0, ei[0], edge_cnt[s_t].new_ones((ea.size(0), 1)))
            edge_cnt[d_t].index_add_(0, ei[1], edge_cnt[d_t].new_ones((ea.size(0), 1)))
        return {
            nt: self.edge_inject_norms[nt](x_dict[nt] + edge_sum[nt] / edge_cnt[nt].clamp_min(1.0))
            for nt in self.node_types_sorted
        }

    def _encode_hetero(self, g: HeteroData, x_cond: torch.Tensor):
        num_graphs = int(getattr(g, "num_graphs", 1))
        x_dict = {nt: self.node_encoders[nt](stable_signed_log1p(self._slice_node_x(nt, g[nt].x))) for nt in self.node_types_sorted}
        edge_embs, bi_ei, bi_ea = {}, {}, {}

        # Insert all forward edge types first, then reverse edge types (required by HGTConv HeteroLinear ordering)
        for et in self.edge_types_sorted:
            s, r, d = et
            ek = "|".join(et)
            ei = g[et].edge_index
            ea = self.edge_encoders[ek](stable_signed_log1p(self._slice_edge_attr(ek, g[et].edge_attr))) if ei.size(1) > 0 else x_dict[s].new_empty((0, self.hidden_dim))
            edge_embs[et] = ea
            bi_ei[(s, r, d)] = ei
            bi_ea[(s, r, d)] = ea
        for et in self.edge_types_sorted:
            s, r, d = et
            ei = g[et].edge_index
            bi_ei[(d, f"rev_{r}", s)] = torch.stack([ei[1], ei[0]], dim=0) if ei.size(1) > 0 else ei
            bi_ea[(d, f"rev_{r}", s)] = edge_embs[et]

        if self.use_edge_pre_inject:
            x_dict = self._inject_edge_features(g, x_dict, edge_embs)

        nt_batch = {nt: g[nt].batch for nt in self.node_types_sorted} if num_graphs > 1 else None
        cat_batch = torch.cat([nt_batch[nt] for nt in self.node_types_sorted], dim=0) if nt_batch is not None else None
        gammas_betas = self.mpnn_film(x_cond)
        total_nodes = sum(x_dict[nt].size(0) for nt in self.node_types_sorted)
        use_ckpt = self.training and total_nodes > 30000 and self.base_arch != "HGT"

        for l_idx, (conv, norm_dict, (gamma, beta)) in enumerate(zip(self.convs, self.norms, gammas_betas)):
            def _hetero_step(*tensors):
                cur_x = {nt: tensors[i] for i, nt in enumerate(self.node_types_sorted)}
                g_l, b_l = tensors[-2], tensors[-1]
                msg_dict = conv(cur_x, bi_ei, bi_ea) if self.base_arch == "HAN" else conv(cur_x, bi_ei)
                nx_list = []
                for nt in self.node_types_sorted:
                    msg = msg_dict.get(nt, cur_x[nt])
                    if msg is None:
                        msg = cur_x[nt]
                    gm, bm = (g_l[nt_batch[nt]], b_l[nt_batch[nt]]) if nt_batch is not None else (g_l, b_l)
                    nx_list.append(norm_dict[nt](cur_x[nt] + (1.0 + gm) * msg + bm))
                if self.gt_layers is not None:
                    counts = [t.size(0) for t in nx_list]
                    cat_h = self.gt_layers[l_idx](torch.cat(nx_list, dim=0), batch_idx=cat_batch, num_graphs=num_graphs)
                    nx_list = list(torch.split(cat_h, counts, dim=0))
                return tuple(nx_list)

            step_in = tuple(x_dict[nt] for nt in self.node_types_sorted) + (gamma, beta)
            out_t = grad_checkpoint(_hetero_step, *step_in, use_reentrant=False) if use_ckpt else _hetero_step(*step_in)
            x_dict = {nt: out_t[i] for i, nt in enumerate(self.node_types_sorted)}

        return x_dict, edge_embs, self.u_encoder(stable_signed_log1p(g.u))

    def _encode_homogeneous(self, g: HeteroData, x_cond: torch.Tensor):
        num_graphs = int(getattr(g, "num_graphs", 1))
        x_dict = {nt: self.node_encoders[nt](stable_signed_log1p(self._slice_node_x(nt, g[nt].x))) for nt in self.node_types_sorted}
        edge_embs = {}
        for et in self.edge_types_sorted:
            ek = "|".join(et)
            ei = g[et].edge_index
            edge_embs[et] = self.edge_encoders[ek](stable_signed_log1p(self._slice_edge_attr(ek, g[et].edge_attr))) if ei.size(1) > 0 else x_dict[et[0]].new_empty((0, self.hidden_dim))

        if self.use_edge_pre_inject:
            x_dict = self._inject_edge_features(g, x_dict, edge_embs)

        offsets, x_parts, cur = {}, [], 0
        for nt in self.node_types_sorted:
            offsets[nt] = cur
            x_parts.append(x_dict[nt])
            cur += x_dict[nt].size(0)
        h_all = torch.cat(x_parts, dim=0)
        all_batch = torch.cat([g[nt].batch for nt in self.node_types_sorted], dim=0) if num_graphs > 1 else None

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

        gammas_betas = self.mpnn_film(x_cond)
        use_ckpt = self.training and h_all.size(0) > 30000
        for l_idx, (conv, norm, (gamma, beta)) in enumerate(zip(self.convs, self.norms, gammas_betas)):
            def _homo_step(h_in: torch.Tensor, g_l: torch.Tensor, b_l: torch.Tensor) -> torch.Tensor:
                msg = conv(h_in, edge_index, edge_type) if self.base_arch == "RGCN" else conv(h_in, edge_index, edge_attr)
                gm, bm = (g_l[all_batch], b_l[all_batch]) if all_batch is not None else (g_l, b_l)
                h_out = norm(h_in + (1.0 + gm) * msg + bm)
                if self.gt_layers is not None:
                    h_out = self.gt_layers[l_idx](h_out, batch_idx=all_batch, num_graphs=num_graphs)
                return h_out

            h_all = grad_checkpoint(_homo_step, h_all, gamma, beta, use_reentrant=False) if use_ckpt else _homo_step(h_all, gamma, beta)

        node_embs = {nt: h_all[offsets[nt] : offsets[nt] + g[nt].x.size(0)] for nt in self.node_types_sorted}
        return node_embs, edge_embs, self.u_encoder(stable_signed_log1p(g.u))

    def forward(self, g: HeteroData, x_cond: torch.Tensor) -> torch.Tensor:
        num_graphs = int(getattr(g, "num_graphs", 1))
        node_embs, edge_embs, u_emb = self._encode_hetero(g, x_cond) if self.is_hetero else self._encode_homogeneous(g, x_cond)

        if self.task_level == "graph":
            all_h = torch.cat([node_embs[nt] for nt in self.node_types_sorted], dim=0)
            if num_graphs <= 1:
                g_mean = all_h.mean(dim=0, keepdim=True)
                g_max = all_h.max(dim=0, keepdim=True).values
            else:
                all_batch = torch.cat([g[nt].batch for nt in self.node_types_sorted], dim=0)
                g_mean = scatter_mean_1d(all_h, all_batch, num_graphs)
                g_max = scatter_max_1d(all_h, all_batch, num_graphs)
            return self.decoder(torch.cat([g_mean, g_max, u_emb], dim=-1), x_cond)

        if self.task_level == "gate":
            n_gates = int(g.num_base_gates)
            if "gate" in node_embs:
                gate_h = node_embs["gate"]
            else:
                rel = ("pin", "cell_arc", "pin")
                ei = g[rel].edge_index
                pin_h = node_embs["pin"]
                arc_h = self.edge_readout_proj(torch.cat([pin_h[ei[0]], pin_h[ei[1]], edge_embs[rel]], dim=-1))
                gate_h = scatter_mean_1d(arc_h, g[rel].source_gate_id, n_gates)
            if num_graphs <= 1:
                out = self.decoder(torch.cat([gate_h, u_emb.expand(n_gates, -1)], dim=-1), x_cond)
            else:
                eb = g.gate_batch
                out = self.decoder(torch.cat([gate_h, u_emb[eb]], dim=-1), x_cond, entity_batch=eb)
            if self.residual_gate_col is not None and "gate" in g.node_types and g["gate"].x.size(-1) > self.residual_gate_col:
                out = out + g["gate"].x[:, self.residual_gate_col].to(out.dtype)
            return out

        if self.task_level == "wl_group":
            n_groups = int(g.num_wl_groups)
            if "net" in node_embs:
                grp_h = scatter_mean_1d(node_embs["net"], g["net"].wl_group_id, n_groups)
            else:
                n_nets = int(g.num_base_nets)
                e_chunks, snet_chunks = [], []
                gid_of_net = torch.zeros(n_nets, dtype=torch.long, device=u_emb.device)
                has_net = torch.zeros(n_nets, dtype=torch.bool, device=u_emb.device)
                for et in self.edge_types_sorted:
                    if et[1] != "net_connection" or g[et].edge_index.size(1) == 0:
                        continue
                    ei = g[et].edge_index
                    eh = self.edge_readout_proj(torch.cat([node_embs[et[0]][ei[0]], node_embs[et[2]][ei[1]], edge_embs[et]], dim=-1))
                    e_chunks.append(eh)
                    sn = g[et].source_net_id
                    snet_chunks.append(sn)
                    gid_of_net[sn] = g[et].wl_group_id
                    has_net[sn] = True
                if e_chunks:
                    net_h = scatter_mean_1d(torch.cat(e_chunks, dim=0), torch.cat(snet_chunks, dim=0), n_nets)
                    grp_h = scatter_mean_1d(net_h[has_net], gid_of_net[has_net], n_groups)
                else:
                    grp_h = u_emb.new_zeros((n_groups, self.hidden_dim))
            if num_graphs <= 1:
                return self.decoder(torch.cat([grp_h, u_emb.expand(n_groups, -1)], dim=-1), x_cond)
            eb = g.wl_group_batch
            return self.decoder(torch.cat([grp_h, u_emb[eb]], dim=-1), x_cond, entity_batch=eb)

        raise ValueError(f"Unsupported task_level: {self.task_level}")


def infer_checkpoint_in_dims(state_dict: dict[str, torch.Tensor]) -> tuple[dict[str, int], dict[str, int]]:
    """Infer node/edge input dimensions from saved weights for backward-compatible slicing."""
    node_dims, edge_dims = {}, {}
    for k, v in state_dict.items():
        if k.startswith("node_encoders.") and k.endswith(".0.weight") and v.ndim == 2:
            node_dims[k[len("node_encoders.") : -len(".0.weight")]] = int(v.shape[1])
        elif k.startswith("edge_encoders.") and k.endswith(".0.weight") and v.ndim == 2:
            edge_dims[k[len("edge_encoders.") : -len(".0.weight")]] = int(v.shape[1])
    return node_dims, edge_dims


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def match_hidden_dim_for_budget(
    model_name: str,
    sample_graph: HeteroData,
    task_level: str,
    target_params: int = 300_000,
    num_layers: int = 3,
    num_heads: int = 4,
    decoder_layers: int = 2,
    cond_dim: int = 10,
    min_hidden: int = 32,
    max_hidden: int = 160,
) -> tuple[int, int]:
    """Binary-search hidden_dim (multiple of num_heads) to match iso-parameter budget (300K +/- 5%)."""
    candidates = list(range(min_hidden, max_hidden + 1, num_heads))
    lo, hi = 0, len(candidates) - 1
    cache: dict[int, int] = {}

    def _eval(idx: int) -> int:
        if idx not in cache:
            m = Unified12ModelSurrogate(
                model_name=model_name, sample_graph=sample_graph, task_level=task_level,
                hidden_dim=candidates[idx], num_layers=num_layers, cond_dim=cond_dim,
                num_heads=num_heads, decoder_layers=decoder_layers,
            )
            cache[idx] = count_parameters(m)
        return cache[idx]

    while lo < hi:
        mid = (lo + hi) // 2
        if _eval(mid) < target_params:
            lo = mid + 1
        else:
            hi = mid

    best_idx, best_diff = lo, abs(_eval(lo) - target_params)
    for nb in (lo - 1, lo + 1):
        if 0 <= nb < len(candidates):
            d = abs(_eval(nb) - target_params)
            if d < best_diff:
                best_diff, best_idx = d, nb
    return candidates[best_idx], _eval(best_idx)
