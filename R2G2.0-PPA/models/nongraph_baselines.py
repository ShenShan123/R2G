#!/usr/bin/env python3
"""Four Cross-Paradigm Non-Graph / Edge-Free Strong Baselines for R2G2.0-PPA.

Provides fair controlled baselines sharing identical splits, target normalization,
loss functions, and 300K +/- 5% neural parameter budgets:
  1. Strong_GBDT       : HistGradientBoosting over 234D tabular features (10D x_cond + 14D u + 6x35D gate stats)
  2. FiLM_DeepSets     : 300K edge-free set network (0-hop FiLM-MLP, zero message passing)
  3. Dilated_1D_ResCNN : 300K multi-scale dilated 1D ResCNN sorted by post-synthesis topological depth
  4. Pure_Transformer  : 300K linear global attention without local graph edges
"""
from __future__ import annotations

import argparse
import collections
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from dataset_loader import R2GPPAViewDataset, TASK_SPECS
from film_blocks import (
    DeepResidualDecoder,
    FiLMGenerator,
    composite_ranking_loss,
    scatter_mean_1d,
    stable_signed_log1p,
)
from gnn_12_unified import LinearGlobalAttentionLayer, count_parameters

GRAPH_TASKS = ("total_wirelength", "total_area", "total_power", "wns", "tns", "gcell_percentage", "drc")
LOCAL_TASKS = ("cell_power", "cell_area", "congestion", "net_routed_wl")
ALL_11_TASKS = GRAPH_TASKS + LOCAL_TASKS


class NonGraph300KSurrogate(nn.Module):
    """Equal-parameter (300K +/- 5%) edge-free neural baselines with FiLM conditioning."""

    def __init__(
        self,
        family: str,
        node_dim: int,
        u_dim: int,
        task_level: str,
        hidden_dim: int,
        num_layers: int = 3,
        num_heads: int = 4,
        cond_dim: int = 10,
        residual_col: int | None = None,
    ) -> None:
        super().__init__()
        assert family in ("FiLM_DeepSets", "Dilated_1D_ResCNN", "Pure_Transformer")
        self.family = family
        self.task_level = task_level
        self.hidden_dim = hidden_dim
        self.residual_col = residual_col

        self.in_proj = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for l_idx in range(num_layers):
            if family == "FiLM_DeepSets":
                blk: nn.Module = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
            elif family == "Dilated_1D_ResCNN":
                dil = 2 ** l_idx
                blk = nn.Sequential(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2 * dil, dilation=dil), nn.GELU())
            else:
                blk = LinearGlobalAttentionLayer(hidden_dim, num_heads=num_heads, dropout=0.05)
            self.layers.append(blk)
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.film_gen = FiLMGenerator(cond_dim, hidden_dim, num_layers=num_layers)

        if task_level == "graph":
            self.head = DeepResidualDecoder(hidden_dim * 2 + u_dim, hidden_dim, cond_dim=cond_dim, num_blocks=2)
        else:
            self.head = DeepResidualDecoder(hidden_dim + u_dim, hidden_dim, cond_dim=cond_dim, num_blocks=2)

    def forward(
        self,
        x_raw: torch.Tensor,
        u_raw: torch.Tensor,
        x_cond: torch.Tensor,
        order_idx: torch.Tensor | None = None,
        inv_order_idx: torch.Tensor | None = None,
        wlg_id: torch.Tensor | None = None,
        num_wlg: int = 0,
    ) -> torch.Tensor:
        x = stable_signed_log1p(x_raw)
        u = stable_signed_log1p(u_raw)
        if u.dim() == 1:
            u = u.unsqueeze(0)
        if self.family == "Dilated_1D_ResCNN" and order_idx is not None:
            x = x[order_idx]

        h = self.in_proj(x)
        gammas_betas = self.film_gen(x_cond)
        for blk, norm, (gamma, beta) in zip(self.layers, self.norms, gammas_betas):
            if self.family == "Dilated_1D_ResCNN":
                h_n = blk(h.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)
                h = norm(h + h_n)
            elif self.family == "Pure_Transformer":
                h = blk(h, batch_idx=None, num_graphs=1)
            else:
                h = norm(h + blk(h))
            h = h * (1.0 + gamma) + beta

        if self.family == "Dilated_1D_ResCNN" and inv_order_idx is not None:
            h = h[inv_order_idx]

        if self.task_level == "graph":
            z = torch.cat([h.mean(dim=0, keepdim=True), h.max(dim=0, keepdim=True).values, u], dim=-1)
            return self.head(z, x_cond)

        if self.task_level == "wl_group":
            assert wlg_id is not None and num_wlg > 0
            h_g = scatter_mean_1d(h, wlg_id, num_wlg)
            return self.head(torch.cat([h_g, u.expand(num_wlg, -1)], dim=-1), x_cond)

        N = h.size(0)
        out = self.head(torch.cat([h, u.expand(N, -1)], dim=-1), x_cond)
        if self.residual_col is not None and x_raw.size(-1) > self.residual_col:
            out = out + torch.nan_to_num(x_raw[:, self.residual_col].float(), nan=0.0, posinf=20.0, neginf=-20.0)
        return out


def match_nongraph_hidden(family: str, node_dim: int, u_dim: int, task_level: str, target_params: int = 300_000) -> int:
    candidates = list(range(48, 256, 4))
    lo, hi = 0, len(candidates) - 1
    cache: dict[int, int] = {}

    def _eval(idx: int) -> int:
        if idx not in cache:
            m = NonGraph300KSurrogate(family, node_dim, u_dim, task_level, hidden_dim=candidates[idx])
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
    return candidates[best_idx]


def extract_tabular_design_stats(ds: R2GPPAViewDataset) -> dict[str, np.ndarray]:
    """Compute 224D design summary (14D u + 6x35D gate mean/std/p10/p50/p90/max) for Strong_GBDT."""
    out: dict[str, np.ndarray] = {}
    for dn, g in ds.graphs.items():
        u = np.nan_to_num(g.u.numpy().reshape(-1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        gx = np.nan_to_num(g["gate"].x.numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        gx = np.sign(gx) * np.log1p(np.abs(gx))
        if len(gx) == 0:
            stats = np.zeros(gx.shape[1] * 6, dtype=np.float32)
        else:
            q = np.percentile(gx, [10, 50, 90], axis=0).astype(np.float32)
            stats = np.concatenate([gx.mean(axis=0), gx.std(axis=0), q[0], q[1], q[2], gx.max(axis=0)], axis=0)
        out[dn] = np.concatenate([u, stats], axis=0)
    return out


def train_strong_gbdt(dataset_root: Path, task: str, seed: int = 42) -> dict[str, Any]:
    """Train and evaluate Strong_GBDT (234D tabular features) on one graph-level task."""
    assert task in GRAPH_TASKS
    ds_tr = R2GPPAViewDataset(dataset_root, view="F", allowed_splits=("train",))
    ds_va = R2GPPAViewDataset(dataset_root, view="F", allowed_splits=("val",))
    ds_te = R2GPPAViewDataset(dataset_root, view="F", allowed_splits=("test",))
    st_tr = extract_tabular_design_stats(ds_tr)
    st_va = extract_tabular_design_stats(ds_va)
    st_te = extract_tabular_design_stats(ds_te)

    def _xy(ds: R2GPPAViewDataset, st_map: dict[str, np.ndarray]):
        X, Y = [], []
        for i in range(len(ds.get_sample_list(task))):
            it = ds.get_sample(i, task)
            if float(it["mask"].item()) < 0.5:
                continue
            X.append(np.concatenate([it["x_cond"].numpy().reshape(-1), st_map[it["design_name"]]], axis=0))
            Y.append(float(it["y"].item()))
        return np.stack(X, axis=0), np.array(Y, dtype=np.float64)

    X_tr, y_tr = _xy(ds_tr, st_tr)
    X_va, y_va = _xy(ds_va, st_va)
    X_te, y_te = _xy(ds_te, st_te)
    is_bin = bool(TASK_SPECS[task].get("is_binary", False))

    if is_bin:
        mdl = HistGradientBoostingClassifier(max_iter=400, max_depth=6, learning_rate=0.05, class_weight="balanced", early_stopping=True, random_state=seed)
        mdl.fit(X_tr, (y_tr > 0.5).astype(np.int64))
        p_te = mdl.predict_proba(X_te)[:, 1]
        from sklearn.metrics import roc_auc_score
        score = float(roc_auc_score((y_te > 0.5).astype(np.int64), p_te))
        return {"family": "Strong_GBDT", "task": task, "auroc": round(score, 5), "n_test": len(y_te)}

    mdl = HistGradientBoostingRegressor(
        loss="squared_error" if task in ("total_area", "wns") else "absolute_error",
        max_iter=500, max_depth=6, learning_rate=0.05, early_stopping=True, random_state=seed,
    )
    mdl.fit(X_tr, y_tr)
    p_te = mdl.predict(X_te)
    r2 = float(1.0 - np.mean((p_te - y_te) ** 2) / max(float(np.var(y_te)), 1e-12))
    mae = float(np.mean(np.abs(p_te - y_te)))
    return {"family": "Strong_GBDT", "task": task, "r2": round(r2, 5), "mae": round(mae, 5), "n_test": len(y_te)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 4 cross-paradigm non-graph baselines on R2G2.0-PPA.")
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--family", choices=("Strong_GBDT", "FiLM_DeepSets", "Dilated_1D_ResCNN", "Pure_Transformer"), required=True)
    ap.add_argument("--task", choices=list(ALL_11_TASKS), default="total_wirelength")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.family == "Strong_GBDT":
        print(train_strong_gbdt(args.dataset_root, args.task, seed=args.seed))
        return

    # Neural 300K non-graph training loop
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    spec = TASK_SPECS[args.task]
    task_level = str(spec["level"])
    is_bin = bool(spec.get("is_binary", False))
    view = "C" if task_level == "wl_group" else "F"
    node_key = "net" if task_level == "wl_group" else "gate"

    ds_tr = R2GPPAViewDataset(args.dataset_root, view=view, allowed_splits=("train",))
    ds_va = R2GPPAViewDataset(args.dataset_root, view=view, allowed_splits=("val",))
    ds_te = R2GPPAViewDataset(args.dataset_root, view=view, allowed_splits=("test",))

    sample_g = next(iter(ds_tr.graphs.values()))
    node_dim, u_dim = int(sample_g[node_key].x.size(-1)), int(sample_g.u.size(-1))
    res_col = 28 if (args.task == "cell_power" and node_dim >= 35) else None
    h_dim = match_nongraph_hidden(args.family, node_dim, u_dim, task_level)
    model = NonGraph300KSurrogate(args.family, node_dim, u_dim, task_level, hidden_dim=h_dim, residual_col=res_col).to(device)
    print(f"[{args.family}/{args.task}] params={count_parameters(model):,} (h={h_dim}) on {device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    by_d_tr: dict[str, list[int]] = collections.defaultdict(list)
    for i, s in enumerate(ds_tr.get_sample_list(args.task)):
        by_d_tr[s["design_name"]].append(i)

    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        keys = list(by_d_tr.keys())
        np.random.shuffle(keys)
        for dn in keys:
            g = ds_tr.graphs[dn].to(device)
            xr, ur = g[node_key].x, g.u
            oi = torch.argsort(xr[:, 19].float() * 100.0 + xr[:, 21].float(), stable=True) if args.family == "Dilated_1D_ResCNN" else None
            ioi = None
            if oi is not None:
                ioi = torch.empty_like(oi)
                ioi[oi] = torch.arange(len(oi), device=device)
            wlg = g["net"].wl_group_id if task_level == "wl_group" else None
            nwlg = int(g.num_wl_groups) if task_level == "wl_group" else 0
            opt.zero_grad(set_to_none=True)
            ps, ys = [], []
            loss = None
            for idx in by_d_tr[dn]:
                it = ds_tr.get_sample(idx, args.task)
                mb = it["mask"].to(device).reshape(-1)
                if not mb.any():
                    continue
                p = model(xr, ur, it["x_cond"].to(device), oi, ioi, wlg, nwlg).float()
                yt = it["y"].to(device).reshape(-1)
                if task_level == "graph":
                    ps.append(p.reshape(-1)[0])
                    ys.append(yt[0])
                else:
                    li = F.huber_loss(p.reshape(-1)[mb], yt[mb], delta=0.5)
                    loss = li if loss is None else (loss + li)
            if task_level == "graph" and ps:
                pt, ytg = torch.stack(ps), torch.stack(ys)
                loss = F.binary_cross_entropy_with_logits(pt, ytg) if is_bin else composite_ranking_loss(pt, ytg, lower_is_better=(args.task not in ("wns", "tns")))
            if loss is not None and torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            del g
        sched.step()
        if ep % 5 == 0 or ep == 1:
            print(f"  Ep {ep:02d}/{args.epochs} elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
