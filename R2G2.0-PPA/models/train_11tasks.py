#!/usr/bin/env python3
"""Unified 11-Task x 12-Model x 5-View Trainer & Evaluator for R2G2.0-PPA.

Supports:
  - All 11 PPA & physical signoff tasks (7 graph-level + 3 gate-level + 1 wl_group-level)
  - All 12 iso-parameter GNN and Graph Transformer (+GT) architectures (300K +/- 5% default)
  - All 5 lossless post-synthesis graph views (B, C, D, E, F)
  - Both dataset editions: R2G2.0-PPA-Core (10D conditioning) and R2G2.0-PPA-Stress (10D or 15D)
  - Disjoint multi-graph batching with dynamic node budgets and strict zero-leakage holdout guards.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau, rankdata, spearmanr

from dataset_loader import R2GPPAViewDataset, TASK_SPECS
from film_blocks import composite_ranking_loss
from gnn_12_unified import (
    ALL_12_MODELS,
    Unified12ModelSurrogate,
    collate_hetero_batch,
    count_parameters,
    match_hidden_dim_for_budget,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def graph_num_nodes(g: Any) -> int:
    return int(sum(g[nt].x.size(0) for nt in g.node_types))


def binary_auroc(probs: np.ndarray, targets: np.ndarray) -> float | None:
    y = (targets > 0.5).astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(probs)
    return float((float(ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def binary_ap(probs: np.ndarray, targets: np.ndarray) -> float | None:
    y = (targets > 0.5).astype(np.int64)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return None
    order = np.argsort(-probs, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def compute_task_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    design_ids: list[str] | None,
    is_binary: bool,
    task_level: str,
) -> dict[str, Any]:
    """Compute standard regression, ranking, or binary classification metrics."""
    p = np.asarray(preds, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    finite = np.isfinite(p) & np.isfinite(y)
    p, y = p[finite], y[finite]
    if len(y) == 0:
        return {"n": 0}

    if is_binary:
        probs = 1.0 / (1.0 + np.exp(-np.clip(p, -20.0, 20.0)))
        yb = (y > 0.5).astype(np.int64)
        pred_bin = (probs >= 0.5).astype(np.int64)
        tp = int(((pred_bin == 1) & (yb == 1)).sum())
        fp = int(((pred_bin == 1) & (yb == 0)).sum())
        fn = int(((pred_bin == 0) & (yb == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
        return {
            "n": int(len(y)),
            "pos_rate": round(float(yb.mean()), 5),
            "auroc": binary_auroc(probs, y),
            "ap": binary_ap(probs, y),
            "f1_at_05": round(float(f1), 5),
        }

    err = p - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    var = float(np.var(y))
    r2 = float(1.0 - np.mean(err ** 2) / var) if var > 1e-12 else 0.0
    out: dict[str, Any] = {
        "n": int(len(y)),
        "r2": round(r2, 5),
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
    }

    if task_level == "graph" and design_ids is not None:
        d_filt = [d for d, f in zip(design_ids, finite) if f]
        by_d: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
        for d, pi, yi in zip(d_filt, p.tolist(), y.tolist()):
            by_d[d].append((pi, yi))
        taus, rhos = [], []
        for pairs in by_d.values():
            if len(pairs) < 3:
                continue
            pv = np.array([x[0] for x in pairs], dtype=np.float64)
            yv = np.array([x[1] for x in pairs], dtype=np.float64)
            if np.std(pv) < 1e-10 or np.std(yv) < 1e-10:
                continue
            t = kendalltau(pv, yv).statistic
            s = spearmanr(pv, yv).statistic
            if np.isfinite(t):
                taus.append(float(t))
            if np.isfinite(s):
                rhos.append(float(s))
        out["kendall_tau"] = round(float(np.mean(taus)), 5) if taus else None
        out["spearman_rho"] = round(float(np.mean(rhos)), 5) if rhos else None
        out["n_ranked_designs"] = len(taus)
    return out


class SplitRuntimeCache:
    """In-memory design-grouped sample index and bounded tensor cache."""

    def __init__(self, ds: R2GPPAViewDataset, task_name: str, max_cpu_target_bytes: int = 1_000_000_000) -> None:
        self.ds = ds
        self.task_name = task_name
        self.samples = ds.get_sample_list(task_name)
        self.by_design: dict[str, list[int]] = collections.defaultdict(list)
        for idx, rec in enumerate(self.samples):
            self.by_design[rec["design_name"]].append(idx)
        self.design_keys = sorted(self.by_design.keys())
        self.node_counts = {dn: graph_num_nodes(ds.graphs[dn]) for dn in self.design_keys}
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._bytes = 0
        self._limit = int(max_cpu_target_bytes)

    def get_tensors(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hit = self._cache.get(idx)
        if hit is not None:
            return hit
        item = self.ds.get_sample(idx, self.task_name)
        xc, y, msk = item["x_cond"], item["y"], item["mask"]
        nb = xc.numel() * xc.element_size() + y.numel() * y.element_size() + msk.numel() * msk.element_size()
        if self._bytes + nb <= self._limit:
            self._cache[idx] = (xc, y, msk)
            self._bytes += nb
        return xc, y, msk


def make_design_batches(design_keys: list[str], node_counts: dict[str, int], max_nodes: int, max_graphs: int) -> list[list[str]]:
    batches: list[list[str]] = []
    cur: list[str] = []
    cur_n = 0
    for dn in design_keys:
        n = node_counts[dn]
        if cur and (cur_n + n > max_nodes or len(cur) >= max_graphs):
            batches.append(cur)
            cur = [dn]
            cur_n = n
        else:
            cur.append(dn)
            cur_n += n
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def evaluate_split(
    model: Unified12ModelSurrogate,
    cache: SplitRuntimeCache,
    task_name: str,
    device: torch.device,
    max_batch_nodes: int,
    max_batch_graphs: int,
) -> dict[str, Any]:
    model.eval()
    spec = TASK_SPECS[task_name]
    level = str(spec["level"])
    is_bin = bool(spec.get("is_binary", False))

    preds_all: list[np.ndarray] = []
    targs_all: list[np.ndarray] = []
    design_ids: list[str] = []
    t0 = time.perf_counter()

    if level == "graph":
        # Pack (design, cfg) pairs into disjoint mini-batches
        flat: list[tuple[str, int]] = [(dn, idx) for dn in cache.design_keys for idx in cache.by_design[dn]]
        cur_g, cur_xc, cur_y, cur_m, cur_dn = [], [], [], [], []
        cur_n = 0

        def _flush() -> None:
            nonlocal cur_g, cur_xc, cur_y, cur_m, cur_dn, cur_n
            if not cur_g:
                return
            bg = collate_hetero_batch(cur_g, model.node_types_sorted, model.edge_types_sorted, device)
            xc = torch.cat(cur_xc, dim=0).to(device)
            p = model(bg, xc).detach().cpu().numpy().reshape(-1)
            y = torch.cat(cur_y, dim=0).numpy().reshape(-1)
            m = torch.cat(cur_m, dim=0).numpy().reshape(-1).astype(bool)
            if m.any():
                preds_all.append(p[m])
                targs_all.append(y[m])
                design_ids.extend([d for d, keep in zip(cur_dn, m.tolist()) if keep])
            cur_g, cur_xc, cur_y, cur_m, cur_dn, cur_n = [], [], [], [], [], 0

        for dn, idx in flat:
            n = cache.node_counts[dn]
            if cur_g and (cur_n + n > max_batch_nodes or len(cur_g) >= max_batch_graphs):
                _flush()
            xc, y, msk = cache.get_tensors(idx)
            cur_g.append(cache.ds.graphs[dn])
            cur_xc.append(xc)
            cur_y.append(y)
            cur_m.append(msk)
            cur_dn.append(dn)
            cur_n += n
        _flush()
    else:
        for dn in cache.design_keys:
            g = cache.ds.graphs[dn].to(device)
            for idx in cache.by_design[dn]:
                xc, y, msk = cache.get_tensors(idx)
                m_np = msk.numpy().reshape(-1).astype(bool)
                if not m_np.any():
                    continue
                p = model(g, xc.to(device)).detach().cpu().numpy().reshape(-1)
                preds_all.append(p[m_np])
                targs_all.append(y.numpy().reshape(-1)[m_np])
            del g

    elapsed_s = time.perf_counter() - t0
    if not preds_all:
        return {"n": 0, "eval_wall_s": round(elapsed_s, 3)}
    p_cat = np.concatenate(preds_all, axis=0)
    y_cat = np.concatenate(targs_all, axis=0)
    metrics = compute_task_metrics(p_cat, y_cat, design_ids if level == "graph" else None, is_bin, level)
    metrics["eval_wall_s"] = round(elapsed_s, 3)
    return metrics


def select_score(metrics: dict[str, Any], is_binary: bool) -> float:
    if is_binary:
        v = metrics.get("auroc")
        return float(v) if v is not None and math.isfinite(v) else -1e9
    v = metrics.get("r2")
    return float(v) if v is not None and math.isfinite(v) else -1e9


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, required=True, help="Path to R2G2.0-PPA-Core or R2G2.0-PPA-Stress")
    ap.add_argument("--task", choices=sorted(TASK_SPECS.keys()), default="total_wirelength")
    ap.add_argument("--model", choices=list(ALL_12_MODELS), default="HGT")
    ap.add_argument("--view", choices=("B", "C", "D", "E", "F"), default="F")
    ap.add_argument("--cond-dim", type=int, default=10, help="10 for Core, 10 or 15 for Stress")
    ap.add_argument("--target-params", type=int, default=300_000)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--max-batch-nodes", type=int, default=24_000)
    ap.add_argument("--max-batch-graphs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional directory to save best checkpoint & test metrics")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    spec = TASK_SPECS[args.task]
    level = str(spec["level"])
    is_bin = bool(spec.get("is_binary", False))

    ds_tr = R2GPPAViewDataset(args.dataset_root, view=args.view, allowed_splits=("train",), cond_dim=args.cond_dim)
    ds_va = R2GPPAViewDataset(args.dataset_root, view=args.view, allowed_splits=("val",), cond_dim=args.cond_dim)
    ds_te = R2GPPAViewDataset(args.dataset_root, view=args.view, allowed_splits=("test",), cond_dim=args.cond_dim)

    tr_cache = SplitRuntimeCache(ds_tr, args.task)
    va_cache = SplitRuntimeCache(ds_va, args.task)
    te_cache = SplitRuntimeCache(ds_te, args.task)

    sample_g = next(iter(ds_tr.graphs.values()))
    hidden_dim, n_params = match_hidden_dim_for_budget(
        model_name=args.model,
        sample_graph=sample_g,
        task_level=level,
        target_params=args.target_params,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        cond_dim=args.cond_dim,
    )
    res_col = 28 if (args.task == "cell_power" and "gate" in sample_g.node_types and sample_g["gate"].x.size(-1) >= 35) else None
    model = Unified12ModelSurrogate(
        model_name=args.model,
        sample_graph=sample_g,
        task_level=level,
        hidden_dim=hidden_dim,
        num_layers=args.num_layers,
        cond_dim=args.cond_dim,
        num_heads=args.num_heads,
        residual_gate_col=res_col,
    ).to(device)
    print(
        f"[R2G2.0-PPA] task={args.task} view={args.view} model={args.model} "
        f"hidden={hidden_dim} params={count_parameters(model):,} (target={args.target_params:,}) "
        f"train={len(tr_cache.samples)} val={len(va_cache.samples)} test={len(te_cache.samples)} device={device}",
        flush=True,
    )

    pos_weight = None
    if is_bin:
        ys_tr = [float(tr_cache.get_tensors(i)[1].item()) for i in range(len(tr_cache.samples))]
        n_pos = sum(1 for v in ys_tr if v > 0.5)
        n_neg = max(len(ys_tr) - n_pos, 1)
        pos_weight = torch.tensor([min(20.0, n_neg / max(n_pos, 1))], device=device, dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_val = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    bad_epochs = 0
    lower_is_better = args.task not in ("wns", "tns")

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        dkeys = list(tr_cache.design_keys)
        random.shuffle(dkeys)
        ep_losses: list[float] = []

        if level == "graph":
            for dn in dkeys:
                idxs = tr_cache.by_design[dn]
                g_cpu = ds_tr.graphs[dn]
                # Batch all K configs of the same design if within node budget; else step sequentially
                k = len(idxs)
                n_nodes = tr_cache.node_counts[dn]
                opt.zero_grad(set_to_none=True)
                ps, ys = [], []
                if k * n_nodes <= args.max_batch_nodes and k <= args.max_batch_graphs:
                    xcs, yts, ms = zip(*(tr_cache.get_tensors(i) for i in idxs))
                    bg = collate_hetero_batch([g_cpu] * k, model.node_types_sorted, model.edge_types_sorted, device)
                    p_all = model(bg, torch.cat(xcs, dim=0).to(device)).reshape(-1)
                    y_all = torch.cat(yts, dim=0).to(device).reshape(-1)
                    m_all = torch.cat(ms, dim=0).to(device).reshape(-1).bool()
                    if m_all.any():
                        ps.append(p_all[m_all])
                        ys.append(y_all[m_all])
                else:
                    g_dev = g_cpu.to(device)
                    for i in idxs:
                        xc, yt, msk = tr_cache.get_tensors(i)
                        if not msk.any():
                            continue
                        ps.append(model(g_dev, xc.to(device)).reshape(-1))
                        ys.append(yt.to(device).reshape(-1))
                    del g_dev
                if not ps:
                    continue
                p_vec = torch.cat(ps, dim=0)
                y_vec = torch.cat(ys, dim=0)
                if is_bin:
                    loss = F.binary_cross_entropy_with_logits(p_vec, y_vec, pos_weight=pos_weight)
                else:
                    loss = composite_ranking_loss(p_vec, y_vec, lower_is_better=lower_is_better)
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    ep_losses.append(float(loss.item()))
        else:
            for dn in dkeys:
                g_dev = ds_tr.graphs[dn].to(device)
                opt.zero_grad(set_to_none=True)
                tot_loss = None
                for i in tr_cache.by_design[dn]:
                    xc, yt, msk = tr_cache.get_tensors(i)
                    mb = msk.to(device).reshape(-1).bool()
                    if not mb.any():
                        continue
                    p = model(g_dev, xc.to(device)).reshape(-1)
                    li = F.huber_loss(p[mb], yt.to(device).reshape(-1)[mb], delta=0.5)
                    tot_loss = li if tot_loss is None else (tot_loss + li)
                if tot_loss is not None and torch.isfinite(tot_loss):
                    tot_loss = tot_loss / max(len(tr_cache.by_design[dn]), 1)
                    tot_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    ep_losses.append(float(tot_loss.item()))
                del g_dev

        sched.step()
        val_m = evaluate_split(model, va_cache, args.task, device, args.max_batch_nodes, args.max_batch_graphs)
        val_s = select_score(val_m, is_bin)
        improved = val_s > best_val + 1e-5
        if improved:
            best_val = val_s
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if ep == 1 or ep % 5 == 0 or improved:
            mean_l = float(np.mean(ep_losses)) if ep_losses else float("nan")
            print(
                f"  Ep {ep:03d}/{args.epochs} loss={mean_l:.4f} val={val_m} "
                f"{'*BEST*' if improved else ''} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        if bad_epochs >= args.patience:
            print(f"  Early stop at epoch {ep} (no val improvement for {args.patience} epochs).", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_m = evaluate_split(model, te_cache, args.task, device, args.max_batch_nodes, args.max_batch_graphs)
    summary = {
        "task": args.task,
        "view": args.view,
        "model": args.model,
        "hidden_dim": hidden_dim,
        "num_params": count_parameters(model),
        "seed": args.seed,
        "best_val_score": round(best_val, 5),
        "test_metrics": test_m,
    }
    print(json.dumps(summary, indent=2), flush=True)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state_dict": model.state_dict(), "config": vars(args), "hidden_dim": hidden_dim},
            args.out_dir / f"{args.task}_{args.view}_{args.model}_s{args.seed}.pt",
        )
        (args.out_dir / f"{args.task}_{args.view}_{args.model}_s{args.seed}_metrics.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
