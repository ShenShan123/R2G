#!/usr/bin/env python3
"""Trainer & Evaluator for DecoupledPhysicsSurrogate on Graph-Level PPA Tasks.

Key training properties:
  - Runs the multi-hop topology GNN ONCE per circuit design per optimizer step and evaluates all
    K physical configurations simultaneously via `predict_from_topology`.
  - Exact zero-anchored Siamese differential head (`y_hat(G, x_0) === 0`) for log-ratio tasks
    (`total_power`, `total_wirelength`, `total_area`).
  - Exponential Moving Average (EMA) weights, AdamW with linear warmup + cosine annealing,
    and strict validation-only model selection (`ood_holdout` is never touched).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dataset_loader import R2GPPAViewDataset, TASK_SPECS
from decoupled_physics_gnn import DecoupledPhysicsSurrogate, LOG_RATIO_TASKS
from film_blocks import composite_ranking_loss
from gnn_12_unified import BASE_MODELS, count_parameters
from train_11tasks import SplitRuntimeCache, compute_task_metrics, select_score, set_seed

GRAPH_TASKS = ("total_wirelength", "total_area", "total_power", "wns", "tns", "gcell_percentage", "drc")


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


@torch.no_grad()
def evaluate_decoupled(
    model: DecoupledPhysicsSurrogate,
    cache: SplitRuntimeCache,
    task_name: str,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    is_bin = bool(TASK_SPECS[task_name].get("is_binary", False))
    preds_all, targs_all, design_ids, is_non_cfg0 = [], [], [], []
    t0 = time.perf_counter()

    for dn in cache.design_keys:
        idxs = cache.by_design[dn]
        if not idxs:
            continue
        xcs, ys, ms = zip(*(cache.get_tensors(i) for i in idxs))
        xc_mat = torch.cat(xcs, dim=0).to(device)
        y_vec = torch.cat(ys, dim=0).numpy().reshape(-1)
        m_vec = torch.cat(ms, dim=0).numpy().reshape(-1).astype(bool)
        if not m_vec.any():
            continue
        g_dev = cache.ds.graphs[dn].to(device)
        p_vec = model(g_dev, xc_mat).detach().cpu().numpy().reshape(-1)
        del g_dev

        for k_i, idx in enumerate(idxs):
            if not m_vec[k_i]:
                continue
            preds_all.append(float(p_vec[k_i]))
            targs_all.append(float(y_vec[k_i]))
            design_ids.append(dn)
            is_non_cfg0.append(cache.samples[idx]["cfg_id"] != "cfg_0")

    metrics = compute_task_metrics(np.array(preds_all), np.array(targs_all), design_ids, is_bin, "graph")
    if not is_bin and task_name in LOG_RATIO_TASKS and any(is_non_cfg0):
        mask_nc = np.array(is_non_cfg0, dtype=bool)
        p_nc = np.array(preds_all)[mask_nc]
        y_nc = np.array(targs_all)[mask_nc]
        var_nc = float(np.var(y_nc))
        metrics["non_cfg0_r2"] = round(float(1.0 - np.mean((p_nc - y_nc) ** 2) / var_nc), 5) if var_nc > 1e-12 else 0.0
    metrics["eval_wall_s"] = round(time.perf_counter() - t0, 3)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--task", choices=list(GRAPH_TASKS), default="total_wirelength")
    ap.add_argument("--view", choices=("B", "C", "D", "E", "F"), default="E")
    ap.add_argument("--base-arch", choices=list(BASE_MODELS), default="RGCN")
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=18)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--weight-decay", type=float, default=2e-3)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--huber-delta", type=float, default=0.20)
    ap.add_argument("--lambda-rank", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    is_bin = bool(TASK_SPECS[args.task].get("is_binary", False))
    lower_is_better = args.task not in ("wns", "tns")

    ds_tr = R2GPPAViewDataset(args.dataset_root, view=args.view, allowed_splits=("train",), cond_dim=10)
    ds_va = R2GPPAViewDataset(args.dataset_root, view=args.view, allowed_splits=("val",), cond_dim=10)
    ds_te = R2GPPAViewDataset(args.dataset_root, view=args.view, allowed_splits=("test",), cond_dim=10)

    tr_cache = SplitRuntimeCache(ds_tr, args.task)
    va_cache = SplitRuntimeCache(ds_va, args.task)
    te_cache = SplitRuntimeCache(ds_te, args.task)

    sample_g = next(iter(ds_tr.graphs.values()))
    model = DecoupledPhysicsSurrogate(
        base_arch=args.base_arch,
        sample_graph=sample_g,
        task_name=args.task,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    print(
        f"[DecoupledPhysics] task={args.task} view={args.view} arch={args.base_arch} "
        f"params={count_parameters(model):,} diff_head={model.use_diff_head} device={device}",
        flush=True,
    )

    pos_weight = None
    if is_bin:
        ys_tr = [float(tr_cache.get_tensors(i)[1].item()) for i in range(len(tr_cache.samples))]
        n_pos = sum(1 for v in ys_tr if v > 0.5)
        pos_weight = torch.tensor([min(20.0, max(len(ys_tr) - n_pos, 1) / max(n_pos, 1))], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < args.warmup_epochs:
            return float(ep_idx + 1) / max(args.warmup_epochs, 1)
        prog = (ep_idx - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    best_val = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    bad_epochs = 0

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        dkeys = list(tr_cache.design_keys)
        random.shuffle(dkeys)
        ep_losses: list[float] = []

        for dn in dkeys:
            idxs = tr_cache.by_design[dn]
            if not idxs:
                continue
            xcs, ys, ms = zip(*(tr_cache.get_tensors(i) for i in idxs))
            m_t = torch.cat(ms, dim=0).to(device).reshape(-1).bool()
            if not m_t.any():
                continue
            xc_mat = torch.cat(xcs, dim=0).to(device)
            y_vec = torch.cat(ys, dim=0).to(device).reshape(-1)
            g_dev = ds_tr.graphs[dn].to(device)

            opt.zero_grad(set_to_none=True)
            node_embs = model.encode_topology(g_dev)
            preds = model.predict_from_topology(g_dev, node_embs, xc_mat).reshape(-1)
            p_v, y_v = preds[m_t], y_vec[m_t]
            if is_bin:
                loss = F.binary_cross_entropy_with_logits(p_v, y_v, pos_weight=pos_weight)
            else:
                loss = composite_ranking_loss(
                    p_v,
                    y_v,
                    lower_is_better=lower_is_better,
                    huber_delta=args.huber_delta,
                    lambda_rank=args.lambda_rank,
                )
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                update_ema(ema_model, model, args.ema_decay)
                ep_losses.append(float(loss.item()))
            del g_dev

        sched.step()
        val_m = evaluate_decoupled(ema_model, va_cache, args.task, device)
        val_s = select_score(val_m, is_bin)
        improved = val_s > best_val + 1e-5
        if improved:
            best_val = val_s
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if ep == 1 or ep % 5 == 0 or improved:
            print(
                f"  Ep {ep:03d}/{args.epochs} loss={np.mean(ep_losses) if ep_losses else float('nan'):.4f} "
                f"val={val_m} {'*BEST*' if improved else ''} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        if bad_epochs >= args.patience:
            print(f"  Early stop at epoch {ep}.", flush=True)
            break

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    test_m = evaluate_decoupled(ema_model, te_cache, args.task, device)
    summary = {
        "architecture": "DecoupledPhysicsSurrogate",
        "task": args.task,
        "view": args.view,
        "base_arch": args.base_arch,
        "num_params": count_parameters(ema_model),
        "seed": args.seed,
        "best_val_score": round(best_val, 5),
        "test_metrics": test_m,
    }
    print(json.dumps(summary, indent=2), flush=True)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state_dict": ema_model.state_dict(), "config": vars(args)},
            args.out_dir / f"decoupled_{args.task}_{args.view}_{args.base_arch}_s{args.seed}.pt",
        )
        (args.out_dir / f"decoupled_{args.task}_{args.view}_{args.base_arch}_s{args.seed}_metrics.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
