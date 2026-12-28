#!/usr/bin/env python3
"""Trainer & Evaluator for Dual-Graph Pure GNN Gate Congestion Prediction (Post-Synth & Post-GP).

Supports:
  - `--stage postgp`    : Uses the non-invasive 3_3_place_gp feature pack (22D gate + 4D net + spatial k-NN k=8)
                          combined with the 35D post-synthesis view_C logic hypergraph.
  - `--stage postsynth` : Pure post-synthesis mode (35D gate + 2D net + spectral virtual spatial k-NN, zero GP coords).
  - `--label-smoothing` : L0_Raw (k=0), L1_2Hop (k=2), or L2_4Hop (k=4) hypergraph random-walk denoising.
  - `--no-graph`        : Controlled No-Graph MLP ablation on identical gate features.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from dataset_loader import R2GPPAViewDataset
from film_blocks import stable_signed_log1p
from gnn_12_unified import count_parameters
from postgp_dual_graph_gnn import DecoupledDualGraphGNN, smooth_hypergraph_congestion
from train_11tasks import binary_auroc, set_seed

SMOOTH_HOPS = {"L0_Raw": 0, "L1_2Hop": 2, "L2_4Hop": 4}


def build_postsynth_virtual_knn(g_c: Any, k: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build pure post-synthesis 2D topological-coordinate spatial k-NN (zero placement coordinates)."""
    gx = g_c["gate"].x.float().numpy()
    n = gx.shape[0]
    if n <= 1:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float32)
    # Deterministic 2D pseudo-coordinates from normalized logic depth and STA arrival
    c0 = gx[:, 19] / max(float(np.max(np.abs(gx[:, 19]))), 1.0)
    c1 = gx[:, 21] / max(float(np.max(np.abs(gx[:, 21]))), 1.0)
    xy = np.stack([c0, c1], axis=1).astype(np.float64)
    kk = min(k + 1, n)
    dists, idxs = cKDTree(xy).query(xy, k=kk)
    dst = np.repeat(np.arange(n, dtype=np.int64), kk - 1)
    src = idxs[:, 1:].reshape(-1).astype(np.int64)
    dxy = (xy[src] - xy[dst]).astype(np.float32)
    dist = dists[:, 1:].reshape(-1, 1).astype(np.float32)
    return src, dst, np.concatenate([dxy, dist], axis=1)


def extract_signal_hyperedges(g_c: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract gate-to-signal-net bipartite incidence edges and 2D base net features from view_C."""
    ei = g_c[("gate", "pin_incidence", "net")].edge_index.numpy()
    nx = g_c["net"].x.numpy()
    is_clk = nx[:, 1] > 0.5
    keep = ~is_clk[ei[1]]
    g_sig = ei[0][keep].astype(np.int64)
    n_sig = ei[1][keep].astype(np.int64)
    base_net_feat = np.stack([nx[:, 7], nx[:, 8]], axis=1).astype(np.float32)  # [log1p_fanout, total_load_cap_ff]
    return g_sig, n_sig, base_net_feat


def load_sample_tensors(
    ds: R2GPPAViewDataset,
    sample_idx: int,
    stage: str,
    postgp_dir: Path | None,
    k_hops: int,
    topo_cache: dict[str, dict[str, Any]],
) -> dict[str, torch.Tensor] | None:
    rec = ds.samples[sample_idx]
    dn, cid = rec["design_name"], rec["cfg_id"]
    g_c = ds.graphs[dn]

    if dn not in topo_cache:
        g_sig, n_sig, base_net = extract_signal_hyperedges(g_c)
        entry: dict[str, Any] = {"g_sig": g_sig, "n_sig": n_sig, "base_net": base_net}
        if stage == "postsynth":
            entry["knn"] = build_postsynth_virtual_knn(g_c, k=8)
        topo_cache[dn] = entry
    tc = topo_cache[dn]

    loc = np.load(rec["npz_path"])
    y_raw = loc["congestion"].astype(np.float32)
    mask = loc["congestion_valid"].astype(bool)
    if not mask.any():
        return None
    y_clean = np.where(mask, np.maximum(np.nan_to_num(y_raw, nan=0.0), 0.0), 0.0)
    y_target = smooth_hypergraph_congestion(
        y_clean, tc["g_sig"], tc["n_sig"], int(g_c.num_base_gates), int(g_c["net"].x.size(0)), k_hops=k_hops
    )

    gx_ps = stable_signed_log1p(g_c["gate"].x).float()
    u_vec = stable_signed_log1p(g_c.u.reshape(-1)).float()
    cond = torch.cat([torch.from_numpy(rec["x_cond"]).float(), u_vec], dim=0).unsqueeze(0)  # [1, 24]

    if stage == "postgp":
        assert postgp_dir is not None
        gp_path = postgp_dir / dn / f"{cid}.npz"
        if not gp_path.is_file():
            return None
        gp = np.load(gp_path)
        gp_g = stable_signed_log1p(torch.from_numpy(gp["gp_node_feats"].astype(np.float32)))
        gx = torch.cat([gx_ps, gp_g], dim=1)  # 35 + 22 = 57D
        gp_n = stable_signed_log1p(torch.from_numpy(gp["gp_net_feats"].astype(np.float32)))
        net_feat = torch.cat([stable_signed_log1p(torch.from_numpy(tc["base_net"])), gp_n], dim=1)  # 2 + 4 = 6D
        knn_src = torch.from_numpy(gp["knn_src"].astype(np.int64))
        knn_dst = torch.from_numpy(gp["knn_dst"].astype(np.int64))
        knn_attr = stable_signed_log1p(torch.from_numpy(gp["knn_edge_attr"].astype(np.float32)))
        rudy_aux = torch.from_numpy(gp["gp_node_feats"][:, 6].astype(np.float32)).clamp_min(0.0)
    else:
        gx = gx_ps  # 35D
        net_feat = stable_signed_log1p(torch.from_numpy(tc["base_net"]))  # 2D
        ks, kd, ka = tc["knn"]
        knn_src = torch.from_numpy(ks)
        knn_dst = torch.from_numpy(kd)
        knn_attr = torch.from_numpy(ka)
        rudy_aux = torch.zeros(gx.size(0), dtype=torch.float32)

    return {
        "gx": gx,
        "net_feat": net_feat,
        "cond": cond,
        "g_sig": torch.from_numpy(tc["g_sig"]),
        "n_sig": torch.from_numpy(tc["n_sig"]),
        "knn_src": knn_src,
        "knn_dst": knn_dst,
        "knn_attr": knn_attr,
        "y": torch.from_numpy(y_target),
        "mask": torch.from_numpy(mask),
        "rudy_aux": rudy_aux,
    }


def decoupled_congestion_loss(
    out: dict[str, torch.Tensor],
    y: torch.Tensor,
    mask: torch.Tensor,
    rudy_aux: torch.Tensor,
    use_rudy_aux: bool,
) -> torch.Tensor:
    yv = y[mask]
    pv = out["y_hat"][mask]
    mu_t = yv.mean()
    sig_t = yv.std(unbiased=False).clamp_min(1e-3)
    z_t = (yv - mu_t) / sig_t

    loss_y = F.huber_loss(pv, yv, delta=0.15)
    loss_global = F.smooth_l1_loss(out["mu_hat"][0], mu_t) + F.smooth_l1_loss(out["sig_hat"][0], sig_t)
    # Intra-chip correlation loss on zero-mean residuals
    zv = out["z_hat"][mask]
    zv_c = zv - zv.mean()
    zt_c = z_t - z_t.mean()
    corr = (zv_c * zt_c).sum() / (torch.norm(zv_c).clamp_min(1e-6) * torch.norm(zt_c).clamp_min(1e-6))
    loss = loss_y + 0.35 * loss_global + 0.25 * (1.0 - corr)
    if use_rudy_aux:
        loss = loss + 0.05 * F.huber_loss(out["rudy_hat"][mask], rudy_aux[mask], delta=0.5)
    return loss


@torch.no_grad()
def evaluate_congestion(
    model: DecoupledDualGraphGNN,
    ds: R2GPPAViewDataset,
    stage: str,
    postgp_dir: Path | None,
    k_hops: int,
    device: torch.device,
    topo_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    model.eval()
    all_p, all_y = [], []
    chip_rs, chip_aucs, chip_rec15 = [], [], []
    t0 = time.perf_counter()

    for idx in range(len(ds.samples)):
        item = load_sample_tensors(ds, idx, stage, postgp_dir, k_hops, topo_cache)
        if item is None:
            continue
        batch_idx = torch.zeros(item["gx"].size(0), dtype=torch.long, device=device)
        out = model(
            item["gx"].to(device),
            item["net_feat"].to(device),
            item["cond"].to(device),
            batch_idx,
            item["g_sig"].to(device),
            item["n_sig"].to(device),
            item["knn_src"].to(device),
            item["knn_dst"].to(device),
            item["knn_attr"].to(device),
        )
        m = item["mask"].numpy()
        p = out["y_hat"].detach().cpu().numpy()[m]
        y = item["y"].numpy()[m]
        if len(y) < 10:
            continue
        all_p.append(p)
        all_y.append(y)
        if np.std(p) > 1e-8 and np.std(y) > 1e-8:
            chip_rs.append(float(np.corrcoef(p, y)[0, 1]))
            thr = float(np.percentile(y, 85))
            top_y = (y >= thr).astype(np.float64)
            auc = binary_auroc(p, top_y)
            if auc is not None:
                chip_aucs.append(auc)
            k_top = max(1, int(round(0.15 * len(y))))
            top_pred = set(np.argsort(-p)[:k_top].tolist())
            top_true = set(np.argsort(-y)[:k_top].tolist())
            chip_rec15.append(len(top_pred & top_true) / float(k_top))

    if not all_y:
        return {"n_gates": 0}
    p_cat = np.concatenate(all_p)
    y_cat = np.concatenate(all_y)
    var = float(np.var(y_cat))
    r2 = float(1.0 - np.mean((p_cat - y_cat) ** 2) / var) if var > 1e-12 else 0.0
    return {
        "n_gates": int(len(y_cat)),
        "r2": round(r2, 5),
        "mae": round(float(np.mean(np.abs(p_cat - y_cat))), 5),
        "chip_pearson_r": round(float(np.mean(chip_rs)), 5) if chip_rs else None,
        "top15_auroc": round(float(np.mean(chip_aucs)), 5) if chip_aucs else None,
        "top15_recall": round(float(np.mean(chip_rec15)), 5) if chip_rec15 else None,
        "eval_wall_s": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, required=True, help="Path to R2G2.0-PPA-Core")
    ap.add_argument("--stage", choices=("postsynth", "postgp"), default="postgp")
    ap.add_argument("--postgp-dir", type=Path, default=None, help="Path to post_gp_features/ (required for --stage postgp)")
    ap.add_argument("--label-smoothing", choices=list(SMOOTH_HOPS.keys()), default="L1_2Hop")
    ap.add_argument("--no-graph", action="store_true", help="Run controlled No-Graph MLP ablation on identical inputs")
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.stage == "postgp" and args.postgp_dir is None:
        args.postgp_dir = args.dataset_root / "post_gp_features"
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    k_hops = SMOOTH_HOPS[args.label_smoothing]

    ds_tr = R2GPPAViewDataset(args.dataset_root, view="C", allowed_splits=("train",))
    ds_va = R2GPPAViewDataset(args.dataset_root, view="C", allowed_splits=("val",))
    ds_te = R2GPPAViewDataset(args.dataset_root, view="C", allowed_splits=("test",))

    topo_tr: dict[str, dict[str, Any]] = {}
    topo_va: dict[str, dict[str, Any]] = {}
    topo_te: dict[str, dict[str, Any]] = {}

    sample_item = None
    for idx in range(len(ds_tr.samples)):
        sample_item = load_sample_tensors(ds_tr, idx, args.stage, args.postgp_dir, k_hops, topo_tr)
        if sample_item is not None:
            break
    if sample_item is None:
        raise RuntimeError("No valid training samples found for the selected stage/postgp_dir.")

    model = DecoupledDualGraphGNN(
        in_dim=int(sample_item["gx"].size(1)),
        net_dim=int(sample_item["net_feat"].size(1)),
        knn_edge_dim=int(sample_item["knn_attr"].size(1)),
        cond_dim=int(sample_item["cond"].size(1)),
        hidden=args.hidden_dim,
        num_layers=args.num_layers,
        use_graph=not args.no_graph,
    ).to(device)
    print(
        f"[DualGraphCongestion] stage={args.stage} smoothing={args.label_smoothing} use_graph={not args.no_graph} "
        f"in_dim={sample_item['gx'].size(1)} net_dim={sample_item['net_feat'].size(1)} "
        f"params={count_parameters(model):,} device={device}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    best_r2 = -1e9
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = list(range(len(ds_tr.samples)))
        random.shuffle(order)
        ep_losses: list[float] = []

        for idx in order:
            item = load_sample_tensors(ds_tr, idx, args.stage, args.postgp_dir, k_hops, topo_tr)
            if item is None:
                continue
            batch_idx = torch.zeros(item["gx"].size(0), dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            out = model(
                item["gx"].to(device),
                item["net_feat"].to(device),
                item["cond"].to(device),
                batch_idx,
                item["g_sig"].to(device),
                item["n_sig"].to(device),
                item["knn_src"].to(device),
                item["knn_dst"].to(device),
                item["knn_attr"].to(device),
            )
            loss = decoupled_congestion_loss(
                out, item["y"].to(device), item["mask"].to(device), item["rudy_aux"].to(device), use_rudy_aux=(args.stage == "postgp")
            )
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_losses.append(float(loss.item()))

        sched.step()
        val_m = evaluate_congestion(model, ds_va, args.stage, args.postgp_dir, k_hops, device, topo_va)
        val_r2 = float(val_m.get("r2", -1e9))
        improved = val_r2 > best_r2 + 1e-5
        if improved:
            best_r2 = val_r2
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or improved:
            print(
                f"  Ep {ep:02d}/{args.epochs} loss={np.mean(ep_losses) if ep_losses else float('nan'):.4f} "
                f"val={val_m} {'*BEST*' if improved else ''} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    test_m = evaluate_congestion(model, ds_te, args.stage, args.postgp_dir, k_hops, device, topo_te)
    summary = {
        "architecture": "DecoupledDualGraphGNN" if not args.no_graph else "NoGraphMLP_Ablation",
        "stage": args.stage,
        "label_smoothing": args.label_smoothing,
        "num_params": count_parameters(model),
        "seed": args.seed,
        "best_val_r2": round(best_r2, 5),
        "test_metrics": test_m,
    }
    print(json.dumps(summary, indent=2), flush=True)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"congestion_{args.stage}_{args.label_smoothing}_{'nograph' if args.no_graph else 'dualgnn'}_s{args.seed}"
        torch.save({"model_state_dict": model.state_dict(), "config": vars(args)}, args.out_dir / f"{tag}.pt")
        (args.out_dir / f"{tag}_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
