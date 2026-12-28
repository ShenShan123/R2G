#!/usr/bin/env python3
"""Non-Invasive Post-Global-Placement (3_3_place_gp) Physical Feature Pack Builder.

Computes 22D gate-level post-GP physical features (normalized coordinates, boundary distance,
multi-scale 1x1/3x3/5x5/9x9 RUDY, Steiner-RUDY, Pin-RUDY, pin/cell density, net overlap,
and per-gate HPWL statistics), 4D net-level bounding-box geometry, and a physical spatial
k-NN graph (k=8) strictly aligned 1:1 with post-synthesis view_C.pt node indices.

Stops strictly at 3_3_place_gp (before 3_4_place_resized and 3_5_place_dp): zero CTS,
zero routing, zero parasitics, and zero modification to the base post-synthesis dataset.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree

from netlist_utils import canonical_name, read_text_maybe_gz

PACK_SCHEMA_VERSION = "r2g2_ppa_postgp_pack_v1"

GP_NODE_FEAT_SCHEMA = [
    "gp_x_norm", "gp_y_norm", "dist_edge_norm",
    "rudy_h_1x1", "rudy_v_1x1", "rudy_max_1x1", "rudy_tot_1x1", "rudy_steiner_1x1",
    "rudy_max_3x3_mean", "rudy_max_3x3_max", "rudy_tot_5x5_mean", "rudy_tot_9x9_mean",
    "pin_rudy_1x1", "pin_rudy_3x3_mean", "pin_density_1x1", "pin_density_3x3_mean",
    "cell_density_1x1", "cell_density_3x3_mean", "net_overlap_3x3",
    "gate_mean_hpwl_log", "gate_max_hpwl_log", "gate_sum_hpwl_log",
]

GP_NET_FEAT_SCHEMA = [
    "log1p_hpwl_um",
    "bbox_w_norm",
    "bbox_h_norm",
    "log1p_hpwl_per_pin",
]


def compute_postgp_features_from_coords(
    gate_names: list[str],
    net_names: list[str],
    edge_gate_net: np.ndarray,
    net_is_clock: np.ndarray,
    inst_tsv: Path,
    meta_json: Path,
    gcell_um: float = 2.1,
    knn_k: int = 8,
) -> dict[str, np.ndarray]:
    """Compute 22D gate features, 4D net geometry, and spatial k-NN edges from post-GP coordinates."""
    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    dbu = float(meta["dbu_per_um"])
    x0, y0, x1, y1 = [float(v) / dbu for v in meta["die_box_dbu"]]
    die_w = max(x1 - x0, 1.0)
    die_h = max(y1 - y0, 1.0)

    inst_coords: dict[str, tuple[float, float, float, float]] = {}
    with inst_tsv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            bx0, by0 = float(row["x0_dbu"]) / dbu, float(row["y0_dbu"]) / dbu
            bx1, by1 = float(row["x1_dbu"]) / dbu, float(row["y1_dbu"]) / dbu
            cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            area = max((bx1 - bx0) * (by1 - by0), 0.0)
            val = (cx, cy, area, float(row["placed"]))
            inst_coords[row["inst_name"]] = val
            inst_coords[canonical_name(row["inst_name"])] = val

    n_gates = len(gate_names)
    n_nets = len(net_names)
    gx = np.zeros(n_gates, dtype=np.float32)
    gy = np.zeros(n_gates, dtype=np.float32)
    garea = np.zeros(n_gates, dtype=np.float32)
    for i, gn in enumerate(gate_names):
        rec = inst_coords.get(gn) or inst_coords.get(canonical_name(gn))
        if rec is not None:
            gx[i], gy[i], garea[i] = rec[0], rec[1], rec[2]
        else:
            gx[i], gy[i] = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    nx = max(1, int(math.ceil(die_w / gcell_um)))
    ny = max(1, int(math.ceil(die_h / gcell_um)))
    gx_bin = np.clip(((gx - x0) / gcell_um).astype(np.int32), 0, nx - 1)
    gy_bin = np.clip(((gy - y0) / gcell_um).astype(np.int32), 0, ny - 1)

    rudy_h = np.zeros((ny, nx), dtype=np.float32)
    rudy_v = np.zeros((ny, nx), dtype=np.float32)
    rudy_st = np.zeros((ny, nx), dtype=np.float32)
    pin_rudy = np.zeros((ny, nx), dtype=np.float32)
    net_ov = np.zeros((ny, nx), dtype=np.float32)
    pin_dens = np.zeros((ny, nx), dtype=np.float32)
    cell_dens = np.zeros((ny, nx), dtype=np.float32)

    np.add.at(cell_dens, (gy_bin, gx_bin), garea / (gcell_um * gcell_um))
    gate_pin_deg = np.bincount(edge_gate_net[0], minlength=n_gates).astype(np.float32)
    np.add.at(pin_dens, (gy_bin, gx_bin), gate_pin_deg)

    # Group gates per net
    net_gates: list[list[int]] = [[] for _ in range(n_nets)]
    for gi, ni in zip(edge_gate_net[0].tolist(), edge_gate_net[1].tolist()):
        net_gates[ni].append(gi)

    net_feats = np.zeros((n_nets, 4), dtype=np.float32)
    gate_hpwl_sum = np.zeros(n_gates, dtype=np.float32)
    gate_hpwl_max = np.zeros(n_gates, dtype=np.float32)
    gate_hpwl_cnt = np.zeros(n_gates, dtype=np.float32)

    for ni, glist in enumerate(net_gates):
        deg = len(glist)
        if deg < 2 or bool(net_is_clock[ni]):
            continue
        xs = gx[glist]
        ys = gy[glist]
        xmin, xmax = float(xs.min()), float(xs.max())
        ymin, ymax = float(ys.min()), float(ys.max())
        bw, bh = xmax - xmin, ymax - ymin
        hpwl = bw + bh
        net_feats[ni] = [
            math.log1p(hpwl), bw / die_w, bh / die_h, math.log1p(hpwl / max(deg, 1)),
        ]
        for gi in glist:
            gate_hpwl_sum[gi] += hpwl
            if hpwl > gate_hpwl_max[gi]:
                gate_hpwl_max[gi] = hpwl
            gate_hpwl_cnt[gi] += 1.0

        if deg <= 64:
            bx0 = max(0, int((xmin - x0) / gcell_um))
            bx1 = min(nx - 1, int((xmax - x0) / gcell_um))
            by0 = max(0, int((ymin - y0) / gcell_um))
            by1 = min(ny - 1, int((ymax - y0) / gcell_um))
            span_x = max(1, bx1 - bx0 + 1)
            span_y = max(1, by1 - by0 + 1)
            area_cells = float(span_x * span_y)
            steiner_k = 1.0 + 0.1 * math.log1p(max(0, deg - 2))
            rh = (bw / gcell_um) / area_cells
            rv = (bh / gcell_um) / area_cells
            rudy_h[by0:by1 + 1, bx0:bx1 + 1] += rh
            rudy_v[by0:by1 + 1, bx0:bx1 + 1] += rv
            rudy_st[by0:by1 + 1, bx0:bx1 + 1] += steiner_k * (rh + rv)
            pin_rudy[by0:by1 + 1, bx0:bx1 + 1] += deg / area_cells
            net_ov[by0:by1 + 1, bx0:bx1 + 1] += 1.0

    rudy_max = np.maximum(rudy_h, rudy_v)
    rudy_tot = rudy_h + rudy_v
    rmax_3m = uniform_filter(rudy_max, size=3, mode="nearest")
    rmax_3x = maximum_filter(rudy_max, size=3, mode="nearest")
    rtot_5m = uniform_filter(rudy_tot, size=5, mode="nearest")
    rtot_9m = uniform_filter(rudy_tot, size=9, mode="nearest")
    prudy_3m = uniform_filter(pin_rudy, size=3, mode="nearest")
    pdens_3m = uniform_filter(pin_dens, size=3, mode="nearest")
    cdens_3m = uniform_filter(cell_dens, size=3, mode="nearest")
    nov_3m = uniform_filter(net_ov, size=3, mode="nearest")

    x_norm = np.clip((gx - x0) / die_w, 0.0, 1.0)
    y_norm = np.clip((gy - y0) / die_h, 0.0, 1.0)
    dist_edge = np.minimum(np.minimum(x_norm, 1.0 - x_norm), np.minimum(y_norm, 1.0 - y_norm))
    mean_hpwl = gate_hpwl_sum / np.maximum(gate_hpwl_cnt, 1.0)

    node_feats = np.stack([
        x_norm, y_norm, dist_edge,
        rudy_h[gy_bin, gx_bin], rudy_v[gy_bin, gx_bin], rudy_max[gy_bin, gx_bin],
        rudy_tot[gy_bin, gx_bin], rudy_st[gy_bin, gx_bin],
        rmax_3m[gy_bin, gx_bin], rmax_3x[gy_bin, gx_bin], rtot_5m[gy_bin, gx_bin], rtot_9m[gy_bin, gx_bin],
        pin_rudy[gy_bin, gx_bin], prudy_3m[gy_bin, gx_bin], pin_dens[gy_bin, gx_bin], pdens_3m[gy_bin, gx_bin],
        cell_dens[gy_bin, gx_bin], cdens_3m[gy_bin, gx_bin], nov_3m[gy_bin, gx_bin],
        np.log1p(mean_hpwl), np.log1p(gate_hpwl_max), np.log1p(gate_hpwl_sum),
    ], axis=1).astype(np.float32)
    node_feats = np.nan_to_num(node_feats, nan=0.0, posinf=0.0, neginf=0.0)

    # Physical spatial k-NN graph (k=8) with 4D relative geometry edge attributes
    coords = np.stack([x_norm, y_norm], axis=1)
    k_eff = min(knn_k + 1, max(1, n_gates))
    tree = cKDTree(coords)
    dists, nbrs = tree.query(coords, k=k_eff)
    if k_eff == 1:
        knn_src = np.empty((0,), dtype=np.int32)
        knn_dst = np.empty((0,), dtype=np.int32)
        knn_attr = np.empty((0, 4), dtype=np.float16)
    else:
        src_ids = nbrs[:, 1:].reshape(-1).astype(np.int32)
        dst_ids = np.repeat(np.arange(n_gates, dtype=np.int32), k_eff - 1)
        dx = x_norm[src_ids] - x_norm[dst_ids]
        dy = y_norm[src_ids] - y_norm[dst_ids]
        dd = dists[:, 1:].reshape(-1).astype(np.float32)
        same_gcell = ((gx_bin[src_ids] == gx_bin[dst_ids]) & (gy_bin[src_ids] == gy_bin[dst_ids])).astype(np.float32)
        knn_src, knn_dst = src_ids, dst_ids
        knn_attr = np.stack([dx, dy, dd, same_gcell], axis=1).astype(np.float16)

    return {
        "gp_node_feats": node_feats.astype(np.float16),
        "gp_net_feats": net_feats.astype(np.float16),
        "knn_src": knn_src,
        "knn_dst": knn_dst,
        "knn_attr": knn_attr,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Post-GP 22D+4D+kNN feature pack from 3_3_place_gp outputs.")
    ap.add_argument("--view-c", type=Path, required=True, help="Path to post-synthesis view_C.pt")
    ap.add_argument("--base-meta", type=Path, required=True, help="Path to base_meta.json")
    ap.add_argument("--synth-json", type=Path, required=True, help="Path to synth.json (or .json.gz)")
    ap.add_argument("--inst-tsv", type=Path, required=True, help="Output TSV from extract_post_gp_coords.tcl")
    ap.add_argument("--meta-json", type=Path, required=True, help="Output JSON from extract_post_gp_coords.tcl")
    ap.add_argument("--out-npz", type=Path, required=True)
    args = ap.parse_args()

    import torch
    vc = torch.load(args.view_c, map_location="cpu", weights_only=False)
    meta = json.loads(args.base_meta.read_text(encoding="utf-8"))
    raw = json.loads(read_text_maybe_gz(args.synth_json))
    gate_names = sorted(raw["modules"][meta["top_module"]].get("cells", {}).keys())
    e_gn = vc["gate", "pin_incidence", "net"].edge_index.numpy()
    net_is_clk = vc["net"].x[:, 1].numpy() > 0.5
    net_names = [f"n{i}" for i in range(vc["net"].x.size(0))]

    pack = compute_postgp_features_from_coords(
        gate_names, net_names, e_gn, net_is_clk, args.inst_tsv, args.meta_json
    )
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **pack)
    print(f"[PostGP Pack OK] Saved {args.out_npz} ({pack['gp_node_feats'].shape}, {len(pack['knn_src'])} kNN edges)")


if __name__ == "__main__":
    main()
