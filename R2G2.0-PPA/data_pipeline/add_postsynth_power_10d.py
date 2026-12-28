#!/usr/bin/env python3
"""Atomic, idempotent upgrader appending 10D zero-wireload post-synthesis OpenSTA
gate power features to all five views (view_B.pt .. view_F.pt).

Backward-compatible schema alignment (preserves original 25D gate / 29D View E columns):
  - Views B, C, D, F: appends 10 columns to g['gate'].x (25D -> 35D, indices 25..34)
    and updates g['gate'].x_schema.
  - View E (edgeified gates, no gate nodes): gathers the same 10 columns via
    ('pin','cell_arc','pin').source_gate_id and appends them to edge_attr (29D -> 39D).
  - Sets g.schema_version = 'r2g2_ppa_postsynth_5views_v2_power10d'.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch

POWER_10D_SCHEMA = [
    "ps_log1p_in_int_uw",
    "ps_log1p_in_sw_uw",
    "ps_log1p_in_lkg_uw",
    "ps_log1p_in_tot_uw",
    "ps_log1p_gl_int_uw",
    "ps_log1p_gl_sw_uw",
    "ps_log1p_gl_lkg_uw",
    "ps_log1p_gl_tot_uw",
    "ps_log1p_blowup_ratio",
    "ps_log_gate_share_in",
]
NEW_SCHEMA_VERSION = "r2g2_ppa_postsynth_5views_v2_power10d"


def build_power_10d_tensor(npz_path: Path, expected_gates: int) -> torch.Tensor:
    z = np.load(npz_path)
    gp_in = np.maximum(z["gate_power_in_uw"].astype(np.float32), 0.0)
    gp_gl = np.maximum(z["gate_power_gl_uw"].astype(np.float32), 0.0)
    sh_in = np.maximum(z["gate_share_in"].astype(np.float32), 0.0)
    br = float(max(float(z["blowup_ratio"]), 0.0))
    if gp_in.shape[0] != expected_gates:
        raise ValueError(f"Gate count mismatch: npz={gp_in.shape[0]} vs graph={expected_gates}")
    f_in = np.log1p(gp_in)                                                 # [N, 4] cols 25..28 (col 28 = in_tot)
    f_gl = np.log1p(gp_gl)                                                 # [N, 4] cols 29..32
    f_br = np.full((expected_gates, 1), math.log1p(br), dtype=np.float32)  # [N, 1] col 33
    f_sh = np.log(sh_in[:, None] + 1e-8).astype(np.float32)                # [N, 1] col 34
    extra = torch.from_numpy(np.concatenate([f_in, f_gl, f_br, f_sh], axis=1))
    return torch.nan_to_num(extra, nan=0.0, posinf=20.0, neginf=-20.0).contiguous()


def upgrade_design_views_with_power_10d(design_dir: Path, cache_npz: Path) -> dict[str, Any]:
    dn = design_dir.name
    if not cache_npz.is_file():
        return {"design": dn, "status": "SKIP_NO_CACHE"}

    view_files = [design_dir / f"view_{v}.pt" for v in ("B", "C", "D", "E", "F")]
    present = [vp for vp in view_files if vp.is_file()]
    if not present:
        return {"design": dn, "status": "SKIP_NO_VIEWS"}

    updated = 0
    already = 0
    extra_cache: torch.Tensor | None = None

    try:
        for vp in present:
            vname = vp.stem.split("_")[-1]
            g = torch.load(vp, map_location="cpu", weights_only=False)
            n_gates = int(g.num_base_gates)
            if extra_cache is None:
                extra_cache = build_power_10d_tensor(cache_npz, n_gates)

            if vname in ("B", "C", "D", "F"):
                gx = g["gate"].x
                x_schema = list(getattr(g["gate"], "x_schema", []))
                if gx.size(1) == 35 and "ps_log1p_in_tot_uw" in x_schema:
                    already += 1
                    continue
                if gx.size(1) != 25:
                    return {"design": dn, "status": f"ERR_UNEXPECTED_DIM_{vname}:{gx.size(1)}"}
                if gx.size(0) != n_gates:
                    return {"design": dn, "status": f"ERR_GATE_ROWS_{vname}:{gx.size(0)}!={n_gates}"}
                g["gate"].x = torch.cat([gx, extra_cache.to(gx.dtype)], dim=1).contiguous()
                g["gate"].x_schema = x_schema + list(POWER_10D_SCHEMA)
                g.schema_version = NEW_SCHEMA_VERSION
            elif vname == "E":
                rel = ("pin", "cell_arc", "pin")
                ea = g[rel].edge_attr
                e_schema = list(getattr(g[rel], "edge_schema", []))
                if ea.size(1) == 39 and "gate::ps_log1p_in_tot_uw" in e_schema:
                    already += 1
                    continue
                if ea.size(1) != 29:
                    return {"design": dn, "status": f"ERR_UNEXPECTED_DIM_E:{ea.size(1)}"}
                sg = g[rel].source_gate_id
                arc_extra = extra_cache[sg].to(ea.dtype) if ea.size(0) > 0 else torch.empty((0, 10), dtype=ea.dtype)
                g[rel].edge_attr = torch.cat([ea, arc_extra], dim=1).contiguous()
                g[rel].edge_schema = e_schema + [f"gate::{c}" for c in POWER_10D_SCHEMA]
                g.schema_version = NEW_SCHEMA_VERSION

            tmp_p = vp.parent / f".{vp.name}.{os.getpid()}.tmp"
            torch.save(g, tmp_p)
            os.replace(tmp_p, vp)
            updated += 1

        return {"design": dn, "status": "OK", "updated": updated, "already": already}
    except Exception as exc:
        return {"design": dn, "status": f"ERR:{type(exc).__name__}:{exc}"}


def _worker(task: tuple[str, str]) -> dict[str, Any]:
    return upgrade_design_views_with_power_10d(Path(task[0]), Path(task[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Append 10D zero-wireload OpenSTA power features to 5-view graphs.")
    parser.add_argument("--dataset-root", required=True, help="Path containing synth_graphs/ and postsynth_power_cache/")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    root = Path(args.dataset_root)
    synth_root = root / "synth_graphs"
    cache_dir = root / "postsynth_power_cache"
    design_dirs = sorted(p for p in synth_root.iterdir() if p.is_dir() and (p / "base_meta.json").is_file())
    print(f"[AddPower10D] root={root} | designs={len(design_dirs)} | workers={args.workers}", flush=True)

    t0 = time.time()
    ok = skip = err = tot_upd = tot_alr = 0
    jobs = [(str(d), str(cache_dir / f"{d.name}.npz")) for d in design_dirs]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            st = r["status"]
            if st == "OK":
                ok += 1
                tot_upd += int(r.get("updated", 0))
                tot_alr += int(r.get("already", 0))
            elif st.startswith("SKIP"):
                skip += 1
            else:
                err += 1
                print(f"  [ERR] {r}", flush=True)
            if idx % 200 == 0 or idx == len(jobs):
                print(
                    f"  [{idx:4d}/{len(jobs)}] ok={ok} skip={skip} err={err} | "
                    f"updated_views={tot_upd} already={tot_alr} | {time.time()-t0:.1f}s",
                    flush=True,
                )

    summary = {
        "dataset_root": str(root),
        "schema_version": NEW_SCHEMA_VERSION,
        "power_10d_schema": POWER_10D_SCHEMA,
        "designs_ok": ok,
        "designs_skip": skip,
        "designs_err": err,
        "views_updated": tot_upd,
        "views_already_v2": tot_alr,
        "wall_s": round(time.time() - t0, 1),
    }
    print("DATASET_UPDATE_10D_DONE:", json.dumps(summary), flush=True)
    if err > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
