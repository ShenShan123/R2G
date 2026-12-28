#!/usr/bin/env python3
"""Post-Route 11-Task Physical Label Extractor for R2G2.0-PPA.

Extracts 7 graph-level labels (total_wirelength_um, core_area_um2, total_power_mw, wns_ns,
tns_ns, gcell_percentage, drc) and 4 entity-level local-field labels (cell_area_um2,
cell_power_uw, net_routed_wl_um, congestion) from OpenROAD post-route DEF, GRT logs,
TritonRoute DRC reports, and OpenSTA iso-frequency signoff outputs.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from netlist_utils import (
    canonical_name,
    iter_def_entries,
    parse_def_header,
    parse_tech_lef,
    route_clauses,
    segments_from_clause,
)


def parse_grt0053_table(grt_log_path: Path) -> dict[str, dict[str, float]]:
    """Parse the final [INFO GRT-0053] routing resource table from 5_1_grt.log."""
    lines = grt_log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    tables: list[dict[str, dict[str, float]]] = []
    row_re = re.compile(
        r"^\s*(metal\d+|M\d+)\s+(?:Horizontal|Vertical)\s+(\d+)\s+(\d+)\s+([0-9.]+)%\s*$",
        re.IGNORECASE,
    )
    i = 0
    while i < len(lines):
        if "GRT-0053" in lines[i]:
            tbl: dict[str, dict[str, float]] = {}
            j = i + 1
            while j < len(lines):
                ln = lines[j].strip()
                m = row_re.match(lines[j])
                if m:
                    tbl[m.group(1)] = {"original": float(m.group(2)), "adjusted": float(m.group(3))}
                elif tbl and (not ln or ln.startswith("[") or ln.startswith("Total")):
                    break
                j += 1
            if tbl:
                tables.append(tbl)
            i = j
        else:
            i += 1

    if not tables:
        raise RuntimeError(f"No [INFO GRT-0053] routing resource table found in {grt_log_path}")

    out: dict[str, dict[str, float]] = {}
    for layer, vals in tables[-1].items():
        orig, adj = vals["original"], vals["adjusted"]
        out[layer] = {"original": orig, "adjusted": adj, "alpha": (adj / orig) if (orig > 0 and adj > 0) else 0.0}
    return out


def compute_layer_budget_congestion(
    route_def_path: Path,
    tech_lef_path: Path,
    grt_log_path: Path,
    gcell_um: float = 2.1,
) -> dict[str, Any]:
    """Compute per-layer resource-budget congestion grid u(b) on a 2.1 um x 2.1 um GCell grid.

    For each active routing layer l with original > 0 and adjusted > 0:
      C_budget_l = (w_um * h_um / pitch_l) * (adjusted_l / original_l)
      u(b) = max_{active l} (D_l(b) / C_budget_l)
      gcell_percentage = 100 * count(u(b) > 1.0) / (nx * ny)
    """
    layers_lef = parse_tech_lef([tech_lef_path])
    grt_table = parse_grt0053_table(grt_log_path)
    header = parse_def_header(route_def_path)

    dbu = float(header["dbu"])
    x0, y0, x1, y1 = header["die"]
    step_dbu = int(round(gcell_um * dbu))
    nx = int(math.ceil((x1 - x0) / step_dbu))
    ny = int(math.ceil((y1 - y0) / step_dbu))
    w_um = h_um = step_dbu / dbu

    c_budget: dict[str, float] = {}
    for lname, grt_info in grt_table.items():
        if grt_info["original"] > 0 and grt_info["adjusted"] > 0:
            if lname not in layers_lef or layers_lef[lname]["pitch_um"] <= 0:
                raise RuntimeError(f"Active GRT layer {lname} missing valid pitch in {tech_lef_path}")
            c_budget[lname] = (w_um * h_um / float(layers_lef[lname]["pitch_um"])) * grt_info["alpha"]
    if not c_budget:
        raise RuntimeError(f"No active routing layer budgets found in {grt_log_path}")

    demand_by_layer: dict[str, dict[tuple[int, int], float]] = {
        lname: collections.defaultdict(float) for lname in layers_lef
    }
    total_net_wl_um = 0.0

    def _add_seg(lname: str, ax: int, ay: int, bx: int, by: int) -> None:
        if lname not in demand_by_layer:
            return
        dmap = demand_by_layer[lname]
        if ay == by and ax != bx:
            lo, hi = (ax, bx) if ax < bx else (bx, ax)
            ry = ay - y0
            gy = ny - 1 if ry == (y1 - y0) else int(math.floor(ry / step_dbu))
            if not (0 <= gy < ny):
                return
            rlo, rhi = lo - x0, hi - x0
            gx0 = max(0, int(math.floor(rlo / step_dbu)))
            gx1 = min(nx - 1, int(math.floor((rhi - 1) / step_dbu)) if rhi > rlo else gx0)
            for gx in range(gx0, gx1 + 1):
                s_lo, s_hi = max(rlo, gx * step_dbu), min(rhi, (gx + 1) * step_dbu)
                if s_hi > s_lo:
                    dmap[(gx, gy)] += (s_hi - s_lo) / dbu
        elif ax == bx and ay != by:
            lo, hi = (ay, by) if ay < by else (by, ay)
            rx = ax - x0
            gx = nx - 1 if rx == (x1 - x0) else int(math.floor(rx / step_dbu))
            if not (0 <= gx < nx):
                return
            rlo, rhi = lo - y0, hi - y0
            gy0 = max(0, int(math.floor(rlo / step_dbu)))
            gy1 = min(ny - 1, int(math.floor((rhi - 1) / step_dbu)) if rhi > rlo else gy0)
            for gy in range(gy0, gy1 + 1):
                s_lo, s_hi = max(rlo, gy * step_dbu), min(rhi, (gy + 1) * step_dbu)
                if s_hi > s_lo:
                    dmap[(gx, gy)] += (s_hi - s_lo) / dbu
        else:
            _add_seg(lname, ax, ay, bx, ay)
            _add_seg(lname, bx, ay, bx, by)

    for entry in iter_def_entries(route_def_path, "NETS"):
        for layer, clause in route_clauses(entry):
            for sx1, sy1, sx2, sy2 in segments_from_clause(clause):
                total_net_wl_um += (abs(sx2 - sx1) + abs(sy2 - sy1)) / dbu
                _add_seg(layer, sx1, sy1, sx2, sy2)

    u_grid: dict[tuple[int, int], float] = {}
    for lname, cap in c_budget.items():
        for cell_xy, dem in demand_by_layer[lname].items():
            val = dem / cap
            if val > u_grid.get(cell_xy, 0.0):
                u_grid[cell_xy] = val

    all_bins = nx * ny
    over_bins = sum(1 for v in u_grid.values() if v > 1.0)
    u_vals = list(u_grid.values())
    return {
        "die": (x0, y0, x1, y1),
        "dbu": dbu,
        "step_dbu": step_dbu,
        "nx": nx,
        "ny": ny,
        "all_bins": all_bins,
        "over_bins": over_bins,
        "gcell_percentage": (100.0 * over_bins / all_bins) if all_bins > 0 else float("nan"),
        "gcell_max_util": max(u_vals) if u_vals else 0.0,
        "gcell_p95_util": float(np.percentile(u_vals, 95)) if u_vals else 0.0,
        "u_grid": u_grid,
        "total_net_wl_um_from_grid": total_net_wl_um,
        "active_layers": sorted(c_budget.keys()),
    }


def sample_gate_congestion(grid_info: dict[str, Any], x_dbu: int, y_dbu: int) -> tuple[float, bool]:
    """Sample GCell congestion u(b) at a placed gate's post-route origin (x_dbu, y_dbu)."""
    x0, y0, x1, y1 = grid_info["die"]
    if not (x0 <= x_dbu <= x1 and y0 <= y_dbu <= y1):
        return float("nan"), False
    step_dbu = grid_info["step_dbu"]
    nx, ny = grid_info["nx"], grid_info["ny"]
    rx, ry = x_dbu - x0, y_dbu - y0
    gx = nx - 1 if rx == (x1 - x0) else int(math.floor(rx / step_dbu))
    gy = ny - 1 if ry == (y1 - y0) else int(math.floor(ry / step_dbu))
    if not (0 <= gx < nx and 0 <= gy < ny):
        return float("nan"), False
    return float(grid_info["u_grid"].get((gx, gy), 0.0)), True


def parse_drc_report(drc_rpt_path: Path) -> dict[str, Any]:
    """Count total DRC violations and per-type breakdown from TritonRoute 5_route_drc.rpt."""
    if not drc_rpt_path.is_file():
        raise FileNotFoundError(f"Missing DRC report: {drc_rpt_path}")
    counts = collections.Counter()
    for line in drc_rpt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"^\s*violation type:\s*(.+?)\s*$", line)
        if m:
            counts[m.group(1)] += 1
    return {"drc_count": int(sum(counts.values())), "by_type": dict(counts)}


def parse_inst_metrics_tsv(inst_tsv_path: Path) -> dict[str, dict[str, Any]]:
    """Parse per-instance post-route area, coordinates, and OpenSTA power from TSV."""
    out: dict[str, dict[str, Any]] = {}
    with inst_tsv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            iname = row["inst_name"]
            rec = {
                "area_um2": float(row["area_um2"]),
                "x_dbu": int(float(row["x_dbu"])),
                "y_dbu": int(float(row["y_dbu"])),
                "placed": int(row["placed"]) == 1,
                "power_total_w": float(row["power_total_w"]) if row["power_total_w"] != "NaN" else float("nan"),
            }
            out[iname] = rec
            out[canonical_name(iname)] = rec
    return out


def extract_routed_net_wirelengths(route_def_path: Path) -> dict[str, float]:
    """Extract per-net routed Manhattan wirelength (um) directly from DEF NETS section."""
    dbu = float(parse_def_header(route_def_path)["dbu"])
    wl_by_net: dict[str, float] = {}
    for entry in iter_def_entries(route_def_path, "NETS"):
        m = re.match(r"^-\s+(\S+)", entry)
        if not m:
            continue
        nname = canonical_name(m.group(1))
        wl = 0.0
        for _layer, clause in route_clauses(entry):
            for sx1, sy1, sx2, sy2 in segments_from_clause(clause):
                wl += (abs(sx2 - sx1) + abs(sy2 - sy1)) / dbu
        wl_by_net[nname] = wl
    return wl_by_net
