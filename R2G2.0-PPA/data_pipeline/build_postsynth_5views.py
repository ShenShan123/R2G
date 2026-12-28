#!/usr/bin/env python3
"""Lossless Post-Synthesis Five-View (B / C / D / E / F) Circuit Graph Converter for R2G2.0-PPA.

Converts a fixed post-synthesis netlist (Yosys JSON + Verilog + SDC + Liberty + Macro LEF)
into five information-equivalent PyTorch Geometric HeteroData graph views with ZERO layout
coordinates and ZERO future-stage leakage:
  - View B: Full 4-partite heterogeneous graph {gate, pin, net, io_pin}
  - View C: Pin-as-edge bipartite graph {gate, net, io_pin} (gate|pin_incidence|net)
  - View D: Net-as-edge graph {gate, pin, io_pin} (4x net_connection with entity_weight)
  - View E: Dual edgeified pure pin-arc graph {pin, io_pin} (pin|cell_arc|pin + 4x net_connection)
  - View F: Compact gate-level graph {gate, io_pin} (4x folded net_connection, 1-hop gate-to-gate)

Supports both standard-cell designs (R2G2.0-PPA-Core) and multi-Liberty/multi-LEF macro-aware
million-gate SoCs (R2G2.0-PPA-Stress) via vectorized B->D and D->E transformations.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gc
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch_geometric.data import HeteroData

from netlist_utils import (
    build_base_and_wl_groups_from_yosys_json,
    canonical_name,
    parse_lef_macro_sizes,
)

VIEW_SCHEMA_VERSION = "r2g2_ppa_postsynth_5views_v1"
DEFAULT_ENCODE_MAP = Path(__file__).resolve().parent.parent / "configs" / "encode_map.csv"
DEFAULT_STA_TCL = Path(__file__).resolve().parent / "tcl" / "extract_postsynth_sta_features.tcl"

GATE_X_SCHEMA = [
    "cell_type_id",
    "cell_function_id",
    "drive_strength",
    "is_sequential",
    "is_buffer",
    "is_inverter",
    "is_clock_gate",
    "is_const_cell",
    "fanin",
    "fanout",
    "pin_count",
    "width_um",
    "height_um",
    "area_um2",
    "pin_density",
    "leakage_power_nw",
    "sum_in_cap_ff",
    "max_in_cap_ff",
    "avg_intrinsic_delay_ns",
    "logic_depth_fwd",
    "logic_depth_bwd",
    "arrival_max_norm",
    "required_max_norm",
    "slack_max_norm",
    "is_on_clock_path",
]

PIN_X_SCHEMA = [
    "pin_type_id",
    "pin_dir_id",
    "is_clock_pin",
    "is_reset_pin",
    "is_output_pin",
    "pin_cap_ff",
    "max_cap_ff",
    "arrival_max_norm",
    "required_max_norm",
    "slack_max_norm",
    "slew_max_norm",
    "sta_level",
]

NET_X_SCHEMA = [
    "net_type_id",
    "is_clock_net",
    "is_io_connected",
    "is_io_only",
    "endpoint_count",
    "driver_count",
    "sink_count",
    "log1p_fanout",
    "total_load_cap_ff",
    "driver_strength",
    "wl_group_member_count",
    "wl_group_boundary_ep_count",
]

IOPIN_X_SCHEMA = [
    "io_dir_id",
    "is_clock_port",
    "is_reset_port",
    "arrival_max_norm",
    "required_max_norm",
    "slack_max_norm",
    "net_fanout",
]

GLOBAL_U_SCHEMA = [
    "log1p_num_gates",
    "log1p_num_nets",
    "log1p_num_pins",
    "log1p_num_iopins",
    "seq_gate_ratio",
    "buf_inv_ratio",
    "log1p_synth_area_um2",
    "avg_fanout",
    "max_fanout",
    "max_logic_depth",
    "t_synth_ns",
    "t_base_ns",
    "num_clock_ports",
    "log1p_num_wl_groups",
]

GATE_PIN_ATTR_SCHEMA = ["is_output_pin", "pin_cap_ff"]
PIN_NET_ATTR_SCHEMA = ["is_driver_edge", "pin_cap_ff"]
IO_NET_ATTR_SCHEMA = ["is_driver_edge", "io_dir_id"]

CELL_FUNC_MAP = {
    "SEQ": 0, "BUF": 1, "INV": 2, "CLKGATE": 3, "CONST": 4,
    "AND": 5, "OR": 6, "NAND": 7, "NOR": 8, "XOR": 9,
    "XNOR": 10, "AOI": 11, "OAI": 12, "MUX": 13, "ADDER": 14, "OTHER": 15,
}


def atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_encode_map(path: Path | None = None) -> dict[str, dict[str, int]]:
    csv_path = path or DEFAULT_ENCODE_MAP
    maps: dict[str, dict[str, int]] = collections.defaultdict(dict)
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                maps[row["map_name"]][row["raw_value"].upper()] = int(row["encoded_id"])
    return maps


def parse_cell_function(master: str) -> tuple[int, float, int, int, int, int, int]:
    """Return (func_id, drive_strength, is_seq, is_buf, is_inv, is_clkgate, is_const)."""
    u = master.upper()
    m_drv = re.search(r"_X(\d+)$", u)
    drv = float(m_drv.group(1)) if m_drv else 1.0
    is_seq = int("DFF" in u or "DLH" in u or "DLL" in u or "SDFF" in u or "LATCH" in u)
    is_clkgate = int("CLKGATE" in u)
    is_buf = int(("BUF_" in u or u.startswith("BUF") or "CLKBUF" in u) and not is_clkgate)
    is_inv = int("INV_" in u or u.startswith("INV"))
    is_const = int("LOGIC0" in u or "LOGIC1" in u or "TIE" in u)

    if is_seq:
        fn = "SEQ"
    elif is_clkgate:
        fn = "CLKGATE"
    elif is_buf:
        fn = "BUF"
    elif is_inv:
        fn = "INV"
    elif is_const:
        fn = "CONST"
    elif u.startswith("NAND"):
        fn = "NAND"
    elif u.startswith("NOR"):
        fn = "NOR"
    elif u.startswith("AND"):
        fn = "AND"
    elif u.startswith("OR"):
        fn = "OR"
    elif u.startswith("XNOR"):
        fn = "XNOR"
    elif u.startswith("XOR"):
        fn = "XOR"
    elif u.startswith("AOI"):
        fn = "AOI"
    elif u.startswith("OAI"):
        fn = "OAI"
    elif u.startswith("MUX"):
        fn = "MUX"
    elif u.startswith("FA_") or u.startswith("HA_"):
        fn = "ADDER"
    else:
        fn = "OTHER"
    return CELL_FUNC_MAP[fn], drv, is_seq, is_buf, is_inv, is_clkgate, is_const


def run_postsynth_sta_features(
    synth_v: Path,
    sdc_path: Path,
    top_module: str,
    lib_path: Path,
    sta_exe: str = "sta",
    tcl_script: Path = DEFAULT_STA_TCL,
    tmp_dir: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_sec: int = 300,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Run zero-wireload OpenSTA to extract per-pin and per-port timing priors."""
    work = tmp_dir or Path(tempfile.mkdtemp(prefix="r2g2_sta_"))
    work.mkdir(parents=True, exist_ok=True)
    pin_tsv = work / "postsynth_pin_sta.tsv"
    port_tsv = work / "postsynth_port_sta.tsv"
    sta_env = dict(os.environ if env is None else env)
    sta_env.update({
        "LIB_FILE": str(lib_path),
        "SYNTH_V": str(synth_v),
        "TOP_MODULE": top_module,
        "SDC_FILE": str(sdc_path),
        "OUT_PIN_TSV": str(pin_tsv),
        "OUT_PORT_TSV": str(port_tsv),
    })
    res = subprocess.run(
        [sta_exe, "-exit", "-no_init", "-no_splash", str(tcl_script)],
        env=sta_env, capture_output=True, text=True, timeout=timeout_sec,
    )
    if res.returncode != 0 or "POSTSYNTH_STA_FEATURES_OK" not in res.stdout:
        raise RuntimeError(f"Post-synthesis OpenSTA failed:\n{res.stdout[-500:]}\n{res.stderr[-500:]}")

    def _f(v: str) -> float:
        try:
            x = float(v)
            return x if math.isfinite(x) else float("nan")
        except Exception:
            return float("nan")

    pin_map: dict[str, dict[str, float]] = {}
    with pin_tsv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pin_map[row["full_name"]] = {
                "is_clock": float(row["is_clock"]),
                "sta_level": float(row["sta_level"]),
                "arrival_ns": _f(row["arrival_ns"]),
                "required_ns": _f(row["required_ns"]),
                "slack_ns": _f(row["slack_ns"]),
                "slew_ns": _f(row["slew_ns"]),
            }

    port_map: dict[str, dict[str, float]] = {}
    with port_tsv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            port_map[row["port_name"]] = {
                "is_clock": float(row["is_clock"]),
                "sta_level": float(row["sta_level"]),
                "arrival_ns": _f(row["arrival_ns"]),
                "required_ns": _f(row["required_ns"]),
                "slack_ns": _f(row["slack_ns"]),
                "slew_ns": _f(row["slew_ns"]),
            }
    return pin_map, port_map


def compute_dag_logic_depths(
    n_gates: int,
    gate_is_seq: list[int],
    net_drivers_g: dict[int, list[int]],
    net_sinks_g: dict[int, list[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute forward and backward combinational logic depths via Kahn topological sort."""
    adj: list[list[int]] = [[] for _ in range(n_gates)]
    radj: list[list[int]] = [[] for _ in range(n_gates)]
    indeg = [0] * n_gates
    outdeg = [0] * n_gates

    for net_idx, drvs in net_drivers_g.items():
        sinks = net_sinks_g.get(net_idx, [])
        for u in drvs:
            if gate_is_seq[u]:
                continue
            for v in sinks:
                if u == v or gate_is_seq[v]:
                    continue
                adj[u].append(v)
                radj[v].append(u)
                indeg[v] += 1
                outdeg[u] += 1

    fwd = np.zeros(n_gates, dtype=np.float32)
    q = collections.deque(i for i in range(n_gates) if not gate_is_seq[i] and indeg[i] == 0)
    ind = list(indeg)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if fwd[u] + 1.0 > fwd[v]:
                fwd[v] = fwd[u] + 1.0
            ind[v] -= 1
            if ind[v] == 0:
                q.append(v)

    bwd = np.zeros(n_gates, dtype=np.float32)
    q = collections.deque(i for i in range(n_gates) if not gate_is_seq[i] and outdeg[i] == 0)
    outd = list(outdeg)
    while q:
        u = q.popleft()
        for p in radj[u]:
            if bwd[u] + 1.0 > bwd[p]:
                bwd[p] = bwd[u] + 1.0
            outd[p] -= 1
            if outd[p] == 0:
                q.append(p)

    return fwd, bwd


def _safe_norm_time(val: float, t_base: float, default: float = 0.0) -> float:
    if not math.isfinite(val) or t_base <= 0:
        return default
    return float(np.clip(val / t_base, -5.0, 5.0))


def build_view_b(
    base: SimpleNamespace,
    grouped: SimpleNamespace,
    membership: dict[str, str],
    lib_cells: dict[str, dict[str, Any]],
    lef_macros: dict[str, tuple[float, float, int]],
    enc_maps: dict[str, dict[str, int]],
    pin_sta: dict[str, dict[str, float]],
    port_sta: dict[str, dict[str, float]],
    clock_ports: list[str],
    t_synth_ns: float,
    t_base_ns: float,
    design_name: str,
) -> HeteroData:
    """Build View B (full 4-partite post-synthesis heterogeneous graph) with zero layout leakage."""
    n_gates = len(base.gate_names)
    n_nets = len(base.net_names)
    n_iopins = len(base.io_pin_names)
    gate_to_idx = {g: i for i, g in enumerate(base.gate_names)}
    net_to_idx = {n: i for i, n in enumerate(base.net_names)}
    group_to_idx = {g: i for i, g in enumerate(grouped.net_names)}

    grp_members = collections.Counter(membership.values())
    grp_ep_cnt = collections.Counter(grouped.connection_net_names)
    for gn in grouped.io_pin_net_names:
        grp_ep_cnt[gn] += 1

    pin_records: list[tuple[int, str, str, int]] = []
    seen_pins: set[tuple[int, str]] = set()
    for nname, iname, pname in zip(
        base.connection_net_names, base.connection_inst_names, base.connection_pin_names
    ):
        gi = gate_to_idx[iname]
        ni = net_to_idx[nname]
        if (gi, pname) in seen_pins:
            continue
        seen_pins.add((gi, pname))
        pin_records.append((gi, iname, pname, ni))
    pin_records.sort(key=lambda x: (x[0], x[2]))
    n_pins = len(pin_records)

    gate_fanin = [0] * n_gates
    gate_fanout = [0] * n_gates
    gate_pin_cnt = [0] * n_gates
    gate_sum_in_cap = [0.0] * n_gates
    gate_max_in_cap = [0.0] * n_gates
    gate_is_seq = [0] * n_gates
    gate_drv = [1.0] * n_gates

    net_drv_cnt = [0] * n_nets
    net_sink_cnt = [0] * n_nets
    net_io_cnt = [0] * n_nets
    net_load_cap = [0.0] * n_nets
    net_drv_strength = [0.0] * n_nets
    net_has_clk_pin = [False] * n_nets
    net_has_rst_pin = [False] * n_nets
    net_drivers_g: dict[int, list[int]] = collections.defaultdict(list)
    net_sinks_g: dict[int, list[int]] = collections.defaultdict(list)

    pin_dir_list = [0] * n_pins
    pin_cap_list = [0.0] * n_pins
    pin_max_cap_list = [0.0] * n_pins
    pin_is_clk_list = [0] * n_pins
    pin_is_rst_list = [0] * n_pins

    cell_type_map = enc_maps.get("cell_type_id", {})
    pin_type_map = enc_maps.get("pin_type_id", {})

    gate_parsed = []
    for gi, master in enumerate(base.gate_masters):
        gp = parse_cell_function(master)
        gate_parsed.append(gp)
        gate_drv[gi] = gp[1]
        gate_is_seq[gi] = gp[2]

    gp_src, gp_dst, gp_attr = [], [], []
    pn_src, pn_dst, pn_attr = [], [], []
    for pi, (gi, _iname, pname, ni) in enumerate(pin_records):
        master_u = base.gate_masters[gi].upper()
        cinfo = lib_cells.get(master_u, {})
        pinfo = cinfo.get("pins", {}).get(pname, {})
        pdir_str = str(pinfo.get("direction", "INPUT")).upper()
        pdir = 1 if pdir_str == "OUTPUT" else (2 if pdir_str == "INOUT" else 0)

        cap_ff = float(pinfo.get("capacitance_ff", 0.0) or 0.0)
        max_cap_ff = float(pinfo.get("max_capacitance_ff", 0.0) or 0.0)
        is_clk = int(bool(pinfo.get("clock", False)) or pname.upper() in ("CK", "CLK", "CP", "GCK"))
        is_rst = int(pname.upper() in ("RN", "SN", "RST", "RESET", "CLR", "SET", "R", "S"))

        pin_dir_list[pi] = pdir
        pin_cap_list[pi] = cap_ff
        pin_max_cap_list[pi] = max_cap_ff
        pin_is_clk_list[pi] = is_clk
        pin_is_rst_list[pi] = is_rst

        gate_pin_cnt[gi] += 1
        if pdir == 1:
            gate_fanout[gi] += 1
            net_drv_cnt[ni] += 1
            net_drv_strength[ni] = max(net_drv_strength[ni], gate_drv[gi])
            net_drivers_g[ni].append(gi)
        else:
            gate_fanin[gi] += 1
            gate_sum_in_cap[gi] += cap_ff
            gate_max_in_cap[gi] = max(gate_max_in_cap[gi], cap_ff)
            net_sink_cnt[ni] += 1
            net_load_cap[ni] += cap_ff
            net_sinks_g[ni].append(gi)
        if is_clk:
            net_has_clk_pin[ni] = True
        if is_rst:
            net_has_rst_pin[ni] = True

        gp_src.append(gi)
        gp_dst.append(pi)
        gp_attr.append([float(pdir == 1), cap_ff])
        pn_src.append(pi)
        pn_dst.append(ni)
        pn_attr.append([float(pdir == 1), cap_ff])

    in_src, in_dst, in_attr = [], [], []
    clock_port_set = set(clock_ports)
    io_dir_list = []
    for ii, (ioname, nname, iodir) in enumerate(
        zip(base.io_pin_names, base.io_pin_net_names, base.io_pin_directions)
    ):
        ni = net_to_idx[nname]
        net_io_cnt[ni] += 1
        du = iodir.upper()
        if du == "OUTPUT":
            d_id, is_drv = 1, 0.0
            net_sink_cnt[ni] += 1
        elif du == "INOUT":
            d_id, is_drv = 2, 1.0
            net_drv_cnt[ni] += 1
        else:
            d_id, is_drv = 0, 1.0
            net_drv_cnt[ni] += 1
        io_dir_list.append(d_id)
        if ioname in clock_port_set or ioname.split("[")[0] in clock_port_set:
            net_has_clk_pin[ni] = True
        if any(k in ioname.lower() for k in ("rst", "reset", "clr")):
            net_has_rst_pin[ni] = True
        in_src.append(ii)
        in_dst.append(ni)
        in_attr.append([is_drv, float(d_id)])

    fwd_depth, bwd_depth = compute_dag_logic_depths(n_gates, gate_is_seq, net_drivers_g, net_sinks_g)

    pin_x = np.zeros((n_pins, len(PIN_X_SCHEMA)), dtype=np.float32)
    gate_sta_arr: list[list[float]] = [[] for _ in range(n_gates)]
    gate_sta_req: list[list[float]] = [[] for _ in range(n_gates)]
    gate_sta_slk: list[list[float]] = [[] for _ in range(n_gates)]
    gate_on_clk = [0] * n_gates

    for pi, (gi, iname, pname, ni) in enumerate(pin_records):
        st = pin_sta.get(f"{iname}/{pname}") or pin_sta.get(f"{canonical_name(iname)}/{pname}") or {}
        arr_n = _safe_norm_time(st.get("arrival_ns", float("nan")), t_base_ns, 0.0)
        req_n = _safe_norm_time(st.get("required_ns", float("nan")), t_base_ns, 1.0)
        slk_n = _safe_norm_time(st.get("slack_ns", float("nan")), t_base_ns, 1.0)
        slw_n = _safe_norm_time(st.get("slew_ns", float("nan")), t_base_ns, 0.0)
        is_clk_sta = int(st.get("is_clock", 0.0) > 0.5)
        sta_lvl = float(st.get("sta_level", 0.0))

        if is_clk_sta or pin_is_clk_list[pi]:
            gate_on_clk[gi] = 1
            net_has_clk_pin[ni] = True
        if math.isfinite(st.get("arrival_ns", float("nan"))):
            gate_sta_arr[gi].append(arr_n)
        if math.isfinite(st.get("required_ns", float("nan"))):
            gate_sta_req[gi].append(req_n)
        if math.isfinite(st.get("slack_ns", float("nan"))):
            gate_sta_slk[gi].append(slk_n)

        ptype_id = float(pin_type_map.get(pname.upper(), len(pin_type_map)))
        pin_x[pi] = [
            ptype_id, float(pin_dir_list[pi]), float(pin_is_clk_list[pi] or is_clk_sta),
            float(pin_is_rst_list[pi]), float(pin_dir_list[pi] == 1),
            float(pin_cap_list[pi]), float(pin_max_cap_list[pi]),
            arr_n, req_n, slk_n, slw_n, sta_lvl,
        ]

    gate_x = np.zeros((n_gates, len(GATE_X_SCHEMA)), dtype=np.float32)
    total_synth_area = 0.0
    for gi, master in enumerate(base.gate_masters):
        mu = master.upper()
        func_id, drv, is_seq, is_buf, is_inv, is_cg, is_const = gate_parsed[gi]
        ctype_id = float(cell_type_map.get(mu, len(cell_type_map)))
        w_um, h_um, lef_pins = lef_macros.get(mu, (0.0, 0.0, max(1, gate_pin_cnt[gi])))
        cinfo = lib_cells.get(mu, {})
        area = (w_um * h_um) if (w_um > 0 and h_um > 0) else float(cinfo.get("area", 0.0) or 0.0)
        total_synth_area += area
        pin_density = float(lef_pins) / max(area, 1e-4)
        lkg_nw = float(cinfo.get("cell_leakage_power", 0.0) or 0.0)
        intr_delay = float(cinfo.get("avg_delay_ns", 0.05 / max(1.0, math.sqrt(drv))) or 0.05)

        arr_g = max(gate_sta_arr[gi]) if gate_sta_arr[gi] else 0.0
        req_g = min(gate_sta_req[gi]) if gate_sta_req[gi] else 1.0
        slk_g = min(gate_sta_slk[gi]) if gate_sta_slk[gi] else 1.0

        gate_x[gi] = [
            ctype_id, float(func_id), float(drv), float(is_seq), float(is_buf), float(is_inv),
            float(is_cg), float(is_const), float(gate_fanin[gi]), float(gate_fanout[gi]),
            float(gate_pin_cnt[gi]), float(w_um), float(h_um), float(area), float(pin_density),
            float(lkg_nw), float(gate_sum_in_cap[gi]), float(gate_max_in_cap[gi]),
            float(intr_delay), float(fwd_depth[gi]), float(bwd_depth[gi]),
            float(arr_g), float(req_g), float(slk_g), float(gate_on_clk[gi]),
        ]

    net_x = np.zeros((n_nets, len(NET_X_SCHEMA)), dtype=np.float32)
    net_wl_group_id = np.zeros(n_nets, dtype=np.int64)
    for ni, nname in enumerate(base.net_names):
        g_rep = membership[nname]
        net_wl_group_id[ni] = group_to_idx[g_rep]
        ep_cnt = net_drv_cnt[ni] + net_sink_cnt[ni]
        is_io_conn = int(net_io_cnt[ni] > 0)
        is_io_only = int(net_io_cnt[ni] == ep_cnt and ep_cnt > 0)
        is_clk = int(net_has_clk_pin[ni])
        is_rst = int(net_has_rst_pin[ni] and not is_clk)
        is_const_net = int(any(gate_parsed[dg][6] == 1 for dg in net_drivers_g.get(ni, [])))
        ntype = 1 if is_clk else (2 if is_rst else (3 if is_const_net else 0))

        net_x[ni] = [
            float(ntype), float(is_clk), float(is_io_conn), float(is_io_only),
            float(ep_cnt), float(net_drv_cnt[ni]), float(net_sink_cnt[ni]),
            float(math.log1p(net_sink_cnt[ni])), float(net_load_cap[ni]),
            float(net_drv_strength[ni]), float(grp_members[g_rep]), float(grp_ep_cnt[g_rep]),
        ]

    iopin_x = np.zeros((n_iopins, len(IOPIN_X_SCHEMA)), dtype=np.float32)
    for ii, (ioname, nname) in enumerate(zip(base.io_pin_names, base.io_pin_net_names)):
        ni = net_to_idx[nname]
        st = port_sta.get(ioname, {})
        arr_n = _safe_norm_time(st.get("arrival_ns", float("nan")), t_base_ns, 0.0)
        req_n = _safe_norm_time(st.get("required_ns", float("nan")), t_base_ns, 1.0)
        slk_n = _safe_norm_time(st.get("slack_ns", float("nan")), t_base_ns, 1.0)
        is_clk_p = int(ioname in clock_port_set or ioname.split("[")[0] in clock_port_set or st.get("is_clock", 0.0) > 0.5)
        is_rst_p = int(any(k in ioname.lower() for k in ("rst", "reset", "clr")))
        iopin_x[ii] = [float(io_dir_list[ii]), float(is_clk_p), float(is_rst_p), arr_n, req_n, slk_n, float(net_sink_cnt[ni])]

    seq_ratio = sum(gate_is_seq) / max(1, n_gates)
    buf_inv_ratio = sum(1 for gp in gate_parsed if gp[3] or gp[4]) / max(1, n_gates)
    avg_fo = float(np.mean(net_sink_cnt)) if n_nets else 0.0
    max_fo = float(max(net_sink_cnt)) if n_nets else 0.0
    max_depth = float(max(fwd_depth.max(initial=0.0), bwd_depth.max(initial=0.0)))
    global_u = np.array([[
        math.log1p(n_gates), math.log1p(n_nets), math.log1p(n_pins), math.log1p(n_iopins),
        seq_ratio, buf_inv_ratio, math.log1p(total_synth_area), avg_fo, max_fo, max_depth,
        float(t_synth_ns), float(t_base_ns), float(len(clock_ports)), math.log1p(len(grouped.net_names)),
    ]], dtype=np.float32)

    data = HeteroData()
    data.view_name = "B"
    data.schema_version = VIEW_SCHEMA_VERSION
    data.design_name = design_name
    data.num_base_gates = n_gates
    data.num_base_nets = n_nets
    data.num_wl_groups = len(grouped.net_names)
    data.u = torch.from_numpy(global_u)
    data.u_schema = list(GLOBAL_U_SCHEMA)

    data["gate"].x = torch.from_numpy(gate_x)
    data["gate"].x_schema = list(GATE_X_SCHEMA)
    data["pin"].x = torch.from_numpy(pin_x)
    data["pin"].x_schema = list(PIN_X_SCHEMA)
    data["net"].x = torch.from_numpy(net_x)
    data["net"].x_schema = list(NET_X_SCHEMA)
    data["net"].wl_group_id = torch.from_numpy(net_wl_group_id)
    data["io_pin"].x = torch.from_numpy(iopin_x)
    data["io_pin"].x_schema = list(IOPIN_X_SCHEMA)

    def _ei(s: list[int], d: list[int]) -> torch.Tensor:
        return torch.tensor([s, d], dtype=torch.long) if s else torch.empty((2, 0), dtype=torch.long)

    def _ea(rows: list[list[float]], dim: int) -> torch.Tensor:
        return torch.tensor(rows, dtype=torch.float32) if rows else torch.empty((0, dim), dtype=torch.float32)

    data["gate", "has", "pin"].edge_index = _ei(gp_src, gp_dst)
    data["gate", "has", "pin"].edge_attr = _ea(gp_attr, 2)
    data["gate", "has", "pin"].edge_schema = list(GATE_PIN_ATTR_SCHEMA)

    data["pin", "connects_to", "net"].edge_index = _ei(pn_src, pn_dst)
    data["pin", "connects_to", "net"].edge_attr = _ea(pn_attr, 2)
    data["pin", "connects_to", "net"].edge_schema = list(PIN_NET_ATTR_SCHEMA)

    data["io_pin", "connects_to", "net"].edge_index = _ei(in_src, in_dst)
    data["io_pin", "connects_to", "net"].edge_attr = _ea(in_attr, 2)
    data["io_pin", "connects_to", "net"].edge_schema = list(IO_NET_ATTR_SCHEMA)
    return data


def transform_b_to_c(vb: HeteroData) -> HeteroData:
    """View C: Fold pin nodes into gate|pin_incidence|net edges; keep {gate, net, io_pin}."""
    vc = HeteroData()
    vc.view_name = "C"
    vc.schema_version = vb.schema_version
    vc.design_name = vb.design_name
    vc.num_base_gates = vb.num_base_gates
    vc.num_base_nets = vb.num_base_nets
    vc.num_wl_groups = vb.num_wl_groups
    vc.u = vb.u.clone()
    vc.u_schema = list(vb.u_schema)

    for nt in ("gate", "net", "io_pin"):
        vc[nt].x = vb[nt].x.clone()
        vc[nt].x_schema = list(vb[nt].x_schema)
    vc["net"].wl_group_id = vb["net"].wl_group_id.clone()

    gp_ei = vb["gate", "has", "pin"].edge_index
    gp_ea = vb["gate", "has", "pin"].edge_attr
    pn_ei = vb["pin", "connects_to", "net"].edge_index
    pn_ea = vb["pin", "connects_to", "net"].edge_attr

    n_pins = vb["pin"].x.size(0)
    gate_of_pin = torch.empty(n_pins, dtype=torch.long)
    gp_row = torch.empty(n_pins, dtype=torch.long)
    gate_of_pin[gp_ei[1]] = gp_ei[0]
    gp_row[gp_ei[1]] = torch.arange(gp_ei.size(1), dtype=torch.long)

    net_of_pin = torch.empty(n_pins, dtype=torch.long)
    pn_row = torch.empty(n_pins, dtype=torch.long)
    net_of_pin[pn_ei[0]] = pn_ei[1]
    pn_row[pn_ei[0]] = torch.arange(pn_ei.size(1), dtype=torch.long)

    vc["gate", "pin_incidence", "net"].edge_index = torch.stack([gate_of_pin, net_of_pin], dim=0)
    vc["gate", "pin_incidence", "net"].edge_attr = torch.cat([gp_ea[gp_row], vb["pin"].x, pn_ea[pn_row]], dim=1)
    vc["gate", "pin_incidence", "net"].edge_schema = (
        [f"gate_pin::{c}" for c in vb["gate", "has", "pin"].edge_schema]
        + [f"pin::{c}" for c in vb["pin"].x_schema]
        + [f"pin_net::{c}" for c in vb["pin", "connects_to", "net"].edge_schema]
    )

    vc["io_pin", "connects_to", "net"].edge_index = vb["io_pin", "connects_to", "net"].edge_index.clone()
    vc["io_pin", "connects_to", "net"].edge_attr = vb["io_pin", "connects_to", "net"].edge_attr.clone()
    vc["io_pin", "connects_to", "net"].edge_schema = list(vb["io_pin", "connects_to", "net"].edge_schema)
    return vc


def transform_b_to_d(vb: HeteroData) -> HeteroData:
    """Vectorized View D: Fold net nodes into 4 net_connection edge types with entity_weight."""
    vd = HeteroData()
    vd.view_name = "D"
    vd.schema_version = vb.schema_version
    vd.design_name = vb.design_name
    vd.num_base_gates = vb.num_base_gates
    vd.num_base_nets = vb.num_base_nets
    vd.num_wl_groups = vb.num_wl_groups
    vd.u = vb.u.clone()
    vd.u_schema = list(vb.u_schema)

    for nt in ("gate", "pin", "io_pin"):
        vd[nt].x = vb[nt].x.clone()
        vd[nt].x_schema = list(vb[nt].x_schema)

    vd["gate", "has", "pin"].edge_index = vb["gate", "has", "pin"].edge_index.clone()
    vd["gate", "has", "pin"].edge_attr = vb["gate", "has", "pin"].edge_attr.clone()
    vd["gate", "has", "pin"].edge_schema = list(vb["gate", "has", "pin"].edge_schema)

    n_nets = vb["net"].x.size(0)
    net_x = vb["net"].x
    net_wl_gid = vb["net"].wl_group_id.numpy()

    pn_ei = vb["pin", "connects_to", "net"].edge_index.numpy()
    pn_ea = vb["pin", "connects_to", "net"].edge_attr
    pn_drv = (pn_ea[:, 0] > 0.5).numpy()

    in_ei = vb["io_pin", "connects_to", "net"].edge_index.numpy()
    in_ea = vb["io_pin", "connects_to", "net"].edge_attr
    in_drv = (in_ea[:, 0] > 0.5).numpy()

    n_in = in_ei.shape[1]
    inc_ea = torch.cat([in_ea, pn_ea], dim=0)
    net_eps: list[list[tuple[int, int, bool, int]]] = [[] for _ in range(n_nets)]
    for e in range(n_in):
        net_eps[int(in_ei[1, e])].append((0, int(in_ei[0, e]), bool(in_drv[e]), e))
    for e in range(pn_ei.shape[1]):
        net_eps[int(pn_ei[1, e])].append((1, int(pn_ei[0, e]), bool(pn_drv[e]), n_in + e))

    rel_map = {
        (0, 0): ("io_pin", "net_connection", "io_pin"),
        (0, 1): ("io_pin", "net_connection", "pin"),
        (1, 0): ("pin", "net_connection", "io_pin"),
        (1, 1): ("pin", "net_connection", "pin"),
    }
    buckets: dict[tuple[int, int], dict[str, list[Any]]] = {
        k: {"src": [], "dst": [], "src_inc": [], "dst_inc": [], "snet": [], "wgid": [], "w": []}
        for k in rel_map
    }

    for ni in range(n_nets):
        eps = net_eps[ni]
        if not eps:
            continue
        if len(eps) > 1:
            eps.sort(key=lambda t: (t[0], t[1]))
        drvs = [ep for ep in eps if ep[2]]
        sinks = [ep for ep in eps if not ep[2]]
        pairs: list[tuple[Any, Any]] = []
        if drvs and sinks:
            for d_ep in drvs:
                for s_ep in sinks:
                    pairs.append((d_ep, s_ep))
        elif len(eps) >= 2:
            hub = eps[0]
            for other in eps[1:]:
                pairs.append((hub, other))
        else:
            pairs.append((eps[0], eps[0]))

        weight = 1.0 / len(pairs)
        wgid = int(net_wl_gid[ni])
        for src_ep, dst_ep in pairs:
            b = buckets[(src_ep[0], dst_ep[0])]
            b["src"].append(src_ep[1])
            b["dst"].append(dst_ep[1])
            b["src_inc"].append(src_ep[3])
            b["dst_inc"].append(dst_ep[3])
            b["snet"].append(ni)
            b["wgid"].append(wgid)
            b["w"].append(weight)

    attr_dim = 2 + net_x.size(1) + 2
    net_edge_schema = (
        [f"src_inc::{c}" for c in PIN_NET_ATTR_SCHEMA]
        + [f"net::{c}" for c in vb["net"].x_schema]
        + [f"dst_inc::{c}" for c in PIN_NET_ATTR_SCHEMA]
    )
    for k, rel in rel_map.items():
        b = buckets[k]
        if b["src"]:
            s_idx = torch.tensor(b["src_inc"], dtype=torch.long)
            d_idx = torch.tensor(b["dst_inc"], dtype=torch.long)
            snet_t = torch.tensor(b["snet"], dtype=torch.long)
            vd[rel].edge_index = torch.tensor([b["src"], b["dst"]], dtype=torch.long)
            vd[rel].edge_attr = torch.cat([inc_ea[s_idx], net_x[snet_t], inc_ea[d_idx]], dim=1)
            vd[rel].source_net_id = snet_t
            vd[rel].wl_group_id = torch.tensor(b["wgid"], dtype=torch.long)
            vd[rel].entity_weight = torch.tensor(b["w"], dtype=torch.float32)
        else:
            vd[rel].edge_index = torch.empty((2, 0), dtype=torch.long)
            vd[rel].edge_attr = torch.empty((0, attr_dim), dtype=torch.float32)
            vd[rel].source_net_id = torch.empty((0,), dtype=torch.long)
            vd[rel].wl_group_id = torch.empty((0,), dtype=torch.long)
            vd[rel].entity_weight = torch.empty((0,), dtype=torch.float32)
        vd[rel].edge_schema = list(net_edge_schema)
    return vd


def transform_d_to_e(vd: HeteroData) -> HeteroData:
    """Vectorized View E: Fold gate nodes into pin|cell_arc|pin edges; keep {pin, io_pin}."""
    ve = HeteroData()
    ve.view_name = "E"
    ve.schema_version = vd.schema_version
    ve.design_name = vd.design_name
    ve.num_base_gates = vd.num_base_gates
    ve.num_base_nets = vd.num_base_nets
    ve.num_wl_groups = vd.num_wl_groups
    ve.u = vd.u.clone()
    ve.u_schema = list(vd.u_schema)

    for nt in ("pin", "io_pin"):
        ve[nt].x = vd[nt].x.clone()
        ve[nt].x_schema = list(vd[nt].x_schema)

    for s in ("pin", "io_pin"):
        for d in ("pin", "io_pin"):
            rel = (s, "net_connection", d)
            ve[rel].edge_index = vd[rel].edge_index.clone()
            ve[rel].edge_attr = vd[rel].edge_attr.clone()
            ve[rel].source_net_id = vd[rel].source_net_id.clone()
            ve[rel].wl_group_id = vd[rel].wl_group_id.clone()
            ve[rel].entity_weight = vd[rel].entity_weight.clone()
            ve[rel].edge_schema = list(vd[rel].edge_schema)

    n_gates = vd["gate"].x.size(0)
    gate_x = vd["gate"].x
    gp_ei = vd["gate", "has", "pin"].edge_index.numpy()
    gp_ea = vd["gate", "has", "pin"].edge_attr
    gp_out = (gp_ea[:, 0] > 0.5).numpy()

    gate_pins: list[list[tuple[int, bool, int]]] = [[] for _ in range(n_gates)]
    for e in range(gp_ei.shape[1]):
        gate_pins[int(gp_ei[0, e])].append((int(gp_ei[1, e]), bool(gp_out[e]), e))

    src_l, dst_l, s_row, d_row, sg_l, w_l = [], [], [], [], [], []
    for gi in range(n_gates):
        plist = gate_pins[gi]
        if not plist:
            continue
        if len(plist) > 1:
            plist.sort(key=lambda t: t[0])
        ins = [p for p in plist if not p[1]]
        outs = [p for p in plist if p[1]]
        pairs: list[tuple[Any, Any]] = []
        if ins and outs:
            for ip in ins:
                for op in outs:
                    pairs.append((ip, op))
        elif len(plist) >= 2:
            hub = plist[0]
            for other in plist[1:]:
                pairs.append((hub, other))
        else:
            pairs.append((plist[0], plist[0]))

        weight = 1.0 / len(pairs)
        for sp, dp in pairs:
            src_l.append(sp[0])
            dst_l.append(dp[0])
            s_row.append(sp[2])
            d_row.append(dp[2])
            sg_l.append(gi)
            w_l.append(weight)

    rel_arc = ("pin", "cell_arc", "pin")
    if src_l:
        sr_t = torch.tensor(s_row, dtype=torch.long)
        dr_t = torch.tensor(d_row, dtype=torch.long)
        sg_t = torch.tensor(sg_l, dtype=torch.long)
        ve[rel_arc].edge_index = torch.tensor([src_l, dst_l], dtype=torch.long)
        ve[rel_arc].edge_attr = torch.cat([gp_ea[sr_t], gate_x[sg_t], gp_ea[dr_t]], dim=1)
        ve[rel_arc].source_gate_id = sg_t
        ve[rel_arc].entity_weight = torch.tensor(w_l, dtype=torch.float32)
    else:
        ve[rel_arc].edge_index = torch.empty((2, 0), dtype=torch.long)
        ve[rel_arc].edge_attr = torch.empty((0, 4 + gate_x.size(1)), dtype=torch.float32)
        ve[rel_arc].source_gate_id = torch.empty((0,), dtype=torch.long)
        ve[rel_arc].entity_weight = torch.empty((0,), dtype=torch.float32)
    ve[rel_arc].edge_schema = (
        [f"in_gp::{c}" for c in GATE_PIN_ATTR_SCHEMA]
        + [f"gate::{c}" for c in vd["gate"].x_schema]
        + [f"out_gp::{c}" for c in GATE_PIN_ATTR_SCHEMA]
    )
    return ve


def transform_d_to_f(vd: HeteroData) -> HeteroData:
    """View F: Fold internal pin endpoints onto owner gates; keep compact {gate, io_pin}."""
    vf = HeteroData()
    vf.view_name = "F"
    vf.schema_version = vd.schema_version
    vf.design_name = vd.design_name
    vf.num_base_gates = vd.num_base_gates
    vf.num_base_nets = vd.num_base_nets
    vf.num_wl_groups = vd.num_wl_groups
    vf.u = vd.u.clone()
    vf.u_schema = list(vd.u_schema)

    for nt in ("gate", "io_pin"):
        vf[nt].x = vd[nt].x.clone()
        vf[nt].x_schema = list(vd[nt].x_schema)

    pin_x = vd["pin"].x
    pin_dim = pin_x.size(1)
    n_pins = pin_x.size(0)
    gp_ei = vd["gate", "has", "pin"].edge_index
    pin_owner = torch.empty(n_pins, dtype=torch.long)
    pin_owner[gp_ei[1]] = gp_ei[0]

    mapping = [
        (("pin", "net_connection", "pin"), ("gate", "net_connection", "gate"), True, True),
        (("pin", "net_connection", "io_pin"), ("gate", "net_connection", "io_pin"), True, False),
        (("io_pin", "net_connection", "pin"), ("io_pin", "net_connection", "gate"), False, True),
        (("io_pin", "net_connection", "io_pin"), ("io_pin", "net_connection", "io_pin"), False, False),
    ]
    d_schema = list(vd["pin", "net_connection", "pin"].edge_schema)
    f_schema = (
        d_schema
        + [f"src_pin::{c}" for c in vd["pin"].x_schema]
        + [f"dst_pin::{c}" for c in vd["pin"].x_schema]
        + ["src_is_internal_pin", "dst_is_internal_pin"]
    )
    f_dim = len(f_schema)

    for d_rel, f_rel, s_is_pin, d_is_pin in mapping:
        ei = vd[d_rel].edge_index
        ea = vd[d_rel].edge_attr
        m = ei.size(1)
        if m > 0:
            src_nodes = pin_owner[ei[0]] if s_is_pin else ei[0].clone()
            dst_nodes = pin_owner[ei[1]] if d_is_pin else ei[1].clone()
            src_slot = pin_x[ei[0]] if s_is_pin else torch.zeros((m, pin_dim), dtype=torch.float32)
            dst_slot = pin_x[ei[1]] if d_is_pin else torch.zeros((m, pin_dim), dtype=torch.float32)
            flags = torch.tensor([[1.0 if s_is_pin else 0.0, 1.0 if d_is_pin else 0.0]], dtype=torch.float32).expand(m, 2)
            vf[f_rel].edge_index = torch.stack([src_nodes, dst_nodes], dim=0)
            vf[f_rel].edge_attr = torch.cat([ea, src_slot, dst_slot, flags], dim=1)
            vf[f_rel].source_net_id = vd[d_rel].source_net_id.clone()
            vf[f_rel].wl_group_id = vd[d_rel].wl_group_id.clone()
            vf[f_rel].entity_weight = vd[d_rel].entity_weight.clone()
        else:
            vf[f_rel].edge_index = torch.empty((2, 0), dtype=torch.long)
            vf[f_rel].edge_attr = torch.empty((0, f_dim), dtype=torch.float32)
            vf[f_rel].source_net_id = torch.empty((0,), dtype=torch.long)
            vf[f_rel].wl_group_id = torch.empty((0,), dtype=torch.long)
            vf[f_rel].entity_weight = torch.empty((0,), dtype=torch.float32)
        vf[f_rel].edge_schema = list(f_schema)
    return vf


def build_all_five_views_from_view_b(vb: HeteroData) -> dict[str, HeteroData]:
    """Derive lossless Views C, D, E, and F from View B."""
    vc = transform_b_to_c(vb)
    vd = transform_b_to_d(vb)
    ve = transform_d_to_e(vd)
    vf = transform_d_to_f(vd)
    return {"B": vb, "C": vc, "D": vd, "E": ve, "F": vf}


def verify_five_views(views: dict[str, HeteroData], n_gates: int, n_nets: int) -> dict[str, Any]:
    """Verify node sets, finiteness, zero layout leakage, and entity_weight conservation."""
    expected_nodes = {
        "B": {"gate", "pin", "net", "io_pin"},
        "C": {"gate", "net", "io_pin"},
        "D": {"gate", "pin", "io_pin"},
        "E": {"pin", "io_pin"},
        "F": {"gate", "io_pin"},
    }
    stats: dict[str, Any] = {}
    for vname, g in views.items():
        assert set(g.node_types) == expected_nodes[vname], f"View {vname} node_types mismatch: {g.node_types}"
        assert torch.isfinite(g.u).all(), f"View {vname} global u has non-finite values"
        for nt in g.node_types:
            assert torch.isfinite(g[nt].x).all(), f"View {vname} {nt}.x has non-finite values"
        for et in g.edge_types:
            assert "congestion_geom" not in et[1], f"Post-synth View {vname} must not contain layout geometry edges"
            assert torch.isfinite(g[et].edge_attr).all(), f"View {vname} {et} edge_attr has non-finite values"
            ei = g[et].edge_index
            if ei.numel() > 0:
                assert int(ei[0].max()) < g[et[0]].x.size(0)
                assert int(ei[1].max()) < g[et[2]].x.size(0)

        if vname in ("D", "E", "F"):
            w_by_net = torch.zeros(n_nets, dtype=torch.float64)
            for et in g.edge_types:
                if et[1] == "net_connection" and g[et].edge_index.size(1) > 0:
                    w_by_net.index_add_(0, g[et].source_net_id, g[et].entity_weight.double())
            nz = w_by_net > 0
            assert torch.allclose(w_by_net[nz], torch.ones_like(w_by_net[nz]), atol=1e-4), (
                f"View {vname} net entity_weight sum != 1"
            )

        if vname == "E":
            rel_arc = ("pin", "cell_arc", "pin")
            w_by_gate = torch.zeros(n_gates, dtype=torch.float64)
            if g[rel_arc].edge_index.size(1) > 0:
                w_by_gate.index_add_(0, g[rel_arc].source_gate_id, g[rel_arc].entity_weight.double())
            nz_g = w_by_gate > 0
            assert torch.allclose(w_by_gate[nz_g], torch.ones_like(w_by_gate[nz_g]), atol=1e-4), (
                "View E cell_arc entity_weight sum != 1"
            )
            assert int(nz_g.sum()) == n_gates, f"View E covers only {int(nz_g.sum())}/{n_gates} gates"

        stats[vname] = {
            "nodes": {nt: int(g[nt].x.size(0)) for nt in sorted(g.node_types)},
            "edges": {"|".join(et): int(g[et].edge_index.size(1)) for et in sorted(g.edge_types)},
        }
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert post-synthesis netlist into 5 lossless PyG views (B/C/D/E/F).")
    ap.add_argument("--design-name", required=True)
    ap.add_argument("--top-module", required=True)
    ap.add_argument("--synth-json", type=Path, required=True, help="Yosys synth.json (or .json.gz)")
    ap.add_argument("--synth-v", type=Path, default=None, help="Post-synthesis Verilog for OpenSTA (optional)")
    ap.add_argument("--sdc", type=Path, default=None, help="Signoff SDC for OpenSTA (optional)")
    ap.add_argument("--lib", type=Path, action="append", required=True, help="Liberty .lib file(s) (repeatable for macros)")
    ap.add_argument("--macro-lef", type=Path, action="append", required=True, help="Macro LEF file(s)")
    ap.add_argument("--clock-port", action="append", default=["clk"])
    ap.add_argument("--t-synth-ns", type=float, default=1.0)
    ap.add_argument("--t-base-ns", type=float, default=1.0)
    ap.add_argument("--sta-exe", default="sta")
    ap.add_argument("--skip-sta", action="store_true", help="Skip OpenSTA call (zero-fill timing priors for offline testing)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    base, grouped, membership, _lib, lib_cells = build_base_and_wl_groups_from_yosys_json(
        args.synth_json, args.top_module, args.lib
    )
    lef_macros = parse_lef_macro_sizes(args.macro_lef)
    enc_maps = load_encode_map()

    if not args.skip_sta and args.synth_v and args.sdc:
        pin_sta, port_sta = run_postsynth_sta_features(
            args.synth_v, args.sdc, args.top_module, args.lib[0], sta_exe=args.sta_exe
        )
    else:
        pin_sta, port_sta = {}, {}

    vb = build_view_b(
        base=base, grouped=grouped, membership=membership, lib_cells=lib_cells,
        lef_macros=lef_macros, enc_maps=enc_maps, pin_sta=pin_sta, port_sta=port_sta,
        clock_ports=args.clock_port, t_synth_ns=args.t_synth_ns, t_base_ns=args.t_base_ns,
        design_name=args.design_name,
    )
    views = build_all_five_views_from_view_b(vb)
    stats = verify_five_views(views, len(base.gate_names), len(base.net_names))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for vname, g in views.items():
        atomic_torch_save(g, args.out_dir / f"view_{vname}.pt")
    meta = {
        "schema_version": VIEW_SCHEMA_VERSION,
        "design_name": args.design_name,
        "top_module": args.top_module,
        "clock_ports": args.clock_port,
        "t_synth_ns": args.t_synth_ns,
        "t_base_ns": args.t_base_ns,
        "num_base_gates": len(base.gate_names),
        "num_base_nets": len(base.net_names),
        "num_wl_groups": len(grouped.net_names),
        "view_stats": stats,
    }
    (args.out_dir / "base_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    gc.collect()
    print(f"[5-Views OK] {args.design_name}: {len(base.gate_names):,} gates -> saved views B..F to {args.out_dir}")


if __name__ == "__main__":
    main()
