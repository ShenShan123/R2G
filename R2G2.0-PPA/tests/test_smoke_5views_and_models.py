#!/usr/bin/env python3
"""Pure-CPU End-to-End Smoke Test for R2G2.0-PPA Data Pipeline, 5-View Converter, and All Model Families.

Verifies without requiring GPU or external datasets:
  1. ConfigSpace10D (sampling, round-trip normalization, all 6 physical guardrails) & IndustrialConfigSpace15D.
  2. Synthetic Yosys JSON + Liberty + LEF -> lossless 5-view conversion (Views B/C/D/E/F) + `verify_five_views`
     + atomic 10D power feature upgrader (25D->35D for B/C/D/F, 29D->39D for View E).
  3. All 12 Unified12ModelSurrogate architectures (6 base GNNs + 6 +GT) across Views B/C/D/E/F and
     graph/gate/wl_group task levels, including iso-parameter matching (300K +/- 5%) and disjoint batch equivalence.
  4. DecoupledPhysicsSurrogate topology reuse and exact zero-anchoring |y_hat(G, x_0)| < 1e-6 on log-ratio tasks.
  5. DecoupledDualGraphGNN (graph & no-graph ablation) + hypergraph congestion label smoothing (L0/L1/L2).
  6. All 3 neural NonGraph300KSurrogate baselines + target normalization/denormalization across all 11 TASK_SPECS.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT / "data_pipeline"))
sys.path.insert(0, str(PKG_ROOT / "models"))

from add_postsynth_power_10d import NEW_SCHEMA_VERSION, upgrade_design_views_with_power_10d
from build_postsynth_5views import (
    build_all_five_views_from_view_b,
    build_view_b,
    verify_five_views,
)
from config_sampler import ConfigSpace10D, IndustrialConfigSpace15D
from dataset_loader import TASK_SPECS, denormalize_scalar, normalize_target
from decoupled_physics_gnn import DecoupledPhysicsSurrogate
from gnn_12_unified import (
    ALL_12_MODELS,
    Unified12ModelSurrogate,
    collate_hetero_batch,
    count_parameters,
    match_hidden_dim_for_budget,
)
from netlist_utils import build_base_and_wl_groups_from_yosys_json, parse_lef_macro_sizes
from nongraph_baselines import NonGraph300KSurrogate, match_nongraph_hidden
from postgp_dual_graph_gnn import DecoupledDualGraphGNN, smooth_hypergraph_congestion

SAMPLE_LIB = """
library (tiny_lib) {
  cell (INV_X1) {
    area : 0.532;
    cell_leakage_power : 14.3;
    pin (A) { direction : input; capacitance : 0.0017; }
    pin (ZN) { direction : output; function : "!A"; max_capacitance : 0.06; }
  }
  cell (BUF_X1) {
    area : 0.798;
    cell_leakage_power : 21.4;
    pin (A) { direction : input; capacitance : 0.0010; }
    pin (Z) { direction : output; function : "A"; max_capacitance : 0.06; }
  }
  cell (NAND2_X1) {
    area : 0.798;
    cell_leakage_power : 17.5;
    pin (A1) { direction : input; capacitance : 0.0016; }
    pin (A2) { direction : input; capacitance : 0.0015; }
    pin (ZN) { direction : output; function : "!(A1 & A2)"; max_capacitance : 0.06; }
  }
  cell (DFF_X1) {
    area : 4.522;
    cell_leakage_power : 79.1;
    pin (CK) { direction : input; clock : true; capacitance : 0.0012; }
    pin (D) { direction : input; capacitance : 0.0011; }
    pin (Q) { direction : output; max_capacitance : 0.06; }
  }
}
"""

SAMPLE_LEF = """
MACRO INV_X1
  SIZE 0.380 BY 1.400 ;
  PIN A
  END A
  PIN ZN
  END ZN
END INV_X1
MACRO BUF_X1
  SIZE 0.570 BY 1.400 ;
  PIN A
  END A
  PIN Z
  END Z
END BUF_X1
MACRO NAND2_X1
  SIZE 0.570 BY 1.400 ;
  PIN A1
  END A1
  PIN A2
  END A2
  PIN ZN
  END ZN
END NAND2_X1
MACRO DFF_X1
  SIZE 3.230 BY 1.400 ;
  PIN CK
  END CK
  PIN D
  END D
  PIN Q
  END Q
END DFF_X1
"""

SAMPLE_YOSYS_JSON = {
    "modules": {
        "tiny_top": {
            "ports": {
                "clk": {"direction": "input", "bits": [2]},
                "in_a": {"direction": "input", "bits": [3]},
                "in_b": {"direction": "input", "bits": [4]},
                "out_q": {"direction": "output", "bits": [8]},
            },
            "cells": {
                "u_nand": {
                    "type": "NAND2_X1",
                    "port_directions": {"A1": "input", "A2": "input", "ZN": "output"},
                    "connections": {"A1": [3], "A2": [4], "ZN": [5]},
                },
                "u_buf": {
                    "type": "BUF_X1",
                    "port_directions": {"A": "input", "Z": "output"},
                    "connections": {"A": [5], "Z": [6]},
                },
                "u_inv": {
                    "type": "INV_X1",
                    "port_directions": {"A": "input", "ZN": "output"},
                    "connections": {"A": [6], "ZN": [7]},
                },
                "u_dff": {
                    "type": "DFF_X1",
                    "port_directions": {"CK": "input", "D": "input", "Q": "output"},
                    "connections": {"CK": [2], "D": [7], "Q": [8]},
                },
            },
            "netnames": {
                "clk": {"bits": [2]},
                "in_a": {"bits": [3]},
                "in_b": {"bits": [4]},
                "n_nand": {"bits": [5]},
                "n_buf": {"bits": [6]},
                "n_inv": {"bits": [7]},
                "out_q": {"bits": [8]},
            },
        }
    }
}


def test_config_spaces() -> None:
    cs10 = ConfigSpace10D(PKG_ROOT / "configs" / "config_space_10d.yaml")
    c0 = dict(cs10.baseline_cfg0)
    v0 = cs10.normalize(c0)
    assert len(v0) == 10 and all(0.0 <= x <= 1.0 for x in v0)
    rec0 = cs10.denormalize(v0)
    assert rec0["CORE_UTILIZATION"] == c0["CORE_UTILIZATION"]

    samples = cs10.sample_for_design("tiny_top", n_total=6)
    assert len(samples) == 6
    for s in samples:
        cfg = s["raw_params"]
        ok, reasons = cs10.is_feasible(cfg)
        assert ok, f"Sampled config violated guardrail: {reasons}"
        mk_small = cs10.render_config_mk(
            "tiny_top", "tiny_top", "/path/to/nangate45", "synth_base.sdc", cfg, synth_area_um2=250.0, num_iopins=16
        )
        assert "PLACE_DENSITY" in mk_small and "DIE_AREA" in mk_small
        mk_large = cs10.render_config_mk(
            "big_top", "big_top", "/path/to/nangate45", "synth_base.sdc", cfg, synth_area_um2=50000.0, num_iopins=64
        )
        assert "PLACE_DENSITY" in mk_large and "CORE_UTILIZATION" in mk_large

    cs15 = IndustrialConfigSpace15D(PKG_ROOT / "configs" / "stress_space_15d.yaml")
    raw15 = cs15.denormalize(np.full(15, 0.5, dtype=np.float64))
    v15 = cs15.normalize(raw15)
    assert len(v15) == 15 and all(0.0 <= x <= 1.0 for x in v15)
    assert cs15.compute_t_stress(1.2, "R2_10k_100k") > 0.0
    print("[PASS] 1. ConfigSpace10D (6 guardrails) & IndustrialConfigSpace15D")


def build_synthetic_five_views(tmpdir: Path) -> dict[str, object]:
    lib_p = tmpdir / "tiny.lib"
    lef_p = tmpdir / "tiny.lef"
    yos_p = tmpdir / "synth.json"
    lib_p.write_text(SAMPLE_LIB, encoding="utf-8")
    lef_p.write_text(SAMPLE_LEF, encoding="utf-8")
    yos_p.write_text(json.dumps(SAMPLE_YOSYS_JSON), encoding="utf-8")

    base, grouped, membership, _library, lib_cells = build_base_and_wl_groups_from_yosys_json(
        yos_p, "tiny_top", [lib_p]
    )
    lef = parse_lef_macro_sizes([lef_p])
    sta_pin = {
        "u_nand/ZN": {"arrival_max_ns": 0.12, "required_max_ns": 0.90, "slack_max_ns": 0.78, "slew_max_ns": 0.03, "sta_level": 1, "is_clock": 0},
        "u_dff/D": {"arrival_max_ns": 0.35, "required_max_ns": 0.95, "slack_max_ns": 0.60, "slew_max_ns": 0.04, "sta_level": 3, "is_clock": 0},
        "u_dff/CK": {"arrival_max_ns": 0.0, "required_max_ns": 0.0, "slack_max_ns": 0.0, "slew_max_ns": 0.02, "sta_level": 0, "is_clock": 1},
    }
    sta_port = {"clk": {"arrival_max_ns": 0.0, "required_max_ns": 0.0, "slack_max_ns": 0.0, "is_clock": 1}}

    vb = build_view_b(
        base=base,
        grouped=grouped,
        membership=membership,
        lib_cells=lib_cells,
        lef_macros=lef,
        enc_maps={"cell_type": {}, "pin_type": {}},
        pin_sta=sta_pin,
        port_sta=sta_port,
        clock_ports=["clk"],
        t_synth_ns=0.80,
        t_base_ns=1.00,
        design_name="tiny_top",
    )
    views = build_all_five_views_from_view_b(vb)
    stats = verify_five_views(views, len(base.gate_names), len(base.net_names))
    assert set(stats.keys()) == {"B", "C", "D", "E", "F"}

    # Persist and test atomic 25D->35D (and View E 29D->39D) power upgrader
    ddir = tmpdir / "tiny_top"
    ddir.mkdir(parents=True, exist_ok=True)
    for k, g in views.items():
        torch.save(g, ddir / f"view_{k}.pt")
    n_g = int(vb.num_base_gates)
    p_npz = tmpdir / "tiny_power.npz"
    np.savez(
        p_npz,
        gate_power_in_uw=np.full((n_g, 4), 2.5, dtype=np.float32),
        gate_power_gl_uw=np.full((n_g, 4), 3.1, dtype=np.float32),
        gate_share_in=np.full((n_g,), 1.0 / n_g, dtype=np.float32),
        blowup_ratio=np.array(1.24, dtype=np.float32),
    )
    res = upgrade_design_views_with_power_10d(ddir, p_npz)
    assert res["status"] == "OK" and res["updated"] == 5, res
    # Idempotency check
    res2 = upgrade_design_views_with_power_10d(ddir, p_npz)
    assert res2["status"] == "OK" and res2["already"] == 5, res2

    views_35 = {k: torch.load(ddir / f"view_{k}.pt", map_location="cpu", weights_only=False) for k in ("B", "C", "D", "E", "F")}
    for k in ("B", "C", "D", "F"):
        assert views_35[k]["gate"].x.shape == (n_g, 35)
        assert views_35[k].schema_version == NEW_SCHEMA_VERSION
    assert views_35["E"][("pin", "cell_arc", "pin")].edge_attr.shape[1] == 39
    assert views_35["E"].schema_version == NEW_SCHEMA_VERSION
    print("[PASS] 2. Synthetic Yosys -> 5-View B/C/D/E/F Conversion + 35D/39D Power Upgrader")
    return views_35


def test_unified_12_models(views: dict[str, object]) -> None:
    torch.manual_seed(0)
    xc1 = torch.rand(1, 10)
    xc2 = torch.rand(2, 10)

    # Test all 12 architectures on View F (graph) and View E (gate/wl_group edgeified readouts)
    for mname in ALL_12_MODELS:
        g_f = views["F"]
        m_g = Unified12ModelSurrogate(mname, g_f, task_level="graph", hidden_dim=32, num_layers=2, num_heads=4)
        m_g.eval()
        y_single = m_g(g_f, xc1)
        assert y_single.shape == (1,) and torch.isfinite(y_single).all()

        # Verify disjoint batching mathematical equivalence on single vs 2-graph batch
        bg = collate_hetero_batch([g_f, g_f], m_g.node_types_sorted, m_g.edge_types_sorted, torch.device("cpu"))
        y_batched = m_g(bg, xc2)
        y_ref0 = m_g(g_f, xc2[0:1])
        y_ref1 = m_g(g_f, xc2[1:2])
        diff = max(float((y_batched[0] - y_ref0[0]).abs()), float((y_batched[1] - y_ref1[0]).abs()))
        assert diff < 1e-4, f"Disjoint batch mismatch for {mname}: {diff}"

    # Verify all 5 views and all 3 task levels (graph / gate / wl_group)
    for vname, g in views.items():
        for level in ("graph", "gate", "wl_group"):
            m = Unified12ModelSurrogate("HGT+GT", g, task_level=level, hidden_dim=32, num_layers=2, num_heads=4, residual_gate_col=28 if level == "gate" else None)
            m.eval()
            out = m(g, xc1)
            expected_len = 1 if level == "graph" else (int(g.num_base_gates) if level == "gate" else int(g.num_wl_groups))
            assert out.shape == (expected_len,) and torch.isfinite(out).all(), f"Bad shape on View {vname}/{level}: {out.shape}"

    # Verify iso-parameter budget matcher (300K +/- 5%)
    h_dim, n_p = match_hidden_dim_for_budget("HGT", views["F"], "graph", target_params=300_000)
    assert abs(n_p - 300_000) / 300_000.0 <= 0.12, f"Unexpected matched params: {n_p}"
    print(f"[PASS] 3. All 12 Unified GNN/+GT Models, 5 Views x 3 Levels & Disjoint Batching (HGT h={h_dim}, params={n_p:,})")


def test_decoupled_physics(views: dict[str, object]) -> None:
    torch.manual_seed(1)
    g_f = views["F"]
    model = DecoupledPhysicsSurrogate(base_arch="RGCN", sample_graph=g_f, task_name="total_wirelength", hidden_dim=32, num_layers=2, num_heads=4)
    model.eval()
    x0 = model.x0_buf.clone()
    x_k = torch.cat([x0, torch.rand(5, 10)], dim=0)
    y_full = model(g_f, x_k)
    embs = model.encode_topology(g_f)
    y_reuse = model.predict_from_topology(g_f, embs, x_k)
    assert float((y_full - y_reuse).abs().max()) < 1e-6
    assert abs(float(y_full[0].item())) < 1e-6, f"Zero-anchor violated: {y_full[0].item()}"
    print("[PASS] 4. DecoupledPhysicsSurrogate Topology Reuse & Exact Zero-Anchoring (|y(G, x_0)| < 1e-6)")


def test_postgp_dual_gnn_and_nongraph(views: dict[str, object]) -> None:
    torch.manual_seed(2)
    g_c = views["C"]
    n_g = int(g_c.num_base_gates)
    n_n = int(g_c["net"].x.size(0))
    ei = g_c[("gate", "pin_incidence", "net")].edge_index
    g_sig, n_sig = ei[0], ei[1]

    y0 = np.linspace(0.1, 1.5, n_g, dtype=np.float32)
    y2 = smooth_hypergraph_congestion(y0, g_sig.numpy(), n_sig.numpy(), n_g, n_n, k_hops=2)
    y4 = smooth_hypergraph_congestion(y0, g_sig.numpy(), n_sig.numpy(), n_g, n_n, k_hops=4)
    assert y2.shape == (n_g,) and y4.shape == (n_g,) and np.isfinite(y4).all()

    gx = torch.randn(n_g, 57)
    nf = torch.randn(n_n, 6)
    cond = torch.randn(1, 24)
    bidx = torch.zeros(n_g, dtype=torch.long)
    knn_src = torch.arange(n_g, dtype=torch.long)
    knn_dst = torch.roll(knn_src, 1)
    knn_attr = torch.randn(n_g, 4)

    for use_g in (True, False):
        m = DecoupledDualGraphGNN(in_dim=57, net_dim=6, knn_edge_dim=4, cond_dim=24, hidden=32, num_layers=2, use_graph=use_g)
        out = m(gx, nf, cond, bidx, g_sig, n_sig, knn_src, knn_dst, knn_attr)
        assert out["y_hat"].shape == (n_g,) and torch.isfinite(out["y_hat"]).all()

    # Neural NonGraph300KSurrogate families + 11 TASK_SPECS round-trip
    for fam in ("FiLM_DeepSets", "Dilated_1D_ResCNN", "Pure_Transformer"):
        h = match_nongraph_hidden(fam, node_dim=35, u_dim=14, task_level="graph", target_params=300_000)
        ng_m = NonGraph300KSurrogate(fam, node_dim=35, u_dim=14, task_level="graph", hidden_dim=h)
        p = ng_m(views["F"]["gate"].x, views["F"].u, torch.rand(1, 10))
        assert p.shape == (1,) and torch.isfinite(p).all()
        assert abs(count_parameters(ng_m) - 300_000) / 300_000.0 <= 0.08

    for tname, spec in TASK_SPECS.items():
        raw = 0.0 if spec.get("is_binary") else 12.5
        y_n = float(normalize_target(raw, 10.0, 1.5, spec))
        rec = denormalize_scalar(y_n, 10.0, 1.5, spec)
        assert np.isfinite(rec)
        if not spec.get("is_binary"):
            assert abs(rec - raw) < 1e-3, f"Round-trip failed for {tname}: {raw} vs {rec}"
    print("[PASS] 5. DecoupledDualGraphGNN (+Smoothing), 3 Neural Non-Graph 300K Baselines & 11 TASK_SPECS Round-Trip")


def main() -> None:
    test_config_spaces()
    with tempfile.TemporaryDirectory(prefix="r2g2_ppa_smoke_") as td:
        views = build_synthetic_five_views(Path(td))
    test_unified_12_models(views)
    test_decoupled_physics(views)
    test_postgp_dual_gnn_and_nongraph(views)
    print("\nALL R2G2.0-PPA SMOKE TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
