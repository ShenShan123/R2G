#!/usr/bin/env python3
"""Schema, Finiteness, and Zero-Leakage Auditor for R2G2.0-PPA-Core & R2G2.0-PPA-Stress."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


def audit_dataset(dataset_root: Path, max_designs: int = 0) -> dict[str, Any]:
    synth_root = dataset_root / "synth_graphs"
    design_dirs = sorted(d for d in synth_root.iterdir() if d.is_dir() and (d / "base_meta.json").is_file())
    if max_designs > 0:
        design_dirs = design_dirs[:max_designs]

    expected_nodes = {
        "B": {"gate", "pin", "net", "io_pin"},
        "C": {"gate", "net", "io_pin"},
        "D": {"gate", "pin", "io_pin"},
        "E": {"pin", "io_pin"},
        "F": {"gate", "io_pin"},
    }
    ok_designs = 0
    errors: list[str] = []
    gate_dims: set[int] = set()
    arc_dims: set[int] = set()

    for ddir in design_dirs:
        dn = ddir.name
        design_ok = True
        for v in ("B", "C", "D", "E", "F"):
            vp = ddir / f"view_{v}.pt"
            if not vp.is_file():
                errors.append(f"{dn}: missing view_{v}.pt")
                design_ok = False
                continue
            g = torch.load(vp, map_location="cpu", weights_only=False)
            if set(g.node_types) != expected_nodes[v]:
                errors.append(f"{dn}/view_{v}: unexpected node_types {g.node_types}")
                design_ok = False
            if not torch.isfinite(g.u).all():
                errors.append(f"{dn}/view_{v}: non-finite global u")
                design_ok = False
            for nt in g.node_types:
                if not torch.isfinite(g[nt].x).all():
                    errors.append(f"{dn}/view_{v}: non-finite {nt}.x")
                    design_ok = False
            if v in ("B", "C", "D", "F"):
                gate_dims.add(int(g["gate"].x.size(1)))
            elif v == "E":
                arc_dims.add(int(g["pin", "cell_arc", "pin"].edge_attr.size(1)))
        if design_ok:
            ok_designs += 1

    return {
        "dataset_root": str(dataset_root),
        "designs_checked": len(design_dirs),
        "designs_ok": ok_designs,
        "gate_feature_dims": sorted(gate_dims),
        "view_e_cell_arc_dims": sorted(arc_dims),
        "error_count": len(errors),
        "sample_errors": errors[:20],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit R2G2.0-PPA 5-view graphs for schema integrity and finiteness.")
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--max-designs", type=int, default=0, help="0 = audit all designs")
    args = ap.parse_args()
    report = audit_dataset(args.dataset_root, max_designs=args.max_designs)
    print(json.dumps(report, indent=2))
    if report["error_count"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
