#!/usr/bin/env python3
"""Verify extracted R2G2.0-PPA-Core and/or R2G2.0-PPA-Stress dataset trees."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))

from audit_dataset import audit_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify extracted R2G2.0-PPA dataset structure and PyG tensors.")
    ap.add_argument("--dataset-root", type=Path, required=True, help="Path to R2G2.0-PPA-Core or R2G2.0-PPA-Stress")
    ap.add_argument("--max-designs", type=int, default=20, help="Number of designs to spot-check (0 = all)")
    args = ap.parse_args()

    root = args.dataset_root.expanduser().resolve()
    assert (root / "synth_graphs").is_dir(), f"Missing synth_graphs/ in {root}"
    assert (root / "labels").is_dir(), f"Missing labels/ in {root}"
    assert (root / "manifests").is_dir(), f"Missing manifests/ in {root}"

    report = audit_dataset(root, max_designs=args.max_designs)
    print(json.dumps(report, indent=2))
    if report["error_count"] > 0:
        raise SystemExit(1)
    print(f"VERIFICATION PASSED: {report['designs_ok']}/{report['designs_checked']} designs valid.")


if __name__ == "__main__":
    main()
