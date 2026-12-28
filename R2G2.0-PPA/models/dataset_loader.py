#!/usr/bin/env python3
"""Unified PyG Multi-View Dataset Loader & Cross-Scale Target Normalization for R2G2.0-PPA.

Supports both editions seamlessly:
  - Edition 1 (R2G2.0-PPA-Core)  : 10D conditioning vector, 11 tasks, train/val/test/ood_holdout
  - Edition 2 (R2G2.0-PPA-Stress): 15D conditioning vector (first 10D aligned with Core), 88 industrial designs
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import HeteroData

TASK_SPECS: dict[str, dict[str, Any]] = {
    # 3 Gate-Level Tasks
    "cell_power": {"level": "gate", "key": "cell_power_uw", "mask": "cell_power_valid", "norm": "log1p", "eps": 0.0},
    "cell_area": {"level": "gate", "key": "cell_area_um2", "mask": "cell_area_valid", "norm": "log1p", "eps": 0.0},
    "congestion": {"level": "gate", "key": "congestion", "mask": "congestion_valid", "norm": "sqrt", "eps": 0.0},
    # 1 Signal-Group / Net-Level Task
    "net_routed_wl": {"level": "wl_group", "key": "net_routed_wl_um", "mask": "net_routed_wl_task_mask", "norm": "log1p", "eps": 0.0},
    # 7 Graph-Level Tasks
    "total_power": {"level": "graph", "key": "total_power_mw", "norm": "log_ratio", "eps": 1e-4},
    "total_area": {"level": "graph", "key": "core_area_um2", "norm": "log_ratio", "eps": 1.0},
    "total_wirelength": {"level": "graph", "key": "total_wirelength_um", "norm": "log_ratio", "eps": 1.0},
    "gcell_percentage": {"level": "graph", "key": "gcell_percentage", "norm": "pct_01", "eps": 0.0},
    "wns": {"level": "graph", "key": "wns_ns", "norm": "div_tbase", "eps": 0.0},
    "tns": {"level": "graph", "key": "tns_ns", "norm": "signed_log_tbase", "eps": 0.0},
    "drc": {"level": "graph", "key": "drc_infeasible", "norm": "binary", "eps": 0.0, "is_binary": True},
}

PHYSICAL_FAIL_STATUSES = {
    "FAILED_FLOORPLAN",
    "FAILED_PLACE",
    "FAILED_DPL",
    "FAILED_CTS",
    "FAILED_GRT",
    "FAILED_DRT",
    "FAILED_STA_RCX",
}

SPLIT_ALIASES = {
    "train": {"train", "stage2_train"},
    "val": {"val", "stage2_val"},
    "test": {"test", "stage2_test"},
    "ood_holdout": {"ood_holdout", "holdout"},
}


def _expand_splits(allowed_splits: tuple[str, ...] | set[str]) -> set[str]:
    out: set[str] = set()
    for s in allowed_splits:
        out.add(s)
        if s in SPLIT_ALIASES:
            out.update(SPLIT_ALIASES[s])
    return out


def normalize_target(val: np.ndarray | float, y0: np.ndarray | float, t_base: float, spec: dict[str, Any]) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float32)
    b0 = np.asarray(y0, dtype=np.float32)
    mode = spec["norm"]
    eps = float(spec.get("eps", 0.0))
    if mode == "log_ratio":
        return np.log((np.maximum(arr, 0.0) + eps) / (np.maximum(b0, 0.0) + eps)).astype(np.float32)
    if mode == "div_tbase":
        return (arr / max(t_base, 1e-4)).astype(np.float32)
    if mode == "signed_log_tbase":
        scaled = arr / max(t_base, 1e-4)
        return (np.sign(scaled) * np.log1p(np.abs(scaled))).astype(np.float32)
    if mode == "pct_01":
        return np.clip(arr / 100.0, 0.0, 1.0).astype(np.float32)
    if mode == "sqrt":
        return np.sqrt(np.maximum(arr, 0.0)).astype(np.float32)
    if mode == "log1p":
        return np.log1p(np.maximum(arr, 0.0)).astype(np.float32)
    if mode == "binary":
        return (arr > 0.5).astype(np.float32)
    raise ValueError(f"Unknown normalization mode: {mode}")


def denormalize_scalar(pred: float, y0: float, t_base: float, spec: dict[str, Any]) -> float:
    mode = spec["norm"]
    eps = float(spec.get("eps", 0.0))
    if mode == "log_ratio":
        return float(max(0.0, math.exp(float(np.clip(pred, -5.0, 5.0))) * (max(y0, 0.0) + eps) - eps))
    if mode == "div_tbase":
        return float(pred * max(t_base, 1e-4))
    if mode == "signed_log_tbase":
        s = 1.0 if pred >= 0 else -1.0
        return float(s * math.expm1(abs(pred)) * max(t_base, 1e-4))
    if mode == "pct_01":
        return float(np.clip(pred, 0.0, 1.0) * 100.0)
    if mode == "sqrt":
        return float(max(0.0, pred) ** 2)
    if mode == "log1p":
        return float(max(0.0, math.expm1(max(0.0, pred))))
    if mode == "binary":
        z = float(np.clip(pred, -20.0, 20.0))
        return float(1.0 / (1.0 + math.exp(-z)))
    raise ValueError(f"Unknown normalization mode: {mode}")


class R2GPPAViewDataset:
    """Load post-synthesis 5-view PyG graphs and normalized multi-task labels with zero-leakage split enforcement."""

    def __init__(
        self,
        dataset_root: str | Path,
        view: str = "F",
        allowed_splits: tuple[str, ...] | set[str] = ("train", "val", "test"),
        enforce_holdout_guard: bool = True,
        cond_dim: int = 10,
    ) -> None:
        self.root = Path(dataset_root)
        self.view = view.upper()
        self.cond_dim = int(cond_dim)
        assert self.view in ("B", "C", "D", "E", "F")
        allowed_set = _expand_splits(allowed_splits) if allowed_splits else set()

        # Detect Core vs Stress edition automatically
        is_stress = (self.root / "labels" / "graph_labels_industrial.jsonl").is_file()
        self.edition = "stress" if is_stress else "core"

        holdout_designs: set[str] = set()
        if enforce_holdout_guard and "ood_holdout" not in allowed_set:
            for cand in (
                self.root / "manifests" / "split_manifest_core.json",
                self.root / "manifests" / "split_manifest_stress.json",
                self.root / "manifests" / "split_manifest_4way.json",
            ):
                if cand.is_file():
                    sp = json.loads(cand.read_text(encoding="utf-8"))
                    holdout_designs = set(sp.get("ood_holdout", sp.get("holdout", [])))
                    break

        gl_path = (
            self.root / "labels" / "graph_labels_industrial.jsonl"
            if is_stress
            else self.root / "labels" / "graph_labels.jsonl"
        )
        rows = [json.loads(ln) for ln in gl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        by_design: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            if allowed_set and r.get("split") not in allowed_set:
                continue
            dname = str(r["design_name"])
            if enforce_holdout_guard and dname in holdout_designs:
                raise AssertionError(f"Zero-leakage guard triggered: holdout design '{dname}' in training/eval split.")
            by_design.setdefault(dname, []).append(r)

        self.graphs: dict[str, HeteroData] = {}
        self.baselines: dict[str, dict[str, Any]] = {}
        self.samples: list[dict[str, Any]] = []
        self.feasibility_samples: list[dict[str, Any]] = []

        for dname, rlist in sorted(by_design.items()):
            vp = self.root / "synth_graphs" / dname / f"view_{self.view}.pt"
            if not vp.is_file():
                continue
            self.graphs[dname] = torch.load(vp, map_location="cpu", weights_only=False)

            b_row = next((x for x in rlist if x.get("is_baseline") or x.get("is_initial_anchor") or x.get("cfg_id") == "cfg_0"), rlist[0])
            b_flat = dict(b_row)
            if isinstance(b_row.get("graph_labels"), dict):
                b_flat.update(b_row["graph_labels"])
            b_npz_p = self.root / "labels" / "local" / dname / f"{b_row['cfg_id']}.npz"
            b_npz = dict(np.load(b_npz_p)) if b_npz_p.is_file() else {}
            t_base_anchor = float(b_flat.get("t_base_ns") or b_flat.get("t_stress_ns") or 1.0)
            self.baselines[dname] = {"graph": b_flat, "local": b_npz, "t_base_ns": t_base_anchor}

            for r in sorted(rlist, key=lambda x: x["cfg_id"]):
                cid = str(r["cfg_id"])
                if "norm_vec_15d" in r:
                    nv = [float(v) for v in r["norm_vec_15d"]][: self.cond_dim]
                else:
                    nv = [float(r[f"x{i}_norm"]) for i in range(1, min(11, self.cond_dim + 1))]
                x_cond = np.array(nv, dtype=np.float32)
                row_ext = dict(r)
                if isinstance(r.get("graph_labels"), dict):
                    row_ext.update(r["graph_labels"])
                t_b = float(row_ext.get("t_base_ns") or row_ext.get("t_stress_ns") or t_base_anchor)
                npz_p = self.root / "labels" / "local" / dname / f"{cid}.npz"
                row_ext["drc_infeasible"] = 1.0 if float(row_ext.get("drc", 0.0)) > 0.0 else 0.0
                rec = {
                    "design_name": dname,
                    "cfg_id": cid,
                    "split": r.get("split"),
                    "cell_range": str(r.get("cell_range") or r.get("scale_tier") or ""),
                    "t_base_ns": t_b,
                    "x_cond": x_cond,
                    "graph_row": row_ext,
                    "npz_path": npz_p,
                }
                self.samples.append(rec)
                self.feasibility_samples.append(rec)

        # Include genuine physical PnR failure runs for DRC feasibility classification
        reg_path = (
            self.root / "manifests" / "run_registry_industrial.jsonl"
            if is_stress
            else self.root / "manifests" / "run_registry.jsonl"
        )
        if reg_path.is_file():
            seen_ok = {(s["design_name"], s["cfg_id"]) for s in self.feasibility_samples}
            for line in reg_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rr = json.loads(line)
                if rr.get("status") not in PHYSICAL_FAIL_STATUSES:
                    continue
                if allowed_set and rr.get("split") not in allowed_set:
                    continue
                dn = str(rr["design_name"])
                if enforce_holdout_guard and dn in holdout_designs:
                    continue
                if (dn, rr["cfg_id"]) in seen_ok:
                    continue
                if dn not in self.graphs:
                    vp = self.root / "synth_graphs" / dn / f"view_{self.view}.pt"
                    if not vp.is_file():
                        continue
                    self.graphs[dn] = torch.load(vp, map_location="cpu", weights_only=False)
                nv = rr.get("norm_vec") or rr.get("norm_vec_15d")
                if not nv or len(nv) < self.cond_dim:
                    continue
                self.feasibility_samples.append({
                    "design_name": dn,
                    "cfg_id": str(rr["cfg_id"]),
                    "split": rr.get("split"),
                    "cell_range": str(rr.get("cell_range") or rr.get("scale_tier") or ""),
                    "t_base_ns": float(rr.get("t_base_ns") or rr.get("t_stress_ns") or 1.0),
                    "x_cond": np.array([float(v) for v in nv[: self.cond_dim]], dtype=np.float32),
                    "graph_row": {"drc_infeasible": 1.0, "drc": 1.0, "status": rr.get("status")},
                    "npz_path": self.root / "labels" / "local" / dn / f"{rr['cfg_id']}.npz",
                })
                seen_ok.add((dn, str(rr["cfg_id"])))

    def get_sample_list(self, task_name: str) -> list[dict[str, Any]]:
        if TASK_SPECS[task_name].get("is_binary"):
            return self.feasibility_samples
        return self.samples

    def __len__(self) -> int:
        return len(self.samples)

    def get_sample(self, idx: int, task_name: str) -> dict[str, Any]:
        spec = TASK_SPECS[task_name]
        s = self.get_sample_list(task_name)[idx]
        dname = s["design_name"]
        t_base = s["t_base_ns"]

        if spec.get("is_binary"):
            raw_y = float(s["graph_row"].get("drc_infeasible", 0.0))
            return {
                "design_name": dname,
                "cfg_id": s["cfg_id"],
                "graph": self.graphs[dname],
                "x_cond": torch.from_numpy(s["x_cond"]).unsqueeze(0),
                "y": torch.tensor([1.0 if raw_y > 0.5 else 0.0], dtype=torch.float32),
                "mask": torch.tensor([True], dtype=torch.bool),
                "y0": 0.0,
                "t_base_ns": t_base,
                "raw_y": raw_y,
            }

        base_info = self.baselines[dname]
        if spec["level"] == "graph":
            raw_y = float(s["graph_row"][spec["key"]])
            y0 = float(base_info["graph"][spec["key"]])
            valid = math.isfinite(raw_y) and math.isfinite(y0)
            y_norm = float(normalize_target(raw_y, y0, t_base, spec)) if valid else 0.0
            return {
                "design_name": dname,
                "cfg_id": s["cfg_id"],
                "graph": self.graphs[dname],
                "x_cond": torch.from_numpy(s["x_cond"]).unsqueeze(0),
                "y": torch.tensor([y_norm], dtype=torch.float32),
                "mask": torch.tensor([valid], dtype=torch.bool),
                "y0": y0,
                "t_base_ns": t_base,
                "raw_y": raw_y,
            }

        loc = np.load(s["npz_path"])
        b_loc = base_info["local"]
        raw_arr = loc[spec["key"]].astype(np.float32)
        msk_arr = loc[spec["mask"]].astype(bool)
        if spec["key"] in b_loc and spec["mask"] in b_loc:
            b_arr = b_loc[spec["key"]].astype(np.float32)
            b_msk = b_loc[spec["mask"]].astype(bool)
            med0 = float(np.nanmedian(b_arr[b_msk])) if b_msk.any() else 1.0
            y0_arr = np.where(b_msk & np.isfinite(b_arr), b_arr, med0)
        else:
            y0_arr = np.ones_like(raw_arr)
        y_norm_arr = np.where(msk_arr, normalize_target(np.nan_to_num(raw_arr, nan=0.0), y0_arr, t_base, spec), 0.0)
        return {
            "design_name": dname,
            "cfg_id": s["cfg_id"],
            "graph": self.graphs[dname],
            "x_cond": torch.from_numpy(s["x_cond"]).unsqueeze(0),
            "y": torch.from_numpy(y_norm_arr.astype(np.float32)),
            "mask": torch.from_numpy(msk_arr),
            "y0": y0_arr,
            "t_base_ns": t_base,
            "raw_y": raw_arr,
        }
