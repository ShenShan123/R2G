#!/usr/bin/env python3
"""10D Core & 15D Industrial Stress ORFS config.mk Samplers, Physical Guardrails,
Normalizers, and config.mk Renderers for R2G2.0-PPA.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"
DEFAULT_10D_YAML = CONFIGS_DIR / "config_space_10d.yaml"
DEFAULT_15D_YAML = CONFIGS_DIR / "stress_space_15d.yaml"

# Discrete legal metal layer IDs in NanGate45
LEGAL_LAYER_IDS = [3, 4, 5, 6, 7, 8, 10]


def snap_legal_layer_id(val: float, lo: int, hi: int) -> int:
    cands = [lid for lid in LEGAL_LAYER_IDS if lo <= lid <= hi]
    if not cands:
        cands = LEGAL_LAYER_IDS
    return min(cands, key=lambda lid: abs(lid - val))


class ConfigSpace10D:
    """Unified 10D physical backend configuration space with 6 feasibility guardrails."""

    def __init__(self, yaml_path: str | Path = DEFAULT_10D_YAML) -> None:
        self.cfg = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        self.params: list[dict[str, Any]] = self.cfg["parameters"]
        self.param_names = [p["name"] for p in self.params]
        self.baseline_cfg0: dict[str, Any] = dict(self.cfg["default_baseline_cfg0"])
        self.rules: dict[str, Any] = dict(self.cfg["feasibility_rules"])
        self.sampling_counts: dict[str, int] = dict(self.cfg["sampling_counts_per_design"])
        self.base_seed: int = int(self.cfg["sampling_seed"])

    def inflated_utilization(self, raw_cfg: dict[str, Any]) -> float:
        util = float(raw_cfg["CORE_UTILIZATION"]) / 100.0
        pad = max(
            int(raw_cfg["CELL_PAD_IN_SITES_GLOBAL_PLACEMENT"]),
            int(raw_cfg["CELL_PAD_IN_SITES_DETAIL_PLACEMENT"]),
        )
        avg_w = float(self.rules.get("avg_cell_width_sites", 5.5))
        return util * (1.0 + 2.0 * pad / avg_w)

    def is_feasible(self, raw_cfg: dict[str, Any]) -> tuple[bool, str]:
        util = float(raw_cfg["CORE_UTILIZATION"])
        addon = float(raw_cfg["PLACE_DENSITY_LB_ADDON"])
        gp_pad = int(raw_cfg["CELL_PAD_IN_SITES_GLOBAL_PLACEMENT"])
        dp_pad = int(raw_cfg["CELL_PAD_IN_SITES_DETAIL_PLACEMENT"])

        eff_density = util / 100.0 + addon
        if eff_density > float(self.rules["max_effective_place_density"]):
            return False, f"effective_place_density={eff_density:.3f}>{self.rules['max_effective_place_density']}"
        inf_util = self.inflated_utilization(raw_cfg)
        max_inf = float(self.rules.get("max_inflated_utilization", 0.84))
        if inf_util > max_inf:
            return False, f"inflated_util={inf_util:.3f}>{max_inf}"
        if dp_pad > gp_pad + int(self.rules["max_dp_pad_exceed_gp_pad"]):
            return False, f"dp_pad({dp_pad})>gp_pad({gp_pad})+{self.rules['max_dp_pad_exceed_gp_pad']}"
        return True, "ok"

    def effective_place_density(self, raw_cfg: dict[str, Any]) -> float:
        eff = float(raw_cfg["CORE_UTILIZATION"]) / 100.0 + float(raw_cfg["PLACE_DENSITY_LB_ADDON"])
        inf_util = self.inflated_utilization(raw_cfg)
        val = max(eff, inf_util + 0.03)
        return round(min(0.92, max(0.20, val)), 4)

    def normalize(self, raw_cfg: dict[str, Any]) -> list[float]:
        """Map raw 10D parameter dict into normalized conditioning vector in [0, 1]^10."""
        vec: list[float] = []
        for p in self.params:
            val = float(raw_cfg[p["name"]])
            lo, hi = float(p["low"]), float(p["high"])
            if p["norm"] == "log_minmax":
                z = (math.log(val) - math.log(lo)) / (math.log(hi) - math.log(lo))
            else:
                z = (val - lo) / (hi - lo)
            vec.append(round(float(np.clip(z, 0.0, 1.0)), 6))
        return vec

    def denormalize(self, u: np.ndarray) -> dict[str, Any]:
        """Map unit hypercube point u in [0, 1]^10 back to typed raw ORFS parameters."""
        out: dict[str, Any] = {}
        for i, p in enumerate(self.params):
            lo, hi = float(p["low"]), float(p["high"])
            ui = float(np.clip(u[i], 0.0, 1.0))
            if p["norm"] == "log_minmax":
                val = math.exp(math.log(lo) + ui * (math.log(hi) - math.log(lo)))
            else:
                val = lo + ui * (hi - lo)
            out[p["name"]] = int(round(val)) if p["type"] == "int" else round(val, 4)
        return out

    def _design_seed(self, design_name: str) -> int:
        h = hashlib.sha256(f"{self.base_seed}|{design_name}".encode("utf-8")).digest()
        return int.from_bytes(h[:4], "little")

    def sample_for_design(self, design_name: str, n_total: int) -> list[dict[str, Any]]:
        """Generate cfg_0 (default baseline) + (n_total - 1) guardrail-verified LHS configs."""
        assert n_total >= 1
        ok0, msg0 = self.is_feasible(self.baseline_cfg0)
        if not ok0:
            raise ValueError(f"Default cfg_0 infeasible: {msg0}")
        configs: list[dict[str, Any]] = [{
            "cfg_id": "cfg_0",
            "is_baseline": True,
            "raw_params": dict(self.baseline_cfg0),
            "norm_vec": self.normalize(self.baseline_cfg0),
            "effective_place_density": self.effective_place_density(self.baseline_cfg0),
        }]
        if n_total == 1:
            return configs

        rng = np.random.default_rng(self._design_seed(design_name))
        need = n_total - 1
        dim = len(self.params)
        accepted: list[dict[str, Any]] = []

        for _ in range(20):
            batch_n = max(need * 4, 16)
            u = np.zeros((batch_n, dim), dtype=np.float64)
            for d in range(dim):
                perm = rng.permutation(batch_n)
                u[:, d] = (perm + rng.uniform(0.0, 1.0, size=batch_n)) / batch_n
            for row in u:
                cand = self.denormalize(row)
                ok, _ = self.is_feasible(cand)
                if not ok:
                    continue
                if cand == self.baseline_cfg0 or any(cand == a for a in accepted):
                    continue
                accepted.append(cand)
                if len(accepted) == need:
                    break
            if len(accepted) == need:
                break

        if len(accepted) < need:
            raise RuntimeError(f"{design_name}: only sampled {len(accepted)}/{need} feasible configs")

        for k, raw in enumerate(accepted, start=1):
            configs.append({
                "cfg_id": f"cfg_{k}",
                "is_baseline": False,
                "raw_params": raw,
                "norm_vec": self.normalize(raw),
                "effective_place_density": self.effective_place_density(raw),
            })
        return configs

    def render_config_mk(
        self,
        design_name: str,
        top_module: str,
        platform_dir: str,
        sdc_path: str,
        raw_params: dict[str, Any],
        synth_area_um2: float | None = None,
        num_iopins: int = 0,
    ) -> str:
        """Render an ORFS config.mk injecting post-synthesis netlists with PDN/IO lower-bound guards."""
        eff_pd = self.effective_place_density(raw_params)
        util = float(raw_params["CORE_UTILIZATION"])
        ar = float(raw_params["CORE_ASPECT_RATIO"])
        margin = 2.0

        use_explicit_die = False
        die_w = die_h = core_w = core_h = 0.0
        if synth_area_um2 is not None and synth_area_um2 > 0:
            min_side = float(self.rules.get("min_core_side_um", 38.0))
            perim_per_io = float(self.rules.get("min_perim_per_iopin_um", 0.70))
            ar_max = max(ar, 1.0 / ar)
            min_area_pdn = (min_side ** 2) * ar_max
            min_perim = max(0.0, float(num_iopins) * perim_per_io)
            min_area_io = (min_perim / (2.0 * (math.sqrt(ar) + 1.0 / math.sqrt(ar)))) ** 2 if min_perim > 0 else 0.0
            min_req_area = max(min_area_pdn, min_area_io)
            nominal_area = synth_area_um2 / (util / 100.0)
            if nominal_area < min_req_area:
                use_explicit_die = True
                scale_factor = 1.0 + max(0.0, (70.0 - util) / 50.0) * 0.45
                target_area = min_req_area * scale_factor
                core_w = max(min_side, math.sqrt(target_area / ar))
                core_h = max(min_side, core_w * ar)
                if 2.0 * (core_w + core_h) < min_perim:
                    boost = (min_perim / (2.0 * (core_w + core_h))) * 1.02
                    core_w *= boost
                    core_h *= boost
                die_w = round(core_w + 2.0 * margin, 2)
                die_h = round(core_h + 2.0 * margin, 2)
                core_w = round(core_w, 2)
                core_h = round(core_h, 2)

        lines = [
            f"export DESIGN_NICKNAME = {design_name}",
            f"export DESIGN_NAME     = {top_module}",
            "export PLATFORM        = nangate45",
            f"export PLATFORM_DIR    = {platform_dir}",
            f"export SDC_FILE        = {sdc_path}",
            "",
            "# === 10D Physical Backend Parameters ===",
        ]
        if use_explicit_die:
            lines.extend([
                f"# Physical floorplan lower-bound guard (PDN/IO): nominal_util={int(util)}%, ar={ar:.4f}",
                f"export DIE_AREA                            = 0 0 {die_w:.2f} {die_h:.2f}",
                f"export CORE_AREA                           = {margin:.2f} {margin:.2f} {margin + core_w:.2f} {margin + core_h:.2f}",
            ])
        else:
            lines.extend([
                f"export CORE_UTILIZATION                    = {int(util)}",
                f"export CORE_ASPECT_RATIO                   = {ar:.4f}",
                f"export CORE_MARGIN                         = {int(margin)}",
            ])

        lines.extend([
            f"export PLACE_DENSITY_LB_ADDON              = {float(raw_params['PLACE_DENSITY_LB_ADDON']):.4f}",
            f"export PLACE_DENSITY                       = {eff_pd:.4f}",
            f"export CELL_PAD_IN_SITES_GLOBAL_PLACEMENT  = {int(raw_params['CELL_PAD_IN_SITES_GLOBAL_PLACEMENT'])}",
            f"export CELL_PAD_IN_SITES_DETAIL_PLACEMENT  = {int(raw_params['CELL_PAD_IN_SITES_DETAIL_PLACEMENT'])}",
            f"export TNS_END_PERCENT                     = {int(raw_params['TNS_END_PERCENT'])}",
            f"export CTS_CLUSTER_SIZE                    = {int(raw_params['CTS_CLUSTER_SIZE'])}",
            f"export CTS_CLUSTER_DIAMETER                = {int(raw_params['CTS_CLUSTER_DIAMETER'])}",
            f"export ROUTING_LAYER_ADJUSTMENT            = {float(raw_params['ROUTING_LAYER_ADJUSTMENT']):.4f}",
            "",
            "export SKIP_ANTENNA_REPAIR_POST_DRT        = 0",
        ])
        return "\n".join(lines) + "\n"


class IndustrialConfigSpace15D:
    """15D Industrial Stress Parameter Space Normalizer & Stress Clock Calculator."""

    def __init__(self, yaml_path: str | Path = DEFAULT_15D_YAML) -> None:
        self.cfg = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        self.params: list[dict[str, Any]] = self.cfg["parameters_15d"]
        self.param_names: list[str] = [p["name"] for p in self.params]
        self.layer_profiles: dict[int, dict[str, str]] = {
            int(k): v for k, v in self.cfg["layer_stack_profiles"].items()
        }
        self.timing_by_scale: dict[str, dict[str, Any]] = dict(self.cfg["adaptive_timing_stress"]["by_scale"])
        self.io_delay_ratio: float = float(self.cfg["adaptive_timing_stress"]["io_delay_ratio"])

    def compute_t_stress(self, t_synth_ns: float, scale_tier: str) -> float:
        tp = self.timing_by_scale.get(scale_tier, self.timing_by_scale["R2_10k_100k"])
        return round(max(float(tp["min_period_ns"]), float(tp["synth_multiplier"]) * float(t_synth_ns)), 4)

    def normalize(self, raw_cfg: dict[str, Any]) -> list[float]:
        vec: list[float] = []
        for p in self.params:
            val = float(raw_cfg[p["name"]])
            lo, hi = float(p["low"]), float(p["high"])
            if hi <= lo:
                z = 0.0
            elif p["norm"] == "log_minmax":
                z = (math.log(max(val, 1e-9)) - math.log(lo)) / (math.log(hi) - math.log(lo))
            else:
                z = (val - lo) / (hi - lo)
            vec.append(round(float(np.clip(z, 0.0, 1.0)), 6))
        return vec

    def denormalize(self, u: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for i, p in enumerate(self.params):
            lo, hi = float(p["low"]), float(p["high"])
            ui = float(np.clip(u[i], 0.0, 1.0))
            if p["norm"] == "log_minmax" and lo > 0:
                val = math.exp(math.log(lo) + ui * (math.log(hi) - math.log(lo)))
            else:
                val = lo + ui * (hi - lo)
            if p["name"] == "MAX_ROUTING_LAYER_ID":
                out[p["name"]] = snap_legal_layer_id(val, int(lo), int(hi))
            elif p["type"] == "int":
                out[p["name"]] = int(round(val))
            else:
                out[p["name"]] = round(val, 4)
        return out
