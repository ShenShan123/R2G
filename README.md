# R2G2.0-PPA: Multi-View Circuit Graph Datasets & 11-Task PPA Prediction Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Dataset_Release-r2g2.0--ppa--v1-green.svg)](https://github.com/ShenShan123/R2G/releases/tag/r2g2.0-ppa-v1)
[![HF Datasets](https://img.shields.io/badge/HuggingFace-R2G__datasets-yellow.svg)](https://huggingface.co/datasets/stomlvforever/R2G_datasets)
[![HF Models](https://img.shields.io/badge/HuggingFace-R2G__models-blue.svg)](https://huggingface.co/stomlvforever/R2G_models)
[![Project Page](https://img.shields.io/badge/MemLab-Project_Page-0b5fff.svg)](https://memlab.njust.edu.cn/project-r2g.html)
[![CVPR 2026](https://img.shields.io/badge/CVPR_2026-IEEE_Xplore-00629b.svg)](https://ieeexplore.ieee.org/document/11787046/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-5_Views_(B--F)-orange.svg)](R2G2.0-PPA/data_pipeline/README.md)

**R2G2.0-PPA** extends our CVPR 2026 multi-view circuit graph representation framework into a full-scale, configuration-conditioned **Post-Synthesis Power, Performance, Area (PPA), Congestion, and Physical Feasibility** benchmark built on OpenROAD / NanGate45.

This release provides:
1. **Two Distinct Multi-View Circuit Graph Datasets** (distributed via GitHub Releases with SHA256 verification):
   - **Edition 1 — `R2G2.0-PPA-Core` (Prediction Training & Evaluation Benchmark)**: **1,618** unique synthesized RTL circuits across **5 lossless PyG graph views (Views B, C, D, E, F)** (**8,090** post-synthesis graphs with 35D gate / 39D View E zero-wireload timing & power priors), **8,726** OpenROAD physical implementation runs (`7,807` completed signoff runs + `919` genuine physical PnR failure runs) across a guarded **10D `config.mk` space**, zero-leakage 4-way splits (`train / val / test / ood_holdout`), plus an optional non-invasive **Post-GP (`3_3_place_gp`) 22D+4D+kNN Feature Pack** (`1,536` designs / `7,678` runs) for stage-shifted gate congestion modeling.
   - **Edition 2 — `R2G2.0-PPA-Stress` (Industrial Pure-Violation & Million-Gate SoC Benchmark v2.2)**: **88** large industrial circuits (`>= 10K` gates up to **`1.28M` gates + 380 Hard SRAM Macros**, including `bp_quad` and `mempool_group`), **440** 5-view graphs, and **850** pure-violation configurations (`445` completed runs with active DRC/timing violations + `405` physical hard fails; `0%` clean runs) across a **15D stress configuration space** with fine-grained gate-level DRC and endpoint slack labels.
2. **End-to-End Lossless Five-View Graph Conversion & Feature Pipeline**: Standalone pure-Python/TCL scripts converting Yosys synthesized netlists, Liberty `.lib`, LEF, and zero-wireload OpenSTA reports into Views **B / C / D / E / F**, 10D post-synthesis power features, 11-task post-route labels, and Post-GP physical feature packs.
3. **Unified 11-Task Predictor Suite**: Equal-parameter (**300K ± 5%**) multi-view implementations of **12 GNN & Graph Transformer (`+GT`) architectures**, a **Decoupled Physics-Informed Multi-View GNN**, a **Dual-Graph Pure GNN** for Post-Synth / Post-GP congestion prediction (`L0_Raw / L1_2Hop / L2_4Hop`), and **4 cross-paradigm non-graph baselines** (`Strong_GBDT`, `FiLM_DeepSets`, `Dilated_1D_ResCNN`, `Pure_Transformer`).

> **Note on Reproducibility & Release Scope**: This repository provides clean source code, lossless 5-view graph conversion pipelines, configuration definitions, and sanitized split/release manifests. Experimental training logs and unpublished manuscript metric tables are intentionally excluded from this release. Pretrained model checkpoints are hosted separately on Hugging Face ([`stomlvforever/R2G_models`](https://huggingface.co/stomlvforever/R2G_models)), and dataset archives are available on both GitHub Releases and Hugging Face ([`stomlvforever/R2G_datasets`](https://huggingface.co/datasets/stomlvforever/R2G_datasets)).

---

## Navigation

| Component | Entry Point | Summary |
| :--- | :--- | :--- |
| **Main Package Overview** | [R2G2.0-PPA/README.md](R2G2.0-PPA/README.md) | Repository layout, quick start, and architecture overview |
| **Dual-Edition Datasets & Feature Dictionary** | [R2G2.0-PPA/datasets/README.md](R2G2.0-PPA/datasets/README.md) | Core vs. Stress schemas, 35D/39D/22D features, 11 labels, downloads, third-party RTL licenses |
| **5-View Conversion & EDA Pipeline** | [R2G2.0-PPA/data_pipeline/README.md](R2G2.0-PPA/data_pipeline/README.md) | Yosys/OpenSTA/OpenROAD extraction, lossless `B -> C/D/E/F` scripts, 10D/15D config guardrails |
| **11-Task Models & Training Scripts** | [R2G2.0-PPA/models/README.md](R2G2.0-PPA/models/README.md) | 12 GNN/+GT predictors, Decoupled Physics GNN, Dual-Graph Congestion GNN, 4 non-graph baselines |
| **Configuration & Schema Specs** | [R2G2.0-PPA/configs/](R2G2.0-PPA/configs/) | `config_space_10d.yaml`, `stress_space_15d.yaml`, `tasks_and_views.yaml`, `encode_map.csv` |
| **Hugging Face Datasets Mirror** | [stomlvforever/R2G_datasets](https://huggingface.co/datasets/stomlvforever/R2G_datasets) | Full `R2G2.0-PPA-Core` (+ Post-GP) and `R2G2.0-PPA-Stress` archives with SHA256 verification |
| **Hugging Face Pretrained Models** | [stomlvforever/R2G_models](https://huggingface.co/stomlvforever/R2G_models) | Standalone model code & pretrained PyTorch/PyG checkpoints (`.pt`) with inference loader |
| **MemLab Project Page** | [memlab.njust.edu.cn/project-r2g](https://memlab.njust.edu.cn/project-r2g.html) | Bilingual project overview, publication record & direct laboratory dataset mirror |

---

## Two-Edition Dataset Summary

| Dimension | Edition 1: `R2G2.0-PPA-Core` | Edition 2: `R2G2.0-PPA-Stress` (v2.2) |
| :--- | :--- | :--- |
| **Primary Purpose** | Large-scale multi-view PPA predictor training & controlled benchmarking | Industrial-scale high-violation, physical-failure & million-gate stress benchmarking |
| **Unique Designs (5 Views Each)** | **1,618** circuits (`8,090` `.pt` graphs) | **88** circuits `>= 10K` gates (`440` `.pt` graphs) |
| **Circuit Scale Span** | `50` to `142K+` gates (`50` – `10K` R1, `10K` – `100K` R2, `100K+` R3) | `10K` to **`1.28M` gates + `380` Hard SRAM Macros** (`5.32M` total gates) |
| **Physical PnR Runs** | **8,726** (`7,807` OK + `919` physical fails) | **850** (`445` OK violated + `405` hard fails; **0% clean**) |
| **Conditioning Space** | **10D** ORFS `config.mk` + 6 physical guardrails | **15D** stress space (first 10D aligned with Core + 5 DRC/routing/timing knobs) |
| **Post-Synth Node/Edge Schema** | `gate`: **35D**, `pin`: 12D, `net`: 12D, `io_pin`: 7D, View E `cell_arc`: **39D**, View F `net_conn`: **42D**, `u`: 14D | Identical 5-view schema (`r2g2_ppa_postsynth_5views_v2_power10d`) |
| **Optional Post-GP Pack** | **1,536** designs / **7,678** `.npz` (`3_3_place_gp`: 22D gate + 4D net + spatial k-NN $k=8$) | — |
| **Zero-Leakage 4-Way Split** | `train` 1,117 / `val` 244 / `test` 245 / `ood_holdout` 30 (repo & family isolated) | `train` 39 / `val` 13 / `test` 17 / `ood_holdout` 19 (repo & family isolated) |
| **Compressed Release Size** | `2.87 GB` Core (+ `3.79 GB` optional Post-GP pack) | `1.81 GB` (synthesized graphs, labels & manifests; no redundant third-party RTL copies) |

---

## 11 Supervised PPA & Physical Signoff Tasks

All post-route timing and power labels are extracted under a **strict iso-frequency signoff protocol** (`T_base` for Core, `T_stress` for Stress) after OpenRCX parasitic extraction (`6_postroute.spef`), preventing clock-frequency leakage while isolating genuine physical implementation trade-offs.

| # | Task Name | Granularity | Raw Label & Unit | Normalization | Primary Metrics |
| :-: | :--- | :---: | :--- | :--- | :--- |
| 1 | `total_wirelength` | Graph | `total_wirelength_um` (`um`) | `log((y + 1) / (y0 + 1))` | $R^2$, MAE, within-design Kendall $\tau$ |
| 2 | `total_area` | Graph | `core_area_um2` (`um^2`) | `log((y + 1) / (y0 + 1))` | $R^2$, MAE, within-design Kendall $\tau$ |
| 3 | `total_power` | Graph | `total_power_mw` (`mW`) | `log((y + 1e-4) / (y0 + 1e-4))` | $R^2$, MAE, within-design Kendall $\tau$ |
| 4 | `wns` | Graph | `wns_ns` (`ns`, signed) | `y / T_base` | $R^2$, MAE, within-design Kendall $\tau$ |
| 5 | `tns` | Graph | `tns_ns` (`ns`, $\le 0$) | `sign(y/T_base) * log1p(\|y/T_base\|)` | $R^2$, MAE, within-design Kendall $\tau$ |
| 6 | `gcell_percentage` | Graph | `gcell_percentage` (`%`, 2.1 um grid) | `y / 100.0` | $R^2$, MAE, within-design Kendall $\tau$ |
| 7 | `drc` | Graph (Binary) | `drc_infeasible` (`{0, 1}`) | Binary logit (OK `DRC==0` vs. `DRC>0` / physical fail) | AUROC, AP, F1 |
| 8 | `cell_power` | Gate | `cell_power_uw` (`uW`) | `log1p(y)` (residual anchored on `gate.x[:, 28]`) | $R^2$, MAE |
| 9 | `cell_area` | Gate | `cell_area_um2` (`um^2`) | `log1p(y)` | $R^2$, MAE |
| 10 | `congestion` | Gate | `congestion` (max-layer `u(b)`, 2.1 um) | `sqrt(y)` (or `L0_Raw / L1_2Hop / L2_4Hop` in Dual-Graph GNN) | $R^2$, chip Pearson $r$, Top-15% AUROC |
| 11 | `net_routed_wl` | WL-Group | `net_routed_wl_um` (`um`) | `log1p(y)` (fixed non-inverting buffer groups) | $R^2$, MAE |

---

## Quick Start

### 1. Install Dependencies & Run Pure-CPU Verification

```bash
git clone https://github.com/ShenShan123/R2G.git
cd R2G
pip install -r requirements.txt

# End-to-end pure-CPU smoke test (5-view converter, 35D/39D upgrader, all 12 GNN/+GT,
# Decoupled Physics GNN, Dual-Graph Congestion GNN, and Non-Graph 300K baselines)
python R2G2.0-PPA/tests/test_smoke_5views_and_models.py
```

### 2. Download & Verify Datasets

Requires `zstd` and `tar` for automatic extraction (`--extract`):

```bash
# Download & extract Edition 1 (Core, 2.87 GB)
python R2G2.0-PPA/datasets/download_dataset.py --edition core --extract --output-dir ./data

# Optionally include the Post-GP (3_3_place_gp) 22D+4D+kNN Feature Pack (+3.79 GB)
python R2G2.0-PPA/datasets/download_dataset.py --edition core --include-postgp --extract --output-dir ./data

# Download & extract Edition 2 (Industrial Stress v2.2, 1.81 GB)
python R2G2.0-PPA/datasets/download_dataset.py --edition stress --extract --output-dir ./data

# Verify extracted graphs and manifests
python R2G2.0-PPA/datasets/verify_dataset.py --dataset-root ./data/R2G2.0-PPA-Core
python R2G2.0-PPA/datasets/verify_dataset.py --dataset-root ./data/R2G2.0-PPA-Stress
```

Alternatively, download datasets or pretrained checkpoints directly from **Hugging Face** (`pip install -U huggingface_hub`):

```bash
# Mirror of Core (+ Post-GP) & Stress v2.2 datasets on Hugging Face
hf download stomlvforever/R2G_datasets --repo-type dataset --local-dir ./R2G_Datasets

# Pretrained PyTorch/PyG model checkpoints & standalone inference loader
hf download stomlvforever/R2G_models --local-dir ./R2G_models
python R2G_models/load_model.py \
  --checkpoint R2G_models/checkpoints/graph/total_area/viewF_rgcn.pt \
  --design-dir ./data/R2G2.0-PPA-Core/synth_graphs/<design_name>
```

### 3. Train Predictors

```bash
# Unified 12-model iso-parameter (300K) GNN/+GT predictor on any of the 11 tasks & 5 views
python R2G2.0-PPA/models/train_11tasks.py \
  --dataset-root ./data/R2G2.0-PPA-Core --task total_wirelength --view E --model RGCN --seed 42

# Decoupled Physics-Informed Multi-View GNN (single-pass topology encoding + zero-anchored head)
python R2G2.0-PPA/models/train_decoupled_physics.py \
  --dataset-root ./data/R2G2.0-PPA-Core --task total_wirelength --view E --base-arch RGCN --seed 42

# Dual-Graph Pure GNN for Post-GP (or Post-Synth) gate congestion prediction
python R2G2.0-PPA/models/train_postgp_congestion.py \
  --dataset-root ./data/R2G2.0-PPA-Core --stage postgp --label-smoothing L1_2Hop --seed 42

# Cross-paradigm non-graph baseline (Strong_GBDT / FiLM_DeepSets / Dilated_1D_ResCNN / Pure_Transformer)
python R2G2.0-PPA/models/nongraph_baselines.py \
  --dataset-root ./data/R2G2.0-PPA-Core --family Strong_GBDT --task total_wirelength --seed 42
```

---

## Citation

If you use **R2G** or **R2G2.0-PPA** datasets, code, or pretrained models in your research, please cite:

```bibtex
@inproceedings{zhou2026r2g,
  title     = {R2G: A Multi-View Circuit Graph Benchmark Suite from RTL to GDSII},
  author    = {Zhou, Zewei and Zou, Jiajun and Zhang, Jiajia and Yang, Ao and He, Ruichao and Zhou, Haozheng and Liu, Ao and Liu, Jiawei and Jin, Leilei and Shen, Shan and Sun, Daying},
  booktitle = {2026 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  address   = {Denver, CO, USA},
  year      = {2026},
  pages     = {1--10},
  doi       = {10.1109/CVPR54509.2026.01757},
  url       = {https://ieeexplore.ieee.org/document/11787046/}
}
```

---

## License

Code, conversion scripts, configurations, and documentation in this repository are released under the [MIT License](LICENSE). Synthesized circuit benchmarks derive from open-source RTL repositories whose upstream sources and licenses are attributed in [R2G2.0-PPA/datasets/README.md](R2G2.0-PPA/datasets/README.md).

---

## Previous Versions & Historical Archives

All previous repository generations are permanently preserved as immutable Git tags and GitHub Releases so earlier benchmarks remain directly reproducible without external cloud storage.

### Legacy R2G2.0 (`R2G2.0-300` — 300-Design / 4-Stage Multi-View Benchmark)

The complete preceding `R2G2.0` repository (300 circuit instances = 30 design families $\times$ 10 variants, 4 physical stages $\times$ 5 PyG views = 6,000 graphs, and 6 GNN baselines for wirelength and congestion) is permanently archived at commit `29d31edd1069eca19abc515d0db69008aaf7e502` under tag **`R2G2.0-300`**:

- [Browse Legacy R2G2.0 (`R2G2.0-300`) source tree](https://github.com/ShenShan123/R2G/tree/R2G2.0-300)
- [Legacy R2G2.0 dataset release (`r2g300-multiview-v1-20261115`)](https://github.com/ShenShan123/R2G/releases/tag/r2g300-multiview-v1-20261115)
- [Download Legacy R2G2.0 source ZIP](https://github.com/ShenShan123/R2G/archive/refs/tags/R2G2.0-300.zip)
- [Download Legacy R2G2.0 source tar.gz](https://github.com/ShenShan123/R2G/archive/refs/tags/R2G2.0-300.tar.gz)

### Legacy R2G1.0 (Original Repository Snapshot)

The original `R2G1.0` repository (initial data pipeline, `gnn-node` / `gnn-edge` baselines, and extraction scripts) is permanently archived at commit `a2c6ea1f110946f7f1ca30bb117ad83061fce981` under tag **`R2G1.0`**:

- [Browse Legacy R2G1.0 source tree](https://github.com/ShenShan123/R2G/tree/R2G1.0)
- [Legacy R2G1.0 release](https://github.com/ShenShan123/R2G/releases/tag/R2G1.0)
- [Download Legacy R2G1.0 source ZIP](https://github.com/ShenShan123/R2G/archive/refs/tags/R2G1.0.zip)
- [Download Legacy R2G1.0 source tar.gz](https://github.com/ShenShan123/R2G/archive/refs/tags/R2G1.0.tar.gz)
