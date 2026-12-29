# R2G2.0-PPA Dual-Edition Datasets & Feature/Label Dictionary

R2G2.0-PPA distributes **two clean, complementary dataset editions** via GitHub Releases ([`r2g2.0-ppa-v1`](https://github.com/ShenShan123/R2G/releases/tag/r2g2.0-ppa-v1)) and our official Hugging Face mirror ([`stomlvforever/R2G_datasets`](https://huggingface.co/datasets/stomlvforever/R2G_datasets)), all compressed with `zstd` with end-to-end SHA256 verification.

---

## 1. Edition Comparison

| Property | Edition 1: `R2G2.0-PPA-Core` | Edition 2: `R2G2.0-PPA-Stress` (v2.2) |
| :--- | :--- | :--- |
| **Role** | Primary prediction training, validation, and cross-view / cross-model benchmarking | Industrial-scale pure-violation, physical-failure, and million-gate SoC stress benchmarking |
| **Complete 5-View Designs** | **1,618** (`8,090` `.pt` graphs) | **88** (`440` `.pt` graphs; all $\ge 10\text{K}$ gates) |
| **Scale Breakdown** | `R1` (50–10K): ~1,490; `R2` (10K–100K): ~120; `R3` (100K+): ~8 | `10K–20K`: 39; `20K–50K`: 32; `50K–100K`: 10; `100K–500K`: 5; `1M+ Macro SoC`: 2 (`bp_quad`, `mempool_group`) |
| **Total Synthesized Gates / Macros** | ~7.1M gates / 0 hard macros | **5,320,894** gates + **380 Hard SRAM Macros** |
| **PnR Runs & Violation Policy** | **8,726** runs (`7,807` OK + `919` physical fails) | **850** runs (`445` OK violated + `405` hard fails; **0% clean runs** — every run has `status != OK`, `drc > 0`, or `wns_norm < -5%`) |
| **Configuration Space** | **10D** ORFS `config.mk` + 6 physical guardrails | **15D** stress space (first 10D aligned with Core + 5 routing/DRC/timing stress knobs) |
| **Graph & Feature Schema** | `r2g2_ppa_postsynth_5views_v2_power10d` (`gate` **35D**, View E `cell_arc` **39D**, `u` 14D) | Identical `r2g2_ppa_postsynth_5views_v2_power10d` schema + macro `.lib` files |
| **Optional Post-GP Feature Pack** | **1,536** designs / **7,678** `.npz` (`3_3_place_gp`: 22D gate + 4D net + spatial k-NN $k=8$) | — |
| **Zero-Leakage 4-Way Split** | `train` 1,117 / `val` 244 / `test` 245 / `ood_holdout` 30 | `train` 39 / `val` 13 / `test` 17 / `ood_holdout` 19 |
| **Per-Design Packaged Artifacts** | `synth.v.gz`, `synth.json.gz`, `synth_base.sdc`, `base_meta.json`, `view_{B..F}.pt` | `synth.v.gz`, `synth.json.gz`, `synth_stress.sdc`, `base_meta.json`, macro `.lib`s, `view_{B..F}.pt` (**no redundant third-party RTL source copies**) |

---

## 2. Release Assets & Download Instructions

All archives are published under release tag [`r2g2.0-ppa-v1`](https://github.com/ShenShan123/R2G/releases/tag/r2g2.0-ppa-v1) with exact checksums recorded in [manifests/release_manifest_core.json](manifests/release_manifest_core.json) and [manifests/release_manifest_stress.json](manifests/release_manifest_stress.json):

| Edition | Component | Release Asset File(s) | Compressed Size |
| :--- | :--- | :--- | :---: |
| **Core** | Manifests & 11-Task Labels | `r2g2_ppa_core_manifests_labels.tar.zst` | `0.258 GB` |
| **Core** | 1,618 Designs $\times$ 5 Views | `r2g2_ppa_core_synth_graphs_5views.tar.zst.part00` .. `part01` | `2.614 GB` |
| **Core (Optional)** | Post-GP (`3_3_place_gp`) Feature Pack | `r2g2_ppa_core_postgp_feature_pack.tar.zst.part00` .. `part01` | `3.788 GB` |
| **Stress v2.2** | Manifests & Pure-Violation Labels | `r2g2_ppa_stress_manifests_labels.tar.zst` | `0.091 GB` |
| **Stress v2.2** | 88 Industrial Designs $\times$ 5 Views | `r2g2_ppa_stress_synth_graphs_5views.tar.zst` | `1.714 GB` |

### Automated Download, Checksum Verification & Extraction

```bash
# Edition 1 (Core only)
python R2G2.0-PPA/datasets/download_dataset.py --edition core --extract --output-dir ./data

# Edition 1 (Core + optional Post-GP 22D Feature Pack)
python R2G2.0-PPA/datasets/download_dataset.py --edition core --include-postgp --extract --output-dir ./data

# Edition 2 (Industrial Stress v2.2)
python R2G2.0-PPA/datasets/download_dataset.py --edition stress --extract --output-dir ./data

# Both editions + Post-GP pack
python R2G2.0-PPA/datasets/download_dataset.py --edition all --include-postgp --extract --output-dir ./data

# Verify extracted directory integrity
python R2G2.0-PPA/datasets/verify_dataset.py --dataset-root ./data/R2G2.0-PPA-Core --max-designs 20
python R2G2.0-PPA/datasets/verify_dataset.py --dataset-root ./data/R2G2.0-PPA-Stress --max-designs 20
```

### Alternative Download via Hugging Face (`stomlvforever/R2G_datasets`)

```bash
pip install -U huggingface_hub
hf download stomlvforever/R2G_datasets --repo-type dataset --local-dir ./R2G_Datasets
cd R2G_Datasets && sha256sum -c --ignore-missing SHA256SUMS.txt
bash extract_all.sh --edition all --include-postgp --output-dir ./extracted_data
```

### Extracted Directory Layout

```text
R2G2.0-PPA-Core/
├── manifests/
│   ├── split_manifest_core.json         # Zero-leakage train / val / test / ood_holdout split
│   ├── clean_designs_manifest.jsonl     # Per-design metadata & synthesis inventory
│   ├── run_registry.jsonl               # Complete OK + physical-failure run ledger (8,726 rows)
│   └── dataset_qa_report.json           # Automated integrity summary
├── labels/
│   ├── graph_labels.jsonl               # 7,807 completed signoff graph-level label rows
│   ├── graph_labels.csv                 # Tabular export of graph_labels.jsonl
│   └── local/<design>/cfg_<k>.npz       # Gate-level & wl_group-level arrays + valid masks
├── synth_graphs/<design>/
│   ├── base_meta.json                   # Design stats, clock period, gate/net/wl_group maps
│   ├── synth.v.gz / synth.json.gz       # Post-synthesis netlist
│   ├── synth_base.sdc                   # Fixed iso-frequency signoff timing constraint
│   └── view_{B,C,D,E,F}.pt              # 5 lossless PyG HeteroData graphs (35D gate / 39D View E)
└── post_gp_features/<design>/           # (Optional) 1,536 designs / 7,678 Post-GP .npz packs
    └── cfg_<k>.npz                      # gp_node_feats [N,22], gp_net_feats [M,4], knn_{src,dst,edge_attr}
```

`R2G2.0-PPA-Stress/` follows the exact same hierarchy with `labels/graph_labels_industrial.jsonl`, `manifests/split_manifest_stress.json`, `manifests/industrial_designs_manifest.jsonl`, and `manifests/run_registry_industrial.jsonl`.

---

## 3. Complete Input Feature Dictionary `(V, E, u)`

All post-synthesis features are strictly **coordinate-free** (zero placement or routing information). Models apply `stable_signed_log1p(x) = sign(x) * log1p(|x|)` prior to linear projection to handle multi-order-of-magnitude variation across circuits.

### 3.1 `gate` Node Features (35D: 25D Base + 10D Zero-Wireload Power)

| Dim | Field Name | Description / Formula | Unit / Range | Source |
| :-: | :--- | :--- | :---: | :--- |
| 0 | `cell_type_id` | Deterministic global standard-cell master ID (`encode_map.csv`) | int ID | Yosys `synth.json` |
| 1 | `cell_function_id` | Functional class (`0..15`: SEQ, BUF, INV, CLKGATE, CONST, AND..OTHER) | `{0..15}` | Master name parser |
| 2 | `drive_strength` | Cell drive strength multiplier (e.g., `_X1 -> 1`, `_X4 -> 4`) | scalar | Master name parser |
| 3–7 | `is_{sequential,buffer,inverter,clock_gate,const_cell}` | 5 binary structural cell-role flags | `{0, 1}` | Liberty `.lib` / Master |
| 8–10 | `fanin`, `fanout`, `pin_count` | Input pin count, output pin count, total connected internal pins | int | Yosys `synth.json` |
| 11–14 | `width_um`, `height_um`, `area_um2`, `pin_density` | Physical standard-cell geometry and `lef_pins / area_um2` | `um`, `um^2`, `pins/um^2` | Macro LEF / Liberty |
| 15–18 | `leakage_power_nw`, `sum_in_cap_ff`, `max_in_cap_ff`, `avg_intrinsic_delay_ns` | Electrical library priors | `nW`, `fF`, `ns` | Liberty `.lib` |
| 19–20 | `logic_depth_fwd`, `logic_depth_bwd` | Forward and backward combinational DAG depth (cut at sequential cells) | int | Netlist DAG traversal |
| 21–23 | `arrival_max_norm`, `required_max_norm`, `slack_max_norm` | Zero-wireload OpenSTA timing normalized by `T_base` (clipped `[-5, 5]`) | dimensionless | Zero-wireload OpenSTA |
| 24 | `is_on_clock_path` | Whether any cell pin lies on the clock network | `{0, 1}` | Liberty + OpenSTA |
| 25–28 | `ps_log1p_in_{int,sw,lkg,tot}_uw` | Zero-wireload OpenSTA input-activity gate power (`internal`, `switching`, `leakage`, `total`) | `log1p(uW)` | Zero-wireload OpenSTA |
| 29–32 | `ps_log1p_gl_{int,sw,lkg,tot}_uw` | Zero-wireload OpenSTA global-activity gate power (`internal`, `switching`, `leakage`, `total`) | `log1p(uW)` | Zero-wireload OpenSTA |
| 33 | `ps_log1p_blowup_ratio` | Chip-level global-to-input power blowup ratio `log1p(P_gl / P_in)` | dimensionless | Zero-wireload OpenSTA |
| 34 | `ps_log_gate_share_in` | Log gate power share `log(p_i / sum_j p_j + 1e-8)` | dimensionless | Zero-wireload OpenSTA |

### 3.2 `pin` (12D), `net` (12D), `io_pin` (7D), and Global Prior `u` (14D)

- **`pin` (12D)**: `[pin_type_id, pin_dir_id, is_clock_pin, is_reset_pin, is_output_pin, pin_cap_ff, max_cap_ff, arrival_max_norm, required_max_norm, slack_max_norm, slew_max_norm, sta_level]`.
- **`net` (12D)**: `[net_type_id, is_clock_net, is_io_connected, is_io_only, endpoint_count, driver_count, sink_count, log1p_fanout, total_load_cap_ff, driver_strength, wl_group_member_count, wl_group_boundary_ep_count]` (plus `net.wl_group_id`).
- **`io_pin` (7D)**: `[io_dir_id, is_clock_port, is_reset_port, arrival_max_norm, required_max_norm, slack_max_norm, net_fanout]`.
- **Global Design Prior `u` (14D, shared across all 5 views)**: `[log1p_num_gates, log1p_num_nets, log1p_num_pins, log1p_num_iopins, seq_gate_ratio, buf_inv_ratio, log1p_synth_area_um2, avg_fanout, max_fanout, max_logic_depth, t_synth_ns, t_base_ns, num_clock_ports, log1p_num_wl_groups]`.
- **Optional Post-GP Pack (`3_3_place_gp`, Core)**:
  - `gp_node_feats` (**22D**, aligned 1:1 with `view_C` gates): `[gp_x_norm, gp_y_norm, dist_edge_norm, rudy_h_1x1, rudy_v_1x1, rudy_max_1x1, rudy_tot_1x1, rudy_steiner_1x1, rudy_max_3x3_mean, rudy_max_3x3_max, rudy_tot_5x5_mean, rudy_tot_9x9_mean, pin_rudy_1x1, pin_rudy_3x3_mean, pin_density_1x1, pin_density_3x3_mean, cell_density_1x1, cell_density_3x3_mean, net_overlap_3x3, gate_mean_hpwl_log, gate_max_hpwl_log, gate_sum_hpwl_log]`.
  - `gp_net_feats` (**4D**, aligned with `view_C` nets): `[log1p_hpwl_um, bbox_w_norm, bbox_h_norm, log1p_hpwl_per_pin]`.
  - Spatial $k$-NN ($k=8$): `knn_src`, `knn_dst`, `knn_edge_attr` (`[dx_norm, dy_norm, dist_norm, same_gcell_flag]`).

---

## 4. Configuration Spaces (10D Core & 15D Stress)

### Edition 1 — Core 10D `config.mk` Space (`configs/config_space_10d.yaml`)

| Dim | Parameter | Stage | Type | Range | Default `cfg_0` | Norm |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: |
| `x1` | `CORE_UTILIZATION` | Floorplan | `int` | `[20, 70]` % | `45` | `minmax` |
| `x2` | `CORE_ASPECT_RATIO` | Floorplan | `float` | `[0.5, 2.0]` | `1.0` | `log_minmax` |
| `x3` | `CLOCK_PERIOD_SCALE` | PnR Timing | `float` | `[0.80, 1.25]` | `1.0` | `minmax` |
| `x4` | `PLACE_DENSITY_LB_ADDON` | Global Place | `float` | `[0.00, 0.30]` | `0.10` | `minmax` |
| `x5` | `CELL_PAD_IN_SITES_GLOBAL_PLACEMENT` | Global Place | `int` | `[0, 4]` sites | `2` | `minmax` |
| `x6` | `CELL_PAD_IN_SITES_DETAIL_PLACEMENT` | Detail Place | `int` | `[0, 4]` sites | `1` | `minmax` |
| `x7` | `TNS_END_PERCENT` | Timing Opt | `int` | `[0, 100]` % | `100` | `minmax` |
| `x8` | `CTS_CLUSTER_SIZE` | CTS | `int` | `[10, 40]` sinks | `20` | `minmax` |
| `x9` | `CTS_CLUSTER_DIAMETER` | CTS | `int` | `[50, 150]` um | `100` | `minmax` |
| `x10` | `ROUTING_LAYER_ADJUSTMENT` | Global/Detail Route | `float` | `[0.10, 0.70]` | `0.30` | `minmax` |

Six hard physical guardrails are enforced during sampling: (1) effective `PLACE_DENSITY <= 0.92`; (2) padded utilization `<= 0.84`; (3) minimum core side `>= 38.0 um` for NanGate45 `metal4` PDN straps; (4) `>= 0.70 um` perimeter per I/O port; (5) `CELL_PAD_DP <= CELL_PAD_GP + 1`; (6) explicit `PLACE_DENSITY` override in `config.mk`.

### Edition 2 — Industrial Stress 15D Space (`configs/stress_space_15d.yaml`)

Dimensions `x1..x10` align directly with Core (with wider stress ranges, e.g., `CORE_UTILIZATION` up to `88%` and `CLOCK_PERIOD_SCALE` down to `0.65`), and dimensions `x11..x15` add five explicit physical/timing stress knobs: `MAX_ROUTING_LAYER_ID` (`metal3..metal10`), `DETAILED_ROUTE_END_ITERATION`, `SETUP_SLACK_MARGIN_RATIO`, `RECOVER_POWER`, and `SKIP_GATE_CLONING`.

---

## 5. Local `.npz` Label Arrays

- **Core (`labels/local/<design>/cfg_<k>.npz`)**: `cell_power_uw`, `cell_power_valid`, `cell_area_um2`, `cell_area_valid`, `congestion`, `congestion_valid`, `net_routed_wl_um`, `net_routed_wl_valid`, `net_routed_wl_task_mask`, `net_routed_wl_ep_cnt`.
- **Stress (`labels/local/<design>/cfg_<k>.npz`)**: All 10 Core arrays **plus** 7 industrial fine-grained violation/timing arrays: `gate_drc_count`, `gate_drc_conserved`, `gate_drc_valid`, `gate_endpoint_slack_norm`, `gate_endpoint_slack_valid`, `io_endpoint_slack_norm`, `io_endpoint_slack_valid`.

---

## 6. Third-Party Upstream RTL Sources & License Attribution

To avoid license ambiguity and storage redundancy, **R2G2.0-PPA-Stress does not redistribute third-party RTL source repositories** (`github_large_rtl/` is excluded from all release archives); only synthesized gate-level graphs, EDA signoff labels, and metadata manifests are packaged. The 88 industrial Stress circuits derive from open-source RTL repositories with the following license distribution: `MIT` (56), `Apache-2.0` (18), `BSD-2-Clause` (4), `BSD-3-Clause` (3), `GPL-3.0-only` (3), `ISC` (1), `OHWL-1.2` (1), `NVDLA-OHWL` (1), and `Solderpad-0.51` (1).

### Highlighted Large & Million-Gate Industrial Benchmarks in `R2G2.0-PPA-Stress`

| Design Name | Top Module | Gates | Hard SRAM Macros | Upstream Repository | License | Split |
| :--- | :--- | ---: | ---: | :--- | :--- | :---: |
| `biriscv_core` | `riscv_core` | 57,539 | 0 | [ultraembedded/biriscv](https://github.com/ultraembedded/biriscv) | Apache-2.0 | `test` |
| `openc906_vpu` | `aq_vpu_top` | 91,725 | 0 | [T-head-Semi/openc906](https://github.com/T-head-Semi/openc906) | Apache-2.0 | `ood_holdout` |
| `cvfpu_simd64` | `cvfpu_simd64_top` | 104,332 | 0 | [openhwgroup/cvfpu](https://github.com/openhwgroup/cvfpu) | Apache-2.0 | `ood_holdout` |
| `mor1kx_cappuccino_fpu` | `mor1kx_cappuccino_fpu_top` | 114,227 | 0 | [openrisc/mor1kx](https://github.com/openrisc/mor1kx) | OHWL-1.2 | `ood_holdout` |
| `nvdla_cmac_core` | `nvdla_cmac_core_top` | 153,569 | 0 | [nvdla/hw](https://github.com/nvdla/hw) | NVDLA-OHWL | `test` |
| `bp_quad` | `bsg_chip` | 1,193,439 | 220 | [black-parrot/black-parrot](https://github.com/black-parrot/black-parrot) & [TILOS MacroPlacement](https://github.com/TILOS-AI-Institute/MacroPlacement) | BSD-3-Clause | `ood_holdout` |
| `mempool_group` | `mempool_group` | 1,276,560 | 160 | [pulp-platform/mempool](https://github.com/pulp-platform/mempool) & [TILOS MacroPlacement](https://github.com/TILOS-AI-Institute/MacroPlacement) | Solderpad-0.51 | `ood_holdout` |

Full per-design `repo_key` and `license` fields for all 88 designs are recorded in `R2G2.0-PPA-Stress/manifests/industrial_designs_manifest.jsonl`. Standard-cell libraries use the open-source NanGate45 PDK and `fakeram45` macro abstractions from [OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts).
