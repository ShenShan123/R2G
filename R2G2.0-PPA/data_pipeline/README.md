# R2G2.0-PPA Data Pipeline & Five-View Graph Conversion

This directory provides the complete, standalone scripts for converting post-synthesis circuit netlists into five lossless PyTorch Geometric (`HeteroData`) graph views (**Views B, C, D, E, F**), upgrading graphs with 10D zero-wireload power features, sampling physically valid ORFS configurations, extracting 11 post-route PPA labels, and building optional Post-GP (`3_3_place_gp`) feature packs.

---

## Pipeline Overview

```text
RTL -> Yosys (synth.v / synth.json) + NanGate45 (.lib / .lef)
         |
         +--> [tcl/extract_postsynth_sta_features.tcl]  Zero-wireload OpenSTA timing & power priors
         |
         +--> [build_postsynth_5views.py]               Lossless View B -> Views C / D / E / F (25D gate)
         |
         +--> [add_postsynth_power_10d.py]              Atomic 10D power upgrade (35D gate / 39D View E)
         |
         +--> [config_sampler.py]                       10D LHS (+ 6 guardrails) or 15D Stress sampling
         |
         +--> OpenROAD PnR Flow (floorplan -> global place -> CTS -> detail route -> OpenRCX)
                |
                +--> [tcl/extract_post_gp_coords.tcl] + [build_postgp_feature_pack.py]   Optional Post-GP 22D+4D+kNN pack
                |
                +--> [tcl/extract_post_route_metrics.tcl] + [extract_labels.py]          11-task iso-frequency signoff labels
```

---

## Five Lossless Graph Views (B -> C / D / E / F)

Starting from the full 4-partite netlist graph **View B**, each derived view eliminates one or more node types while folding all eliminated node and incidence attributes into typed edge attributes (`edge_attr`) and maintaining exact entity provenance (`source_gate_id`, `source_net_id`, `wl_group_id`, `entity_weight`):

| View | Retained Node Types (`x` dim) | Edge Types (`edge_attr` dim) | Gate-to-Gate Hops | Gate Label Carrier | Signal-Group (`wl_group`) Carrier |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **B** | `gate` (35D), `pin` (12D), `net` (12D), `io_pin` (7D) | `gate\|has\|pin` (2D), `pin\|connects_to\|net` (2D), `io_pin\|connects_to\|net` (2D) | 4 | `gate` nodes | `net` nodes pooled by `wl_group_id` |
| **C** | `gate` (35D), `net` (12D), `io_pin` (7D) | `gate\|pin_incidence\|net` (**16D** = 2+12+2), `io_pin\|connects_to\|net` (2D) | 2 | `gate` nodes | `net` nodes pooled by `wl_group_id` |
| **D** | `gate` (35D), `pin` (12D), `io_pin` (7D) | `gate\|has\|pin` (2D), 4 $\times$ `(pin/io)\|net_connection\|(pin/io)` (**16D** = 2+12+2) | 3 | `gate` nodes | `net_connection` edges via `source_net_id -> wl_group_id` |
| **E** | `pin` (12D), `io_pin` (7D) | `pin\|cell_arc\|pin` (**39D** = 2+35+2), 4 $\times$ `net_connection` (**16D**) | 2 | `cell_arc` edges pooled by `source_gate_id` | `net_connection` edges via `source_net_id -> wl_group_id` |
| **F** | `gate` (35D), `io_pin` (7D) | 4 $\times$ `(gate/io)\|net_connection\|(gate/io)` (**42D** = 16+12+12+2) | 1 | `gate` nodes | `net_connection` edges via `source_net_id -> wl_group_id` |

All five views share the identical 14-dimensional global design prior `data.u` (shape `[1, 14]`).

---

## Script Usage

### 1. Convert a Synthesized Netlist to All Five Views (`build_postsynth_5views.py`)

Supports standard-cell designs as well as multi-Liberty macro SoCs (pass multiple `--lib` and `--lef` paths for SRAM macros):

```bash
python R2G2.0-PPA/data_pipeline/build_postsynth_5views.py \
  --design-name my_design \
  --top-module my_top \
  --yosys-json /path/to/synth.json.gz \
  --lib /path/to/NangateOpenCellLibrary_typical.lib \
  --lef /path/to/NangateOpenCellLibrary.macro.lef \
  --sta-pin-tsv /path/to/postsynth_sta_pins.tsv \
  --sta-port-tsv /path/to/postsynth_sta_ports.tsv \
  --t-synth-ns 1.20 \
  --t-base-ns 1.26 \
  --clock-ports clk \
  --encode-map R2G2.0-PPA/configs/encode_map.csv \
  --out-dir ./out/my_design
```

Outputs `view_B.pt`, `view_C.pt`, `view_D.pt`, `view_E.pt`, `view_F.pt`, `base_meta.json`, and `five_view_audit.json`.

### 2. Upgrade Existing 25D/29D Views with 10D Zero-Wireload Power Features (`add_postsynth_power_10d.py`)

```bash
python R2G2.0-PPA/data_pipeline/add_postsynth_power_10d.py \
  --synth-graphs-dir ./data/R2G2.0-PPA-Core/synth_graphs \
  --power-cache-dir ./power_cache_npz \
  --workers 8
```

Atomic (`tmp + os.replace`) and idempotent: appends columns `25..34` to `gate.x` in Views `B/C/D/F` and appends the gathered 10D columns (`29..38`) to `('pin', 'cell_arc', 'pin').edge_attr` in View `E`.

### 3. Sample Guarded 10D Configurations (`config_sampler.py`)

```bash
python R2G2.0-PPA/data_pipeline/config_sampler.py \
  --config-yaml R2G2.0-PPA/configs/config_space_10d.yaml \
  --n-samples 8 --seed 42 --synth-area 12500.0 --num-io 96
```

### 4. Extract 11-Task Post-Route Labels (`extract_labels.py`)

Parses post-route OpenDB/OpenSTA TSVs, `5_1_grt.log` (`[GRT-0053]` layer routing capacity budgets), `5_2_route.def` (exact per-net routed Manhattan wirelengths & 2.1 $\mu$m layer-normalized congestion grid), and `5_route_drc.rpt`.

### 5. Build Optional Post-GP Feature Pack (`build_postgp_feature_pack.py`)

Extracts 22D gate features (normalized coordinates, boundary distance, multi-scale `1x1/3x3/5x5/9x9` RUDY, Steiner-RUDY, Pin-RUDY, pin/cell density, net overlap, gate HPWL statistics), 4D net bounding-box geometry, and a physical spatial $k$-NN graph ($k=8$) strictly at `3_3_place_gp` (before `3_4_place_resized` and `3_5_place_dp`).

### 6. Audit a Dataset Tree (`audit_dataset.py`)

```bash
python R2G2.0-PPA/data_pipeline/audit_dataset.py --dataset-root ./data/R2G2.0-PPA-Core --max-designs 50
```
