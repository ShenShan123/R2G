# R2G2.0-PPA Package Overview

This directory contains the complete code, lossless multi-view graph conversion scripts, dataset download/verification tools, configuration specifications, and 11-task prediction model suites for **R2G2.0-PPA**.

## Directory Structure

```text
R2G2.0-PPA/
├── README.md                              # Package overview (this file)
├── configs/
│   ├── config_space_10d.yaml              # Edition 1 (Core) 10D ORFS config space & 6 physical guardrails
│   ├── stress_space_15d.yaml              # Edition 2 (Stress v2.2) 15D stress space & external RTL inventory
│   ├── tasks_and_views.yaml               # Canonical specification of all 11 tasks, 5 views, and model families
│   └── encode_map.csv                     # Global deterministic vocabulary IDs for standard cells & pins
├── data_pipeline/
│   ├── README.md                          # Detailed guide to 5-view conversion, feature & label extraction
│   ├── config_sampler.py                  # LHS config sampler, normalizer, and 6-guardrail checker (10D & 15D)
│   ├── netlist_utils.py                   # Standalone Liberty .lib, LEF, DEF, and fixed buffer-group utilities
│   ├── build_postsynth_5views.py          # Lossless 5-view converter: Yosys/STA -> View B -> Views C / D / E / F
│   ├── add_postsynth_power_10d.py         # Atomic idempotent upgrader: 25D -> 35D gate / 29D -> 39D View E
│   ├── extract_labels.py                  # 11-task post-route PPA, 2.1 um congestion, DRC, and WL-group extractor
│   ├── build_postgp_feature_pack.py       # Non-invasive 3_3_place_gp 22D gate + 4D net + spatial k-NN (k=8) pack
│   ├── audit_dataset.py                   # Schema, finiteness, and 5-view entity-alignment auditor
│   └── tcl/
│       ├── extract_postsynth_sta_features.tcl  # Zero-wireload OpenSTA timing & power extraction
│       ├── extract_post_route_metrics.tcl      # Post-route OpenRCX/OpenSTA/OpenDB iso-frequency metric extraction
│       └── extract_post_gp_coords.tcl          # Post-global-placement (3_3_place_gp) coordinate exporter
├── datasets/
│   ├── README.md                          # Complete dual-edition documentation, feature dictionary & licenses
│   ├── download_dataset.py                # Resumable SHA256-verified downloader & zstd/tar extractor
│   ├── verify_dataset.py                  # Post-extraction schema & tensor integrity verifier
│   └── manifests/
│       ├── release_manifest_core.json     # Archive filenames, byte sizes, and SHA256 checksums (Core + Post-GP)
│       ├── release_manifest_stress.json   # Archive filenames, byte sizes, and SHA256 checksums (Stress v2.2)
│       ├── split_manifest_core.json       # Sanitized zero-leakage 4-way split (train/val/test/ood_holdout)
│       └── split_manifest_stress.json     # Sanitized zero-leakage 4-way split (train/val/test/ood_holdout)
├── models/
│   ├── README.md                          # Model catalog, parameter budgeting & training CLI examples
│   ├── film_blocks.py                     # signed_log1p, pure-PyTorch scatter, FiLM, residual decoder & ranking loss
│   ├── dataset_loader.py                  # Unified Core & Stress PyG loader, 11-task normalization & holdout guard
│   ├── gnn_12_unified.py                  # Unified 12-model GNN & Linear-Attention +GT suite (300K iso-param)
│   ├── decoupled_physics_gnn.py           # Decoupled Topology GNN + Post-Synth x 10D Physics + Zero-Anchored Head
│   ├── postgp_dual_graph_gnn.py           # Dual-Graph Pure GNN (Logic Hypergraph + Spatial k-NN) & L0/L1/L2 smoothing
│   ├── nongraph_baselines.py              # 4 cross-paradigm non-graph baselines (GBDT, DeepSets, 1D-ResCNN, Transformer)
│   ├── train_11tasks.py                   # CLI trainer/evaluator for 11 tasks x 12 models x 5 views
│   ├── train_decoupled_physics.py         # CLI trainer/evaluator for DecoupledPhysicsSurrogate (EMA + cosine warmup)
│   └── train_postgp_congestion.py         # CLI trainer/evaluator for Post-Synth & Post-GP congestion prediction
└── tests/
    └── test_smoke_5views_and_models.py    # Pure-CPU end-to-end verification suite (0 external assets needed)
```

## Design Principles

1. **Zero Backend Coordinate Leakage in Post-Synthesis Views**: Views `B/C/D/E/F` are strictly coordinate-free and depend only on Yosys post-synthesis netlists, NanGate45 Liberty/LEF electrical/physical libraries, and zero-wireload OpenSTA priors.
2. **Information-Equivalent Five-View Folding**: Converting View `B` into Views `C`, `D`, `E`, and `F` preserves every node and edge attribute by folding eliminated entities into typed edge attributes (`16D` to `42D`) with conserved `source_gate_id`, `source_net_id`, `wl_group_id`, and `entity_weight` indices.
3. **Strict Iso-Frequency Signoff**: Post-route timing and power labels are always evaluated at a single fixed design clock period (`T_base` in Core, `T_stress` in Stress) after OpenRCX parasitic extraction, ensuring configuration comparisons measure real physical quality rather than clock scaling artifacts.
4. **Zero-Leakage Repository- and Family-Grouped Splits**: Every design family and source repository is assigned atomically to one of `train`, `val`, `test`, or `ood_holdout`. `R2GPPAViewDataset` enforces an explicit holdout guard by default.
5. **Non-Invasive Post-GP Extension**: Post-global-placement (`3_3_place_gp`) features are distributed as an independent external pack aligned 1:1 with post-synthesis `view_C.pt` node indices without altering the post-synthesis graphs.
