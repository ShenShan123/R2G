# R2G2.0-PPA Prediction Models & Training Suite

This directory implements all multi-view GNN, Graph Transformer (`+GT`), physics-informed, dual-graph congestion, and non-graph baseline architectures across all **11 PPA & physical signoff tasks** and **5 lossless graph views (B/C/D/E/F)**.

---

## Model Families

### 1. Unified 12-Model Equal-Parameter Suite (`gnn_12_unified.py` + `train_11tasks.py`)

Evaluates **12 architectures** under strict iso-parameter budgeting (`300K +/- 5%`, matched automatically via binary search in `match_hidden_dim_for_budget`):

- **3 Homogeneous Base GNNs**: `GINE`, `GAT` (`GATv2Conv`), `ResGatedGCN` (`ResGatedGraphConv`)
- **3 Heterogeneous Base GNNs**: `HAN` (semantic attention over edge-conditioned `GATv2`), `HGT` (`HGTConv`), `RGCN` (`RGCNConv`)
- **6 Linear-Attention Graph Transformer (`+GT`) Variants**: `GINE+GT`, `GAT+GT`, `ResGatedGCN+GT`, `HAN+GT`, `HGT+GT`, `RGCN+GT`

Key engineering features:
- **Edge-to-Node Pre-Injection** for `HGT` and `RGCN` so multi-view edge attributes (`16D`–`42D`) participate directly in message passing.
- **Per-Layer FiLM Conditioning** from the normalized physical configuration vector (`10D` Core or `10D`/`15D` Stress).
- **Disjoint Multi-Graph Batching (`collate_hetero_batch`)** mathematically identical to single-graph forward with zero cross-graph attention leakage.
- **View-Invariant Readouts**: Graph-level (`mean + max + u`), gate-level (direct `gate` nodes or `cell_arc` edge reduction in View E), and signal-group-level (`net` or `net_connection` edge reduction by `wl_group_id`).
- **Residual Power Anchoring**: For `cell_power` on 35D graphs, adds `gate.x[:, 28]` (`ps_log1p_in_tot_uw`) directly to the gate prediction head.

### 2. Decoupled Physics-Informed Multi-View GNN (`decoupled_physics_gnn.py` + `train_decoupled_physics.py`)

Designed for high-accuracy and fast multi-configuration graph-level PPA evaluation:
1. **Single-Pass Multi-Hop Topology Encoder (`L=4` + Jumping Knowledge)**: Encodes the static post-synthesis circuit netlist once (`encode_topology`) and reuses node embeddings across arbitrary batches of $K$ configurations (`predict_from_topology`).
2. **Vectorized Post-Synth $\times$ 10D Analytical Physics (`compute_design_config_physics`)**: Computes zero-leakage analytical area/utilization/guardrail/routing pressure, shifted STA timing slack proxies, and 35D power decomposition features.
3. **Config-Queried Cross-Attention + Physics-Weighted Dynamic Readouts**.
4. **Exact Zero-Anchored Siamese Differential Head (`DeltaZeroAnchoredHead`)**: For `log_ratio` tasks (`total_wirelength`, `total_area`, `total_power`), guarantees $\hat{y}(G, x_0) \equiv 0$ by construction.

### 3. Dual-Graph Pure GNN for Gate Congestion (`postgp_dual_graph_gnn.py` + `train_postgp_congestion.py`)

Combines bipartite logic-hypergraph message passing (`DEHNNLayerFlex`, `gate <-> signal net`) with gated physical spatial $k$-NN message passing (`SpatialKNNLayerFlex`, $k=8$) and a mean-variance decoupled readout predicting both global chip congestion level $(\hat{\mu}, \hat{\sigma})$ and zero-mean intra-chip spatial residuals $\hat{z}_i$.

Supports both `--stage postsynth` (pure post-synthesis 35D + virtual topological $k$-NN) and `--stage postgp` (external `3_3_place_gp` 22D+4D+$k$-NN pack), hypergraph random-walk label smoothing (`L0_Raw`, `L1_2Hop`, `L2_4Hop`), and a controlled `--no-graph` MLP ablation.

### 4. Four Cross-Paradigm Non-Graph Baselines (`nongraph_baselines.py`)

Provides controlled edge-free baselines sharing identical splits, target normalization, losses, and `300K +/- 5%` neural parameter budgets:
- `Strong_GBDT`: `HistGradientBoosting` over 234D tabular features (`10D x_cond + 14D u + 6x35D` gate quantiles)
- `FiLM_DeepSets`: Edge-free 0-hop FiLM-MLP set network
- `Dilated_1D_ResCNN`: Multi-scale dilated 1D ResCNN over topologically sorted gates
- `Pure_Transformer`: Linear global attention without local graph edges

---

## Training & Evaluation Commands

### Unified 11-Task $\times$ 12-Model $\times$ 5-View Trainer

```bash
# Graph-level regression (e.g., total_wirelength, total_area, total_power, wns, tns, gcell_percentage)
python R2G2.0-PPA/models/train_11tasks.py \
  --dataset-root ./data/R2G2.0-PPA-Core \
  --task total_wirelength --view E --model RGCN --epochs 60 --seed 42 --out-dir ./runs/wl_E_RGCN

# Graph-level binary physical feasibility (drc)
python R2G2.0-PPA/models/train_11tasks.py \
  --dataset-root ./data/R2G2.0-PPA-Core \
  --task drc --view D --model GAT --epochs 60 --seed 42 --out-dir ./runs/drc_D_GAT

# Entity-level local field tasks (cell_power, cell_area, congestion, net_routed_wl)
python R2G2.0-PPA/models/train_11tasks.py \
  --dataset-root ./data/R2G2.0-PPA-Core \
  --task cell_power --view F --model HGT --epochs 40 --seed 42 --out-dir ./runs/cpwr_F_HGT

# Running on Edition 2 (Industrial Stress v2.2 with 15D conditioning)
python R2G2.0-PPA/models/train_11tasks.py \
  --dataset-root ./data/R2G2.0-PPA-Stress \
  --task drc --view F --model HGT --cond-dim 15 --epochs 40 --seed 42
```

### Decoupled Physics-Informed Multi-View GNN

```bash
python R2G2.0-PPA/models/train_decoupled_physics.py \
  --dataset-root ./data/R2G2.0-PPA-Core \
  --task total_wirelength --view E --base-arch RGCN --hidden-dim 128 --num-layers 4 --epochs 80 --seed 42
```

### Dual-Graph Congestion GNN (Post-GP & Post-Synth)

```bash
# Post-GP stage with 2-hop hypergraph label smoothing (L1_2Hop)
python R2G2.0-PPA/models/train_postgp_congestion.py \
  --dataset-root ./data/R2G2.0-PPA-Core \
  --stage postgp --label-smoothing L1_2Hop --epochs 35 --seed 42

# Pure Post-Synthesis stage ablation & No-Graph MLP ablation
python R2G2.0-PPA/models/train_postgp_congestion.py \
  --dataset-root ./data/R2G2.0-PPA-Core \
  --stage postsynth --label-smoothing L0_Raw --epochs 35 --seed 42
python R2G2.0-PPA/models/train_postgp_congestion.py \
  --dataset-root ./data/R2G2.0-PPA-Core \
  --stage postgp --label-smoothing L1_2Hop --no-graph --epochs 35 --seed 42
```

### Cross-Paradigm Non-Graph Baselines

```bash
python R2G2.0-PPA/models/nongraph_baselines.py \
  --dataset-root ./data/R2G2.0-PPA-Core --family Strong_GBDT --task total_wirelength --seed 42

python R2G2.0-PPA/models/nongraph_baselines.py \
  --dataset-root ./data/R2G2.0-PPA-Core --family Pure_Transformer --task wns --epochs 40 --seed 42
```

---

## Pretrained Checkpoints (Hugging Face)

Pretrained PyTorch/PyG checkpoints (`.pt`) compatible with `DecoupledPhysicsSurrogate` and `Unified12ModelSurrogate` are hosted on Hugging Face at [`stomlvforever/R2G_models`](https://huggingface.co/stomlvforever/R2G_models):

```bash
pip install -U huggingface_hub
hf download stomlvforever/R2G_models --local-dir ./R2G_models

# Load and run inference with any checkpoint
python R2G_models/load_model.py \
  --checkpoint R2G_models/checkpoints/graph/total_area/viewF_rgcn.pt \
  --design-dir ./data/R2G2.0-PPA-Core/synth_graphs/<design_name>
```
