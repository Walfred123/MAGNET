## MAGNET: Modality-Guided Mixture of Graph Experts with Progressive Routing

This repository contains the MAGNET code path for multimodal recommendation.

### Paper
- Title: Modality-Guided Mixture of Graph Experts with Progressive Routing for Multimodal Recommendation
- Authors: Ji Dai, Quan Fang, Jun Hu
- Year: 2025
- Manuscript file: provided separately in this project context

## Method Summary

MAGNET addresses multimodal fusion in recommendation with three coupled components:

1. Dual-view structural backbone
- Base user-item graph: `G_UI`
- Augmented view: `G_UIG` (adds content-induced candidate edges)
- Shallow LightGCN propagation on each view, then fused behavior embeddings.

2. Triplet-template Mixture-of-Experts (MoE)
- Three evidence sources: Behavior (B), Appearance (A), Semantics (S)
- Expert pool is structured as `3 anchors x 3 types = 9 experts`
- Expert types: Dominant / Balanced / Complementary
- Interaction-wise sparse routing with Top-K activation.

3. Entropy-triggered progressive routing
- Stage 1 (coverage): encourage broad expert utilization
- Stage 2 (confidence): sharpen per-instance routing
- Stage switch is triggered by routing entropy statistics.

## Training Objective

MAGNET optimizes pairwise ranking with routing regularization:

`L = L_BPR + lambda_ctr * L_ctr + lambda_cov * L_cov + lambda_conf * L_conf + lambda * ||Theta||^2`

- `L_BPR`: pairwise ranking loss
- `L_ctr`: optional dual-view contrastive alignment (InfoNCE)
- `L_cov`: batch-level coverage regularizer (stage 1)
- `L_conf`: instance-level confidence regularizer (stage 2)

## Experimental Protocol (Paper)

- Datasets: Baby, Sports, Clothing, Electronics
- Preprocessing: keep users with at least 4 interactions; convert to implicit feedback
- Split: 8:1:1 (train/valid/test)
- Fixed seeds: `{9, 672, 5368, 12784, 2023}`
- Metrics: Recall@{10,20}, NDCG@{10,20}
- Negative sampling: 1:1 (one negative per positive)

Paper default configuration highlights:
- Default view: Dual-view (DV), with SV as ablation
- Embedding size: 64
- GNN layers per view: 2
- Experts: 9
- Top-K routing: 2
- Triplet template parameters: dominant=0.6, balanced=0.2, complementary=0.6
- Entropy threshold `H*`: typically 0.87-0.90 (normalized entropy in paper definition)
- Trigger window `W`: typically 3-6

## Repository Layout

- `models/magnet.py`: MAGNET model
- `models/magnet_components.py`: router, expert bank, sparse aggregator, routing stats
- `configs/model/MAGNET.yaml`: model/routing hyperparameters
- `configs/dataset/*.yaml`: dataset-specific paths and fields
- `common/trainer.py`: training loop and routing stats logging
- `main.py`: entry point

## Dataset Availability In This Repo

Paper reports four datasets. Current config files include:
- `baby`
- `sports`
- `clothing`

`electronics` is reported in the paper but not configured in this repository by default.
To add it, create `configs/dataset/electronics.yaml` and provide data under `data/electronics/`
with the same schema as existing datasets.

## Requirements

- Python 3.7.11
- PyTorch 1.11.0
- numpy 1.21.5

Create environment:

```bash
conda env create -f environment.yml
```

## Run

Single dataset:

```bash
python main.py -m MAGNET -d baby
```

Batch run:

```bash
bash train.sh
```

## Key Hyperparameters

Current default values in `configs/model/MAGNET.yaml`:

- `embedding_size: 64`
- `n_ui_layers: 2`
- `num_experts: 9`
- `topk_experts: 2`
- `lambda_route: 0.05`
- `route_stage_init: coverage`
- `entropy_threshold: 1.8`
- `neff_threshold: 5.5`
- `patience_steps: 10`

## Logging

`common/trainer.py` reports routing diagnostics each epoch:

- `rank_loss`, `route_loss`
- `stage`, entropy `H`, effective experts `N_eff`
- expert usage distribution (`get_route_stats`)

## Notes

- The repository is cleaned to MAGNET-only paths and configs.
- For strict one-to-one paper reproduction (all datasets, all ablations), align dataset splits and
  hyperparameters to the manuscript settings and add missing dataset/config entries as needed.
