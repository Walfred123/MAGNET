# Configuration reference

## Layers and provenance

MAGNET resolves `configs/overall.yaml`, `configs/dataset/<dataset>.yaml`, and
`configs/model/<model>.yaml`, then applies each `--config` file from left to right, followed by
explicit CLI overrides. Every run writes the final merged object to `resolved_config.json`.

Two configuration families are deliberately separate:

- **Executable defaults:** `configs/model/MAGNET.yaml`.
- **Manuscript-facing profiles:** `configs/paper/`.

## Architecture and views

| Key | Type | Public default | Meaning |
|---|---|---:|---|
| `embedding_size` | int | 64 | shared latent dimension |
| `n_ui_layers` | int | 2 | LightGCN-style propagation depth |
| `view_mode` | `sv`/`dv` | `dv` | observed-only or observed+augmented behavior view |
| `aug_graph_source` | `magnet`/`soil` | `magnet` | augmented graph construction family |
| `aug_view_weight` | float [0,1] | 0.5 | augmented-view coefficient; observed uses `1-w` |
| `magnet_graph_k` | int | 20 | content neighbors per interacted item |
| `magnet_graph_r` | int | 200 | maximum induced candidates per user |
| `magnet_aug_graph_file` | path/null | null | explicit graph filename; otherwise derived from k/r |
| `num_experts` | int | 9 | number of structured experts |
| `router_top_k` | int | 4 | experts selected per interaction |

The executable defaults and paper DV profile use the same `k=20`, `r=200` graph setting.

## Evidence encoders

| Key | Values | Default | Meaning |
|---|---|---|---|
| `input_feature_l2` | bool | true | L2-normalize raw modality features before projection |
| `cue_normalization` | `none`, `input_l2`, `l2_all`, `l2_content`, `layernorm_all` | `l2_all` | calibration applied to routing/expert cues |
| `cue_encoder` | `linear`, `soil_graph`, `linear_graph`, `soil_full` | `linear` | content cue encoder family |
| `cue_graph_layers` | int | 1 | item cue graph propagation layers |
| `cue_user_pool` | `mean`, `symmetric`, `soil` | `mean` | training-history cue aggregation |
| `knn_k` | int | 10 | item-neighbor count in SOIL interest filenames |
| `knn_i` | int | dataset-specific | SOIL interest selection count |
| `knn_a` | int | dataset-specific | SOIL attractive graph parameter |

## Expert bank

| Key | Values | Default | Meaning |
|---|---|---|---|
| `template_mode` | `fixed`, `learnable`, `homogeneous` | `fixed` | fixed triplets, trainable triplets, or unstructured expert inputs |
| `template_bank` | `default`, `uniform`, JSON path | `default` | nine source triplets |
| `template_init_temperature` | positive float | 1.0 | temperature applied to initial triplets |
| `template_freeze_epochs` | int | 0 | initial epochs with learned triplets detached |
| `template_lr_scale` | float | 1.0 | gradient multiplier for learnable triplet logits |
| `template_adapt_strength` | float [0,1] | 1.0 | interpolation between canonical and learned triplets |
| `expert_head` | string | `scalar_mlp` | expert scoring/representation head |
| `dropout` | float | 0.2 | expert MLP dropout |
| `metric_score_scale` | float | 5.0 | fixed scale for cosine/metric heads |
| `anchor_content_scale` | float | 1.0 | content contribution in anchored heads |
| `lambda_template` | nonnegative float | 0.0 | template anchoring regularizer |

The paper path uses `scalar_mlp`. Compatibility and controlled-analysis heads are
`behavior_dot`, `soil_fusion_dot`, `dot`,
`dot_residual`, `hadamard_mlp`, `behavior_plus_scalar`, `behavior_plus_hadamard`,
`behavior_plus_dot`, `metric_expert`, `raw_metric_expert`, `diag_expert`, `anchored_dot`,
`anchored_metric`, `anchored_cosine`, `metric_vector`, `evidence_score`, `cosine_mix`,
`representation_moe`, and `anchored_representation_moe`.

## Router and progressive schedule

| Key | Values/default | Meaning |
|---|---|---|
| `router_use_modality` | true | include B/A/S user and item cues; false zero-masks A/S slots while retaining the same `6d -> E` gate |
| `routing_trigger` | `entropy` | trigger family (`entropy` or `mi`) |
| `trigger_unit` | `epoch` | update trigger state per step or epoch |
| `entropy_threshold` | 0.90 | normalized population entropy threshold |
| `mi_threshold` | 0.05 | normalized MI proxy threshold for MI-triggered runs |
| `mi_ema_beta` | 0.50 | MI exponential-moving-average coefficient |
| `trigger_window` | 4 | consecutive qualifying updates before stage transition |
| `min_stage1_epochs` | 10 | minimum coverage-stage duration (5% of 200 epochs) |
| `dense_stage1_forward` | true | evaluate dense expert mixture during stage 1 |
| `dense_stage2_forward` | false | normally use sparse Top-K after transition |
| `stage2_sparse_mode` | `renorm` | `renorm` or `mass_preserving` |
| `stage2_blend_epochs` | 0 | gradual dense-to-sparse transition duration |
| `stage2_global_lr_scale` | 1.0 | all-parameter LR multiplier at stage 2 |
| `stage2_router_lr_scale` | 1.0 | router gradient multiplier during stage 2 |

## Loss coefficients

| Key | Default | Term |
|---|---:|---|
| `lambda_routing` | 0.30 | fallback shared routing strength |
| `lambda_coverage` | 1.80 | stage-1 population coverage |
| `lambda_confidence` | null | legacy stage-2 confidence; null uses `lambda_routing` |
| `lambda_exploration` | 0.30 | early per-instance exploration |
| `lambda_stage2_mi` | 1.80 | MI specialization objective |
| `lambda_stage2_coverage` | 0.60 | stage-2 coverage guard |
| `stage2_objective` | `mi` | `legacy` or `mi` |
| `exploration_warmup_epochs` | 10 | duration of early exploration term |
| `lambda_cue_alignment` | 0.01 | symmetric view/cue InfoNCE |
| `cue_alignment_temperature` | 0.5 | InfoNCE temperature |
| `lambda_soil_cl1` | 0.0 | retained SOIL contrastive term 1 |
| `lambda_soil_cl2` | 0.0 | retained SOIL contrastive term 2 |

The paper profile encodes `lambda_r=0.30` and the stated ratio
`lambda_exp:lambda_cov:lambda_MI:lambda_guard = 1:6:6:2` as
`0.30:1.80:1.80:0.60`.

## Optimization and evaluation

| Key | Default | Meaning |
|---|---:|---|
| `learning_rate` | 0.001 | Adam learning rate |
| `weight_decay` | 2e-5 | optimizer L2 penalty |
| `train_batch_size` | 1024 | pairwise training batch size |
| `training_neg_sample_num` | 1 | negatives sampled per positive |
| `epochs` | 200 | maximum epochs |
| `eval_step` | 1 | validation interval in epochs |
| `stopping_step` | 5 | early-stopping patience |
| `valid_metric` | `NDCG@20` | checkpoint-selection metric |
| `metrics` | Recall, NDCG | evaluation metric families |
| `topk` | 10, 20 | full-sort cutoffs |
| `eval_batch_size` | 128 | user batch for evaluation |
| `eval_item_chunk_size` | 256 | item scoring chunk; candidate set is unchanged |
| `evaluate_test` | false | test once automatically after training |

## Run identity

| Key | Meaning |
|---|---|
| `config_id` | stable human-readable run identity |
| `seed` | one seed for `main.py`; use `--seed` to select from a multi-seed paper profile |
| `run_dir` | checkpoints and JSON artifact destination |
| `gpu_id` | selected visible CUDA device |
| `use_gpu` | allow CUDA if available |
| `log_environment_metadata` | opt-in logging of hostname and working directory; false by default |

Public configurations should use relative paths or CLI overrides. Absolute internal paths are
forbidden by the release validator.
