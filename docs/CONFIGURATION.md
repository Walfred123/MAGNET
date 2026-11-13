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
| `view_mode` | `sv`/`dv`/`overlay` | `dv` | observed-only or observed+augmented behavior view |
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
| `input_feature_l2` | bool | false | optional raw-feature preprocessing; disabled in the paper profiles |
| `cue_normalization` | `none`, `input_l2`, `l2_all`, `l2_content`, `layernorm_all` | `l2_all` | source calibration after projection and history pooling; `l2_all` uses epsilon `1e-8` |
| `cue_encoder` | `linear`, `soil_graph`, `linear_graph`, `soil_full` | `linear` | content cue encoder family |
| `cue_graph_layers` | int | 1 | item cue graph propagation layers |
| `cue_user_pool` | `mean`, `symmetric`, `soil` | `mean` | training-history cue aggregation |
| `knn_k` | int | 10 | item-neighbor count in SOIL interest filenames |
| `knn_i` | int | dataset-specific | SOIL interest selection count |
| `knn_a` | int | dataset-specific | SOIL attractive graph parameter |

The paper path passes supplied fixed features directly to their affine projections. Projected item
cues are pooled over each user's training history, and only then are the resulting B/A/S source
representations calibrated before template fusion. Router inputs receive a separate component-wise
normalization inside `Router.forward`.

## Expert bank

| Key | Values | Default | Meaning |
|---|---|---|---|
| `template_mode` | `fixed`, `learnable`, `homogeneous` | `fixed` | fixed triplets, trainable triplets, or uniform triplets with matched heads |
| `template_bank` | `default`, `uniform`, JSON path | `default` | nine source triplets |
| `template_init_temperature` | positive float | 1.0 | temperature applied to initial triplets |
| `template_freeze_epochs` | int | 0 | initial epochs with learned triplets detached |
| `template_lr_scale` | float | 1.0 | gradient multiplier for learnable triplet logits |
| `template_adapt_strength` | float [0,1] | 1.0 | interpolation between canonical and learned triplets |
| `expert_head` | string | `scalar_mlp` | expert scoring/representation head |
| `dropout` | float | 0.2 | expert MLP dropout |
| `metric_score_scale` | float | 5.0 | fixed scale for cosine/metric heads |
| `anchor_content_scale` | float | 1.0 | content contribution in anchored heads |
| `lambda_anchor` | nonnegative float | 0.0 | forward `KL(w_learn || w_0)` anchoring coefficient |

The paper path uses `scalar_mlp`. Compatibility and controlled-analysis heads are
`behavior_dot`, `soil_fusion_dot`, `dot`,
`dot_residual`, `hadamard_mlp`, `behavior_plus_scalar`, `behavior_plus_hadamard`,
`behavior_plus_dot`, `metric_expert`, `raw_metric_expert`, `diag_expert`, `anchored_dot`,
`anchored_metric`, `anchored_cosine`, `metric_vector`, `evidence_score`, `cosine_mix`,
`representation_moe`, and `anchored_representation_moe`.

## Router and progressive schedule

| Key | Values/default | Meaning |
|---|---|---|
| `router_use_modality` | true | include B/A/S user and item cues; false zero-masks A/S slots while retaining the same `6d -> E` gate shape and parameter count |
| `entropy_threshold` | 0.90 | normalized population entropy threshold |
| `trigger_window` | 4 | consecutive qualifying optimization steps before the one-way transition; Stage 2 starts on the following step |
| `exploration_fraction` | 0.05 | fraction of the fixed maximum update budget used by the Stage-1 exploration term |
| `dense_stage1_forward` | false | compatibility option for representation-level analysis heads; the paper scalar heads remain sparse |
| `dense_stage2_forward` | false | compatibility option for representation-level analysis heads; the paper scalar heads remain sparse |
| `stage2_sparse_mode` | `renorm` | `renorm` or `mass_preserving` |
| `stage2_blend_epochs` | 0 | gradual dense-to-sparse transition duration |
| `stage2_global_lr_scale` | 1.0 | all-parameter LR multiplier at stage 2 |
| `stage2_router_lr_scale` | 1.0 | router gradient multiplier during stage 2 |

The schedule is optimization-step based and has no minimum Stage-1 duration. The fourth
consecutive qualifying step completes under Stage 1; `post_optimization_step` activates Stage 2
for the following update. The exploration length is
`floor(exploration_fraction * max_optimization_updates)` and affects only the transient Stage-1
exploration term.

## Loss coefficients

| Key | Default | Term |
|---|---:|---|
| `lambda_routing` | 0.30 | shared routing strength; null component coefficients derive from ratio 1:6:6:2 |
| `lambda_coverage` | 1.80 | stage-1 population coverage |
| `lambda_confidence` | null | legacy stage-2 confidence; null uses `lambda_routing` |
| `lambda_exploration` | 0.30 | early per-instance exploration |
| `lambda_stage2_mi` | 1.80 | MI specialization objective |
| `lambda_stage2_coverage` | 0.60 | stage-2 coverage guard |
| `stage2_objective` | `mi` | `legacy` or `mi` |
| `lambda_view_contrast` | 0.01 | symmetric InfoNCE between observed- and augmented-view representations; zero for SV |
| `view_contrast_temperature` | 0.5 | structural-view InfoNCE temperature |
| `lambda_soil_cl1` | 0.0 | retained SOIL contrastive term 1 |
| `lambda_soil_cl2` | 0.0 | retained SOIL contrastive term 2 |

The paper profile encodes `lambda_r=0.30` and the stated ratio
`lambda_exp:lambda_cov:lambda_MI:lambda_guard = 1:6:6:2` as
`0.30:1.80:1.80:0.60`.

## Optimization and evaluation

| Key | Default | Meaning |
|---|---:|---|
| `learning_rate` | 0.001 | Adam learning rate |
| `weight_decay` | 2e-5 | MAGNET explicit lambda * squared parameter norm; no additional optimizer decay |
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

## Final-paper controls and diagnostics

`routing_schedule` defaults to `entropy`; alternatives are `fixed_midpoint`,
`coverage_only`, `instance_only`, and `single_stage`. `stage2_objective` also
accepts `population` and `instance` for the Table 11 controls.

The four component routing coefficients default to null in YAML and resolve
inside the model to 1, 6, 6, and 2 times `lambda_routing`, respectively. Explicit
component overrides, including zero, take precedence. Paper profiles leave these
components unset so a strength sweep actually changes the full objective.

`train_drop_last=true` keeps full-size training updates.
`negative_sampling_catalog=all` samples uniformly outside each user's training
history over the full catalog. `profile_warmup_epochs=1` excludes the first epoch
from reported mean training time; an empty post-warm-up window is reported as null.
`graph_filtering=unfiltered` requires a graph built with `--unfiltered`; otherwise
the default is `top_r`. See [the alignment record](FINAL_PAPER_ALIGNMENT.md).
