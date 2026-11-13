# Paper-to-code map

This map is intended for reviewers, maintainers, and automated code readers. Line numbers are not
used because they drift; symbols are mapped to stable classes and methods.

| Manuscript concept | Implementation | Configuration / artifact |
|---|---|---|
| Observed interaction graph | `MAGNET._normalized_bipartite_adj` | fixed split in `configs/dataset/*.yaml` |
| Content-induced candidate graph | `scripts/build_magnet_aug_graph.py` | `magnet_graph_k`, `magnet_graph_r` |
| Shallow structural propagation | `MAGNET.encode` | `embedding_size`, `n_ui_layers` |
| Single/dual view | `MAGNET.encode` | `view_mode`, `aug_view_weight` |
| Item modality projections | `MAGNET.image_projection`, `text_projection` | `cue_encoder` |
| History-induced user cues | `MAGNET._row_normalized_user_item` | `cue_user_pool` |
| Source calibration | `MAGNET.encode` | `cue_normalization` |
| Canonical 3×3 templates | `TEMPLATE_NAMES`, `MAGNET._load_template_bank` | `template_bank` |
| Fixed/learnable/homogeneous experts | `TripletExpert` | `template_mode` |
| Interaction-conditioned router | `Router.forward` | `router_use_modality`, `router_top_k`; behavior-only zero-masks A/S slots while retaining the `6d -> E` gate shape and parameter count |
| Sparse expert aggregation | `MAGNET._pair_scores` | `expert_head`, `stage2_sparse_mode` |
| Pairwise ranking objective | `MAGNET.calculate_loss` | negative sampling in `overall.yaml` |
| Coverage and specialization losses | `MAGNET._routing_loss` | `lambda_*`, `stage2_objective` |
| Step-level entropy transition | `MAGNET.post_optimization_step` | `entropy_threshold`, `trigger_window` |
| Forward-KL template anchoring | `TripletExpert.kl_to_template` | `lambda_anchor` |
| Structural-view contrast | `MAGNET._symmetric_info_nce` | `lambda_view_contrast`, `view_contrast_temperature` |
| Validation-selected checkpoint | `MagnetTrainer.fit` | `valid_metric`, `stopping_step` |
| Test-once evaluation | `tools/evaluate_best_once.py` | `test_once.json` |
| Routing interpretability | `MAGNET.epoch_diagnostics` | `epoch_trace.json`, `routing_updates.jsonl`, `routing_stages.json`, `routing_summary.json` |
| Template interpretability | `MAGNET.template_diagnostics` | `learned_templates.json` |
| Repeated runs | `scripts/run_repeated.py` | dataset × seed `run_plan.json` |
| Mean/std table inputs | `scripts/aggregate_results.py` | aggregate JSON/CSV |
| Trainable-parameter accounting | `scripts/audit_parameters.py` | instance-level JSON and SV/DV signature check |

## Configuration layers

- `configs/paper/` encodes manuscript-facing settings.
- `configs/model/MAGNET.yaml` is the public executable default.
- New runs write their complete resolved configuration and metrics under the user-selected
  `run_dir`; historical internal run registries are not distributed.

Final-paper source/verification scope is recorded in [FINAL_PAPER_ALIGNMENT.md](FINAL_PAPER_ALIGNMENT.md).
