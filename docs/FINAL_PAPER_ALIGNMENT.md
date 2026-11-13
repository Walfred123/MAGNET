# Final-paper implementation alignment

Reference: the 37-page camera-ready PDF at manuscript commit `3bb8fd7`, dated
2026-11-13. The exact PDF SHA-256 is recorded in `manifests/reproduction.json`.
This source release implements that specification; it does not replace the paper's
recorded experiments with newly generated or hard-coded results.

## Implemented contract

| Paper definition | Executable path / check |
|---|---|
| Train-only top-k content candidates, cosine-sum ranking, top-r filtering | `build_magnet_aug_graph.py`; k=20, r=200; `--unfiltered` for the unfiltered overlay |
| Shared ID embeddings, two full-neighborhood LightGCN layers, layer mean, fixed view mean | `MAGNET.encode`; DV and SV retain the same trainable architecture |
| Affine B/A/S projections, training-history mean before calibration | `MAGNET.encode`; no additional raw-feature normalization |
| Source calibration and independent router-slot normalization | `_source_calibrate` and `Router.forward`; the gate receives the uncalibrated projected/pool outputs, separately from calibrated expert inputs |
| Nine canonical templates, permutations, scalar expert heads, sparse Top-4 renormalization | `DEFAULT_TEMPLATES`, `TripletExpert`, `MAGNET._pair_scores` |
| Forward KL anchoring | `TripletExpert.kl_to_template`; anchored coefficient 0.05 |
| Positive-only dense entropy and actual sparse slot shares | `calculate_loss`, `routing_updates.jsonl`, `routing_stages.json`; negatives affect BPR only |
| Four consecutive qualifying updates; next-update one-way switch | `post_optimization_step`; early stopping never redefines the preset update budget |
| Routing strength ratio 1:6:6:2 | Coefficients derive from `lambda_routing`; explicit overrides are reserved for controls |
| Symmetric user/item view contrast, temperature 0.5 and coefficient 0.01 | `_symmetric_info_nce`, `calculate_loss`; disabled for single-graph profiles |
| Full objective lambda times squared norm of all trainable parameters | Explicit loss term, coefficient 2e-5; optimizer weight decay is zero to avoid double counting |
| Full 1,024-positive batches, 1:1 uniform negatives outside training history | `TrainDataLoader`; training remainder dropped after shuffling, negatives sampled from the item catalog |
| Best validation NDCG@20, patience 5 | Five consecutive non-improvements; unrounded metrics used for selection and seed aggregation |
| Full-sort validation/test ranking, train-only masking | Shared evaluator; validation targets remain candidates at test time |
| Training-only peak allocated memory and post-warm-up epoch time | `MagnetTrainer`; one warm-up epoch by default, explicit count in timing artifact |

## Control configurations

Apply these JSON overrides after `configs/paper/magnet_dv.json`, as with the
existing expert-template controls:

- Table 8: `without_routing_regularizers`, `without_scale_calibration`,
  `without_view_contrast`, `fixed_step_switch`, `coverage_stage_only`,
  `instance_sharpening_from_initialization`, and `free_learnable_templates`.
- Figure 6(b): `fixed_step_switch`, `hard_fixed_step`, `single_stage_entropy`,
  `entropy_triggered_no_exploration`, and the unchanged full profile.
- Table 11: `population_entropy_proxy`, `stage2_instance_entropy_only`,
  `two_entropies_no_guard`, and the full profile.
- Structural comparisons: the SV profile, `filtered_overlay`, `unfiltered_overlay`,
  and the DV profile. The unfiltered graph must be built separately with
  `--unfiltered --output data/<dataset>/magnet_aug_k20_unfiltered.pt`.

The midpoint is floor(T/2), and Stage 2 starts at the following update. A run may
stop before this boundary. The exporter records the last executed update and the
selected checkpoint's update/stage rather than claiming that every control
necessarily completed both stages.

## Routing artifact definitions

`routing_updates.jsonl` contains one record per executed optimizer update: stage
used by that update, positive event count, H_cov, H_inst, C_conc, M3, Lmax and
Top1-Top2 gap. `routing_summary.json` includes the first updates and the mean of
per-update diagnostics in the final 10% of executed updates. Lmax is maximized
within each update before averaging.

`routing_stages.json` counts positive routing events and Top-K selections across
the entire executed trajectory, separately for each stage. Slot shares equal
c_e/(K*N); they are not dense routing mass. Normalize within each run/stage before
computing cross-seed means and sample standard deviations. These artifacts are
saved before restoring the validation-selected checkpoint. The summary separately
reports selected-checkpoint identity and final-trajectory diagnostics.

## Validation and provenance

All 33 automated tests passed on 2026-11-13 (Python 3.12, PyTorch 2.5.1, CPU).
The automated suite checks the equations numerically, sparse aggregation,
coefficient scaling, counter reset and next-update switching, midpoint and
coverage-only schedules, positive-only stage counts, KL direction, InfoNCE scaling,
all-parameter L2, independent raw router inputs, early stopping, and late-window
aggregation. A two-epoch CPU synthetic DV run exercises graph construction,
training, checkpoint selection and full-sort test evaluation (64 users, 64 items,
1,024 synthetic training edges, batch size 128, 16 executed updates). Both overlay
controls also passed graph-backed forward/backward checks. Synthetic tests do
not establish benchmark accuracy or RTX 4090 efficiency.

The repository does not contain historical five-seed training logs or checkpoints.
The historical paper table values, Figure 7 threshold-trajectory identities and
hardware timings have not been remeasured in this source-alignment pass. The
non-MoE fusion control's exact head architecture, external baseline implementations,
and post-hoc probe, bucket and visualization exporters are not fully specified or
included here; no replacement architecture or claimed reproduction is invented.
The release manifest and paper-code map describe executable coverage, not a claim
that every paper experiment has been independently reproduced.
