# MAGNET

**Modality-Guided Mixture of Structured Experts with Entropy-Triggered Routing for Multimodal Recommendation**

MAGNET is a multimodal recommender that combines a behavior graph, visual and textual cues,
and an interaction-conditioned sparse mixture of structured experts. The expert bank is organized
as three anchor sources—behavior (B), appearance (A), and semantics (S)—times three expert
types—dominant, balanced, and complementary. A progressive router first promotes population-level
coverage and then allows interaction-level specialization.

This repository provides the MAGNET implementation, configuration system, graph construction,
training and evaluation pipeline, reproduction utilities, and paper-to-code documentation.
Raw datasets remain at their official distribution sites. Checkpoints and historical training logs
are not required by the implementation and are not included.

## Release status

Version 1.0.0 aligns the executable paper profiles with the final TOIS manuscript.
See [the final-paper alignment record](docs/FINAL_PAPER_ALIGNMENT.md) for checked definitions,
control configurations, behavior changes, and the scope of numerical verification.


- Core MAGNET model, SOIL baseline, trainer, fixed-split loader, full-sort evaluator: included.
- Train-only MAGNET and SOIL graph builders: included.
- Repeated-run launcher and checkpoint evaluator: included.
- Paper-facing DV/SV configurations and expert, schedule, entropy and overlay control overrides: included.
- Dataset adapters: Baby, Sports, Clothing, Electronics (`elec`), and MicroLens-100K
  (`microlens`).
- Historical logs, run registries, raw datasets, and checkpoints: not redistributed.
- MicroLens-100K normalization, statistics check, graph construction, and repeated-run commands:
  included.
- Current release: behavioral tests and a two-epoch synthetic CPU run passed, including dual-view
  training, validation-selected checkpointing, and test evaluation. The earlier CUDA smoke tested
  an older commit; current real-dataset accuracy and CUDA timings remain unverified. See
  [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md).

## Method at a glance

For each user–item pair, MAGNET constructs six evidence vectors:

```text
[behavior_user, behavior_item,
 appearance_user, appearance_item,
 semantics_user, semantics_item]
```

The behavior representation is obtained from shallow LightGCN-style propagation. In dual-view
mode, the observed interaction graph and a train-only, content-induced graph are encoded
separately and fused. User-side content cues are induced only from the user's training history.

Each structured expert has a source-composition template over `[B, A, S]`. The default bank has
nine experts:

```text
B_Dom  B_Bal  B_Com
A_Dom  A_Bal  A_Com
S_Dom  S_Bal  S_Com
```

The router produces a dense distribution over all experts, selects Top-K experts per interaction,
and directly aggregates their scalar scores in the paper-facing profile. Training combines BPR ranking with routing,
optional forward-KL template anchoring, structural-view contrast, and an explicit all-parameter L2 term.
SOIL-style contrastive terms are compatibility options disabled in the paper profiles. Routing
diagnostics—including normalized coverage entropy, per-instance entropy, mutual-information
proxy, expert usage, and routed mass—are exported after every epoch.

Update-level and stage-level positive-event diagnostics are also written for the final-paper routing analyses.

See [`docs/PAPER_CODE_MAP.md`](docs/PAPER_CODE_MAP.md) for the formula-to-code map and
[`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) for every public parameter.

## Paper protocol

The paper profiles encode the complete primary setting: latent dimension 64, two propagation
layers, nine experts with Top-4 routing, graph parameters `k=20` and `r=200`, dropout 0.2,
Adam with learning rate `1e-3` and explicit L2 coefficient `2e-5`, batch size 1024, uniform 1:1 negative
sampling, at most 200 epochs, and validation-NDCG@20 early stopping with patience 5. Evaluation
is full-sort Recall/NDCG at 10 and 20.

The canonical expert bank uses `alpha=0.6`, `beta=0.2`, `delta=0.5`, and `xi=0.1` (named `epsilon` in the legacy template-bank filename).
The routing schedule evaluates normalized coverage at every optimization step and switches after
four consecutive qualifying Stage-1 steps; the fourth step remains in Stage 1 and Stage 2 begins
on the next step. The transient exploration window is
`floor(0.05 * maximum_optimization_updates)` and does not impose a minimum Stage-1 duration.
The shared strength is `lambda_r=0.30`, with
`lambda_exp:lambda_cov:lambda_MI:lambda_guard = 1:6:6:2`. The structural-view contrast
coefficient and temperature are 0.01 and 0.5. Main results use the fixed split and matched seeds
`9, 672, 5368, 12784, 2025`.

## Repository layout

```text
MAGNET-release/
├── main.py                         # training entry point
├── models/
│   ├── magnet.py                   # expert bank, router, views, losses, diagnostics
│   └── soil.py                     # retained upstream-compatible baseline
├── common/
│   └── trainer.py                  # optimization, early stopping, checkpoints, artifacts
├── utils/                          # config, dataset, loaders, metrics, evaluator
├── configs/
│   ├── overall.yaml                # public machine-independent defaults
│   ├── model/                      # model defaults
│   ├── dataset/                    # dataset schemas
│   ├── paper/                      # manuscript-facing DV/SV profiles
│   └── ablations/                  # composable one-factor overrides
├── scripts/
│   ├── build_magnet_aug_graph.py   # train-only content-induced view
│   ├── build_soil_*_chunked.py     # SOIL-compatible graph builders
│   ├── run_repeated.py             # dataset × seed launcher
│   ├── aggregate_results.py        # mean/std aggregation for new public runs
│   ├── export_table.py             # Markdown/LaTeX table generation
│   ├── audit_parameters.py         # instantiated efficiency-table parameter audit
│   ├── prepare_microlens.py        # public MicroLens format/statistics check
│   └── inspect_dataset.py          # read-only data contract check
├── tools/evaluate_best_once.py     # one-time checkpoint evaluation
├── manifests/                      # reproduction and dataset checksum contracts
├── tests/                           # release and configuration tests
└── docs/                            # data, configs, reproduction, provenance
```

## Installation

### Conda with CUDA 11.8

```bash
conda env create -f environment.yml
conda activate magnet
```

### Existing Python environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The release targets Python 3.10 and PyTorch 2.1–2.5, with NumPy below 2.0.

## Data preparation

The MMRec data page links the processed
[Amazon Baby/Sports/Electronics package](https://drive.google.com/drive/folders/13cBy1EA_saTUuXxVllKgtfci2A09jyaG)
with fixed interactions and image/text features. Clothing follows the same MMRec file contract.
Place each dataset under `data/<dataset>/`. For Baby:

```text
data/baby/
├── baby.inter
├── image_feat.npy
└── text_feat.npy
```

The tab-separated interaction file must contain:

| Column | Meaning |
|---|---|
| `userID` | contiguous zero-based user id |
| `itemID` | contiguous zero-based item id |
| `timestamp` | interaction timestamp |
| `x_label` | fixed split: `0=train`, `1=validation`, `2=test` |

Validate a dataset without modifying it:

```bash
python scripts/inspect_dataset.py \
  --data-dir data/baby \
  --inter-file baby.inter
```

Detailed filenames and leakage checks are in [`docs/DATA.md`](docs/DATA.md).

### MicroLens-100K

Download MicroLens-100K from the
[official MicroLens release](https://github.com/westlake-repl/MicroLens) or the
[MMRec-compatible distribution](https://github.com/enoche/MMRec/tree/master/data). The release
contains the public interaction file and extracted cover-image/title features used by the paper.
Normalize the downloaded filenames and verify the paper statistics in one command:

```bash
python scripts/prepare_microlens.py \
  --source-inter downloads/microlens.inter \
  --image-features downloads/image_feat.npy \
  --text-features downloads/text_feat.npy \
  --output-dir data/microlens
```

The check expects 100,000 users, 19,738 items, and 719,405 interactions, with the shared fixed
`x_label` split. It does not create a new random split or alter the released feature values.

## Build the augmented view

The manuscript-facing graph uses `k=20` item neighbors and up to `r=200` induced candidates per
user. Only `x_label=0` interactions are used as history:

```bash
python scripts/build_magnet_aug_graph.py \
  --data-dir data/baby \
  --inter-file baby.inter \
  --k 20 \
  --r 200 \
  --output data/baby/magnet_aug_k20_r200.pt
```

The output contains the sparse graph and a metadata record certifying the train-only split.

## Inspect the resolved configuration

Configuration layers are merged as follows:

```text
CLI > later --config files > earlier --config files
    > model YAML > dataset YAML > overall YAML
```

Print the complete configuration without loading data:

```bash
python main.py \
  --model MAGNET \
  --dataset baby \
  --config configs/paper/magnet_dv.json \
  --data-root data \
  --run-dir runs/demo/baby \
  --print-config
```

Multiple overrides can be composed:

```bash
python main.py -m MAGNET -d baby \
  --config configs/paper/magnet_dv.json \
  --config configs/ablations/behavior_only_router.json \
  --seed 2025 \
  --run-dir runs/ablations/behavior_only_router
```

## Train one run

```bash
python main.py \
  --model MAGNET \
  --dataset baby \
  --config configs/paper/magnet_dv.json \
  --data-root data \
  --run-dir runs/paper/baby/seed_2025 \
  --seed 2025 \
  --gpu-id 0
```

The paper profile selects `best.pt` on validation and leaves test evaluation to the separate
checkpoint command below. For a two-epoch DV execution check, follow
[`docs/REPRODUCTION.md`](docs/REPRODUCTION.md#level-2-bounded-dual-view-smoke-run).

The run directory contains:

```text
resolved_config.json    complete merged configuration
best.pt                 validation-selected checkpoint
latest.pt               most recent checkpoint
history.json            validation trajectory
epoch_trace.json        routing and timing diagnostics by epoch
learned_templates.json  template weights and drift diagnostics
timing.json              training/evaluation time and peak GPU memory
summary.json             validation and optional test result
```

## Run the repeated protocol

First generate and inspect the run plan:

```bash
python scripts/run_repeated.py \
  --config configs/paper/magnet_dv.json \
  --datasets baby sports clothing elec microlens \
  --seeds 9,672,5368,12784,2025 \
  --gpu-ids 0 \
  --run-root runs/paper/magnet_dv
```

Add `--execute --evaluate-test` only after checking the generated `run_plan.json`:

```bash
python scripts/run_repeated.py \
  --config configs/paper/magnet_dv.json \
  --datasets baby sports clothing elec microlens \
  --seeds 9,672,5368,12784,2025 \
  --gpu-ids 0 \
  --run-root runs/paper/magnet_dv \
  --execute --evaluate-test
```

Aggregate tested runs:

```bash
python scripts/aggregate_results.py \
  --run-root runs/paper/magnet_dv \
  --output runs/paper/magnet_dv/aggregate.json
```

The aggregator reports arithmetic means and sample standard deviations (`n-1`). Missing tests
remain missing; they are never filled from validation metrics.

Render the aggregate as Markdown and LaTeX:

```bash
python scripts/export_table.py \
  --aggregate runs/paper/magnet_dv/aggregate.json \
  --output-prefix runs/paper/magnet_dv/table
```

## Evaluate a retained checkpoint once

```bash
python -m tools.evaluate_best_once \
  --dataset baby \
  --config runs/paper/baby/seed_2025/resolved_config.json \
  --run-dir runs/paper/baby/seed_2025
```

The tool writes `test_once.json`, including metric values, elapsed test time, and SHA-256 hashes
for the checkpoint and configuration. If `test_once.json` already exists, it is printed rather than
overwritten.

## Configuration profiles

- `configs/paper/magnet_dv.json`: manuscript-facing dual-view profile.
- `configs/paper/magnet_sv.json`: single-view control with the same expert/router settings.
- `configs/ablations/behavior_only_router.json`: zero-masks modality cues while retaining the
  same `6d -> E` gate architecture and parameter count.
- `configs/ablations/homogeneous_experts.json`: uniform triplets with the same branch heads.
- `configs/ablations/free_learnable_templates.json`: unconstrained learnable triplets.
- `configs/ablations/anchored_learnable_templates.json`: learnable triplets with forward-KL
  anchoring at coefficient 0.05.
- `configs/ablations/uniform_templates.json`: uniform source mixtures.

The embedded `default` template bank and the paper template JSON encode the same canonical
`alpha=0.6`, `beta=0.2`, `delta=0.5`, `xi=0.1` (named `epsilon` in the legacy template-bank filename) bank.

## Audit trainable parameters

Table-facing parameter counts are generated from instantiated models and include only tensors with
`requires_grad=True`. Frozen feature tensors and sparse graph buffers are excluded. Audit SOIL,
MAGNET-SV, and MAGNET-DV together with:

```bash
python scripts/audit_parameters.py \
  --data-root data \
  --datasets baby elec \
  --methods soil magnet_sv magnet_dv \
  --gpu-id 0 \
  --output runs/parameter_audit/table11_parameters.json
```

The command fails if the SV and DV trainable parameter signatures differ. The exact definition,
module-level formulas, and paper reference counts are documented in
[`docs/PARAMETER_ACCOUNTING.md`](docs/PARAMETER_ACCOUNTING.md).

## Reproducibility and public-release boundary

This repository distinguishes two release layers:

1. **Executable defaults:** stable defaults in `configs/model/` and `configs/overall.yaml`.
2. **Paper-facing profiles:** manuscript settings encoded under `configs/paper/`.

Results produced by public runs remain local under `runs/` and can be aggregated with the included
scripts. Historical internal logs and run registries are not part of the public release.

## Verification

Run the release contract tests without downloading data:

```bash
PYTHONPYCACHEPREFIX=/tmp/magnet-pycache python -m compileall -q .
PYTHONPYCACHEPREFIX=/tmp/magnet-pycache python -m unittest discover -s tests -v
python scripts/validate_release.py
```

GPU/data-dependent numerical reproduction is a separate acceptance step described in
[`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

## Acknowledgements and license

The execution stack follows SOIL and the MMRec/MGCN research-code ecosystem. MAGNET adds the
structured expert bank, interaction-conditioned router, progressive routing objectives, dual-view
handling, diagnostics, and release tooling. Exact attribution is documented in
[`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md).

This repository is distributed under the GNU General Public License v3.0. See [`LICENSE`](LICENSE).
