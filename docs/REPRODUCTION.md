# Reproduction guide

## Level 0: release integrity

No dataset or GPU is required:

```bash
PYTHONPYCACHEPREFIX=/tmp/magnet-pycache python -m compileall -q .
PYTHONPYCACHEPREFIX=/tmp/magnet-pycache python -m unittest discover -s tests -v
python scripts/validate_release.py
python main.py --help
python scripts/run_repeated.py --help
python scripts/prepare_microlens.py --help
python scripts/aggregate_results.py --help
```

This level checks syntax, configuration contracts, documentation, and the absence of
public-release forbidden paths/files.

## Level 1: data and graph integrity

For each dataset:

1. Run `scripts/inspect_dataset.py`.
2. Build required graphs from training-only interactions.
3. Confirm graph metadata and node shape.
4. Keep generated tensors outside version control.

For the paper-facing MAGNET graph:

```bash
python scripts/build_magnet_aug_graph.py \
  --data-dir data/baby --inter-file baby.inter \
  --k 20 --r 200 \
  --output data/baby/magnet_aug_k20_r200.pt
```

## Level 2: bounded dual-view smoke run

This real-Baby procedure in a clean environment remains pending. A synthetic CUDA functional
smoke has passed the training, validation, checkpoint, and independent-test chain; see
[`RELEASE_CHECKLIST.md`](RELEASE_CHECKLIST.md) for its scope and runtime.

Start from a fresh clone and install the declared Linux/CUDA environment:

```bash
git clone https://github.com/jidaivita/MAGNET.git MAGNET-smoke
cd MAGNET-smoke
conda env create --name magnet-smoke --file environment.yml
conda activate magnet-smoke
```

Use a new clone directory and environment name for each clean-environment verification. Supply
the original processed Baby files as described in [`DATA.md`](DATA.md), then run Level 0 and the
data checks below. Keep the full dataset and supplied split; do not filter or resplit for this run.

```bash
test ! -e runs/smoke/baby_dv_s9
mkdir -p runs/smoke/baby_dv_s9
git rev-parse HEAD > runs/smoke/baby_dv_s9/code_commit.txt
python --version > runs/smoke/baby_dv_s9/python_version.txt
python -m pip freeze > runs/smoke/baby_dv_s9/packages.txt
nvidia-smi > runs/smoke/baby_dv_s9/gpu_environment.txt
sha256sum data/baby/baby.inter data/baby/image_feat.npy data/baby/text_feat.npy \
  > runs/smoke/baby_dv_s9/dataset.sha256

python scripts/inspect_dataset.py --data-dir data/baby --inter-file baby.inter \
  > runs/smoke/baby_dv_s9/dataset_report.json
python scripts/build_magnet_aug_graph.py \
  --data-dir data/baby --inter-file baby.inter --k 20 --r 200 \
  --output data/baby/magnet_aug_k20_r200.pt
sha256sum data/baby/magnet_aug_k20_r200.pt \
  > runs/smoke/baby_dv_s9/graph.sha256

python main.py --model MAGNET --dataset baby \
  --config configs/paper/magnet_dv.json \
  --config configs/smoke/baby_dv.json \
  --data-root data --run-dir runs/smoke/baby_dv_s9 --gpu-id 0

test -s runs/smoke/baby_dv_s9/best.pt
test ! -e runs/smoke/baby_dv_s9/test_once.json
python -m tools.evaluate_best_once --dataset baby \
  --config runs/smoke/baby_dv_s9/resolved_config.json \
  --run-dir runs/smoke/baby_dv_s9 --gpu-id 0
sha256sum --check runs/smoke/baby_dv_s9/dataset.sha256
```

Run these commands in order and stop if any command fails. The smoke override changes only the
run identity, seed (9), epoch budget (2), validation interval (every epoch), and test timing
(`evaluate_test=false`). The paper profile retains dual-view encoding and all model, graph, and
loss settings. Test evaluation is performed by the separate process after validation selects
`best.pt`; do not add `--evaluate-test` to training or reuse an existing run directory.

Acceptance requires:

- The real Baby inspection reports 19,445 users, 7,050 items, 160,792 interactions, feature shapes
  `[7050, 4096]` and `[7050, 384]`, and `min_interactions_per_user >= 4`.
- Graph metadata reports `split="x_label=0 only"`, `k=20`, `r=200`, and a sparse graph shape of
  `[26495, 26495]`; the original interaction and feature hashes remain unchanged.
- Forward scores, loss, and gradients are finite, with an observed optimizer parameter update.
  Retain a batch-level numerical-check receipt; completed training alone does not certify all
  gradient values. This check is separate from the full-data two-epoch validation trajectory.
- `history.json` contains both validation events. `best.pt` and `summary.json.best_valid` agree
  with the selected history row. History/checkpoint epochs are zero based; `test_once.json`
  reports the selected epoch using one-based numbering.
- `summary.json.test` is empty after training. The independent evaluator creates a new
  `test_once.json` with finite metrics and hashes matching this run's checkpoint and resolved
  configuration. An existing test artifact is a cached result, not a new test execution.

Retain the commit, environment, commands, configuration, data/graph identities, numerical-check
receipt, checkpoint hash, and test artifact with the run. Keep private paths, data, checkpoints,
and full logs out of version control. Two-epoch results verify execution only; they are not the
paper's converged results.

## Level 3: one complete validation-selected run

Run one dataset and one seed without smoke overrides. Inspect:

- `resolved_config.json` contains only public paths;
- `history.json` identifies exactly one best checkpoint trajectory;
- `summary.json.best_valid` matches the best history row;
- `test_once.json` is produced only after checkpoint selection;
- template weights sum to one where applicable;
- expert routed mass sums to one up to floating-point tolerance.

## Level 4: repeated protocol

Use `scripts/run_repeated.py` to create the five-dataset × seed matrix. The recommended workflow
is plan first, execute second. Never choose seeds by test performance. Aggregate only completed
test artifacts with `scripts/aggregate_results.py`.

## Result identity

A result is reproducible only when the following tuple is available:

```text
(code commit, dataset/split identity, feature identity, resolved config,
 seed, validation-selected checkpoint hash, test metric artifact)
```

The public repository does not distribute historical logs, internal run registries, raw data, or
checkpoint binaries. A clean run produces this identity tuple locally from the released code.
