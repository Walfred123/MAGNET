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

## Level 2: bounded smoke run

Create an override such as:

```json
{
  "config_id": "smoke_baby_s2025",
  "seed": [2025],
  "epochs": 2,
  "eval_step": 1,
  "stopping_step": 2,
  "view_mode": "sv",
  "evaluate_test": true
}
```

Then compose it after the base configuration. Acceptance requires forward, loss, backward,
validation, checkpoint load, and test evaluation to complete, with all JSON artifacts parseable.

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
