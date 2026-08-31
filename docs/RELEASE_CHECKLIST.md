# Release candidate checklist

Status date: 2026-08-16

## Completed locally on macOS

- [x] MAGNET model, SOIL baseline, trainer, loader, evaluator, graph builders included.
- [x] Internal absolute paths removed from executable defaults and public artifacts.
- [x] AppleDouble files, bytecode, raw data, checkpoints, and full logs excluded.
- [x] Five dataset adapters included: Baby, Sports, Clothing, Electronics, MicroLens-100K.
- [x] Official MicroLens/MMRec sources, format normalizer, and paper-statistics check included.
- [x] Paper-facing DV/SV profile and exact Equation 9 template bank encoded.
- [x] Five composable ablation overrides included.
- [x] Repeated-run planner and one-time checkpoint evaluator included.
- [x] Result aggregation and Markdown/LaTeX table export included.
- [x] Dataset inspection and checksum-manifest verification included.
- [x] README, data contract, parameter reference, paper-code map, reproduction guide,
      upstream attribution, security and contribution guidance included.
- [x] All Python sources parse.
- [x] All JSON and YAML configuration files parse.
- [x] Fifteen standard-library release tests pass.
- [x] Public-release path/secret scan passes.
- [x] Repeated-run dry plan and aggregation/export interface smoke tests pass.

## Required before public GitHub merge

- [ ] Install the declared PyTorch environment in a clean Linux/CUDA workspace.
- [ ] Run one CPU or GPU synthetic forward/loss/backward smoke test.
- [ ] Validate one real dataset with `inspect_dataset.py`.
- [ ] Build one train-only augmented graph and verify metadata/shape.
- [ ] Complete one bounded Baby run from a clean checkout.
- [ ] Load the validation-selected checkpoint and produce `test_once.json`.
- [ ] Confirm the paper-facing profile as the primary README command after a clean smoke run.
- [ ] Run `scripts/audit_parameters.py` on Baby/Electronics and retain its generated Table 11 JSON.
- [x] Link upstream dataset distributions without repackaging their files.
- [ ] Open a draft PR on the existing repository; do not force-push its history.

## Verification boundary

The local Mac did not contain PyTorch, SciPy, PyYAML, LMDB, or the multimodal datasets at audit
time. Therefore source/configuration/release-integrity checks are verified, while numerical model
execution remains pending a clean Linux/CUDA smoke run. No synthetic numerical result is included.
