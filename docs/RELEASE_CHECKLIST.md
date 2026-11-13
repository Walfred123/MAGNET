# Release candidate checklist

Status date: 2026-11-13

## Final-paper source alignment

- [x] Align objective, schedule controls, positive-event diagnostics, optimizer/evaluator behavior and six-author citation with the final PDF.
- [x] Run numerical behavior tests and a two-epoch CPU synthetic DV integration run.
- [x] Preserve prior verification records below with their original commit identity.
- [ ] Remeasure historical benchmark scores and RTX 4090 timing from the current release (not performed in this source-alignment pass).

See [FINAL_PAPER_ALIGNMENT.md](FINAL_PAPER_ALIGNMENT.md). The following historical checklist describes earlier releases, not fresh verification of this commit.

## Final source and documentation review

- [x] Align Baby/Sports density and Clothing average interactions per user with the final paper.
- [x] Update `CITATION.cff` to the current `jidaivita/MAGNET` repository URL.
- [x] Add a read-only minimum-four-interactions check over the complete interaction table,
      including explicit empty-table and missing-user-ID errors and a JSON report field.
- [x] Add inspector boundary regression cases with input-file hash comparisons.
- [x] Prepare the seed-9, two-epoch DV smoke override with validation every epoch.
- [x] Align README and reproduction commands with validation selection and independent test.
- [x] Statically review the scoped diff, Python syntax, JSON configuration, and entry-point wiring.

All 19 release tests, including the new inspector cases, and the release validator passed on
macOS and Linux. The CUDA functional smoke below also passed.

## CUDA functional smoke (2026-09-14)

Tested code commit: `318726936caa34ca3304500b7800ac80830938b3`.
A fresh GitHub clone was transferred as a Git bundle into a clean Linux checkout. The run used
the paper DV profile plus the two-epoch seed-9 smoke override on one NVIDIA L20.

The fixture was synthetic: 512 users, 512 items, and 5,120 interactions, split into 4,096 training,
512 validation, and 512 test interactions. Image/text feature dimensions were 4,096/384.

- [x] Pass all 19 release tests and the public-release validator.
- [x] Inspect the fixture and build the train-only `k=20, r=200` augmented graph.
- [x] Check finite forward scores, loss, and gradients, with an observed optimizer update
      in all 46 parameter tensors receiving gradients.
- [x] Complete two training epochs with validation after each epoch.
- [x] Save `best.pt` from validation and generate `test_once.json` in a separate process.
- [x] Preserve the interaction and feature file hashes throughout the run.

The selected checkpoint was epoch 1. Its SHA-256 is
`479fad2072381ea70d625c8c8d839348025af99c30e3fdf3623a9c08d727980d`.
The test artifact SHA-256 is
`3bf44902ff6719551b19c5d5df531ca17f28d9de271fa5cf0250a0d650800234`.

Runtime: Python 3.10.12, PyTorch 2.6.0+cu124, CUDA 12.4, with the declared `lmdb` dependency
installed in an isolated overlay environment. This was an existing runtime, not a clean
installation of `environment.yml` (PyTorch 2.3/CUDA 11.8); it does not extend the dependency
version range declared in `requirements.txt`. The fixture verifies execution, not Baby accuracy.

## Previously completed locally on macOS (2026-08-16)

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

## Pending execution and release verification

- [ ] Re-run release-integrity checks and the inspector boundary cases in the declared environment.
- [ ] Install the declared PyTorch environment in a clean Linux/CUDA workspace.
- [x] Run one GPU synthetic forward/loss/backward smoke test (see above).
- [ ] Validate one real dataset with `inspect_dataset.py`.
- [ ] Build one train-only augmented graph and verify metadata/shape.
- [ ] Complete one bounded Baby run from a clean checkout.
- [x] Load the validation-selected checkpoint and produce `test_once.json` on the synthetic fixture.
- [ ] Confirm the paper-facing profile as the primary README command after a clean smoke run.
- [ ] Run `scripts/audit_parameters.py` on Baby/Electronics and retain its generated Table 11 JSON.
- [x] Link upstream dataset distributions without repackaging their files.
- [ ] Open a draft PR on the existing repository; do not force-push its history.

## Verification boundary

Source review, release checks, and the synthetic CUDA functional smoke are complete. Real-data
validation and the clean-environment Baby procedure in [`REPRODUCTION.md`](REPRODUCTION.md)
remain pending. The historical checklist and current synthetic run do not establish those results.
