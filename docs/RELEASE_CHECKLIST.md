# Release candidate checklist

Status date: 2026-09-14

## Final source and documentation review

- [x] Align Baby/Sports density and Clothing average interactions per user with the final paper.
- [x] Update `CITATION.cff` to the current `jidaivita/MAGNET` repository URL.
- [x] Add a read-only minimum-four-interactions check over the complete interaction table,
      including explicit empty-table and missing-user-ID errors and a JSON report field.
- [x] Add inspector boundary regression cases with input-file hash comparisons.
- [x] Prepare the seed-9, two-epoch DV smoke override with validation every epoch.
- [x] Align README and reproduction commands with validation selection and independent test.
- [x] Statically review the scoped diff, Python syntax, JSON configuration, and entry-point wiring.

The new inspector cases and numerical smoke procedure have not been executed in this revision.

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

The final cleanup is limited to source and documentation review. No dataset inspection, unit test,
graph build, training run, or checkpoint evaluation was executed for this revision. Numerical
execution remains pending the clean Linux/CUDA procedure in [`REPRODUCTION.md`](REPRODUCTION.md).
The earlier checklist records historical local checks, not a new pass of the current revision.
Record the tested commit and retained run artifacts before checking the pending execution items.
