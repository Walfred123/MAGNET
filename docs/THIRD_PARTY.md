# Third-party code and attribution

## SOIL

The retained training/evaluation stack and `models/soil.py` originate from the SOIL research
implementation at <https://github.com/TL-UESTC/SOIL>. The inspected upstream history identified
commit `2ee898e` (`Update README.md`, 2024-07-26) as the base visible in the development copy.

## MMRec and MGCN ecosystem

SOIL and this execution stack build on conventions from:

- MMRec: <https://github.com/enoche/MMRec>
- MGCN: <https://github.com/demonph10/MGCN>

These include configuration layout, fixed-split dataset handling, negative sampling, full-sort
evaluation, metric implementations, and model discovery conventions.

## MicroLens-100K

The short-video interactions and multimodal features are distributed by the
[MicroLens authors](https://github.com/westlake-repl/MicroLens) and through the
[MMRec data page](https://github.com/enoche/MMRec/tree/master/data). This repository links those
upstream sources and provides normalization code; it does not repackage their data files.

Please cite Yongxin Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale*,
arXiv:2309.15379, when using MicroLens.

## MAGNET additions

The MAGNET-specific release includes:

- structured B/A/S triplet experts;
- interaction-conditioned dense and Top-K routing;
- entropy/MI-triggered progressive routing;
- observed and augmented structural views;
- routing, timing, and template diagnostics;
- validation-selected artifact writer and test-once evaluator;
- public-safe configuration, repeated-run, aggregation, and release validation tools.

## License

The repository retains GNU GPL v3 licensing to remain compatible with its research-code lineage.
Upstream notices and citations should be preserved in downstream redistributions.
