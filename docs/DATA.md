# Data contract

## Public release boundary

Raw interactions, image/text features, generated graph tensors, and checkpoints are not tracked.
This avoids redistributing files whose upstream licenses or storage policies may differ by dataset.
Users provide processed files under `data/` or pass another root through `--data-root`.

The Amazon MMRec package is linked from the
[MMRec data page](https://github.com/enoche/MMRec/tree/master/data) and its
[public Google Drive folder](https://drive.google.com/drive/folders/13cBy1EA_saTUuXxVllKgtfci2A09jyaG).

## Paper dataset statistics

Counts are measured before the shared fixed 8:1:1 split.

| Dataset | Domain | Users | Items | Interactions | Density | Avg./user |
|---|---|---:|---:|---:|---:|---:|
| Baby | E-commerce | 19,445 | 7,050 | 160,792 | 0.1173% | 8.27 |
| Sports | E-commerce | 35,598 | 18,357 | 296,337 | 0.0453% | 8.32 |
| Clothing | E-commerce | 39,387 | 23,033 | 278,677 | 0.0307% | 7.08 |
| Electronics | E-commerce | 192,403 | 63,001 | 1,689,188 | 0.0139% | 8.78 |
| MicroLens-100K | Short video | 100,000 | 19,738 | 719,405 | 0.0364% | 7.19 |

## Directory and filenames

| Dataset key | Directory | Interaction file |
|---|---|---|
| `baby` | `data/baby/` | `baby.inter` |
| `sports` | `data/sports/` | `sports.inter` |
| `clothing` | `data/clothing/` | `clothing.inter` |
| `elec` | `data/elec/` | `elec.inter` |
| `microlens` | `data/microlens/` | `microlens.inter` |

Every directory requires `image_feat.npy` and `text_feat.npy`. Optional/generated files include:

| File | Produced/used by |
|---|---|
| `magnet_aug_k<K>_r<R>.pt` | MAGNET dual-view graph builder/model |
| `image_interest_<knn_k>_<knn_i>.pt` | SOIL-style image cue graph |
| `text_interest_<knn_k>_<knn_i>.pt` | SOIL-style text cue graph |
| `mm_attractive_<knn_a>.pt` | SOIL augmented item graph |
| `mm_attractive_<knn_a>_R.pt` | SOIL user-pooling graph |

## Fixed split

`x_label` is the source of truth:

- `0`: training
- `1`: validation
- `2`: test

Candidate expansion and user history-derived modality cues must use `x_label=0` only. The MAGNET
graph builder embeds `"split": "x_label=0 only"` in the generated tensor payload, and the model
rejects a MAGNET graph without that certification.

## Alignment invariants

- User and item identifiers are contiguous and zero based.
- Feature row `itemID` describes that item.
- Image and text matrices have the same number of rows as the item vocabulary.
- Train, validation, and test use the same feature tensors.
- Full-sort evaluation masks training-history items.
- No validation or test interactions are used for graph augmentation or history pooling.

Run `scripts/inspect_dataset.py` before building graphs. It checks the interaction columns, split
labels, feature row counts, and a minimum of four interactions per user over the complete
interaction table, reporting this minimum as `min_interactions_per_user`. Empty tables and
missing user identifiers are rejected. The check does not filter data, change IDs, or regenerate
splits; it does not require four training interactions per user.

For Amazon, use MMRec's processed interaction files, which already satisfy this minimum.
The MAGNET loader does not apply an additional minimum-interaction filter or regenerate the split.

## MicroLens-100K source and preparation

Use either upstream entry point; both are public and maintained by the dataset/MMRec authors:

- [MicroLens official repository](https://github.com/westlake-repl/MicroLens), including the
  dataset portal and extracted multimodal feature release.
- [MMRec data page](https://github.com/enoche/MMRec/tree/master/data), including its
  MicroLens-compatible download.

The paper uses the public interaction file with extracted cover-image and title features. After
download, normalize the files to this repository's names:

```bash
python scripts/prepare_microlens.py \
  --source-inter <downloaded-interaction-file> \
  --image-features <downloaded-cover-feature-npy> \
  --text-features <downloaded-title-feature-npy> \
  --output-dir data/microlens
```

The preparer preserves the supplied fixed split and feature tensors. It checks contiguous IDs,
`x_label=0/1/2`, the minimum-four-interaction filter, feature alignment, and the paper-level
statistics: 100,000 users, 19,738 items, and 719,405 interactions. If an upstream file uses
different column names, pass `--user-column`, `--item-column`, `--time-column`, and
`--split-column` explicitly.

## Adding another dataset

Add `configs/dataset/<key>.yaml` with field names and artifact filenames, then run the data
inspector, graph builder, a one-epoch smoke run, and the full-sort evaluator.
