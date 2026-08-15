# Data directory

Dataset files are intentionally not redistributed in this repository. Place each
processed dataset in its own directory:

```text
data/
├── baby/
│   ├── baby.inter
│   ├── image_feat.npy
│   └── text_feat.npy
├── sports/
├── clothing/
├── elec/
└── microlens/
```

The interaction table is tab-separated and must contain `userID`, `itemID`,
`timestamp`, and `x_label`. The fixed split convention is `x_label=0/1/2` for
train/validation/test. Feature row `i` must describe item id `i`.

Generated graph files depend on the selected configuration. See
[`docs/DATA.md`](../docs/DATA.md) for filenames, checks, and commands.

MicroLens-100K is available from the
[official dataset repository](https://github.com/westlake-repl/MicroLens) and from the
[MMRec data page](https://github.com/enoche/MMRec/tree/master/data). Use
`scripts/prepare_microlens.py` to normalize and validate the public files.
