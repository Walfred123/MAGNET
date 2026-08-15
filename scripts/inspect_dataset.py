#!/usr/bin/env python3
"""Validate public MAGNET dataset structure without changing any files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--inter-file", required=True)
    args = parser.parse_args()

    inter_path = args.data_dir / args.inter_file
    frame = pd.read_csv(inter_path, sep="\t")
    required = {"userID", "itemID", "timestamp", "x_label"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("missing interaction columns: {}".format(missing))
    labels = sorted(frame["x_label"].dropna().astype(int).unique().tolist())
    if labels != [0, 1, 2]:
        raise ValueError("x_label must contain the fixed split labels [0, 1, 2]")
    image = np.load(args.data_dir / "image_feat.npy", mmap_mode="r")
    text = np.load(args.data_dir / "text_feat.npy", mmap_mode="r")
    n_items = int(frame["itemID"].max()) + 1
    if image.shape[0] != n_items or text.shape[0] != n_items:
        raise ValueError("feature rows must equal max(itemID)+1")
    report = {
        "interactions": int(len(frame)),
        "users": int(frame["userID"].max()) + 1,
        "items": n_items,
        "split_counts": {
            str(key): int(value)
            for key, value in frame["x_label"].value_counts().sort_index().items()
        },
        "image_shape": list(image.shape),
        "text_shape": list(text.shape),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

