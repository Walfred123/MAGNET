#!/usr/bin/env python3
"""Normalize the public MicroLens-100K release to MAGNET's data contract."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED = {"users": 100000, "items": 19738, "interactions": 719405}


def copy_feature(source, destination, expected_items):
    array = np.load(source, mmap_mode="r")
    if array.ndim != 2:
        raise ValueError("feature tensor must be a matrix: {}".format(source))
    if array.shape[0] != expected_items:
        raise ValueError(
            "{} has {} rows, expected {}".format(source, array.shape[0], expected_items))
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)
    return list(array.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inter", required=True, type=Path)
    parser.add_argument("--image-features", required=True, type=Path)
    parser.add_argument("--text-features", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/microlens"))
    parser.add_argument("--user-column", default="userID")
    parser.add_argument("--item-column", default="itemID")
    parser.add_argument("--time-column", default="timestamp")
    parser.add_argument("--split-column", default="x_label")
    parser.add_argument("--separator", default="\t")
    parser.add_argument(
        "--allow-stat-mismatch", action="store_true",
        help="permit a different MicroLens subset after all schema checks pass")
    args = parser.parse_args()

    frame = pd.read_csv(args.source_inter, sep=args.separator)
    source_columns = [
        args.user_column, args.item_column, args.time_column, args.split_column]
    missing = [column for column in source_columns if column not in frame.columns]
    if missing:
        raise ValueError("missing source columns: {}".format(missing))
    frame = frame[source_columns].rename(columns={
        args.user_column: "userID",
        args.item_column: "itemID",
        args.time_column: "timestamp",
        args.split_column: "x_label",
    })
    for column in ("userID", "itemID", "x_label"):
        frame[column] = frame[column].astype("int64")
    labels = sorted(frame["x_label"].unique().tolist())
    if labels != [0, 1, 2]:
        raise ValueError("the shared fixed split must use x_label values [0, 1, 2]")

    users = int(frame["userID"].nunique())
    items = int(frame["itemID"].nunique())
    if frame["userID"].min() != 0 or frame["userID"].max() + 1 != users:
        raise ValueError("userID values must be contiguous and zero based")
    if frame["itemID"].min() != 0 or frame["itemID"].max() + 1 != items:
        raise ValueError("itemID values must be contiguous and zero based")
    observed = {"users": users, "items": items, "interactions": int(len(frame))}
    if observed != EXPECTED and not args.allow_stat_mismatch:
        raise ValueError(
            "dataset statistics {} do not match MicroLens-100K {}; use "
            "--allow-stat-mismatch only for an intentional subset".format(observed, EXPECTED))
    if int(frame.groupby("userID").size().min()) < 4:
        raise ValueError("every retained user must have at least four interactions")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    inter_path = args.output_dir / "microlens.inter"
    inter_tmp = args.output_dir / "microlens.inter.tmp"
    frame.to_csv(inter_tmp, sep="\t", index=False)
    inter_tmp.replace(inter_path)
    image_shape = copy_feature(
        args.image_features, args.output_dir / "image_feat.npy", items)
    text_shape = copy_feature(
        args.text_features, args.output_dir / "text_feat.npy", items)

    report = dict(observed)
    report.update({
        "split_counts": {
            str(key): int(value)
            for key, value in frame["x_label"].value_counts().sort_index().items()
        },
        "image_shape": image_shape,
        "text_shape": text_shape,
        "output_dir": str(args.output_dir),
    })
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
