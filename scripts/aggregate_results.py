#!/usr/bin/env python3
"""Aggregate validation-selected test results across seeds."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metric_payload(run_dir):
    test_once = run_dir / "test_once.json"
    if test_once.exists():
        payload = load_json(test_once)
        return payload.get("test", payload.get("test_result", {})), "test_once"
    summary = run_dir / "summary.json"
    if summary.exists():
        payload = load_json(summary)
        if payload.get("test"):
            return payload["test"], "summary"
    return {}, "missing"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for config_path in sorted(args.run_root.rglob("resolved_config.json")):
        run_dir = config_path.parent
        config = load_json(config_path)
        metrics, source = metric_payload(run_dir)
        if not metrics:
            continue
        seed = config.get("seed")
        if isinstance(seed, list) and len(seed) == 1:
            seed = seed[0]
        rows.append({
            "dataset": config.get("dataset", "unknown"),
            "config_id": config.get("config_id", run_dir.name),
            "seed": seed,
            "recall@10": metrics.get("recall@10"),
            "ndcg@10": metrics.get("ndcg@10"),
            "recall@20": metrics.get("recall@20"),
            "ndcg@20": metrics.get("ndcg@20"),
            "metric_source": source,
            "run_dir": str(run_dir.relative_to(args.run_root)),
        })

    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["config_id"])].append(row)

    aggregate = []
    metric_names = ["recall@10", "ndcg@10", "recall@20", "ndcg@20"]
    for (dataset, config_id), group in sorted(groups.items()):
        record = {"dataset": dataset, "config_id": config_id, "runs": len(group)}
        for name in metric_names:
            values = [float(row[name]) for row in group if row[name] is not None]
            record[name + "_mean"] = statistics.fmean(values) if values else None
            record[name + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        aggregate.append(record)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"runs": rows, "aggregate": aggregate}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    csv_path = args.output.with_suffix(".csv")
    if aggregate:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
            writer.writeheader()
            writer.writerows(aggregate)
    print("aggregated {} tested runs into {} groups".format(len(rows), len(aggregate)))


if __name__ == "__main__":
    main()

