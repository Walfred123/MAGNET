#!/usr/bin/env python3
"""Summarize observed update traces; never substitute manuscript result values."""
import argparse
import json
import math
from pathlib import Path


def summarize_updates(path):
    path = Path(path)
    with path.open() as handle:
        count = sum(1 for line in handle if line.strip())
    if not count:
        return {"executed_updates": 0, "late_window": None}
    start = math.floor(0.9 * count) + 1
    keys = ("C_conc", "M3", "Lmax")
    sums = dict.fromkeys(keys, 0.0)
    first = []
    events = 0
    switch = None
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if len(first) < 12:
                first.append(row)
            if row['stage'] == 2 and switch is None:
                switch = row['update']
            if row['update'] >= start:
                events += row['positive_events']
                for key in keys:
                    sums[key] += row[key]
    n = count - start + 1
    return {"executed_updates": count, "first_stage2_update_executed": switch,
            "initial_updates": first,
            "late_window": {"start_update": start, "end_update": count,
                            "updates": n, "positive_events": events,
                            "update_mean": {key: value / n for key, value in sums.items()}},
            "scope": "positive events; Lmax taken per update before averaging"}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize_updates(args.trace), indent=2) + '\n')
