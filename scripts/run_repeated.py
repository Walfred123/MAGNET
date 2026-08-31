#!/usr/bin/env python3
"""Create or execute a deterministic dataset/seed run matrix."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_int_list(raw):
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path,
                        help="base JSON configuration")
    parser.add_argument(
        "--datasets", nargs="+",
        default=["baby", "sports", "clothing", "elec", "microlens"])
    parser.add_argument("--seeds", type=parse_int_list,
                        help="comma-separated seeds; defaults to config.seed")
    parser.add_argument("--gpu-ids", type=parse_int_list, default=[0],
                        help="comma-separated device ids assigned round-robin")
    parser.add_argument("--run-root", type=Path, default=Path("runs/repeated"))
    parser.add_argument("--evaluate-test", action="store_true",
                        help="test each validation-selected checkpoint once")
    parser.add_argument("--execute", action="store_true",
                        help="run commands; without this flag only write/print the plan")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as handle:
        base = json.load(handle)
    configured_seeds = base.get("seed", [2025])
    if not isinstance(configured_seeds, list):
        configured_seeds = [configured_seeds]
    seeds = args.seeds or [int(seed) for seed in configured_seeds]
    if not seeds:
        raise ValueError("at least one seed is required")
    if not args.gpu_ids:
        raise ValueError("at least one gpu id is required")

    plan = []
    index = 0
    for dataset in args.datasets:
        for seed in seeds:
            run_dir = args.run_root / dataset / "seed_{}".format(seed)
            run_dir.mkdir(parents=True, exist_ok=True)
            override = dict(base)
            override.update({
                # Keep one method/dataset identity across seeds so the
                # aggregator forms a five-run mean/sample-SD group.
                "config_id": "{}_{}".format(
                    base.get("config_id", "magnet"), dataset),
                "seed": [seed],
                "gpu_id": args.gpu_ids[index % len(args.gpu_ids)],
                "run_dir": str(run_dir),
                "evaluate_test": bool(args.evaluate_test),
            })
            launch_config = run_dir / "launch_config.json"
            launch_config.write_text(
                json.dumps(override, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
            command = [
                sys.executable, str(PROJECT_ROOT / "main.py"),
                "--model", "MAGNET", "--dataset", dataset,
                "--config", str(launch_config),
                "--seed", str(seed),
            ]
            plan.append({
                "dataset": dataset,
                "seed": seed,
                "gpu_id": override["gpu_id"],
                "run_dir": str(run_dir),
                "config": str(launch_config),
                "command": command,
            })
            print(" ".join(command), flush=True)
            if args.execute:
                subprocess.run(command, cwd=PROJECT_ROOT, check=True)
            index += 1

    plan_path = args.run_root / "run_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print("wrote {} runs to {}".format(len(plan), plan_path))


if __name__ == "__main__":
    main()
