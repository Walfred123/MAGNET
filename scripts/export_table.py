#!/usr/bin/env python3
"""Render aggregate_results.py output as Markdown and LaTeX tables."""

import argparse
import json
from pathlib import Path


METRICS = ("recall@10", "ndcg@10", "recall@20", "ndcg@20")


def formatted(row, metric):
    mean = row.get(metric + "_mean")
    std = row.get(metric + "_std")
    if mean is None:
        return "—"
    if std is None:
        return "{:.4f}".format(mean)
    return "{:.4f} ± {:.4f}".format(mean, std)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.aggregate.read_text(encoding="utf-8")).get("aggregate", [])
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)

    headers = ["Dataset", "Configuration", "Runs", "R@10", "N@10", "R@20", "N@20"]
    markdown = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    latex = [
        "\\begin{tabular}{lllcccc}",
        "\\toprule",
        "Dataset & Configuration & Runs & R@10 & N@10 & R@20 & N@20 \\\\",
        "\\midrule",
    ]
    for row in rows:
        values = [
            str(row["dataset"]), str(row["config_id"]), str(row["runs"]),
            *[formatted(row, metric) for metric in METRICS],
        ]
        markdown.append("| " + " | ".join(values) + " |")
        latex.append(" & ".join(value.replace("±", "$\\pm$") for value in values) + " \\\\")
    latex.extend(["\\bottomrule", "\\end{tabular}"])
    args.output_prefix.with_suffix(".md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8")
    args.output_prefix.with_suffix(".tex").write_text(
        "\n".join(latex) + "\n", encoding="utf-8")
    print("rendered {} rows".format(len(rows)))


if __name__ == "__main__":
    main()

