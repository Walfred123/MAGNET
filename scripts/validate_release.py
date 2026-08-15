#!/usr/bin/env python3
"""Validate the repository's public-release contract using the standard library."""

import ast
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PATTERNS = (
    ("absolute user-home path", re.compile(r"/(?:home|Users)/[^/\s]+/")),
    ("private corporate hostname", re.compile(r"\b[\w.-]+\.corp\.[\w.-]+\b", re.I)),
    ("webshell URL", re.compile(r"https?://[^\s]*webshell[^\s]*", re.I)),
    ("credential assignment", re.compile(
        r"\b(?:token|secret|password|api[_-]?key)\s*[:=]\s*['\"][^'\"]+['\"]",
        re.I,
    )),
)
SKIP_DIRS = {
    ".git", ".venv", "data", "runs", "saved", "results", "outputs",
    "artifacts", "checkpoints", "wandb", "log", "logs", "__pycache__",
}
FORBIDDEN_RUNTIME_NAMES = {
    "history.json", "summary.json", "test_once.json", "epoch_trace.json",
    "aggregate.json", "metrics.json", "predictions.json",
}


def iter_public_files():
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        yield path


def main():
    errors = []
    required = [
        "README.md", "LICENSE", "CITATION.cff", "SECURITY.md",
        "configs/model/MAGNET.yaml", "configs/paper/magnet_dv.json",
        "models/magnet.py", "common/trainer.py",
        "docs/PAPER_CODE_MAP.md", "docs/CONFIGURATION.md",
        "docs/PARAMETER_ACCOUNTING.md", "scripts/audit_parameters.py",
    ]
    for relative in required:
        if not (ROOT / relative).is_file():
            errors.append("missing required file: {}".format(relative))

    for path in iter_public_files():
        if (path.name.startswith("._")
                or path.name in FORBIDDEN_RUNTIME_NAMES
                or path.suffix in {".pyc", ".pt", ".pth", ".ckpt", ".log", ".jsonl"}):
            errors.append("forbidden generated/binary file: {}".format(path.relative_to(ROOT)))
            continue
        if path.suffix == ".py":
            try:
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            except (SyntaxError, UnicodeDecodeError) as exc:
                errors.append("invalid Python {}: {}".format(path.relative_to(ROOT), exc))
        if path.suffix in {".py", ".md", ".json", ".yaml", ".yml", ".txt", ".csv"}:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for label, pattern in FORBIDDEN_PATTERNS:
                if pattern.search(text):
                    errors.append("{} in {}".format(label, path.relative_to(ROOT)))

    for path in (ROOT / "configs").rglob("*.json"):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append("invalid JSON {}: {}".format(path.relative_to(ROOT), exc))

    if errors:
        print("release validation failed:")
        for error in errors:
            print("- " + error)
        raise SystemExit(1)
    print("release validation passed")


if __name__ == "__main__":
    main()
