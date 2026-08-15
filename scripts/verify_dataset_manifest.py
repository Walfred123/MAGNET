#!/usr/bin/env python3
"""Verify dataset files against a user-maintained SHA-256 manifest."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    failures = []
    checked = 0
    for dataset, spec in payload.get("datasets", {}).items():
        directory = args.data_root / spec.get("directory", dataset)
        for name, expected in spec.get("files", {}).items():
            path = directory / name
            if not path.is_file():
                failures.append("missing {}".format(path))
                continue
            if expected == "<SHA256>":
                failures.append("placeholder checksum for {}".format(path))
                continue
            actual = sha256(path)
            checked += 1
            if actual.lower() != str(expected).lower():
                failures.append("checksum mismatch for {}".format(path))
    if failures:
        for failure in failures:
            print("ERROR: " + failure)
        raise SystemExit(1)
    print("verified {} files".format(checked))


if __name__ == "__main__":
    main()

