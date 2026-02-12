#!/usr/bin/env bash
set -euo pipefail

for d in baby sports clothing; do
  inter_file="data/${d}/${d}.inter"
  if [ -f "${inter_file}" ]; then
    echo "Running MAGNET on ${d}"
    python main.py -m MAGNET -d "${d}"
  else
    echo "Skipping ${d}: missing ${inter_file}"
  fi
done
