"""Inspector boundary checks; run after installing the declared dependencies."""

import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
HAS_DATA_DEPS = all(importlib.util.find_spec(name) is not None
                    for name in ("numpy", "pandas"))


@unittest.skipUnless(HAS_DATA_DEPS, "requires the declared NumPy and pandas dependencies")
class InspectDatasetTest(unittest.TestCase):
    def inspect(self, rows):
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            with (data_dir / "example.inter").open("w", newline="") as handle:
                writer = csv.writer(handle, delimiter="\t")
                writer.writerow(["userID", "itemID", "timestamp", "x_label"])
                writer.writerows(rows)
            np.save(data_dir / "image_feat.npy", np.zeros((4, 2), dtype=np.float32))
            np.save(data_dir / "text_feat.npy", np.zeros((4, 3), dtype=np.float32))
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in data_dir.iterdir()}
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/inspect_dataset.py"),
                 "--data-dir", str(data_dir), "--inter-file", "example.inter"],
                capture_output=True, text=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                timeout=30,
            )
            after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in data_dir.iterdir()}
            self.assertEqual(before, after, "inspector must not modify input files")
        return result

    def test_four_total_interactions_pass_without_four_training_interactions(self):
        rows = [(user, item, item + 1, label)
                for user in range(2)
                for item, label in enumerate([0, 0, 1, 2])]
        result = self.inspect(rows)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["min_interactions_per_user"], 4)
        self.assertEqual(report["interactions"], 8)
        self.assertEqual(report["split_counts"], {"0": 4, "1": 2, "2": 2})

    def test_one_user_below_four_is_rejected(self):
        rows = [(0, item, item + 1, label)
                for item, label in enumerate([0, 0, 1, 2])]
        rows += [(1, item, item + 1, label)
                 for item, label in enumerate([0, 1, 2])]
        result = self.inspect(rows)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("observed minimum=3", result.stderr)

    def test_empty_table_is_rejected(self):
        result = self.inspect([])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("interaction table must not be empty", result.stderr)

    def test_missing_user_id_is_rejected(self):
        rows = [(0, item, item + 1, label)
                for item, label in enumerate([0, 0, 1, 2])]
        rows.append((None, 0, 5, 0))
        result = self.inspect(rows)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("userID must not contain missing values", result.stderr)


if __name__ == "__main__":
    unittest.main()
