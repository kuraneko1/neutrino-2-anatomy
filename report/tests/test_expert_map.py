"""Cross-check both expert heatmaps against the independent file inventory."""

import csv
import io
import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

from tools.n2 import Weights

ROOT = Path(__file__).resolve().parents[1]


class ExpertMapTests(unittest.TestCase):
    def test_export_pairs_by_id(self):
        reader = Mock()

        def sample(group, key):
            first = int(group[1:]) % 5
            return bytes(4 + (first + i + (key == "dn::rates")) % 5 for i in range(128))

        reader.read.side_effect = sample
        out = io.StringIO()
        Weights.write_expert_rates(reader, out)
        out.seek(0)
        rows = list(csv.reader(out))
        self.assertEqual(rows[0], ["layer", "expert_id", "gu_bpw", "down_bpw"])
        self.assertEqual(rows[1], ["0", "0", "1.00", "1.25"])
        self.assertEqual(rows[129], ["1", "0", "1.25", "1.50"])
        self.assertEqual(rows[-1], ["23", "127", "1.00", "1.25"])

    def test_layer_rates_and_joint_counts(self):
        summary = json.loads((ROOT / "data/analysis.json").read_text())
        with (ROOT / "data/expert_rates.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 24 * 128)
        pairs = Counter()
        diff = []
        for layer in range(24):
            group = rows[layer * 128 : (layer + 1) * 128]
            expected = summary["layers"][f"L{layer:02d}"]
            counts = {"gu": Counter(), "dn": Counter()}
            different = 0
            for eid, record in enumerate(group):
                self.assertEqual(
                    (int(record["layer"]), int(record["expert_id"])), (layer, eid)
                )
                g, d = (float(record[name]) * 4 for name in ("gu_bpw", "down_bpw"))
                self.assertIn(g, range(4, 9))
                self.assertIn(d, range(4, 9))
                counts["gu"][str(int(g))] += 1
                counts["dn"][str(int(d))] += 1
                pairs[g, d] += 1
                different += int(g != d)
            self.assertEqual(counts, expected)
            diff.append(different)
        self.assertEqual(
            [[pairs[g, d] for d in range(4, 9)] for g in range(4, 9)],
            summary["gu_dn_pairs"],
        )
        self.assertEqual(sum(diff), 1202)
        self.assertEqual(diff[23], 96)
        self.assertGreater(diff[23], max(diff[:23]))
        self.assertEqual(
            rows[23 * 128 + 76],
            {"layer": "23", "expert_id": "76", "gu_bpw": "2.00", "down_bpw": "1.00"},
        )
