import hashlib
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from tools.n2 import Weights, states
from tools.kv.whiten import (
    cache_bytes,
    decode,
    fused_scores,
    fused_values,
    rotation,
    seal,
)

ROOT = Path(__file__).resolve().parents[1]


class AnalysisTests(unittest.TestCase):
    def test_storage(self):
        a = json.loads((ROOT / "data/analysis.json").read_text())
        n = sum(a["parameters"].values())
        size = sum(a["bytes"].values())
        self.assertEqual(n, 26065933824)
        self.assertEqual(size, 4795427584)
        self.assertAlmostEqual(2 * n / size, a["ratio_vs_16bit"])
        self.assertAlmostEqual(8 * size / n, a["effective_bpw"])

    def test_rate_tables(self):
        a = json.loads((ROOT / "data/analysis.json").read_text())
        pairs = np.asarray(a["gu_dn_pairs"])
        self.assertEqual(pairs.sum() - pairs.trace(), 1202)
        for axis, side in [(1, "gu"), (0, "dn")]:
            agg = [
                sum(layer[side].get(str(r), 0) for layer in a["layers"].values())
                for r in range(4, 9)
            ]
            np.testing.assert_array_equal(agg, pairs.sum(axis=axis))
            np.testing.assert_array_equal(agg, list(a["expert_counts"][side].values()))
            self.assertEqual(sum(agg), 3072)

    def test_states_against_circular_bit_string(self):
        rng = np.random.default_rng(73)
        for r in range(4, 9):
            data = rng.integers(0, 256, size=(3, 18 * r), dtype=np.uint8)
            for row, got in zip(data, states(data, r)):
                bits = "".join(f"{v:08b}" for v in row)
                wrap = bits[-16:] + bits
                expected = [
                    int(wrap[i : i + 16], 2) for i in range(r, len(bits) + 1, r)
                ]
                np.testing.assert_array_equal(got, expected)

    def test_tiny_file_and_corruption(self):
        payload = b"abcd"
        digest = hashlib.sha256(payload).hexdigest()
        info = dict(
            format="fermion_v51_wire_v1",
            header_bytes=512,
            total_bytes=516,
            entries=[[["sample", "x", "array", "|u1", [4]], 4, digest]],
        )
        raw = zlib.compress(json.dumps(info).encode())
        header = struct.pack(
            "<8sI32s", b"FERMV510", len(raw), hashlib.sha256(raw).digest()
        )
        buf = (header + raw).ljust(512, b"\0") + payload
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "test"
            f.write_bytes(buf)
            self.assertEqual(Weights(f).verify()["verified_chunks"], 1)
            f.write_bytes(buf[:-1] + b"e")
            with self.assertRaises(ValueError):
                Weights(f).verify()
            f.write_bytes(buf[:12] + bytes(32) + buf[44:])
            with self.assertRaises(ValueError):
                Weights(f)

    def test_buffers(self):
        self.assertEqual(cache_bytes(False), 853180416)
        self.assertEqual(cache_bytes(True), 1010073600)

    def test_fused_attention(self):
        rng = np.random.default_rng(7)
        for length in [64, 128]:
            R = rotation(8, 2)
            x = rng.normal(size=(length, 128)) + rng.normal(size=128)
            q = rng.normal(size=(4, 128))
            p = rng.random((4, length)) / length
            for bits in [2, 3, 4]:
                for alpha in [0.5, 1.0]:
                    pack = seal(x, R, bits, alpha)
                    dense = decode(pack, R)
                    np.testing.assert_allclose(
                        fused_scores(q, pack, R),
                        q @ dense.T / np.sqrt(128),
                        atol=1e-10,
                        rtol=0,
                    )
                    np.testing.assert_allclose(
                        fused_values(p, pack, R), p @ dense, atol=1e-10, rtol=0
                    )


if __name__ == "__main__":
    unittest.main()
