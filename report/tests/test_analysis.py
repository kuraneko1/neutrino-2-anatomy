import hashlib
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from tools.n2 import Weights, states, table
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

    def test_worked_window(self):
        # Last 12 bits are 0x96e. The first byte supplies 0x2 then 0xd.
        packed = np.zeros((1, 72), dtype=np.uint8)
        packed[0, -2:] = [0x09, 0x6E]
        packed[0, 0] = 0x2D
        u = states(packed, 4)[0]
        self.assertEqual(list(u[:2]), [0x96E2, 0x6E2D])
        base = np.zeros((1024, 4), dtype=np.int8)
        base[886] = [20, -9, 65, -54]
        np.testing.assert_allclose(table(base)[u[1]], np.array([-65, 54, 20, 9]) / 36)

    def test_expert_byte_cost(self):
        a = json.loads((ROOT / "data/analysis.json").read_text())
        codes = 0
        for side, width in [("gu", 2304), ("dn", 1152)]:
            for step, count in a["expert_counts"][side].items():
                codes += int(step) * count * 2304 * width // 32
        self.assertEqual(codes, 4090881024)
        rates = 2 * 24 * 128
        scales = rates * 2304 * 2
        self.assertEqual(
            codes + scales + rates, a["bytes"]["MoE_gu"] + a["bytes"]["MoE_dn"]
        )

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

    def test_default_context_bytes(self):
        self.assertEqual(cache_bytes(False, 32768), 274366464)
        self.assertEqual(cache_bytes(True, 32768), 318013440)
        self.assertEqual(
            cache_bytes(False, 32896) - cache_bytes(False, 32768), 128 * 5888
        )

    def test_online_attention_with_multiple_blocks(self):
        # Combine uncompressed prefix and blocks with distinct means and scales.
        rng = np.random.default_rng(3)
        R = rotation(0, 3)
        q = rng.normal(size=(3, 128))
        prefix_k, prefix_v = rng.normal(size=(2, 6, 128))
        ks, vs = [prefix_k], [prefix_v]
        peak = np.full((len(q), 1), -np.inf)
        total = np.zeros_like(peak)
        out = np.zeros_like(q)
        for i in range(5):
            if i == 0:
                logits = q @ prefix_k.T / np.sqrt(128)
            else:
                xk = rng.normal(size=(64, 128)) * np.exp(
                    rng.normal(size=128)
                ) + 5 * rng.normal(size=128)
                xv = rng.normal(size=(64, 128)) + 3 * rng.normal(size=128)
                pk = seal(xk, R, [2, 3, 4, 4][i - 1], alpha=1 if i % 2 else 0.5)
                pv = seal(xv, R, [2, 2, 2, 3][i - 1])
                ks.append(decode(pk, R))
                vs.append(decode(pv, R))
                logits = fused_scores(q, pk, R)
            new_peak = np.maximum(peak, logits.max(axis=1, keepdims=True))
            adjust = np.exp(peak - new_peak)
            probs = np.exp(logits - new_peak)
            partial = probs @ prefix_v if i == 0 else fused_values(probs, pv, R)
            out = adjust * out + partial
            total = adjust * total + probs.sum(axis=1, keepdims=True)
            peak = new_peak
        logits = q @ np.vstack(ks).T / np.sqrt(128)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        ref = (probs @ np.vstack(vs)) / probs.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(out / total, ref, atol=1e-10, rtol=0)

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
