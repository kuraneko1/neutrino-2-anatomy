"""Optional CPU tests. They do not download model weights."""

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "report"))

if importlib.util.find_spec("torch"):
    import torch
    from fermion_kv import PackedLayer, pack
else:
    torch = None


@unittest.skipUnless(torch is not None, "install torch for the portable codec")
class PackedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4070)

    def test_bytes_and_accuracy(self):
        for d in (64, 128, 256):
            for b in (64, 128):
                x = torch.randn(2, 3, 2 * b, d)
                for bits in (2, 3, 4):
                    y = pack(x, bits, block=b)
                    self.assertEqual(y.nbytes, 12 * (d * 4 + b * 2 + d * b * bits // 8))
                    self.assertEqual(y.codes.dtype, torch.uint8)
                    self.assertLess(
                        (y.unpack() - x).norm() / x.norm(),
                        {2: 0.43, 3: 0.27, 4: 0.16}[bits],
                    )

    def test_reference(self):
        from tools.kv.whiten import decode, rotation, seal

        x = torch.randn(1, 2, 128, 128)
        for bits in (2, 3, 4):
            out = pack(x, bits, layer=13).unpack()
            for h in range(2):
                r = rotation(13, h)
                ref = decode(seal(x[0, h].numpy(), r, bits), r)
                ref = torch.from_numpy(ref).float()
                self.assertLess((out[0, h] - ref).norm() / ref.norm(), 0.015)

    def test_stream(self):
        cache = PackedLayer()
        x = torch.randn(2, 2, 3, 673, 128, dtype=torch.bfloat16)
        a = 0
        for b in (1, 3, 4, 128, 139, 140, 141, 269, 672, 673):
            got = cache.update(*x[:, :, :, a:b])
            for i, bits in enumerate((3, 2)):
                ref = x[i, :, :, :b].clone()
                end = max(0, (a - 12) // 128) * 128 + 4
                if end > 4:
                    ref[:, :, 4:end] = pack(ref[:, :, 4:end], bits).unpack()
                self.assertTrue(torch.equal(ref, got[i]))
            a = b
        self.assertLess(cache.nbytes, x.nbytes // 2)
        for t in cache.first + cache.tail:
            self.assertEqual(t.untyped_storage().nbytes(), t.nbytes)
        cache.reset()
        self.assertEqual(cache.nbytes, 0)

    def test_constant_and_bad_inputs(self):
        x = torch.full((1, 1, 128, 64), 3.0)
        self.assertTrue(torch.equal(pack(x).unpack(), x))
        for y in (x[0], x[:, :, :42], x[:, :, :, :16]):
            with self.assertRaises(ValueError):
                pack(y)
        with self.assertRaises(ValueError):
            pack(x, 1)
        with self.assertRaises(ValueError):
            PackedLayer().update(x, x[:, :, :42])

    def test_large_offset_two_pass(self):
        # High-DC, small-variance channel where one-pass E[x^2] - E[x]^2 suffers cancellation
        # and collapses scale to the 1e-4 floor, overflowing norm in FP16.
        x = (50.0 + torch.randn(1, 2, 128, 128) * 0.05).half().float()
        centered = x - x.mean(-2, keepdim=True)
        for bits in (2, 3, 4):
            y = pack(x, bits, layer=0)
            rec = y.unpack()
            self.assertTrue(torch.isfinite(rec).all())
            self.assertGreater(float(y.scale.min()), 0.01)
            self.assertLess((rec - x).norm() / centered.norm(), {2: 0.45, 3: 0.30, 4: 0.20}[bits])

    @unittest.skipUnless(
        importlib.util.find_spec("transformers"), "optional Transformers adapter"
    )
    def test_llama(self):
        from fermion_kv.hf import make_cache
        from transformers import LlamaConfig, LlamaForCausalLM

        config = LlamaConfig(
            vocab_size=256,
            hidden_size=256,
            head_dim=64,
            intermediate_size=384,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = LlamaForCausalLM(config).eval()
        cache = make_cache(config)
        with torch.inference_mode():
            for n in (140, 2, 5, 120):
                y = model(
                    input_ids=torch.randint(0, 256, (1, n)), cache=cache, use_cache=True
                )
                self.assertTrue(torch.isfinite(y.logits).all())
            self.assertEqual(cache.get_seq_length(), 267)
            self.assertEqual(cache.layers[0].store.sealed, 128)
            cache.reset()
            self.assertEqual(cache.get_seq_length(), 0)
