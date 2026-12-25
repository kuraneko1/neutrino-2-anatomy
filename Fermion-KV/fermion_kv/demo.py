"""Run with python -m fermion_kv.demo. No model or downloads required."""

import torch

from . import PackedLayer


def main():
    torch.manual_seed(4070)
    cache = PackedLayer(key_bits=3, value_bits=2)
    x = torch.randn(2, 1, 8, 1024, 128, dtype=torch.float16)
    cache.update(*x)
    k, v = cache.update(*torch.zeros(2, 1, 8, 1, 128, dtype=x.dtype))
    print("Shape:", list(k.shape))
    print("Packed persistent bytes:", cache.nbytes)
    print("Dense FP16 bytes:", k.nbytes + v.nbytes)
    print("Ratio:", round((k.nbytes + v.nbytes) / cache.nbytes, 2))
    for label, ref, y in zip("KV", x, (k, v)):
        print(
            label,
            "relative L2",
            round(
                float((y[:, :, :-1].float() - ref.float()).norm() / ref.float().norm()),
                4,
            ),
        )


if __name__ == "__main__":
    main()
