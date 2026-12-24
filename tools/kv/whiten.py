"""Mathematical reconstruction of the normal Metal seal path, single KV head.
NumPy arrays only. Uses actual half-rounded stats, unpacked code values and
float64 math for checking the identities, not a bit-exact GPU emulator.
"""

import numpy as np

D = 128
H = np.array([[1.0]])
while len(H) < D:
    H = np.block([[H, H], [H, -H]])
H /= np.sqrt(D)


def rotation(pass_id=0, head=0):
    # SIMD lanes own consecutive groups of four coordinates.
    mask = 0xFFFFFFFF
    seed = (pass_id * 0x9E3779B9 & mask) ^ 0x51A7C3
    signs = []
    for lane in range(32):
        x = (seed * (-1640531535) ^ head * (-2048144777) ^ lane * (-1028477379)) & mask
        x = (x ^ (x >> 16)) * 2146121005 & mask
        x = (x ^ (x >> 15)) * (-2073254261) & mask
        x ^= x >> 16
        signs.extend(1 - 2 * ((x >> i) & 1) for i in range(4))
    return H * np.array(signs)[None, :]


def half(x):
    return np.asarray(x, dtype=np.float16).astype(np.float64)


def rms(x):
    return np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-12)


levels = {
    2: [0.4521484375, 1.5048828125],
    3: [0.24365234375, 0.75146484375, 1.333984375, 2.12890625],
    4: [
        0.125244140625,
        0.379150390625,
        0.64306640625,
        0.92431640625,
        1.2333984375,
        1.58984375,
        2.033203125,
        2.677734375,
    ],
}
thresholds = {
    2: [0.97832],
    3: [0.497485, 1.04274, 1.731665],
    4: [0.252175, 0.511155, 0.78378, 1.07904, 1.411755, 1.81107, 2.3549],
}


def seal(x, R, bits, alpha=1.0, center=True, match=True):
    """x shape [..., block length, 128]. alpha=0 disables channel scaling."""
    x = half(x)
    mu = (
        half(x.mean(axis=-2, keepdims=True)) if center else np.zeros_like(x[..., :1, :])
    )
    var = np.maximum(0, (x * x).mean(axis=-2, keepdims=True) - mu**2)
    sigma = np.maximum(np.sqrt(var + 1e-8), 1e-4)
    scale = np.maximum(half(sigma**alpha), 1e-4)
    z = (x - mu) / scale
    a = half(rms(z))
    y = (z / np.maximum(a, 1e-6)) @ R.T
    if bits is None:
        return mu, scale, np.maximum(a, 1e-6), y
    t, values = thresholds[bits], levels[bits]
    idx = np.searchsorted(np.float32([-u for u in t[::-1]] + [0] + t), y, side="right")
    codes = np.asarray([-u for u in values[::-1]] + values)[idx]
    if match:
        a = half(a / rms(codes))
    return mu, scale, a, codes


def decode(pack, R):
    mu, s, a, c = pack
    return mu + s * ((a * c) @ R)


def fused_scores(q, pack, R):
    mu, s, a, c = pack
    return (q @ mu.T + ((q * s) @ R.T @ c.T) * a.T) / np.sqrt(D)


def fused_values(p, pack, R):
    mu, s, a, c = pack
    return p.sum(axis=-1, keepdims=True) * mu + ((p @ (c * a)) @ R) * s


def cache_bytes(balanced=False, ctx=131072):
    def one(local, bits):
        B = 64 if local else 128
        blocks = 18 if local else (ctx + 127) // 128
        return (256 + (0 if local else 4)) * 4096 + blocks * (
            8192 + B * (32 + 128 * bits)
        )

    return (
        40 * one(True, 4 + balanced)
        + 7 * one(False, 5 + balanced)
        + one(False, 5 + 2 * balanced)
    )


if __name__ == "__main__":
    rng = np.random.default_rng(432)
    for B in (64, 128):
        R = rotation(3, 4)
        x = half(
            rng.normal(size=(B, D)) * np.exp(rng.normal(size=D)) + rng.normal(size=D)
        )
        q = rng.normal(size=(3, D))
        p = rng.random((3, B)) / B
        for b in (None, 2, 3, 4):
            pack = seal(x, R, b)
            y = decode(pack, R)
            if b is None:
                np.testing.assert_allclose(y, x, atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                q @ y.T / np.sqrt(D), fused_scores(q, pack, R), atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                p @ y, fused_values(p, pack, R), atol=1e-10, rtol=0
            )
    print("Roundtrip (no rounding of codes) and fused identities OK")
    print("KV bytes at 131072", cache_bytes(), cache_bytes(True))
