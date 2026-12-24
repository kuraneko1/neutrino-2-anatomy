"""Compare the recovered Metal centroids to optimal scalar centroids.
Distribution of one coordinate of a uniform vector on the radius sqrt(d) sphere.
"""

import numpy as np
from scipy.special import beta, betainc, ndtr
from whiten import half, levels, thresholds


def lloyd(bits, d):
    # Positive half only. Truncation at 11 sigma for the Gaussian control.
    edges = np.linspace(0, 3.0, 2 ** (bits - 1) + 1)
    edges[-1] = np.sqrt(d) if d else 11
    for _ in range(5000):
        if d:
            p = betainc(0.5, (d - 1) / 2, (edges**2 / d).clip(0, 1)) / 2
            m = (
                -np.sqrt(d)
                / (d - 1)
                / beta(0.5, (d - 1) / 2)
                * (1 - edges**2 / d).clip(0, 1) ** ((d - 1) / 2)
            )
        else:
            p = ndtr(edges)
            m = -np.exp(-(edges**2) / 2) / np.sqrt(2 * np.pi)
        vals = np.diff(m) / np.diff(p)
        nxt = (vals[1:] + vals[:-1]) / 2
        if np.max(abs(nxt - edges[1:-1])) < 1e-13:
            return vals, nxt
        edges[1:-1] = nxt
    raise RuntimeError("no convergence")


if __name__ == "__main__":
    for bits in (2, 3, 4):
        for d in (128, None):
            v, t = lloyd(bits, d)
            print(
                bits,
                d,
                "max centroid delta",
                max(abs(half(v) - levels[bits])),
                "max threshold delta",
                max(abs(t - thresholds[bits])),
                "levels",
                v,
            )
