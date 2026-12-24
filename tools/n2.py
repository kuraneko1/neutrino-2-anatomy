"""Read-only analysis of Neutrino-2 server FERMV510. Summary needs only Python."""

import argparse
import csv
import hashlib
import json
import math
import os
import struct
import sys
import zlib
from collections import Counter
from pathlib import Path

DEFAULT = os.environ.get("N2_WEIGHTS", "neutrino-2-server.weights")


def check(ok, what):
    if not ok:
        raise ValueError(what)


class Weights:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as f:
            magic, size, digest = struct.unpack("<8sI32s", f.read(44))
            check(magic == b"FERMV510" and 0 < size < 16777216, "unexpected header")
            data = f.read(size)
        check(hashlib.sha256(data).digest() == digest, "header SHA-256")
        raw = zlib.decompress(data)
        self.header_lengths = [size, len(raw)]
        self.meta = json.loads(raw)
        check(self.meta["format"] == "fermion_v51_wire_v1", "unsupported format")
        off = self.meta["header_bytes"]
        check(off >= size + 44, "overlap")
        self.index = {}
        for desc, length, sha in self.meta["entries"]:
            key = tuple(desc[:2])
            check(key not in self.index and length >= 0, key)
            self.index[key] = (desc, off, length, sha)
            off += length
        check(
            off == self.meta["total_bytes"] == self.path.stat().st_size, "size mismatch"
        )

    def read(self, group, key, start=0, length=None):
        _, off, n, sha = self.index[group, key]
        if length is None:
            length = n - start
        check(0 <= start <= start + length <= n, key)
        with self.path.open("rb") as f:
            f.seek(off + start)
            data = f.read(length)
        check(len(data) == length, key)
        if length == n and sha:
            check(hashlib.sha256(data).hexdigest() == sha, (group, key))
        return data

    def array(self, group, key):
        import numpy as np

        d = self.index[group, key][0]
        check(d[2] == "array", key)
        return np.frombuffer(self.read(group, key), d[3]).reshape(d[4])

    def const(self, group, key):
        d = self.index[group, key][0]
        check(d[2] == "const", key)
        return d[-1]

    def write_expert_rates(self, stream):
        """Emit file-order expert IDs within each layer, without row scales."""
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["layer", "expert_id", "gu_bpw", "down_bpw"])
        for layer in range(24):
            group = f"L{layer:02d}"
            gu, down = (self.read(group, side + "::rates") for side in ("gu", "dn"))
            check(len(gu) == len(down) == 128, group)
            for eid, (g, d) in enumerate(zip(gu, down, strict=True)):
                check(4 <= g <= 8 and 4 <= d <= 8, (group, eid))
                writer.writerow([layer, eid, f"{g / 4:.2f}", f"{d / 4:.2f}"])

    def summary(self):
        sizes, params, formats = Counter(), Counter(), Counter()
        sizes["header"] = self.meta["header_bytes"]
        layers = {}
        for (g, k), (d, _, n, _) in self.index.items():
            if "::" in k:
                side, name = k.split("::")
                cat = "MoE_" + side
                if name == "shape":
                    e, rows, cols = d[-1]
                    params[cat] += e * rows * cols
                    rates = Counter(self.read(g, side + "::rates"))
                    check(
                        sum(rates.values()) == e and set(rates) <= set(range(4, 9)), g
                    )
                    for r, count in rates.items():
                        p = self.index[g, side + "::p_r" + str(r)]
                        check(p[2] * 32 == count * rows * cols * r, (g, side, r))
                    layers.setdefault(g, {})[side] = dict(sorted(rates.items()))
            elif ".self_attn." in g:
                cat = "attention"
                if k == "shape":
                    params[cat] += math.prod(d[-1])
                    formats[
                        "NF%d_g%d" % (self.const(g, "bits"), self.const(g, "gsize"))
                    ] += 1
                if k == "eora_A":
                    formats["EoRA_rank_%d" % d[-1][1]] += 1
            elif g == "side":
                cat = "side_" + d[-1]["mode"]
                params[cat] += math.prod(d[-1]["shape"])
            else:
                cat = g
                if g in ("embed", "head"):
                    params[g] += d[-1]["NV"] * d[-1]["C"]
                if g == "bias":
                    params[g] += math.prod(d[-1])
            sizes[cat] += n
        check(sum(sizes.values()) == self.meta["total_bytes"], "accounting")
        rates = {}
        for side in ("gu", "dn"):
            hist = sum((Counter(x[side]) for x in layers.values()), Counter())
            rates[side] = dict(sorted(hist.items()))
        total = sum(params.values())
        pairs = Counter()
        for layer in layers:
            pairs.update(
                zip(
                    self.read(layer, "gu::rates"),
                    self.read(layer, "dn::rates"),
                    strict=True,
                )
            )
        matrix = [[pairs[i, j] for j in range(4, 9)] for i in range(4, 9)]
        return dict(
            header_lengths=self.header_lengths,
            gu_dn_pairs=matrix,
            entries=len(self.index),
            bytes=dict(sizes),
            parameters=dict(params),
            total_params=total,
            effective_bpw=sum(sizes.values()) * 8 / total,
            ratio_vs_16bit=2 * total / sum(sizes.values()),
            attention=formats,
            expert_counts=rates,
            layers=layers,
            vocab={g: self.index[g, "vocab_v51"][0][-1] for g in ("embed", "head")},
        )

    def verify(self):
        whole = hashlib.sha256()
        count = 0
        with self.path.open("rb") as f:
            whole.update(f.read(self.meta["header_bytes"]))
            for d, off, n, sha in self.index.values():
                if not n:
                    continue
                chunk = hashlib.sha256()
                while n:
                    block = f.read(min(n, 4 << 20))
                    check(block, "truncated payload")
                    n -= len(block)
                    chunk.update(block)
                    whole.update(block)
                check(chunk.hexdigest() == sha, d[:2])
                count += 1
        return dict(verified_chunks=count, sha256=whole.hexdigest())


# The tail-biting stream advances r bits per four weights. Read three bytes
# around each state boundary, wrapping to the end of the same tile when necessary.
def states(packed, r):
    import numpy as np

    check(packed.shape[1] == 18 * r and 4 <= r <= 8, "tile shape")
    end = np.arange(1, 145) * r
    j = (end - 1) // 8
    x = packed[:, j - 2].astype(np.uint32) << 16
    x |= packed[:, j - 1].astype(np.uint32) << 8
    x |= packed[:, j]
    return (x >> (-end % 8)).astype(np.uint16)


def table(base):
    import numpy as np

    x = np.arange(65536, dtype=np.uint32)
    x = ((x ^ (x >> 8)) * 34997) & 65535
    x = ((x ^ (x >> 7)) * 56109) & 65535
    x ^= x >> 9
    j = np.arange(4)
    vals = base[(x & 1023)[:, None], (j + (x >> 14)[:, None]) % 4]
    signs = 1 - 2 * ((x[:, None] >> (10 + j)) & 1).astype(np.float32)
    return vals.astype(np.float32) / 36 * signs


def inverse(x, layer, name):
    import torch

    def rng(label):
        return torch.Generator().manual_seed(zlib.crc32(label.encode()))

    c = x.shape[-1]
    b = {1152: 128, 2304: 256, 3072: 1024}[c]
    k = c // b
    signs = torch.where(
        torch.rand(c, generator=rng(f"{layer}:{name}")) < 0.5, -1.0, 1.0
    )
    a = torch.randn(
        k, k, dtype=torch.float64, generator=rng(f"v51_Q:{layer}:{name}:{k}")
    )
    q, r = torch.linalg.qr(a)
    q = (q * torch.where(r.diag() < 0, -1.0, 1.0)).float()
    h = torch.ones(1, 1)
    while len(h) < b:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    return ((q.T @ x.reshape(-1, k, b)) @ (h / math.sqrt(b))).reshape_as(x) * signs


def expert(w, layer, side, eid, rotated=False):
    import numpy as np
    import torch

    g, prefix = f"L{layer:02d}", side + "::"
    e, rows, cols = w.const(g, prefix + "shape")
    check(0 <= eid < e, "expert id")
    rates = w.read(g, prefix + "rates")
    r = rates[eid]
    size = rows * cols * r // 32
    offset = rates[:eid].count(r) * size
    p = w.read(g, prefix + "p_r" + str(r), offset, size)
    u = states(np.frombuffer(p, np.uint8).reshape(-1, 18 * r), r)
    cb = table(w.array("lut", "exp_lut_i8"))
    alpha = w.array(g, prefix + "alpha")[eid].astype(np.float32).clip(min=1e-6)
    x = torch.from_numpy(cb[u].reshape(rows, cols) * alpha[:, None])
    return x if rotated else inverse(x, layer, side)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", nargs="?", default=DEFAULT)
    p.add_argument(
        "--verify",
        action="store_true",
        help="check every payload and compute whole-file SHA-256",
    )
    p.add_argument(
        "--index", action="store_true", help="include full metadata and byte offsets"
    )
    p.add_argument(
        "--rates-csv",
        action="store_true",
        help="write both per-expert code rates as CSV",
    )
    p.add_argument("--expert", nargs=3, metavar=("LAYER", "gu_OR_dn", "ID"))
    p.add_argument("--rotated", action="store_true", help="skip inverse rotation")
    p.add_argument("--out", help="save one float32 matrix as .npy")
    args = p.parse_args()
    if args.rates_csv and (
        args.verify or args.index or args.expert or args.out or args.rotated
    ):
        p.error("--rates-csv accepts only the checkpoint path")
    w = Weights(args.path)
    if args.rates_csv:
        w.write_expert_rates(sys.stdout)
        return
    if args.expert:
        li, side, eid = args.expert
        x = expert(w, int(li), side, int(eid), args.rotated)
        print(x.shape, x.dtype, "std", x.std().item(), "row0", x[0, :6])
        if args.out:
            import numpy as np

            with open(args.out, "xb") as f:
                np.save(f, x.numpy())
        return
    info = w.summary()
    if args.verify:
        info.update(w.verify())
    if args.index:
        info["index"] = list(w.index.values())
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
