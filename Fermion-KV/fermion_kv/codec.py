# SPDX-License-Identifier: MIT
"""Independent, portable PyTorch implementation. Layout: [batch, KV heads, time, dimension]."""

from dataclasses import dataclass
from functools import lru_cache

import torch

_LEVELS = {
    2: (0.4521484375, 1.5048828125),
    3: (0.24365234375, 0.75146484375, 1.333984375, 2.12890625),
    4: (
        0.125244140625,
        0.379150390625,
        0.64306640625,
        0.92431640625,
        1.2333984375,
        1.58984375,
        2.033203125,
        2.677734375,
    ),
}
_CUTS = {
    2: (0.97832,),
    3: (0.497485, 1.04274, 1.731665),
    4: (0.252175, 0.511155, 0.78378, 1.07904, 1.411755, 1.81107, 2.3549),
}


def _hadamard(x):
    shape = x.shape
    w = 1
    while w < shape[-1]:
        a, b = x.reshape(*shape[:-1], -1, 2, w).unbind(-2)
        x = torch.stack((a + b, a - b), dim=-2).reshape(shape)
        w *= 2
    return x * (shape[-1] ** -0.5)


@lru_cache(maxsize=256)
def _signs(layer, heads, dim, device):
    # One 32-bit hash per (head, lane). The low bits select the signs.
    mask = 0xFFFFFFFF
    seed = (layer * 0x9E3779B9 & mask) ^ 0x51A7C3
    rows = []
    for h in range(heads):
        signs = []
        for lane in range(32):
            x = (seed * 0x9E3779B1 ^ h * 0x85EBCA77 ^ lane * 0xC2B2AE3D) & mask
            x = (x ^ (x >> 16)) * 2146121005 & mask
            x = (x ^ (x >> 15)) * 2221713035 & mask
            x ^= x >> 16
            signs.extend(1 - 2 * ((x >> i) & 1) for i in range(dim // 32))
        rows.append(signs)
    return torch.tensor(rows, device=device, dtype=torch.float32).view(
        1, heads, 1, 1, dim
    )


def _rms(x):
    return (x.square().mean(-1, keepdim=True) + 1e-12).sqrt()


def _tables(bits, device):
    pos = _LEVELS[bits]
    edges = _CUTS[bits]
    return (
        torch.tensor(
            [-i for i in reversed(pos)] + list(pos), device=device, dtype=torch.float32
        ),
        torch.tensor(
            [-i for i in reversed(edges)] + [0.0] + list(edges),
            device=device,
            dtype=torch.float32,
        ),
    )


def _validate(x):
    if x.ndim != 4 or min(x.shape) < 1 or x.shape[-1] not in (64, 128, 256):
        raise ValueError("Expected [batch, KV heads, tokens, 64|128|256]")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Expected FP16, BF16 or FP32")
    if x.requires_grad:
        raise ValueError("Inference only. Use torch.inference_mode().")


@dataclass(frozen=True)
class Packed:
    codes: torch.Tensor
    mean: torch.Tensor
    scale: torch.Tensor
    gain: torch.Tensor
    bits: int
    layer: int
    dtype: torch.dtype

    @property
    def nbytes(self):
        return sum(t.nbytes for t in (self.codes, self.mean, self.scale, self.gain))

    def unpack(self):
        """Reconstruct a dense tensor for the current attention call."""
        batch, heads, blocks, _, dim = self.mean.shape
        device = self.codes.device
        levels, _ = _tables(self.bits, device)
        x = self.codes.unsqueeze(-1) >> torch.arange(
            8, device=device, dtype=torch.uint8
        )
        x = (x & 1).flatten(-2)
        ids = sum(x[..., j, :] << j for j in range(self.bits))
        c = levels[ids.transpose(-1, -2).reshape(batch, heads, blocks, -1, dim).long()]
        z = _hadamard(c * self.gain.float()) * _signs(self.layer, heads, dim, device)
        out = (self.mean.float() + self.scale.float() * z).flatten(2, 3)
        return out.clamp(-65504.0, 65504.0).to(self.dtype)


def pack(x, bits=3, *, layer=0, block=128, alpha=1.0):
    """Pack complete blocks. Saturate to the FP16 range and propagate NaNs."""
    _validate(x)
    if bits not in _LEVELS or block not in (64, 128) or x.shape[2] % block:
        raise ValueError("Use 2, 3 or 4 bits and complete blocks of 64 or 128 tokens")
    if alpha not in (1.0, 0.5):
        raise ValueError("alpha must be 1.0 (stddev) or 0.5 (sqrt stddev)")
    b, h, t, d = x.shape
    values, cuts = _tables(bits, x.device)
    y = x.float().clamp(-65504.0, 65504.0).half().float().reshape(b, h, t // block, block, d)
    mean = y.mean(-2, keepdim=True).clamp(-65504.0, 65504.0).half()
    # Two-pass variance around FP16-rounded mean avoids catastrophic cancellation on
    # large-DC-bias channels and prevents scale underflow / rms(z) FP16 overflow.
    var = (y - mean.float()).square().mean(-2, keepdim=True)
    sigma = (var + 1e-8).sqrt().clamp_min(1e-4)
    scale_f = sigma.sqrt() if alpha == 0.5 else sigma
    scale = scale_f.clamp_max(65504.0).half().float().clamp_min(1e-4).half()
    z = (y - mean.float()) / scale.float()
    norm = _rms(z).clamp_max(65504.0).half().float()
    r = _hadamard(z * _signs(layer, h, d, x.device) / norm.clamp_min(1e-6))
    ids = torch.bucketize(r.contiguous(), cuts, right=True)
    gain = (norm / _rms(values[ids])).clamp_max(65504.0).half()
    # Four bytes per bit plane. Within each byte the lowest lane comes first.
    u = (
        ids.to(torch.uint8)
        .reshape(b, h, t // block, block, 32, d // 32)
        .transpose(-1, -2)
    )
    planes = torch.stack([(u >> i) & 1 for i in range(bits)], dim=-2).unflatten(
        -1, (4, 8)
    )
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    codes = (planes << shifts).sum(-1, dtype=torch.uint8).contiguous()
    return Packed(codes, mean, scale, gain, bits, layer, x.dtype)


class PackedLayer:
    """Append-only inference cache for one layer. Keeps a dense prefix and unsealed tail."""

    def __init__(
        self, layer=0, key_bits=3, value_bits=2, block=128, prefix=4, hold=8, alpha=1.0
    ):
        if (
            key_bits not in _LEVELS
            or value_bits not in _LEVELS
            or block not in (64, 128)
            or min(prefix, hold) < 0
        ):
            raise ValueError("Invalid KV layout")
        if alpha not in (1.0, 0.5):
            raise ValueError("alpha must be 1.0 (stddev) or 0.5 (sqrt stddev)")
        self.layer = layer
        self.bits = (key_bits, value_bits)
        self.block = block
        self.prefix = prefix
        self.hold = hold
        self.alpha = alpha
        self.reset()

    def reset(self):
        self.length = 0
        self.sealed = 0
        self.parts = [[], []]
        self.first = []
        self.tail = []

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.first + self.tail) + sum(
            p.nbytes for side in self.parts for p in side
        )

    def update(self, key, value):
        _validate(key)
        _validate(value)
        if (
            key.shape != value.shape
            or key.device != value.device
            or key.dtype != value.dtype
        ):
            raise ValueError("K and V must have matching shapes, devices and dtypes")
        if self.length:
            old = self.first[0]
            if (
                old.shape[:2] != key.shape[:2]
                or old.shape[-1] != key.shape[-1]
                or old.device != key.device
                or old.dtype != key.dtype
            ):
                raise ValueError("Reset the cache before changing its layout")
        total = self.length + key.shape[2]
        first = min(total, self.prefix)
        stop = first + max(0, total - first - self.hold) // self.block * self.block
        views = []
        tails = []
        new_first = []
        new_parts = []
        for i, x in enumerate((key, value)):
            if self.length:
                x = torch.cat(
                    [
                        self.first[i],
                        *(p.unpack() for p in self.parts[i]),
                        self.tail[i],
                        x,
                    ],
                    dim=2,
                )
            views.append(x)
            # Cloning is important: a tiny slice must not pin the full dense history.
            new_first.append(x[:, :, :first].clone())
            tails.append(x[:, :, stop:].clone())
            start = first + self.sealed
            new_parts.append(
                pack(
                    x[:, :, start:stop],
                    self.bits[i],
                    layer=self.layer,
                    block=self.block,
                    alpha=self.alpha,
                )
                if start < stop
                else None
            )
        self.first, self.tail = new_first, tails
        for i, p in enumerate(new_parts):
            if p is not None:
                self.parts[i].append(p)
        self.length, self.sealed = total, stop - first
        return tuple(views)
