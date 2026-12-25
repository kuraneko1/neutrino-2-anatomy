"""Layer-0 KV ablation with the installed CPU reference."""

import json
import sys
from pathlib import Path

from inputs import check_inputs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from n2 import DEFAULT
from runtime import locate

weights = check_inputs(DEFAULT)
from whiten import decode, rotation, seal

locate()
import numpy as np
import torch
from _gpu import _codec as c
from _gpu import _model as m
from tokenizers import Tokenizer

root = weights.parent
tokens = (
    Tokenizer.from_file(str(root / "tokenizer.json"))
    .encode((root / "README.md").read_text(encoding="utf-8"))
    .ids
)
assert len(tokens) >= 3072
torch.set_grad_enabled(False)
w = c.load_packed_weights(str(weights), device="cpu", memory_mode="compact")
model = m.Neutrino2ForgeModel(w).eval()


class Done(Exception):
    pass


def intercept(*args, **kwargs):
    global batch
    batch = (args, kwargs)
    raise Done


attention = m.run_attention
m.run_attention = intercept
try:
    model.forward_hidden(torch.tensor(tokens[:3072], dtype=torch.long).reshape(3, 1024))
except Done:
    pass
finally:
    m.run_attention = attention
args, kw = batch
assert args[0].shape == (3, 24, 1024, 128)


def output(k, v):
    a = list(args)
    a[1] = torch.as_tensor(k).to(a[1].dtype)
    a[2] = torch.as_tensor(v).to(a[2].dtype)
    # The final block remains uncompressed. Score first 63 queries of that block.
    return attention(*a, **kw)[:, -64:-1, :].float().numpy().astype(float)


xs = [x.float().numpy().astype(float) for x in args[1:3]]
ref = output(*xs)
assert np.isfinite(ref).all()


def error(y, x):
    return float(np.linalg.norm(y - x) / np.linalg.norm(x))


results = {}
for name, center, alpha, match in [
    ("rotate", False, 0, True),
    ("center", True, 0, True),
    ("sqrt", True, 0.5, True),
    ("standard", True, 1, True),
    ("no_match", True, 1, False),
]:
    out = []
    for x in xs:
        y = x.copy()
        for head in range(8):
            R = rotation(0, head)
            blocks = x[:, head, :960, :].reshape(-1, 64, 128)
            pack = seal(blocks, R, 2, alpha=alpha, center=center, match=match)
            y[:, head, :960, :] = decode(pack, R).reshape(3, 960, 128)
        out.append(y)
    att = output(*out)
    results[name] = dict(
        K=error(out[0][:, :, :960], xs[0][:, :, :960]),
        V=error(out[1][:, :, :960], xs[1][:, :, :960]),
        attention=error(att, ref),
        segments=[error(y, x) for y, x in zip(att, ref)],
    )

print(json.dumps(results, indent=2))
