import io
import sys

import numpy as np
from n2 import DEFAULT, Weights
from runtime import locate

locate()
import torch
from _gpu import _codec as codec

w = Weights(DEFAULT)
d = {}
for (g, k), (desc, off, n, s) in w.index.items():
    if g == "bias":
        d[k] = w.array(g, k)
    if g != "side":
        continue
    m = desc[-1]
    b = w.read(g, k)
    if m["mode"] == "q8_g64":
        q = np.frombuffer(b, "u1", count=m["q_len"]).astype(np.float32) - 127
        x = q.reshape(-1, 64) * np.frombuffer(b, "<f2", offset=m["q_len"])[
            :, None
        ].astype(np.float32)
    elif m["dtype"] == "torch.bfloat16":
        x = (np.frombuffer(b, "<u2").astype(np.uint32) << 16).view(np.float32)
    else:
        x = np.frombuffer(b, "<f4")
    d[k] = x.reshape(m["shape"])
    if m["mode"] == "q8_g64":
        ref = codec._dequant_side_entry(b, m, torch.device("cpu")).float().numpy()
        expected = torch.from_numpy(d[k])
        if m["orig_dtype"] == "torch.bfloat16":
            expected = expected.bfloat16().float()
        np.testing.assert_array_equal(ref, expected.numpy())
        d[k] = ref
buf = io.BytesIO()
np.savez(buf, **d)
sys.stdout.buffer.write(buf.getvalue())
