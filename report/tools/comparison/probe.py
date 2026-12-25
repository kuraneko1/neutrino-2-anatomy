import json
import os
import pathlib

import numpy as np

p = pathlib.Path(os.environ["N2_TEMP"])
h = (p / "head").read_bytes()
base = int.from_bytes(h[:8], "little") + 8
m = json.loads(h[8:base])
chunks = [("head", -base, len(h) - base)] + json.loads((p / "parts").read_text())


def get(k):
    i = m["model.llm." + k]
    a, b = i["data_offsets"]
    for name, x, y in chunks:
        if x <= a and b <= y:
            data = (p / name).read_bytes()[a - x : b - x]
            if i["dtype"] == "F32":
                return np.frombuffer(data, "<f4").reshape(i["shape"])
            assert i["dtype"] == "BF16"
            return (
                (np.frombuffer(data, "<u2").astype(np.uint32) << 16)
                .view(np.float32)
                .reshape(i["shape"])
            )
    raise ValueError(k)


n = np.load(p / "n2.npz")


def stats(a, b):
    a = a.ravel().astype("d")
    b = b.ravel().astype("d")
    return [
        np.mean(a == b),
        np.linalg.norm(a - b) / np.linalg.norm(a),
        a @ b / np.linalg.norm(a) / np.linalg.norm(b),
        np.std(a),
        np.std(b),
    ]
