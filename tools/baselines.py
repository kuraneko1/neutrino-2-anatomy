"""Rebuild a size comparison with the published GGUF file metadata."""

import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "0bdc580634ceac4c4d921f452777bf44228de9af"
REPO = "ggml-org/Inkling-2-Mini-GGUF"
ROOT = Path(__file__).resolve().parents[1]


def scalar_example():
    """Illustrative symmetric endpoint grids. Zero lies between levels.
    NF4 coordinates follow QLoRA Appendix E, arXiv:2305.14314.
    """
    weights = [0.10, -0.12, 0.95, -1.05]
    maximum = max(map(abs, weights))
    magnitude = sum(map(abs, weights)) / len(weights)
    nf4 = [
        -1,
        -0.6961928,
        -0.52507305,
        -0.39491749,
        -0.28444138,
        -0.18477343,
        -0.09105004,
        0,
        0.0795803,
        0.1609302,
        0.2461123,
        0.33791524,
        0.44070983,
        0.562617,
        0.72295684,
        1,
    ]
    grids = {
        f"INT{bits}": [maximum * (2 * i / (2**bits - 1) - 1) for i in range(2**bits)]
        for bits in (4, 2)
    }
    grids["NF4"] = [maximum * x for x in nf4]
    grids["sign"] = [-magnitude, magnitude]
    result = {"input": weights}
    for key, grid in grids.items():
        result[key] = [round(min(grid, key=lambda v: abs(v - w)), 3) for w in weights]
    return result


def fixed_shapes(summary):
    """GU and Down only. INT and sign use 16 bits per 128, NF4 uses 32 per 64."""
    keys = ["MoE_gu", "MoE_dn"]
    n = sum(summary["parameters"][k] for k in keys)
    stored = sum(summary["bytes"][k] for k in keys)
    assert n % 128 == 0
    return {str(b): (b * n + 16 * (n // 128)) // 8 for b in [1, 2, 3, 4, 8]} | {
        "NF4_FP32_scale_64": n // 2 + 4 * (n // 64),
        "Neutrino-2": stored,
    }


if __name__ == "__main__":
    url = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    with urlopen(url, timeout=30) as response:
        info = json.load(response)
    assert info["sha"] == REVISION
    files = {
        r["rfilename"]: r["size"]
        for r in info["siblings"]
        if r["rfilename"].startswith("Inkling-2-Mini-")
        and r["rfilename"].endswith(".gguf")
    }
    assert len(files) == 4
    model = json.loads((ROOT / "data/analysis.json").read_text())
    print(
        json.dumps(
            {
                "source": url,
                "scalar_example": scalar_example(),
                "gguf_bytes": files,
                "expert_bytes": fixed_shapes(model),
            },
            indent=2,
        )
    )
