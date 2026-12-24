"""Rebuild a size comparison with the published GGUF file metadata."""

import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "0bdc580634ceac4c4d921f452777bf44228de9af"
REPO = "ggml-org/Inkling-2-Mini-GGUF"
ROOT = Path(__file__).resolve().parents[1]


def fixed_shapes(summary):
    """Replace only GU and Down. One 16-bit scale per 128 weights."""
    keys = ["MoE_gu", "MoE_dn"]
    n = sum(summary["parameters"][k] for k in keys)
    stored = sum(summary["bytes"][k] for k in keys)
    assert n % 128 == 0
    return {str(b): (b * n + 16 * (n // 128)) // 8 for b in [1, 2, 3, 4, 8]} | {
        "Neutrino-2": stored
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
            {"source": url, "gguf_bytes": files, "expert_bytes": fixed_shapes(model)},
            indent=2,
        )
    )
