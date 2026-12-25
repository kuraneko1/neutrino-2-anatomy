"""Read only the pinned Inkling safetensors header and count logical weights."""

import json
import math
from urllib.request import Request, urlopen

REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
URL = f"https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/{REVISION}/model-00001-of-00001.safetensors"


def inventory():
    req = Request(URL, headers={"Range": "bytes=0-148415"})
    with urlopen(req, timeout=30) as response:
        cr = response.headers.get("Content-Range", "")
        if response.status != 206 or not cr.startswith("bytes 0-148415/"):
            raise ValueError("Expected a partial response for the pinned header")
        data = response.read()
    assert len(data) == int.from_bytes(data[:8], "little") + 8
    header = json.loads(data[8:])
    header.pop("__metadata__", None)
    visual = text = aux = vision_bytes = 0
    for name, d in header.items():
        n = math.prod(d["shape"])
        if name.startswith("model.visual."):
            visual += n
            start, end = d["data_offsets"]
            vision_bytes += end - start
        elif ".experts." in name:
            if not name.endswith(("w13_weight", "w2_weight")):
                aux += 1
                continue
            # The first 20 layers pack two 4-bit expert values per byte.
            layer = int(name.split(".")[3])
            assert d["dtype"] == ("U8" if layer < 20 else "F8_E4M3")
            text += n * (2 if layer < 20 else 1)
        else:
            assert name.startswith("model.llm.")
            text += n
    return {
        "revision": REVISION,
        "main_file_bytes": int(cr.split("/")[-1]),
        "header_bytes": len(data),
        "tensors": len(header),
        "expert_metadata_tensors": aux,
        "vision_elements": visual,
        "vision_bytes": vision_bytes,
        "text_elements_with_padding": text,
        "total_elements": visual + text,
        "embedding_shape": header["model.llm.embed.weight"]["shape"],
        "head_shape": header["model.llm.unembed.weight"]["shape"],
    }


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))
