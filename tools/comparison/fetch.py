import concurrent.futures
import json
import os
import pathlib
import time

import requests

p = pathlib.Path(os.environ["N2_TEMP"])
url = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/model-00001-of-00001.safetensors"


def get(t):
    name, start, end = t
    out = p / name
    if out.exists() and out.stat().st_size == end - start:
        return
    for i in range(4):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={start}-{end - 1}"},
                timeout=30,
                stream=True,
            ) as r:
                assert r.status_code == 206 and r.headers["Content-Range"].startswith(
                    f"bytes {start}-{end - 1}/"
                ), (r.status_code, r.headers.get("Content-Range"))
                data = r.content
                assert len(data) == end - start
                out.write_bytes(data)
                print(name, len(data), flush=True)
                return
        except Exception as e:
            print(name, str(e)[:90], flush=True)
            time.sleep(1)
    raise ValueError(name)


if __name__ == "__main__":
    get(("head", 0, 1200000))
    h = (p / "head").read_bytes()
    base = int.from_bytes(h[:8], "little") + 8
    m = json.loads(h[8:base])
    parts = [
        ("norm", *m["model.llm.norm.weight"]["data_offsets"]),
        ("embednorm", *m["model.llm.embed_norm.weight"]["data_offsets"]),
    ]
    for li in range(24):
        d = {
            k.split(f"layers.{li}.")[1]: v["data_offsets"]
            for k, v in m.items()
            if k.startswith(f"model.llm.layers.{li}.") and v["dtype"] == "BF16"
        }
        parts.extend(
            [
                (
                    f"a{li}",
                    d["attn.attn_sink_proj.weight"][0],
                    d["attn.attn_sink_proj.weight"][1],
                ),
                (f"b{li}", d["attn.gate_attn.weight"][1], d["attn.wk_dv.weight"][0]),
                (f"c{li}", d["attn.wv_dv.weight"][1], max(v[1] for v in d.values())),
            ]
        )
    (p / "parts").write_text(json.dumps(parts))
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(get, [(name, a + base, b + base) for name, a, b in parts]))
