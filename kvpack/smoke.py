"""Query a local patched llama-server after crossing multiple block boundaries."""

import argparse
import json
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8080)
    opt = p.parse_args()
    for n in (0, 80, 9):
        text = (
            "The shipment number is 752491.\n"
            + "".join(f"Log entry {i}: this meeting is over.\n" for i in range(n))
            + "What is the shipment number mentioned at the beginning? Output just its six digits."
        )
        body = dict(
            model="local",
            messages=[dict(role="user", content=text)],
            temperature=0,
            cache_prompt=False,
            max_tokens=32,
        )
        req = Request(
            f"http://127.0.0.1:{opt.port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-type": "application/json"},
        )
        with urlopen(req, timeout=120) as resp:
            d = json.load(resp)
        msg = d["choices"][0]["message"]["content"] or ""
        print(
            "prompt tokens",
            d["usage"]["prompt_tokens"],
            "contains expected number",
            "752491" in msg,
            repr(msg[:140]),
        )


if __name__ == "__main__":
    main()
