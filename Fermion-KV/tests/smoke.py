"""Query a local patched llama-server after crossing multiple block boundaries."""

import argparse
import json
import sys
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8080)
    opt = p.parse_args()
    failures = 0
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
            max_tokens=128,
            reasoning_format="deepseek",
        )
        req = Request(
            f"http://127.0.0.1:{opt.port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-type": "application/json"},
        )
        with urlopen(req, timeout=120) as resp:
            d = json.load(resp)
        msg = d["choices"][0]["message"].get("content") or ""
        ok = "752491" in msg
        print(
            "prompt tokens",
            d["usage"]["prompt_tokens"],
            "contains expected number",
            ok,
            repr(msg[:140]),
        )
        if not ok:
            failures += 1
    if failures:
        sys.exit(f"{failures} smoke check(s) failed")


if __name__ == "__main__":
    main()
