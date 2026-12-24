import csv
import pathlib
from collections import defaultdict

import numpy as np
from probe import get, m, n, stats

rows = []
pairs = defaultdict(list)


def add(group, layer, x, y):
    assert x.shape == y.shape, (group, x.shape, y.shape)
    pairs[group].append((x.ravel(), y.ravel()))
    d = y.astype("d") - x
    rows.append(
        [
            group,
            layer,
            x.size,
            int(np.count_nonzero(d)),
            np.sqrt(np.mean(d * d)),
            np.linalg.norm(d) / np.linalg.norm(x.astype("d")),
        ]
    )


for i in range(24):
    prefix = f"layers.{i}."

    def test(group, a, b):
        add(group, i, get(prefix + a), n[prefix + b])

    add(
        "router_bias", i, get(prefix + "mlp.gate.bias"), n["e_score_correction_bias"][i]
    )
    test("sink", "attn.attn_sink_proj.weight", "self_attn.sink_proj.weight")
    test("q_norm", "attn.q_l2_clip.scale", "self_attn.q_proj.norm.scale")
    test(
        "rel_norm",
        "attn.rel_l2_clip.scale",
        "self_attn.relative_position_bias.norm.scale",
    )
    test(
        "rel_proj", "attn.rel_logits_proj.proj", "self_attn.relative_position_bias.proj"
    )
    test("attn_conv", "attn_sconv.weight", "post_attention_convolution.conv1d.weight")
    test("mlp_conv", "mlp_sconv.weight", "post_mlp_convolution.conv1d.weight")
    test("mlp_norm", "mlp_norm.weight", "post_attention_layernorm.weight")
    if i % 6 != 5:
        test("attn_norm", "attn_norm.weight", "input_layernorm.weight")
    else:
        for t in "qkv":
            test("input_norm", t + "_input_norm.weight", t + "_input_layernorm.weight")
    for t in "kv":
        a = "attn." + t + "_sconv."
        b = "self_attn." + t + "_proj.sconv."
        if i % 6 != 5:
            test("kv_conv", a + "weight", b + "conv1d.weight")
        else:
            test("kv_static", a + "static_w", b + "static_weight")
            test("kv_proj", a + "weight_proj", b + "weight_proj.weight")
    test("router_q8", "mlp.gate.weight", "mlp.gate.weight")
    if 6 <= i < 18:
        for t, src in [("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp")]:
            for a, b in [
                ("down", "down"),
                ("forget", "forget_gate"),
                ("gain", "message_gate"),
            ]:
                test(
                    "controller_q8",
                    "controllers." + src + "." + a + "_weight",
                    t + "_message_gate." + b + "_proj.weight",
                )
add("embed_norm", "-", get("embed_norm.weight"), n["embed_tokens.embed_norm.weight"])
add("final_norm", "-", get("norm.weight"), n["norm.weight"])
a = np.concatenate(
    [
        get(k[10:]).reshape(-1, 2304)
        for k in m
        if k.startswith("model.llm.attn_res.") or k.startswith("model.llm.middle_cycle")
    ]
)
b = np.concatenate([n[k].reshape(-1, 2304) for k in n if k.endswith(".query")])
sim = (a / np.linalg.norm(a, axis=1, keepdims=True)) @ (
    b / np.linalg.norm(b, axis=1, keepdims=True)
).T
assert len(set(sim.argmax(0))) == len(a) == len(b)
print("min query cosine", sim.max(0).min())
add("queries_fp32", "-", a[sim.argmax(0)], b)
with (pathlib.Path("weight_diff.csv")).open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["group", "layer", "elements", "changed", "rms_diff", "relative_l2"])
    w.writerows(rows)
for key, arr in pairs.items():
    a, b = map(np.concatenate, zip(*arr))
    d = b.astype("d") - a
    print(
        key,
        len(arr),
        a.size,
        np.count_nonzero(d),
        "chg %.5f%% rms %.8f rel %.5f%% cos %.7f"
        % (
            np.mean(a != b) * 100,
            np.mean(d**2) ** 0.5,
            np.linalg.norm(d) / np.linalg.norm(a.astype("d")) * 100,
            stats(a, b)[2],
        ),
    )
    if "conv" in key:
        u = b.view("u4")
        bf = ((u + 32767 + ((u >> 16) & 1)) >> 16) << 16
        print(
            "   after round to bf16",
            np.mean(bf.view("f4") != a),
            "corr",
            np.corrcoef(d.reshape(-1, 4).T)[0, 1],
        )
    if key.endswith("q8"):
        x = a.reshape(-1, 64)
        s = np.max(abs(x), 1, keepdims=True) / 127
        q = np.round(x / s) * s.astype("f2").astype("f4")
        print(
            "   absmax q8 rel err",
            np.linalg.norm(q - x) / np.linalg.norm(x),
            "above half-step",
            np.mean(abs(b.reshape(-1, 64) - x) > s * 0.501),
        )
