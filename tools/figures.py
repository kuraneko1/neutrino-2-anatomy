"""Render GitHub figures from the recorded measurements. Requires Matplotlib."""

from pathlib import Path
import json
import csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
info = json.loads((root / "data/analysis.json").read_text())
results = json.loads((root / "data/kv.json").read_text())
with (root / "data/weight_diff.csv").open() as fp:
    rows = list(csv.DictReader(fp))
ink = "#172f45"
gray = "#43586b"
teal = "#00776b"
blue = "#2b61ae"
orange = "#b24e1a"
bg = "#f7f9fc"
mpl.rcParams.update(
    {
        "font.size": 12,
        "text.color": ink,
        "axes.labelcolor": gray,
        "xtick.color": gray,
        "ytick.color": gray,
        "figure.facecolor": bg,
        "axes.facecolor": bg,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def save(name):
    plt.savefig(
        root / "figures" / (name + ".png"),
        dpi=170,
        bbox_inches="tight",
        pad_inches=0.19,
    )
    plt.close()


def pair(en, ja):
    return ja if jp else en


def chart(title, subtitle, height=4.6):
    fig, ax = plt.subplots(figsize=(10, height))
    fig.subplots_adjust(top=1 - 0.84 / height, bottom=0.44 / height)
    fig.text(0.11, 1 - 0.25 / height, title, fontsize=17, fontweight="bold")
    fig.text(0.11, 1 - 0.57 / height, subtitle, fontsize=11, color=gray)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce5ec")
    return ax


for jp in [False, True]:
    mpl.rcParams["font.family"] = "Noto Sans CJK JP" if jp else "DejaVu Sans"
    tag = "-ja" if jp else ""
    xs = np.arange(24)
    y = np.array(
        [
            sum(
                int(k) * n * (2 if side == "gu" else 1)
                for side, g in v.items()
                for k, n in g.items()
            )
            / 1536
            for v in info["layers"].values()
        ]
    )
    ax = chart(
        pair(
            "The repeated layers get more bits per weight",
            "繰り返し実行する層には、より多くのビットを配分",
        ),
        pair(
            "Expert payload only   /   Mean across layers 6–17 is %.3f vs %.3f elsewhere",
            "Expert の符号のみ   /   第 6～17 層の平均 %.3f bit、その他の層は %.3f bit",
        )
        % (y[6:18].mean(), np.r_[y[:6], y[18:]].mean()),
    )
    ax.axvspan(5.5, 17.5, color="#daeeea")
    ax.plot(xs, y, color=ink, lw=1.8)
    ax.scatter(
        xs,
        y,
        s=46,
        c=[teal if 6 <= i < 18 else blue for i in xs],
        edgecolor=bg,
        zorder=3,
    )
    ax.set_xticks(xs)
    ax.set(xlim=(-0.6, 23.6), ylim=(1, 1.64), yticks=np.arange(1, 1.61, 0.1))
    ax.set_xlabel(pair("Physical layer", "物理層の番号"))
    ax.set_ylabel("bit / weight")
    ax.text(6, 1.575, pair("3 passes", "3 回実行"), color=teal, fontweight="bold")
    save("rates" + tag)
    ax = chart(
        pair(
            "Attention error depends on the scaling rule",
            "スケールの選び方で Attention 出力の誤差が変わる",
        ),
        pair(
            "Layer 0   /   K2 V2   /   Relative L2 vs BF16   /   Lower is better",
            "第 0 層   /   K2 V2   /   BF16 比の相対 L2 誤差   /   小さいほど良い",
        ),
        4.2,
    )
    ax.figure.subplots_adjust(left=0.39, right=0.94)
    methods = ["rotate", "center", "standard", "sqrt", "no_match"]
    labels = pair(
        [
            "No channel adjustment",
            "Subtract mean",
            "Mean and σ  (default)",
            "Mean and √σ",
            "Default without norm matching",
        ],
        [
            "チャネル補正なし",
            "平均を引く",
            "平均と σ（既定）",
            "平均と √σ",
            "既定からノルム補正を除外",
        ],
    )
    ax.grid(False)
    for i, m in enumerate(methods):
        v = results[m]["attention"] * 100
        ax.barh(i, v, 0.55, color=[gray, gray, blue, teal, orange][i])
        ax.text(v + 0.17, i, f"{v:.2f}%", va="center", fontsize=12, fontweight="bold")
    ax.set_yticks(np.arange(5), labels)
    ax.set_xticks([])
    ax.set_xlim(0, 10.5)
    ax.invert_yaxis()
    save("attention" + tag)
    ax = chart(
        pair(
            "Changes beyond the quantized matrices",
            "低ビット化していない重みも変化している",
        ),
        pair(
            "RMS difference from Inkling-2-Mini per layer, in millionths",
            "Inkling-2-Mini との層別 RMS 差（単位 0.000001）",
        ),
    )
    for group, color, mark, label in [
        ("sink", teal, "o", "Attention sink"),
        ("attn_conv", blue, "s", pair("Post-attention conv", "Attention 後の畳み込み")),
        ("mlp_conv", orange, "^", pair("Post-MLP conv", "MLP 後の畳み込み")),
    ]:
        ax.plot(
            xs,
            [float(r["rms_diff"]) * 1e6 for r in rows if r["group"] == group],
            marker=mark,
            color=color,
            label=label,
            lw=1.8,
            ms=5,
        )
    ax.set_xticks(xs)
    ax.set_xlabel(pair("Physical layer", "物理層の番号"))
    ax.set_ylim(100, 610)
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    save("delta" + tag)
