"""Generate the compact chapter figures from checked-in data. No network."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "data" / f"{name}.json").read_text())


a = load("analysis")
kv = load("kv")
sizes = load("baselines")
INK = "#202132"
DIM = "#535467"
MID = "#8d8ea3"
RULE = "#e4e4ed"
WASH = "#efedff"
ACCENT = "#5941cb"
BG = "#fdfdfd"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "text.color": INK,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
    }
)


def canvas(height):
    fig = plt.figure(figsize=(10, height / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1000), ylim=(height, 0))
    ax.axis("off")
    return ax


def label(ax, x, y, t, size=13, c=INK, align="left", strong=False, mono=False):
    ax.text(
        x,
        y,
        t,
        fontsize=size,
        color=c,
        va="center",
        ha=align,
        weight="bold" if strong else "normal",
        family="DejaVu Sans Mono" if mono else None,
    )


def box(ax, x, y, w, h, color, r=4):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=color,
            edgecolor="none",
        )
    )


def save(name):
    plt.savefig(ROOT / "figures" / f"{name}.png", dpi=180)
    plt.close()


def bars(name, rows, unit):
    ax = canvas(44 + len(rows) * 48)
    peak = max(v for _, v, _ in rows)
    for i, (title, v, highlight) in enumerate(rows):
        y = 46 + i * 48
        col = ACCENT if highlight else DIM
        label(ax, 34, y, title, 14, col, strong=highlight)
        box(ax, 225, y - 9, 590, 18, "#f0f0f5")
        box(ax, 225, y - 9, 590 * v / peak, 18, col)
        label(ax, 963, y, f"{v:.2f}{unit}", 14, col, "right", True, True)
    save(name)


gguf = sizes["gguf_bytes"]
bars(
    "release",
    [
        (k, gguf[f"Inkling-2-Mini-{k}.gguf"] / 1e9, False)
        for k in ("BF16", "Q8_0", "NVFP4", "IQ4_NL")
    ]
    + [("Neutrino-2", sum(a["bytes"].values()) / 1e9, True)],
    " GB",
)


def window():
    ax = canvas(232)
    bits = "10010110111000101101"
    for row, start in enumerate([0, 4]):
        y = 71 + row * 83
        label(ax, 34, y, f"t{row}", 15, INK, mono=True)
        for j in range(start, 16 + start):
            color = ACCENT if j >= 16 else WASH if j >= 4 else RULE
            x = 89 + 43 * j
            box(ax, x, y - 23, 39, 46, color)
            label(
                ax,
                x + 19.5,
                y,
                bits[j],
                16,
                "white" if j >= 16 else INK,
                "center",
                mono=True,
            )
    for i in [4, 16]:
        ax.plot([87 + 43 * i] * 2, [36, 185], color=MID, lw=1, ls=(0, (3, 3)))
    label(ax, 517, 205, "12 bit", 14, DIM, "center", mono=True)
    label(ax, 861, 205, "+4 bit", 14, ACCENT, "center", True, True)
    save("window")


def rates():
    ax = canvas(315)
    values = [
        sum(
            int(k) * n * (2 if side == "gu" else 1)
            for side, g in v.items()
            for k, n in g.items()
        )
        / 1536
        for v in a["layers"].values()
    ]
    y = lambda v: 248 - 300 * (v - 1)
    x = lambda i: 99 + i * 37
    box(ax, x(6) - 18.5, 18, 12 * 37, 240, WASH)
    for t in [1, 1.2, 1.4, 1.6]:
        ax.plot([78, 970], [y(t)] * 2, color=RULE, lw=1, zorder=1)
        label(ax, 62, y(t), f"{t:.1f}", 12, DIM, "right", mono=True)
    for i, v in enumerate(values):
        if i < 23:
            ax.plot(
                [x(i), x(i + 1)], [y(v), y(values[i + 1])], color=INK, lw=1.6, zorder=2
            )
        ax.scatter(
            x(i), y(v), s=48, c=ACCENT if 6 <= i < 18 else INK, edgecolor=BG, zorder=3
        )
        label(ax, x(i), 279, str(i), 11, DIM, "center", mono=True)
    for i, j in [(0, 6), (6, 18), (18, 24)]:
        label(
            ax,
            (x(i) + x(j - 1)) / 2,
            41,
            "×3" if i == 6 else "×1",
            14,
            ACCENT if i == 6 else DIM,
            "center",
            True,
        )
    save("rates")


def attention():
    for ja in [True, False]:
        ax = canvas(272)
        labels = (
            ["列補正なし", "平均を引く", "平均と σ", "平均と √σ", "ノルム補正なし"]
            if ja
            else [
                "No centering",
                "Center",
                "Center + σ",
                "Center + √σ",
                "No norm match",
            ]
        )
        for i, (key, text) in enumerate(
            zip(["rotate", "center", "standard", "sqrt", "no_match"], labels)
        ):
            y = 39 + 48 * i
            v = kv[key]["attention"] * 100
            col = ACCENT if key == "standard" else DIM
            ax.text(
                31,
                y,
                text,
                fontsize=14,
                va="center",
                color=col,
                weight="bold" if key == "standard" else "normal",
                fontfamily="Noto Sans CJK JP" if ja else "DejaVu Sans",
            )
            for t in [0, 2, 4, 6, 8, 10]:
                ax.plot(
                    [241 + 60 * t] * 2, [y - 20, y + 20], color=RULE, lw=1, zorder=1
                )
            xs = 60 * np.array(kv[key]["segments"]) * 100 + 241
            ax.plot([min(xs), max(xs)], [y, y], lw=3, c=col, zorder=2)
            ax.scatter(
                xs,
                [y] * 3,
                s=48,
                facecolors=BG,
                edgecolors=col,
                zorder=3,
                linewidths=1.6,
            )
            ax.scatter(241 + 60 * v, y, s=95, c=col, zorder=4, marker="D")
            label(ax, 960, y, f"{v:.2f}%", 14, col, "right", True, True)
        for t in [0, 2, 4, 6, 8, 10]:
            label(ax, 241 + 60 * t, 251, f"{t}%", 11, DIM, "center", mono=True)
        save("attention-ja" if ja else "attention")


window()
rates()
attention()
