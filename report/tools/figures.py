"""Build bilingual PNGs from repository data with no downloads."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from kv.whiten import cache_bytes
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import findfont
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
INK, DIM, REF, STONE = "#1C1917", "#57534E", "#78716C", "#8C857E"
GRID, BORDER, WHITE = "#E7E5E4", "#D6D3D1", "#FFFFFF"
BLUE, SKY, PALE, TINT = "#0072B2", "#7CC4E8", "#CFEAF9", "#E6F4FB"
JP = "Noto Sans CJK JP"


def data(stem):
    return json.loads((ROOT / "data" / f"{stem}.json").read_text())


info, sizes, kv = map(data, ["analysis", "baselines", "kv"])
model_bytes = sum(info["bytes"].values())


def canvas(height):
    fig = plt.figure(figsize=(10, height / 100), dpi=160, facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1000), ylim=(height, 0))
    ax.axis("off")
    return ax


def label(ax, x, y, s, size=14, color=INK, align="center", bold=False):
    s = str(s)
    font = JP if any(ord(c) > 0x2FFF for c in s) else "DejaVu Sans"
    if any(ch in s for ch in ",、，"):
        raise ValueError(s)
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        ha=align,
        va="center",
        color=color,
        fontfamily=font,
        weight="bold" if bold else "normal",
        zorder=5,
    )


def box(ax, x, y, w, h, fill, edge="none", radius=3):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=fill,
            edgecolor=edge,
            lw=1,
            zorder=1,
        )
    )


def arrow(ax, x, y, xx, yy, color=REF, rad=0):
    ax.add_patch(
        FancyArrowPatch(
            (x, y),
            (xx, yy),
            arrowstyle="-|>",
            lw=1.7,
            mutation_scale=14,
            connectionstyle=f"arc3,rad={rad}",
            color=color,
        )
    )


def save(ax, stem, ja=False):
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = []
    for t in ax.texts:
        rect = t.get_window_extent(renderer)
        if not fig.bbox.contains(*rect.min) or not fig.bbox.contains(*rect.max):
            raise ValueError((stem, t.get_text(), "outside canvas"))
        for other, word in bounds:
            if rect.overlaps(other):
                raise ValueError((stem, t.get_text(), word, "overlap"))
        bounds.append((rect, t.get_text()))
    out = ROOT / "figures" / (stem + ("-ja" if ja else "") + ".png")
    fig.savefig(out, dpi=fig.dpi)
    plt.close(fig)


def grid(ax, x0, x1, top, base, limit, ticks):
    for t in ticks:
        x = x0 + (x1 - x0) * t / limit
        ax.plot(
            [x, x],
            [top, base],
            lw=1.1 if t == 0 else 0.8,
            color=BORDER if t == 0 else GRID,
            zorder=0,
        )
        label(ax, x, base + 21, t, 12, DIM)
    ax.plot([x0, x1], [base, base], lw=1, color=BORDER, zorder=0)


def release():
    gguf = sizes["gguf_bytes"]
    rows = [
        (k, gguf[f"Inkling-2-Mini-{k}.gguf"])
        for k in ("BF16", "Q8_0", "NVFP4", "IQ4_NL")
    ]
    rows.insert(2, ("Inkling-2-Mini", data("inkling")["main_file_bytes"]))
    rows.append(("Neutrino-2", model_bytes))
    ax = canvas(345)
    grid(ax, 210, 870, 20, 300, 55, range(0, 51, 10))
    for i, (name, b) in enumerate(rows):
        y = 43 + 46 * i
        focus = name == "Neutrino-2"
        x = 210 + 12 * b / 1e9
        label(ax, 181, y, name, 14, BLUE if focus else INK, "right", focus)
        box(ax, 210, y - 10, x - 210, 20, BLUE if focus else STONE, radius=1)
        label(
            ax,
            x + 12,
            y,
            f"{b / 1e9:.2f} GB",
            14,
            BLUE if focus else INK,
            "left",
            focus,
        )
    save(ax, "release")


def architecture():
    ax = canvas(227)
    for x, w, title, k in [
        (44, 210, "0–5", 1),
        (304, 392, "6–17", 3),
        (746, 210, "18–23", 1),
    ]:
        col = BLUE if k == 3 else DIM
        box(ax, x, 56, w, 82, TINT if k == 3 else WHITE, SKY if k == 3 else BORDER, 8)
        label(ax, x + w / 2, 80, title, 16, col, bold=True)
        n = 12 if k == 3 else 6
        for i in range(n):
            box(
                ax,
                x + w / 2 - 14 * n + i * 28 + 3,
                105,
                22,
                14,
                col if (i + 1) % 6 else WHITE,
                col,
                1,
            )
        label(ax, x + w / 2, 181, f"{n} × {k}", 16, col, bold=True)
    arrow(ax, 260, 97, 299, 97)
    arrow(ax, 701, 97, 741, 97)
    arrow(ax, 625, 55, 375, 55, BLUE, 0.27)
    label(ax, 279, 181, "+", 18, DIM)
    label(ax, 720, 181, "+", 18, DIM)
    label(ax, 945, 181, "= 48", 16, INK, bold=True)
    save(ax, "architecture")


def expert_map():
    """Each cell is one matrix, indexed by physical layer and local expert ID."""
    with (ROOT / "data/expert_rates.csv").open() as file:
        rows = list(csv.DictReader(file))
    values = np.full((2, 24, 128), np.nan)
    for row in rows:
        layer, eid = int(row["layer"]), int(row["expert_id"])
        if not (0 <= layer < 24 and 0 <= eid < 128) or np.isfinite(
            values[0, layer, eid]
        ):
            raise ValueError(f"Unexpected expert coordinate {layer} / {eid}")
        values[:, layer, eid] = float(row["gu_bpw"]), float(row["down_bpw"])
    levels = np.arange(4, 9) / 4
    if not np.isin(values, levels).all():
        raise ValueError("Missing expert or unexpected bit width")

    palette = ["#E6F1F5", "#A3D8EB", "#51AED5", BLUE, "#073858"]
    # The 7 × 15 units per cell are rasterized at exactly three pixels per unit.
    ax = canvas(956)
    ax.figure.set_dpi(300)
    left, width, row_height = 68, 7, 15
    right = left + width * 128
    label(ax, left, 31, "bit / weight", 13, DIM, "left", True)
    for i, (rate, color) in enumerate(zip(levels, palette)):
        pos = 230 + i * 151
        box(ax, pos, 21, 40, 20, color, "#B2CBD6" if i == 0 else "none")
        label(ax, pos + 51, 31, f"{rate:.2f}", 14, INK, "left", True)

    for k, (name, top) in enumerate([("Gate + Up", 111), ("Down", 565)]):
        label(ax, left, top - 46, name, 16, INK, "left", True)
        label(ax, left - 14, top - 15, "L", 11, DIM, "right", True)
        label(ax, right, top - 46, "Expert ID", 12, DIM, "right")
        for i in [*range(0, 128, 8), 127]:
            label(ax, left + (i + 0.5) * width, top - 15, i, 11, DIM)
        bottom = top + row_height * 24
        ax.imshow(
            values[k],
            extent=(left, right, bottom, top),
            origin="upper",
            aspect="auto",
            cmap=ListedColormap(palette),
            vmin=0.875,
            vmax=2.125,
            interpolation="nearest",
            zorder=1,
        )
        for layer in range(24):
            loop = 6 <= layer < 18
            label(
                ax,
                left - 14,
                top + (layer + 0.5) * row_height,
                layer,
                9.5,
                BLUE if loop else DIM,
                "right",
                loop,
            )
        for x in range(8, 128, 8):
            pos = left + x * width
            ax.plot(
                [pos, pos],
                [top, bottom],
                color=WHITE,
                lw=0.85 if x % 16 == 0 else 0.45,
                zorder=2,
            )
        for y in range(1, 24):
            pos = top + y * row_height
            ax.plot(
                [left, right],
                [pos, pos],
                color=WHITE,
                lw=1.5 if y in (6, 18) else 0.46,
                zorder=2,
            )
        box(ax, 20, top + 6 * row_height, 4, 12 * row_height, BLUE, radius=1)
    save(ax, "expert-map")


def rates():
    ax = canvas(317)
    values = [
        sum(
            int(r) * count * (2 if s == "gu" else 1)
            for s, hist in v.items()
            for r, count in hist.items()
        )
        / (128 * 3 * 4)
        for v in info["layers"].values()
    ]
    x = 98 + np.arange(24) * 37
    y = 253 - (np.array(values) - 1) * 310
    box(ax, x[6] - 18.5, 18, 12 * 37, 235, TINT, SKY, 0)
    label(ax, 25, 32, "bit/w", 12, DIM, "left")
    for t in [1, 1.2, 1.4, 1.6]:
        pos = 253 - (t - 1) * 310
        ax.plot([80, 968], [pos] * 2, color=BORDER if t == 1 else GRID, lw=0.8)
        label(ax, 63, pos, f"{t:.1f}", 12, DIM, "right")
    ax.plot(x, y, color=INK, lw=1.6)
    for i, (xi, yi) in enumerate(zip(x, y)):
        loop = 6 <= i < 18
        ax.scatter(xi, yi, s=48, c=BLUE if loop else DIM, edgecolor=WHITE, zorder=4)
        label(ax, xi, 280, i, 12, BLUE if loop else DIM, bold=loop)
    for start, end, k in [(0, 5, 1), (6, 17, 3), (18, 23, 1)]:
        label(
            ax,
            (x[start] + x[end]) / 2,
            42,
            f"×{k}",
            14,
            BLUE if k == 3 else DIM,
            bold=True,
        )
    save(ax, "rates")


def window():
    ax = canvas(215)
    bits = "10010110111000101101"
    for row, start in enumerate((0, 4)):
        y = 53 + row * 66
        label(ax, 49, y, f"t{row}", 15, DIM, bold=True)
        for j in range(start, 16 + start):
            fill, edge = (
                (GRID, STONE) if j < 4 else (PALE, SKY) if j < 16 else (BLUE, BLUE)
            )
            x = 88 + 43 * j
            box(ax, x, y - 23, 38, 46, fill, edge, 4)
            label(ax, x + 19, y, bits[j], 16, WHITE if j >= 16 else INK, bold=j >= 16)
    for start, end, title, color in [
        (0, 4, "−4", DIM),
        (4, 16, "12 bits", INK),
        (16, 20, "+4 bits", BLUE),
    ]:
        left, right = 88 + 43 * start, 83 + 43 * end
        ax.plot([left, left, right, right], [153, 161, 161, 153], color=color, lw=1.1)
        label(ax, (left + right) / 2, 185, title, 14, color, bold=True)
    save(ax, "window")


def decode():
    ax = canvas(263)
    # Four new bits select one of sixteen possible successor states.
    label(ax, 43, 50, "t0", 13, DIM, "left")
    label(ax, 43, 85, "0x96E2", 16, INK, "left", True)
    arrow(ax, 144, 84, 171, 84)
    for i in range(16):
        x = 179 + 44 * (i % 4)
        y = 14 + 34 * (i // 4)
        box(ax, x, y, 39, 29, BLUE if i == 13 else WHITE, BLUE if i == 13 else BORDER)
        label(
            ax,
            x + 19.5,
            y + 14.5,
            f"{i:X}",
            12,
            WHITE if i == 13 else DIM,
            bold=i == 13,
        )
    for x, t, v in [(490, "t1", "0x6E2D"), (675, "mix", "0xAF76"), (865, "LUT", "886")]:
        label(ax, x, 49, t, 13, DIM)
        label(ax, x, 85, v, 16, BLUE if x == 490 else INK, bold=True)
    for start, end in [(362, 415), (562, 605), (745, 807)]:
        arrow(ax, start, 84, end, 84)
    arrow(ax, 865, 109, 865, 155)
    for x, vec in [
        (744, [20, -9, 65, -54]),
        (427, [65, -54, 20, -9]),
        (110, [-65, 54, 20, 9]),
    ]:
        for j, n in enumerate(vec):
            box(
                ax,
                x + 51 * j,
                164,
                47,
                45,
                TINT if x == 110 else WHITE,
                SKY if x == 110 else BORDER,
            )
            label(ax, x + 51 * j + 23.5, 186, str(n).replace("-", "−"), 14, INK)
    arrow(ax, 730, 186, 640, 186)
    arrow(ax, 412, 186, 324, 186)
    label(ax, 685, 229, "↶ 2", 15, DIM)
    label(ax, 368, 229, "− − + −", 14, DIM)
    label(ax, 62, 186, "÷ 36", 14, BLUE, bold=True)
    save(ax, "decode")


def expert_size(ja):
    ax = canvas(325)
    n = sum(info["parameters"][k] for k in ["MoE_gu", "MoE_dn"])
    stored = sizes["expert_bytes"]
    rows = [
        ("INT4", "4", 4),
        ("NF4", "NF4_FP32_scale_64", 4),
        ("INT2", "2", 2),
        ("Neutrino-2", "Neutrino-2", None),
        ("正負のみ" if ja else "Sign", "1", 1),
    ]
    grid(ax, 205, 880, 46, 279, 15, range(0, 16, 3))
    label(ax, 205, 24, "GB", 12, DIM)
    for x, title, fill in [
        (510, "符号" if ja else "Codes", STONE),
        (677, "補助データ" if ja else "Overhead", PALE),
    ]:
        box(ax, x, 17, 23, 14, fill, SKY if fill == PALE else STONE)
        label(ax, x + 34, 24, title, 12, DIM, "left")
    for i, (name, key, b) in enumerate(rows):
        code_bytes = n * b // 8 if b else stored[key] - 24 * 2 * 128 * (2304 * 2 + 1)
        y = 71 + 46 * i
        color = BLUE if not b else INK
        label(ax, 181, y, name, 14, color, "right", not b)
        raw = code_bytes / 1e9 * 45
        total = stored[key] / 1e9 * 45
        box(ax, 205, y - 10, raw, 20, BLUE if not b else STONE, radius=0)
        box(ax, 205 + raw, y - 10, total - raw, 20, PALE, SKY, 0)
        label(ax, 219 + total, y, f"{stored[key] / 1e9:.2f}", 14, color, "left", not b)
    save(ax, "expert-size", ja)


def kv_size():
    ax = canvas(313)
    grid(ax, 235, 895, 24, 266, 5, range(6))
    label(ax, 948, 287, "GB", 12, DIM)
    for index, ctx in enumerate((32768, 131072)):
        y = 44 + 125 * index
        label(ax, 54, y + 38, f"{ctx // 1024}K", 14, INK, bold=True)
        for j, (key, b) in enumerate(
            [
                ("BF16", 4096 * (40 * 1024 + 8 * ctx)),
                ("Balanced", cache_bytes(True, ctx)),
                ("Compact", cache_bytes(False, ctx)),
            ]
        ):
            pos = y + 38 * j
            end = 235 + 132 * b / 1e9
            label(ax, 216, pos, key, 13, BLUE if j == 2 else DIM, "right", j == 2)
            box(ax, 235, pos - 8, end - 235, 16, [STONE, SKY, BLUE][j], radius=1)
            label(
                ax,
                end + 10,
                pos,
                f"{b / 1e9:.3f}",
                13,
                BLUE if j == 2 else INK,
                "left",
                j == 2,
            )
    ax.plot([25, 951], [144, 144], lw=0.9, c=GRID)
    save(ax, "kv-size")


def kv_codec(ja):
    ax = canvas(238)
    # One local K2/V2 block of 64 tokens with 8 heads.
    for x, t in [
        (96, "入力" if ja else "Input"),
        (466, "保存" if ja else "Stored"),
        (855, "読み出し" if ja else "Read"),
    ]:
        label(ax, x, 27, t, 13, DIM, bold=True)
    box(ax, 30, 71, 136, 107, WHITE, BORDER, 6)
    label(ax, 98, 106, "K + V", 17, INK, bold=True)
    label(ax, 98, 146, "64 × 8 × 128", 11, DIM)
    rows = [
        ("列の平均と倍率" if ja else "Mean + scale", "8 KiB"),
        ("RMS 倍率" if ja else "RMS scale", "2 KiB"),
        ("符号" if ja else "Codes", "32 KiB"),
    ]
    for i, (name, b) in enumerate(rows):
        y = 67 + 58 * i
        box(
            ax,
            297,
            y - 22,
            338,
            44,
            TINT if i == 2 else WHITE,
            SKY if i == 2 else BORDER,
            5,
        )
        label(ax, 320, y, name, 14, INK, "left")
        label(ax, 610, y, b, 14, BLUE if i == 2 else INK, "right", True)
        arrow(ax, 167, 124, 291, y)
        arrow(ax, 640, y, 735, 95 + 29 * i)
    box(ax, 742, 71, 226, 107, TINT, SKY, 6)
    label(ax, 855, 106, "Q · K", 16, BLUE, bold=True)
    label(ax, 855, 145, "Σ p V", 16, BLUE, bold=True)
    save(ax, "kv-codec", ja)


def change(ja):
    rows = ["attn_conv", "sink", "kv_proj", "router_bias"]
    titles = (
        ["短いフィルタ", "Attention sink", "KV 生成行列", "ルータバイアス"]
        if ja
        else ["Short filter", "Attention sink", "KV generator", "Router bias"]
    )
    ax = canvas(239)
    with (ROOT / "data" / "weight_diff.csv").open() as f:
        records = list(csv.DictReader(f))
    label(ax, 238, 29, "変化した割合" if ja else "Changed", 13, DIM, "left", True)
    label(ax, 631, 29, "相対 L2 差" if ja else "Relative L2", 13, DIM, "left", True)
    for i, (key, title) in enumerate(zip(rows, titles)):
        group = [r for r in records if r["group"] == key]
        share = sum(int(r["changed"]) for r in group) / sum(
            int(r["elements"]) for r in group
        )
        deltas = np.array(
            [int(r["elements"]) * float(r["rms_diff"]) ** 2 for r in group]
        )
        errors = np.array([float(r["relative_l2"]) for r in group])
        rel = np.sqrt(deltas.sum() / (deltas / errors**2).sum()) if share else 0
        y = 72 + 42 * i
        label(ax, 209, y, title, 14, INK, "right")
        for x, value, limit, fmt, color in [
            (238, share, 1, ".2%", STONE),
            (631, rel, 0.017, ".4%", BLUE),
        ]:
            length = 238 * value / limit
            if value:
                box(ax, x, y - 8, length, 16, color, radius=0)
            label(
                ax,
                x + length + 10,
                y,
                format(value, fmt) if value else "0%",
                13,
                INK,
                "left",
                True,
            )
    for x in (238, 631):
        ax.plot([x, x], [49, 219], color=BORDER, lw=1)
    save(ax, "change-metrics", ja)


def attention(ja):
    rows = [
        ("rotate", "No column step", "列補正なし"),
        ("center", "Mean only", "平均のみ"),
        ("standard", "Mean + σ", "平均と σ"),
        ("sqrt", r"Mean + $\sigma^{0.5}$", r"平均と $\sigma^{0.5}$"),
        ("no_match", "No norm match", "ノルム補正なし"),
    ]
    ax = canvas(331)
    grid(ax, 229, 529, 54, 282, 10, range(0, 11, 2))
    label(
        ax, 228, 26, "出力誤差 (%)" if ja else "Output error (%)", 13, DIM, "left", True
    )
    for i, (key, en, jp) in enumerate(rows):
        y = 77 + 45 * i
        v = kv[key]["attention"] * 100
        col = BLUE if key == "standard" else INK
        label(ax, 209, y, jp if ja else en, 13, col, "right", key == "standard")
        box(ax, 229, y - 9, v * 30, 18, BLUE if key == "standard" else STONE, radius=1)
        label(ax, 239 + v * 30, y, f"{v:.2f}%", 13, col, "left", key == "standard")
    ax.plot([610, 610], [22, 303], c=GRID)
    label(ax, 659, 26, "ノルム補正" if ja else "Norm match", 13, DIM, "left", True)
    for x, title, col in [
        (782, "あり" if ja else "On", BLUE),
        (912, "なし" if ja else "Off", DIM),
    ]:
        label(ax, x, 77, title, 13, col, bold=True)
    for i, (key, name) in enumerate(
        [("K", "K"), ("V", "V"), ("attention", "出力" if ja else "Out")]
    ):
        y = 126 + 54 * i
        label(ax, 699, y, name, 14, INK, "right")
        label(ax, 782, y, f"{kv['standard'][key]:.2%}", 14, BLUE, bold=True)
        label(ax, 912, y, f"{kv['no_match'][key]:.2%}", 14, INK)
        label(
            ax,
            975,
            y,
            "↑" if i == 2 else "↓",
            15,
            "#D92D20" if i == 2 else DIM,
            bold=True,
        )
    save(ax, "attention", ja)


if __name__ == "__main__":
    findfont(JP, fallback_to_default=False)
    for draw in (release, window, rates, expert_map, architecture, kv_size, decode):
        draw()
    for ja in (False, True):
        for draw in (attention, expert_size, change, kv_codec):
            draw(ja)
