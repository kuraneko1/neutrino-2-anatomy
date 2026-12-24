[**日本語版**](trellis.ja.md)　·　[Contents](../README.md)　·　03

# How can four bits be enough?

**Terms**　[Bits per step](glossary.md#rate) · [Trellis](glossary.md#trellis) · [State](glossary.md#state) · [Tile](glossary.md#tile) · [GU and Down](glossary.md#gu) · [Scale](glossary.md#scale)

**A [16-bit window](glossary.md#state) moves four bits at a time.** At the lowest rate each window returns four numbers. The decoder expands a 1,024-row table to 65,536 rows using sign flips and shifts. The first window borrows its leading bits from the end of the [same tile](glossary.md#tile).

![Two windows overlap by twelve bits](../figures/window.png)

Read from `t0` to `t1`. Drop `1001` on the left, keep `0110 1110 0010` and append `1101`. Only the last four digits are new. They give **16 possible next rows** in a table of 65,536.

## How many choices?

A longer step gives more choices. Each tile holds 144 groups of four weights, so a five-bit step takes 90 bytes for 576 weights.

| New bits | Shared bits | Next rows | Bytes per tile | Bits per weight |
|---:|---:|---:|---:|---:|
| 4 | 12 | 16 | 72 | 1.00 |
| 5 | 11 | 32 | 90 | 1.25 |
| 6 | 10 | 64 | 108 | 1.50 |
| 7 | 9 | 128 | 126 | 1.75 |
| 8 | 8 | 256 | 144 | 2.00 |

[QTIP’s published HYB kernels](https://github.com/Cornell-RelaxML/qtip) return two values at a time. Neutrino-2 returns four. One additional bit per step therefore adds **0.25 bits per weight**.

## What gets its own rate?

Each layer has 128 experts. Across 24 layers that makes 3,072 layer–expert pairs. [GU and Down](glossary.md#gu) have different fixed rates in **1,202 pairs**. GU has twice as many weights. Weighting the two accordingly gives **1.338 bits per weight** for codes and **1.347** including scales and rate arrays.

[Follow the example through the decoder](weights.md#example) · [All rate pairs](weights.md#rates)

---

[Contents](../README.md) · [Was there extra training? →](training.md)
