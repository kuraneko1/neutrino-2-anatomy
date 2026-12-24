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

<a name="expert-map"></a>

## Every expert by layer

Read the same cell in both panels. Rows are physical layers (L0–23) and columns are expert IDs (0–127) within each layer. Darker means more code bits per weight. The side marks identify layers 6–17, which run three times.

[![All 3072 layer–expert pairs. Gate and Up above and Down below. Both panels use 1.00 to 2.00 bits per weight.](../figures/expert-map.png)](../figures/expert-map.png)

[Full resolution](../figures/expert-map.png) · [Exact rates by expert ID](../data/expert_rates.csv) · [Rate counts](weights.md#rates)

**Layer 23** has the most mismatches. [Gate + Up and Down](glossary.md#gu) use different rates for 96 of its 128 experts. Expert 76 uses 2.00 bits for Gate + Up and 1.00 for Down. The same ID in another layer refers to a separate expert.

Across all layers, **1,202 of 3,072 pairs** differ. Gate + Up contains twice as many weights as Down. The weighted average is 1.338 bits per weight for the codes shown here and 1.347 including scales and rate arrays.

[Follow the example through the decoder](weights.md#example)

---

[Contents](../README.md) · [Was there extra training? →](training.md)
