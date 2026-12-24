[**日本語版**](trellis.ja.md)　·　[Contents](../README.md)　·　03

# How the decoder reuses bits

**Terms**　[Trellis](glossary.md#trellis) · [State](glossary.md#state) · [Tile](glossary.md#tile) · [GU and Down](glossary.md#gu) · [bpw](glossary.md#bpw) · [GPTQ / QTIP](glossary.md#method)

**Read 16 bits. Move four places. Read 16 bits again.** The second window keeps twelve bits and takes four new ones. Each window selects four numbers from the same table.

![Two consecutive 16-bit windows share twelve bits](../figures/window.png)

The purple digits are the only new data in the second step. The table has 65,536 rows, but once the previous step is fixed, only 16 rows can be reached next. That constraint pays for the low rate.

## Changing the step size

The decoder takes 144 steps per tile. Each step returns four numbers, so one tile holds 576 weights.

| New bits per step | Bytes per tile | Bits per weight |
|---:|---:|---:|
| 4 | 72 | 1.00 |
| 5 | 90 | 1.25 |
| 6 | 108 | 1.50 |
| 7 | 126 | 1.75 |
| 8 | 144 | 2.00 |

The first window borrows bits from the end of **its own tile**. A decoder can jump straight to any window by its offset. It need not replay previous steps.

## Two choices per expert

In **1,202 of 3,072** experts, GU and Down get different rates. GU has twice as many weights. Accounting for that gives **1.338 bits per weight** for codes and **1.347** with scales and rate arrays.

[QTIP](https://arxiv.org/abs/2406.11235) already describes this kind of overlap. Its published HYB kernels return two values per step. Four values here mean that increasing the step by one bit adds **a quarter bit per weight**. [Decoder and full distribution](weights.md)

---

[Contents](../README.md)　·　[Did they train it again? →](training.md)
