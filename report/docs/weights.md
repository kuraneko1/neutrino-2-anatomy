[**日本語版**](weights.ja.md)　·　[Contents](../README.md)　·　A

# Weight format reference

**Terms**　[Header and payload](glossary.md#layout) · [Side tensors](glossary.md#side) · [State](glossary.md#state) · [Bits per step](glossary.md#rate) · [α](glossary.md#alpha) · [Absmax](glossary.md#absmax) · [Hadamard](glossary.md#rotation)

[Per-layer data](../data/analysis.json) · [Reader](../tools/n2.py)

## Byte inventory

| Component | Logical elements | Stored bytes | Bits per element |
|---|---:|---:|---:|
| Expert gate + up | 16,307,453,952 | 2,733,892,608 | 1.3412 |
| Expert down | 8,153,726,976 | 1,385,306,112 | 1.3592 |
| Main attention projections | 644,087,808 | 348,327,936 | 4.3265 |
| Input embedding | 460,933,632 | 125,601,744 | 2.1800 |
| Output head | 460,933,632 | 157,008,336 | 2.7250 |
| Routers and message gates | 35,389,440 | 36,495,360 | 8.2500 |
| Remaining native tensors and bias | 3,408,384 | 8,514,560 | 19.9850 |
| Header and two codebooks | — | 280,928 | — |
| **Total** | **26,065,933,824** | **4,795,427,584** | **1.4718** |

[Scales](glossary.md#scale) and corrections count toward bytes only. Each logical element is counted once. The native group mixes 16-bit and 32-bit values, so its average exceeds 16 bits. The text backbone has width 2,304, expert width 1,152 and 24 query heads sharing eight KV heads of width 128.

<a name="scope"></a>

## Reconciling 26.4B

The [pinned header](../data/inkling.json) counts the expert weights packed two per byte in layers 0–19 and one per byte in layers 20–23. It excludes scale metadata. The two vocabulary matrices each drop 966 rows of padding.

```text
  26,388,641,280     original main file
−    318,256,128     vision
−      4,451,328     2 × 966 × 2,304
= 26,065,933,824     text without padding
```

| 16-bit basis | GB | What it counts |
|---|---:|---|
| Text only | 52.13 | Stored shapes × 2 bytes |
| Padded text | 52.14 | Adds 966 rows to each vocabulary matrix |
| [BF16 GGUF](../data/baselines.json) | 52.23 | Actual converted file with its own layout and metadata |

Both shape calculations round to 10.87×. The original 19.53 GB download includes 636,512,256 bytes of vision tensors. The loop controller has a 64-wide bottleneck. The attention count includes output gates and relative-position projections.

## Container

| Offset in bytes | Contents |
|---:|---|
| 0 | Eight ASCII bytes `FERMV510` |
| 8 | Little-endian uint32 compressed length, 58,227 |
| 12 | SHA-256 of the compressed header, 32 bytes |
| 44 | zlib stream expanding to 266,491 bytes of JSON |
| 272,736 | First payload, located by the JSON field `header_bytes` |

The record lengths determine subsequent offsets. The [reader](../tools/n2.py) accounts for all 2,203 entries. All 1,147 payload digests matched, and the file hash matched the [published manifest](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/WEIGHTS_MANIFEST.json). The zlib stream describes the layout. The large savings come from lossy coding of the matrices.

## Decoding a tile

Each physical layer stores `gu` with shape `[128, 2304, 2304]` and `dn` with shape `[128, 2304, 1152]`. The first axis is expert ID. A separate rate array for each projection selects a bucket from `p_r4` through `p_r8`. Within a bucket, count earlier IDs with that rate to locate the matrix.

1. Split each row into 576-weight tiles. A tile contains 144 steps of four weights. At rate *r*, each tile occupies exactly **18r bytes**.
2. Advance *r* bits in most-significant-bit order. Read the last 16 bits as a state, wrapping to the end of the same tile at the start. Adjacent states share *16 − r* bits. This is a tail-biting trellis.
3. Apply a fixed 16-bit permutation. Ten bits select one of 1,024 int8 vectors, four control signs and two select a cyclic shift. Divide by 36. The 4 KiB base table expands into 65,536 four-component vectors.
4. Both the CPU decoder and CUDA unpacker apply one FP16 scale per matrix row, floored at 10⁻⁶. Each scale covers 2,304 GU or 1,152 Down weights. CUDA rounds the result to BF16. The CPU check uses FP32.
5. Undo the rotation with a seeded 9 × 9 orthogonal transform, a normalized Sylvester Hadamard transform of width 256 for GU or 128 for Down, and a sign vector. The result approximates the weights before quantization.

<a name="example"></a>

## From bits to values

In the [window example](trellis.md), appending `1101` (hex D) to the retained bits of `t0` gives `t1`. The mixer turns `0x6E2D` into `0xAF76`, which selects base row 886. Follow the arrows back along the bottom row.

![0x96E2 → 0x6E2D → 0xAF76 → row 886. Shift left by two, flip signs and divide by 36.](../figures/decode.png)

The [decoder](../tools/n2.py) shifts the row left by two places, changes the signs of entries 1, 2 and 4, then divides by 36. The result is `[−65, 54, 20, 9] / 36` before row scaling and inverse rotation. The input bits are illustrative. The table is real.

The [CPU check](../data/validation.txt) matched both expanded tables and ten layer-0 matrices exactly. It selected the last expert ID in each rate bucket for each projection. No GPU output was compared.

<a name="rates"></a>

## Expert counts by rate

See [the heatmap](trellis.md#expert-map) for individual IDs. Rows give GU rates and columns give Down rates in bits per weight. Match both arrays by layer and expert ID.

| GU ↓ / Down → | 1.00 | 1.25 | 1.50 | 1.75 | 2.00 |
|---|---:|---:|---:|---:|---:|
| **1.00** | 1,162 | 143 | 42 | 1 | 0 |
| **1.25** | 147 | 126 | 147 | 21 | 1 |
| **1.50** | 60 | 89 | 190 | 158 | 31 |
| **1.75** | 19 | 21 | 73 | 135 | 159 |
| **2.00** | 2 | 11 | 19 | 58 | 257 |

Expert arrays total **4,119,198,720 bytes**. Codes use 4,090,881,024 bytes, row scales use 28,311,552 and rate arrays use 6,144. The last two add 0.00926 bits per weight.

## Other tensors

- **Attention.** Of 144 projections, 120 use a nonuniform four-bit table in groups of 128. The 24 K/V projections in the repeated layers use five bits in groups of 64. Of the 120 four-bit projections, the 24 repeated-layer Q/O projections have FP16 rank-32 correction pairs. For layer 6 Q, adding their product after inverse rotation matched the CPU output. The label `v51_nf` alone does not establish compatibility with other NF4 implementations.
- **Vocabulary.** Input rows split into 16,384 NF4, 32,768 NF3, 150,848 trellis rows at *r* = 7 and 58 special rows. Output rows split into 32,768 NF4, 65,536 NF3, 101,696 trellis rows at *r* = 8 and 58 special rows.
- **Other tensors.** Routers and message gates use eight bits in groups of 64. Norms, short convolutions and other small tensors include BF16 and FP32 data.

The closest published reference is [QTIP](https://arxiv.org/abs/2406.11235). Its [reference HYB kernels](https://github.com/Cornell-RelaxML/qtip) use a 16-bit state, two-component vectors, a 512-row base table and 256-weight tiles. Here we found four components, 1,024 rows and 576-weight tiles. [Q-Palette](https://openreview.net/pdf?id=l4F50jpiVH) covers fractional precision and [MC-MoE](https://arxiv.org/abs/2410.06270) covers precision allocation across experts. These are technical comparisons. They establish neither code lineage nor priority.

<a name="comparison"></a>

## Comparing checkpoints

We compared all side tensors and router biases (38,797,824 values) against a [pinned official checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c). For 104 reordered residual and loop queries, nearest cosine matches formed a one-to-one mapping with minimum cosine 0.9999946. Relative L2 means the difference norm divided by the Inkling tensor norm.

| Tensor | Different elements | Relative L2 |
|---|---:|---:|
| Attention sink, BF16 on both sides | 1,113,501 / 1,327,104 | 1.6202% |
| Global KV filter generator | 530,856 / 589,824 | 1.4347% |
| Local KV filters | 163,824 / 163,840 | 0.0236% |
| Residual and loop queries, FP32 | 239,585 / 239,616 | 0.0821% |
| Post-attention convolution | 221,160 / 221,184 | 0.0091% |
| Post-MLP convolution | 221,180 / 221,184 | 0.0972% |
| Router bias, FP32 | 0 / 3,072 | 0% |

The [CSV](../data/weight_diff.csv) covers 38,797,824 values. Closest-direction pairing favors similar query vectors. Rounding the post-attention, post-MLP and local KV filters back to BF16 leaves 36.74%, 58.23% and 29.99% of values unequal.

<details>
<summary>Eight-bit controls</summary>

The pooled controller difference of 0.846% hides two groups. The 48 down projections differ by 3.735% and the 96 forget and gain projections by 0.678%. These groups have equal numbers of elements but different reference norms. The pooled relative error uses the norms of the concatenated arrays.

Group-64 symmetric Q8 applied to original router weights gives 0.667% relative error. The decoded router weights differ by 2.195%. This baseline depends on the quantizer.

</details>

---

[Contents](../README.md) · [Inside Fermion-KV →](kv.md)
