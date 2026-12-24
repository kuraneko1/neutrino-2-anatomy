[**日本語版を読む →**](README.ja.md) · [Fermion-KV equations](docs/kv.md) · [Reproduce the experiments](docs/reproduce.md) · [Raw results](data/)

# Anatomy of Neutrino-2

**How does a 26-billion-weight text model fit in 4.80 GB?** We traced the bytes in Fermion Research’s Neutrino-2 server checkpoint back to their matrix shapes. The expert matrices account for **94.65% of the bytes saved** against a 16-bit representation of those same shapes. Each four-weight vector advances a shared bitstream by just four to eight bits.

There are two separate compression systems. The expert codec reduces the size of the model on disk. Fermion-KV reduces the cost of remembering past tokens on Apple silicon. The inspected NVIDIA runtime uses a BF16 cache.

This independent study covers [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) from **Fermion Research**, the [Inkling-2-Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) from **Thinking Machines Lab**, and `fermion-research 0.3.19`. It includes an independent expert decoder, a CPU model of the Metal KV codec and the measurements behind each figure.

| Question | Finding | Evidence |
|---|---|---|
| Did they remove layers or experts? | The text backbone still has 24 physical layers and 128 experts per layer. | [Configuration and codec checks](data/validation.txt) |
| Does the advertised 10.87× ratio add up? | 52,131,867,648 reference bytes divided by 4,795,427,584 stored bytes gives 10.87116×. | [Byte inventory](data/analysis.json) |
| Can we read the weights independently? | Both lookup tables and ten sampled expert matrices matched the CPU reference exactly. | [Decoder](tools/n2.py) · [Validation](tools/validate.py) |
| Was there extra training? | Some unquantized parameters changed. The training history remains unknown. | [Tensor differences](data/weight_diff.csv) |
| What protects low-bit KV quality? | In one layer, correcting vector lengths reduced attention error even when K and V reconstruction errors increased. | [Ablation](data/kv.json) |

## 1. The architecture behind the denominator

[Inkling’s configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/config.json) and the runtime agree on a hidden width of 2,304, an expert intermediate width of 1,152, top-8 routing, 24 query heads, eight KV heads and 128 coordinates per head. The message gates have rank 64. The vocabulary contains 200,058 unpadded entries.

```text
Layers 0–5       Layers 6–17         Layers 18–23
  6 × 1      +     12 × 3       +       6 × 1        = 48 visits
```

The middle layers reuse their weights. Counting each visit as another set of weights would inflate the compression ratio. The 48 visits **do** matter for the KV cache, where each pass has its own history. Physical layers 5, 11, 17 and 23 use global attention. Across the loop this gives eight global visits and 40 visits with a 1,024-token sliding window.

The original release includes vision and multi-token prediction (MTP) configurations. We found no separate vision or MTP tensor groups in the inspected server file. Fermion distributes a separate speculative draft. These differences limit the scope of the architecture comparison to the text backbone.

**Context.** Inkling specifies 1,048,576 tokens. The [Neutrino-2 release](https://huggingface.co/FermionResearch/Neutrino-2) specifies 131,072, with a default of 32,768 and a default reply budget of 16,384. Prompt and generated tokens share the active window. The parser accepts larger values, including `1m`. Quality and capacity beyond the advertised window have not been tested here.

## 2. Where the bytes went

We counted each original matrix once. Scales, rate arrays, codebooks and low-rank corrections count toward stored bytes only. Decimal GB means 10⁹ bytes.

| Component | Logical elements | Stored bytes | Bits per element |
|---|---:|---:|---:|
| Expert gate + up | 16,307,453,952 | 2,733,892,608 | 1.3412 |
| Expert down | 8,153,726,976 | 1,385,306,112 | 1.3592 |
| Main attention projections | 644,087,808 | 348,327,936 | 4.3265 |
| Input embedding | 460,933,632 | 125,601,744 | 2.1800 |
| Output head | 460,933,632 | 157,008,336 | 2.7250 |
| Routers and message gates | 35,389,440 | 36,495,360 | 8.2500 |
| Remaining native tensors and bias | 3,408,384 | 8,514,560 | mixed |
| Header and two codebooks | — | 280,928 | — |
| **Total** | **26,065,933,824** | **4,795,427,584** | **1.4718** |

The file contains 26.066 billion logical text elements under this convention. Experts account for 93.84% of them. Fermion’s headline model size is 26.4B. Using the shapes present in the file makes the denominator explicit. The **10.87×** comparison uses a hypothetical 16-bit representation. Against the 19.53 GB public release, Fermion reports **4.07×**. Neither ratio directly predicts VRAM consumption or throughput.

## 3. The expert codec, from bytes to floats

### Container

| Offset in bytes | Contents |
|---:|---|
| 0 | Eight ASCII bytes `FERMV510` |
| 8 | Little-endian uint32 compressed length, 58,227 |
| 12 | SHA-256 of the compressed header, 32 bytes |
| 44 | zlib stream expanding to 266,491 bytes of JSON |
| 272,736 | First payload, located by the JSON field `header_bytes` |

The record lengths determine subsequent offsets. The [reader](tools/n2.py) accounts for all 2,203 entries. All 1,147 payload digests matched, and the file hash matched the [published manifest](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/WEIGHTS_MANIFEST.json). The zlib stream describes the layout. The large savings come from lossy coding of the matrices.

### Why 16 bits of state can cost one bit per weight

Each physical layer stores `gu` with shape `[128, 2304, 2304]` and `dn` with shape `[128, 2304, 1152]`. The first axis is expert ID. A separate rate array for each projection selects a bucket from `p_r4` through `p_r8`. Within a bucket, count earlier IDs with that rate to locate the matrix.

1. Split each row into 576-weight tiles. A tile contains 144 steps of four weights. At rate *r*, each tile occupies exactly **18r bytes**.
2. Advance *r* bits in most-significant-bit order. Read the last 16 bits as a state, wrapping to the end of the same tile at the start. Adjacent states share *16 − r* bits. This is a tail-biting trellis.
3. Apply a fixed 16-bit permutation. Ten bits select one of 1,024 int8 vectors, four control signs and two select a cyclic shift. Divide by 36. The 4 KiB base table expands into 65,536 four-component vectors.
4. Multiply by the FP16 row scale with a floor of 10⁻⁶. The CUDA unpacker rounds to BF16. Our reference comparison uses FP32.
5. Undo the rotation with a seeded 9 × 9 orthogonal transform, a normalized Sylvester Hadamard transform of width 256 for GU or 128 for Down, and a sign vector. The result approximates the weights before quantization.

**Example.** At *r* = 5, a tile consumes 90 bytes. Each step shares 11 bits with the preceding state and introduces five bits. The rate is 720 / 576 = **1.25 bits per weight**. A large lookup table is possible because neighboring choices are constrained.

### Which experts get more bits?

Rows are Gate/Up rates, columns are Down rates, both in bits per weight. Each cell counts layer–expert pairs. The [source matrix](data/analysis.json) comes from reading the two rate arrays in matching ID order.

| GU ↓ / Down → | 1.00 | 1.25 | 1.50 | 1.75 | 2.00 |
|---|---:|---:|---:|---:|---:|
| **1.00** | 1,162 | 143 | 42 | 1 | 0 |
| **1.25** | 147 | 126 | 147 | 21 | 1 |
| **1.50** | 60 | 89 | 190 | 158 | 31 |
| **1.75** | 19 | 21 | 73 | 135 | 159 |
| **2.00** | 2 | 11 | 19 | 58 | 257 |

**1,202 of 3,072 pairs (39.1%)** have different GU and Down rates. GU has twice the element count of Down. Weighting accordingly gives **1.33792** bits per weight for codes alone and **1.34718** including scales and rate arrays. The repeated layers average 1.444 bits for codes, compared with 1.232 elsewhere. The rate arrays reveal the allocation but do not identify the criterion used to choose it.

![Mean payload rate in each of the 24 layers. The repeated middle layers receive more bits.](figures/rates.png)

### The remaining weights

- **Attention.** Of 144 projections, 120 use a nonuniform four-bit table in groups of 128. The 24 K/V projections in the repeated layers use five bits in groups of 64. The 24 Q/O projections there have FP16 rank-32 correction pairs. For layer 6 Q, adding their product after inverse rotation matched the CPU output. The label `v51_nf` alone does not establish compatibility with other NF4 implementations.
- **Vocabulary.** Input rows split into 16,384 NF4, 32,768 NF3, 150,848 trellis rows at *r* = 7 and 58 special rows. Output rows split into 32,768 NF4, 65,536 NF3, 101,696 trellis rows at *r* = 8 and 58 special rows.
- **Other tensors.** Routers and message gates use eight bits in groups of 64. Norms, short convolutions and other small tensors include BF16 and FP32 data.

The closest published reference is [QTIP](https://arxiv.org/abs/2406.11235). Its [reference HYB kernels](https://github.com/Cornell-RelaxML/qtip) use a 16-bit state, two-component vectors, a 512-row base table and 256-weight tiles. Here we found four components, 1,024 rows and 576-weight tiles. [Q-Palette](https://openreview.net/pdf?id=l4F50jpiVH) covers fractional precision and [MC-MoE](https://arxiv.org/abs/2410.06270) covers precision allocation across experts. These are technical comparisons. They establish neither code lineage nor priority.

## 4. Did the model undergo further training?

We compared 475 side entries plus router biases against a [pinned official checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c). For 104 reordered residual and loop queries, nearest cosine matches formed a one-to-one mapping with minimum cosine 0.9999946. Relative L2 means the difference norm divided by the original tensor norm.

| Tensor | Different elements | Relative L2 |
|---|---:|---:|
| Attention sink, BF16 on both sides | 1,113,501 / 1,327,104 | 1.6202% |
| Residual and loop queries, FP32 | 239,585 / 239,616 | 0.0821% |
| Post-attention convolution | 221,160 / 221,184 | 0.0091% |
| Post-MLP convolution | 221,180 / 221,184 | 0.0972% |
| Router bias, FP32 | 0 / 3,072 | 0% |

![Layer-by-layer differences in sink projections and short convolutions.](figures/delta.png)

Rounding the two convolution families back to BF16 still leaves 36.74% and 58.23% of their elements different. The Q8 router matrix differs by 2.195% in relative L2, compared with 0.667% for a simple symmetric group-64 absmax baseline. This last comparison depends on the quantizer.

**Interpretation.** Direct rounding of only the low-bit tensors in the public checkpoint cannot explain these observations. Recovery tuning, a different source checkpoint and other numerical transformations remain possible. Even the rank-32 factors are inconclusive because [EoRA](https://arxiv.org/abs/2410.21271) can compute compensation without gradient training. We cannot establish QAT, distillation, a frozen expert set, or a training schedule. The comparison excludes the main expert, attention and vocabulary matrices. [Per-layer CSV](data/weight_diff.csv) · [Aggregate log](data/weight_diff.txt)

## 5. The separate KV codec

The Apple runtime leaves an initial region and an unfinished tail in FP16 where applicable. Completed blocks use channel statistics, token scales and fixed nonuniform scalar codes. The Linux NVIDIA path in this version always uses BF16 KV. Its global cache grows by 32 KiB per context token, plus 160 MiB for sliding windows, before other runtime allocations.

| Metal attention path | Visits | Block length | Compact | Balanced |
|---|---:|---:|---:|---:|
| Sliding window | 40 | 64 | K2/V2 | K3/V2 |
| Global except layer 23 | 7 | 128 | K3/V2 | K4/V2 |
| Final global layer | 1 | 128 | K3/V2 | K4/V3 |

At 131,072 tokens, the reconstructed buffer plan gives **853,180,416 bytes** in Compact and **1,010,073,600 bytes** in Balanced. Both round to the [published Mac measurements](https://huggingface.co/FermionResearch/Neutrino-2). The [technical appendix](docs/kv.md) derives the allocation, identifies the host flags and follows the fused attention math.

### What “whitening” means here

For each head and completed block, the kernel computes means and standard deviations across tokens for each of the 128 coordinates. It subtracts the mean and divides by the standard deviation raised to a power α. The default is 1. An internal switch also permits 0.5. This is diagonal standardization. Cross-channel correlations can remain.

Each token then receives an RMS scale, a signed Hadamard rotation and scalar quantization. The stored scale compensates for changes in the length of the quantized vector. During attention, the key scales move to the query side and the value scales apply to the block’s weighted sum. This avoids reconstructing the entire history.

### Does it help?

We captured actual layer-0 activations from the server model and simulated the Metal K2/V2 transforms on CPU. Three independent 1,024-token sequences came from the model card. Each had 960 compressed tokens and a 64-token tail. We evaluated positions 960–1022, before that last block fills. The reference used the same weights with BF16 KV.

![Attention output error falls from 8.90% without channel adjustment to 5.07% at the default and 4.44% with square-root scaling.](figures/attention.png)

| Adjustment | Key error | Value error | Attention output error |
|---|---:|---:|---:|
| No channel adjustment | 34.26% | 30.57% | 8.90% |
| Subtract mean | 29.64% | 19.53% | 5.45% |
| Mean and σ, default | 29.90% | 20.35% | 5.07% |
| Mean and √σ | 28.24% | 16.79% | **4.44%** |
| Default without norm matching | 29.52% | 20.10% | 7.03% |

All rows use token RMS and rotation. The last row illustrates a trap in evaluating codecs. Removing norm matching slightly improved K and V reconstruction but worsened attention output. Square-root scaling had the lowest output error on all three segments. This is a **one-layer diagnostic**. It says little about long-context reasoning accuracy on its own.

## 6. How to verify the results

Run the tests from the repository root with Python 3.12 and NumPy. The synthetic tests use no model data.

```bash
python3 -m unittest discover -s tests -v
python3 tools/kv/whiten.py
```

With a local copy of the server weights, the inventory and hash checks need only the Python standard library. Decoding an expert also needs NumPy and PyTorch.

```bash
export N2_WEIGHTS=/path/to/neutrino-2-server.weights
python3 tools/n2.py --verify
python3 tools/n2.py --expert 6 gu 7
```

See [the reproduction guide](docs/reproduce.md) for version pins, input hashes, the comparison, the KV probe and figure generation. The repository contains analysis code and aggregate measurements. Obtain the [weights and applicable terms](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) and runtime separately.

**Limits.** We compared all entries of both lookup tables and ten layer-0 matrices against CPU routines. We inspected CUDA PTX, SM80 SASS, Apple AIR and the arm64 host library. We did not execute the Metal kernels, validate CUDA inference, benchmark full generations or reconstruct the training pipeline. Fermion’s reported benchmark retention is independent of the local KV experiment.
