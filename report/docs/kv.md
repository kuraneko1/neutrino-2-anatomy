[**日本語版**](kv.ja.md)　·　[Contents](../README.md)　·　B

# Inside Fermion-KV

**Terms**　[Kernel](glossary.md#kernel) · [Whitening](glossary.md#whiten) · [α](glossary.md#alpha) · [RMS](glossary.md#norm) · [Softmax](glossary.md#softmax) · [QJL](glossary.md#qjl) · [Lloyd–Max](glossary.md#lloyd)

Start with the [cache chapter](cache.md). These equations reconstruct the Metal path in version 0.3.19. We inspected the binaries statically and simulated the math on CPU. No Apple hardware was tested. Instruction numbers refer to LLVM 22.

The kernel performs [diagonal standardization](glossary.md#whiten). It adjusts the spread of each coordinate. Correlations between coordinates can remain.

## Storage per block

For one K or V coordinate, two FP16 statistics per channel plus one FP16 factor per token add **32/B + 16/128 bits**. That is 0.625 bits for B = 64 and 0.375 for B = 128. A uniform grid with FP16 scale and offset per 128 values adds 32/128 = 0.25 bits. This compares completed blocks only.

Compact grows by 5.75 KiB per token averaged over each full 128-token block. The NVIDIA BF16 estimate is 160 MiB + 32 KiB per token. The 256-token tail is a buffer capacity. Its actual occupancy was not measured.

The [AIR reader](../tools/kv/metal.py) identifies the same whitening template with four Key/Value specializations (2/2, 3/2, 4/2 and 4/3). The attention instruction numbers below refer to 3/2. The host’s layer-0 seed starts at 0x51A7C3. The CPU probe uses pass index zero and float64 accumulation. It does not reproduce shader rounding bit for bit.

<details>
<summary>Buffer layout and host settings</summary>

The arm64 code at `0x3514–0x3560` reads `FV51_KV_ALPHA`. An unset variable selects ordinary standard deviation. The strings `0.5` and `sqrt` select its square root. The call site at `0x2a13c–0x2a170` passes the flag and per-pass fields to `KvSealCfg`. Initializers at `0xbb44–0xc1f8` select rates. The constant at `0x68688` sets `use_qjl=0` and `norm_match=1` for ordinary modes. The separate internal `k2qjl` path is outside the simulation.

Each block stores four 128-element FP16 vectors per head, the means and scales for K and V. Each token also has two FP16 scalars per head. With eight KV heads, that costs 8,192 bytes per block plus 32 bytes per token. For a single pass with B tokens per block, N allocated blocks and P prefix tokens, the byte count is

```text
(256 + P) × 4,096 + N × [8,192 + B × (32 + 128 × (key_bits + value_bits))]
```

All terms are bytes across eight heads. B counts tokens. The code term is 128 × (key_bits + value_bits) bytes per token. The 256 denotes capacity of the FP16 tail buffer. Its occupancy varies. For sliding attention, P = 0, B = 64 and N = 18 in a ring. For global attention, P = 4, B = 128 and N = ceil(context / 128). The 131,072-token configuration has 40 sliding, seven ordinary global and one final global pass. Summing their individual widths gives **853,180,416** bytes in Compact and **1,010,073,600** in Balanced. These are KV allocations only. The [model card](https://huggingface.co/FermionResearch/Neutrino-2) reports rounded values of 0.85 and 1.01 GB.

</details>

## Encoding

![64 tokens across eight heads. K2/V2 stores 32 KiB of codes plus 8 KiB of channel statistics and 2 KiB of token scales.](../figures/kv-codec.png)

One local Compact block (K2/V2) covers 64 tokens, 8 heads and 128 coordinates per head for each of K and V. The three buffers total **42 KiB**. The read path combines them to score keys and sum weighted values.

Consider K or V separately for one pass, head and block. The matrix X has B rows and 128 columns. The following operations use per-coordinate multiplication and division. Let h round to FP16 and define RMS with a small stabilizer. The [NumPy implementation](../tools/kv/whiten.py) accumulates in higher precision than the shader.

**1. Standardize each column.** In `fv51_kv_seal_blk`, instructions %107–%167 compute the mean and scale. The variance uses the rounded mean. Instructions %175–%187 store the four statistics vectors.

```text
μ = h(mean over tokens of X)
σ = max(sqrt(max(mean over tokens of X² − μ², 0) + 10⁻⁸), 10⁻⁴)
s = max(h(σ^α), 10⁻⁴)
```

No off-diagonal covariance is estimated. The transform can leave correlated coordinates and the subsequent row normalization can change their variances again.

**2. Normalize each row.** For token x, %312–%325 and %438–%451 form z = (x − μ) / s and a = h(RMS(z)). RMS is the square root of the mean of the squared coordinates plus 10⁻¹². The kernel does not subtract another row mean.

**3. Rotate and quantize.** A deterministic sign vector depends on pass and KV head. Let R denote the normalized Hadamard transform after those sign flips. K and V share the same signs and rotation across blocks within a pass and head. Instructions %189–%219, %324–%360 and %450–%484 transform Rz / max(a, 10⁻⁶) and quantize coordinates to 4, 8 or 16 fixed reconstruction levels. At two bits, zero is a boundary. The levels are ±0.4521484375 and ±1.5048828125. The [centroid check](../tools/kv/centroids.py) compares against Gaussian and spherical Lloyd–Max solutions. Neither exactly reproduces all the stored levels. Their origin is undetermined.

**4. Match the length after quantization.** Let c be the decoded vector of scalar levels. In the standard path, %425–%434 and %487–%500 replace a with a′ = h(a / RMS(c)). This targets the length in standardized coordinates. The restored vector in the original coordinates is

$$
\hat x = \mu + s \odot R^{\mathsf T}(a' c).
$$

The diagonal scaling and rotation generally do not commute. That detail determines where the read path must spend work.

## Reading a block in attention

The K3/V2 split-K function at %521–%541, %573, %607 and %963 transforms a query once per block. The unscaled dot product becomes

$$
q^{\mathsf T}\hat k_t =
q^{\mathsf T}\mu_K +
a'_{K,t}\, [R(s_K\odot q)]^{\mathsf T}c_{K,t}.
$$

Attention scaling and relative position bias are handled separately. Although the first term is constant within a block, it changes across blocks. Dropping it changes how the softmax distributes probability between blocks.

On the value side, %1020–%1055 reduce the code vectors before inverse rotation. If the weights p share a common softmax normalization, the block contributes

$$
\left(\sum_t p_t\right)\mu_V +
s_V\odot R^{\mathsf T}\left(\sum_t p_t\,a'_{V,t}c_{V,t}\right).
$$

The kernel merges block contributions through online softmax. Each block’s mean offset must be applied before merging, including when mixing compressed and uncompressed tokens. It avoids expanding the entire history. The cost is a query transform and an inverse value transform per block because the scale vectors vary by block.

<a name="probe"></a>

## Layer 0

The [CPU probe](../tools/kv/probe.py) splits the first 3,072 model-card tokens into three consecutive inputs. Each has 15 compressed blocks of 64 tokens followed by a 64-token BF16 tail. We score positions 960–1022 before that tail fills. All runs use K2/V2, row RMS and signed rotation.

| Adjustment | Key error | Value error | Attention output error |
|---|---:|---:|---:|
| No column adjustment | 34.26% | 30.57% | 8.90% |
| Subtract mean | 29.64% | 19.53% | 5.45% |
| Mean and σ, default | 29.90% | 20.35% | 5.07% |
| Mean and √σ | 28.24% | 16.79% | **4.44%** |
| Default without norm matching | 29.52% | 20.10% | 7.03% |

The relative L2 error pools the [three segments](../data/kv.json). K/V errors are measured before casting back to BF16. The CPU reference includes relative position bias. Output is measured before the final projection. These are within-codec controls, not cross-paper accuracy scores.

## How other KV codecs differ

| Method | What changes in Fermion-KV |
|---|---|
| [KIVI](https://arxiv.org/abs/2402.02750) | KIVI groups keys by channel and values by token. Fermion applies both channel and token adjustments to K and V. |
| [SealKV](https://arxiv.org/html/2612.02036v1) | Both store block means separately. Fermion also scales each column before rotation and rounds coordinates individually. SealKV uses a trellis. |
| [KVarN](https://arxiv.org/html/2606.03458v1) | KVarN iterates normalization after rotation. Fermion normalizes columns then rows once before rotation. |
| [NSNQuant](https://arxiv.org/html/2505.18231v1) | NSNQuant scales rows twice around a mean subtraction. Fermion starts with column means and spreads. |
| [TurboQuant](https://arxiv.org/html/2504.19874v1) | Both rotate and use uneven levels. Fermion’s normal modes correct length with QJL off. |
| [OSCAR](https://arxiv.org/html/2605.17757v1) | OSCAR chooses a rotation before inference. Fermion estimates scales from each live block. |

---

[Contents](../README.md) · [Reproduce the results →](reproduce.md)
