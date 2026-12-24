[**日本語版 →**](kv.ja.md) · [Main report](../README.md) · [Reproduction guide](reproduce.md)

# Fermion-KV at the kernel boundary

The Apple implementation in `fermion-research 0.3.19` processes completed blocks of previous tokens. The host controls **when** a block is sealed and the bit width of each pass. The Metal kernel computes **how** that block is represented. All offsets below refer to the binaries in the [input inventory](reproduce.md). AIR instruction numbers follow llvmlite with LLVM 22 and can change with the disassembler.

## Host configuration and memory

The arm64 code at `0x3514–0x3560` reads `FV51_KV_ALPHA`. An unset variable selects ordinary standard deviation. The strings `0.5` and `sqrt` select its square root. The call site at `0x2a13c–0x2a170` passes the flag and per-pass fields to `KvSealCfg`. Initializers at `0xbb44–0xc1f8` select rates. The constant at `0x68688` sets `use_qjl=0` and `norm_match=1` for ordinary modes. The separate internal `k2qjl` path is outside the simulation.

Each block stores four 128-element FP16 vectors per head, the means and scales for K and V. Each token also has two FP16 scalars per head. With eight KV heads, that costs 8,192 bytes per block plus 32 bytes per token. For a single pass with B tokens per block, N allocated blocks and P prefix tokens, the byte count is

```text
(256 + P) × 4,096 + N × [8,192 + B × (32 + 128 × (key_bits + value_bits))]
```

The 256 denotes capacity of the FP16 tail buffer. Its occupancy varies. For sliding attention, P = 0, B = 64 and N = 18 in a ring. For global attention, P = 4, B = 128 and N = ceil(context / 128). The 131,072-token configuration has 40 sliding, seven ordinary global and one final global pass. Summing their individual widths gives **853,180,416** bytes in Compact and **1,010,073,600** in Balanced. These are KV allocations only. The [model card](https://huggingface.co/FermionResearch/Neutrino-2) reports rounded values of 0.85 and 1.01 GB.

## Writing a block

Consider K or V separately for one pass, head and block. The matrix X has B rows and 128 columns. The following operations use per-coordinate multiplication and division. Let h round to FP16 and define RMS with a small stabilizer. The [NumPy implementation](../tools/kv/whiten.py) accumulates in higher precision than the shader.

**1. Standardize each column.** In `fv51_kv_seal_blk`, instructions %107–%167 compute the mean and scale. The variance uses the rounded mean. Instructions %175–%187 store the four statistics vectors.

```text
μ = h(mean over tokens of X)
σ = max(sqrt(max(mean over tokens of X² − μ², 0) + 10⁻⁸), 10⁻⁴)
s = max(h(σ^α), 10⁻⁴)
```

No off-diagonal covariance is estimated. The transform can leave correlated coordinates and the subsequent row normalization can change their variances again.

**2. Normalize each row.** For token x, %312–%325 and %438–%451 form z = (x − μ) / s and a = h(RMS(z)). RMS is the square root of the mean of the squared coordinates plus 10⁻¹². The kernel does not subtract another row mean.

**3. Rotate and quantize.** A deterministic sign vector depends on pass and KV head. Let R denote the normalized Hadamard transform after those sign flips. Both K and V use that rotation across blocks. Instructions %189–%219, %324–%360 and %450–%484 transform Rz / max(a, 10⁻⁶) and quantize coordinates to 4, 8 or 16 fixed reconstruction levels. At two bits, these are ±0.4521484375 and ±1.5048828125. The [centroid check](../tools/kv/centroids.py) compares against Gaussian and spherical Lloyd–Max solutions. Neither exactly reproduces all the stored levels. Their origin is undetermined.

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

The kernel merges block contributions through online softmax. It avoids expanding the entire history. The cost is a query transform and an inverse value transform per block because the scale vectors vary by block.

## Which parts have precedents?

| Work | Shared idea | Relevant difference |
|---|---|---|
| [SealKV §§3.2–3.3](https://arxiv.org/html/2612.02036v1) | Sealed blocks, key mean as a logit offset, value mean weighted by attention mass | SealKV centers in the rotated basis, uses row standard deviation and CPTC trellises. In Fermion, channel-dependent scaling precedes rotation. Centering alone would commute with a fixed linear rotation. |
| [KVarN §3.3](https://arxiv.org/html/2606.03458v1) | Scales on both token and channel axes | KVarN iterates variance normalization after rotation. Here column standardization and row RMS run once each before rotation. |
| [NSNQuant](https://arxiv.org/html/2505.18231v1) | Centering, normalization and Hadamard mixing | NSNQuant normalizes rows, subtracts column means, then normalizes rows again. Here the first stage divides by a power of column standard deviation. |
| [TurboQuant](https://arxiv.org/html/2504.19874v1) | Rotation and nonuniform scalar coding | The normal Metal modes use norm matching with QJL off. A separate residual path exists. |
| [OSCAR](https://arxiv.org/html/2605.17757v1) | Reducing the attention error from low-bit KV | OSCAR selects rotations and clipping offline using attention-aware statistics. This seal kernel estimates K and V statistics from the live block without fitting query covariance. |

## What the layer-0 experiment tests

[The probe](../tools/kv/probe.py) holds server weights, queries and source KV fixed. It changes only the simulated compression of the first 15 blocks. Each run retains RMS, signed rotation and the same two-bit reconstruction levels. We score the CPU attention output before the output projection, including relative position bias. K/V reconstruction error uses floating-point reconstructions. The CPU attention function receives BF16 inputs. We pool the three segments before taking relative L2. [Segment measurements](../data/kv.json) · [Results table](../README.md#5-the-separate-kv-codec)

Centering accounted for most of the observed reduction from 8.90% to 5.07%. Dividing by σ gives small-amplitude coordinates equal standing in standardized space. Multiplying by σ again on read can magnify an error in a large-amplitude coordinate. Square-root scaling is an intermediate choice, and won on all three segments. The result is specific to this input and layer. It does not rank other papers’ implementations or measure generated-answer quality.
