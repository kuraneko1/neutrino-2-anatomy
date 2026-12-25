[**日本語版を読む →**](README.ja.md)　·　[Glossary](docs/glossary.md)　·　[Run the checks](docs/reproduce.md)

# Neutrino-2 anatomy

[**Try KV compression on another model →**](kvpack/README.md) · PyTorch and a llama.cpp CUDA patch tested with Qwen3 and SmolLM2.

**How did Neutrino-2 fit about 26 billion weights into 4.80 GB?**

Most weights belong to small networks called [experts](docs/glossary.md#expert). Neutrino-2 spreads out unusually large values in each expert and encodes the weights in groups of four. Layers that run repeatedly get more bits on average. Small corrections compensate for rounding. All 24 text layers of Inkling-2-Mini remain. The whole file averages [**1.472 bits per weight**](docs/size.md).

The [original Inkling-2-Mini file](data/inkling.json) is **19.53 GB**. [Fermion’s server file](https://huggingface.co/FermionResearch/Neutrino-2) is **4.80 GB**. That gives **4.07×**. The advertised **10.87×** starts from [the same text weights at 16 bits](docs/size.md).

<details>
<summary>Compare download sizes</summary>

![Inkling-2-Mini weight files in decimal GB](figures/release.png)

[GGUF downloads](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af) exclude vision. The original 19.53 GB file includes it. [Format labels](docs/glossary.md#gguf) · [Why the 16-bit sizes differ](docs/weights.md#scope)

</details>

## How does this differ from ordinary quantization?

[Quantization](docs/glossary.md#quant) replaces precise values with choices from a smaller set and stores the indices. Consider four weights.

| Method | What the code chooses | Code bits for four |
|---|---|---:|
| [Uniform INT4](docs/compare.md) | One of 16 levels for each weight | 16 |
| [Original binary Bonsai](https://huggingface.co/prism-ml/Bonsai-27B-gguf) | A sign for each weight at one shared magnitude | 4 |
| Neutrino-2 experts | A group of four values that can differ in magnitude | 4–8 |

Neutrino-2 **reads 16 bits to look up four values**. In the example below, the next step drops the four bits on the left, keeps the middle twelve and adds `1101` on the right.

![Two consecutive windows share twelve bits and the second takes four new bits](figures/window.png)

The table has 65,536 rows. With four new bits, only **16 rows** can come next. The twelve retained bits determine *which* sixteen. That constraint is the key to [trellis quantization](docs/trellis.md).

## What is a rotation?

A rotation can spread a large value across several coordinates in a reversible way. Here is a four-dimensional [Hadamard transform](docs/glossary.md#rotation).

```text
[8, 0, 0, 0]  →  [4, 4, 4, 4]
```

The largest value falls from 8 to 4. Both vectors still have length 8. Apply the same rotation to the inputs and weights. Multiply corresponding entries and add them up. Before rounding, the result stays the same. That gives the quantizer a chance to keep small differences that a single large value could otherwise overwhelm.

## How was the model made?

The [stored matrices](docs/weights.md) suggest the following process.

1. **Rotate the weights** to spread out large values.
2. **Allocate bits.** Experts hold about 94% of the weights and use 1.35 bits per weight on average. The main [attention](docs/glossary.md#attention) matrices use four or five bits. The [router](docs/glossary.md#router) selects experts and uses eight bits per weight.
3. **Encode groups of four.** The two matrices in each expert can use different rates. The [expert heatmap](docs/trellis.md#expert-map) shows the choices for Gate + Up and Down.
4. **Correct errors.** The middle layers run three times. Some of their attention matrices carry small correction matrices.

Some weights kept at high precision also changed. The finished file cannot establish how the rates were chosen or whether [additional training](docs/training.md) helped recover quality.

## How does the KV cache limit errors?

On Apple silicon, a separate codec compresses [information from earlier tokens](docs/glossary.md#kv). For `8.1, 8.2, 8.3`, store the mean `8.2` once and quantize the differences `−0.1, 0, +0.1`. The available levels can now describe small variations.

The codec adjusts the spread of each channel with [diagonal whitening](docs/glossary.md#whiten) and normalizes each token vector. It then rotates the vector, rounds it and corrects its length.

We simulated two-bit keys and values on CPU for layer 0. The table measures [output error](docs/glossary.md#error) against the original BF16 cache. Lower is better.

| Adjustment | Relative attention output error |
|---|---:|
| Rotation and per-token normalization | 8.90% |
| Also subtract the mean | 5.45% |
| Subtract the mean and divide by the standard deviation (default) | 5.07% |
| Subtract the mean and divide by its square root | 4.44% |

Removing only the length correction from the default raised error from **5.07% to 7.03%**. We tested [three slices of one document](docs/kv.md#probe). Long-context answer accuracy remains untested. The inspected NVIDIA runtime stores its cache in [BF16](docs/glossary.md#float).

[KVPack](kvpack/README.md) applies this method to ordinary GGUF models. You can choose the key and value precision independently.

## How did we find out?

We decompressed the file header and located the matrices using its 2,203 entries. We then traced the Python extension and [inspected the compiled code](docs/reproduce.md) for NVIDIA CUDA and Apple Metal to see how the weight and KV decoders turn bits back into numbers.

We wrote an [independent Python decoder](tools/n2.py) for the expert weights. Every entry in both lookup tables and ten sampled layer-0 matrices [matched the vendor’s CPU reference exactly](data/validation.txt). That verifies how to read the compressed values. The original training process remains unknown.

## Explore the evidence

| | Chapter | Finding |
|---|---|---|
| 01 | [How does this differ from INT4?](docs/compare.md) | One code can choose several values together. |
| 02 | [What does 10.87× mean?](docs/size.md) | It uses a 16-bit starting point. |
| 03 | [How can four bits be enough?](docs/trellis.md) | [Heatmap of all 3,072 experts](docs/trellis.md#expert-map) |
| 04 | [Was there extra training?](docs/training.md) | Uncompressed weights changed too. The cause is open. |
| 05 | [How does long context fit?](docs/cache.md) | Apple and NVIDIA use different caches. |

**Technical notes**　[Weight format](docs/weights.md) · [KV equations](docs/kv.md) · [Measurements](data/)

Independent analysis of Fermion Research’s Neutrino-2 and runtime 0.3.19. We did not benchmark full-model generation quality or GPU throughput.
