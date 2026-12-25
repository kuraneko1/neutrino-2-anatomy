[**日本語版**](cache.ja.md)　·　[Contents](../README.md)　·　05

# How does long context fit?

**Terms**　[KV cache](glossary.md#kv) · [Attention](glossary.md#attention) · [Channel and block](glossary.md#channel) · [Standard deviation](glossary.md#sigma) · [RMS](glossary.md#norm) · [Relative L2](glossary.md#error)

The **4.80 GB** file holds weights. A conversation needs extra memory. The [KV cache](glossary.md#kv) stores a key for finding each past token and a value for recalling its information.

## How much memory?

![At 128K tokens the NVIDIA BF16 cache needs 4.463 GB. Apple Balanced and Compact need 1.010 GB and 0.853 GB.](../figures/kv-size.png)

<details>
<summary>Token counts and allocations</summary>

| Input plus generated tokens | Apple Compact | Apple Balanced | NVIDIA BF16 |
|---:|---:|---:|---:|
| 32,768 · default | 0.274 GB | 0.318 GB | 1.242 GB |
| 131,072 · advertised limit | 0.853 GB | 1.010 GB | 4.463 GB |

</details>

32K is the default. The advertised limit is 128K (131,072 tokens) including the reply. The bars show cache memory alone. The [Apple presets](https://huggingface.co/FermionResearch/Neutrino-2) compress completed blocks. The NVIDIA path uses [BF16](glossary.md#float). We did not test Neutrino-2 at Inkling’s original 1,048,576-token window.

## Where do the bits go?

| Attention | Visits | Block length | Compact | Balanced |
|---|---:|---:|---:|---:|
| Latest 1,024 tokens | 40 | 64 | K2/V2 | K3/V2 |
| Full history except final layer | 7 | 128 | K3/V2 | K4/V2 |
| Final layer | 1 | 128 | K3/V2 | K4/V3 |

K3/V2 means three bits per key coordinate and two per value coordinate. A key error can shift **where the model looks**. A value error changes **what it reads**. Why Balanced uses an extra value bit in the last layer is unknown.

For local K2/V2, block statistics and token scales bring the cost to **2.625 bits per value**. A simple two-bit grid with two 16-bit parameters per 128 values costs **2.25**. What does the extra space buy?

## What the correction does

For 8.1, 8.2 and 8.3, store 8.2 once and encode −0.1, 0 and +0.1. The kernel also adjusts the spread of each [channel](glossary.md#channel) and restores each token’s vector length after rounding.

![Relative attention output error against BF16](../figures/attention.png)

Left shows [relative output error](glossary.md#error) against BF16. Lower is better. The default divides by σ. Dividing by its square root gave the lowest error in all three slices.

Right shows why the target matters. Turning off norm matching reduced K and V errors but increased output error from **5.07% to 7.03%**.

We simulated both K and V together on CPU using layer 0 and three consecutive slices of one document. This tests the corrections within Fermion-KV. It does not measure long-context answer quality or accuracy against a uniform grid. [Experiment details](kv.md#probe) · [Data](../data/kv.json)

---

[Contents](../README.md) · [Weight format reference →](weights.md)
