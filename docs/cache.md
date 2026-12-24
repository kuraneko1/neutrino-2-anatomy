[**日本語版**](cache.ja.md)　·　[Contents](../README.md)　·　05

# What the cache keeps

**Terms**　[KV cache](glossary.md#kv) · [Token and context](glossary.md#token) · [Attention](glossary.md#attention) · [BF16 / FP16](glossary.md#float) · [Channel and block](glossary.md#channel) · [Standard deviation](glossary.md#sigma) · [Hadamard](glossary.md#rotation) · [RMS](glossary.md#norm) · [L2](glossary.md#error)

**The 4.80 GB file is only the starting point.** As the conversation grows, the model keeps a key to find each past token and a value to retrieve its information. This memory grows separately from the weights.

The [advertised window](https://huggingface.co/FermionResearch/Neutrino-2) is **131,072 tokens**, shared between input and generation. The default is 32,768. Inkling’s original 1,048,576-token setting is unverified here.

## Which tokens stay precise?

On Apple silicon, the runtime keeps an unfinished block in FP16. Global attention also keeps the first four tokens in FP16. Older completed blocks use the following rates. K3/V2 means three bits per key coordinate and two per value coordinate.

| Attention | Visits | Tokens per block | Compact | Balanced |
|---|---:|---:|---:|---:|
| Recent 1,024 tokens | 40 | 64 | K2/V2 | K3/V2 |
| Full history | 7 | 128 | K3/V2 | K4/V2 |
| Last layer | 1 | 128 | K3/V2 | K4/V3 |

The buffer calculation gives **0.85 GB** in Compact and **1.01 GB** in Balanced at 131,072 tokens. The inspected NVIDIA runtime uses BF16, about **4.46 GB** by its allocation formula. These numbers cover KV alone.

## Why subtract the mean?

Imagine three readings of 8.1, 8.2 and 8.3. Store 8.2 once. The remaining differences are −0.1, 0 and +0.1. The small changes now get the full range of the quantizer. Fermion also adjusts each channel’s spread and corrects the length of each vector after rounding.

![Layer zero attention error across three samples](../figures/attention.png)

Circles show three inputs. Diamonds show pooled output error versus BF16. Lower is better. Purple marks the default. All runs use rotation and token RMS. The final row removes norm matching from the default.

**The surprise** was that skipping norm matching made K and V individually closer to their originals but raised attention error from **5.07% to 7.03%**. The target you measure matters.

We simulated the Metal math on CPU using layer 0 of the server model. Three 1,024-token samples cannot establish long-context answer quality. [Equations and prior work](kv.md) · [Raw values](../data/kv.json)

---

[Contents](../README.md)
