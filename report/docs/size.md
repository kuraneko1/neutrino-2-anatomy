[**日本語版**](size.ja.md)　·　[Contents](../README.md)　·　02

# What does 10.87× mean?

**Terms**　[Expert](glossary.md#expert) · [Layer and pass](glossary.md#loop) · [Token and context](glossary.md#token) · [KV cache](glossary.md#kv) · [BF16 and FP16](glossary.md#float) · [Bits per weight](glossary.md#bpw)

**The 24 layers are still there.** The model keeps all [128 experts](glossary.md#expert) per layer and selects eight for [each token](glossary.md#token). Selecting fewer experts saves work at inference time. The checkpoint must still store all of them.

![Layers 0–5 and 18–23 run once. Layers 6–17 run three times. Six plus 36 plus six gives 48 visits.](../figures/architecture.png)

The middle 12 layers share weights across three passes. Each pass keeps its own [KV history](cache.md). [Inkling-2-Mini already does this](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/config.json). The four open squares mark layers that read the full history. Two run three times, for eight full-history visits in all.

## Why the experts matter

Experts make up **93.84% of the stored model’s logical weights**. Their 16-bit equivalent is 48.92 GB. The expert arrays occupy 4.12 GB. That single change accounts for **94.65% of total savings**.

![Expert bits per weight by layer](../figures/rates.png)

The plot shows code bits per weight across layers 0–23. The shaded layers run three times. They average **1.444** bits, compared with **1.232** elsewhere. The allocation rule is unknown.

## Which size is the starting point?

| Reference | Size | Ratio to Neutrino-2 |
|---|---:|---:|
| Same text shapes at 16 bits | 52.13 GB | 10.87× |
| [Original main file](../data/inkling.json) | 19.53 GB | 4.07× |

The public file already stores most experts in four bits. It also contains vision weights and extra vocabulary rows. Removing those two items reconciles **26.389B** original elements with **26.066B** text elements. [Check the counts](weights.md#scope)

---

[Contents](../README.md) · [How can four bits be enough? →](trellis.md)
