[**日本語版**](training.ja.md)　·　[Contents](../README.md)　·　04

# Did they train it again?

**Terms**　[FP32 / BF16](glossary.md#precision) · [Attention sink](glossary.md#sink) · [KV cache](glossary.md#kv) · [Convolution](glossary.md#conv) · [Router](glossary.md#router) · [L2](glossary.md#error) · [Low-rank correction](glossary.md#rank) · [QAT and distillation](glossary.md#training)

**The public weights changed outside the low-bit matrices.** That leaves open whether Fermion ran additional training.

We compared 38.8 million values across all 24 layers. That covers only **0.15% of the model**. The comparison excludes the expert matrices, main attention projections and vocabulary tables.

## How large were the changes?

| Compared with [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) | Values changed | Relative L2 |
|---|---:|---:|
| Short filter after attention | 99.99% | 0.0091% |
| Attention sink | 83.90% | 1.6202% |
| KV filter generator | 90.00% | 1.4347% |
| Router bias | 0% | 0% |

Nearly every filter value changed. The sink changed in fewer places, but its relative change was **about 178 times larger**.

## Could it just be rounding?

The sink uses BF16 in both files. Rounding the new filter back to the original BF16 precision still left **36.74%** of its values different.

A different starting checkpoint, numerical rescaling or recovery training could explain the differences. Even the rank-32 corrections can be [computed without training](https://arxiv.org/abs/2410.21271). No logs or intermediate weights establish QAT, distillation or which layers were frozen.

[Comparison method](weights.md#comparison) · [Measurements](../data/weight_diff.txt)

---

[Contents](../README.md)　·　[What the cache keeps →](cache.md)
