[**日本語版**](training.ja.md)　·　[Contents](../README.md)　·　04

# Was there extra training?

**Terms**　[FP32 and BF16](glossary.md#precision) · [Attention sink](glossary.md#sink) · [Filter](glossary.md#conv) · [Router](glossary.md#router) · [Relative L2](glossary.md#error) · [Low-rank correction](glossary.md#rank) · [QAT and distillation](glossary.md#training)

**The public weights changed outside the low-bit matrices.** That leaves open whether Fermion ran additional training.

We compared 38.8 million values across all 24 layers. That covers only **0.15% of the model**. The comparison excludes the expert matrices, main attention projections and vocabulary tables.

## How large were the changes?

| Compared with [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) | Values changed | Relative L2 |
|---|---:|---:|
| Short filter after attention | 99.99% | 0.0091% |
| [Attention sink](glossary.md#sink) | 83.90% | 1.6202% |
| KV filter generator | 90.00% | 1.4347% |
| Router bias | 0% | 0% |

Almost every post-attention filter value changed. The sink changed in fewer places but had **178 times the [relative L2 difference](glossary.md#error)** of that filter.

## Could it just be rounding?

The sink uses BF16 in both files. Separately, rounding the short filters back to BF16 left **36.74%** of values after attention and **58.23%** after the feed-forward stage different.

A different starting checkpoint, numerical rescaling or [recovery training](glossary.md#recovery) could explain the differences. Even the rank-32 corrections can be [computed without training](https://arxiv.org/abs/2410.21271). No logs or intermediate weights establish QAT, distillation or which layers were frozen.

[Comparison method](weights.md#comparison) · [Measurements](../data/weight_diff.txt)

---

[Contents](../README.md) · [How does long context fit? →](cache.md)
