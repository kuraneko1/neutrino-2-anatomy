[**日本語版**](training.ja.md)　·　[Contents](../README.md)　·　04

# Was there extra training?

**Terms**　[FP32 and BF16](glossary.md#precision) · [Attention sink](glossary.md#sink) · [Filter](glossary.md#conv) · [Router](glossary.md#router) · [Relative L2](glossary.md#error) · [Low-rank correction](glossary.md#rank) · [QAT and distillation](glossary.md#training)

**The public weights changed outside the low-bit matrices.** That leaves open whether Fermion ran additional training.

We compared 38.8 million values across all 24 layers. That covers only **0.15% of the model**. The comparison excludes the expert matrices, main attention projections and vocabulary tables.

## How large were the changes?

![Post-attention filter and attention sink. Changed shares of 99.99% and 83.90% correspond to relative L2 changes of 0.0091% and 1.6202%.](../figures/change-metrics.png)

<details>
<summary>Exact figures and source</summary>

| Compared with [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) | Values changed | Relative L2 |
|---|---:|---:|
| Short filter after attention | 99.99% | 0.0091% |
| [Attention sink](glossary.md#sink) | 83.90% | 1.6202% |
| KV filter generator | 90.00% | 1.4347% |
| Router bias | 0% | 0% |

</details>

Left shows the share of changed values. Right shows the [relative L2 difference](glossary.md#error). Fewer sink values changed, yet the relative difference was **178 times larger** than for the short filter.

## Could it just be rounding?

The sink uses BF16 in both files. Separately, rounding the short filters back to BF16 left **36.74%** of values after attention and **58.23%** after the feed-forward stage different.

A different starting checkpoint, numerical rescaling or [recovery training](glossary.md#recovery) could explain the differences. Even the rank-32 corrections can be [computed without training](https://arxiv.org/abs/2410.21271). No logs or intermediate weights establish QAT, distillation or which layers were frozen.

[Comparison method](weights.md#comparison) · [Measurements](../data/weight_diff.txt)

---

[Contents](../README.md) · [How does long context fit? →](cache.md)
