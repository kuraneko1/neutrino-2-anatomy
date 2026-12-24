[**日本語版**](training.ja.md)　·　[Contents](../README.md)　·　04

# Did they train it again?

**Terms**　[FP32 / BF16](glossary.md#precision) · [Attention sink](glossary.md#sink) · [Query](glossary.md#query) · [Convolution](glossary.md#conv) · [Router](glossary.md#router) · [L2](glossary.md#error) · [Low-rank correction](glossary.md#rank) · [QAT and distillation](glossary.md#training)

**Something changed outside the compressed matrices.** That rules out a conversion that left all other weights untouched. We cannot tell from those changes whether anyone ran a training step.

Compare the first two rows below. Almost every query element changed, yet the change was small. The sink weights changed in fewer places but moved much further overall.

| Compared with [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) | Elements changed | Relative L2 |
|---|---:|---:|
| Residual and loop queries · FP32 | 99.99% | 0.082% |
| Attention sink · BF16 | 83.90% | 1.620% |
| Router bias · FP32 | 0% | 0% |

## Could it just be rounding?

Both checkpoints use the same precision for the three rows above. For the short convolutions, we also rounded the new values back to the original precision. **36.74%** of elements after attention and **58.23%** after the feed-forward stage still differed.

## What remains open

The differences fit recovery tuning, a different starting checkpoint or other numerical edits. The rank-32 correction matrices are also inconclusive. [EoRA](https://arxiv.org/abs/2410.21271) can compute them without gradient training.

No training logs or intermediate checkpoints were available. We cannot identify QAT, distillation or frozen layers. [Matching method](weights.md#comparison) · [Measurements](../data/weight_diff.txt)

---

[Contents](../README.md)　·　[What the cache keeps →](cache.md)
