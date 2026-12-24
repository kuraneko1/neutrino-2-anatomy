[**English**](training.md)　·　[目次](../README.ja.md)　·　04

# 追加学習の痕跡はあるか

**用語**　[FP32 と BF16](glossary.ja.md#precision) · [Attention sink](glossary.ja.md#sink) · [フィルタ](glossary.ja.md#conv) · [ルータ](glossary.ja.md#router) · [相対 L2](glossary.ja.md#error) · [低ランク補正](glossary.ja.md#rank) · [QAT と蒸留](glossary.ja.md#training)

**低ビット化していない重みにも差があった。** その差だけで追加学習を行ったかどうかは決められない。

全 24 層で約 3,880 万個の値を比較した。モデル全体の **0.15%** にあたる。Expert 本体、Attention の主要な行列、語彙表は比較対象に含めていない。

## どれほど変わったか

![Attention 後の短いフィルタと Attention sink の変化率は 99.99% と 83.90%。相対 L2 差は 0.0091% と 1.6202%。](../figures/change-metrics-ja.png)

<details>
<summary>数値と比較元</summary>

| [元の Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) との比較 | 値が違う割合 | [相対 L2 差](glossary.ja.md#error) |
|---|---:|---:|
| Attention 後の短いフィルタ | 99.99% | 0.0091% |
| [Attention sink](glossary.ja.md#sink) | 83.90% | 1.6202% |
| KV 用フィルタの生成行列 | 90.00% | 1.4347% |
| ルータのバイアス | 0% | 0% |

</details>

左は値が変わった割合、右は[変化の大きさ](glossary.ja.md#error)。Attention 後の短いフィルタはほぼ全要素が変わった。変化した割合が低い Attention sink の方が、相対 L2 差はこのフィルタの **約 178 倍**だった。

## 丸めだけで説明できるか

Attention sink の保存精度は双方とも BF16。一方、短いフィルタの値を元の BF16 に丸め直すと、Attention 後は **36.74%**、特徴を加工する段の後は **58.23%** の値に差が残った。

別の重みから出発した可能性、倍率の調整、[精度回復のための追加学習](glossary.ja.md#recovery)が考えられる。ランク 32 の補正は[学習なしでも計算できる](https://arxiv.org/abs/2410.21271)。学習ログや途中の重みがないため、QAT や蒸留の有無、固定した層は特定できない。

[比較方法](weights.ja.md#comparison) · [実測値](../data/weight_diff.txt)

---

[目次](../README.ja.md) · [長い会話をどう記憶するか →](cache.ja.md)
