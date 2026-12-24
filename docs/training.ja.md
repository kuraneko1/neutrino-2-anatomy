[**English**](training.md)　·　[目次](../README.ja.md)　·　04

# 追加学習の痕跡はあるか

**用語**　[FP32 / BF16](glossary.ja.md#precision) · [Attention sink](glossary.ja.md#sink) · [Query](glossary.ja.md#query) · [畳み込み](glossary.ja.md#conv) · [ルータとバイアス](glossary.ja.md#router) · [L2](glossary.ja.md#error) · [低ランク補正](glossary.ja.md#rank) · [QAT と蒸留](glossary.ja.md#training)

**低ビット化していない重みも変わっていた。** 公開版の一部を丸めて残りをそのままコピーした、という説明では合わない。追加学習を行ったかどうかは、この差だけでは決められない。

表の上 2 行を比べると、Query はほぼ全要素が変わっていても変化は小さい。Attention sink は変化した箇所が少ないのに、全体のずれは大きい。

| [元の Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) との比較 | 値が違う割合 | 相対 L2 差 |
|---|---:|---:|
| 残差・ループ用 Query · FP32 | 99.99% | 0.082% |
| Attention sink · BF16 | 83.90% | 1.620% |
| ルータのバイアス · FP32 | 0% | 0% |

## 丸めだけで説明できるか

上の 3 項目は比較元と保存精度が同じだった。保存精度が違う短い畳み込みは、元の精度に丸め直して比較した。それでも Attention 後の **36.74%**、特徴を加工する段の後の **58.23%** に差が残った。

## 断定できないこと

精度回復のための調整、元にした重みの違い、別の数値変換が考えられる。ランク 32 の補正行列も [EoRA](https://arxiv.org/abs/2410.21271) のように学習なしで作れる。

学習ログも途中の重みも確認できていない。QAT や蒸留を行ったか、どの層を固定したかは未確定だ。[比較方法](weights.ja.md#comparison) · [実測値](../data/weight_diff.txt)

---

[目次](../README.ja.md)　·　[過去の情報をどう残すか →](cache.ja.md)
