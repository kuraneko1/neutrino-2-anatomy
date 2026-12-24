[**English**](cache.md)　·　[目次](../README.ja.md)　·　05

# 過去の情報をどう残すか

**用語**　[KV キャッシュ](glossary.ja.md#kv) · [トークンとコンテキスト](glossary.ja.md#token) · [Attention](glossary.ja.md#attention) · [BF16 / FP16](glossary.ja.md#float) · [チャネルとブロック](glossary.ja.md#channel) · [標準偏差 σ](glossary.ja.md#sigma) · [Hadamard](glossary.ja.md#rotation) · [RMS](glossary.ja.md#norm) · [L2](glossary.ja.md#error)

**4.80 GB はモデルを保存する容量だ。** 会話が伸びると、過去のトークンを探す目印の Key と、読み出す情報の Value が増える。これが重みとは別に必要なメモリだ。

[公称上限](https://huggingface.co/FermionResearch/Neutrino-2)は入力と生成を合わせて **131,072 トークン**。既定は 32,768。元の Inkling の 1,048,576 トークンで動くかは未検証だ。

## どこを高精度で残すか

Apple 版は埋まっていない末尾のブロックを FP16 で保持する。全履歴を見る層では先頭 4 トークンも FP16 で残す。完成したブロックの精度は下表の通り。K3/V2 は Key の各成分に 3 ビット、Value に 2 ビットを使う。

| 参照範囲 | 実行回数 | ブロック長 | Compact | Balanced |
|---|---:|---:|---:|---:|
| 直近 1,024 トークン | 40 | 64 | K2/V2 | K3/V2 |
| 全履歴 | 7 | 128 | K3/V2 | K4/V2 |
| 最終層の全履歴 | 1 | 128 | K3/V2 | K4/V3 |

131,072 トークン時の KV 用メモリを計算すると Compact は **0.85 GB**、Balanced は **1.01 GB**。調査した NVIDIA 版は BF16 で、割り当て式では約 **4.46 GB** となる。いずれも重みの容量は含まない。

## 平均を引く理由

8.1、8.2、8.3 が並んでいたら、共通の 8.2 は一度だけ保存する。残るのは −0.1、0、+0.1。これで小さな違いを表すために候補を使える。Fermion はさらに各列の散らばりをそろえ、丸めた後にベクトルの長さも補正する。

![第 0 層での Attention 出力の誤差](../figures/attention-ja.png)

丸は 3 区間それぞれの誤差、ひし形はまとめた誤差。左ほど BF16 に近い。紫は既定条件。全条件で回転とトークンごとの RMS を使い、最下段だけ既定条件からノルム補正を外した。

**ノルム補正を外すと** K と V はそれぞれ元の値に近づいた。それでも Attention 出力の誤差は **5.07% から 7.03%** に増えた。何の誤差を測るかで結論が変わる。

サーバー版の第 0 層で Apple 版の計算を CPU 上で模擬した。1,024 トークンの 3 区間の結果から、長文での正答率までは分からない。[計算式と先行研究](kv.ja.md) · [実測値](../data/kv.json)

---

[目次](../README.ja.md)
