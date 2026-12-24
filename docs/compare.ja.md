[**English**](compare.md)　·　[目次](../README.ja.md)　·　01

# 普通の INT4 とどう違うか

**用語**　[重み](glossary.ja.md#weight) · [量子化](glossary.ja.md#quant) · [スカラー](glossary.ja.md#scalar) · [ベクトル](glossary.ja.md#vector) · [INT4 と NF4](glossary.ja.md#formats) · [スケール](glossary.ja.md#scale) · [トレリス](glossary.ja.md#trellis)

普通の [INT4](glossary.ja.md#formats) は**[重み 4 個](glossary.ja.md#weight)に 16 ビット**使う。Neutrino-2 は最小なら**追加 4 ビット**で済む。違いは、一つの番号で何を選ぶかにある。

## 数値を一つずつ丸める

| 方式 | 4 個分のビット | 1 個目 | 2 個目 | 3 個目 | 4 個目 |
|---|---:|---:|---:|---:|---:|
| 元の値 | — | 0.10 | −0.12 | 0.95 | −1.05 |
| INT4 | 16 | 0.07 | −0.07 | 0.91 | −1.05 |
| [NF4](https://arxiv.org/pdf/2305.14314#page=24) | 16 | 0.084 | −0.096 | 1.05 | −1.05 |
| INT2 | 8 | 0.35 | −0.35 | 1.05 | −1.05 |
| 正負のみ | 4 | 0.555 | −0.555 | 0.555 | −0.555 |

この例の INT4 と INT2 は −1.05 から +1.05 まで等間隔に候補を置く。NF4 は 1.05 を倍率に使い、0 付近の候補を多く取る。0.10 は NF4 の方が元に近い。0.95 では NF4 の誤差が 0.10、INT4 は 0.04 になる。正負だけを記録する例では 4 個すべてに絶対値の平均 0.555 を使った。[例の計算式](../tools/baselines.py)

## 数値を組で選ぶ

| 方式 | 1 回に取り出す個数 | 重み 4 個分のビット |
|---|---:|---:|
| [QuIP# E8P](https://proceedings.mlr.press/v235/tseng24a.html) | 8 | 8 |
| [QTIP HYB 公開実装](https://github.com/Cornell-RelaxML/qtip) | 2 | 8 / 12 / 16 |
| **Neutrino-2 の Expert** | **4** | **4 / 5 / 6 / 7 / 8** |

正負だけの 4 ビットで選べるのは固定の 16 通り。Neutrino-2 で 4 ビットずつ進む場合も**候補は 16 通り**だが、表の 65,536 行からどの 16 行を選べるかが直前のビットで変わる。1 行の中でも 4 個の値が別々の大きさを持てる。[窓が動く図を見る](trellis.ja.md)

ここまでは符号だけの比較。[GPTQ](glossary.ja.md#method)（[論文](https://arxiv.org/abs/2210.17323)） は丸め誤差を考慮して番号を決める手法で、INT4 などと組み合わせて使う。

## 倍率も含めると何 GB か

同じ約 245 億個の Expert 重みで比べた。INT4 と NF4 は符号だけならどちらも **12.23 GB**。図の差は倍率の個数と精度の違いから生まれる。

![倍率込みの Expert 容量。INT4 は 12.61 GB、NF4 は 13.76 GB、INT2 は 6.50 GB、Neutrino-2 は 4.12 GB、正負のみは 3.44 GB。](../figures/expert-size-ja.png)

<details>
<summary>符号の容量と倍率の保存条件</summary>

| 方式 | 符号のみ | 倍率込み | 倍率の保存方法 |
|---|---:|---:|---|
| INT4 | 12.23 GB | 12.61 GB | 128 個に 16 ビット |
| NF4 | 12.23 GB | 13.76 GB | 64 個に 32 ビット |
| INT2 | 6.12 GB | 6.50 GB | 128 個に 16 ビット |
| **Neutrino-2** | **4.09 GB** | **4.12 GB** | 実際の倍率とビット幅の記録 |
| 正負のみ | 3.06 GB | 3.44 GB | 128 個に 16 ビット |

</details>

Neutrino-2 だけが実測。ほかは 128 個に 16 ビット、NF4 は 64 個に 32 ビットの倍率を仮定した。共有の表とゼロ位置の追加データは除外。精度や速度は比べていない。[バイト数の内訳](../data/baselines.json)

<details>
<summary>4 ビットの GGUF 版がどちらも 17.63 GB になる理由</summary>

[ggml-org](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/0bdc580634ceac4c4d921f452777bf44228de9af/README.md) は第 0〜19 層の Expert に NVFP4 または IQ4_NL を使い、残りの大きな行列を Q8_0 で保存している。BF16 版は既に量子化した Expert の保存幅を広げたもの。失った情報は戻らない。画像用のファイルは別配布。

</details>

---

[目次](../README.ja.md) · [何と比べて 10.87 倍か →](size.ja.md)
