[**Read in English →**](README.md)　·　[用語集](docs/glossary.ja.md)　·　[再現手順](docs/reproduce.ja.md)

# Neutrino-2 完全解剖

[**他モデルで KV 圧縮を試す →**](kvpack/README.ja.md)　·　PyTorch と llama.cpp 用 CUDA パッチ。Qwen3 と SmolLM2 で動作確認。

**約 260 億個の重みを 4.80 GB に収めるために、Neutrino-2 は何をしたのか。**

重みの大半を占める [Expert](docs/glossary.ja.md#expert) では、一部に集中した大きな値を分散させ、重みを 4 個ずつまとめて保存する。さらに、繰り返し使う層には多めにビットを配り、丸めてずれた値を補正する。元の Inkling-2-Mini のテキスト用 24 層はすべて残っている。ファイル全体では [重み 1 個あたり **1.472 ビット**](docs/size.ja.md) になった。

[元の Inkling-2-Mini](data/inkling.json) は **19.53 GB**、[Neutrino-2 サーバー版](https://huggingface.co/FermionResearch/Neutrino-2) は **4.80 GB**。配布容量の比は **4.07 倍**。公称 **10.87 倍** は[同じテキスト用の重みを 16 ビットで保存した場合](docs/size.ja.md)との比較だ。

<details>
<summary>配布ファイルの容量を比較する</summary>

![Inkling-2-Mini 系の重みファイルの容量](figures/release.png)

[図の GGUF 版](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af)は画像用の重みが別配布。元の 19.53 GB には含まれる。[図の用語](docs/glossary.ja.md#gguf) · [16 ビット版の容量が違う理由](docs/weights.ja.md#scope)

</details>

## 普通の量子化と何が違うのか

[量子化](docs/glossary.ja.md#quant)とは、細かな数値を少数の候補で近似し、選んだ番号を保存することだ。重み 4 個を保存する場合で比べてみよう。

| 方式 | 何を選ぶか | 4 個分の符号 |
|---|---|---:|
| [一般的な INT4](docs/compare.ja.md) | 1 個ずつ 16 候補から選ぶ | 16 ビット |
| [初代 Bonsai の二値版](https://huggingface.co/prism-ml/Bonsai-27B-gguf) | 共通の大きさに正負を付ける | 4 ビット |
| Neutrino-2 の Expert | 大きさの違う 4 個の値を組で選ぶ | 4〜8 ビット |

Neutrino-2 は **16 ビットを読んで表から 4 個の値を取り出す**。下の例では、次に読むときに左の 4 桁を外し、中央の 12 桁を残して、右に `1101` を足す。

![前の 12 ビットを再利用し、右に 4 ビットを追加する](figures/window.png)

表は 65,536 行あるが、追加が 4 ビットなら次に選べるのは **16 行**。どの 16 行かは、直前の 12 ビットで変わる。これが [トレリス量子化](docs/trellis.ja.md)の仕組みだ。

## 回転とは何か

一つの成分に集中した大きな値を、元に戻せる形で分散させる。例えば [Hadamard 回転](docs/glossary.ja.md#rotation)を使うと、次のように変換できる。

```text
[8, 0, 0, 0]  →  [4, 4, 4, 4]
```

最大値は 8 から 4 に下がるが、ベクトルの長さはどちらも 8。重みと入力を同じように回転すれば、対応する数を掛けて足した結果（内積）も、丸める前なら変わらない。値の偏りが小さくなると、一部の大きな値に合わせて小さな値が潰れるのを抑えられる。

## どうやって作ったのか

[重みの構造](docs/weights.ja.md)から、圧縮の流れを次のように推定した。

1. **回転する。** 重みの偏りを小さくする。
2. **ビットを配る。** 全体の約 94% を占める Expert は平均 1.35 ビット。[Attention](docs/glossary.ja.md#attention) の主要な行列には 4〜5 ビット、Expert を選ぶ[ルータ](docs/glossary.ja.md#router)には 8 ビットを使う。
3. **数値を組で保存する。** Expert ごとに決めた幅でトレリス符号を記録する。幅は [Gate＋Up と Down](docs/trellis.ja.md#expert-map)で別々に選べる。
4. **誤差を補う。** 3 回使う中央の層では、Attention の一部に小さな補正行列を加える。

低ビット化していない重みにも差があった。ただし、配分を決めた基準や[精度を回復するための追加学習](docs/training.ja.md)の有無は、完成した重みだけでは分からない。

## KV キャッシュはなぜ崩れにくいのか

Apple 版では、会話の履歴を保持する [KV キャッシュ](docs/glossary.ja.md#kv)を別の方法で圧縮する。例えば `8.1, 8.2, 8.3` なら、平均の `8.2` は一度だけ保存し、残りの `−0.1, 0, +0.1` を量子化する。小さな違いを表すためにビットを使える。

さらに、列ごとのばらつきをそろえる[白色化](docs/glossary.ja.md#whiten)と、トークンごとの大きさの調整を行う。回転して丸めた後はベクトルの長さも補正する。

第 0 層の Key と Value を各 2 ビットにする処理を CPU で模擬した。表は圧縮前の BF16 に対する[出力のずれ](docs/glossary.ja.md#error)で、小さいほどよい。

| 補正の条件 | Attention 出力の相対誤差 |
|---|---:|
| 回転とトークンごとの正規化 | 8.90% |
| さらに平均を引く | 5.45% |
| 平均を引いて標準偏差で割る（既定） | 5.07% |
| 平均を引いて標準偏差の平方根で割る | 4.44% |

既定設定から長さの補正だけを外すと、誤差は **5.07% から 7.03%** に増えた。これは[一つの文書を 3 区間に分けた実験](docs/kv.ja.md#probe)で、長文の正答率は測っていない。調査した NVIDIA 版は [BF16](docs/glossary.ja.md#float) で履歴を保存する。

[KVPack](kvpack/README.ja.md) はこの計算を通常の GGUF に使えるようにした実装。K と V の保存精度を別々に選べる。

## どうやって解析したのか

まず重みファイルの先頭を展開し、2,203 件の目録から行列の位置と大きさを読み取った。次に Python 拡張の計算を追い、NVIDIA の CUDA と Apple の Metal の[コンパイル済みコード](docs/reproduce.ja.md)を調べた。重みと KV のそれぞれで、ビット列をどう数値に戻すかが分かった。

Expert の復号手順を [Python で独立に実装](tools/n2.py)した。符号表 2 種の全要素と第 0 層から選んだ 10 行列は、配布元の CPU 関数で求めた[参照値と完全に一致](data/validation.txt)した。ここまで確認できたのは、圧縮後の値を読み出す手順だ。

## さらに詳しく

| | 章 | 分かったこと |
|---|---|---|
| 01 | [普通の INT4 とどう違うか](docs/compare.ja.md) | 一つの番号で複数の値を選べる。 |
| 02 | [何と比べて 10.87 倍か](docs/size.ja.md) | 比較の起点は 16 ビット換算の容量。 |
| 03 | [なぜ 4 ビットで足りるか](docs/trellis.ja.md) | [全 3,072 Expert のヒートマップ](docs/trellis.ja.md#expert-map) |
| 04 | [追加学習の痕跡はあるか](docs/training.ja.md) | 低ビット化していない重みも変化。原因は未確定。 |
| 05 | [長い会話をどう記憶するか](docs/cache.ja.md) | Apple 版と NVIDIA 版で保存方法が違う。 |

**技術付録**　[重みの形式](docs/weights.ja.md) · [KV の計算式](docs/kv.ja.md) · [実測データ](data/)

Fermion Research の Neutrino-2 とランタイム 0.3.19 を対象にした独立調査。全モデルの生成精度と GPU 速度は未検証。
