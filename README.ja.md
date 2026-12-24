[**Read in English →**](README.md)　·　[用語集](docs/glossary.ja.md)　·　[再現手順](docs/reproduce.ja.md)

# Neutrino-2 完全解剖

**約 260 億個の重みがなぜ 4.80 GB に収まるのか。**

元の Inkling-2-Mini の 24 層はすべて残っている。削減の大半は [Expert](docs/glossary.ja.md#expert) と呼ばれる部分に集中する。最も小さく保存したところでは、前の 12 ビットを使い回し、**新たに 4 ビット読むだけで重み 4 個**を取り出す。

![Inkling-2-Mini 系の重みファイルの容量](figures/release.png)

[GGUF 版のテキスト用ファイル](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af)と [Neutrino-2 サーバー版](https://huggingface.co/FermionResearch/Neutrino-2)のダウンロード容量。形式や収録範囲は異なる。[図の用語](docs/glossary.ja.md#gguf)

## 疑問から読む

| | 章 | 分かったこと |
|---|---|---|
| 01 | [普通の INT4 とどう違うか](docs/compare.ja.md) | 一つの番号で複数の値を選べる。 |
| 02 | [何と比べて 10.87 倍か](docs/size.ja.md) | 比較の起点は 16 ビット換算の容量。 |
| 03 | [なぜ 4 ビットで足りるか](docs/trellis.ja.md) | 最低レートでは次の候補が 16 通りに絞られる。 |
| 04 | [追加学習の痕跡はあるか](docs/training.ja.md) | 低ビット化していない重みも変化。原因は未確定。 |
| 05 | [長い会話をどう記憶するか](docs/cache.ja.md) | Apple 版と NVIDIA 版で保存方法が違う。 |

**技術付録**　[重みの形式](docs/weights.ja.md) · [KV の計算式](docs/kv.ja.md) · [実測データ](data/)

Fermion Research の Neutrino-2 とランタイム 0.3.19 を独立に調査した。復号は CPU 参照値と照合し、Apple 版のキャッシュは 1 層分を模擬した。全モデルの生成精度と GPU での速度は未検証。
