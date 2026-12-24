[**Read in English →**](README.md)　·　[用語集](docs/glossary.ja.md)　·　[再現手順](docs/reproduce.ja.md)

# Neutrino-2 完全解剖

**約 260 億個の重みがなぜ 4.80 GB に収まるのか。**

[元の Inkling-2-Mini](data/inkling.json) は **19.53 GB**、[Neutrino-2 サーバー版](https://huggingface.co/FermionResearch/Neutrino-2) は **4.80 GB**。配布容量の比は **4.07 倍**。公称 **10.87 倍** は[同じテキスト用の重みを 16 ビットで保存した場合](docs/size.ja.md)との比較だ。

元の 24 層はすべて残っている。容量削減の主役は [Expert](docs/glossary.ja.md#expert)。重みを 4 個ずつまとめ、隣の組と一部のビットを共有する。

![Inkling-2-Mini 系の重みファイルの容量](figures/release.png)

[図の GGUF 版](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af)は画像用の重みが別配布。元の 19.53 GB には含まれる。[図の用語](docs/glossary.ja.md#gguf) · [16 ビット版の容量が違う理由](docs/weights.ja.md#scope)

## 疑問から読む

| | 章 | 分かったこと |
|---|---|---|
| 01 | [普通の INT4 とどう違うか](docs/compare.ja.md) | 一つの番号で複数の値を選べる。 |
| 02 | [何と比べて 10.87 倍か](docs/size.ja.md) | 比較の起点は 16 ビット換算の容量。 |
| 03 | [なぜ 4 ビットで足りるか](docs/trellis.ja.md) | [全 3,072 Expert のヒートマップ](docs/trellis.ja.md#expert-map) |
| 04 | [追加学習の痕跡はあるか](docs/training.ja.md) | 低ビット化していない重みも変化。原因は未確定。 |
| 05 | [長い会話をどう記憶するか](docs/cache.ja.md) | Apple 版と NVIDIA 版で保存方法が違う。 |

**技術付録**　[重みの形式](docs/weights.ja.md) · [KV の計算式](docs/kv.ja.md) · [実測データ](data/)

Fermion Research の Neutrino-2 とランタイム 0.3.19 を独立に調査した。復号は CPU 参照値と照合し、Apple 版のキャッシュは 1 層分を模擬した。全モデルの生成精度と GPU での速度は未検証。
