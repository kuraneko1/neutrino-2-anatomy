[**English**](size.md)　·　[目次](../README.ja.md)　·　02

# 何と比べて 10.87 倍か

**用語**　[Expert](glossary.ja.md#expert) · [層とパス](glossary.ja.md#loop) · [トークンとコンテキスト](glossary.ja.md#token) · [KV キャッシュ](glossary.ja.md#kv) · [BF16 と FP16](glossary.ja.md#float) · [平均ビット数](glossary.ja.md#bpw)

**24 層は残っている。** 各層に [128 個の Expert](glossary.ja.md#expert) があり、[1 トークン](glossary.ja.md#token)につき 8 個を使う。選ぶ数を減らすと計算量は減るが、保存時は 128 個すべての重みが要る。

```text
第 0〜5 層    第 6〜17 層    第 18〜23 層
   6 × 1   +   12 × 3   +    6 × 1   =   48 回
```

中央の 12 層は 3 回とも同じ重みを使う。[会話の履歴](cache.ja.md)はパスごとに別に持つ。これは [Inkling-2-Mini の元の設計](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/config.json)にある。24 層分の重みで 48 回の処理ができる。

## Expert が効く理由

収録された重みの **93.84%** が Expert に集まる。ここを 16 ビットで保存すると 48.92 GB、実ファイルでは 4.12 GB。これだけで**全削減量の 94.65%** を説明できる。

![層ごとの重み 1 個あたりのビット数](../figures/rates.png)

横軸は層番号、縦軸はスケールを除いた重み 1 個分のビット数。3 回使う層（紫）は平均 **1.444** ビット、他の層は **1.232** ビットだった。どこに多く割り当てたかは分かる。決め方までは分からない。

## 何と比べて小さいのか

| 比較の起点 | 容量 | Neutrino-2 に対する倍率 |
|---|---:|---:|
| 同じテキスト重みを 16 ビットで保存 | 52.13 GB | 10.87 倍 |
| [元モデルの本体ファイル](../data/inkling.json) | 19.53 GB | 4.07 倍 |

元の配布ファイルも Expert の大部分を 4 ビットで保存している。元の **263.89 億個**から画像用の重みと語彙表の余白を除くと、今回数えた **260.66 億個**と一致する。[計算の内訳](weights.ja.md#scope)

---

[目次](../README.ja.md) · [なぜ 4 ビットで足りるか →](trellis.ja.md)
