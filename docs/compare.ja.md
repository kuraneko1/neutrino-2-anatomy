[**English**](compare.md)　·　[目次](../README.ja.md)　·　01

# 4 ビットで何を表せるか

**用語**　[重み](glossary.ja.md#weight) · [量子化](glossary.ja.md#quant) · [平均ビット数](glossary.ja.md#bpw) · [INT4 と NF4](glossary.ja.md#formats) · [スカラー量子化](glossary.ja.md#scalar) · [ベクトル量子化](glossary.ja.md#vector) · [スケール](glossary.ja.md#scale) · [GGUF](glossary.ja.md#gguf) · [GPTQ / QTIP](glossary.ja.md#method) · [Expert](glossary.ja.md#expert)

**重み 4 個**を保存してみる。普通の INT4 は 1 個に 4 ビット、合計 16 ビットを使う。Neutrino-2 は最小なら 4 個まとめて追加 4 ビットで済む。前の組に応じて、次に選べる組を絞るからだ。

| 方式 | 番号で選ぶもの | 4 個分のビット数¹ |
|---|---|---:|
| BF16 | 1 個ずつ浮動小数点で保存 | 64 |
| 等間隔 INT4 | 1 個ずつ等間隔の 16 候補 | 16 |
| [NF4](https://arxiv.org/abs/2305.14314) | 1 個ずつ間隔が異なる 16 候補 | 16 |
| 等間隔 INT2 | 1 個ずつ 4 候補 | 8 |
| [QuIP# E8P](https://proceedings.mlr.press/v235/tseng24a.html) | 8 個の組を 16 ビットで選択 | 8 |
| 符号だけの 1 ビット | 1 個ずつ正か負か | 4 |
| [QTIP HYB](https://github.com/Cornell-RelaxML/qtip) | 前のビットを再利用して 2 個ずつ選択 | 8 / 12 / 16 |
| **Neutrino-2 の Expert** | 前のビットを再利用して 4 個ずつ選択 | **4 / 5 / 6 / 7 / 8** |

¹ 符号だけを重み 4 個分に換算。倍率、表、余白は除外した。QTIP は公開カーネルの例。[GPTQ](https://arxiv.org/abs/2210.17323) は丸め誤差を考慮して番号を決める手法で、INT4 などと組み合わせて使える。

## 同じ 4 ビットでも候補が違う

符号だけなら、共通の大きさに正負を付けた 16 通り。Neutrino-2 の最低レートも**次の候補は 16 通り**だが、組の中で 4 個の値がそれぞれ違う大きさを持てる。候補となる 16 行は、直前のビットで変わる。

## 同じ重みを保存したら何 GB か

Expert の重み 24,461,180,928 個だけで比較する。固定ビットの方式は 128 個に 1 個の 16 ビット倍率を持つと仮定した。重み 1 個あたり **0.125 ビット**の追加になる。Neutrino-2 は実際の倍率とレート配列を含めた。

| Expert の保存方式 | GB | 根拠 |
|---|---:|---|
| INT4 | 12.61 | 試算 |
| INT3 | 9.56 | 試算 |
| INT2 | 6.50 | 試算 |
| **Neutrino-2** | **4.12** | 実ファイル |
| 符号だけの 1 ビット | 3.44 | 試算 |

容量だけなら 1 ビットの方が小さい。精度と速度の優劣には別の実験が要る。共有の 4 KiB の表と Expert 以外は除外した。[バイト数](../data/baselines.json) · [計算式](../tools/baselines.py)

## 実際の配布ファイル

[ggml-org](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af) の BF16 は 52.23 GB、Q8_0 は 27.82 GB。NVFP4 と IQ4_NL はいずれも 17.63 GB で、第 0〜19 層の Expert を 4 ビット化し、他の大きな行列は高い精度で保持する。画像用のファイルは別配布。Neutrino-2 の 4.80 GB 版は専用エンジンを使う。収録範囲と各部の精度が異なる点に注意したい。

---

[目次](../README.ja.md)　·　[どこを小さくしたのか →](size.ja.md)
