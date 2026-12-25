[**English**](cache.md)　·　[目次](../README.ja.md)　·　05

# 長い会話をどう記憶するか

**用語**　[KV キャッシュ](glossary.ja.md#kv) · [Attention](glossary.ja.md#attention) · [チャネルとブロック](glossary.ja.md#channel) · [標準偏差](glossary.ja.md#sigma) · [RMS](glossary.ja.md#norm) · [相対 L2](glossary.ja.md#error)

**4.80 GB** は重みの容量だ。会話には別のメモリが要る。[KV キャッシュ](glossary.ja.md#kv)に、過去のトークンを探す目印の Key と、読み出す情報の Value を保存する。

## どれだけメモリが要るか

![128K トークンで NVIDIA BF16 は 4.463 GB、Apple Balanced は 1.010 GB、Compact は 0.853 GB。](../figures/kv-size.png)

<details>
<summary>トークン数と割り当て容量</summary>

| 入力と生成の合計 | Apple Compact | Apple Balanced | NVIDIA BF16 |
|---:|---:|---:|---:|
| 32,768 · 既定 | 0.274 GB | 0.318 GB | 1.242 GB |
| 131,072 · 公称上限 | 0.853 GB | 1.010 GB | 4.463 GB |

</details>

既定は 32K、入力と応答を合わせた公称上限は 128K（131,072 トークン）。図は KV だけの計算値。[Apple 版の圧縮設定](https://huggingface.co/FermionResearch/Neutrino-2)では完成したブロックを圧縮する。NVIDIA 版は [BF16](glossary.ja.md#float) を使う。元の Inkling と同じ 1,048,576 トークンでの Neutrino-2 の動作は未検証だ。

## どこにビットを使うか

| 参照範囲 | 実行回数 | ブロック長 | Compact | Balanced |
|---|---:|---:|---:|---:|
| 直近 1,024 トークン | 40 | 64 | K2/V2 | K3/V2 |
| 最終層以外の全履歴 | 7 | 128 | K3/V2 | K4/V2 |
| 最終層の全履歴 | 1 | 128 | K3/V2 | K4/V3 |

K3/V2 は Key の各成分に 3 ビット、Value に 2 ビットを使う。Key の誤差は**どこを見るか**に、Value の誤差は**何を読み出すか**に影響する。Balanced の最終層で Value に 1 ビット多く使う理由は特定できなかった。

局所層の K2/V2 では補正用データを含めて **1 成分あたり 2.625 ビット**。等間隔の 2 ビット量子化で 128 個ごとに 16 ビットの倍率と開始値を保存する例なら **2.25 ビット**で済む。追加の容量は何に使うのか。

## 補正は何に効くか

8.1、8.2、8.3 が並んでいたら 8.2 は一度だけ保存し、残りの −0.1、0、+0.1 を記録する。さらに[列ごと](glossary.ja.md#channel)に散らばりを調整し、丸めた後にベクトルの長さを補正する。

![BF16 を基準とした Attention 出力の相対誤差](../figures/attention-ja.png)

左は BF16 に対する[出力の相対誤差](glossary.ja.md#error)。短いほどよい。既定は標準偏差 σ で割るが、今回の 3 区間ではいずれも σ の平方根で割った方が誤差が小さかった。

右は既定設定から長さの補正だけを外した比較。K と V の誤差は減ったが、出力の誤差は **5.07% から 7.03%** に増えた。

一つの文書を連続する 3 区間に分け、第 0 層で K と V を同時に圧縮する処理を CPU で模擬した。Fermion-KV 内の補正だけを変えた実験で、等間隔量子化との精度差や長文の正答率は測っていない。[実験条件](kv.ja.md#probe) · [データ](../data/kv.json)

---

[目次](../README.ja.md) · [重みの形式と復号手順 →](weights.ja.md)
