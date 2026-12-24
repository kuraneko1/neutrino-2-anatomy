[**English**](kv.md)　·　[目次](../README.ja.md)　·　B

# Fermion-KV の計算式

**用語**　[カーネルと AIR](glossary.ja.md#kernel) · [チャネルとブロック](glossary.ja.md#channel) · [白色化](glossary.ja.md#whiten) · [標準偏差 σ](glossary.ja.md#sigma) · [RMS](glossary.ja.md#norm) · [Hadamard](glossary.ja.md#rotation) · [ソフトマックス](glossary.ja.md#softmax) · [QJL](glossary.ja.md#qjl) · [Lloyd–Max 法](glossary.ja.md#lloyd) · [L2](glossary.ja.md#error)

概要は [KV の章](cache.ja.md)を参照。ここでは 0.3.19 の Metal 計算をたどる。命令番号は LLVM 22 での表示に基づく。

## 他の KV 圧縮との違い

| 方式 | Fermion-KV との違い |
|---|---|
| [SealKV](https://arxiv.org/html/2612.02036v1) | ブロック平均を別に保存する点は共通。SealKV はトレリスを使う。Fermion は回転前に列ごとの幅もそろえ、各値を個別に丸める。 |
| [KVarN](https://arxiv.org/html/2606.03458v1) | KVarN は回転後に正規化を反復。Fermion は回転前に列と行を 1 回ずつ処理する。 |
| [NSNQuant](https://arxiv.org/html/2505.18231v1) | NSNQuant は平均減算の前後で行を正規化。Fermion は列の平均と散らばりから始める。 |
| [TurboQuant](https://arxiv.org/html/2504.19874v1) | 回転と不均一な丸めは共通。Fermion の通常設定は QJL を使わず長さを補正する。 |
| [OSCAR](https://arxiv.org/html/2605.17757v1) | OSCAR は回転を事前調整する。Fermion は推論中の各ブロックから倍率を求める。 |

## 第 0 層の実験

[CPU 実験](../tools/kv/probe.py)ではモデルカードの先頭 3,072 トークンを独立した 3 区間に分割。各区間で 64 トークン × 15 ブロックを圧縮し、末尾 64 は BF16 で保持した。末尾が埋まる直前までの位置 960〜1022 を評価した。全条件で K2/V2、行 RMS、符号付き回転を使った。

| 条件 | K の相対 L2 差 | V の相対 L2 差 | Attention 出力の相対 L2 差 |
|---|---:|---:|---:|
| 平均・列スケールなし | 34.26% | 30.57% | 8.90% |
| 平均のみ | 29.64% | 19.53% | 5.45% |
| 平均と √σ | 28.24% | 16.79% | 4.44% |
| 平均と σ（既定） | 29.90% | 20.35% | 5.07% |
| 既定からノルム補正だけ除外 | 29.52% | 20.10% | 7.03% |

[3 区間](../data/kv.json)を連結して相対 L2 差を計算。K/V 自体は BF16 へ戻す前に比較した。Attention は相対位置バイアスを含め、出力投影の前で測った。すべて同じ実装内の条件比較である。

<details>
<summary>バッファと設定の根拠</summary>

- `python3 tools/kv/metal.py /path/to/fermion_n2.metallib fv51_kv_seal_blk` はローカルの Metal ライブラリを読み、指定したカーネルの Apple AIR を llvmlite でテキストに展開する。比較対象は `fv51_attn_splitk_k3v2` と `fv51_attn_splitk_k4v2`。以下の SSA 番号は LLVM 22 での表示に依存する。
- arm64 ホストの初期化 0x3514–0x3560 が FV51_KV_ALPHA を解釈する。未設定なら use_sqrt_whiten=0、文字列 0.5 または sqrt で 1。0x2a13c–0x2a170 で PassCache とこのフラグを KvSealCfg に移す。0xbb44–0xc1f8 が Attention 種別とモードごとの初期値を決める。定数 0x68688 は use_qjl=0, norm_match=1。隠しモード k2qjl は別設定。
- 0xbb50 付近では局所層と大域層で分岐する。局所は先頭保持 0、ブロック長 64、圧縮ブロック用リング 18 個。大域は先頭 4、ブロック長 128。どちらも FP16 の直近バッファの容量は 256。常に直近 256 トークンを高精度で参照するという意味ではない。
- Compact では局所 K2/V2、大域 K3/V2。Balanced では局所 K3/V2、大域 K4/V2、物理層 23 だけ K4/V3。1 ヘッド 1 ブロックにつき K/V の平均とスケールを 4×128×2 = 1,024 バイト、各トークンの係数を 2×2 = 4 バイト、別途コードを保持。全 8 KV ヘッド、40 局所パス、8 大域パスについてホストの割当式を足すと、131,072 トークンで 853,180,416 / 1,010,073,600 バイト。[公表値](https://huggingface.co/FermionResearch/Neutrino-2)と丸め後に一致。

1 パスのバイト数は以下の式で求める。P は先頭保持数、B はブロック長、N は確保ブロック数。大域の場合 N はコンテキスト長を 128 で割って切り上げる。

```text
(256 + P) × 4,096 + N × [8,192 + B × (32 + 128 × (key_bits + value_bits))]
```

</details>

## 書き込み

各パス、KV ヘッド、時間ブロックについて、K と V を独立に処理する。各入力 X は B 行 128 列。以下で h は FP16 への丸め、積と除算は要素ごと。CPU 検証では和を高精度で計算する。

1. seal の %107–%167 で列ごとの μ = h(mean_t X)、σ = max(√(max(mean_t X² − μ²,0) + 10⁻⁸),10⁻⁴)。分散計算には既に丸めた μ を使う。s = max(h(σ^α),10⁻⁴)。α は既定 1、任意設定で 0.5。%175–%187 で μK, sK, μV, sV を保存。共分散行列の非対角要素は使わない。
2. %312–%325、%438–%451 で z = (x−μ)/s、a = h(√(mean_j z² + 10⁻¹²))。トークン別の RMS で正規化する。ここでは各行の平均を再度引かない。
3. %189–%219、%324–%360、%450–%484 で符号列と正規直交 Hadamard を組み合わせた R を作り、Rz/max(a,10⁻⁶) を固定の非均一スカラー量子化器に渡す。同じパスと KV ヘッドでは各ブロックで同じ R。K と V の符号列も同じ。各座標を 4、8、16 水準のいずれかに丸めた復号値を c とする。これらの値は標準ガウスの Lloyd-Max 解と完全には一致しない。生成法までは特定できない。
4. %425–%434 と %487–%500 で通常は a' = h(a / RMS(c)) を保存。量子化後のベクトル長を標準化座標で合わせる。元の座標でのノルム保証とは異なる。

[復元コード](../tools/kv/whiten.py)の計算式は次のようになる。

$$
\hat x = \mu + s \odot R^{\mathsf T}(a' c).
$$

対角スケールは次元ごとに違うので、一般には R と順序交換できない。

## Attention での読み出し

K3/V2 の split-k 内部関数の %521–%541、%573、%607、%963 などでは、各ブロックの Query を R(sK ⊙ q) に変換し、qᵀμK を 1 回計算する。各トークンの内積を以下のように計算する。

$$
q^{\mathsf T}\hat k_t = q^{\mathsf T}\mu_K + a'_{K,t}\, [R(s_K\odot q)]^{\mathsf T}c_{K,t}.
$$

通常の 1/√128 倍や相対位置バイアスはこの外側。ブロックごとに平均が違うので定数項を無視すると、ブロック間の softmax の比率が崩れる。

V 側の %1020–%1055 付近ではブロックの重み和 m = Σp と、圧縮座標での和 u = Σ(p a'V cV) を取る。ブロック出力 m μV + sV ⊙ Rᵀu をオンライン softmax の部分和に合流させる。ここで p は同一基準での重み。K/V を履歴全体にわたって復元する必要がない。ブロックごとに s が違うため、Query の変換と V の逆変換はブロックごとに必要になる。

---

[目次](../README.ja.md)　·　[用語集](glossary.ja.md)
