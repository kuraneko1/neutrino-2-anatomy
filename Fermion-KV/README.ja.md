[**Read in English →**](README.md) · [トップ](../README.ja.md) · [解析レポート](../report/README.ja.md)

# Fermion-KV

Fermion Research の Neutrino-2 で使われる KV 圧縮方式を他のモデルへ移植した **非公式の実験実装** です。重みの再量子化や追加学習は不要です。

[llama.cpp](#llama) · [PyTorch](#python) · [仕組み](#method) · [実測](#results) · [なぜ Q4_0 は壊れるか](#why-q4)

<a name="llama"></a>
## llama.cpp で使う

[CUDA パッチ](llama.cpp.patch) は1ファイルにまとまっています。対象は [llama.cpp b12568](https://github.com/ggml-org/llama.cpp/tree/b12568)。例は Linux と RTX 4070（`sm_89`）向けです。GPU に合わせて `89` を変更し、`MODEL` に手持ちの GGUF を指定します。

```bash
git clone --depth 1 --branch b12568 https://github.com/ggml-org/llama.cpp.git scratch/llama.cpp
git -C scratch/llama.cpp apply - < Fermion-KV/llama.cpp.patch
cmake -S scratch/llama.cpp -B scratch/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_UI=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build scratch/build --target llama-server -j 4
export MODEL=/path/to/model.gguf
FERMION_KV=42 scratch/build/bin/llama-server -m "$MODEL" \
  -ngl 99 -fa on -np 1 -c 40960 -b 256 -ub 128 \
  --no-context-shift --host 127.0.0.1 --port 8080
```

`FERMION_KV=42` は **Key 4ビット・Value 2ビット**（長い思考や長文脈での推奨設定）。各桁は 2、3、4 から選べます。無効化するときは `FERMION_KV=off`。標準の `-ctk` と `-ctv` は既定の FP16 のままにします。

**主な環境変数**

| 環境変数 | 既定 | 内容 |
|---|---|---|
| `FERMION_KV` | `off` | `42`（K4/V2）・`32`（K3/V2）など2桁で指定 |
| `FERMION_KV_FUSED` | `1` | 圧縮状態から直接計算する融合 Split-K decode Attention（`0` で FP16 展開フォールバック） |
| `FERMION_KV_HOLD` | `64` | ブロック封印を遅らせる末尾保護トークン数（8〜128。ドラフタの巻き戻し耐性） |
| `FERMION_KV_DRAFT` | `off` | 投機的デコードのドラフトモデルへの適用（`off` / `auto` / `target` / `32` 等） |
| `FERMION_KV_ALPHA` | `1.0` | 標準化の指数（`0.5` または `sqrt` で `√σ` 白色化） |

### 対応モデルと注意点

モデル名の固定リストではなく、レイヤー構造と条件から自動で適用判定します。

- **対象となる主なモデル**　Llama 3 系・Qwen 2 / 2.5 / 3（MoE 含む）・Mistral・Phi などの標準的な因果 Attention モデル。Gemma 2 / 3（ISWA）や Qwen 3.5 などのハイブリッドモデルでは、フル Attention 層にのみ自動適用され、SWA 層・再帰（SSM）層は標準キャッシュのまま維持されます。
- **必須条件**　NVIDIA GPU（全層 CUDA 配置 `-ngl 99` 等・`-fa on`・`-ctk`/`-ctv` は既定の FP16）、K/V 同次元（ヘッド次元 64・128・256）、KV ヘッド最大 256、ストリームあたりコンテキスト長が 128 の倍数かつ最大 1,048,576。
- **対応する主な機能**　プロンプトキャッシュ（`--cache-prompt`）、RAM キャッシュ（`--cache-ram`）、チェックポイント（`--ctx-checkpoints`）、並列会話（`-np > 1`、非統一ストリーム）、線形ドラフタ（`ngram-*`・`draft-simple` 等）。
- **非対応・対象外**
  - **実行環境**　CPU のみ・Apple Silicon（Metal）・AMD（ROCm）は llama.cpp パッチ非対応（PyTorch 版は別）。
  - **モデル構造**　MLA 系（DeepSeek-V2 / V3 / R1 等）、KV 層再利用（KV reuse / YOCO 系）、明示的 `kq_b`（ALiBi 等）、K/V 異次元、一部スパース／直接注入系（MiniMax-M3・Qwen4Exp・DFlash・連鎖 MTP）。
  - **推論機能**　コンテキストシフト（`--no-context-shift` 必須）、ツリー型ドラフタ。
- **検証範囲の注意**　思考オンおよび 32K 長文脈 PPL の詳細計測は **`Qwen3-0.6B Q8_0` のみ** で行っています。他のモデル系列や大サイズモデルでは劣化幅が異なる可能性があるため、未検証モデルではまず `FERMION_KV=42`（K4/V2）から試すことを推奨します。

<a name="python"></a>
## PyTorch で試す

モデルをダウンロードせずに動かせます。

```bash
python3 -m pip install ./Fermion-KV
python3 -m fermion_kv.demo
```

<details>
<summary>自分のモデルに組み込む</summary>

層ごとにキャッシュを1つ作り、位置情報を反映した後の K と V を渡します。軸はバッチ、KV ヘッド、トークン、ヘッド次元の順です。

```python
import torch
from fermion_kv import PackedLayer

layer = PackedLayer(layer=0, key_bits=4, value_bits=2)
k, v = torch.randn(2, 1, 8, 512, 128, dtype=torch.float16)
with torch.inference_mode():
    layer.update(k, v)
    keys, values = layer.update(k[:, :, :1], v[:, :, :1])
print(keys.shape, layer.nbytes)
```

Transformers 5.27.1 では `python3 -m pip install './Fermion-KV[hf]'` で導入できます。

```python
import torch
from fermion_kv.hf import make_cache

cache = make_cache(model.config, key_bits=4, value_bits=2)
with torch.inference_mode():
    result = model(input_ids=input_ids, cache=cache, use_cache=True)
    token = result.logits[:, -1:].argmax(-1)
    result = model(input_ids=token, cache=cache, use_cache=True)
```

固定バッチの逐次推論向けです。ビームの並べ替え、学習、オフロードには未対応。Python 版 `PackedLayer` の既定は `hold=8` です（CUDA 版の既定 `FERMION_KV_HOLD=64` とは異なります）。`nbytes` は保持するテンソルの容量です。

</details>

<a name="method"></a>
## 圧縮の仕組み

1. 先頭4トークンと末尾の保護領域を高精度（FP16）で保存する。128トークンのブロックが完成し、さらに `hold` トークン進んだら圧縮する。
2. ブロック内の各成分について平均を引き、標準偏差で割る（白色化）。一部の成分だけが極端に大きくても、全成分の大きさを揃えてから丸められる。
3. トークンごとに長さを揃え、層とヘッドから決定論的に作られる符号付き Hadamard 回転で値を分散する。
4. 等間隔ではない 4・8・16 個の候補に丸めてビット列に詰め、復元用のゲイン係数をトークンごとに保存する。
5. decode 時は融合 Split-K カーネルで圧縮状態のまま Attention を計算する（prefill 時は一時バッファへ展開して標準 Flash Attention を利用）。

圧縮済み1成分あたりの補助データは `32 / ブロック長 + 16 / ヘッド次元` ビット。ブロック長128・ヘッド次元128の K4/V2 なら **4.375 / 2.375 ビット**、K3/V2 なら **3.375 / 2.375 ビット**。なお、下の数式リンクは本家 Metal の1パス分散の解析記録であり、本移植版（CUDA / PyTorch）では大オフセット時の桁落ちを防ぐため中心化2パス分散を採用しています。

[PyTorch コード](fermion_kv/codec.py) · [CUDA パッチ](llama.cpp.patch) · [本家 Metal の計算式](../report/docs/kv.ja.md)

<a name="results"></a>
<a name="thinking"></a>
## Qwen3-0.6B の実測（RTX 4070・思考オン）

重みは [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) に固定し、KV キャッシュ形式だけを変えて同じ RTX 4070 上で測定しました（思考オン8設定はすべてフル GPU）。標準形式（`FP16`・`Q8_0`・`ValueだけQ4_0`・`Q5_0`・`Q4_1`・`Q4_0`）はパッチなしの標準 llama.cpp b12568 です。

### 1. 思考オンの数学と Python（出力上限 32,768 トークン）

![思考オン比較](results/thinking-ja.png)

| KV 形式 | 常駐KV（40,960枠） | 数学（MATH-500） | 数学未完了 | Python（HumanEval） | Python未完了 | EvalPlus |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 4,480.00 MiB | 19/20 (95.0%) | 0 | 10/19 (52.6%) | 1 | 9/19 |
| Q8_0 | 2,380.00 MiB | 16/20 (80.0%) | 0 | 14/20 (70.0%) | 0 | 12/20 |
| ValueだけQ4_0（K=FP16） | 2,870.00 MiB | 19/20 (95.0%) | 0 | 11/20 (55.0%) | 0 | 9/20 |
| Q5_0（標準5bit） | 1,540.00 MiB | 19/20 (95.0%) | 0 | 11/19 (57.9%) | 1 | 10/19 |
| Q4_1（標準4bit・両端） | 1,400.00 MiB | 14/19 (73.7%) | 1 | 7/18 (38.9%) | 2 | 6/18 |
| Q4_0（標準4bit） | 1,260.00 MiB | 2/9 (22.2%) | 11 | 2/7 (28.6%) | 13 | 2/7 |
| **K4/V2（Fermion-KV）** | **961.19 MiB** | **19/20 (95.0%)** | **0** | **13/20 (65.0%)** | **0** | **11/20** |
| **K3/V2（Fermion-KV）** | **821.19 MiB** | **18/20 (90.0%)** | **0** | **12/20 (60.0%)** | **0** | **10/20** |

- 正答率の分母は回答が完了した問題数。未完了（32,768 上限到達・空応答・役割名のみ）は誤答に含めていません。各問1回の試行なので、1〜2問の差はサンプリングノイズの範囲です。
- **標準 KV で安定して動く最小ラインは `Q5_0`（1,540 MiB）** です。`Q4_1`（1,400 MiB）は未完了こそ少ないものの正答率が明確に落ち、`Q4_0`（1,260 MiB）は過半数が思考ループで上限に達します。
- **`K4/V2`（961 MiB）は `Q5_0` より 38% 省メモリ・FP16 比 −78.5% で、未完了ゼロ・数学 19/20・Python 13/20** を維持しました。

[全320件の採点結果（CSV）](results/thinking.csv)

### 2. 長文脈 PPL（WikiText-2・RTX 4070）

| KV 形式 | PPL（32K窓・後半16K〜32K位置） | FP16 比 | PPL（4K窓・全73区間） | FP16 比 |
|---|---:|---:|---:|---:|
| FP16 | 18.0478 | — | 17.5432 | — |
| Q8_0 | 18.0536 | +0.03% | 17.5461 | +0.02% |
| ValueだけQ4_0（K=FP16） | 18.0554 | +0.04% | 17.5785 | +0.20% |
| **K4/V2（Fermion-KV）** | **18.1644** | **+0.65%** | **17.6913** | **+0.84%** |
| Q5_0（標準5bit） | 18.4771 | +2.38% | 18.0241 | +2.74% |
| K3/V2（Fermion-KV） | 18.8566 | +4.48% | 17.8018 | +1.47% |
| Q4_1（標準4bit・両端） | 33.8557 | +87.59% | 31.4668 | +79.37% |
| Q4_0（標準4bit） | 104.2047 | +477.38% | 86.7996 | +394.78% |

- **32K 窓（`-c 32768`）**：各窓の後半、0始まり位置 16,385〜32,767（9窓・147,447トークン）を採点。すべての予測が少なくとも 16K トークンの先行文脈を参照します。
- **`K4/V2` は 32K 窓でも `Q5_0` より約 37% 省メモリ（40,960枠では 38% 省メモリ）で、PPL 悪化が `Q5_0` の約 1/4（+0.65% vs +2.38%）** に収まっています。一方、`K3/V2` は 4K 窓（+1.47%）から 32K 窓（+4.48%）で劣化が広がるため、長文脈・長い思考には `K4/V2` が安全です。

<a name="why-q4"></a>
### 3. なぜ標準 `Q4_0` だけここまで壊れるのか（原因の事実確認）

`Q4_0` の崩壊はバグ（CUDA / Flash Attention）ではなく、**Qwen3-0.6B の浅い層（特に第0層）の Key の分布**と **`Q4_0` の丸め方式**が噛み合った結果です（CPU 実行や `K=Q4_0 / V=FP16` での `-fa off` でも同じ崩壊が再現します）。

1. **崩壊の大部分は Key 側（Value 単独の影響はごく軽微）**
   - `ValueだけQ4_0` は 32K 窓 PPL **+0.04%**、4K 窓 **+0.20%**、思考オン数学 **19/20** と影響はごく小さい一方、Key だけ `Q4_0` にすると 4K 窓で `82.40` まで崩れます。
   - 実際のテンソルを測ると、Value は128成分中の最大/中央値 RMS が **2.5〜3.7倍** なのに対し、第0層の Key は 8ヘッド平均で **157倍**（最大ヘッド H2 では中央値 `1.3` に対して `291`＝約 **224倍**）の突出成分があり、しかもエネルギーの **90〜97% が全トークン共通の定数オフセット** です。
2. **全28層のうち「第0層の Key たった1層」が主犯**
   - 標準 `Q4_0` はチャンネルごとの平均引きや標準化をしないため、巨大成分に合わせて目盛りが広がり、第0層では **37% のチャンネルで「量子化ノイズ > 元の信号」** になります。
   - さらに `Q4_0` の16段階は `-8 〜 +7` と左右で1段非対称なため、Hadamard 回転後に左右対称（±両端）に並ぶブロックで `+7` 側が毎トークン頭打ち（クリッピング）されます。

以下は、llama.cpp b12568 に診断用の一時変更（層別の K キャッシュ型切替、および `Q4_0` 量子化スケール `d = amax / 7` への変更）を加えて RTX 4070 で確認した因果テストです（WikiText-2 4K窓・全73区間・Value は FP16 固定）。

| Key の設定（Value はすべて FP16） | PPL（全73区間） | FP16 比 | 意味 |
|---|---:|---:|---|
| 全28層 FP16（基準） | 17.5432 | — | 基準 |
| 全28層 Key = `Q4_0`（標準） | 82.3969 | +369.7% | 崩壊 |
| 全28層 Key = `Q4_0`・回転 OFF | 152.8622 | +771.3% | 標準回転なしではさらに悪化 |
| **第0層だけ FP16**（残り27層は `Q4_0`） | **18.9367** | **+7.9%** | **たった1層戻すだけでほぼ回復** |
| 第0〜5層だけ FP16（残り22層は `Q4_0`） | 18.4146 | +5.0% | 浅い6層で崩壊の大半を説明 |
| **第0層だけ `Q4_0`**（残り27層は FP16） | **67.0665** | **+282.3%** | **たった1層だけで大崩壊** |
| 第0〜5層だけ `Q4_0`（残り22層は FP16） | 83.0280 | +373.3% | 全層 `Q4_0` と同じ水準 |
| 全28層 `Q4_0`・片側頭打ち除去（`d = amax / 7`） | 54.7466 | +212.1% | 刻み幅が14%粗くなるのに大幅軽減 |

**Fermion-KV が Key 3〜4bit でも壊れない理由**：量子化する前に各チャンネルの平均を引き、標準偏差で割って全128成分を同じ大きさに揃えてから回転・非均一量子化するため、157倍の巨大成分が普通の成分を踏み潰しません（第0層の各チャンネルのノイズ÷信号の中央値は、標準 `Q4_0` の `0.88` に対し Fermion-KV `K3` は全28層で `0.18` に均一）。

<details>
<summary>測定条件と採点方法</summary>

- **環境**：RTX 4070（12 GB・`sm_89`）、CUDA 12.9、重みは [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a)。思考オン8設定はすべてフル GPU（`-ngl 99`・`-fa on`）で実行。標準 `Q4_0` はパッチなし b12568 の専用 Flash Attention カーネル（`GGML_CUDA_FA_QUANTS=q4_0-q4_0;f16-f16`、フォールバック警告なし）を使用。
- **思考オン設定とパッチ版**：`-c 40960`、最大出力 `32,768` トークン（思考込み）、`--reasoning on --reasoning-format deepseek`、温度 0.6、top-p 0.95、top-k 20、min-p 0、シード 4070〜4109（全設定共通・プロンプトキャッシュなし）。表の `K4/V2`（961.19 MiB）・`K3/V2`（821.19 MiB）および PPL 表の Fermion-KV 行は commit `b13d068` 相当のパッチ（FP16 展開・1パス分散・`hold=8`）で測定しています。現行パッチは融合 decode・中心化2パス分散・既定 `FERMION_KV_HOLD=64`（40,960枠で常駐容量が約 12.3 MiB 増加、`FERMION_KV_HOLD=8` で同容量）へ更新されており、冒頭8区間での融合 vs 展開 PPL は小数第4位まで一致を確認済みです。
- **[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)**：整数解の問題を難度ごとに4問ずつ計20問。ネスト波括弧に対応した抽出で最後の `\boxed{...}` 内（なければ最後の数値）を厳密照合。
- **[HumanEval](https://github.com/openai/human-eval)**：20問。Markdown の囲みだけを除き、隔離環境で標準テストおよび [EvalPlus](https://github.com/evalplus/evalplus) 追加テストを実行。
- **PPL**：[WikiText-2 raw](https://huggingface.co/datasets/ggml-org/ci/blob/main/wikitext-2-raw-v1.zip) を使用。32K 窓は `-c 32768`（9窓・0始まり位置 16,385〜32,767・147,447トークン）、4K 窓は `-c 4096`（73区間・後半 2K〜4K 位置・149,431トークン）。32K 窓のうち当時空き VRAM 2.4 GiB を超えた `FP16`・`Q8_0`・`ValueだけQ4_0` は `-nkvo`（重み GPU・KV ホスト配置、冒頭2区間比較でフル GPU と小数第4位まで一致を確認済み）で測定。

</details>

<details>
<summary>テストを実行する</summary>

```bash
python3 -m pip install numpy ./Fermion-KV
python3 -m unittest discover -s Fermion-KV/tests -v
python3 Fermion-KV/tests/test_cuda.py
# パッチ適用サーバー起動中のスモーク確認:
python3 Fermion-KV/tests/smoke.py --port 8080
```

`test_cuda.py` は3組の（ヘッド次元, `hold`）= `(64,8)/(128,64)/(256,128)` × 3ビット幅（2/3/4）× 2 `alpha`（1.0/0.5）の18ケースに加え、非対称 `K4/V2`・`K3/V2` の GQA 融合 Attention および長巻き戻し（`800 → 150 → 196`）での二重量子化防止回帰テストを実行します。

</details>

[MIT ライセンス](LICENSE) の適用範囲はこのディレクトリの実装です。モデルや公式バイナリは含みません。
