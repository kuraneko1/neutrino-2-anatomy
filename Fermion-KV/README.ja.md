[**Read in English →**](README.md) · [トップ](../README.ja.md) · [解析レポート](../report/README.ja.md)

# Fermion-KV

Fermion Research の Neutrino-2 で使われる KV 圧縮方式を他のモデルへ移植した **非公式の実験実装** です。重みの再量子化や追加学習は不要です。

[llama.cpp](#llama) · [PyTorch](#python) · [仕組み](#method) · [実測](#results)

<a name="llama"></a>
## llama.cpp で使う

[CUDA パッチ](llama.cpp.patch) はヘッダーを含む1ファイルです。リポジトリのルートで実行してください。対象は [llama.cpp b12568](https://github.com/ggml-org/llama.cpp/tree/b12568)。例は Linux と RTX 4070 向けです。GPU に合わせて `89` を変更し、`MODEL` に手持ちの GGUF を指定します。

```bash
git clone --depth 1 --branch b12568 https://github.com/ggml-org/llama.cpp.git scratch/llama.cpp
git -C scratch/llama.cpp apply - < Fermion-KV/llama.cpp.patch
cmake -S scratch/llama.cpp -B scratch/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_UI=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build scratch/build --target llama-server -j 4
export MODEL=/path/to/model.gguf
FERMION_KV=32 scratch/build/bin/llama-server -m "$MODEL" \
  -ngl 99 -fa on -np 1 -c 4096 -b 256 -ub 128 \
  --no-context-shift --no-cache-prompt --cache-ram 0 --ctx-checkpoints 0 \
  --host 127.0.0.1 --port 8080 --reasoning off
```

`FERMION_KV=32` は **Key 3ビット・Value 2ビット**。各桁は2、3、4から選べます。無効化するときは `FERMION_KV=off`。標準の `-ctk` と `-ctv` は既定の FP16 のままにします。

**対応範囲**　Llama・Qwen2・Qwen3 の全履歴を参照するテキストモデル。CUDA、全層 GPU 配置、Flash Attention、1会話、ヘッド次元64・128・256、KV ヘッド最大256個。プロンプト再利用、コンテキストシフト、投機的デコード、並列会話、スライディングウィンドウは無効にしてください。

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

layer = PackedLayer(layer=0, key_bits=3, value_bits=2)
k, v = torch.randn(2, 1, 8, 512, 128, dtype=torch.float16)
with torch.inference_mode():
    layer.update(k, v)
    keys, values = layer.update(k[:, :, :1], v[:, :, :1])
print(keys.shape, layer.nbytes)
```

Transformers 5.27.1 では `python3 -m pip install './Fermion-KV[hf]'` で導入できます。全履歴を参照する Llama のモデルと入力を用意した例です。

```python
import torch
from fermion_kv.hf import make_cache

cache = make_cache(model.config, key_bits=3, value_bits=2)
with torch.inference_mode():
    result = model(input_ids=input_ids, cache=cache, use_cache=True)
    token = result.logits[:, -1:].argmax(-1)
    result = model(input_ids=token, cache=cache, use_cache=True)
```

固定バッチの逐次推論向けです。ビームの並べ替え、学習、オフロードには未対応。入力は FP16 の範囲内の有限値を使用してください。`nbytes` は保持するテンソルの容量です。層ごとに復元したテンソルは計算後に解放してください。

</details>

<a name="method"></a>
## 圧縮の仕組み

1. 先頭4トークンと未完成の末尾を高精度で保存する。128トークンのブロックが完成し、さらに8トークン進んだら圧縮する。
2. 各成分の平均を引き、標準偏差で割る。例えば `8.1, 8.2, 8.3` なら平均の `8.2` は一度だけ保存し、細かな差にビットを使える。
3. トークンごとに大きさをそろえ、符号付き Hadamard 回転で一部に集中した値を分散する。符号は層とヘッドから決まるので復元時に再現できる。
4. 等間隔ではない4、8、16個の候補に丸め、選んだ番号をビット列に詰める。標準化した空間で元の長さに合わせる補正係数をトークンごとに保存する。
5. その層を計算するときに K と V を復元する。Attention のマスク、位置の扱い、Query のグループ化は元のモデル側で処理する。

圧縮済みの1成分あたりに必要な補助データは `32 / ブロック長 + 16 / ヘッド次元` ビット。ブロック長128、ヘッド次元128で K3/V2 なら **3.375 / 2.375 ビット**。CUDA 版は先頭、末尾、ヘッダの領域も確保する。短いコンテキストでは FP16 のほうが小さくなる場合がある。[計算式](../report/docs/kv.ja.md)

[PyTorch コード](fermion_kv/codec.py) · [CUDA パッチ](llama.cpp.patch) · [数式](../report/docs/kv.ja.md)

<a name="results"></a>
## Qwen3-0.6B の実測

[Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) の重みを固定し、KVだけを変更した。RTX 4070、CUDA 12.9、パッチ適用済みの llama.cpp b12568 を使用。FP16・Q8_0・Q4_0 は標準のKV形式。K4/V2 などは Fermion-KV で全層に割り当てた Key と Value のビット数を表す。

![思考オフでのKV容量と精度](results/qwen3-ja.png)

K4/V2 は常駐KVを **75.3%削減**。読解は512問中238問正解で、FP16から3問減った。正解から誤答に変わったのは12問、逆は9問。正答率の差は−0.59ポイントで、同じ問題同士を比べた95%信頼区間は−2.34〜+1.17ポイントだった。

[集計CSV](results/accuracy.csv) · [問題別の回答](results/answers.csv)

<details>
<summary>読解・検索・PPLの測定条件</summary>

- **読解** は [RACE-high](https://huggingface.co/datasets/ehovy/race/tree/main/high) のテストから英文512本を無作為に選び、各1問を出題。A〜Dで最も確率の高い文字を採用した。FP16も321問でAを選ぶ偏りがあった。全512問中4問は256トークン以内で、圧縮済みブロックを参照しない。
- **検索** は3,569トークンのログに6桁の番号を1個だけ置いた。位置は2%、25%、50%、75%、90%の5か所で各10問。6桁の完全一致で採点した。
- **PPL** は [WikiText-2 raw](https://huggingface.co/datasets/ggml-org/ci/blob/main/wikitext-2-raw-v1.zip) を4,096トークンずつ区切り、73区間の後半で計149,431回の次トークン予測を採点。図はFP16の17.5432に対する変化率。CSVの95%信頼区間は問題または区間ごとに対応させたブートストラップ1万回で求めた。
- **Q4_0** は455問でAを選んだ。冒頭8区間でPPLの悪化を再確認したところ、FP16の18.16に対して70.82。標準の回転を切ると200.20まで悪化した。パッチなしのb12568をQ4_0専用Flash Attentionカーネル（`q4_0-q4_0`）でビルドした場合も8区間のPPLは70.8244と一致したため、この悪化はパッチやAttention計算時のFP16変換ではなくQ4_0 KV自体に由来する。
- **容量** は1スロットの常駐KVのみ。CUDAの計算用バッファはFP16の7.50 MiBからFermion-KVの21.00 MiBに増えた。このビルドでは標準Q8_0・Q4_0も計算時にFP16へ復元し、別途回転用に2.19 MiBを確保した。

</details>

<a name="thinking"></a>
### 思考オンの数学とPython

各設定に同じ数学20問とPython 20問を、思考オン・**思考込み最大32,768トークン出力**（コンテキスト40,960）で出題した。正答率の分母は回答が完了した問題だけで、未完了（出力上限到達・空応答・役割名だけの出力）は誤答に含めていない。

![常駐KV容量と思考オンの正解数](results/thinking-ja.png)

| KV | 常駐KV（40,960枠） | 数学 | 数学の未完了 | Python | Pythonの未完了 |
|---|---:|---:|---:|---:|---:|
| FP16 | 4,480.00 MiB | 19/20 (95.0%) | 0 | 12/20 (60.0%) | 0 |
| Q4_0 | 1,260.00 MiB | 3/9 (33.3%) | 11 | 2/7 (28.6%) | 13 |
| K4/V2 | 961.19 MiB | 19/20 (95.0%) | 0 | 11/20 (55.0%) | 0 |
| K3/V2 | 821.19 MiB | 19/20 (95.0%) | 0 | 14/20 (70.0%) | 0 |

**Q4_0** はパッチなしの標準 llama.cpp b12568 のKV（`-ctk q4_0 -ctv q4_0`）で、Q4_0専用Flash Attentionカーネルを有効にしてビルドしたもの（`GGML_CUDA_FA_QUANTS=q4_0-q4_0;f16-f16`、サーバーログで専用カーネルの使用とフォールバック警告がないことを確認）。思考枠を32,768トークンまで広げても、Q4_0は数学で10問、Pythonで13問が出力上限に達した。

**PPL（WikiText-2、思考オフ・重み Q8_0）**

KV圧縮による言語モデル予測精度の変化。同じ V100 上で測定した。

| KV | PPL（32K窓・後半16K〜32K位置） | FP16比 | PPL（4K窓） | FP16比 |
|---|---:|---:|---:|---:|
| FP16 | 18.0617 | — | 17.5671 | — |
| Q4_0 | 106.1945 | +487.95% | 85.5679 | +387.09% |
| K4/V2 | 18.1698 | +0.60% | 17.7185 | +0.86% |
| K3/V2 | 18.8308 | +4.26% | 17.8271 | +1.48% |

- 32K窓は `-c 32768` で各窓の後半（16,384〜32,767番目のトークン、9窓・147,447トークン）を採点。各トークンは少なくとも16,384トークンの過去のKVを参照する。4K窓は `-c 4096` で73区間・149,431トークンを採点（V100上の値。上記思考オフの表のRTX 4070測定値とはGPU世代の差でわずかに異なる）。
- **Key 4bitのK4/V2は16K〜32Kの文脈でもPPL悪化が+0.60%にとどまる。** 一方、Key 3bitのK3/V2は4K窓の+1.48%から32K窓の+4.26%へ悪化幅が広がった。短い窓だけでは見えない長文脈での劣化がKey 3bitに出ている。Q4_0は窓長によらずPPLが数倍〜5倍近くに崩れている。

**Q4_0と比較先の両方が回答した問題だけでの比較**

| Q4_0 → 比較先 | 数学 | Python |
|---|---:|---:|
| Q4_0 → FP16 | 3/9 → 9/9 | 2/7 → 6/7 |
| Q4_0 → K4/V2 | 3/9 → 9/9 | 2/7 → 6/7 |
| Q4_0 → K3/V2 | 3/9 → 9/9 | 2/7 → 7/7 |

矢印の左がQ4_0。Q4_0が完走しない問題が多いため、共通問題が少ない行がある。

4設定すべてが回答した共通の問題での正解数：数学9問ではFP16が9問、Q4_0が3問、K4/V2が9問、K3/V2が9問、Python 7問ではFP16が6問、Q4_0が2問、K4/V2が6問、K3/V2が7問。

[全160件の採点結果](results/thinking.csv)

<details>
<summary>思考の設定と採点方法</summary>

- Tesla V100 32GB（compute capability 7.0）、CUDA 12.9。重みは [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a)。温度0.6、top-p 0.95、top-k 20、min-p 0、シードは問題ごとに4070〜4109（全設定共通）。各設定とも `-np 1`・プロンプトキャッシュなしで実行。各問1回の試行なので、1〜2問の差は試行ノイズの範囲にある。
- K4/V2とK3/V2はパッチ適用版で `FERMION_KV=42` / `FERMION_KV=32` を指定して実行。常駐KVは `-c 40960` で確保されたKVバッファのサイズ。以前にRTX 4070で行った上限11,776トークンの結果は思考が途中で打ち切られるため、思考オンの結果は本表に置き換えた。上記の思考オフの結果は変更していない。
- [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500): 整数解の問題を難度ごとに4問選び、最後の枠内の答えを正解と照合した。枠がない場合のみ最後の数値を使った。
- [HumanEval](https://github.com/openai/human-eval): Markdownの囲みだけを除き、生成された関数を隔離環境で実行して標準テストで採点。[EvalPlus](https://github.com/evalplus/evalplus) の追加テストも通ったのは FP16 11/20、Q4_0 1/7、K4/V2 9/20、K3/V2 12/20。

</details>

### その他の動作確認

[SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) でも動作を確認。4,096トークン枠のKVは90.00 MiBからK3/V2で20.13 MiB、K4/V2で22.95 MiBに減った。1,009トークンの番号検索1問はFP16を含む3設定とも誤答した。

<details>
<summary>テストを実行する</summary>

パッチ版サーバーの起動後に、別の端末で `python3 Fermion-KV/tests/smoke.py` を実行します。以下は単体テストです。

```bash
python3 -m pip install numpy ./Fermion-KV
python3 -m unittest discover -s Fermion-KV/tests -v
python3 Fermion-KV/tests/test_cuda.py
```

CUDA の照合には Git、nvcc、CUDA 対応 PyTorch が必要です。ヘッド次元とビット幅の9通りで、8トークンの巻き戻しとリセットを含めて照合します。Transformers はランダム初期化した2層の Llama で確認しました。Apple 実機との完全一致は未検証です。

</details>

[MIT ライセンス](LICENSE) の適用範囲はこのディレクトリの実装です。モデルや公式バイナリは含みません。
