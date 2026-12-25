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

圧縮済みの1成分あたりに必要な補助データは `32 / ブロック長 + 16 / ヘッド次元` ビット。ブロック長128、ヘッド次元128で K3/V2 なら **3.375 / 2.375 ビット**。CUDA 版は先頭、末尾、ヘッダの領域も確保する。短いコンテキストでは FP16 のほうが小さくなる場合がある。[計算式](../report/docs/kv.ja.md) ·

[PyTorch コード](fermion_kv/codec.py) · [CUDA パッチ](llama.cpp.patch) · [数式](../report/docs/kv.ja.md)

<a name="results"></a>
## 実機で確認した範囲

RTX 4070、CUDA 12.9、4,096トークン枠、1スロット。表は llama.cpp が確保した K と V の常駐バッファの合計（MiB）。

| モデル | KV ヘッド数 × 次元 | FP16 | K3/V2 | K4/V2 |
|---|---:|---:|---:|---:|
| [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) | 8 × 128 | 448.00 | 96.69 | 110.69 |
| [SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) | 3 × 64 | 90.00 | 20.13 | 22.95 |

Qwen3 の作業領域は7.50から21.00 MiBに増えた。910トークンの入力の先頭に置いた6桁の番号は3設定とも正しく返った。SmolLM2 は3設定とも文章を生成したが、1,009トークンの入力で番号を取り出せなかった。どちらも動作確認用の1問で、一般的な精度や速度を示すものではない。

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
