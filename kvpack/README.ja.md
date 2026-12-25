[**Read in English →**](README.md) · [解析レポート](../README.ja.md) · [計算式](../docs/kv.ja.md)

# KVPack

過去の Key と Value を **1成分あたり2〜4ビット**と補助データで保存する。K と V の精度は別々に選べる。モデルの再量子化や追加学習は不要。Fermion の実行環境にも依存しない。

[Fermion Research の Neutrino-2 から復元した方式](../docs/kv.ja.md) を、PyTorch と llama.cpp の CUDA バックエンドで使えるようにした実験実装。llama.cpp 版は1層分ずつ復元し、標準の Flash Attention に渡す。**常駐する履歴が小さくなる一方、復元の処理時間と一時メモリが必要になる。** 速度や精度は利用するモデルと入力で確認してほしい。

## 手持ちの GGUF で試す

このリポジトリのルートから実行する。Linux、Git、patch、CMake、CUDA 開発環境、対応する NVIDIA GPU を使用する。例は RTX 4070（SM 89）向け。GPU に合わせてアーキテクチャ番号を変更する。llama.cpp は [b12568](https://github.com/ggml-org/llama.cpp/tree/b12568) の新しい作業ディレクトリを用意する。

```bash
git clone --depth 1 --branch b12568 https://github.com/ggml-org/llama.cpp.git scratch/llama.cpp
bash kvpack/apply.sh scratch/llama.cpp
cmake -S scratch/llama.cpp -B scratch/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_UI=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build scratch/build --target llama-server -j 4
export MODEL=/path/to/model.gguf
LLAMA_KV_PACK=32 scratch/build/bin/llama-server -m "$MODEL" \
  -ngl 99 -fa on -np 1 -c 4096 -b 256 -ub 128 \
  --no-context-shift --no-cache-prompt --cache-ram 0 --ctx-checkpoints 0 \
  --host 127.0.0.1 --port 8080 --reasoning off
```

別の端末で `python3 kvpack/smoke.py` を実行すると、ローカルのサーバーへ合成した質問を3件送る。`LLAMA_KV_PACK=off` で再起動すれば比較できる。ログの KV buffer size が常駐する履歴の容量、compute buffer size が別途必要な作業領域だ。

| 設定 | Key | Value |
|---|---:|---:|
| `32` | 3ビット | 2ビット |
| `42` | 4ビット | 2ビット |
| `44` | 4ビット | 4ビット |
| `off` または未設定 | llama.cpp 標準 | llama.cpp 標準 |

1桁目が K、2桁目が V。2、3、4の全9通りを選べる。`-ctk` と `-ctv` は既定の FP16 のままにする。Neutrino 専用の GGUF ローダーとは独立したパッチ。

**対象範囲**　1つの連続したテキスト系列、全層 GPU 配置、Flash Attention、K/V のヘッド次元64・128・256。全履歴を参照する Llama・Qwen2・Qwen3 の計算グラフに対応する。KV ヘッドは最大256個。独立した入力ごとに新しい履歴を使う。コンテキストシフト、プロンプト再利用、投機的デコード、並列リクエスト、スライディングウィンドウは無効にすること。実モデルで確認したのは以下の2種類。派生モデルは追加の対応が必要になる場合がある。

## 実機で確認した範囲

RTX 4070、CUDA 12.9、4,096トークン枠、1スロット。表は llama.cpp が確保した K と V の常駐バッファの合計（MiB）。

| モデル | KV ヘッド数 × 次元 | FP16 | K3/V2 | K4/V2 |
|---|---:|---:|---:|---:|
| [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) | 8 × 128 | 448.00 | 96.69 | 110.69 |
| [SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) | 3 × 64 | 90.00 | 20.13 | 22.95 |

Qwen3 の作業領域は7.50から21.00 MiBに増えた。910トークンの入力の先頭に置いた6桁の番号は3設定とも正しく返った。SmolLM2 は3設定とも文章を生成したが、1,009トークンの入力で番号を取り出せなかった。どちらも動作確認用の1問で、一般的な精度や速度を示すものではない。

## PyTorch と Transformers

```bash
python3 -m pip install ./kvpack
python3 -m kvpack.demo
```

モデルが位置情報を反映した後の K と V を渡す。一般的な RoPE モデルでは K に回転位置埋め込みを適用した後になる。層ごとに別のキャッシュを作る。テンソルの軸はバッチ、KV ヘッド、トークン、ヘッド次元の順。

```python
import torch
from kvpack import PackedLayer

layer = PackedLayer(layer=0, key_bits=3, value_bits=2)
k, v = torch.randn(2, 1, 8, 512, 128, dtype=torch.float16)
with torch.inference_mode():
    layer.update(k, v)
    keys, values = layer.update(k[:, :, :1], v[:, :, :1])
print(keys.shape, layer.nbytes)
```

全履歴を参照する Llama に使う場合は `python3 -m pip install './kvpack[hf]'` で Transformers 5.27.1 を導入する。モデルと入力トークンを用意した後の例を示す。

```python
import torch
from kvpack.hf import make_cache

cache = make_cache(model.config, key_bits=3, value_bits=2)
with torch.inference_mode():
    result = model(input_ids=input_ids, cache=cache, use_cache=True)
    token = result.logits[:, -1:].argmax(-1)
    result = model(input_ids=token, cache=cache, use_cache=True)
```

固定バッチの逐次推論向け。ビームの並べ替え、学習、オフロード、スライディングウィンドウは未対応。アダプターのテストにはランダム初期化した2層の Llama を使った。PyTorch 版が返すのは計算中の層の履歴を展開したテンソルで、Attention の後に参照を解放する。`nbytes` はキャッシュが保持するテンソルのバイト数を返す。入力値は FP16 で表現できる範囲の有限値にする。

## 圧縮の仕組み

1. 先頭4トークンと未完成の末尾を高精度で保存する。128トークンのブロックが完成し、さらに8トークン進んだら圧縮する。
2. 各成分の平均を引き、標準偏差で割る。例えば `8.1, 8.2, 8.3` なら平均の `8.2` は一度だけ保存し、細かな差にビットを使える。
3. トークンごとに大きさをそろえ、符号付き Hadamard 回転で一部に集中した値を分散する。符号は層とヘッドから決まるので復元時に再現できる。
4. 等間隔ではない4、8、16個の候補に丸め、選んだ番号をビット列に詰める。標準化した空間で元の長さに合わせる補正係数をトークンごとに保存する。
5. その層を計算するときに K と V を復元する。Attention のマスク、位置の扱い、Query のグループ化は元のモデル側で処理する。

圧縮済みの1成分あたりに必要な補助データは `32 / ブロック長 + 16 / ヘッド次元` ビット。ブロック長128、ヘッド次元128で K3/V2 なら **3.375 / 2.375 ビット**。CUDA 版は先頭、末尾、ヘッダの領域も確保する。短いコンテキストでは FP16 のほうが小さくなる場合がある。[計算式](../docs/kv.ja.md) · [配置](kvpack.h) · [CUDA](kvpack.cuh) · [PyTorch](codec.py)

## 検証

```bash
python3 -m pip install numpy
python3 -m unittest discover -s tests -v
python3 -m kvpack.test_cuda
```

最後のコマンドには nvcc と CUDA 対応 PyTorch が必要。全9通りのヘッド次元とビット幅で、8トークンの巻き戻しとリセットを含め CUDA 版と PyTorch 版を比較する。128次元では NumPy による復元計算とも照合する。丸めの境界付近では小さな差が出る。Apple 実機とのビット単位の一致は未検証。

このディレクトリの実装には [MIT ライセンス](LICENSE) を適用し、llama.cpp の差分に元の著作権表示を添えた。モデル、第三者の実行環境、解析レポートはそれぞれの条件に従う。重みや配布元のバイナリは含まない。
