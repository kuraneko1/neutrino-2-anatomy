[**English**](reproduce.md)　·　[目次](../README.ja.md)　·　C

# 実験を再現する

**用語**　[SHA-256](glossary.ja.md#hash) · [カーネルと AIR](glossary.ja.md#kernel) · [PTX と SASS](glossary.ja.md#kerneltools) · [GGUF](glossary.ja.md#gguf) · [KV キャッシュ](glossary.ja.md#kv) · [BF16 / FP16](glossary.ja.md#float)

リポジトリ直下から実行する。基本テストはオフラインで動く。重み、付属拡張、通信が必要な手順は以下に区別した。配布ランタイムは必要に応じて別の Python 環境に用意する。各スクリプトは実行中のマシンのパスを参照する。

## 入力

実測したモデル実験は Linux x86-64、Python 3.12、fermion-research 0.3.19、PyTorch 2.16.0、NumPy 2.5.5、tokenizers 0.23.3 の環境を使用した。元モデルとの比較では HTTP 部分取得・集計と CPU 抽出を別々に実行した。付属の比較スクリプトは両方を 1 台で実行する。[Fermion Research の Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) は別途入手し、[重みの利用条件](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md)とランタイムの条件を確認する。

## 1. オフライン検証

NumPy のみで循環状態の取り出し、メタデータ整合性、レート集計、キャッシュ割当量と Attention の恒等式を検証できる。Lloyd–Max 理論値との比較には SciPy を追加する。

```bash
python3 -m unittest discover -s tests -v
python3 tools/kv/whiten.py
python3 tools/kv/centroids.py  # optional / 任意
```

## 2. サーバー版の重み

N2_WEIGHTS にローカルの重みファイルを指定する。変数設定後の最初のコマンドはファイル全体を読み、各区画のハッシュを検証する。最終 SHA-256 を末尾のハッシュと照合する。最後の二つは PyTorch と NumPy が必要。n2.py の位置引数にパスを渡すこともできる。

```bash
export N2_WEIGHTS=/path/to/neutrino-2-server.weights
python3 tools/n2.py --verify
python3 tools/n2.py --index
python3 tools/n2.py --expert 6 gu 7
python3 tools/n2.py --expert 6 dn 7 --rotated
```

expert の引数は 0 始まりの層番号、投影名、expert ID の順。部分復号ではバケットの一部分を読むため、全区画のハッシュ照合は別途行う。任意指定の `--out` は NumPy ファイルを 1 個新規作成する。全モデルの変換には対応しない。

## 3. CPU 参照値との照合

Linux 用の付属拡張を読み、CPU で圧縮モデルをロードする。重みと同じディレクトリに tokenizer.json と入力に使うモデル配布版 README.md を置く。README が更新されるとトークン列も変わる。[validation.txt](../data/validation.txt) と [kv.json](../data/kv.json) を照合先にする。PyTorch や BLAS のビルドで丸め差が生じることがある。

```bash
OMP_NUM_THREADS=2 python3 tools/validate.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 tools/kv/probe.py
```

## 4. 元モデルとの比較

この手順では比較する部分をダウンロードする。requests、同じサーバー版重み、Linux 版拡張が必要。[固定リビジョンの Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) から HTTP Range で必要な範囲を取得する。一時テンソルは終了時に削除し、作業ディレクトリの weight_diff.csv と weight_diff.txt に結果を書き出す。保存済みの結果は data/ にある。

```bash
./tools/comparison/run.sh
```

## 5. カーネル調査と作図

Metal の静的調査には LLVM 22 の llvmlite、arm64 ホストの逆アセンブルには llvm-objdump 18、NVIDIA カーネルには CUDA Toolkit の cuobjdump を使う。N2_NATIVE はインストール済みの fermion/_neutrino2 ディレクトリを指す。図は Matplotlib と Noto Sans CJK JP で保存済み集計から 5 枚の PNG を再生成する。

```bash
export N2_NATIVE=/path/to/fermion/_neutrino2
python3 tools/kv/metal.py "$N2_NATIVE/native/fermion_n2.metallib" fv51_kv_seal_blk
llvm-objdump-18 --macho -d --no-show-raw-insn "$N2_NATIVE/native/libfermion_n2.dylib"
cuobjdump -ptx "$N2_NATIVE/_gpu/native/libneutrino2_gpu.so"
cuobjdump -sass -arch sm_80 "$N2_NATIVE/_gpu/native/libneutrino2_gpu.so"
python3 tools/figures.py
```

## 容量の比較

次のコマンドで GGUF のファイル情報と元の重みのヘッダを取得し、固定ビットでの容量も試算する。[保存済みの値](../data/baselines.json)と比較できる。

```bash
python3 tools/baselines.py
python3 tools/inkling.py
```

<details>
<summary>入力ファイルのハッシュ</summary>

| Input | SHA-256 |
|---|---|
| neutrino-2-server.weights | `6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be` |
| Model card / README.md | `7d93704fec8e99d0088398d9140e0ac7926fce7aeab721004b6dd1e7f10681e2` |
| _gpu/_model (CPython 3.12) | `56a8ecf58b02944a91e1304e66a71fe827249a5013a7624e5520b1a2690eb574` |
| _gpu/_codec (CPython 3.12) | `fe30475b048fe6d39e9fb4b1a8b8bdb18d49f7429c92861761137600da5f7e52` |
| libneutrino2_gpu.so | `e270394e684eaf9ff3fbaeb1d987710b46fc45a73bc2e74ede849a0b38f740d5` |
| fermion_n2.metallib | `93a3d48fd3a5e5af53f476c6b209f8107dac8de44eb4735339b12d38187457e4` |
| libfermion_n2.dylib | `e5c48e9027f786d51c19fb844263a4bceab93dd27f08a98578914a9c244bd091` |

</details>

---

[目次](../README.ja.md)　·　[用語集](glossary.ja.md)
