[**English**](reproduce.md)　·　[目次](../README.ja.md)　·　C

# 実験を再現する

**用語**　[固定版](glossary.ja.md#pin) · [HTTP Range](glossary.ja.md#range) · [SHA-256](glossary.ja.md#hash) · [カーネル](glossary.ja.md#kernel) · [PTX と SASS](glossary.ja.md#kerneltools) · [GGUF](glossary.ja.md#gguf) · [KV キャッシュ](glossary.ja.md#kv)

リポジトリ直下で最初に `cd report` を実行する。以降は同じシェルと Python 環境を使う。手順 1 と 2 には重みが不要。

## 1. オフラインテスト

Python 3.12 と NumPy を使用。テストの末尾が `OK` なら成功。任意の理論値比較だけ SciPy も使う。

```bash
mkdir -p scratch
python3 -m unittest discover -s tests -v
python3 tools/kv/whiten.py
```

任意 · `python3 tools/kv/centroids.py`

## 2. 容量と丸めの例

Python 標準ライブラリで [GGUF](glossary.ja.md#gguf) のファイル情報と Inkling の先頭 148,416 バイトを取得する。両方の diff が無出力なら一致。[容量と丸めの例](../data/baselines.json) · [元モデルの集計](../data/inkling.json)

```bash
python3 tools/baselines.py > scratch/baselines.json
diff -u data/baselines.json scratch/baselines.json
python3 tools/inkling.py > scratch/inkling.json
diff -u data/inkling.json scratch/inkling.json
```

## 3. 実験時のファイルをそろえる

Fermion Research の[実験時の版](https://huggingface.co/FermionResearch/Neutrino-2/tree/e87d1b65e4c7826f1b94d3e6a7d904edee421da0)を使う。配布元の README 自体が KV 実験の入力文で、最新版では内容が変わっている。重みと同じフォルダにその版の `README.md` と `tokenizer.json` を置く。[重みの利用条件](https://huggingface.co/FermionResearch/Neutrino-2/blob/e87d1b65e4c7826f1b94d3e6a7d904edee421da0/LICENSE.md)とランタイムの条件を確認する。

<details>
<summary>huggingface_hub で 3 ファイルだけ取得 · 約 4.8 GB</summary>

```bash
python3 -m pip install huggingface_hub
python3 - <<'PYTHON'
from huggingface_hub import snapshot_download
print(snapshot_download(
    "FermionResearch/Neutrino-2",
    revision="e87d1b65e4c7826f1b94d3e6a7d904edee421da0",
    allow_patterns=["neutrino-2-server.weights", "tokenizer.json", "README.md"],
))
PYTHON
```

</details>

下のパスを取得先または手元の保存先に置き換える。シェルを開き直したら再設定する。最初の検査は入力文とトークナイザー、次の検査は重みの全データ区画を照合する。

```bash
export N2_WEIGHTS=/absolute/path/to/neutrino-2-server.weights
python3 tools/kv/inputs.py "$N2_WEIGHTS"
python3 tools/n2.py --verify > scratch/analysis.json
diff -u data/analysis.json scratch/analysis.json
python3 tools/n2.py --rates-csv > scratch/expert_rates.csv
diff -u data/expert_rates.csv scratch/expert_rates.csv
```

[ヒートマップの CSV](../data/expert_rates.csv) は各層 2 本、計 48 本のビット幅配列から作る。配列ごとにハッシュを照合し、各値を 4 で割って重み 1 個分の符号量に換算する。図の再生成は手順 7 を参照。

## 4. Expert を一つ復号する

NumPy と PyTorch で実行できる。引数は層番号、投影、Expert ID の順。`--rotated` は逆回転を省く。部分読み出しでは格納区画全体のハッシュを検査しないので、手順 3 で別途照合する。

```bash
python3 tools/n2.py --expert 6 gu 7
python3 tools/n2.py --expert 6 dn 7 --rotated
python3 tools/n2.py --index > scratch/index.json
```

最初のコマンドに `--out scratch/gu.npy` を付けると FP32 行列を新規保存する。既存ファイルは上書きしない。

## 5. CPU 参照値との照合

手順 5 と 6 は Linux x86-64 用の CPython 3.12 拡張を使う。以下は実験時のバージョン。KV 実験は重みのロード前に入力用の 2 ファイルを検査する。[CPU 照合記録](../data/validation.txt) · [第 0 層の実測](../data/kv.json)

```bash
python3 -m pip install fermion-research==0.3.19 tokenizers==0.23.3 torch==2.16.0 numpy==2.5.5 requests
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python3 tools/validate.py > scratch/validation.txt
diff -u data/validation.txt scratch/validation.txt
python3 tools/kv/probe.py > scratch/kv.json
diff -u data/kv.json scratch/kv.json
```

PyTorch や BLAS のビルドによって丸め差が生じる場合がある。

## 6. 元の Inkling と比較する

`N2_WEIGHTS` を設定したまま実行する。[Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) の該当部分をダウンロードし、一時ファイルは終了時に削除する。作業先の結果 2 ファイルを上書きするので、scratch 内で実行する。

```bash
(cd scratch && ../tools/comparison/run.sh)
diff -u data/weight_diff.csv scratch/weight_diff.csv
diff -u data/weight_diff.txt scratch/weight_diff.txt
```

## 7. 任意の追加検証

`python3 tools/figures.py` は保存済みの JSON・CSV と Matplotlib で図を再生成し、PNG を上書きする。日本語の描画には Noto Sans CJK JP が必要。

<details>
<summary>カーネルを実行せずにバイナリを読む</summary>

llvmlite (LLVM 22) · llvm-objdump 18 · CUDA Toolkit

```bash
export N2_NATIVE=/path/to/fermion/_neutrino2
python3 tools/kv/metal.py "$N2_NATIVE/native/fermion_n2.metallib" fv51_kv_seal_blk > scratch/seal.ll
llvm-objdump-18 --macho -d --no-show-raw-insn "$N2_NATIVE/native/libfermion_n2.dylib" > scratch/host.txt
cuobjdump -ptx "$N2_NATIVE/_gpu/native/libneutrino2_gpu.so" > scratch/kernel.ptx
cuobjdump -sass -arch sm_80 "$N2_NATIVE/_gpu/native/libneutrino2_gpu.so" > scratch/kernel.sass
```

</details>

<details>
<summary>入力ファイルのハッシュ</summary>

| 入力 | SHA-256 |
|---|---|
| neutrino-2-server.weights | `6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be` |
| tokenizer.json | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |
| Model card / README.md | `7d93704fec8e99d0088398d9140e0ac7926fce7aeab721004b6dd1e7f10681e2` |
| _gpu/_model (CPython 3.12) | `56a8ecf58b02944a91e1304e66a71fe827249a5013a7624e5520b1a2690eb574` |
| _gpu/_codec (CPython 3.12) | `fe30475b048fe6d39e9fb4b1a8b8bdb18d49f7429c92861761137600da5f7e52` |
| libneutrino2_gpu.so | `e270394e684eaf9ff3fbaeb1d987710b46fc45a73bc2e74ede849a0b38f740d5` |
| fermion_n2.metallib | `93a3d48fd3a5e5af53f476c6b209f8107dac8de44eb4735339b12d38187457e4` |
| libfermion_n2.dylib | `e5c48e9027f786d51c19fb844263a4bceab93dd27f08a98578914a9c244bd091` |

</details>

---

[目次](../README.ja.md) · [用語集 →](glossary.ja.md)
