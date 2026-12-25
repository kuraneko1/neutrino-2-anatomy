[**Read in English →**](README.md)

# Neutrino-2 完全解剖

| | 目的別ガイド |
|---|---|
| **Fermion-KV を使う** | [llama.cpp パッチ](Fermion-KV/README.ja.md#llama) · [PyTorch と Transformers](Fermion-KV/README.ja.md#python) |
| **仕組みを知る** | [260億の重みが4.80 GBに収まる理由](report/README.ja.md) · [KV 圧縮の仕組み](Fermion-KV/README.ja.md#method) · [全 Expert のヒートマップ](report/docs/trellis.ja.md#expert-map) |

Fermion-KV は Fermion Research の KV キャッシュ圧縮方式です。ここでは Neutrino-2 の独自解析と、他のモデルでも試せる **非公式の移植実装** を公開しています。モデルの重みや公式バイナリは含みません。

## Qwen3-0.6B の実測

[![思考オフでのKV容量と精度](Fermion-KV/results/qwen3-ja.png)](Fermion-KV/README.ja.md#results)

[思考オンの数学とPython](Fermion-KV/README.ja.md#thinking) · [測定条件とデータ](Fermion-KV/README.ja.md#results)
