[**日本語版を読む →**](README.ja.md)

# Neutrino-2 anatomy

| | Start here |
|---|---|
| **Use Fermion-KV** | [llama.cpp patch](Fermion-KV/README.md#llama) · [PyTorch and Transformers](Fermion-KV/README.md#python) |
| **Read the analysis** | [How 26B weights fit in 4.80 GB](report/README.md) · [How KV compression works](Fermion-KV/README.md#method) · [Expert heatmap](report/docs/trellis.md#expert-map) |

Fermion-KV is Fermion Research’s KV cache compression method. This repository contains an independent analysis of Neutrino-2 and an **unofficial port** for other models. No weights or vendor binaries are included.

## Qwen3-0.6B results (thinking on)

[![Qwen3-0.6B thinking on comparison](Fermion-KV/results/thinking.png)](Fermion-KV/README.md#results)

[Thinking-on benchmarks & 32K PPL](Fermion-KV/README.md#results) · [Why standard Q4_0 breaks](Fermion-KV/README.md#why-q4)
