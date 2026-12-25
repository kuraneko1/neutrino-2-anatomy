[**日本語版を読む →**](README.ja.md)

# Neutrino-2 anatomy

| | Start here |
|---|---|
| **Use Fermion-KV** | [llama.cpp patch](Fermion-KV/README.md#llama) · [PyTorch and Transformers](Fermion-KV/README.md#python) |
| **Read the analysis** | [How 26B weights fit in 4.80 GB](report/README.md) · [How KV compression works](Fermion-KV/README.md#method) · [Expert heatmap](report/docs/trellis.md#expert-map) |

Fermion-KV is Fermion Research’s KV cache compression method. This repository contains an independent analysis of Neutrino-2 and an **unofficial port** for other models. No weights or vendor binaries are included.

## Qwen3-0.6B results

[![KV memory and accuracy on Qwen3-0.6B with thinking off](Fermion-KV/results/qwen3.png)](Fermion-KV/README.md#results)

[Thinking on · Math and Python](Fermion-KV/README.md#thinking) · [Test setup and data](Fermion-KV/README.md#results)
