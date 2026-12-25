[**日本語版を読む →**](README.ja.md) · [Home](../README.md) · [Anatomy report](../report/README.md)

# Fermion-KV

An **unofficial experimental port** of the KV compression method used in Fermion Research’s Neutrino-2. Use it with existing model weights without retraining or requantizing them.

[llama.cpp](#llama) · [PyTorch](#python) · [How it works](#method) · [Results](#results)

<a name="llama"></a>
## Run with llama.cpp

The [single CUDA patch](llama.cpp.patch) includes both headers. Run from the repository root with [llama.cpp b12568](https://github.com/ggml-org/llama.cpp/tree/b12568). This example targets Linux and RTX 4070. Set `89` to your GPU architecture and `MODEL` to your GGUF path.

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

`FERMION_KV=32` means **3-bit keys and 2-bit values**. Choose 2, 3 or 4 independently for each digit. Use `FERMION_KV=off` to disable compression. Leave `-ctk` and `-ctv` at the FP16 defaults.

**Scope**　Full-attention Llama, Qwen2 and Qwen3 text models. CUDA, full GPU offload, Flash Attention, one sequence, head dimensions 64, 128 or 256 and up to 256 KV heads. Disable prompt reuse, context shifting, speculative decoding, parallel requests and sliding windows.

<a name="python"></a>
## Try PyTorch

The demo needs no model download.

```bash
python3 -m pip install ./Fermion-KV
python3 -m fermion_kv.demo
```

<details>
<summary>Use your own model</summary>

Create one cache per layer. Supply K and V after the model’s positional transform in batch, KV heads, tokens, head dimension order.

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

For Transformers 5.27.1, run `python3 -m pip install './Fermion-KV[hf]'`. This example assumes a loaded full-attention Llama and tokenized input.

```python
import torch
from fermion_kv.hf import make_cache

cache = make_cache(model.config, key_bits=3, value_bits=2)
with torch.inference_mode():
    result = model(input_ids=input_ids, cache=cache, use_cache=True)
    token = result.logits[:, -1:].argmax(-1)
    result = model(input_ids=token, cache=cache, use_cache=True)
```

Use incremental inference with a fixed batch and finite inputs in FP16 range. Beam reordering, training and offload are unsupported. `nbytes` measures retained tensors. Release each layer’s dense view after attention.

</details>

<a name="method"></a>
## How the compression works

1. Keep the first four positions and an unfinished tail at high precision. Seal 128-token blocks when at least eight newer tokens exist.
2. Subtract each channel's mean and divide by its standard deviation. The example `8.1, 8.2, 8.3` becomes a small deviation from `8.2`, which is stored once.
3. Normalize each token's RMS and apply a deterministic signed Hadamard rotation. The same signs and inverse transform recover the direction up to quantization error.
4. Round to 4, 8 or 16 nonuniform levels. Pack the indices into bit planes. Store a gain per token to match the length in standardized coordinates.
5. Reconstruct K and V when the layer needs them. The caller still applies its own attention mask, position handling and query grouping.

Per sealed coordinate, metadata costs `32 / block_length + 16 / head_dim` bits. K3/V2 at width 128 therefore costs **3.375 / 2.375 bits** on sealed blocks. The CUDA bank also reserves a prefix, a tail and a header. Very short contexts can cost more than FP16. [Detailed arithmetic](../report/docs/kv.md) ·

[PyTorch source](fermion_kv/codec.py) · [CUDA patch](llama.cpp.patch) · [Equations](../report/docs/kv.md)

<a name="results"></a>
## What actually ran

RTX 4070, CUDA 12.9, context 4,096, one slot. Values are the persistent K and V buffer sizes reported by llama.cpp in MiB.

| Checkpoint | KV heads × width | FP16 | K3/V2 | K4/V2 |
|---|---:|---:|---:|---:|
| [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) | 8 × 128 | 448.00 | 96.69 | 110.69 |
| [SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) | 3 × 64 | 90.00 | 20.13 | 22.95 |

For Qwen3 the compute buffer grew from 7.50 to 21.00 MiB. The 910-token retrieval prompt returned the six-digit shipment number in all three modes. SmolLM2 generated text but missed the number on its 1,009-token prompt in all three modes, including FP16. These are smoke checks. No general accuracy or latency claim follows from them.

<details>
<summary>Run the checks</summary>

Run `python3 Fermion-KV/tests/smoke.py` in another terminal with the patched server running. For the unit tests:

```bash
python3 -m pip install numpy ./Fermion-KV
python3 -m unittest discover -s Fermion-KV/tests -v
python3 Fermion-KV/tests/test_cuda.py
```

The CUDA check needs Git, nvcc and CUDA-enabled PyTorch. It covers nine combinations of head dimension and precision, including an eight-token rollback and a reset. We tested the Transformers adapter on a randomly initialized two-layer Llama. We have not checked bit-exact agreement on Apple hardware.

</details>

The [MIT license](LICENSE) covers the implementation in this directory. No model weights or vendor binaries are included.
