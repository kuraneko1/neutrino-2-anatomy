[**日本語版を読む →**](README.ja.md) · [Anatomy report](../README.md) · [Equations](../docs/kv.md)

# KVPack

Keep old attention keys and values in **2, 3 or 4 bits per coordinate**, plus scales. Pick the precision of K and V independently. Existing model weights stay unchanged. No training or Fermion runtime is required.

This is an experimental implementation of the [method reconstructed from Fermion Research’s Neutrino-2](../docs/kv.md). It includes a PyTorch reference and a CUDA patch for upstream llama.cpp. The patch restores one layer at a time for standard Flash Attention. **It trades persistent memory for extra compute and temporary memory.** Measure speed and quality on your own inputs.

## Try an existing GGUF

Start from this repository's root on Linux with Git, patch, CMake, a CUDA toolchain and a supported NVIDIA GPU. The example targets RTX 4070 (SM 89). Set the architecture for your GPU. Use a fresh source tree at [b12568](https://github.com/ggml-org/llama.cpp/tree/b12568).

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

In another terminal run `python3 kvpack/smoke.py`. This sends three synthetic prompts to localhost. Restart with `LLAMA_KV_PACK=off` for a baseline. The server log prints persistent KV allocation separately from the compute buffer.

| Setting | Key | Value |
|---|---:|---:|
| `32` | 3 bits | 2 bits |
| `42` | 4 bits | 2 bits |
| `44` | 4 bits | 4 bits |
| `off` or unset | Standard llama.cpp cache | Standard llama.cpp cache |

The first digit controls K, the second V. All nine pairs from 2 through 4 are available. Leave `-ctk` and `-ctv` at their FP16 defaults. This patch is independent of the Neutrino-specific GGUF loader.

**Scope.** One contiguous causal text sequence, full GPU offload, Flash Attention, K/V head dimensions 64, 128 or 256 and full-attention Llama, Qwen2 or Qwen3 graphs. Up to 256 KV heads. Use a fresh session for each independent prompt. Keep context shifting, prompt reuse, speculative decoding, parallel requests and sliding windows disabled. Testing covered the two checkpoints below. Other variants may need changes.

## What actually ran

RTX 4070, CUDA 12.9, context 4,096, one slot. Values are the persistent K and V buffer sizes reported by llama.cpp in MiB.

| Checkpoint | KV heads × width | FP16 | K3/V2 | K4/V2 |
|---|---:|---:|---:|---:|
| [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) | 8 × 128 | 448.00 | 96.69 | 110.69 |
| [SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) | 3 × 64 | 90.00 | 20.13 | 22.95 |

For Qwen3 the compute buffer grew from 7.50 to 21.00 MiB. The 910-token retrieval prompt returned the six-digit shipment number in all three modes. SmolLM2 generated text but missed the number on its 1,009-token prompt in all three modes, including FP16. These are smoke checks. No general accuracy or latency claim follows from them.

## PyTorch and Transformers

```bash
python3 -m pip install ./kvpack
python3 -m kvpack.demo
```

Pass K and V after the model's positional transform, usually after RoPE on K. Create a separate cache per layer. Tensor order is batch, KV heads, tokens, head dimension.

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

For a full-attention Llama model with Transformers 5.27.1, install `python3 -m pip install './kvpack[hf]'`. With a model and tokenized prompt already loaded:

```python
import torch
from kvpack.hf import make_cache

cache = make_cache(model.config, key_bits=3, value_bits=2)
with torch.inference_mode():
    result = model(input_ids=input_ids, cache=cache, use_cache=True)
    token = result.logits[:, -1:].argmax(-1)
    result = model(input_ids=token, cache=cache, use_cache=True)
```

Use incremental inference with a fixed batch. No beam reordering, training, offload or sliding window. The adapter was tested with a randomly initialized two-layer Llama. The Python implementation returns a transient dense view of the layer history. Release the view when attention finishes. `nbytes` counts retained tensor payloads only. Use finite inputs within FP16 range.

## How the compression works

1. Keep the first four positions and an unfinished tail at high precision. Seal 128-token blocks when at least eight newer tokens exist.
2. Subtract each channel's mean and divide by its standard deviation. The example `8.1, 8.2, 8.3` becomes a small deviation from `8.2`, which is stored once.
3. Normalize each token's RMS and apply a deterministic signed Hadamard rotation. The same signs and inverse transform recover the direction up to quantization error.
4. Round to 4, 8 or 16 nonuniform levels. Pack the indices into bit planes. Store a gain per token to match the length in standardized coordinates.
5. Reconstruct K and V when the layer needs them. The caller still applies its own attention mask, position handling and query grouping.

Per sealed coordinate, metadata costs `32 / block_length + 16 / head_dim` bits. K3/V2 at width 128 therefore costs **3.375 / 2.375 bits** on sealed blocks. The CUDA bank also reserves a prefix, a tail and a header. Very short contexts can cost more than FP16. [Detailed arithmetic](../docs/kv.md) · [Layout](kvpack.h) · [CUDA code](kvpack.cuh) · [PyTorch code](codec.py)

## Validate

```bash
python3 -m pip install numpy
python3 -m unittest discover -s tests -v
python3 -m kvpack.test_cuda
```

The last command needs nvcc and CUDA-enabled PyTorch. It checks all widths and precisions against the PyTorch implementation, including an eight-token rollback and a session reset. The 128-dimensional PyTorch path is also checked against the independent NumPy reconstruction. Small differences near rounding thresholds are expected. No bit-exact Apple hardware comparison has been made.

The [MIT license](LICENSE) covers the implementation in this directory, including the upstream notice for llama.cpp patch context. Models, third-party runtimes and the research report have their own terms. No weights or vendor binaries are included.
