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

Per sealed coordinate, metadata costs `32 / block_length + 16 / head_dim` bits. K3/V2 at width 128 therefore costs **3.375 / 2.375 bits** on sealed blocks. The CUDA bank also reserves a prefix, a tail and a header. Very short contexts can cost more than FP16. [Detailed arithmetic](../report/docs/kv.md)

[PyTorch source](fermion_kv/codec.py) · [CUDA patch](llama.cpp.patch) · [Equations](../report/docs/kv.md)

<a name="results"></a>
## Qwen3-0.6B results

[Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) ran on an RTX 4070 with CUDA 12.9 and patched llama.cpp b12568. The weights stayed fixed. FP16, Q8_0 and Q4_0 use native KV storage. K4/V2 and similar labels show the Fermion-KV bit widths for keys and values across all layers.

![KV memory and accuracy with thinking off](results/qwen3.png)

K4/V2 cut persistent KV memory by **75.3%**. It answered 238 of 512 reading questions correctly, three fewer than FP16. Twelve answers went from correct to incorrect and nine went the other way. The estimated difference was −0.59 percentage points (paired 95% bootstrap interval −2.34 to +1.17).

[Results CSV](results/accuracy.csv) · [Answers by question](results/answers.csv)

<details>
<summary>Reading, retrieval and perplexity</summary>

- **Reading** used one question from each of 512 randomly sampled [RACE-high](https://huggingface.co/datasets/ehovy/race/tree/main/high) test passages. We selected the most likely letter among A–D. FP16 chose A on 321 questions. Four prompts fit in 256 tokens and did not read compressed blocks.
- **Retrieval** used a single six-digit shipment number in a 3,569-token log. We tested ten numbers at each of five positions (2%, 25%, 50%, 75%, 90%) and required all digits to match.
- **Perplexity** used the second half of 73 complete 4,096-token windows from [WikiText-2 raw](https://huggingface.co/datasets/ggml-org/ci/blob/main/wikitext-2-raw-v1.zip), for 149,431 next-token predictions. FP16 scored 17.5432. The chart shows the relative change from FP16. The CSV intervals use 10,000 paired resamples of questions or windows.
- **Q4_0** chose A on 455 questions. Its high perplexity reproduced over the first eight windows (70.82 vs 18.16 for FP16). Disabling native rotation raised it further to 200.20. The cause is unresolved. These measurements apply to this checkpoint and build.
- **Memory** covers the persistent KV allocation for one slot. The CUDA compute buffer grew from 7.50 MiB with FP16 to 21.00 MiB with Fermion-KV. This build also materialized native Q8_0 and Q4_0 in FP16 for attention and reserved 2.19 MiB for their rotations.

</details>

<a name="thinking"></a>
### Math and Python with thinking on

Each mode received the same 20 math problems and 20 Python tasks. Scores show correct answers over completed responses. An unfinished response has no grade.

| KV | Math | Unfinished | Python | Unfinished |
|---|---:|---:|---:|---:|
| FP16 | 18/19 (94.7%) | 1 | 10/19 (52.6%) | 1 |
| K4/V2 | 18/19 (94.7%) | 1 | 13/20 (65.0%) | 0 |
| K3/V2 | 18/20 (90.0%) | 0 | 12/20 (60.0%) | 0 |

**Same questions across all three modes**

| KV | KV at 12,288 tokens | Math | Python |
|---|---:|---:|---:|
| FP16 | 1,344.00 MiB | 18/19 | 10/19 |
| K4/V2 | 299.69 MiB | 18/19 | 12/19 |
| K3/V2 | 257.69 MiB | 17/19 | 12/19 |

Each question was sampled once. One or two answers can change the ranking.

[Per-question results](results/thinking.csv)

<details>
<summary>Thinking settings and scoring</summary>

- After a pilot hit the output cap, we reran all three modes with a 12,288-token context and up to 11,776 new tokens including reasoning. Only this larger run is reported. Temperature 0.6, top-p 0.95, top-k 20, min-p 0. Each question used the same seed across modes (4070–4109 in CSV order), one attempt per mode. We verified that every response had a reasoning trace. A length stop or missing answer counts as unfinished.
- [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) supplied four integer-answer questions per difficulty level. We requested an integer without explanation and checked the last number in the final response against the reference.
- [HumanEval](https://github.com/openai/human-eval) uses the original Python tests for the main score. We removed Markdown fences and ran the generated functions unchanged in an isolated offline environment. Requiring both the original tests and [EvalPlus](https://github.com/evalplus/evalplus) checks gave FP16 9/19, K4/V2 11/20, K3/V2 10/20.

</details>

### Other checks

[SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) also ran. Its 4,096-token KV buffer fell from 90.00 MiB to 20.13 MiB (K3/V2) or 22.95 MiB (K4/V2). All three modes missed the single 1,009-token retrieval check.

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
