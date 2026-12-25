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
- **Q4_0** chose A on 455 questions. Its high perplexity reproduced over the first eight windows (70.82 vs 18.16 for FP16). Disabling native rotation raised it further to 200.20. Unpatched b12568 with a native `q4_0-q4_0` Flash Attention kernel gave the exact same 8-window PPL (70.8244), so the drop is not caused by the patch or by converting Q4_0 to FP16 for attention.
- **Memory** covers the persistent KV allocation for one slot. The CUDA compute buffer grew from 7.50 MiB with FP16 to 21.00 MiB with Fermion-KV. This build also materialized native Q8_0 and Q4_0 in FP16 for attention and reserved 2.19 MiB for their rotations.

</details>

<a name="thinking"></a>
### Math and Python with thinking on

The same 20 math problems and 20 Python tasks were used throughout. Each score is correct answers divided by completed responses. Unfinished responses have no grade.

![KV memory and thinking scores](results/thinking.png)

| KV | KV (MiB) | Math | Unfinished | Python | Unfinished |
|---|---:|---:|---:|---:|---:|
| FP16 | 1,344.00 | 18/19 (94.7%) | 1 | 10/19 (52.6%) | 1 |
| Q4_0 | 378.00 | 2/10 (20.0%) | 10 | 1/6 (16.7%) | 14 |
| Q4_0 (stock) | 378.00 | 2/9 (22.2%) | 11 | 2/6 (33.3%) | 14 |
| K4/V2 | 299.69 | 18/19 (94.7%) | 1 | 13/20 (65.0%) | 0 |
| K3/V2 | 257.69 | 18/20 (90.0%) | 0 | 12/20 (60.0%) | 0 |

**Q4_0** ran in the patched binary with Fermion-KV disabled, built with `GGML_CUDA_FA_QUANTS=f16-f16` (converts Q4_0 KV to FP16 for Flash Attention). **Q4_0 (stock)** ran in unpatched b12568 built with `GGML_CUDA_FA_QUANTS=q4_0-q4_0;f16-f16` (native Q4_0 Flash Attention kernel). Both store K and V in Q4_0 with llama.cpp's standard rotation and use Q8_0 weights. Cumulative PPL after the first 8 WikiText-2 windows was 70.8244 for both Q4_0 builds, so Q4_0's degradation here comes from Q4_0 KV storage itself, not the patch or FP16 conversion.

**Only questions completed by both modes**

| Q4_0 → Fermion-KV | Math | Python |
|---|---:|---:|
| Q4_0 → K4/V2 | 2/10 → 10/10 | 1/6 → 3/6 |
| Q4_0 → K3/V2 | 2/10 → 10/10 | 1/6 → 4/6 |
| Q4_0 (stock) → K4/V2 | 2/8 → 8/8 | 2/6 → 5/6 |
| Q4_0 (stock) → K3/V2 | 2/9 → 8/9 | 2/6 → 5/6 |

Each row compares the same questions, with Q4_0 on the left. Some rows have very few shared answers. Each question was sampled once per configuration.

[All 200 results](results/thinking.csv)

<details>
<summary>Settings and scoring</summary>

- The context was 12,288 tokens with up to 11,776 generated tokens including reasoning. Temperature 0.6, top-p 0.95, top-k 20, min-p 0. All configurations used the same seed per question (4070–4109 in CSV order).
- Thinking was enabled for every request. The CSV records whether the server returned a separate reasoning trace. Length stops, empty responses and role labels alone count as unfinished. A nonempty answer in the wrong format counts as incorrect.
- Q4_0 hit the output cap 21 times and returned an empty response or just a role label 3 times. The server returned separate reasoning text for 28/40 responses.
- Q4_0 (stock) hit the output cap 24 times and returned an empty response or just a role label once. The server returned separate reasoning text for 29/40 responses.
- [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) supplied four integer-answer questions per level. We checked the last boxed answer, falling back to the last number only when no box was present. A symbolic answer did not earn credit for numbers in earlier equations.
- [HumanEval](https://github.com/openai/human-eval) uses the original Python tests. We stripped Markdown fences and ran generated code unchanged in an isolated offline environment. Requiring both the original tests and [EvalPlus](https://github.com/evalplus/evalplus) checks gave FP16 9/19, Q4_0 1/6, Q4_0 (stock) 2/6, K4/V2 11/20, K3/V2 10/20.

**Three-way comparison with FP16**

Among the 19 questions per task completed by FP16, K4/V2 and K3/V2, math scores were 18, 18 and 17. Python scores were 10, 12 and 12.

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
