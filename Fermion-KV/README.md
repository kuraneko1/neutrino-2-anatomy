[**日本語版を読む →**](README.ja.md) · [Top](../README.md) · [Analysis report](../report/README.md)

# Fermion-KV

An **unofficial experimental port** of the KV cache compression scheme used in Fermion Research’s Neutrino-2 to other models. No weight re-quantization or fine-tuning is required.

[llama.cpp](#llama) · [PyTorch](#python) · [How it works](#method) · [Results](#results) · [Why Q4_0 breaks](#why-q4)

<a name="llama"></a>
## Use with llama.cpp

[llama.cpp.patch](llama.cpp.patch) is a single patch file targeting [llama.cpp b12568](https://github.com/ggml-org/llama.cpp/tree/b12568). The example targets Linux on an RTX 4070 (`sm_89`); adjust `89` for your GPU and point `MODEL` at your GGUF.

```bash
git clone --depth 1 --branch b12568 https://github.com/ggml-org/llama.cpp.git scratch/llama.cpp
git -C scratch/llama.cpp apply - < Fermion-KV/llama.cpp.patch
cmake -S scratch/llama.cpp -B scratch/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_UI=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build scratch/build --target llama-server -j 4
export MODEL=/path/to/model.gguf
FERMION_KV=42 scratch/build/bin/llama-server -m "$MODEL" \
  -ngl 99 -fa on -np 1 -c 40960 -b 256 -ub 128 \
  --no-context-shift --host 127.0.0.1 --port 8080
```

`FERMION_KV=42` selects **4-bit keys and 2-bit values** (recommended for long reasoning and long contexts). Each digit can be 2, 3, or 4. Set `FERMION_KV=off` to disable. Leave standard `-ctk` and `-ctv` at default FP16.

**Environment variables**

| Variable | Default | Description |
|---|---|---|
| `FERMION_KV` | `off` | Two digits `KV` from `2`–`4`, e.g. `42` (K4/V2) or `32` (K3/V2) |
| `FERMION_KV_FUSED` | `1` | Fused Split-K decode attention directly over packed KV (`0` falls back to FP16 expansion) |
| `FERMION_KV_HOLD` | `64` | Unsealed tail guard tokens (`8`–`128`) protecting speculative rollback across block boundaries |
| `FERMION_KV_DRAFT` | `off` | Draft model policy under speculative decoding (`off` / `auto` / `target` / `32` etc.) |
| `FERMION_KV_ALPHA` | `1.0` | Channel whitening exponent (`0.5` or `sqrt` enables `√σ` whitening) |

### Model compatibility and caveats

Eligibility is determined from layer geometry and capabilities rather than a hardcoded model whitelist.

- **Expected to work:** Standard causal full-attention models such as Llama 3, Qwen 2 / 2.5 / 3 (including MoE), Mistral, and Phi. On ISWA (e.g., Gemma 2 / 3) and hybrid (e.g., Qwen 3.5) models, Fermion-KV applies only to full-attention layers while SWA and recurrent/SSM layers stay on standard caches.
- **Requirements:** NVIDIA GPU with full CUDA offload (e.g., `-ngl 99`, `-fa on`, default FP16 `-ctk`/`-ctv`), equal K/V head dimensions (`64`, `128`, or `256`), at most 256 KV heads, and 128-aligned per-stream context capacity up to 1,048,576 tokens.
- **Supported server features:** Prompt caching (`--cache-prompt`), RAM prompt cache (`--cache-ram`), context checkpoints (`--ctx-checkpoints`), parallel slots (`-np > 1`, dedicated streams), and linear speculative decoding (`ngram-*`, `draft-simple`, etc.).
- **Not supported:**
  - **Backends:** CPU-only, Apple Silicon (Metal), and AMD (ROCm) are not supported by the llama.cpp patch (the PyTorch port is separate).
  - **Architectures:** MLA models (DeepSeek-V2 / V3 / R1, etc.), KV layer reuse (YOCO-style), explicit `kq_b` (e.g., ALiBi), mismatched K/V head dimensions, and specialized sparse / direct-injection paths (MiniMax-M3, Qwen4Exp, DFlash, chained MTP).
  - **Runtime features:** Context shifting (`--no-context-shift` is required) and multi-branch tree drafting.
- **Benchmark scope caveat:** Full thinking-on and 32K long-context PPL benchmarks have only been measured on **`Qwen3-0.6B Q8_0`**. Degradation may vary on other model families or larger scales; start with `FERMION_KV=42` (K4/V2) on untested models.

<a name="python"></a>
## Try in PyTorch

Runs without downloading a model.

```bash
python3 -m pip install ./Fermion-KV
python3 -m fermion_kv.demo
```

<details>
<summary>Embed in your own model</summary>

Create one cache per layer and pass post-RoPE K and V with axes `[batch, kv_heads, tokens, head_dim]`.

```python
import torch
from fermion_kv import PackedLayer

layer = PackedLayer(layer=0, key_bits=4, value_bits=2)
k, v = torch.randn(2, 1, 8, 512, 128, dtype=torch.float16)
with torch.inference_mode():
    layer.update(k, v)
    keys, values = layer.update(k[:, :, :1], v[:, :, :1])
print(keys.shape, layer.nbytes)
```

For Transformers 5.27.1 (`python3 -m pip install './Fermion-KV[hf]'`):

```python
import torch
from fermion_kv.hf import make_cache

cache = make_cache(model.config, key_bits=4, value_bits=2)
with torch.inference_mode():
    result = model(input_ids=input_ids, cache=cache, use_cache=True)
    token = result.logits[:, -1:].argmax(-1)
    result = model(input_ids=token, cache=cache, use_cache=True)
```

Intended for fixed-batch sequential inference (no beam reorder, training, or offload). Python `PackedLayer` defaults to `hold=8` (whereas the CUDA patch defaults to `FERMION_KV_HOLD=64`). `nbytes` reports persistent tensor storage.

</details>

<a name="method"></a>
## How it works

1. Keep the first 4 tokens and an unsealed tail guard in FP16. Once a 128-token block is complete and `hold` further tokens have passed, seal it.
2. Subtract each channel's block mean and divide by its standard deviation (per-channel whitening), equalizing massive outlier channels before quantization.
3. Normalize each token's RMS and apply a deterministic signed Hadamard rotation (keyed by layer and KV head) to spread energy evenly.
4. Quantize to 4, 8, or 16 nonuniform levels, pack into bit planes, and store one gain scalar per token.
5. During decode, a fused Split-K kernel attends directly over compressed blocks (prefill expands into transient scratch for Flash Attention).

Metadata overhead per sealed coordinate is `32 / block_length + 16 / head_dim` bits — **4.375 / 2.375 bits** for K4/V2 and **3.375 / 2.375 bits** for K3/V2 at width 128. The equations document below records the original Metal one-pass formula; this port (CUDA and PyTorch) uses centered two-pass variance to prevent cancellation on large-offset channels.

[PyTorch source](fermion_kv/codec.py) · [CUDA patch](llama.cpp.patch) · [Original Metal equations](../report/docs/kv.md)

<a name="results"></a>
<a name="thinking"></a>
## Qwen3-0.6B results (RTX 4070, thinking on)

Weights are fixed to [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a); only the KV cache format changes. All runs were measured on the same RTX 4070 (all 8 thinking modes ran full-GPU). Native KV modes (`FP16`, `Q8_0`, `K=FP16 / V=Q4_0`, `Q5_0`, `Q4_1`, `Q4_0`) ran on unpatched llama.cpp b12568.

### 1. Math and Python with thinking on (32,768 max output tokens)

![Thinking-on comparison](results/thinking.png)

| KV format | Persistent KV (40,960 ctx) | Math (MATH-500) | Math unfinished | Python (HumanEval) | Python unfinished | EvalPlus |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 4,480.00 MiB | 19/20 (95.0%) | 0 | 10/19 (52.6%) | 1 | 9/19 |
| Q8_0 | 2,380.00 MiB | 16/20 (80.0%) | 0 | 14/20 (70.0%) | 0 | 12/20 |
| K=FP16 / V=Q4_0 | 2,870.00 MiB | 19/20 (95.0%) | 0 | 11/20 (55.0%) | 0 | 9/20 |
| Q5_0 (native 5-bit) | 1,540.00 MiB | 19/20 (95.0%) | 0 | 11/19 (57.9%) | 1 | 10/19 |
| Q4_1 (native 4-bit min/max) | 1,400.00 MiB | 14/19 (73.7%) | 1 | 7/18 (38.9%) | 2 | 6/18 |
| Q4_0 (native 4-bit) | 1,260.00 MiB | 2/9 (22.2%) | 11 | 2/7 (28.6%) | 13 | 2/7 |
| **K4/V2 (Fermion-KV)** | **961.19 MiB** | **19/20 (95.0%)** | **0** | **13/20 (65.0%)** | **0** | **11/20** |
| **K3/V2 (Fermion-KV)** | **821.19 MiB** | **18/20 (90.0%)** | **0** | **12/20 (60.0%)** | **0** | **10/20** |

- Scores are correct / completed; unfinished responses (32,768 length cap, empty output, or role label only) are excluded from the denominator. Each task was sampled once, so 1–2 question differences lie within sampling noise.
- **`Q5_0` (1,540 MiB) is the smallest native KV format that stays reliable here.** `Q4_1` (1,400 MiB) finishes most tasks but drops clearly in accuracy, and `Q4_0` (1,260 MiB) fails to finish over half the problems.
- **`K4/V2` (961 MiB) uses 38% less KV memory than `Q5_0` (−78.5% vs FP16)** with zero unfinished responses, 19/20 math, and 13/20 Python.

[All 320 graded responses (CSV)](results/thinking.csv)

### 2. Long-context Perplexity (WikiText-2, RTX 4070)

| KV format | PPL (32K window, positions 16K–32K) | vs FP16 | PPL (4K window, 73 chunks) | vs FP16 |
|---|---:|---:|---:|---:|
| FP16 | 18.0478 | — | 17.5432 | — |
| Q8_0 | 18.0536 | +0.03% | 17.5461 | +0.02% |
| K=FP16 / V=Q4_0 | 18.0554 | +0.04% | 17.5785 | +0.20% |
| **K4/V2 (Fermion-KV)** | **18.1644** | **+0.65%** | **17.6913** | **+0.84%** |
| Q5_0 (native 5-bit) | 18.4771 | +2.38% | 18.0241 | +2.74% |
| K3/V2 (Fermion-KV) | 18.8566 | +4.48% | 17.8018 | +1.47% |
| Q4_1 (native 4-bit min/max) | 33.8557 | +87.59% | 31.4668 | +79.37% |
| Q4_0 (native 4-bit) | 104.2047 | +477.38% | 86.7996 | +394.78% |

- **32K window (`-c 32768`)**: scored on the second half (zero-based positions 16,385–32,767; 9 windows, 147,447 tokens), so every prediction attends over at least 16K preceding tokens.
- **`K4/V2` cuts 32K PPL degradation to roughly a quarter of `Q5_0` (+0.65% vs +2.38%) while using 37% less memory at 32K (38% less at 40,960 ctx).** `K3/V2` widens from +1.47% (4K) to +4.48% (32K), making `K4/V2` the safer choice for long contexts.

<a name="why-q4"></a>
### 3. Why native `Q4_0` breaks so badly (causal verification)

The collapse of `Q4_0` is not a CUDA or Flash Attention bug (it reproduces on CPU and with `-fa off` for `K=Q4_0 / V=FP16`). It is caused by the interaction between **massive key outlier channels in the earliest layers of Qwen3-0.6B** and **`Q4_0`'s quantization grid**:

1. **Keys account for most of the degradation (Value-only impact is minor)**
   - `K=FP16 / V=Q4_0` stays at **+0.04%** 32K PPL, **+0.20%** 4K PPL, and **19/20** thinking math, whereas quantizing Keys alone drops 4K PPL to `82.40`.
   - Measuring the actual tensors shows Value channels vary by at most **2.5–3.7×** (max/median RMS), whereas Layer 0 Keys average **157×** across the 8 heads (up to **224×** in head 2: `291` vs median `1.3`), with **90–97%** of the energy coming from a constant cross-token DC offset.
2. **A single layer — Layer 0 Keys — drives almost the entire collapse**
   - Because native `Q4_0` does neither per-channel mean subtraction nor variance equalization, the quantization step size is stretched by the outlier channels, leaving **37% of Layer 0 channels with quantization noise larger than their signal**.
   - In addition, `Q4_0`'s 16 levels are asymmetric (`-8` to `+7`). After Hadamard rotation spreads the outlier symmetrically to both ends of each 32-element block, the `+7` side clips every token.

Direct causal ablations using diagnostic builds derived from llama.cpp b12568 (per-layer K cache type override and `Q4_0` scale `d = amax / 7`; RTX 4070, WikiText-2 4K window, all 73 chunks, Values fixed at FP16):

| Key configuration (Values = FP16) | PPL (73 chunks) | vs FP16 | Takeaway |
|---|---:|---:|---|
| All 28 layers FP16 (baseline) | 17.5432 | — | Baseline |
| All 28 layers Key = `Q4_0` (native) | 82.3969 | +369.7% | Collapse |
| All 28 layers Key = `Q4_0`, rotation OFF | 152.8622 | +771.3% | Worse without native Hadamard |
| **Layer 0 FP16 only** (layers 1–27 `Q4_0`) | **18.9367** | **+7.9%** | **Keeping just 1 layer in FP16 recovers almost everything** |
| Layers 0–5 FP16 (layers 6–27 `Q4_0`) | 18.4146 | +5.0% | Early 6 layers account for nearly all loss |
| **Layer 0 `Q4_0` only** (layers 1–27 FP16) | **67.0665** | **+282.3%** | **Quantizing just 1 layer collapses PPL** |
| Layers 0–5 `Q4_0` only (layers 6–27 FP16) | 83.0280 | +373.3% | Matches all-layer `Q4_0` collapse |
| All 28 layers `Q4_0`, no `+7` clip (`d = amax / 7`) | 54.7466 | +212.1% | Eliminating one-sided clipping cuts loss despite 14% coarser step |

**Why Fermion-KV holds up at 3–4 bits**: subtracting per-channel means and dividing by per-channel standard deviations equalizes all 128 channels before rotation and nonuniform quantization, preventing outlier channels from drowning normal ones (median per-channel noise/signal ratio in Layer 0 drops from `0.88` under native `Q4_0` to a uniform `0.18` across all 28 layers under Fermion-KV `K3`).

<details>
<summary>Settings and scoring</summary>

- **Hardware**: RTX 4070 (12 GB, `sm_89`), CUDA 12.9, [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a). All 8 thinking modes ran full-GPU (`-ngl 99 -fa on`). Native `Q4_0` used unpatched b12568 with its dedicated `q4_0-q4_0` Flash Attention kernel (`GGML_CUDA_FA_QUANTS=q4_0-q4_0;f16-f16`, no fallback warnings).
- **Thinking setup & patch revision**: `-c 40960`, max output `32,768` tokens including reasoning, `--reasoning on --reasoning-format deepseek`, temperature 0.6, top-p 0.95, top-k 20, min-p 0, seeds 4070–4109 (shared across all modes, no prompt cache). The Fermion-KV thinking and PPL tables (`K4/V2` 961.19 MiB, `K3/V2` 821.19 MiB) were measured on the earlier patch matching commit `b13d068` (FP16 expansion, one-pass variance, `hold=8`). The published patch upgrades to fused decode, centered two-pass variance, and default `FERMION_KV_HOLD=64` (~12.3 MiB larger tail guard at 40,960 ctx; set `FERMION_KV_HOLD=8` for the smaller footprint), with fused vs expanded 8-chunk PPL verified identical to 4 decimal places.
- **[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)**: 4 integer-answer problems per difficulty (20 total); balanced-brace `\boxed{...}` extraction (falling back to the last number only when no box exists).
- **[HumanEval](https://github.com/openai/human-eval)**: 20 tasks; Markdown fences stripped and run in an isolated sandbox against both standard and [EvalPlus](https://github.com/evalplus/evalplus) tests.
- **PPL**: [WikiText-2 raw](https://huggingface.co/datasets/ggml-org/ci/blob/main/wikitext-2-raw-v1.zip); 32K windows (`-c 32768`, 9 windows, zero-based positions 16,385–32,767, 147,447 tokens) and 4K windows (`-c 4096`, 73 windows, 149,431 tokens). For the 32K window, modes exceeding 2.4 GiB free VRAM during the earlier resident-server run (`FP16`, `Q8_0`, `K=FP16 / V=Q4_0`) placed KV in host RAM (`-nkvo`, verified identical to full-GPU to 4 decimal places over 2 chunks).

</details>

<details>
<summary>Run the tests</summary>

```bash
python3 -m pip install numpy ./Fermion-KV
python3 -m unittest discover -s Fermion-KV/tests -v
python3 Fermion-KV/tests/test_cuda.py
# Live smoke check against a running patched server:
python3 Fermion-KV/tests/smoke.py --port 8080
```

`test_cuda.py` verifies 18 cases across three fixed `(head_dim, hold)` pairs — `(64,8)`, `(128,64)`, `(256,128)` — × 3 bit widths (2/3/4) × 2 `alpha` settings (1.0/0.5), plus asymmetric `K4/V2` & `K3/V2` GQA fused attention and long-rollback (`800 → 150 → 196`) zero-double-quantization regression checks.

</details>

The [MIT License](LICENSE) covers the implementation in this directory; no models or vendor binaries are included.
