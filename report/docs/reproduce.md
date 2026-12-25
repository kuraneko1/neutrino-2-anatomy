[**日本語版**](reproduce.ja.md)　·　[Contents](../README.md)　·　C

# Reproduce the results

**Terms**　[Revision](glossary.md#pin) · [HTTP Range](glossary.md#range) · [SHA-256](glossary.md#hash) · [Kernel](glossary.md#kernel) · [PTX and SASS](glossary.md#kerneltools) · [GGUF](glossary.md#gguf) · [KV cache](glossary.md#kv)

From the repository root, run `cd report` first. Use the same activated Python environment and shell throughout. Sections 1 and 2 need no model files.

## 1. Offline tests

Use Python 3.12 and NumPy. The tests finish with `OK`. The optional centroid check also needs SciPy.

```bash
mkdir -p scratch
python3 -m unittest discover -s tests -v
python3 tools/kv/whiten.py
```

Optional · `python3 tools/kv/centroids.py`

## 2. File sizes and rounding

Standard Python downloads [GGUF](glossary.md#gguf) metadata and only the first 148,416 bytes of the Inkling checkpoint. Both comparisons should be silent. [Sizes and examples](../data/baselines.json) · [Inkling counts](../data/inkling.json)

```bash
python3 tools/baselines.py > scratch/baselines.json
diff -u data/baselines.json scratch/baselines.json
python3 tools/inkling.py > scratch/inkling.json
diff -u data/inkling.json scratch/inkling.json
```

## 3. Pin the model inputs

Use the [original experiment snapshot](https://huggingface.co/FermionResearch/Neutrino-2/tree/e87d1b65e4c7826f1b94d3e6a7d904edee421da0) from Fermion Research. Its README supplies the text for the KV probe. The current model card can change. Keep `README.md` and `tokenizer.json` beside the server file. Review the [model terms](https://huggingface.co/FermionResearch/Neutrino-2/blob/e87d1b65e4c7826f1b94d3e6a7d904edee421da0/LICENSE.md) and the separate runtime terms.

<details>
<summary>Download just these three files with huggingface_hub · 4.8 GB</summary>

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

Replace the directory below with the printed snapshot path or an existing local directory. Export it again in each new shell. The first check covers the two companion files. The second reads all weights and verifies every chunk.

```bash
export N2_WEIGHTS=/absolute/path/to/neutrino-2-server.weights
python3 tools/kv/inputs.py "$N2_WEIGHTS"
python3 tools/n2.py --verify > scratch/analysis.json
diff -u data/analysis.json scratch/analysis.json
python3 tools/n2.py --rates-csv > scratch/expert_rates.csv
diff -u data/expert_rates.csv scratch/expert_rates.csv
```

The [heatmap CSV](../data/expert_rates.csv) comes from the 48 rate arrays. The reader checks each array’s digest and divides each byte by four to get code bits per weight. Regenerate the PNGs in step 7.

## 4. Decode one expert

NumPy and PyTorch suffice. The arguments select layer, projection and expert ID. `--rotated` skips the inverse rotation. A partial read skips the full bucket hash, so verify separately.

```bash
python3 tools/n2.py --expert 6 gu 7
python3 tools/n2.py --expert 6 dn 7 --rotated
python3 tools/n2.py --index > scratch/index.json
```

Add `--out scratch/gu.npy` to the first command to save a new FP32 matrix. Existing files are protected.

## 5. CPU reference checks

Steps 5 and 6 need the Linux x86-64 extension for CPython 3.12. The reference run used the versions below. The probe checks its two companion files before loading weights. [CPU checks](../data/validation.txt) · [Layer 0](../data/kv.json)

```bash
python3 -m pip install fermion-research==0.3.19 tokenizers==0.23.3 torch==2.16.0 numpy==2.5.5 requests
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python3 tools/validate.py > scratch/validation.txt
diff -u data/validation.txt scratch/validation.txt
python3 tools/kv/probe.py > scratch/kv.json
diff -u data/kv.json scratch/kv.json
```

Floating-point output may vary across PyTorch or BLAS builds.

## 6. Compare against Inkling

Keep `N2_WEIGHTS` exported. The script requests selected byte ranges from [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c), removes temporary slices and overwrites two result files in the working directory. Run it inside scratch to keep the outputs separate.

```bash
(cd scratch && ../tools/comparison/run.sh)
diff -u data/weight_diff.csv scratch/weight_diff.csv
diff -u data/weight_diff.txt scratch/weight_diff.txt
```

## 7. Optional tools

Run `python3 tools/figures.py` to overwrite the PNGs using the recorded JSON and CSV data with Matplotlib. Install Noto Sans CJK JP for Japanese labels.

<details>
<summary>Inspect the binaries without executing their kernels</summary>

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
<summary>Input hashes</summary>

| Input | SHA-256 |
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

[Contents](../README.md) · [Glossary →](glossary.md)
