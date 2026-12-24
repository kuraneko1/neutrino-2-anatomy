[**日本語版**](reproduce.ja.md)　·　[Contents](../README.md)　·　C

# Reproduce the results

**Terms**　[SHA-256](glossary.md#hash) · [Kernel](glossary.md#kernel) · [PTX and SASS](glossary.md#kerneltools) · [GGUF](glossary.md#gguf) · [KV cache](glossary.md#kv) · [BF16 / FP16](glossary.md#float)

Run from the repository root. The basic tests are offline. Steps that need the server weights, compiled extension or network are identified below. Use a separate Python environment for the vendor runtime if needed. The scripts use paths on the current machine.

## Inputs

The reference run used Linux x86-64, Python 3.12, fermion-research 0.3.19, PyTorch 2.16.0, NumPy 2.5.5 and tokenizers 0.23.3 for the model probe. For the comparison, the ranged downloads and aggregation were run separately from CPU extraction. The comparison wrapper runs both on one machine. Obtain [Neutrino-2 from Fermion Research](https://huggingface.co/FermionResearch/Neutrino-2) separately and review the applicable [weights license](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) and runtime terms.

## 1. Offline checks

NumPy is sufficient. Tests cover circular state extraction, metadata checks, rate totals, cache allocations and attention identities. SciPy is optional for the Lloyd–Max comparison.

```bash
python3 -m unittest discover -s tests -v
python3 tools/kv/whiten.py
python3 tools/kv/centroids.py  # optional / 任意
```

## 2. Server checkpoint

Set N2_WEIGHTS to a local file. The first command after setting the variable reads the entire file to verify the payload hashes. Compare the final SHA-256 with the input hashes at the end. The last two commands need PyTorch and NumPy. The positional path can also be supplied directly to n2.py.

```bash
export N2_WEIGHTS=/path/to/neutrino-2-server.weights
python3 tools/n2.py --verify
python3 tools/n2.py --index
python3 tools/n2.py --expert 6 gu 7
python3 tools/n2.py --expert 6 dn 7 --rotated
```

The expert arguments specify the zero-based layer, projection and expert ID. The decoder reads a slice from a rate bucket. Run the full check separately to authenticate every chunk against its recorded digest. The optional `--out` writes one new NumPy file. The tool does not export a full inference model.

## 3. CPU reference checks

These commands import the Linux vendor extension and load the compact checkpoint on CPU. Leave tokenizer.json and the exact model README.md beside the checkpoint. An updated README changes the token sequences. Compare the console output with [validation.txt](../data/validation.txt) and [kv.json](../data/kv.json). Numerical differences are possible across PyTorch or BLAS builds.

```bash
OMP_NUM_THREADS=2 python3 tools/validate.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 tools/kv/probe.py
```

## 4. Original model comparison

This step downloads selected tensor ranges. It requires requests, the same server checkpoint and the Linux extension. It uses HTTP Range requests to [Inkling-2-Mini at the pinned revision](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c). The script removes temporary tensor slices and writes weight_diff.csv and weight_diff.txt in the working directory. The checked-in copies remain under data/.

```bash
./tools/comparison/run.sh
```

## 5. Kernel inspection and figures

The optional Metal inspection uses llvmlite with LLVM 22. The arm64 host disassembly used llvm-objdump 18. For the NVIDIA kernels use cuobjdump from the CUDA toolkit. Set N2_NATIVE to the installed fermion/_neutrino2 directory. The figure script reads the committed data and regenerates all five PNGs using Matplotlib and Noto Sans CJK JP.

```bash
export N2_NATIVE=/path/to/fermion/_neutrino2
python3 tools/kv/metal.py "$N2_NATIVE/native/fermion_n2.metallib" fv51_kv_seal_blk
llvm-objdump-18 --macho -d --no-show-raw-insn "$N2_NATIVE/native/libfermion_n2.dylib"
cuobjdump -ptx "$N2_NATIVE/_gpu/native/libneutrino2_gpu.so"
cuobjdump -sass -arch sm_80 "$N2_NATIVE/_gpu/native/libneutrino2_gpu.so"
python3 tools/figures.py
```

## File size comparison

These commands fetch file metadata and the original safetensors header. They also compute the fixed-width expert estimates. Compare with [the recorded bytes](../data/baselines.json).

```bash
python3 tools/baselines.py
python3 tools/inkling.py
```

<details>
<summary>Input hashes</summary>

| Input | SHA-256 |
|---|---|
| neutrino-2-server.weights | `6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be` |
| Model card / README.md | `7d93704fec8e99d0088398d9140e0ac7926fce7aeab721004b6dd1e7f10681e2` |
| _gpu/_model (CPython 3.12) | `56a8ecf58b02944a91e1304e66a71fe827249a5013a7624e5520b1a2690eb574` |
| _gpu/_codec (CPython 3.12) | `fe30475b048fe6d39e9fb4b1a8b8bdb18d49f7429c92861761137600da5f7e52` |
| libneutrino2_gpu.so | `e270394e684eaf9ff3fbaeb1d987710b46fc45a73bc2e74ede849a0b38f740d5` |
| fermion_n2.metallib | `93a3d48fd3a5e5af53f476c6b209f8107dac8de44eb4735339b12d38187457e4` |
| libfermion_n2.dylib | `e5c48e9027f786d51c19fb844263a4bceab93dd27f08a98578914a9c244bd091` |

</details>

---

[Contents](../README.md)　·　[Glossary](glossary.md)
