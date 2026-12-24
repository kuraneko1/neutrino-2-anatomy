[**日本語版**](compare.ja.md)　·　[Contents](../README.md)　·　01

# What four bits can buy

**Terms**　[Weight](glossary.md#weight) · [Quantization](glossary.md#quant) · [bpw](glossary.md#bpw) · [INT4 and NF4](glossary.md#formats) · [Scalar code](glossary.md#scalar) · [Vector code](glossary.md#vector) · [Scale](glossary.md#scale) · [GGUF](glossary.md#gguf) · [GPTQ / QTIP](glossary.md#method) · [Expert](glossary.md#expert)

Take **four weights**. Ordinary INT4 spends four bits on each, for 16 bits total. Neutrino-2 can spend just four fresh bits on the entire group. It gets away with this by restricting which group can follow the previous one.

| Representation | What the code selects | Bits for 4 weights¹ |
|---|---|---:|
| BF16 | A floating-point number per weight | 64 |
| Uniform INT4 | One of 16 evenly spaced levels per weight | 16 |
| [NF4](https://arxiv.org/abs/2305.14314) | One of 16 unevenly spaced levels per weight | 16 |
| Uniform INT2 | One of four levels per weight | 8 |
| [QuIP# E8P](https://proceedings.mlr.press/v235/tseng24a.html) | One 16-bit choice for eight weights | 8 |
| Binary signs | Positive or negative per weight | 4 |
| [QTIP HYB](https://github.com/Cornell-RelaxML/qtip) | Overlapping windows returning pairs | 8 / 12 / 16 |
| **Neutrino-2 experts** | Overlapping windows returning groups of four | **4 / 5 / 6 / 7 / 8** |

¹ Payload normalized to four weights. Excludes scales, tables and padding. QTIP numbers describe the published example kernels. [GPTQ](https://arxiv.org/abs/2210.17323) is a way to choose codes while accounting for rounding error. It can target INT4.

## Equal space does not mean equal choices

Four binary signs allow 16 sign patterns at one common magnitude. At its lowest rate Neutrino-2 also has **16 possible next steps**. Each step selects four values that can have different magnitudes. The previous bits determine which 16 table entries are available.

## A controlled size comparison

Keep the same 24,461,180,928 expert weights. Give each fixed-width format one 16-bit scale per 128 weights. This adds **0.125 bits per weight**. The Neutrino-2 row uses its actual scales and rate arrays.

| Expert storage | GB | Basis |
|---|---:|---|
| INT4 | 12.61 | Calculated |
| INT3 | 9.56 | Calculated |
| INT2 | 6.50 | Calculated |
| **Neutrino-2** | **4.12** | File inventory |
| Binary signs | 3.44 | Calculated |

The binary option is smaller. Choosing between them requires quality and speed tests. These calculations exclude the shared 4 KiB expert table and all non-expert data. [Inputs and bytes](../data/baselines.json) · [Formula](../tools/baselines.py)

## Files you can download

[ggml-org](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af) lists 52.23 GB for BF16 and 27.82 GB for Q8_0. Its NVFP4 and IQ4_NL files are both 17.63 GB. They use four-bit experts in layers 0–19 and keep other large matrices at higher precision. The vision projector is separate. Neutrino-2’s 4.80 GB file uses its own runtime. These are package sizes with different contents and precision policies.

---

[Contents](../README.md)　·　[Where the savings come from →](size.md)
