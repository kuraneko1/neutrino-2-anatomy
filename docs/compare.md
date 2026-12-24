[**日本語版**](compare.ja.md)　·　[Contents](../README.md)　·　01

# What four bits can buy

**Terms**　[Weight](glossary.md#weight) · [Quantization](glossary.md#quant) · [bpw](glossary.md#bpw) · [INT4 and NF4](glossary.md#formats) · [Scalar code](glossary.md#scalar) · [Vector code](glossary.md#vector) · [Scale](glossary.md#scale) · [GGUF](glossary.md#gguf) · [Trellis](glossary.md#trellis) · [GPTQ / QTIP](glossary.md#method) · [Expert](glossary.md#expert)

INT4 spends **16 bits on four weights**. At its lowest rate Neutrino-2 spends **four new bits for all four**. The difference is what each code chooses.

## Rounding one number at a time

| Method | Bits for four | First | Second | Third | Fourth |
|---|---:|---:|---:|---:|---:|
| Input | — | 0.10 | −0.12 | 0.95 | −1.05 |
| INT4 | 16 | 0.07 | −0.07 | 0.91 | −1.05 |
| [NF4](https://arxiv.org/pdf/2305.14314#page=24) | 16 | 0.084 | −0.096 | 1.05 | −1.05 |
| INT2 | 8 | 0.35 | −0.35 | 1.05 | −1.05 |
| Sign only | 4 | 0.555 | −0.555 | 0.555 | −0.555 |

Here INT4 and INT2 space their levels evenly from −1.05 to +1.05. NF4 places more levels near zero and uses 1.05 as the scale. It preserves 0.10 better than INT4 but moves 0.95 further. Sign codes share one magnitude, the mean absolute value. [Reproduce these examples](../tools/baselines.py).

## Choosing numbers together

| Format | Values per lookup | Code bits per four weights |
|---|---:|---:|
| [QuIP# E8P](https://proceedings.mlr.press/v235/tseng24a.html) | 8 | 8 |
| [QTIP HYB reference kernels](https://github.com/Cornell-RelaxML/qtip) | 2 | 8 / 12 / 16 |
| **Neutrino-2 experts** | **4** | **4 / 5 / 6 / 7 / 8** |

Four sign bits give a fixed set of 16 patterns. Neutrino-2 at four bits per step also has **16 choices**, but the previous bits determine *which* 16 rows of a 65,536-row table are available. Each row can contain four different magnitudes. [See the moving window](trellis.md).

The tables above count codes only. [GPTQ](https://arxiv.org/abs/2210.17323) describes how to choose codes while accounting for error. It can produce INT4 weights.

## Expert storage including scales

For the same 24,461,180,928 expert weights, a scale shared over 128 weights costs 0.125 extra bits per weight if stored in 16 bits.

| Method | Codes | With scales | Scale assumption |
|---|---:|---:|---|
| INT4 | 12.23 GB | 12.61 GB | 16 bits per 128 |
| NF4 | 12.23 GB | 13.76 GB | 32 bits per 64 |
| INT2 | 6.12 GB | 6.50 GB | 16 bits per 128 |
| **Neutrino-2** | **4.09 GB** | **4.12 GB** | Actual scales and rate bytes |
| Sign only | 3.06 GB | 3.44 GB | 16 bits per 128 |

Only Neutrino-2 is measured. All other rows are estimates with the stated scales and no separate zero points. Shared tables are excluded. Binary signs cost less here. No head-to-head accuracy or speed test was run. [Byte counts](../data/baselines.json)

<details>
<summary>Why two 4-bit GGUF files both take 17.63 GB</summary>

[ggml-org](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/0bdc580634ceac4c4d921f452777bf44228de9af/README.md) uses NVFP4 or IQ4_NL for experts in layers 0–19 and Q8_0 for the remaining large matrices. The BF16 download widens already quantized experts. This cannot restore the original precision. The vision projector is separate.

</details>

---

[Contents](../README.md)　·　[Where the savings come from →](size.md)
