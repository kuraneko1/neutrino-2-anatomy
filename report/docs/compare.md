[**日本語版**](compare.ja.md)　·　[Contents](../README.md)　·　01

# How does this differ from INT4?

**Terms**　[Weight](glossary.md#weight) · [Quantization](glossary.md#quant) · [Scalar](glossary.md#scalar) · [Vector](glossary.md#vector) · [INT4 and NF4](glossary.md#formats) · [Scale](glossary.md#scale) · [Trellis](glossary.md#trellis)

[INT4](glossary.md#formats) spends **16 bits on [four weights](glossary.md#weight)**. At its lowest rate Neutrino-2 spends **four new bits for all four**. The difference is what each code chooses.

## Rounding one number at a time

| Method | Bits for four | First | Second | Third | Fourth |
|---|---:|---:|---:|---:|---:|
| Input | — | 0.10 | −0.12 | 0.95 | −1.05 |
| INT4 | 16 | 0.07 | −0.07 | 0.91 | −1.05 |
| [NF4](https://arxiv.org/pdf/2305.14314#page=24) | 16 | 0.084 | −0.096 | 1.05 | −1.05 |
| INT2 | 8 | 0.35 | −0.35 | 1.05 | −1.05 |
| Sign only | 4 | 0.555 | −0.555 | 0.555 | −0.555 |

Here INT4 and INT2 space their levels evenly from −1.05 to +1.05. NF4 places more levels near zero and uses 1.05 as the scale. NF4 keeps 0.10 closer to the input. At 0.95 its error is 0.10 versus 0.04 for INT4. Sign codes share one magnitude, the mean absolute value. [Reproduce these examples](../tools/baselines.py).

## Choosing numbers together

| Format | Values per lookup | Code bits per four weights |
|---|---:|---:|
| [QuIP# E8P](https://proceedings.mlr.press/v235/tseng24a.html) | 8 | 8 |
| [QTIP HYB reference kernels](https://github.com/Cornell-RelaxML/qtip) | 2 | 8 / 12 / 16 |
| **Neutrino-2 experts** | **4** | **4 / 5 / 6 / 7 / 8** |

Four sign bits give a fixed set of 16 patterns. Neutrino-2 at four bits per step also has **16 choices**, but the previous bits determine *which* 16 rows of a 65,536-row table are available. Each row can contain four different magnitudes. [See the moving window](trellis.md).

The tables above count codes only. [GPTQ](glossary.md#method) ([paper](https://arxiv.org/abs/2210.17323)) describes how to choose codes while accounting for error. It can produce INT4 weights.

## Expert storage including scales

This comparison holds the number of expert weights fixed at 24.46 billion. INT4 and NF4 both need **12.23 GB** of codes. The difference below comes from how often and how precisely we store their scales.

![Expert storage including metadata. INT4 12.61 GB, NF4 13.76 GB, INT2 6.50 GB, Neutrino-2 4.12 GB and sign only 3.44 GB.](../figures/expert-size.png)

<details>
<summary>Codes and scale assumptions</summary>

| Method | Codes | With scales | Scale assumption |
|---|---:|---:|---|
| INT4 | 12.23 GB | 12.61 GB | 16 bits per 128 |
| NF4 | 12.23 GB | 13.76 GB | 32 bits per 64 |
| INT2 | 6.12 GB | 6.50 GB | 16 bits per 128 |
| **Neutrino-2** | **4.09 GB** | **4.12 GB** | Actual scales and rate bytes |
| Sign only | 3.06 GB | 3.44 GB | 16 bits per 128 |

</details>

Only Neutrino-2 is measured. The estimates use one 16-bit scale per 128 weights except NF4, which uses 32 bits per 64. Shared tables and separate zero points are excluded. These sizes cannot predict accuracy or speed. [Byte counts](../data/baselines.json)

<details>
<summary>Why two 4-bit GGUF files both take 17.63 GB</summary>

[ggml-org](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/0bdc580634ceac4c4d921f452777bf44228de9af/README.md) uses NVFP4 or IQ4_NL for experts in layers 0–19 and Q8_0 for the remaining large matrices. The BF16 download widens already quantized experts. This cannot restore the original precision. The vision projector is separate.

</details>

---

[Contents](../README.md) · [What does 10.87× mean? →](size.md)
