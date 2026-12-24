[**日本語版**](glossary.ja.md)　·　[Contents](../README.md)　·　D

# Glossary

<a name="weight"></a>

### Weight

A number the model stores to control how strongly one signal affects another. The same number can be used many times.

<a name="quant"></a>

### Quantization

Replace a precise number or group of numbers with a choice from a smaller set. A scale converts the choice back to the original units.

<a name="bpw"></a>

### Bits per weight

Divide the number of bits by the number of weights. Ten bits for eight weights means 1.25 bits per weight. Check whether scales and tables are included.

<a name="scalar"></a>

### Scalar code

One code chooses one value. With a shared scale, the same code can mean different numbers in different groups.

<a name="scale"></a>

### Scale

A multiplier shared by a group. With a scale of 0.1, integer 3 represents 0.3. The multiplier also takes space.

<a name="vector"></a>

### Vector code

One code chooses several numbers together, for example a row of eight values in a table.

<a name="formats"></a>

### INT4 and NF4

Both use four bits for a number. A uniform INT4 grid has equal gaps. NF4 uses unequal gaps chosen for a bell-shaped distribution. INT2 allows up to four choices.

<a name="float"></a>

### BF16 and FP16

Two ways to store a floating-point number in 16 bits. BF16 covers a wider range. FP16 gives finer steps around 1.

<a name="gguf"></a>

### GGUF

A file format for models. A single file can use different precision for different matrices. Q8_0 is a block format with eight-bit codes and a shared scale. NVFP4 uses four-bit floating-point codes. IQ4_NL uses a nonuniform four-bit table.

<a name="expert"></a>

### Expert and MoE

An expert is one of several alternative networks inside a layer. A router selects a few for each token. MoE means mixture of experts. All alternatives still need storage.

<a name="gu"></a>

### GU and Down

Gate controls which features pass through. Up supplies the features. GU stores those two matrices together. Down maps their combined result back to the model width.

<a name="loop"></a>

### Layer and pass

A layer is one processing stage. A pass is a visit to it. Three visits reuse the weights but can produce three different histories.

<a name="token"></a>

### Token and context

A token is a piece of input or output such as part of a word. The context window limits how many such pieces can be used together.

<a name="trellis"></a>

### Trellis

A set of allowed paths through successive table choices. Here the next index keeps some bits from the current one. Keeping 12 bits leaves only 16 possible next indices when four fresh bits arrive.

<a name="state"></a>

### State and codebook

The state is the current 16-bit window. A codebook maps it to a group of numbers. The decoder can read each window directly from the stored bits.

<a name="tile"></a>

### Tile and tail-biting

A tile is an independently stored run of 576 weights here. At the first step, missing bits come from the end of the same tile. This wraparound is called tail-biting.

<a name="rotation"></a>

### Hadamard rotation

A reversible mix of coordinates using sums, differences and signs. It can spread an unusually large value across many coordinates before rounding.

<a name="attention"></a>

### Attention

A query scores earlier keys. The scores determine how much each corresponding value contributes to the output. Each head performs one such lookup.

<a name="kv"></a>

### KV cache

Stored keys and values for past tokens. A key helps decide where to look. A value supplies the information retrieved. A sliding window limits the search to recent tokens.

<a name="channel"></a>

### Channel and block

Write one token per row. A column tracks one coordinate across tokens. That column is a channel. A block groups neighboring rows.

<a name="sigma"></a>

### Standard deviation

A measure of spread around the mean. Dividing by σ equalizes the spread of channels. Dividing by √σ makes a gentler adjustment.

<a name="norm"></a>

### RMS and norm matching

RMS is the square root of the mean of squared entries. For a fixed width it tracks vector length. Norm matching adjusts a multiplier to restore that length after rounding in the transformed space.

<a name="error"></a>

### Relative L2 error

Take the length of the difference between two arrays and divide by the length of the reference array. A 5% error here does not imply a 5% drop in answer accuracy.

<a name="training"></a>

### QAT and distillation

Quantization-aware training updates parameters while modeling rounding. Distillation trains a model to imitate a teacher. A checkpoint alone cannot identify either procedure.

<a name="router"></a>

### Router and bias

The router scores experts. A bias adds an offset to a score. Matching biases only tells us about those offsets.

<a name="sink"></a>

### Attention sink

Here a learned projection supplies an extra score that can absorb attention mass. It is separate from retaining a few initial tokens in the KV cache.

<a name="rank"></a>

### Low-rank correction

Two narrow matrices can approximate the error in a large matrix. Rank 32 means their product uses a shared inner dimension of 32.

<a name="kernel"></a>

### Kernel and AIR

A kernel is a function executed on the GPU. Apple IR (AIR) is an intermediate representation of a Metal program. It reveals operations before hardware execution.

<a name="hash"></a>

### SHA-256

A 64-digit hexadecimal fingerprint. Compare it with a trusted reference to check that you analyzed the same file.

<a name="softmax"></a>

### Softmax

Turns scores into positive proportions that sum to one. Shifting every score by the same amount leaves them unchanged. Shifting just one block changes its share.

<a name="method"></a>

### GPTQ and QTIP

GPTQ uses examples to estimate which rounding errors affect a layer’s output. QTIP uses overlapping bits to store a sequence of weight groups. HYB combines a small table with arithmetic to generate a larger one.

<a name="precision"></a>

### FP32 and BF16

FP32 stores 32 bits per number. BF16 keeps 16. Widening a BF16 number to FP32 alone leaves its numeric value unchanged.

<a name="query"></a>

### Residual and loop queries

Learned vectors used to combine earlier processing stages or passes. These are different from the token-dependent queries used to search a KV cache.

<a name="conv"></a>

### Short convolution

This operation mixes the current signal with a few recent ones. The measured filters have four positions. The post-MLP filter follows the stage that transforms features.

<a name="qjl"></a>

### QJL

A compact way to estimate a dot product from random projections. In this runtime an optional path stores signs describing the key’s remaining error. It is off in both public low-bit presets.

<a name="whiten"></a>

### Whitening

Full whitening makes coordinates uncorrelated and gives them equal variance. The observed kernel adjusts the spread of each coordinate separately. Correlations can remain.

<a name="kerneltools"></a>

### PTX and SASS

Two views of NVIDIA GPU code. PTX describes operations on a virtual processor. SASS gives instructions for a particular GPU architecture. LLVM provides tools for reading intermediate code.

<a name="layout"></a>

### Header and payload

The header lists the arrays and their lengths. An offset is a position in bytes from the start of a file. The payload holds the data. JSON is a text format and zlib compresses that text without loss.

<a name="tensor"></a>

### Tensor and projection

A tensor is an array of numbers. A projection multiplies a vector by a matrix to produce new coordinates. Q, K, V and O label query, key, value and output projections.

<a name="lloyd"></a>

### Lloyd–Max

A way to pick rounding levels by alternating two steps. Assign values to the nearest level and replace each level by its group’s mean.

---

[Contents](../README.md)
