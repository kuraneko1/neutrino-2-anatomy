[**日本語版を読む →**](README.ja.md)　·　[Glossary](docs/glossary.md)　·　[Run the checks](docs/reproduce.md)

# Neutrino-2 anatomy

**How does a model with 26 billion weights fit in 4.80 GB?**

The [original Inkling-2-Mini file](data/inkling.json) is **19.53 GB**. [Fermion’s server file](https://huggingface.co/FermionResearch/Neutrino-2) is **4.80 GB**. That gives **4.07×**. The advertised **10.87×** starts from [the same text weights at 16 bits](docs/size.md).

All 24 text layers remain. Most savings come from [experts](docs/glossary.md#expert) that reuse bits between groups of four weights.

![Inkling-2-Mini weight files in decimal GB](figures/release.png)

[GGUF downloads](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af) exclude vision. The original 19.53 GB file includes it. [Format labels](docs/glossary.md#gguf) · [Why the 16-bit sizes differ](docs/weights.md#scope)

## Read by question

| | Chapter | Finding |
|---|---|---|
| 01 | [How does this differ from INT4?](docs/compare.md) | One code can choose several values together. |
| 02 | [What does 10.87× mean?](docs/size.md) | It uses a 16-bit starting point. |
| 03 | [How can four bits be enough?](docs/trellis.md) | [Heatmap of all 3,072 experts](docs/trellis.md#expert-map) |
| 04 | [Was there extra training?](docs/training.md) | Uncompressed weights changed too. The cause is open. |
| 05 | [How does long context fit?](docs/cache.md) | Apple and NVIDIA use different caches. |

**Technical notes**　[Weight format](docs/weights.md) · [KV equations](docs/kv.md) · [Measurements](data/)

Independent analysis of Fermion Research’s Neutrino-2 and runtime 0.3.19. We checked the decoder against CPU routines and simulated the Apple cache on one layer. Full-model quality and GPU throughput remain untested.
