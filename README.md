[**日本語版を読む →**](README.ja.md)　·　[Glossary](docs/glossary.md)　·　[Run the checks](docs/reproduce.md)

# Inside Neutrino-2

**How does a model with 26 billion weights fit in 4.80 GB?**

Fermion kept all 24 text layers of Inkling-2-Mini. Most of the savings come from a group of networks called [experts](docs/glossary.md#expert). At the lowest rate the decoder reads **four new bits for four weights**. It reuses twelve bits from the previous step.

![Inkling-2-Mini weight files in decimal GB](figures/release.png)

[GGUF text files](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af) and the [Neutrino-2 server file](https://huggingface.co/FermionResearch/Neutrino-2) use different formats. The bars compare download sizes. [What each label means](docs/glossary.md#gguf)

## Read by question

| | Chapter | Finding |
|---|---|---|
| 01 | [How does this differ from INT4?](docs/compare.md) | One code can choose several values together. |
| 02 | [What does 10.87× mean?](docs/size.md) | It uses a 16-bit starting point. |
| 03 | [How can four bits be enough?](docs/trellis.md) | At the lowest rate each step has 16 choices. |
| 04 | [Was there extra training?](docs/training.md) | Uncompressed weights changed too. The cause is open. |
| 05 | [How does long context fit?](docs/cache.md) | Apple and NVIDIA use different caches. |

**Technical notes**　[Weight format](docs/weights.md) · [KV equations](docs/kv.md) · [Measurements](data/)

Independent analysis of Fermion Research’s Neutrino-2 and runtime 0.3.19. We checked the decoder against CPU routines and simulated the Apple cache on one layer. Full-model quality and GPU throughput remain untested.
