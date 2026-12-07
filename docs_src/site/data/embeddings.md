# Embeddings

The local pipeline learns vectors for companies and investors from holdings.
The [model documentation](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/blob/main/design/04_models_and_benchmarks.md)
describes estimation and the [benchmark pages](../benchmarks.md) show how these
vectors perform.

| Model family | Outputs retained locally |
|---|---|
| RS-Binary, RS-Ranks, RS-L-0 and RS-L-Min | Quarterly asset vectors, investor vectors and component-level diagnostics. Asset and investor files are indexed by company and fund. |
| RS-L at 4, 6 and 10 dimensions | Quarterly asset and investor vectors for each dimension setting. |
| Placebo | Random asset vectors aligned to the same firms as the other models. |
| OpenAI and Cohere | Asset vectors from CRSP company names and provider metadata from the text-embedding runs. |

[Figures and Tables](../figures.md) reports explained variance and model scores.
The frozen-valuation exhibit follows quarterly scores using the fixed 2022Q4
asset vectors.
