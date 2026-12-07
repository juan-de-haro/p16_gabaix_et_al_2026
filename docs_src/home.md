# P16. Asset and Investor Embeddings

## About this project

This project replicates and updates Gabaix, Koijen, Richmond and Yogo, *Asset
Embeddings*. The paper describes each firm by an **asset embedding**: a short
vector learned from which investors hold the firm. It then asks whether these
embeddings explain how firms are valued, how their returns move together, and
which firms a fund holds, compared with firm characteristics, text descriptions
and random vectors.

We rebuild the paper's figures and tables from raw data. The paper uses FactSet
holdings; we use the Thomson Reuters **S12** mutual fund holdings from WRDS,
with CRSP for prices and returns and JKP for firm characteristics. The text
embeddings come from the OpenAI and Cohere APIs, applied to firm names.

### Two periods

Every figure and table is made twice:

| | Quarters | Single cross sections | Compared with |
|---|---|---|---|
| **Replication** | 2005Q1–2022Q4, the paper's sample | 2022Q4 | the paper's values |
| **Update** | 2023Q1–2025Q4, after the paper | 2025Q4 | the paper's values |

The update's pages and files have `update` in their name.

### Where to look

- **[Figures and Tables](figures.md):** Figures 3–7 and 9–13 and Table 2,
  for both periods, each with the paper's values next to ours.
- **[Benchmarks](benchmarks.md):** the three benchmarks (relative
  valuation, return comovement, managed portfolio): what each asks, how it is
  scored, and its figures.
- **[Data](data.md):** every table the pipeline builds, from the clean
  holdings to the benchmark scores, grouped by step.
- **[Project Overview](project_overview.md):** goals, data sources and
  methodology.
- **[Data Validation](data_validation.md):** how we check each dataset
  against something we know independently.
- **Notebooks:** how Figure 7 reduces the text embeddings, and one validation
  notebook per dataset.

The written report, `reports/report.pdf`, is built with the rest of the
pipeline (see below); its LaTeX sources are in `reports/` in the
[repository](https://github.com/juan-de-haro/p16_gabaix_et_al_2026).

### Rebuilding it

`uv run doit` builds everything: the data, the embeddings, the benchmarks, the
figures, the report, this site and the tests. It needs a WRDS account and, for
the text embeddings, OpenAI and Cohere API keys. The
[README](https://github.com/juan-de-haro/p16_gabaix_et_al_2026#readme) explains
the setup and each step.

The WRDS data may be used for research by subscribers only, so this site
publishes no row-level data.
