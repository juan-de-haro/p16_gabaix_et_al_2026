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

- [Figures and Tables](figures.md) shows aggregate Figures 3–7 and 9–13 for
  both periods. The research report also contains the company-level Table 2.
- **[Benchmarks](benchmarks.md):** the three benchmarks (relative
  valuation, return comovement, managed portfolio): what each asks, how it is
  scored, and its figures.
- **[Data](data.md):** the tables of each layer of the pipeline, from the
  clean holdings to the embeddings.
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

Access to the underlying WRDS data requires a subscription. The public site
shows aggregate results and documents the schemas of the private tables.
