# Project Overview

## P16. Asset and Investor Embeddings

A replication of Gabaix, Koijen, Richmond and Yogo, *Asset Embeddings*. The
paper represents each firm by an asset embedding, a low-dimensional vector
learned from the portfolio holdings of the investors who own it. It compares
several estimators on three benchmarks: relative valuation, return comovement,
and a managed portfolio prediction task.

The paper uses FactSet holdings. This pipeline uses Thomson Reuters S12 mutual
fund holdings from WRDS.

| Section | Description |
|---------|-------------|
| [Goals](project_overview/goals.md) | What we replicate, and how we judge it |
| [Data Sources](project_overview/data_sources.md) | The datasets, their providers and their licences |
| [Methodology](project_overview/methodology.md) | The four layers of the pipeline, the models and the benchmarks |

```{toctree}
:maxdepth: 1
:caption: Project Details

project_overview/goals
project_overview/data_sources
project_overview/methodology
```

## Where to look

- **Charts:** Figures 3–7 and 9–13 of the paper. Each chart page links its
  plotted values, with the paper's values next to ours.
- **Dataframes:** every table the build writes, from the clean S12 holdings
  to the benchmark results. Each page lists its columns, sources and licence.
- **Notebooks:** how Figure 7 reduces the Cohere and OpenAI text embeddings to
  4 and 10 dimensions.
