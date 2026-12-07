# Overview

The pipeline runs in five steps, from the raw data to the benchmarks of the
paper. The benchmarks also read the returns and characteristics of step 2.

```{image} img/pipeline_overview.png
:alt: The five steps of the pipeline: input data, preprocessing, models, embeddings and benchmarks.
:width: 100%
```

| Step | What it does | Where to find it |
|---|---|---|
| **1. Input data** | Downloads S12 holdings, CRSP and JKP from WRDS, and sends the firm names to the OpenAI and Cohere APIs. It also downloads the S34 13F holdings, which only the data validation and the comparison with S12 use. | [Data sources](project_overview/data_sources.md), [Data validation](data_validation.md) |
| **2. Preprocessing** | Cleans each source, matches firms by PERMCO, and keeps the firms and funds the paper keeps: the 75% concentration rule and the 20 × 20 screen. | [Clean tables](data/clean_tables.md), [Common sample](data/common_sample.md) |
| **3. Models** | Learns embeddings from the holdings (recommender system and RS-L), from the firm names (OpenAI, Cohere), or draws them at random (placebo). | [Methodology](project_overview/methodology.md) |
| **4. Embeddings** | A vector per firm, and for the holdings models per fund, each quarter. | [Embeddings](data/embeddings.md) |
| **5. Benchmarks** | Asks how well each embedding explains valuations, return comovement and holdings, against firm characteristics and the paper's values. | [Benchmark results](data/benchmark_results.md), [Figures and Tables](figures.md) |

Every step runs for both periods: the replication, 2005Q1–2022Q4, and the
update, 2023Q1–2025Q4.
