# Data Sources

## Overview

Every source except the text embeddings comes from WRDS and needs a WRDS
subscription. WRDS data may be used for research by subscribers only and must
not be redistributed. The text embeddings are paid API calls, so the saved
vectors are kept in the ChartBook store (`keep = true`) and are never
downloaded again on their own.

## Datasets

| Dataset | Provider | Frequency | Use |
|---------|----------|-----------|-----|
| Thomson Reuters S12 mutual fund holdings (`tfn.s12`, `tfn.s12type1`) | WRDS | Quarterly | The holdings that every embedding is learned from |
| CRSP stock file and company names | WRDS | Monthly | Links CUSIPs to firms (PERMCO), split adjustment, monthly returns, firm names |
| JKP Global Factor Data (`contrib_global_factor.global_factor`) | WRDS | Monthly, used at quarter ends | Firm characteristics, the firm universe and the valuation residual |
| OpenAI embeddings (`text-embedding-3-large`) | OpenAI API | One snapshot, 2022Q4 firms | Text-based embeddings of the firm names |
| Cohere embeddings (`embed-english-v3.0`) | Cohere API | One snapshot, 2022Q4 firms | Text-based embeddings of the firm names |

Thomson Reuters S34 (13F institutional holdings) is pulled by the extension
only. The main analysis uses S12 holdings only.

## Data pipeline

- **Pull.** `doit` downloads each source as delivered into `_data/raw/`.
  Credentials come from the Git-ignored `.env` (`WRDS_USERNAME`,
  `OPENAI_API_KEY`, `COHERE_API_KEY`).
- **Clean.** Each source becomes tidy tables in `_data/clean/`, with firms
  identified by PERMCO.
- **Preprocess.** The paper's common sample filters give one set of aligned
  tables per quarter in `_data/preprocessed/`.
- **Models and benchmarks.** The embeddings go to `_data/embeddings/`, and the
  benchmark splits and scores to `_data/benchmarks/`.
- **Report.** The figures and tables of the paper go to `_output/figures/` and
  `_output/tables/`.

No data file is committed. Everything in `_data/` and `_output/` is rebuilt by
`chartbook run`. The quality report of each S12 quarter is in
`_output/s12/<quarter>/quality_report.html`.
