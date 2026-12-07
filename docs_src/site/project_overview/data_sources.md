# Data Sources

## Overview

Every source except the text embeddings comes from WRDS and needs a WRDS
account. WRDS data may be used for research by subscribers only and must not be
redistributed, so none of the row-level data is published on this site. The
text embeddings are paid API calls, so the saved vectors are kept in the
ChartBook store (`keep = true`) and are never downloaded again on their own.

Sample dates are fixed in `src/settings.py`. Each dataset's checks are on the
[Data Validation](../data_validation.md) page.

## Datasets

| Dataset | Source | Frequency | Description |
|---------|--------|-----------|-------------|
| CRSP monthly stock file and names | WRDS `crspm.msf_v2`, `crspm.msenames`, `crsp.stocknames_v2` | Monthly | Prices, shares outstanding, split factors and historical CUSIPs; monthly returns and firm names (`pull_crsp.py`) |
| JKP firm characteristics | WRDS `contrib_global_factor.global_factor` (Jensen, Kelly and Pedersen) | Quarterly (last month) | Market and book equity and the characteristics of Appendix D.1.2 (`pull_jkp.py`) |
| S12 mutual fund holdings | WRDS `tfn.s12` (Thomson Reuters) | Quarterly | Fund holdings, the main input of the embeddings (`pull_s12.py`) |
| S34 13F holdings | WRDS `tr_13f.s34type1`, `tr_13f.s34type3` (Thomson Reuters) | Quarterly | Institutional holdings, for the data-comparison extension only; the main analysis uses S12 (`pull_s34.py`) |
| OpenAI embeddings | OpenAI API, `text-embedding-3-large` | One snapshot, 2022Q4 firms | Text-based embeddings of the firm names (`make_openai_embeddings.py`) |
| Cohere embeddings | Cohere API, `embed-english-v3.0` | One snapshot, 2022Q4 firms | Text-based embeddings of the firm names (`make_cohere_embeddings.py`) |

## Data pipeline

- **Pull** (layer 1): `doit` downloads each source as delivered into
  `_data/raw/<dataset>/`. Credentials come from the Git-ignored `.env`
  (`WRDS_USERNAME`, `OPENAI_API_KEY`, `COHERE_API_KEY`).
- **Clean** (layer 2): one table per dataset and quarter in
  `_data/clean/<dataset>/`, with firms identified by PERMCO and a filter log
  of the rows each step keeps.
- **Preprocess** (layer 3): the firm universe and holdings filters of
  Appendix D give one set of aligned tables per quarter in
  `_data/preprocessed/`.
- **Models and benchmarks** (layer 4): the embeddings go to
  `_data/embeddings/`, and the benchmark splits and scores to
  `_data/benchmarks/`.
- **Report:** the figures and tables of the paper go to `_output/figures/` and
  `_output/tables/`.

The layers are described in `design/01_data_ingestion.md` to
`design/04_models_and_benchmarks.md`. No data file is committed: everything in
`_data/` and `_output/` is rebuilt by `chartbook run`. The quality report of
each S12 quarter is in `_output/s12/<quarter>/quality_report.html`.
