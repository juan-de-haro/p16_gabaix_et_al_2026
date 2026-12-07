# Data Sources

## Overview

All four datasets come from WRDS and need a WRDS account; none of the
row-level data is published on this site. Sample dates are fixed in
`src/settings.py`. Each dataset's checks are on the
[Data Validation](../data_validation.md) page.

## Datasets

| Dataset | Source | Frequency | Description |
|---------|--------|-----------|-------------|
| CRSP monthly stock file and names | WRDS `crspm.msf_v2`, `crspm.msenames`, `crsp.stocknames_v2` | Monthly | Prices, shares outstanding, split factors and historical CUSIPs (`pull_crsp.py`) |
| JKP firm characteristics | WRDS `contrib_global_factor.global_factor` (Jensen, Kelly and Pedersen) | Quarterly (last month) | Market and book equity and the characteristics of Appendix D.1.2 (`pull_jkp.py`) |
| S12 mutual fund holdings | WRDS `tfn.s12` (Thomson Reuters) | Quarterly | Fund holdings, the main input of the embeddings (`pull_s12.py`) |
| S34 13F holdings | WRDS `tr_13f.s34type1`, `tr_13f.s34type3` (Thomson Reuters) | Quarterly | Institutional holdings, for the data-comparison extension (`pull_s34.py`) |

## Data Pipeline

- **Pull** (layer 1): the raw WRDS tables, in `_data/raw/<dataset>/`.
- **Clean** (layer 2): one table per dataset and quarter, in
  `_data/clean/<dataset>/`, with a filter log of the rows each step keeps.
- **Preprocess** (layer 3): the firm universe and holdings filters of
  Appendix D, in `_data/preprocessed/`.
- The layers are described in `design/01_data_ingestion.md` to
  `design/03_preprocessing.md`.
