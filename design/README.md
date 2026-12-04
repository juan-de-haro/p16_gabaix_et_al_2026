# Data Pipeline Design

This folder describes how data flows from the raw sources to the inputs of each model and benchmark.

## Four layers

```
 Layer 1: RAW           Layer 2: CLEAN              Layer 3: PREPROCESSED          Layer 4: APPLICATION INPUTS
 (as downloaded)        (per source, tidy)          (common sample, aligned)       (one per model / benchmark)

 WRDS, jkpfactors  -->  holdings_s12,          -->  holdings/YYYYQn,          -->  RS matrix, BERT sequences,
                        firm_quarterly_jkp, ...     firm_quarterly/YYYYQn, ...     benchmark tables, ...
```

| Layer | What it does | Scripts | Output folder | Document |
|---|---|---|---|---|
| 1. Ingestion | Downloads source data. No changes. | `pull_*.py` | `_data/raw/` | [01_data_ingestion.md](01_data_ingestion.md) |
| 2. Processing | Cleans each source: links holdings to CRSP, aligns dates, adjusts splits, aggregates to firms (PERMCO). Produces tidy tables. Does **not** apply the paper's common sample filters. | `clean_*.py` | `_data/clean/` | [02_data_processing.md](02_data_processing.md) |
| 3. Preprocessing | Applies the sample filters of Appendix D.1.2–D.1.3 that **every** model and benchmark shares: firm universe, 75% concentration rule, iterative 20 × 20 screen. Writes one set of aligned tables per quarter, with the same firms and investors in every table. | `preprocess.py` | `_data/preprocessed/` | [03_preprocessing.md](03_preprocessing.md) |
| 4. Application inputs | Reshapes the preprocessed tables for each model and benchmark. Also runs the steps only some of them use: centered log holdings (RS-L models), winsorized characteristics (benchmarks), train/test splits. | `make_*.py` | `_data/app/`; embeddings (model outputs) in `_data/embeddings/` | [04_application_inputs.md](04_application_inputs.md) |

Each layer reads **only** from the layer before it. No layer 3 or layer 4 script reads raw data. The one exception is `firm_monthly`: the return comovement benchmark (layer 4) reads it from layer 2, because it needs every CRSP firm, not only the quarter's universe.

**Where each step of Appendix D runs.** The rule: a step goes in layer 3 if every model and benchmark needs it, and in layer 4 if only some do.

| Step (paper) | Layer |
|---|---|
| Quarter-end holdings, CUSIP → PERMCO link, split adjustment (D.1.1, D.1.3) | 2 |
| Aggregate JKP characteristics to PERMCO (D.1.2) | 2 |
| Firm universe: small cap or larger, positive book equity, no missing characteristics (D.1.2) | 3 |
| Drop investors with a holding above 75% of the portfolio (D.1.3) | 3 |
| Iterative 20 × 20 screen (D.1.3) | 3 |
| Winsorize firm characteristics (D.1.2) | 4 |
| Centered, winsorized log dollar holdings (D.1.3) | 4 |

## Conventions used in every layer

- **File format:** Parquet, one file per table.
- **Git:** no data files are committed. Everything in `_data/` is rebuilt by `doit`.
- **Date range:** set once in `settings.py` (`START_DATE`, `END_DATE`). No script hard-codes dates.
- **Common keys (from layer 2 on):**

| Key | Meaning |
|---|---|
| `quarter` | Quarter-end date (e.g. `2022-12-31`) |
| `month` | Month-end date |
| `permco` | Firm (CRSP company identifier; share classes combined) |
| `investor_id` | Investor, with a source prefix (`s12_1234`, `s34_5678`) |
