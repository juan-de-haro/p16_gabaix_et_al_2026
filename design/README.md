# Data Pipeline Design

This folder describes how data flows from the raw sources to the inputs of each model and benchmark.

## Four layers

```
 Layer 1: RAW           Layer 2: CLEAN              Layer 3: PREPROCESSED          Layer 4: MODELS AND BENCHMARKS
 (as downloaded)        (per source, tidy)          (common sample, aligned)       (read layer 3 directly)

 WRDS, jkpfactors  -->  holdings_s12,          -->  holdings/YYYYQn,          -->  embeddings/{model}/,
                        firm_quarterly_jkp, ...     firm_quarterly/YYYYQn, ...     benchmarks/{benchmark}/
```

| Layer | What it does | Scripts | Output folder | Document |
|---|---|---|---|---|
| 1. Ingestion | Downloads source data. No changes. | `pull_*.py` | `_data/raw/` | [01_data_ingestion.md](01_data_ingestion.md) |
| 2. Processing | Cleans each source: links holdings to CRSP, aligns dates, adjusts splits, aggregates to firms (PERMCO). Produces tidy tables. Does **not** apply the paper's common sample filters. | `clean_*.py` | `_data/clean/` | [02_data_processing.md](02_data_processing.md) |
| 3. Preprocessing | Applies the sample filters of Appendix D.1.2–D.1.3 that **every** model and benchmark shares: firm universe, 75% concentration rule, iterative 20 × 20 screen. Writes one set of aligned tables per quarter, with the same firms and investors in every table. | `preprocess.py` | `_data/preprocessed/` | [03_preprocessing.md](03_preprocessing.md) |
| 4. Models and benchmarks | Estimates the models and runs the benchmarks on the preprocessed tables, read directly: there is no separate folder of application inputs. Each script runs, in memory, the steps only some of them use: centered log holdings (RS-L models), winsorized characteristics (benchmarks). | `make_*.py`, benchmark scripts | `_data/embeddings/{model}/` (model outputs); `_data/benchmarks/{benchmark}/` (splits, cases and results of each benchmark) | [04_models_and_benchmarks.md](04_models_and_benchmarks.md) |

Each layer reads **only** from the layer before it. No layer 3 or layer 4 script reads raw data. The one exception is `firm_monthly`: the return comovement benchmark (layer 4) reads it from layer 2, because it needs every CRSP firm, not only the quarter's universe.

**Figures and tables** are not data: each one is written to its own folder, `_output/figures/{figure}/` or `_output/tables/{table}/`, created by `doit config` (`PAPER_FIGURES` and `PAPER_TABLES` in `settings.py`).

**Data validation** checks the data of each source against identities, filter counts, a second source and coverage through time. The structure (one notebook and one test file per dataset), where each check goes, and how the open PRs fit into it are in [05_data_validation.md](05_data_validation.md).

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
