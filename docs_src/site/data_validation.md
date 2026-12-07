# Data Validation

Unit tests check our code against inputs we built. Data validation checks the
**data** against something we know independently:

- **Identities** the data must satisfy: portfolio weights sum to one, a firm's
  market cap is the sum of its share classes, funds own at most 100% of a firm.
- **Filter counts**: each filter removes about as many observations as we
  expect.
- **Reconciliation** with a second source: CRSP's own index, WRDS counts, the
  paper's sample.
- **Coverage through time** with no unexplained breaks.

Each check runs as a test in the pipeline, with a tolerance fixed before we
look at the result. A *stop* check fails the build; a *flag* check warns, for
something a person has to interpret. Each dataset has a notebook with the
checks, a table and a figure of what they found, and a caption saying what the
result means for trusting the results.

> **Status:** placeholders. The notebooks list the checks and leave a slot for
> each exhibit; the checks marked `todo` are still to be written.

## The datasets

| Dataset | What we use it for | Checks that run today | Still to do | Notebook |
|---|---|---|---|---|
| **CRSP** (monthly stock file, names) | Prices, shares and splits that value the holdings; CUSIP links; firm returns | Unique keys and returns >= -1, in the build (`clean_firm_monthly.check`) | PERMCO = sum of PERMNO; common-stock filter counts; reconciliation with CRSP's value-weighted index; coverage | [04. CRSP](<project:/cb/notebooks/juan-de-haro--p16_gabaix_et_al_2026/04_validate_crsp.ipynb>) |
| **JKP** (firm characteristics) | Market and book equity of the valuation target; characteristics; firm universe | One row per firm-quarter (`tests/test_validation_jkp.py`) | Market equity against our CRSP market cap; universe filter counts; coverage | [05. JKP](<project:/cb/notebooks/juan-de-haro--p16_gabaix_et_al_2026/05_validate_jkp.ipynb>) |
| **S12** (mutual fund holdings) | Every embedding | 15 checks per quarter, in the build (`validation.json`), incl. WRDS counts and ownership <= 100%; full history in `design/s12_history/` | Run them as pytest tests; sample against the paper's; filter-count and coverage exhibits | [06. S12](<project:/cb/notebooks/juan-de-haro--p16_gabaix_et_al_2026/06_validate_s12.ipynb>) |
| **S34** (13F holdings) | The data-comparison extension | Minimum share kept by each filter (`tests/test_validation_s34.py`) | Ownership <= 100%; exhibits of PR #9 (filter table, coverage figure) and PR #39 (overlap with S12) | [07. S34](<project:/cb/notebooks/juan-de-haro--p16_gabaix_et_al_2026/07_validate_s34.ipynb>) |

The tables of the S12 checks, run on every quarter, are on
[Validation of the S12 sample](data_validation/s12.md).

## Where each check lives

| | Where |
|---|---|
| Tests on the real data (skip without it, e.g. in CI) | `tests/test_validation_<dataset>.py` |
| Checks run during the build | `clean_*.py`, `s12_reporter.py` (`_output/s12/<quarter>/validation.json`) |
| Second-source data (never committed or published) | `_data/benchmarks/<dataset>/` |
| Notebooks (tables, figures, captions) | `src/notebooks/04_validate_crsp.ipynb.py` ... `07_validate_s34.ipynb.py` |
| Report section | `reports/sections/data_validation.tex` |

```{toctree}
:hidden:

data_validation/s12
```
