# Layer 2: Data Processing (clean tables)

**Goal:** turn raw data into tidy tables, one set per source, that share the same keys. This layer cleans each source (linking, dates, splits, aggregation to firms). It does **not** apply the paper's common sample filters (firm universe, 75% concentration rule, 20 × 20 screen): those run in [layer 3, preprocessing](03_preprocessing.md), which reads the tables of this layer.

## Rules

1. **Reads only layer 1** (through the `load_*()` functions).
2. **Tidy tables.** Each table has one clear grain (what one row is) and a unique key.
3. **No common firm universe here.** Each table keeps every firm and investor its own cleaning allows. Layer 3 restricts all tables to one universe per quarter.
4. **Every filter is logged.** Each step writes its row counts to `filter_log`.

## Overview of tables

**Primary tables**

- `holdings`: which investor holds which firm, and how much, each quarter.
- `firm_monthly`: monthly returns and market cap for every firm.
- `firm_quarterly`: the firm characteristics used in the paper, one value per quarter.
- `firm_quarterly_jkp_full`: all JKP characteristics, used only for Figure 4, Panel B.

**Auxiliary tables**

- `investors`: who each investor is (name, source, type, size).
- `firm_names`: the CRSP name of each firm, used for text embeddings and reading results.
- `filter_log`: how many rows, investors, and firms remain after each processing step.

## Processing steps

| # | Step | Paper reference |
|---|---|---|
| 1 | Keep CRSP common stocks. Aggregate PERMNO → PERMCO. | |
| 2 | Link holdings to CRSP: CUSIP → PERMNO (name valid on the report date) → PERMCO. | App. D.1.3 |
| 3 | Align dates to quarter ends. Adjust shares for splits. Compute dollar holdings. | App. D.1.1 |
| 4 | Combine s12 and s34 into one holdings table, avoiding double counting. | |
| 5 | Aggregate the JKP characteristics to PERMCO (`clean_jkp.py`), keeping every firm and the raw values. | App. D.1.2 |

The rest of Appendix D runs later:

- **Layer 3, [preprocessing](03_preprocessing.md):** the firm universe (micro/nano caps, book equity, missing characteristics; D.1.2), the 75% concentration rule and the iterative 20 × 20 screen (D.1.3), and the recomputation of portfolio weights. These are shared by every model and benchmark.
- **Layer 4, [models and benchmarks](04_models_and_benchmarks.md):** winsorizing the characteristics (D.1.2) and the centered, winsorized log holdings (D.1.3). Only some benchmarks and models use them.

## Tables at a glance

| Table | One row per | Key | Main use |
|---|---|---|---|
| `holdings` | quarter × investor × firm | `quarter`, `investor_id`, `permco` | All models |
| `firm_monthly` | month × firm | `month`, `permco` | Return comovement benchmark |
| `firm_quarterly` | quarter × firm | `quarter`, `permco` | Relative valuation benchmark, characteristics |
| `firm_quarterly_jkp_full` | quarter × firm | `quarter`, `permco` | Figure 4, Panel B only |
| `investors` | quarter × investor | `quarter`, `investor_id` | Figure 2, investor embeddings |
| `firm_names` | quarter × firm | `quarter`, `permco` | Text embeddings, reading results |
| `filter_log` | quarter × step | `quarter`, `step` | Validation table / figure |

## Tables

### `holdings`

- **Script:** `clean_holdings.py` (implemented for S12 by `clean_s12.py` as `holdings_s12`)
- **One row per:** quarter × investor × firm (positive positions only)
- **Key:** `quarter`, `investor_id`, `permco`

| Column | Description |
|---|---|
| `quarter` | Quarter-end date |
| `investor_id` | Investor (`s12_<fundno>` or `s34_<mgrno>`) |
| `permco` | Firm |
| `shares` | Shares held, split-adjusted to the quarter end |
| `dollar_holding` | H = value of the position at quarter-end prices |
| `log_h` | log(H) |
| `portfolio_weight` | H / total portfolio value of the investor (recomputed in layer 3 after the filters) |
| `ownership_share` | H / market cap of the firm |

### `firm_monthly`

- **Script:** `clean_firm_monthly.py` (`uv run doit firm_monthly`), from the raw CRSP monthly files of the sample years; see [04_models_and_benchmarks.md](04_models_and_benchmarks.md#firm_monthly) for the securities and the return weights
- **One row per:** month × firm
- **Key:** `month`, `permco`

| Column | Description |
|---|---|
| `month` | Month-end date |
| `permco` | Firm |
| `ret` | Monthly total return, weighted across PERMNOs by the previous month's market cap (delisting returns included) |
| `me` | Market cap in millions of USD (sum across PERMNOs). **Source of truth for `me`.** |
| `n_securities`, `n_return_securities` | PERMNOs of the firm in the month, and those with a return |

This table covers **all** CRSP common stocks, not only the quarterly universe. It is not restricted in layer 3: the models and benchmarks (layer 4) pick the firms they need. For example, the comovement benchmark uses returns in quarter *t* for firms in the universe of quarter *t − 1*.

### `firm_quarterly`

- **Script:** `clean_jkp.py` (implemented as `firm_quarterly_jkp`)
- **One row per:** quarter × firm
- **Key:** `quarter`, `permco`

| Column | Description |
|---|---|
| `quarter`, `permco` | Key |
| `me`, `log_me` | Market cap, taken from `firm_monthly` (last month of the quarter) |
| `be`, `log_be` | Book equity |
| `log_be_me` | Log book-to-market |
| `at_gr1` | Asset growth |
| `gp_at` | Profitability |
| `ret_12_1` | Momentum |
| `div_at` | Dividends to assets |
| `beta_60m` | Market beta |
| `size_grp` | Largest JKP size group among the firm's PERMNOs (used by the micro/nano cap filter in layer 3) |

JKP data is monthly. We use the value from the last month of each quarter.

The table keeps **every** JKP firm, including micro and nano caps, firms with non-positive or missing book equity, and firms with missing characteristics. Values are **not winsorized**. Layer 3 applies the firm universe filters; layer 4 winsorizes.

### `firm_quarterly_jkp_full`

- **Script:** `clean_jkp.py`
- **One row per:** quarter × firm
- **Key:** `quarter`, `permco`
- **Columns:** `quarter`, `permco`, and the 153 main JKP characteristics, not winsorized.

Same firms as `firm_quarterly`. Kept separate so `firm_quarterly` stays small.

### `investors`

- **Script:** `clean_holdings.py` (implemented for S12 by `clean_s12.py` as `investors_s12`)
- **One row per:** quarter × investor
- **Key:** `quarter`, `investor_id`

| Column | Description |
|---|---|
| `quarter`, `investor_id` | Key |
| `source` | `s12` or `s34` |
| `source_id` | Original identifier (`fundno` or `mgrno`) |
| `name` | Fund or manager name |
| `investor_type` | Mutual fund, hedge fund, etc. (where available) |
| `n_holdings` | Number of firms held |
| `aum` | Total portfolio value |

### `firm_names`

- **Script:** `clean_firms.py` (implemented for S12 by `clean_s12.py` as `firm_names_s12`)
- **One row per:** quarter × firm
- **Key:** `quarter`, `permco`

| Column | Description |
|---|---|
| `quarter`, `permco` | Key |
| `permnos` | List of PERMNOs combined into this firm |
| `name` | CRSP company name |

### `filter_log`

- **Script:** written by every `clean_*.py` step
- **One row per:** quarter × processing step
- **Key:** `quarter`, `step`

| Column | Description |
|---|---|
| `quarter`, `step` | Key (`step` is the step number and name from the table above) |
| `n_obs` | Holdings rows remaining after the step |
| `n_investors` | Investors remaining |
| `n_firms` | Firms remaining |

## Validation checks (tests)

- Each table's key is unique.
- Portfolio weights sum to 1 for each investor and quarter.
- Ownership shares sum to at most 1 for each firm and quarter.
- Every `investor_id` in `holdings` exists in `investors`, and every `permco` in `holdings` exists in `firm_names`.
- The common universe (same `permco` set in every table of a quarter) is checked in [layer 3](03_preprocessing.md#guarantees-tested).
- Row counts in `filter_log` never increase from one step to the next.

## Open decisions

### Implemented S12 contribution

`src/holdings_pipeline/clean_s12.py` produces an S12-only contribution to this design. Run
`uv run doit s12` for all 96 quarters in the fixed 2002Q1–2025Q4 sample.
Use `uv run doit s12_quarter:2022Q4` for one quarter. The [S12 runbook](s12_history/README.md)
describes the selected rows, mapping sources, cache checks and validation outputs.

For each fund, it selects the latest `rdate` within the processing quarter and
the earliest eligible `fdate` containing that report. Appendix D.1.1 keeps
reports dated from five calendar days before quarter end through quarter end,
inclusive. For 2022Q4, December 26 qualifies and December 25 is excluded.
The window applies to `rdate`; a later `fdate` is permitted. The historical SQL
pull and the Python cleaner use the same selection.

The `latest_report_first_vintage` and `report_within_five_days` filter-log rows
show counts on either side of this screen. The timing row records excluded
position rows, lost funds and the net loss of distinct date-linked PERMCOs.
For the SQL pull, these are WRDS counts of candidate positions before subsequent
stock eligibility and valuation filters. Full report-header counts (including
funds with no candidate positions) are reported separately in `validation.json`.
The `reports_within_five_days_of_quarter_end` check tests the actual dates of
all final holdings. The [96-quarter comparison and validation results](s12_history/five_day/README.md) identify the CRSP name source used for each quarter.

Identical positions are deduplicated; conflicting source keys,
ambiguous historical CUSIP mappings, and multiple source CUSIPs mapping to the
same security are quarantined for inspection instead of being summed.

CUSIP mappings use CRSP name intervals valid on `rdate`. The contribution keeps
US-exchange-listed ordinary shares on NYSE/AMEX/NASDAQ at both the report date
and quarter end, including eligible foreign-incorporated shares (legacy share
code 12); this aligns with the provisional S34 matching policy.
The monthly price and split inputs use CRSP CIZ (`crspm.msf_v2`); historical name
intervals use `crspm.msenames` for 2002–2024 and `crsp.stocknames_v2` in 2025.
Recheck historical-name coverage before extending beyond the legacy period.

S12 share quantities are on the **FDATE split basis**, not necessarily the RDATE
basis. Following the [WRDS Return Gap example](https://wrds-www.wharton.upenn.edu/pages/wrds-research/macros/wrds-macros-return-gap/),
quarter-end shares are `shares * factor(fdate) / factor(quarter_end)`.
Quarter-end market value uses the absolute CRSP price. Firm market capitalization
sums all eligible share classes, including classes not held by a particular fund;
CRSP `shrout` is in thousands. Share counts summed across classes are retained for
traceability but are not economically fungible; use dollar holdings for comparisons.

Outputs in `_data/clean/s12/YYYYQn/` include `holdings_s12`, security-level
holdings, `investors_s12`, `firm_names_s12`, the selected report dates, and a
filter log. AUM and portfolio weights describe the matched US common-equity
subset, not the fund's total NAV. Diagnostics, rejected rows, and an HTML quality
report are saved under `_output/s12/YYYYQn/`.

As agreed for the S12 handoff, S12/S34 overlap handling remains in the combined
pipeline. The JKP-based common universe, the concentration filter, the final
iterative 20x20 filter and the recomputation of portfolio weights run in
[layer 3](03_preprocessing.md); winsorization and two-way demeaning run in
layer 4. Ownership above 100% is explicitly flagged and
retained for review, rather than being silently clipped or declared valid.

The initial **2022Q4 pilot** produced 1,735,513 fund-firm positions, 17,799
funds, and 4,156 firms. Structural checks passed, but four firms had aggregate
S12 ownership above one: Thunder Bridge Capital Partners III, Iris Acquisition,
Landcadia Holdings IV, and OmniLit Acquisition. All four have a 90-97% fall in
CRSP shares outstanding from November to December 2022, with unchanged split
factors. The [OmniLit 2022 annual report](https://www.sec.gov/Archives/edgar/data/1866816/000149315223002997/form10-k.htm)
confirms substantial December redemptions; [Thunder Bridge's filing](https://www.sec.gov/Archives/edgar/data/1815753/000121390023012835/ea173935-8k_thunderiii.htm)
also documents December redemption payments. This supports investigating
corporate-action timing and source alignment; it does not establish which
individual holdings are wrong. The flagged positions remain unresolved.

The follow-up review is reproducible with `python src/holdings_pipeline/audit_s12_ownership.py`
after processing 2022Q4 and retaining the supplemental evidence cache at
`_data/raw/s12/ownership_review_2022Q4`. It writes a Chinese evidence report,
57 position-level evidence rows, and machine-readable findings under
`_output/s12/2022Q4/ownership_review`, and attaches them to the quality report.
The review manifest `design/s12_2022q4_ownership_evidence.json` contains source
links and judgments only; it is never a numerical override table.

The four CRSP denominators reconcile to issuer-disclosed Class A shares within
thousand-share rounding. The four firms still exceed 100% using only RDATE
2022-12-31 reports. A fresh bounded WRDS query matches the annual cache, and
none of the 57 selected positions changes share count across available FDATEs.
Original fund filings reproduce the major positions, with several valued at
redemption prices. First Trust's year-end N-PORT XML and portfolio exhibit
disagree. These findings support a redemption/source-alignment conflict, but
do not establish replacement balances or justify setting positions to zero.
Unlisted founder Class B shares must not be inserted into the denominator at
the Class A price without an explicit, consistently applied research rule.

`clean_s12.py` now always regenerates report-date ownership decomposition and
security-level review rows, including report age, contextual report-month
SHROUT and individual ownership flags. These diagnostics never filter or
rescale holdings. The detailed 2022Q4 source investigation is an explicit
second step; rerun it after cleaning to refresh the evidence annotation.

The pilot's 37.97% CUSIP match rate is calculated against all selected S12
positions. A WRDS stock-name spot check of the 20 most frequent unmatched codes
included ASML, Roche, Nestle, Tencent, and Kweichow Moutai. Do not interpret that
rate as coverage of a prefiltered US-equity universe, or assume every unmatched
position is foreign. The quality report separates codes absent from the cached
CRSP name history from codes present outside the report-date validity interval.
The local `_output/s12/2022Q4/unmatched_source_spotcheck.json` preserves that
one-off source query and its results; recurring diagnostics are regenerated by
`clean_s12.py` from the cached raw inputs.

### Decisions for the combined pipeline

- **Double counting between s12 and s34:** the rule for combining the two sources (step 4).
- **Delisting returns:** confirm that CRSP's new format already includes them in `mthret`.
- **One universe vs. several:** the relative valuation benchmark uses 4 characteristics, while comovement and portfolio prediction use 6. This design reads Appendix D.1.2 as one universe for everything: [layer 3](03_preprocessing.md) requires all eight characteristics to be non-missing. Write this choice in the README.
