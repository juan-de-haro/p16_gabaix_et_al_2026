# S12 five-day report window, 2002Q1–2025Q4

Each quarter compares final S12 holdings with and without the report-date rule in Appendix D.1.1 of *Asset Embeddings*. For each fund, select the latest report in the quarter at its earliest eligible S12 file vintage. Keep it when its report date is zero to five calendar days before quarter end, inclusive. A later file vintage is eligible.

| Review file | Contents |
| --- | --- |
| [Quarterly comparison](quarterly_comparison.csv) | Funds, fund–company positions, company counts and quarter-end USD holdings before and after filtering. Each quarter identifies its mapping source. |
| [Validation by quarter](validation_by_quarter.csv) | All 15 checks for each of the 96 quarters. |
| [Ownership exceptions](ownership_exceptions.csv) | Company, PERMCO, ownership percentage and number of reporting funds before and after filtering for every company-quarter flagged in either sample. |

One position is a single fund holding a single company in one quarter. The dollar denominator for `holdings_pct_removed` is the original quarter's matched equity value. Quarterly dollar amounts are successive snapshots. The comparison sums each quarter's final positions with the same prices, split factors and company market capitalizations on both sides.

## Mapping used in 2025

The 92 quarters through 2024Q4 use `crspm.msenames`. Its name intervals end on December 31, 2024. Both sides of each 2025 comparison use the historical CUSIP and dated security and exchange attributes in `crsp.stocknames_v2`. All 96 quarters use `crspm.msf_v2` for monthly prices and share data.

In the separate 2024Q4 mapping comparison before the timing screen, v2 added 102 NewtekOne positions worth $52.44 million. Dollar holdings matched for every fund–company position common to the two mappings.

## Results

The window removed 16,222,948 of 101,167,935 fund–company–quarter positions, leaving 84,944,987. The largest reduction in quarterly dollar holdings was 40.05% in 2010Q3. In 2022Q4 the filter removed 1,917 of 21,101 funds, 199,742 positions and $584.04 billion (3.5825%).

All 96 quarters passed the timing check. All 15 checks passed in 79 quarters. The remaining 17 quarters flagged only company ownership above 100%. Of the 30 original company-quarter warnings, 25 persisted and five fell below the threshold. Flagged holdings remain in the sample. The largest remaining flag was PanCanadian Energy at 7,692.68% in 2002Q1. SPAR Group remained at 465.15% in 2025Q4 because all seven funds reported on December 31.

## Reproduction

The reviewed baseline uses the same quarterly inputs and a fixed mapping on both sides. The comparison reconciled the post-window candidate row counts to independent WRDS SQL counts. Every retained fund–company key, share count and dollar value matched the corresponding pre-window holding. Aggregate company ownership was recalculated over the remaining funds.

With the project environment and WRDS credentials configured, the following rebuilds a quarter with server-side report selection. The annual extract writes all four report quarters, the full report headers and both sides of the candidate-count audit. Use a separate `DATA_DIR` and `OUTPUT_DIR` when preserving a baseline for comparison.

```sh
uv run python src/holdings_pipeline/s12_extract.py --year 2022 --mapping msenames
uv run python src/holdings_pipeline/pull_crsp.py
uv run python src/holdings_pipeline/clean_s12.py --selected-cache --quarter 2022Q4
```

Repeat the annual pull once per year and the clean step once per quarter. For 2025 use `--year 2025 --mapping stocknames_v2`. The year and the quarter must be in the sample, `START_DATE` to `END_DATE` in `src/settings.py`; the scripts take no other dates. The main `doit s12` route applies the five-day rule during the SQL pull and checks it in the Python cleaner. The filter log distinguishes rows, funds and date-linked firms lost at the timing step from the final fund–company positions in the quarterly comparison.

To regenerate all three CSVs, point the comparison command at the archived pre-window holdings, post-window holdings and post-window validation reports. Each input directory contains quarter subdirectories. Use additional `--panel` arguments if individual years are stored separately.

```sh
uv run python src/holdings_pipeline/compare_s12_window.py \
  --panel 2002 2024 crspm.msenames BEFORE_LEGACY AFTER_LEGACY REPORTS_LEGACY \
  --panel 2025 2025 crsp.stocknames_v2 BEFORE_V2 AFTER_V2 REPORTS_V2 \
  --output _output/s12_five_day_review
```
