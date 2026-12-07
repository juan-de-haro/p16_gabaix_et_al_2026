# Historical S12 holdings, 2002Q1–2025Q4

The historical build produces one S12 fund–company holdings file per quarter. The 2002–2022 period covers the replication years and 2023–2025 extends the sample. The joint S34/JKP pilot remains at 2022Q4.

## Run the build

Configure your WRDS login and `WRDS_USERNAME`. On Windows the project also expects `USER` in the local `.env`. Sample dates are fixed in `src/settings.py`. Use the project root for these commands.

```bash
uv sync --locked
uv run doit s12
uv run doit s12_quarter:2022Q4
uv run pytest
```

The default `uv run doit` includes the same S12 task. An annual task (`s12_year:2022`, for example) retrieves all S12 report headers and the selected position rows for its four quarters. SQL selects the latest report date and earliest eligible file vintage per fund and quarter, applies the inclusive five-day window, and joins to the set of historically valid CUSIPs. The cleaner checks date-specific links and stock eligibility. Read [the five-day comparison](five_day/README.md) for the change in sample composition.

Verified annual caches in `_data/raw/s12/<year>/` are reusable across runs. The cache includes the SQL, parameters, counts, checksums and independent WRDS counts. The writer recognizes and refreshes the earlier candidate-only extract that predates the five-day screen. Use a separate `DATA_DIR` for an alternate names-table experiment. The CRSP inputs come from a separate task, `doit crsp` (`pull_crsp.py`), which reads no S12 table. Its monthly partitions in `_data/raw/crsp/msf_v2/` run from the first sample year through the last year CRSP covers, which includes the file dates after the sample needed for split adjustments. Its names projections in `_data/raw/crsp/names/` are shared across quarters. To take newer CRSP data, run `uv run doit forget crsp` before the build. The 92 quarters through 2024Q4 use `crspm.msenames`. The four 2025 quarters use `crsp.stocknames_v2`. The build checks the WRDS source bounds before processing and reuses a receipt that covers the complete fixed sample. To refresh the receipt from WRDS explicitly, run `uv run doit run -a s12_sources`. `uv run doit s12_legacy_preflight` checks the original legacy-only requirement and reports the four uncovered quarters. Up to three workers share WRDS connection slots for a given data root.

## Review the outputs

| File | Interpretation |
| --- | --- |
| [Quarterly coverage](quarterly_coverage.csv) | Mapping source, selected candidate rows, final funds, companies, positions and USD holdings, candidate match rate, timing and validation status for each quarter. |
| [Validation by quarter](validation_by_quarter.csv) | Fifteen checks, including independent WRDS selected-position counts and ownership diagnostics. |
| [Independent pytest results](pytest_validation/README.md) | Outcomes for all 15 tests in each of the 96 quarters and a company-level reconciliation of the ownership flags. |
| [Ownership exceptions](exceptions.csv) | Each flagged company and quarter, ownership percentage and number of funds. Flagged observations remain available for review. |
| [Final holdings reconciliation](historical_comparison.csv) | Exact comparison of the keys, schemas and every field with the independently produced PR #21 five-day outputs. |
| [2022 timing and scope](benchmark_2022.md) | Cold downloads, timing breakdown and holdings-row counts for the old and optimized pull. |

The generated copies of the first three tables live in `_output/s12_history/`. The console and `_output/s12/pull_summary.csv` identify downloaded, cached, failed or missing quarters. A cached status requires the recorded SQL and parameters, both annual file checksums and agreement with the independent quarterly counts. The 15 cleaning checks live in `_output/s12/<quarter>/validation.json` alongside the HTML report. Final model inputs use the key `quarter × investor_id × permco` in `_data/clean/s12/<quarter>/holdings_s12.parquet`. Holdings amounts are in USD.

`selected_candidate_rows` counts raw rows after SQL selection, including the five-day window. `candidate_match_pct` measures unique date-valid matches among the downloaded positive-share, valid-format candidate positions. Pre-optimization matching included positive-share positions whose CUSIPs never appeared in CRSP. Those percentages have different denominators.

## Validation results

Across the 96 quarters, WRDS and the local selected caches agreed on 95,139,468 candidate position rows. Cleaning produced 84,944,987 fund–company–quarter positions. An immediate rerun reported 96 verified cached quarters, zero new downloads, zero missing quarters and zero failed quarters.

| Sample | Quarters | Final fund–company positions | Passed all 15 checks | Quarters with ownership flags | Company–quarter flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2002–2024, legacy names | 92 | 78,852,640 | 76 | 16 | 24 |
| 2025, v2 names | 4 | 6,092,347 | 3 | 1 | 1 |
| Full sample | 96 | 84,944,987 | 79 | 17 | 25 |

All structural checks passed. The ownership flags affected 23 distinct companies. For the 12 quarters in 2002–2004, seven passed every check and five had only ownership warnings. The largest was PanCanadian Energy at 7,692.68% in 2002Q1. The single 2025 flag was SPAR Group at 465.15% in Q4. These percentages are the reported S12 holdings divided by the CRSP eligible company equity at quarter end.

All 96 final files matched the reviewed five-day outputs on schemas, keys and every data field. Four additional end-to-end checks ran the current five-day cleaner on archived all-vintage inputs. Each matched the selected SQL route exactly. The [2022 timing report](benchmark_2022.md) lists the four quarter-specific results.
