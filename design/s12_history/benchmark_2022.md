# 2022 S12 acquisition benchmark

Both cold runs used the same local project environment, an empty local raw cache and WRDS. The baseline is the recorded all-vintage PR #6 benchmark. The current run fetched 2022 in isolation, including its report headers and supporting CRSP names and monthly records. Independent WRDS row counts and local file checksums are included. Times are individual observations and will vary with WRDS load. Other historical jobs were active during the current run. The WRDS source-bound preflight is timed separately. Neither time includes quarterly cleaning or matrix construction.

| Metric | All-vintage pull | Selected pull with five-day audit |
| --- | ---: | ---: |
| S12 position rows downloaded | 26,538,429 | 7,465,185 |
| All rows downloaded, including auxiliary data | 26,780,870 | 8,126,695 |
| All downloaded Parquet files, MiB | 200.7 | 47.2 |
| Full cold annual acquisition, seconds | 369.17 | 289.73 |
| Query execution and fetching across streamed tables, seconds | 345.71 | 182.56 |
| Arrow construction across tables, seconds | 8.50 | 1.83 |
| Parquet writing across tables, seconds | 6.87 | 1.31 |
| S12 position file alone, seconds | 350.87 | 164.29 |

The current pull transferred 71.87% fewer S12 positions. The observed cold acquisition ratio was 1.27×. The current run spent 99.9 seconds on its separate SQL audit, which counts candidate positions, funds and dated firms before and after the timing screen. This audit is included in the acquisition wall time and separate from the streamed query/fetch line. Counting time was included in the old run and was not timed separately. The SQL preflight added 10.82 seconds, giving 300.56 seconds for the new run with preflight. The project-wide average can differ because CRSP inputs are shared across years.

The current S12 annual tables and audit took 271.36 seconds, with 314,841 report headers. The shared CRSP stage for 2022 took 18.32 seconds and final checksum verification took 0.05 seconds. Query execution and fetching combine WRDS work, network time and local cursor decoding. Arrow conversion accounted for 0.63% of the new acquisition wall time. The existing bounded-memory writer was retained.

An earlier prototype downloaded 8,399,156 S12 rows in 186.33 seconds before adding the five-day filter and before/after audit from PR #21. That experiment used a simpler count.

## Final holdings on archived all-vintage inputs

We reran the PR #21 five-day cleaner directly against the original all-vintage raw position, price and names files for each requested spot check. We verified each archived SHA-256 and used the original WRDS counts. Both routes use the same five-day rule and legacy mapping in these quarters. Comparison uses the complete key, schema and every data field, with exact equality after sorting.

| Quarter | Final positions | Keys removed | Keys added | Changed common rows |
| --- | ---: | ---: | ---: | ---: |
| 2005Q2 | 555,224 | 0 | 0 | 0 |
| 2010Q3 | 174,395 | 0 | 0 | 0 |
| 2017Q4 | 1,252,569 | 0 | 0 | 0 |
| 2022Q4 | 1,735,866 | 0 | 0 | 0 |

Across 2005Q1–2022Q4, the earlier SQL-only comparison had zero differences against the original pre-window output in all 72 quarters. The [current reconciliation](historical_comparison.csv) records the intentional change from the five-day rule and compares the final output against PR #21 for all 96 quarters.

## Reproduce the timing

Point `DATA_DIR` at a new empty local directory and run `uv run python src/holdings_pipeline/s12_extract.py --year 2022 --mapping msenames`. Measure elapsed time around the command for a result that includes the WRDS bounds check. Each Parquet file has a JSON sidecar with row counts and query/fetch, Arrow, Parquet and wall timings. The annual console line gives the independent SQL audit time. Keep the original data root to reproduce normal warm-cache behavior. The CRSP stage has since moved to `pull_crsp.py`, so this command now times the S12 tables only. Run `uv run python src/holdings_pipeline/pull_crsp.py` separately for the CRSP inputs; it covers every sample year rather than 2022 alone.
