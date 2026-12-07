# S12 validation with pytest, 2002Q1–2025Q4

All 15 checks passed in each of the 96 quarters. The tests cover 84,944,987 final fund–firm positions. They recompute the checks from the saved files and compare the selected raw row counts with the independent WRDS counts saved during extraction. This run made no new WRDS queries.

| CRSP names table | Quarters | Passed / run | Quarters with ownership flags | Flagged company–quarters | Added | Cleared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `crspm.msenames`, 2002Q1–2024Q4 | 92 | 1,380 / 1,380 | 16 | 24 | 0 | 0 |
| `crsp.stocknames_v2`, 2025Q1–2025Q4 | 4 | 60 / 60 | 1 | 1 | 0 | 0 |
| Full sample | 96 | 1,440 / 1,440 | 17 | 25 | 0 | 0 |

## Review the results

- [Quarterly results](quarterly_results.csv) gives coverage, the mapping source and each test outcome. There were no failures, errors, skips or missing cases. Each check name corresponds to a function in the [test module](../../../tests/test_validation_s12.py).
- [Ownership reconciliation](ownership_reconciliation.csv) compares observed and listed ownership percentages and fund counts by quarter and PERMCO. All 25 pairs matched the [existing exception list](../exceptions.csv), covering 23 distinct companies. The other 79 quarters had no ownership flags.

The [build summary](../validation_by_quarter.csv) marks ownership above 100% as a warning. Pytest recomputes each firm's ownership by summing holding value divided by firm market equity across funds. Above `1 + 1e-6`, a firm must be on the exception list for that quarter. A newly flagged firm or a listed firm that drops below the threshold fails the test. Passing confirms that the list still describes the saved data. The reported percentages remain open to economic interpretation. The largest was PanCanadian Energy in 2002Q1 (7,692.68%). SPAR Group in 2025Q4 (465.15%) was the only flag in the four quarters using the newer names table.

## Reproduce the checks

Set `DATA_DIR` to the existing S12 data directory and run the following command from the repository root.

```bash
uv run pytest tests/test_validation_s12.py
```

Pytest discovers saved quarters within the configured sample. To reproduce this full report, the data directory must contain all 96 clean quarter directories, the 24 annual raw extracts and their independent WRDS count receipts. With no clean quarter present, all 15 checks skip. A partially populated data directory tests only the quarters present, so check the quarter count when comparing runs. The [validation notebook](../../../src/notebooks/06_validate_s12.ipynb.py) lists every test and its acceptance rule.

## 2022Q4 cross-check

The pilot and the full-history run both passed all 15 checks for 2022Q4. The raw extract contained 1,933,575 selected positions for the quarter and 7,465,185 for 2022. Both counts matched their WRDS references. The cleaned quarter had 1,735,866 fund–firm positions and five firms above the ownership threshold. The earlier six-firm handoff included Corner Growth Acquisition. Its ownership fell from 105.55% to 99.46% under the five-day reporting rule.

In a temporary copy of the pilot, duplicating one fund–firm position increased the row count to 1,735,867. The duplicate triggered three failures. The fund–firm key appeared twice, the fund's portfolio weights no longer summed to one, and the firm-level dollar total no longer matched the security-level total. The other 12 tests passed. All seven original input files retained their checksums. A separate run on an empty data directory skipped all 15 checks.
