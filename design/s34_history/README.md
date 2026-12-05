# S34 history, 2005Q1–2025Q4

`quarterly_coverage.csv` summarizes the clean S34 data of every quarter from
2005Q1 to 2025Q4, one row per quarter, with the columns that
`src/holdings_pipeline/s34_history.py` documents. The pipeline writes the same
table for the sample quarters only, to `_output/s34_history/quarterly_coverage.csv`.
This copy keeps the full history, which takes hours to rebuild, as
`design/s12_history/` does for S12. It starts in 2005Q1, the start of the
paper's sample; `design/s12_history/` starts in 2002Q1.

## How it was made

With the code of commit `d897f9e` (2026-12-04) and the pipeline's matching policy
(the historical-CUSIP fallback off):

```bash
uv run python src/holdings_pipeline/pull_s34.py --names
uv run python src/holdings_pipeline/pull_s34.py --start 2005Q1 --end 2025Q4
uv run python src/holdings_pipeline/clean_s34.py --start 2005Q1 --end 2025Q4
uv run python src/holdings_pipeline/s34_history.py --start 2005Q1 --end 2025Q4 \
    --out design/s34_history/quarterly_coverage.csv
```

The two `pull_s34.py` commands download from WRDS; skip them when the raw files
are already in `_data/raw/s34/`. These commands run outside doit, so they do not
change the sample in `src/settings.py`.

## What to read in it

Two changes come from Thomson Reuters, not from our code:

- 2011Q1–2017Q3: after its 2011 data migration, TR regenerated the data, and some
  holdings of widely held firms are missing (WRDS note "S12/S34 Regenerated Data
  2010–2016"). The totals here barely move (4,202 firms in 2010Q4, 4,116 in 2011Q1),
  because other firms offset the missing ones; the gap shows firm by firm, and more
  clearly in `design/s12_history/`.
- From 2011, and heavily from 2017Q4: TR records some holdings under a CUSIP the
  security only received later. With the fallback off they are not matched:
  `cusip_match_pct` falls from 98.20 in 2017Q3 to 89.59 in 2017Q4 (89.70 in 2018Q1,
  the known exceptions in `tests/test_validation_s34.py`), and the firms from 3,958
  to 3,408.
