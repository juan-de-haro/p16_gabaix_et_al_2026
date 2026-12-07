The validation of the clean S12 sample, across quarters. Written by `doit s12`
(`summarize` in `src/holdings_pipeline/s12_history.py`) from the validation
report of each quarter (`_output/s12/YYYYQn/validation.json`) and the clean
holdings, to `_output/s12_history/`. `doit s12` fails if a quarter does not
reconcile.

| Dataframe | One row per | What it says |
|---|---|---|
| `s12_quarterly_coverage` | quarter | Funds, firms and positions kept, dollar holdings, the share of candidate rows matched to CRSP, checks passed, and ownership flags |
| `s12_validation_by_quarter` | check | Whether each validation check passed, one column per quarter |
| `s12_exceptions` | flagged firm and quarter | Company identifier, total ownership and count of funds for each exception. This table stays in the internal catalog |
