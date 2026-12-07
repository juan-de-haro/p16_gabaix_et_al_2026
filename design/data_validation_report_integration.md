# Data validation report integration

This is a coordination note for `reports/sections/data_validation.tex`. It
does not add validation tests or replace the team's notebooks and exhibits.
The figures below are teammate-reported evidence, not a claim that the draft's
author independently reran the licensed inputs. Verify the final commits and
code-generated outputs before incorporating numerical results into the report.

## S12 evidence from Zonglin

- [PR #71](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/pull/71)
  reports 15 real-data checks in each of 96 quarters, 2002Q1–2025Q4: 1,440
  passed in the archived run. The current 2005Q1–2025Q4 sample was separately
  rerun after syncing main: 1,260 checks passed over 84 quarters, with 16 of
  the 25 ownership flags. CI without the data skips these checks. Ownership above `1 + 1e-6`
  was reconciled to the known exception list; passing that reconciliation does
  not resolve the underlying economic warning. The original values were kept.
- The full audit has 25 flagged firm-quarters; 16 fall in 2005Q1–2025Q4.
  According to [Zonglin's review](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/pull/80#issuecomment-7474774837),
  model filters remove 14 of those 16. Mylan falls to 6.24% when recalculated
  on retained funds. Brookfield remains above 100%: 114.69% in clean S12 and
  100.62% across funds used to train the saved 2022Q4 embeddings.
- Zonglin reports that excluding Brookfield, retraining RS-Binary and rescoring
  the 12 update quarters changes the mean from 19.56% to 19.71%. This is a
  sensitivity check for this specific exception, not proof that all data
  issues are immaterial. Verify the final sensitivity artifacts and provenance
  before using these figures in the report.
- #71 is merged. The update analysis in [#77](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/pull/77)
  is merged into the pilot branch and awaits integration to main through #87.

## S34 and extension evidence from Yanne

[Yanne's review](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/pull/80#issuecomment-7474245116)
identifies the following intended inputs from #39/#65:

- The committed S12 and S34 coverage histories cover 2002Q1–2025Q4. #39 has
  integrated the rebuilt S34 history into main.
- The sample table's displayed cross-section is 2022Q4; the source-comparison
  benchmark covers 2022Q1–2022Q4. The S12TYPE5 mapping window is
  2021Q1–2023Q4; the actual overlap audit is limited to sample quarters within
  that window. None of these is a full-history valuation or overlap comparison.
- The report references `tab:dc-counts`, `fig:dc-coverage` and `tab:dc-breaks`
  from merged #65 rather than duplicating the exhibits. Confirm the actual
  generated artifacts and their values in the final report build.
- Yanne reports documented coverage changes in 2011Q1 and 2017Q4. S12 and S34
  match-rate denominators differ, so their levels are not directly comparable.
  Check the final generated table/caption before reporting quantitative changes.

## Integration and final checks

- CRSP: `clean_firm_monthly.py` rejects duplicate selected security-months and
  duplicate firm-months, and checks that nonmissing firm returns are finite and
  at least -1. These are construction checks, not a separate source audit.
- JKP: `tests/test_validation_jkp.py` checks the saved filter log's aggregation
  step, unique quarters and observation/firm counts; it skips if that log is
  missing. On 2026-12-07 both tests passed against the locally saved 2022Q1–Q4
  pilot log (`_data/rv_rebuild_20261203/clean/jkp/filter_log_jkp.parquet`,
  SHA-256 `20b82a99b1dace7dcc0a20a767a027cf67f9514088dd4527b880c45f99c24b3a`).
  This does not establish a final-sample result. The CRSP and JKP notebooks list the remaining
  index/market-equity reconciliations and coverage checks as TODO. Confirm the
  final runs and sample coverage before claiming any result.
- Replace numerical placeholders with code-generated values from accepted
  versions. Distinguish passed real-data checks, CI skips and ownership warnings.
- Reconcile filter counts only where definitions and denominators match.
  Include the extension section and explicit report dependencies for the
  selected generated tables, figures and macros; avoid duplicate exhibits.
- Verify the full report with real artifacts, its references, sample labels,
  missing-input behavior and remaining placeholders. A preview compile alone
  does not establish that the final artifacts or clean-clone build work.
- #39 leaves the S34 extension out of the default run; after #65's integration,
  final report and ChartBook outputs still need real-artifact verification.

## Local missing-output check (2026-12-07)

The report references `tab:dc-counts`, `fig:dc-coverage` and `tab:dc-breaks`,
which are defined in the merged extension section. The committed history
tables generated the coverage figure and break table locally. The local pilot
does not contain `sample_counts.tex` or the matching S34 preprocessing filter
log. A separate local clean S34 filter log contains only 2022Q4: all eight tests
in `tests/test_validation_s34.py` passed against that one-quarter log. This is
not an all-quarter result; the known-exception test does not check quarters
absent from the log.

A subsequent isolated 2022Q4 diagnostic rebuilt the S34 preprocessing log
from the local 2022Q4 clean S34 inputs and the JKP inputs in
`_data/rv_rebuild_20261203`. Using the S12 clean and preprocessing logs from
that same pilot, all four 2022Q4 `test_validation_sample_counts.py` checks
passed, including clean-to-preprocessing reconciliation for both sources.
The local pilot's S12 clean count differs from the separate original `_data`
S12 clean log, so these files must not be mixed. The generated diagnostic table
is in `/private/tmp/p16_s34_q4_output/data_comparison/`; it is not committed
and has not been reconciled with Yanne's final run. It verifies neither the
other 2022 quarters nor the full-history S34 logs. Keep the report's S34
placeholder until the final artifact and scope are confirmed.

For comparison with Yanne's final run, the Q4 diagnostic reports the following
aggregate counts (holdings / investors / firms):

| Layer | S12 | S34 |
|---|---:|---:|
| Clean, aggregated to PERMCO | 1,735,866 / 19,184 / 4,995 | 1,203,720 / 6,763 / 5,076 |
| After firm-universe and common-sample filters | 1,428,020 / 10,662 / 2,088 | 950,529 / 4,714 / 2,099 |

These are diagnostic aggregates, not a substitute for reconciling the final
run's generated table.

The Q4 clean S12, clean S34, preprocessed S12, and rebuilt preprocessed S34
filter-log SHA-256 hashes were respectively `ffb8ca1df02ac8ae09a2dc3a6144e6a3883fa091b34c72216fa141ebd90f2042`,
`a498ecf9b3cbc348530a5a88dda30d979b783a8afabe4234bed7a243513e58ab`,
`2ffccfbcb3051a7692ad6f5bd8f2bbbf64b542a8ab86acd3e4a41d61208a8594`, and
`bbd564c30f106dd21f387fdbd89426fef925bcea32859f025d717a0a15ba75af`.

An isolated XeLaTeX preview with the coverage outputs present and the other
extension outputs absent completed successfully while invoking the section's
visible DRAFT fallback for `sample_counts.tex`, the overlap table, the source
comparison table/figure and supporting files. The report task tracks whether
extension outputs change via a hash but intentionally does not require or
generate them. Therefore, a successful preview or report compile alone is not
evidence that those exhibits exist. Before final submission, run and validate
the extension on the agreed inputs, inspect the generated artifacts, and check
the final PDF contains no DRAFT boxes or unresolved placeholders.
