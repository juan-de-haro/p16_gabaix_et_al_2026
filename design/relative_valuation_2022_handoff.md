# 2022 S12 relative valuation: integration handoff

Status: exploratory within-quarter evaluation, ready for team review. Uses the
new five-day S12 report window and team common preprocessing. RS-L, text
embeddings and 2005–2022 historical evaluation remain outstanding. Do not label
these 2022 means as the paper's historical averages or a temporal forecast.

## Run and provenance

After pulling the clean S12 and JKP inputs and generating the team RS and
placebo embeddings, run `uv run doit relative_valuation_team`. It consumes all
four quarters of the fixed sample, selecting K=4 and K=128 features, and stores
unique runs under `_output/relative_valuation/team_comparison/<run>/`.
`latest.json` points to the last successful run; prior runs are not overwritten.
The task depends on the quarterly firm, holdings, asset and metadata files and
rebuilds if a recorded output disappears. No external text API calls are needed
for this task. The task is also in the default task list, pending team review.

For each quarter and dimension, `metrics.csv`, `predictions.parquet`,
`metadata.json` and comparison figures are saved. Metadata records input and
model output hashes; the runner rejects embeddings when their recorded source
holdings hash or asset output hash does not match the actual files. The
multi-model comparator verifies the same firm coverage, split, target and external
placebo for every model. `mean_by_model.csv` is an equal-weighted mean over the
four quarter-level scores, not a pooled model or 2005–2022 historical mean.

Inputs are local licensed WRDS data; paths and hash values in generated reports
are not a substitute for access. A run with independently downloaded inputs can
legitimately have different hashes; compare data and sample before interpreting
differences. This research run was produced from a dirty working tree; verify
and rerun after code review/commit before treating it as a release artifact.

## Method and limits

The quarter's common universe is used to winsorize characteristics and estimate
log market equity on log book equity. On that cross-section, split firms 80/20
(seed 32800) and fit ridge with 10-fold CV and fold-internal scaling. Score is
1 - Var(test residual - fitted residual) / Var(test residual). The conventional
out-of-sample SSE R² is also saved. Placebo uses the same K as the RS model.
The valuation target and clipping use all firms in the quarter, including test
firms; RS embeddings use the quarter's full holdings including test firms.
This is a transductive cross-sectional test, not isolated forward forecasting.

## Local 2022 results (December 3)

The four quarters contain 2,064 / 2,067 / 2,080 / 2,088 firms. Each quarter
uses its own deterministic firm split; all models share it. Selected
four-quarter average variance scores (not the paper's long-run average):

| Model | K=4 | K=128 |
|---|---:|---:|
| Placebo | -0.14% | -0.07% |
| Beta | 0.97% | 0.97% |
| Four characteristics | 12.37% | 12.37% |
| RS-Binary | 26.71% | 70.40% |
| RS-Ranks | 32.60% | 65.30% |
| RS-L-0 | 32.97% | 59.18% |
| RS-L-Min | 33.94% | 70.02% |

These are preliminary results under the currently implemented scoring and
normalization choices. Check against the assigned paper's precise training,
sample, ridge and Figure 5–7 conventions before claiming replication.
