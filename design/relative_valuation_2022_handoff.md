# 2022 S12 relative valuation: integration handoff

Status: exploratory within-quarter evaluation, ready for team review. Uses the
new five-day S12 report window and common preprocessing. RS-L, text
embeddings and 2005–2022 historical evaluation remain outstanding. Do not label
these 2022 means as the paper's historical averages or a temporal forecast.

## Run and provenance

After pulling the clean S12 and JKP inputs and generating the RS and
placebo embeddings, run `uv run doit relative_valuation`, then
`uv run doit figures`. The benchmark follows the layout of the other
benchmarks (return comovement, managed portfolio):

- `relative_valuation:<quarter>`, one subtask per quarter of the sample
  (`sample_quarters()`, 2005Q1-2025Q4, the quarters `task_preprocess` builds), scores K=4
  (base), K=10 (large) and K=128 and writes
  `_data/benchmarks/relative_valuation/{split,predictions,results}/<quarter>.parquet`
  and `metadata/<quarter>.json`. A changed input reruns only its quarter.
- `relative_valuation:summary` averages the quarterly RV (eq. 15) over one
  window per period (`PERIODS` in `settings.py`), `replication` (2005Q1-2022Q4)
  and `update` (2023Q1-2025Q4), in `summary/results.parquet`.
- `figures:figure05_relative_valuation` and
  `figures:figure06_relative_valuation_emb_plus_chars` draw Figures 5 and 6
  from the `replication` window, in `_output/figures/<name>/`; the subtasks
  with `_update` added draw them from the `update` window.

Paths come from `settings.py` (`DATA_DIR`, `OUTPUT_DIR`, `START_DATE`,
`END_DATE`). Metadata records input and output hashes, the git commit and
whether the tree was dirty, and the seconds each quarter took; the runner
rejects embeddings when their recorded source holdings hash or asset output
hash does not match the actual files. The multi-model comparator verifies the
same firm coverage, split, target and external placebo for every model. The
placebo, beta and characteristics are scored once per quarter and K, not once
per RS model. The ridge regressions run with one BLAS thread: with a thread per
core, a quarter took minutes instead of under a minute.

Inputs are local licensed WRDS data; paths and hash values in generated reports
are not a substitute for access. A run with independently downloaded inputs can
legitimately have different hashes; compare data and sample before interpreting
differences. Check `code.dirty` in the metadata before treating a run as a release artifact.

## Method and limits

The quarter's common universe is used to winsorize characteristics and estimate
log market equity on log book equity. On that cross-section, split firms 80/20
(seed 32800) and fit ridge with 10-fold CV and fold-internal scaling. Score is
1 - Var(test residual - fitted residual) / Var(test residual). The conventional
out-of-sample SSE R² is also saved. Placebo uses the same K as the RS model.
The valuation target and clipping use all firms in the quarter, including test
firms; RS embeddings use the quarter's full holdings including test firms.
This is a transductive cross-sectional test, not isolated forward forecasting.

## Local 2022 results (December 3-4)

The four quarters contain 2,064 / 2,067 / 2,080 / 2,088 firms. Each quarter
uses its own deterministic firm split; all models share it. Selected
four-quarter average variance scores (not the paper's long-run average):

| Model | K=4 | K=10 | K=128 |
|---|---:|---:|---:|
| Placebo | -0.14% | -0.15% | -0.07% |
| Beta | 0.97% | 0.97% | 0.97% |
| Four characteristics | 12.37% | 12.37% | 12.37% |
| RS-Binary | 26.71% | 47.36% | 70.40% |
| RS-Ranks | 32.60% | 57.78% | 65.30% |
| RS-L-0 | 32.97% | 47.43% | 59.18% |
| RS-L-Min | 33.94% | 64.73% | 70.02% |

K=10 (the paper's large model) added on December 4; K=4 and K=128 are
unchanged by the restructuring. Figures 5 and 6 draw K=4 and K=10.

These are preliminary results under the currently implemented scoring and
normalization choices. Check against the assigned paper's precise training,
sample, ridge and Figure 5–7 conventions before claiming replication.
