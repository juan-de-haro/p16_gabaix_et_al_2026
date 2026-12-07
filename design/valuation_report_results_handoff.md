# Relative valuation report: historical results handoff

The section in `reports/sections/relative_valuation.tex` now describes the
Figures 5 and 6 historical results. Its numerical macros must be generated from
the same run as the figures and loaded **before** the section. The checked
reference is the `figures` branch at commit `7621f602f18d3c654e5c7c81e1de4b3fe0e64503`:
2005Q1–2022Q4, 72 quarters; `paper` and `sample` cover the same quarters. The
summary metadata records that Word2Vec was not saved in any quarter.
On 6 December Juan confirmed that his earlier reference to 2002–2022 was
the broader pipeline data range; the plots use 2005Q1–2022Q4. This agrees
with the 72-quarter window in the checked summary metadata and figure CSVs.
That confirmation does not independently verify the quarterly input hashes or
the changes in the dirty working tree.

With that run's files present at their normal paths, for example:

```sh
PYTHONPATH=src uv run python -m benchmarks.relative_valuation.report_macros \
  --figure5 _output/figures/figure05_relative_valuation/figure05_relative_valuation.csv \
  --figure6 _output/figures/figure06_relative_valuation_emb_plus_chars/figure06_relative_valuation_emb_plus_chars.csv \
  --summary _data/benchmarks/relative_valuation/summary/results.parquet \
  --metadata _data/benchmarks/relative_valuation/summary/metadata.json \
  --output _output/figures/figure05_relative_valuation/relative_valuation_macros.tex
```

`doit relative_valuation_macros` generates the file; the project report task
depends on it and `reports/report.tex` inputs it before the section. The
generator checks
the summary hash, figure values, window and the comparative claims in the
prose, and rejects runs that no longer support those claims. The final report
build tracks these inputs and the PDFs as dependencies. The update subsection
and other report sections still contain placeholders to resolve before release.

**Figure 7:** the `figures` branch now includes the 2022Q4 text run's metadata,
split, predictions and results, as well as its figure CSV and PDF. The report
macro task verifies the three output hashes against the metadata, common test
firm identities across all scored models, the score reconstructed from each
prediction group, and the plotted CSV values. The checked run has 2,088 firms,
1,670 train and 418 test; Word2Vec is omitted. It is a single-quarter,
within-quarter comparison, not the 2023–2025 update. The Cohere UMAP settings
(100 neighbours, minimum distance 0, Euclidean) were selected partly by
reference to paper scores. The run metadata records `dirty: true`. On 6 December,
Juan said the uncommitted change was likely `settings.py`, changed to cover
2002–2022. This was his recollection, not a verified diff or a definitive
inventory of all changes. He has not yet confirmed that the input files listed
in metadata are the exact files used; neither the diff nor those inputs has been
independently verified. The
historical summary metadata also records `dirty: true`; the `figures` commit
describes an uncommitted date change, but the full set of working-tree changes
has not yet been independently verified. Neither issue should be represented
as resolved in the final report. The generated per-firm split and predictions
are review inputs and should not be copied into the report or public site.

No historical run was reproduced for this section. The summary parquet hash
matched metadata, the CSV matched parquet, and both Figure 5 and 6 tables
matched the summary at floating-point precision. The CSV and PDF outputs are
not independently regenerated here. This is the paper-period run, not an
update through 2025.

## Update-period integration

The report has separate pending slots for updated Figures 5, 6 and 7, consistent
with the proposed report structure in PR #73. The planned window for Figures 5
and 6 is 2023Q1–2025Q4; Figure 7 is planned for 2025Q4. These are requested
windows, not confirmed completed runs. No update results or rankings are claimed.

Once a run is available, check the actual dates and quarter completeness,
model/K availability, matched firm universe and test split, output hashes,
prediction-to-score reconciliation, and figure-to-results agreement. Check
whether the embeddings and valuation regressions are frozen or re-estimated,
and whether the 2025Q4 text inputs are available. Describe the tested method and
its timing limitations explicitly. Only then replace each pending slot with a
generated figure and a result-derived takeaway. PR #73 proposes the
`\UpdateFigure{<name>}{<title>}{<takeaway>}` interface and `_update` output
folders; confirm the final merged interface and paths before wiring them in.
