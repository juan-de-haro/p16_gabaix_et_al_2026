# Relative valuation report: historical results handoff

The section in `reports/sections/relative_valuation.tex` now describes the
Figures 5 and 6 historical results. Its numerical macros must be generated from
the same run as the figures and loaded **before** the section. The checked
reference is the `figures` branch at commit `7621f602f18d3c654e5c7c81e1de4b3fe0e64503`:
2005Q1–2022Q4, 72 quarters; `paper` and `sample` cover the same quarters. The
summary metadata records that Word2Vec was not saved in any quarter.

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
build tracks these inputs and the PDFs as dependencies. Figure 7 and other
report sections still contain placeholders that must be resolved before release.

**Figure 7:** the `figures` branch now includes the 2022Q4 text run's metadata,
split, predictions and results, as well as its figure CSV and PDF. The report
macro task verifies the three output hashes against the metadata, common test
firm identities across all scored models, the score reconstructed from each
prediction group, and the plotted CSV values. The checked run has 2,088 firms,
1,670 train and 418 test; Word2Vec is omitted. It is a single-quarter,
within-quarter comparison, not the 2023–2025 update. The Cohere UMAP settings
(100 neighbours, minimum distance 0, Euclidean) were selected partly by
reference to paper scores. The run metadata records `dirty: true`; the actual
uncommitted code changes and the source files listed in metadata are not yet
independently verified. Request those details from Juan. The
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
