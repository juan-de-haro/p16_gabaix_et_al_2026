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
  --output _output/relative_valuation_report_macros.tex
```

The parent must `\input{.../relative_valuation_report_macros.tex}` before it
inputs the section. Adjust paths for its working directory. The generator checks
the summary hash, figure values, window and the comparative claims in the
prose, and rejects runs that no longer support those claims. The final report
build must track all these inputs and the PDFs as dependencies, fail on missing
macros or figures, and remove draft placeholders. It is not wired into `doit`
here because the team's report interface is still being developed in #45.

**Figure 7's results and interpretation remain placeholders.** Its CSV reports 418 test firms for every row,
but equal counts alone do not establish identical firm identities. Please check
the 2022Q4 text benchmark's split/firm IDs, input provenance and metadata. The
Cohere UMAP settings were selected partly by reference to paper scores. The
historical summary metadata also records `dirty: true`; the `figures` commit
describes an uncommitted date change, but the full set of working-tree changes
has not yet been independently verified. Neither issue should be represented
as resolved in the final report.

No historical run was reproduced for this section. The summary parquet hash
matched metadata, the CSV matched parquet, and both Figure 5 and 6 tables
matched the summary at floating-point precision. The CSV and PDF outputs are
not independently regenerated here. This is the paper-period run, not an
update through 2025.
