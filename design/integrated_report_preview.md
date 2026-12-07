# Integrated report preview: historical figures and current drafts

This integration combines #80 (`fc4dff3`), #87 (`7ee5fe2`), #88 (`f53a72a`)
and the legacy Figures 5–6 conversion. It has not merged those PRs into main.
The preview is **not** the final submission: only the named inputs below are
staged, and other missing inputs remain visible in the report.

With a separate checkout of the team's `figures` branch at
`2c56f8d394e3a8102832bc8ba1532fb8642959d9`, run:

```bash
MPLCONFIGDIR=/tmp/p16_mpl PYTHONPATH=src python src/build_integrated_report_preview.py \
  --source /path/to/figures-checkout \
  --destination /path/to/new-preview-directory
```

The destination must not already exist. The script leaves the source and the
project's `_output` directory alone. It converts and validates Figures 5–6,
checks Figure 7's figure values, predictions, split and metadata, and includes
the corresponding stored PDFs. It also generates the S12 validation counts,
Brookfield sensitivity paragraph, S12/S34 coverage exhibits and the frozen
valuation update figure from committed aggregate inputs. The output receipt
records hashes and identifies limitations. The PDF is explicitly marked as a
draft preview. Historical PDFs are copied, not independently regenerated.
The two data and filter rule tables come from the extension's rule definitions;
generating those tables does not require or validate real-data filter counts.

The conversion is an explicit opt-in to the standard `doit` dependency graph;
see `design/legacy_valuation_conversion.md`. Without that option the original
graph remains in use. Even when selected, all other replication/update figure
targets and final inputs are still required; the build must not silently replace
missing inputs with this preview.
In particular, filter-count, overlap and source-comparison outputs, several
benchmark figures, the 2025Q4 text update, and complete citations and report
takeaways were unavailable during the local preview. The upstream training
metadata records a dirty working tree; this preview does not resolve that.

Local validation: legacy conversion and report components' tests passed; both
original and converted numerical rows were checked; latexmk compiled the
combined preview, including bibliography processing. `doit` can load with isolated numba/llvmlite, and the
S12 count, Brookfield, coverage and frozen-figure tasks ran successfully. The
full report target has many absent inputs and was not executed end to end.
The integrated S12 validation notebook from #88 was also executed from its
committed aggregates without a WRDS pull; this does not rerun the raw data.

For a read-only extension preflight, run:

```bash
PYTHONPATH=src python -m data_comparison.check_report_exhibits \
  --section reports/sections/data_comparison.tex \
  --output-dir _output/data_comparison
```

It exits nonzero when a literal extension exhibit referenced by the report is
missing or empty. This is an explicit preflight, not a replacement for
verifying artifact provenance, consistency, or the complete release build.

## Figure 2 integration trial

PR #89 is stacked on #86, so merging its head also brings in broader report
changes. A local trial against this integration conflicted in `dodo.py` and
`reports/report.tex`; both sets of dependencies and macro inputs are needed.
The incoming report also makes specific claims about the 2023–2025 quarterly
refit and 2025Q4 text figures. Those claims require their matching generated
results before they can replace the current pending language. The trial was
aborted; neither #89 nor #86 has been integrated into this branch. Five focused
Figure 2 tests passed locally, without rebuilding all real-data quarters.
