# Historical Figures 5–6: opt-in compatibility conversion

The `figures` branch at `2c56f8d394e3a8102832bc8ba1532fb8642959d9`
contains the historical 2005Q1–2022Q4 run. Its window is called `paper`;
the current report generator expects `replication`. This tool reads the old
snapshot and writes a separate compatibility copy; it never overwrites inputs,
retrains a model, recomputes the plots or creates update-period results.

From a checkout of this branch, using a separate checkout of `figures`:

```bash
PYTHONPATH=src python -m benchmarks.relative_valuation.convert_legacy_report \
  --source /path/to/figures-checkout \
  --destination /path/to/new-conversion-directory
```

The destination must not exist and must be outside the source. The tool checks
the original summary hash, all 72 quarters, and every figure score against the
summary using the current report generator. The output retains the original
model/code provenance, emits a receipt with source and output hashes, and
contains the generated report macros, renamed CSVs, summary and copies of the
original PDFs. The old PDFs are copied, not independently regenerated; their
hashes are recorded, not verified against an independent PDF manifest.

To use the result for a **report preview**, copy the macro and PDFs into an
isolated report tree under `_output/figures/figure05_relative_valuation/` and
`_output/figures/figure06_relative_valuation_emb_plus_chars/`, then compile
`reports/report.tex` from its own directory. The figures and macro must come
from this same conversion. Do not overwrite a teammate's current `_data` or
`_output` tree.

## Opt in to the standard doit graph

Set the snapshot source explicitly and use a **new, separate output directory**:

```bash
export P16_LEGACY_FIGURES_DIR=/path/to/figures-checkout
export OUTPUT_DIR=/path/to/new-project-output
uv run doit figures:figure05_relative_valuation \
  figures:figure06_relative_valuation_emb_plus_chars relative_valuation_macros
```

The graph converts to a content-addressed subdirectory of `OUTPUT_DIR`, checks
all scores through the current report generator, and installs the converted
historical CSVs, original PDFs/PNGs and report macros into the normal report
paths. For each of Figures 5 and 6, it also generates the ChartBook HTML page
from that figure's original PNG and records the page hash in the receipt.
Reruns compare each installed page with its snapshot copy. The installer
refuses to replace a different file already at a target path. It
retains the conversion receipt and never changes the source snapshot. Repeating
with the same doit database is up to date; if a previous snapshot directory is
incomplete or the database was lost, use a new output directory rather than
deleting or overwriting existing work.

With the same environment, `uv run doit compile_latex_docs:report` uses the
historical targets in its normal dependency graph and reads figures and macros
from the configured `OUTPUT_DIR` when compiling the PDF. Direct
LaTeX compilation without the doit task defaults to `../_output`; do not use
that direct command for a custom output directory. The path may contain spaces,
but shell and TeX special characters are rejected by the build.
**It still requires all other
report inputs**, including the update figures, Figure 7 and the project's
normal data and model outputs; those tasks may pull data or call APIs. Opting in
does not create 2023–2025 results, provide licensed inputs, or make a report
complete. Unset `P16_LEGACY_FIGURES_DIR` to restore the normal pipeline, which
recomputes historical Figures 5–6 from its current summary.

The original metadata records a dirty working tree; conversion does not resolve
that provenance limitation. PDFs and PNGs are copied, not independently redrawn.
