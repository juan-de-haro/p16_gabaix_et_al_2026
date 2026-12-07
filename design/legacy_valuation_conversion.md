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

The standard `doit` pipeline still depends on the canonical current summary,
metadata and figure tasks and may regenerate them. This opt-in conversion is
not an end-to-end pipeline replacement: a final integrated run must explicitly
choose and verify its source and update-period outputs. The original metadata
records a dirty working tree; conversion does not resolve that provenance
limitation. Figures 7 and the 2023–2025 update are outside this conversion.
