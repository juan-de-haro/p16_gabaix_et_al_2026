# Frozen 2022Q4 asset embeddings: relative valuation pilot

The original pilot demonstrates one model, one dimension setting and one
evaluation quarter with synthetic tests. The [12-quarter update](frozen_valuation_update/README.md)
uses this same scorer with real 2023Q1–2025Q4 data and fixed 2022Q4 asset
embeddings. Both are opt-in. The default pipeline, main benchmark, report
and ChartBook tasks are unchanged.

## Question and boundaries

Keep a saved 2022Q4 asset embedding unchanged and ask how well it explains
relative valuation across firms in a later quarter, compared with placebo,
beta and four characteristics on the **same matched firms and split**. This
freezes the asset vectors only. The later quarter's cross-sectional valuation
target, characteristic clipping, firm train/test split and ridge CV/coefficients
are estimated anew. Target construction and clipping use the later quarter's
whole eligible cross section. It is **not** a fully frozen temporal forecasting
model or a verified point-in-time trading backtest. Confirm with Jeremy whether
this interpretation meets the intended course update.

Firms are matched by PERMCO. Later firms with missing or non-finite selected
vectors are excluded from **every** comparison, and the coverage and exclusions
are recorded. A firm absent from the 2022Q4 embedding need not be a new listing;
it may have been excluded by an earlier data filter. Post-2022 new firms cannot
be scored without a separately justified embedding method. Report selection
effects and coverage for every evaluation quarter; do not claim a full-market
result or compare models with different matched samples as though identical.

## Inputs needed from Juan

For one quarter, for example 2023Q1:

- `preprocessed/firm_quarterly/2023Q1.parquet` with unique quarter/PERMCO and
  `me`, `be`, `beta_60m`, `at_gr1`, `gp_at`, `div_at`.
- One saved 2022Q4 asset embedding, for example
  `embeddings/rs_binary/asset/2022Q4.parquet`, with `quarter`, `permco` and
  `emb_0` through `emb_3` for K=4.
- The corresponding `embeddings/rs_binary/metadata/2022Q4.json` and the exact
  `preprocessed/holdings/2022Q4.parquet` used to train the embedding. The
  pilot verifies the saved file hashes, training date and source metadata; it
  records source code and dirty status when present. A matching hash does not
  independently establish that the vintage was publicly available at the time.

Use authorized local data access. Do not commit or publish row-level holdings,
firm IDs, embeddings, predictions or metadata that contains excluded IDs.

## Run after the real inputs exist

From the repository root, with the project environment active:

```sh
PYTHONPATH=src uv run python -m benchmarks.relative_valuation.frozen_pilot \
  --firm-table _data/preprocessed/firm_quarterly/2023Q1.parquet \
  --embedding _data/embeddings/rs_binary/asset/2022Q4.parquet \
  --embedding-metadata _data/embeddings/rs_binary/metadata/2022Q4.json \
  --training-holdings _data/preprocessed/holdings/2022Q4.parquet \
  --evaluation-quarter 2023Q1 --dimensions 4 \
  --output-dir _data/benchmarks/frozen_valuation_pilot/2023Q1_rs_binary_k4
```

Use an unused output directory; the command fails instead of overwriting a
prior run. It makes no WRDS or embedding API calls. The outputs are
`scores.parquet`, firm-level `predictions.parquet`, and `metadata.json` with
dates, coverage, input and code hashes, model provenance, split and score
details. The metadata and predictions contain identifiers: keep them private.

Before reporting, verify source hashes and dates, clean vs dirty source code,
common sample and denominator, test predictions, excluded firms, baseline and
the variance-ratio calculation. If scores, clipping or sample coverage differ
from a comparison, explain the reason. Compare outputs only after the sample and
interpretation are agreed; do not silently substitute results into Figures 5–7.

## Current checks

Synthetic tests cover cross-quarter matching, the same held-out sample for
baselines, an independently recomputed score, source-hash mismatch, wrong
training/evaluation dates, duplicate keys and the command-line output boundary.
No real 2023–2025 result or course-completion claim follows from these tests.

```sh
uv run pytest -q tests/test_frozen_valuation_pilot.py tests/test_compare_embeddings.py
```
