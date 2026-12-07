# Verifying the frozen-embedding valuation update

[Run manifest](run_manifest.json) identifies the reference inputs, scoring code and two output CSVs for [PR #77](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/pull/77). The four frozen asset files come from 2022Q4. Their original training metadata record commit `38adcc88` and a working tree with uncommitted changes. No training-time diff was found. The hashes identify the saved vectors used for this update. Exact retraining from the commit alone has not been established.

## Check the published files

From the repository root, run the following command with Python. No WRDS access or extra packages are needed.

```shell
python design/frozen_valuation_update/verification/check_outputs.py
```

This checks both CSVs, converting CRLF to LF before hashing so Windows and Unix checkouts produce the same SHA-256. The manifest records both full CSV hashes, the original Windows output hashes, and separate Git blob IDs. Binary input hashes are taken over the file bytes without conversion. The [scoring runbook](../README.md) explains how to regenerate the CSVs from the licensed inputs and compare their values.

To exercise the cohort logic with synthetic firms and check that editing a reference CSV triggers a hash mismatch, run the following tests. They use the project Python dependencies and require no WRDS credentials.

```shell
uv run pytest design/frozen_valuation_update/verification/test_verification.py
```

## Recompute the matched cohort with licensed local inputs

For each evaluation quarter, take the eligible PERMCOs in that quarter's preprocessed firm table and keep those with four finite 2022Q4 embedding coordinates. Compare the resulting sets across quarters using PERMCO. Both training and test firms count. With the saved reference files, the intersection across all 12 quarters contains **1,377 firms**. Checking only the first and last quarters gives 1,493. The union contains 1,990. Total counts alone cannot reconstruct which firms belonged to the intersection.

```shell
uv run python design/frozen_valuation_update/verification/reproduce_cohort.py --data-dir _data
```

The default inputs are `_data/embeddings/MODEL/asset/2022Q4.parquet` and `_data/preprocessed/firm_quarterly/QUARTER.parquet`. If the firm tables came from the separate preparation command in the runbook, add `--firm-dir _data/frozen_valuation_firms`. The script compares all four model cohorts and prints only aggregate counts.

To reproduce the optional saved-split check, pass `--predictions-root DIR` for a private directory containing `QUARTER/MODEL/predictions.parquet`. If the original 2023Q1 pilot is stored separately, pass `--q1-predictions Q1_DIR` with the model folders for that quarter. The [reference counts](cohort_counts.json) include all 48 saved prediction files. Without these files the script still verifies the intersections, and omits the train/test counts. The scores in the figure use each quarter's own matched sample and evaluate its held-out firms.

## Coverage beyond 2025Q4

A [WRDS availability check](wrds_availability.json) on December 6, 2026 (Chicago) found raw S12 positions for 2026Q1. The project's US CRSP-linked JKP characteristics and date-valid CRSP name intervals did not cover that quarter. S12 also lacked 2026Q2 and 2026Q3 holdings by report date. 2026Q4 had not ended. These observations describe the sources available at the time of the check and can change as providers update them.
