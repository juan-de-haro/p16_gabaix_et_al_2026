# Brookfield sensitivity inputs

The report uses two quarterly valuation scores from each of 2023Q1 through 2025Q4. Each score is a fraction. The report script converts the equal-weight time-series means to percentages. The second series removes Brookfield before rebuilding the 2022Q4 S12 RS-Binary model and from the subsequent valuation samples. It retains the original split and cross-validation fold membership of the surviving companies and recomputes the target and ridge fit. Its effect includes both changes.

The prior run identified the archived training inputs and both model outputs by SHA-256. The baseline refit reproduced the saved asset file. The original training metadata recorded uncommitted changes. This limits the inference about rebuilding from a clean source checkout.

`provenance.json` records quarter-level evaluation input hashes, ownership percentages recomputed from fund-level shares of the firm market equity, and the model input/output hashes. The checksum for `quarterly_scores.csv` uses UTF-8 with LF line endings. Both files contain aggregates and identifiers of the local run, without individual holdings, predictions or local machine paths.

[Baseline run manifest](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/blob/7ee5fe210582efe344575a5010cd3004d9e15b8b/design/frozen_valuation_update/verification/run_manifest.json) · [Original review](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/pull/80#issuecomment-7474774837).

Run `uv run doit brookfield_validation_report` from the repository root to generate the paragraph. No WRDS connection or model fit is needed to reproduce this aggregate calculation.
