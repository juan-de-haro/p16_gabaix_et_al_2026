# 2022Q4 S12 binary SVD and relative valuation pilot

Status: exploratory, single-quarter, **not a replication result**. Holdings are
S12-only; the eligible characteristic table was previously built from the
provisional S12/S34 firm union. Firm characteristics are firm-level inputs;
the model itself uses only S12 fund-company positions.

## Reproduce

1. Install the locked project environment and set the local ignored `.env`.
   Build or obtain the locally generated Q4 S12 holdings and firm-quarter
   characteristics described in `q4_firm_matching_valuation_handoff.md`.
2. From the repository root run:

   ```bash
   PYTHONPATH=src python -m valuation.s12_svd_pilot
   ```

   For local `.venv` without activation, use `PYTHONPATH=src .venv/bin/python
   -m valuation.s12_svd_pilot`. Defaults are four dimensions, seed 32800 and
   minimum degree 20. Use `--help` for alternative local paths and parameters.
3. The script creates a **new** unique directory below
   `_output/s12_svd_pilot/2022Q4/`, leaving previous runs intact. Outputs are
   `firm_embeddings.parquet`, `firm_sample.parquet`, `valuation_metrics.csv`,
   `valuation_predictions.parquet` and `audit.json`. Input hashes, sample counts,
   SVD settings, split and valuation settings are recorded. Source and generated
   data stay local and out of Git.
4. Run the focused checks with `python -m pytest -q
   src/valuation/test_s12_svd_pilot.py src/valuation/test_relative_valuation.py`.

## Construction

Restrict S12 holdings to firms in the previously screened Q4 firm-characteristics
table, then iteratively remove investors with fewer than 20 firms and firms held
by fewer than 20 investors until no additional rows are removed. The
concentration rule, final team sample and final winsorization order are not yet
implemented. Other security eligibility and accounting/market-cap choices are
documented in the Q4 handoff. The six flagged S12-only aggregate ownership
exceptions are not silently modified or resolved by the degree screen.

Construct the sparse binary investor-by-company matrix `X`: one when a fund owns
the firm, zero otherwise. Fit scikit-learn randomized `TruncatedSVD` without
centering, four dimensions, seven iterations and seed 32800. Firm factors are
`V sqrt(S)` in `X ≈ (U sqrt(S))(V sqrt(S))'`. This is a simple holdings-based
factorization, **not** a claim to reproduce the paper's full recommender model.
It does not distinguish position size and may capture firm popularity.

Restrict the firm table to those S12 firms and apply the existing relative
valuation `evaluate` function to all models on the **same** company universe,
fixed 80/20 split and seed. The score is `1 - Var(test residual - prediction) /
Var(test residual)`. The valuation residual and clipping are computed across the
full eligible quarter before the firm split. The SVD is also fitted on the full
holdings cross-section, including the held-out valuation firms. This is a
transductive within-quarter evaluation, not a fully isolated model-selection or
future-data forecast; there is no 2023–2026 out-of-sample result here.

## Local run on November 27, 2026

| Stage | Positions | Investors | Firms |
|---|---:|---:|---:|
| Clean S12 input | 1,935,608 | 21,101 | 5,091 |
| In firm-characteristic table | 1,644,826 | 20,197 | 2,106 |
| Iterative 20-by-20 filter | 1,590,237 | 11,686 | 2,094 |

The last stage converged in three passes, including the final unchanged pass;
2,094 embeddings had no missing values. Each model used the same 1,675 training
and 419 test firms. Results on that split:

| Model | Paper-style variance score | Conventional test R² |
|---|---:|---:|
| Four random placebo features | 0.02% | 0.02% |
| Market beta | 1.20% | 1.20% |
| Four characteristics | 9.13% | 9.13% |
| Four SVD factors | 26.28% | 26.23% |
| Four SVD factors + four characteristics | 33.37% | 33.32% |

An independent rerun using the same inputs and single-threaded BLAS produced
identical firm keys, embeddings and scores. One split and one quarter are not
sufficient to establish statistical significance or generalization. Do not
compare these scores directly to the earlier 10.59% baseline: the older result
used a different provisional union firm sample and split.

## Handoff and next steps

Juan can review the factorization, select the modeling approach, and consume the
embedding file with one row per `quarter, permco` and `emb_0`–`emb_3`. For the
managed portfolio benchmark, these firm factors alone do not supply the
per-investor masked-asset probability distribution; a properly specified and
trained prediction adapter is still needed. The team should agree on source,
sample construction, concentration and data-timing rules before claiming final
results, then repeat and compare against other models on the same sample.

## Binary comparison and handoff contract (November 27 update)

The same command now runs two **exploratory** methods using identical selected
holdings, firms, valuation target and split:

- `binary_svd_pilot`: the original uncentered binary truncated SVD.
- `binary_centered_pca`: PCA of the investor-by-firm binary matrix after
  subtracting each firm's investor-average ownership indicator; sparse ARPACK
  solver. This is a paper-motivated RS-Binary comparison, **not a verified exact
  replication**: paper-specific centering, fixed effects, sample and factor
  conventions remain to be confirmed with Juan and against the assigned paper.

Both factor tables use balanced scaling: firm factors `V sqrt(S)` and investor
factors `U sqrt(S)`. Their dot product approximates the original matrix for
SVD, and the **centered** matrix for PCA. These factors by themselves are not
probabilities or a managed-portfolio prediction adapter; the PCA column means
are not exported for reconstructing the uncentered matrix. Do not use this
full-holdings fit for held-out portfolio scoring: mask first and refit.

The command preserves the earlier root-level files for compatibility and adds:

```text
<run>/
  firm_sample.parquet                  # quarter × permco; shared valuation inputs
  rs_l_min_input_holdings.parquet      # selected observed positive holdings
  binary_comparison.csv                # both methods and common baselines
  audit.json                           # input SHA-256, selection, valuation split settings
  binary_svd_pilot/                    # also binary_centered_pca/
    firm_embeddings.parquet            # quarter, permco, emb_0 ... emb_(K-1)
    investor_embeddings.parquet        # quarter, investor_id, emb_0 ... emb_(K-1)
    valuation_metrics.csv
    valuation_predictions.parquet      # quarter, permco, split, target, predictions
    model_metadata.json
```

Each table has unique non-null keys, numeric finite factor columns, a common
quarter-end timestamp, and K=4 by default. The same `emb_*` firm interface is
accepted by `valuation.relative_valuation.evaluate`; models must cover the
shared firm universe. Investor IDs are S12 fund IDs, not S34 manager IDs. The
saved holdings table is sensitive, locally generated data: do not commit or
push it. Recreate it from the underlying inputs on each teammate's machine.

With the local Q4 data on November 27, both methods use 11,686 funds, 2,094
firms and 1,590,237 positions; the valuation split is 1,675/419 firms.
The paper-style variance scores are:

| Model | Embeddings | Embeddings + characteristics |
|---|---:|---:|
| Uncentered binary SVD | 26.28% | 33.37% |
| Centered binary PCA | 21.28% | 30.32% |

Common placebo, beta and characteristics-only scores are 0.02%, 1.20% and
9.13%. These figures are one transductive split, not evidence of future
performance or final replication, and the concentration and team sample rules
remain unresolved.

## RS-L-Min: input and implementation notes for Juan

**Prepared input:** `rs_l_min_input_holdings.parquet` contains unique
`quarter, investor_id, permco, dollar_holding` for the exact selected Q4 sample.
Dollar holdings are positive and finite, as inherited from the S12 pipeline.
The table includes **observed positions only**; an absent investor–firm pair is
not an observed zero. `firm_sample.parquet` and investor keys in the binary
output define the pilot candidate axes. The table has already passed the
provisional firm screen and iterative degree filter, so its total is not
necessarily the investor's full portfolio or AUM. Do not silently calculate a
full-portfolio share using only these selected positions.

**Proposed implementation, pending paper and team review:**

1. Agree whether `h_ia` is log dollar holdings, log portfolio weights or another
   paper-defined measure, including its denominator, units, timing and coverage.
   Add any required AUM/full-universe inputs before constructing weights.
2. For observed positive positions, estimate investor and firm fixed effects
   on the observed sample and obtain residuals `r_ia = h_ia - alpha_i - delta_a`.
   Define normalization and convergence/identification conventions explicitly.
3. Within the specified candidate universe, replace each unobserved pair by
   that investor's minimum **observed residual**. This is an economic modeling
   assumption, not proof that unreported holdings are genuine zeros.
4. Fit the paper-consistent PCA/factorization and export the same firm and
   investor interfaces. Document whether and how any further centering is done;
   do not silently reuse the binary PCA centering choice.
5. Evaluate on exactly the shared firm sample/split, retain input hashes and
   configuration, and report coverage and sensitivity to imputation, portfolio
   measure, and the unresolved S12 data exceptions.

The roughly 11,686 × 2,094 Q4 matrix is about 24.5 million entries; a dense
float64 matrix alone is roughly 196 MB before copies and decomposition. Plan
memory usage explicitly and do not assume the same approach scales to full
history. RS-L-Min fitting, intercepts, imputation and masked-holdout prediction
are **not implemented** by this preparation. For managed portfolio evaluation,
mask holdings before fitting any fixed effects, imputation or embeddings and
rebuild the candidate universe without leaking the held-out positions.
