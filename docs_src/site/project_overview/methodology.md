# Methodology

## Approach

The pipeline has four layers. Each layer reads only from the one before it;
the design notes in `design/` describe each one in full.

| Layer | What it does | Output | Design note |
|-------|--------------|--------|-------------|
| 1. Ingestion | Downloads the sources, unchanged | `_data/raw/` | `design/01_data_ingestion.md` |
| 2. Processing | Cleans each source: links holdings to CRSP, aligns dates, adjusts for splits, aggregates to firms (PERMCO) | `_data/clean/` | `design/02_data_processing.md` |
| 3. Preprocessing | Applies the sample filters every model and benchmark shares (Appendix D.1.2–D.1.3): the JKP firm universe, the 75% concentration rule and the iterative 20 × 20 screen | `_data/preprocessed/` | `design/03_preprocessing.md` |
| 4. Models and benchmarks | Estimates the embeddings and scores them | `_data/embeddings/`, `_data/benchmarks/` | `design/04_models_and_benchmarks.md` |

The one exception to the layer rule is `firm_monthly`. The return comovement
benchmark reads it from layer 2 because it needs every CRSP firm, not only the
quarter's universe.

## Models

- **Recommender system (RS)** embeddings by principal components of the
  holdings matrix: RS-Binary, RS-Ranks, RS-L-0 and RS-L-Min.
- **Text-based** embeddings of the firm names from OpenAI and Cohere, reduced
  to 4 and 10 dimensions as in Appendix D.2: OpenAI by truncation, Cohere by
  UMAP.
- **Benchmarks** for comparison: a placebo of random N(0, 1) embeddings, the
  market beta, and the firm characteristics.
- RS-L and Word2Vec are scored as soon as their embeddings are saved. Until
  then, the figures leave them out and name them in the subtitle.

## Benchmarks

Each benchmark fits a ridge regression on 80% of the firms (or funds) and
scores it out of sample on the other 20%. Every model is scored on the same
split, so the models can be compared directly.

| Benchmark | Question | Score | Figures |
|-----------|----------|-------|---------|
| Relative valuation | Do the embeddings of quarter t explain the valuation residual of quarter t? | RV, eq. (15) | 5, 6, 7 |
| Return comovement | Do the embeddings of quarter t - 1 explain the monthly returns of quarter t? | RC, eq. (17) | 9, 10, 11 |
| Managed portfolio | Can a model predict a fund's second largest position from its other positions? | MP, eq. (19) | 12, 13 |

## Implementation notes

- **Fixed dates.** The sample, 2005Q1–2025Q4, and the two periods of the
  report are fixed in `src/settings.py` (`FIXED_SETTINGS` and `PERIODS`). It cannot be set from `.env` or the command line, so
  every collaborator builds the same sample.
- **Return comovement is retrospective.** It is an association, not a
  point-in-time trading backtest. See "Timing: a retrospective benchmark" in
  `design/04_models_and_benchmarks.md`.
- **Managed portfolio score.** `mp` uses the candidate-normalized form of
  eq. (19) from the 2024 draft. Eq. (19) as printed in the 2026 paper is kept
  as a diagnostic, pending clarification with the authors.
- **Standard errors.** The whiskers on the figures are the uncertainty of each
  score. The paired standard error of a difference between two models, which
  is much smaller, is in each benchmark's `differences` table.
