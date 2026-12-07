Reproduces Figure 12 of Gabaix, Koijen, Richmond and Yogo (Section 7.3), the
managed portfolio benchmark, in a single cross section: 2022Q4, the only
quarter the paper reports, in the replication, and 2025Q4 in the update. Each
model predicts the second largest position of held-out S12 funds from their
other positions (1,067 funds in 2022Q4, 1,005 in 2025Q4).

The MP score (eq. 19) is 0 for a uniform guess and 1 for a perfect one. Our
`mp` uses the candidate-normalized form of the 2024 draft. Eq. (19) as printed
in the 2026 paper is a diagnostic in the results table (`mp_eq19_printed`),
pending clarification with the authors.

Each model is drawn at the base dimension (6) and the large one (10). Placebo,
Beta and Chars are single bars, as in the paper.

How to read it:

- The short dark marks are the paper's values.
- The whiskers are ±1.96 bootstrap standard errors across test funds: the
  uncertainty of each score, not of a comparison. The paired standard errors of
  the differences, much smaller, are in
  `_data/benchmarks/managed_portfolio/differences/<quarter>.parquet`.
- The y-axis is the paper's, 0 to 0.30, widened if a value falls outside it.
- Word2Vec is left out, and named in the subtitle, until its estimator is in
  the pipeline.

Made by `doit figures:figure12_managed_portfolio` and, for the update,
`doit figures:figure12_managed_portfolio_update` (`src/plots/plot_figure12.py` with
`--period`). They read
the dataframes `managed_portfolio_results` (2022Q4) and
`managed_portfolio_results_update` (2025Q4), and write the PNG, a PDF and the
plotted values to their folder in `_output/figures/`.
