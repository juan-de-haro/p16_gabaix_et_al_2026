Reproduces Figure 5 of Gabaix, Koijen, Richmond and Yogo (Section 7.1), the
relative valuation benchmark. The asset embeddings of quarter t explain the
valuation residual of quarter t (log market equity net of log book equity,
eq. 13) in a ridge regression fitted on 80% of the firms. The RV score (eq. 15)
is the out-of-sample R-squared on the other 20%.

Each embedding model is drawn at the base dimension (4, the number of
characteristics) and the large one (10). Placebo, Beta and Chars are single
bars, as in the paper. Scores are the mean over the quarters of the period:
2005Q1–2022Q4, the paper's sample, in the replication, and 2023Q1–2025Q4 in
the update (`PERIODS` in `src/settings.py`).

How to read it:

- The short dark marks are the paper's values, read from the coordinates of
  its bars in the PDF. The update keeps them as the reference.
- With more than one quarter, the whiskers are ±1.96 standard errors of the
  mean over quarters.
- A model with no result is left out and named in the subtitle: Word2Vec,
  which is not estimated yet.

Made by `doit figures:figure05_relative_valuation` and, for the update,
`doit figures:figure05_relative_valuation_update` (`src/plots/plot_figure5.py` with
`--period`). Both
read the dataframe `relative_valuation_results`, its `replication` or `update`
window, and write the PNG, a PDF and the plotted values to their folder in
`_output/figures/`.
