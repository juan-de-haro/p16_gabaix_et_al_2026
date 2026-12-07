Reproduces Figure 9 of Gabaix, Koijen, Richmond and Yogo (Section 7.2), the
return comovement benchmark. The asset embeddings of quarter t - 1 explain the
cross section of monthly returns in quarter t in a ridge regression fitted on
80% of the firms. The RC score (eq. 17) is the out-of-sample R-squared on the
other 20%, averaged over every month of the period: return quarters
2005Q2–2022Q4 in the replication and 2023Q2–2025Q4 in the update (quarter t - 1
must be in the period too).

Each model is drawn in the paper's order, at the base dimension (6, the number
of characteristics) and the large one (10). Placebo, Beta and Chars are single
bars, as in the paper.

How to read it:

- The short dark marks are the paper's values, read from the coordinates of
  its bars in the PDF. The update keeps them as the reference.
- The whiskers are ±1.96 bootstrap standard errors across test firms: the
  uncertainty of each score, not of a comparison between two models. The paired
  standard errors of the differences are in
  `_data/benchmarks/return_comovement/summary/differences.parquet`.
- A model missing from the summary (Word2Vec, not estimated yet) is left out
  and named in the subtitle.

Made by `doit figures:figure09_return_comovement` and, for the update,
`doit figures:figure09_return_comovement_update` (`src/plots/plot_figure9.py` with
`--period`). Both read
the dataframe `return_comovement_results`, its `replication` or `update`
window, and write the PNG, a PDF and the plotted values to their folder in
`_output/figures/`.
