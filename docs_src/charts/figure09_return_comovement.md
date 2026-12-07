Reproduces Figure 9 of Gabaix, Koijen, Richmond and Yogo (Section 7.2), the
return comovement benchmark. The asset embeddings of quarter t - 1 explain the
cross section of monthly returns in quarter t in a ridge regression fitted on
80% of the firms. The RC score (eq. 17) is the out-of-sample R-squared on the
other 20%, averaged over every month of the paper's window (return quarters
2005Q2–2022Q4 that are in the sample).

Each model is drawn in the paper's order, at the base dimension (6, the number
of characteristics) and the large one (10). Placebo, Beta and Chars are single
bars, as in the paper.

How to read it:

- The short dark marks are the paper's values, read from the coordinates of
  its bars in the PDF.
- The whiskers are ±1.96 bootstrap standard errors across test firms: the
  uncertainty of each score, not of a comparison between two models. The paired
  standard errors of the differences are in
  `_data/benchmarks/return_comovement/summary/differences.parquet`.
- A model missing from the summary (RS-L and Word2Vec, until their embeddings
  are saved) is left out and named in the subtitle.

Made by `doit figures:figure09_return_comovement`
(`src/plots/plot_figure9.py`) from the dataframe `return_comovement_results`.
It writes the PNG, a PDF and the plotted values to
`_output/figures/figure09_return_comovement/`.
