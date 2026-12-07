Reproduces Figure 12 of Gabaix, Koijen, Richmond and Yogo (Section 7.3), the
managed portfolio benchmark, in 2022Q4, the only quarter the paper reports.
Each model predicts the second largest position of 1,067 held-out S12 funds
from their other positions.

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
  `_data/benchmarks/managed_portfolio/differences/2022Q4.parquet`.
- The y-axis is the paper's, 0 to 0.30, widened if a value falls outside it.
- RS-L and Word2Vec are left out, and named in the subtitle, until their
  estimators are in the pipeline.

Made by `doit figures:figure12_managed_portfolio`
(`src/plots/plot_figure12.py`) from the dataframe `managed_portfolio_results`.
It writes the PNG, a PDF and the plotted values to
`_output/figures/figure12_managed_portfolio/`.
