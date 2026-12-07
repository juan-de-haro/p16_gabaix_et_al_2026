Reproduces Figure 13 of Gabaix, Koijen, Richmond and Yogo (Section 7.3): the
MP score of the RS-L-Min embeddings at 4, 8, 16, 32, 64 and 128 dimensions,
2022Q4. The band is ±1.96 bootstrap standard errors across test funds.

The dashed lines are the paper's values, read from the coordinates of its
markers in the PDF: RS-L-Min, and PS-BERT, which this project does not
replicate. The y-axis starts from Figure 12's range, 0 to 0.30, and widens to
fit every value (PS-BERT reaches 0.62).

Made by `doit figures:figure13_managed_portfolio_high_dim`
(`src/plots/plot_figure13.py`) from the dataframe `managed_portfolio_results`.
It writes the PNG, a PDF and the plotted values to
`_output/figures/figure13_managed_portfolio_high_dim/`.
