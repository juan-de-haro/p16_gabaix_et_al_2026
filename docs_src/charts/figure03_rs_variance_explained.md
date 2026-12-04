Reproduces Figure 3 of Gabaix, Koijen, Richmond and Yogo (Section 6.1): the
share of the cross-sectional variance of the holdings explained by the
RS-Binary, RS-Ranks, RS-L-0 and RS-L-Min embeddings, for 4 to 128 dimensions.

The paper averages the quarterly estimates over 2005Q1–2022Q4. This figure
averages every quarter of the sample for which all four models are estimated
(the `components` tables of the RS embeddings).

Made by `doit figures:figure03_rs_variance_explained`
(`src/embeddings/plot_figure3.py`), which writes the PNG, a PDF and the plotted
values (the dataframe `figure03_rs_variance_explained`) to
`_output/figures/figure03_rs_variance_explained/`.
