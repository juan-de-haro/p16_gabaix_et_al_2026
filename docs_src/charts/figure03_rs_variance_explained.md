Reproduces Figure 3 of Gabaix, Koijen, Richmond and Yogo (Section 6.1): the
share of the cross-sectional variance of the holdings explained by the
RS-Binary, RS-Ranks, RS-L-0 and RS-L-Min embeddings, for 4 to 128 dimensions.

The paper averages the quarterly estimates over 2005Q1–2022Q4. The
replication averages the same quarters; the update averages 2023Q1–2025Q4
(the `components` tables of the RS embeddings).

Made by `doit figures:figure03_rs_variance_explained` and, for the update,
`doit figures:figure03_rs_variance_explained_update` (`src/plots/plot_figure3.py` with
`--period`). Each
writes the PNG, a PDF and the plotted values to its folder in
`_output/figures/`, with `_update` added to the name for the update.
