Reproduces Figure 11 of Gabaix, Koijen, Richmond and Yogo (Section 7.2): the
RC score of the RS-L-Min embeddings as the number of dimensions grows, at
K = 4, 8, 16, 32, 64 and 128, with its 95% bootstrap band.

The dashed lines are the paper's values, read from the coordinates of its
markers in the PDF: RS-L-Min, and OS-BERT ("Transformer"), which this project
does not replicate. The RC of the six characteristics is in the plotted values
(`chars_rc`) but not drawn, as in the paper.

The scores pool the months of the period, as in Figure 9: return quarters
2005Q2–2022Q4 in the replication, 2023Q2–2025Q4 in the update.

Made by `doit figures:figure11_return_comovement_high_dim` and, for the update,
`doit figures:figure11_return_comovement_high_dim_update` (`src/plots/plot_figure11.py` with
`--period`).
Both read the dataframe `return_comovement_results` and write the PNG, a PDF
and the plotted values to their folder in `_output/figures/`.
