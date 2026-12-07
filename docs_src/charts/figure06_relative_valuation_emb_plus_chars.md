Reproduces Figure 6 of Gabaix, Koijen, Richmond and Yogo (Section 7.1): do
the holdings-based embeddings add to the firm characteristics in the relative
valuation benchmark?

For each large (10-dimensional) embedding model, the first bar repeats its RV
from Figure 5. The second is the RV of the combined model: the embeddings and
the four characteristics in one ridge regression. Placebo (at 10 dimensions),
Beta and Chars are single bars, as in the paper. Scores are averaged over the
quarters of the period: 2005Q1–2022Q4 in the replication, 2023Q1–2025Q4 in the
update.

The paper's values are the short dark marks, and the whiskers are ±1.96
standard errors of the mean over quarters. A model with no result (Word2Vec,
not estimated yet) is left out and named in the subtitle.

Made by `doit figures:figure06_relative_valuation_emb_plus_chars` and, for the update,
`doit figures:figure06_relative_valuation_emb_plus_chars_update` (`src/plots/plot_figure6.py` with
`--period`).
Both read the dataframe `relative_valuation_results` and write the PNG, a PDF
and the plotted values to their folder in `_output/figures/`.
