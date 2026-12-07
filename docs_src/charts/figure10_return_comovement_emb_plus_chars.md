Reproduces Figure 10 of Gabaix, Koijen, Richmond and Yogo (Section 7.2): do
the holdings-based embeddings add to the firm characteristics in explaining
return comovement?

For each large (10-dimensional) embedding model, the first bar repeats its RC
from Figure 9. The second is the RC of the combined model: the embeddings and
the six characteristics in one ridge regression. Placebo (at 10 dimensions),
Beta and Chars are single bars, as in the paper.

The placebo plus the characteristics checks that the combination adds nothing
by itself. It is in the plotted values (`drawn` = false) but not in the figure,
as in the paper. The whiskers are ±1.96 bootstrap standard errors across test
firms, and the short dark marks are the paper's values.

Made by `doit figures:figure10_return_comovement_emb_plus_chars`
(`src/plots/plot_figure10.py`) from the dataframe `return_comovement_results`.
It writes the PNG, a PDF and the plotted values to
`_output/figures/figure10_return_comovement_emb_plus_chars/`.
