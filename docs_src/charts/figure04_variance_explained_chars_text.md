Reproduces Figure 4 of Gabaix, Koijen, Richmond and Yogo (Section 6.2,
equations 20–23): how much of one data set the first K factors of each way of
describing firms explain, for K = 1 to 128.

The five ways are the holdings (RS-Ranks embeddings), the 153 JKP
characteristics (their first K principal components, after a cross-sectional
rank transform), the Cohere and OpenAI text embeddings (their first K
principal components) and the placebo embeddings. The panels explain:

- **A** the holdings, one regression per investor across firms;
- **B** the 153 rank-normalized JKP characteristics;
- **C** the Cohere vectors;
- **D** the OpenAI vectors.

Each reports the pooled R². The text embeddings exist only for 2022Q4, so the
figure is that one cross section.

Made by `doit figures:figure04_variance_explained_chars_text`
(`src/embeddings/plot_figure4.py`), which writes the PNG, a PDF and the plotted
values (the dataframe `figure04_variance_explained_chars_text`, long format:
`quarter`, `panel`, `target`, `method`, `dimension`, `r2`) to
`_output/figures/figure04_variance_explained_chars_text/`.
