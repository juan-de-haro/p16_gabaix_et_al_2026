Reproduces Figure 7 of Gabaix, Koijen, Richmond and Yogo (Section 7.1): the
bars of Figure 5, plus the text-based embeddings of the firm names from Cohere
and OpenAI.

Every bar comes from a single cross section, 2022Q4, not the mean over quarters
of Figure 5. The text-based embeddings are current snapshots, so the paper uses
them in 2022Q4 only (`PAPER_CROSS_SECTION_QUARTER` in `src/settings.py`).
There is one quarter, so there are no whiskers.

The text vectors are reduced to 4 and 10 dimensions first, as in the paper
(Appendix D.2; `src/embeddings/make_text_embeddings_k.py`):

- OpenAI (3,072 dimensions): the first K dimensions, rescaled to unit length.
  This is the same as asking the API for K dimensions. See the notebook
  `03_openai_embedding_dimensions`.
- Cohere (1,024 dimensions): UMAP. See the notebook `02_umap_cohere_embeddings`.

The diagnostic reductions by principal components are in the run's results,
not in the figure. The short dark marks are the paper's values.

Made by `doit figures:figure07_relative_valuation_text`
(`src/plots/plot_figure7.py`) from
`_data/benchmarks/relative_valuation/results/text_2022Q4.parquet`. It writes
the PNG, a PDF and the plotted values to
`_output/figures/figure07_relative_valuation_text/`.
