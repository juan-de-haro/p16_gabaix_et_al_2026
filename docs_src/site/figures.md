# Figures and Tables

The figures and tables of Gabaix, Koijen, Richmond and Yogo that this project
replicates, in the paper's order. Each chart page shows our figure, with the
paper's values marked on it, and explains how it was made. The plotted values
are the numbers behind the figure, with the paper's values next to ours.

Every figure and table is made for two periods (`PERIODS` in
`src/settings.py`). The **replication** uses the paper's window: averages over
2005Q1–2022Q4 and single cross sections in 2022Q4. The **update** applies the
same method to the years after the paper: averages over 2023Q1–2025Q4 and
single cross sections in 2025Q4. Both mark the paper's values as the
reference. The [Benchmarks](benchmarks.md) page explains how each benchmark of
Figures 5–7 and 9–13 is scored.

## Holdings, characteristics and text (Section 6)

| | What it shows | Replication | Update |
|---|---|---|---|
| [Figure 3](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure03_rs_variance_explained.md>) | Holdings variance explained by the RS embeddings, 4 to 128 dimensions | 2005Q1–2022Q4, [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure03_rs_variance_explained.md>) | [2023Q1–2025Q4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure03_rs_variance_explained_update.md>), [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure03_rs_variance_explained_update.md>) |
| [Figure 4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure04_variance_explained_chars_text.md>) | Variance explained by holdings, characteristics and text | 2022Q4, [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure04_variance_explained_chars_text.md>) | [2025Q4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure04_variance_explained_chars_text_update.md>), [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure04_variance_explained_chars_text_update.md>) |
| Table 2 | Nearest firms in the OpenAI embedding space. The research report includes company-level results. | 2022Q4, local report | 2025Q4, local report |

## Relative valuation (Section 7.1)

Do the embeddings of quarter t explain the valuation residual of quarter t?
The score is the out-of-sample R-squared, RV (eq. 15).

| | What it shows | Replication | Update |
|---|---|---|---|
| [Figure 5](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure05_relative_valuation.md>) | Each model at the base (4) and large (10) dimensions | 2005Q1–2022Q4, [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure05_relative_valuation.md>) | [2023Q1–2025Q4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure05_relative_valuation_update.md>), [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure05_relative_valuation_update.md>) |
| [Figure 6](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure06_relative_valuation_emb_plus_chars.md>) | Embeddings alone and with the four characteristics | 2005Q1–2022Q4, [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure06_relative_valuation_emb_plus_chars.md>) | [2023Q1–2025Q4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure06_relative_valuation_emb_plus_chars_update.md>), [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure06_relative_valuation_emb_plus_chars_update.md>) |
| [Figure 7](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure07_relative_valuation_text.md>) | Holdings-based against text-based embeddings (Cohere, OpenAI) | 2022Q4, [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure07_relative_valuation_text.md>) | [2025Q4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure07_relative_valuation_text_update.md>), [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure07_relative_valuation_text_update.md>) |

Two notebooks explain how Figure 7 reduces the text embeddings to 4 and 10
dimensions: [Cohere by UMAP](<project:/cb/notebooks/juan-de-haro--p16_gabaix_et_al_2026/02_umap_cohere_embeddings.ipynb>) and
[OpenAI by truncation](<project:/cb/notebooks/juan-de-haro--p16_gabaix_et_al_2026/03_openai_embedding_dimensions.ipynb>).

The [frozen-valuation chart](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.frozen_valuation_update.md>) and its [quarterly scores](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/frozen_valuation_quarterly.md>) track the same 2022Q4 company vectors over 12 later quarters.

## Return comovement (Section 7.2)

Do the embeddings of quarter t - 1 explain the monthly returns of quarter t?
The score is the out-of-sample R-squared, RC (eq. 17).

| | What it shows | Replication | Update |
|---|---|---|---|
| [Figure 9](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure09_return_comovement.md>) | Each model at the base (6) and large (10) dimensions | 2005Q2–2022Q4, [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure09_return_comovement.md>) | [2023Q2–2025Q4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure09_return_comovement_update.md>), [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure09_return_comovement_update.md>) |
| [Figure 10](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure10_return_comovement_emb_plus_chars.md>) | Embeddings alone and with the six characteristics | 2005Q2–2022Q4, [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure10_return_comovement_emb_plus_chars.md>) | [2023Q2–2025Q4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure10_return_comovement_emb_plus_chars_update.md>), [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure10_return_comovement_emb_plus_chars_update.md>) |
| [Figure 11](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure11_return_comovement_high_dim.md>) | RS-L-Min at 4 to 128 dimensions | 2005Q2–2022Q4, [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure11_return_comovement_high_dim.md>) | [2023Q2–2025Q4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure11_return_comovement_high_dim_update.md>), [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure11_return_comovement_high_dim_update.md>) |

## Managed portfolio (Section 7.3)

Can a model predict a fund's second largest position from its other positions?
The score is MP (eq. 19): 0 for a uniform guess, 1 for a perfect one.

| | What it shows | Replication | Update |
|---|---|---|---|
| [Figure 12](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure12_managed_portfolio.md>) | Each model at the base (6) and large (10) dimensions | 2022Q4, [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure12_managed_portfolio.md>) | [2025Q4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure12_managed_portfolio_update.md>), [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure12_managed_portfolio_update.md>) |
| [Figure 13](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure13_managed_portfolio_high_dim.md>) | RS-L-Min at 4 to 128 dimensions | 2022Q4, [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure13_managed_portfolio_high_dim.md>) | [2025Q4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure13_managed_portfolio_high_dim_update.md>), [plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure13_managed_portfolio_high_dim_update.md>) |

The scores of every model and dimension are on the
[Benchmark results](benchmarks/results.md) page, and the numbers behind
each figure on [Plotted values of the figures](figures/plotted_values.md).

```{toctree}
:hidden:

figures/plotted_values
```
