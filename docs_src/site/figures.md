# Figures and Tables

The figures and tables of Gabaix, Koijen, Richmond and Yogo that this project
replicates, in the paper's order. Each chart page shows our figure, with the
paper's values marked on it, and explains how it was made. The plotted values
are the numbers behind the figure, with the paper's values next to ours.

Averages over quarters use the paper's window, 2005Q1–2022Q4. A single cross
section uses 2022Q4, as in the paper.

## Holdings, characteristics and text (Section 6)

| | What it shows | Period | Data |
|---|---|---|---|
| [Figure 3](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure03_rs_variance_explained.md>) | Holdings variance explained by the RS embeddings, 4 to 128 dimensions | 2005Q1–2022Q4 | [Plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure03_rs_variance_explained.md>) |
| [Figure 4](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure04_variance_explained_chars_text.md>) | Variance explained by holdings, characteristics and text | 2022Q4 | [Plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure04_variance_explained_chars_text.md>) |
| [Table 2](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/table02_openai_nearest_firms.md>) | The ten firms closest to Apple, Citigroup and Walmart by their OpenAI embeddings | 2022Q4 | |

## Relative valuation (Section 7.1)

Do the embeddings of quarter t explain the valuation residual of quarter t?
The score is the out-of-sample R-squared, RV (eq. 15).

| | What it shows | Period | Data |
|---|---|---|---|
| [Figure 5](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure05_relative_valuation.md>) | Each model at the base (4) and large (10) dimensions | 2005Q1–2022Q4 | [Plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure05_relative_valuation.md>) |
| [Figure 6](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure06_relative_valuation_emb_plus_chars.md>) | Embeddings alone and with the four characteristics | 2005Q1–2022Q4 | [Plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure06_relative_valuation_emb_plus_chars.md>) |
| [Figure 7](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure07_relative_valuation_text.md>) | Holdings-based against text-based embeddings (Cohere, OpenAI) | 2022Q4 | [Plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure07_relative_valuation_text.md>) |

Two notebooks explain how Figure 7 reduces the text embeddings to 4 and 10
dimensions: [Cohere by UMAP](<project:/cb/notebooks/juan-de-haro--p16_gabaix_et_al_2026/02_umap_cohere_embeddings.ipynb>) and
[OpenAI by truncation](<project:/cb/notebooks/juan-de-haro--p16_gabaix_et_al_2026/03_openai_embedding_dimensions.ipynb>).

## Return comovement (Section 7.2)

Do the embeddings of quarter t - 1 explain the monthly returns of quarter t?
The score is the out-of-sample R-squared, RC (eq. 17).

| | What it shows | Period | Data |
|---|---|---|---|
| [Figure 9](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure09_return_comovement.md>) | Each model at the base (6) and large (10) dimensions | 2005Q2–2022Q4 | [Plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure09_return_comovement.md>) |
| [Figure 10](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure10_return_comovement_emb_plus_chars.md>) | Embeddings alone and with the six characteristics | 2005Q2–2022Q4 | [Plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure10_return_comovement_emb_plus_chars.md>) |
| [Figure 11](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure11_return_comovement_high_dim.md>) | RS-L-Min at 4 to 128 dimensions | 2005Q2–2022Q4 | [Plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure11_return_comovement_high_dim.md>) |

## Managed portfolio (Section 7.3)

Can a model predict a fund's second largest position from its other positions?
The score is MP (eq. 19): 0 for a uniform guess, 1 for a perfect one.

| | What it shows | Period | Data |
|---|---|---|---|
| [Figure 12](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure12_managed_portfolio.md>) | Each model at the base (6) and large (10) dimensions | 2022Q4 | [Plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure12_managed_portfolio.md>) |
| [Figure 13](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure13_managed_portfolio_high_dim.md>) | RS-L-Min at 4 to 128 dimensions | 2022Q4 | [Plotted values](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/figure13_managed_portfolio_high_dim.md>) |

The scores of every model, dimension and quarter are on the [Data](data.md)
page, under "Benchmark results".
