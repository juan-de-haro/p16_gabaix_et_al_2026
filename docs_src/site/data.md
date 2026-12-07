# Data

Every table the build writes, grouped by the layer of the pipeline that makes
it. Each layer reads only from the one before it (see
[Methodology](project_overview/methodology.md)). Each page lists the table's
columns, sources and licence. The WRDS data may be used for research by
subscribers only, so no rows are published here.

## Layer 2: clean tables

One table per source, with firms identified by PERMCO
(`design/02_data_processing.md`).

| Table | What it holds |
|---|---|
| [S12 fund holdings](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/holdings_s12.md>) | Holdings by quarter, fund and firm |
| [S12 funds](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/investors_s12.md>) | One row per quarter and fund |
| [JKP firm characteristics](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/firm_quarterly_jkp.md>) | The eight characteristics of the paper, by quarter and firm |
| [JKP firm characteristics, all 153](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/firm_quarterly_jkp_full.md>) | Every JKP characteristic, by quarter and firm |
| [CRSP firm returns, monthly](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/firm_monthly.md>) | Monthly return and market cap of every CRSP firm: the returns of the return comovement benchmark |

## Layer 3: the common sample

The sample filters that every model and benchmark shares: the firm universe,
the 75% concentration rule and the iterative 20 × 20 screen
(`design/03_preprocessing.md`).

| Table | What it holds |
|---|---|
| [Holdings](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_holdings.md>) | The holdings that every embedding is learned from |
| [Investors](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_investors.md>) | The funds kept in each quarter |
| [Firm characteristics](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_firm_quarterly.md>) | The characteristics of the firms kept |
| [Firm characteristics, all 153](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_firm_quarterly_jkp_full.md>) | Every JKP characteristic of the firms kept |
| [Firm names](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_firm_names.md>) | The CRSP name of each firm: the text of the text embeddings |
| [Filter log](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_filter_log.md>) | How many rows each filter removes |

## Layer 4: embeddings

One file per quarter for each model (`design/04_models_and_benchmarks.md`).

| Model | Asset embeddings | Investor embeddings | Explained variance |
|---|---|---|---|
| RS-Binary | [Asset](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_binary_asset.md>) | [Investor](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_binary_investor.md>) | [Variance](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_binary_components.md>) |
| RS-Ranks | [Asset](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_ranks_asset.md>) | [Investor](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_ranks_investor.md>) | [Variance](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_ranks_components.md>) |
| RS-L-0 | [Asset](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_0_asset.md>) | [Investor](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_0_investor.md>) | [Variance](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_0_components.md>) |
| RS-L-Min | [Asset](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_min_asset.md>) | [Investor](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_min_investor.md>) | [Variance](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_min_components.md>) |
| RS-L, K = 4 | [Asset](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_k4_asset.md>) | [Investor](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_k4_investor.md>) | |
| RS-L, K = 6 | [Asset](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_k6_asset.md>) | [Investor](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_k6_investor.md>) | |
| RS-L, K = 10 | [Asset](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_k10_asset.md>) | [Investor](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_rs_l_k10_investor.md>) | |
| Placebo | [Asset](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_placebo_asset.md>) | | |
| OpenAI | [Asset](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_openai_asset.md>) (2022Q4, 2025Q4) | | [Run metadata](<project:/cb/files/juan-de-haro--p16_gabaix_et_al_2026/openai_metadata.md>) |
| Cohere | [Asset](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/embeddings_cohere_asset.md>) (2022Q4, 2025Q4) | | [Run metadata](<project:/cb/files/juan-de-haro--p16_gabaix_et_al_2026/cohere_metadata.md>) |

## Benchmark results

The score of each model and dimension. The figures draw them. The relative
valuation and return comovement tables have one row per window, `replication`
or `update`; managed portfolio has one table per cross section.

| Table | Score | Figures |
|---|---|---|
| [Relative valuation](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/relative_valuation_results.md>) | RV (eq. 15), mean over quarters | 5, 6 |
| [Return comovement](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/return_comovement_results.md>) | RC (eq. 17), pooled over months | 9, 10, 11 |
| [Managed portfolio, 2022Q4](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/managed_portfolio_results.md>) | MP (eq. 19), replication | 12, 13 |
| [Managed portfolio, 2025Q4](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/managed_portfolio_results_update.md>) | MP (eq. 19), update | 12, 13 (update) |

## Validation of the S12 sample

The checks run on every quarter of S12. The checks of each dataset are on the
[Data Validation](data_validation.md) page.

| Table | What it holds |
|---|---|
| [Coverage by quarter](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/s12_quarterly_coverage.md>) | Funds, firms, positions, CRSP match rate and checks passed, by quarter |
| [Validation checks by quarter](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/s12_validation_by_quarter.md>) | Whether each check passed, one column per quarter |
| [Ownership exceptions](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/s12_exceptions.md>) | Firms whose total fund ownership is implausible, by quarter |
| [Quality reports](<project:/cb/files/juan-de-haro--p16_gabaix_et_al_2026/s12_quality_reports.md>) | One HTML report per quarter |
