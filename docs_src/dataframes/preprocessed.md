Layer 3 of the pipeline (`design/03_preprocessing.md`): the common sample that
**every** model and benchmark of the paper reads. Built by `doit preprocess`
(`src/holdings_pipeline/preprocess.py`) one quarter at a time, as
`_data/preprocessed/<table>/YYYYQn.parquet`. Every file has a `quarter` column
(quarter-end date), so the quarters read as one table.

Within a quarter, all six tables have exactly the same firms (`permco`) and
investors (`investor_id`). The filters follow Appendix D.1.2 and D.1.3 of
Gabaix, Koijen, Richmond and Yogo, in this order (the `step` of `filter_log`):

| Step | Filter |
|---|---|
| `1a_firms_all` | All JKP firms of the quarter |
| `1b_firms_drop_micro_nano` | Keep firms with a stock that is small cap or larger |
| `1c_firms_drop_nonpositive_or_missing_be` | Keep firms with positive book equity |
| `1d_firms_drop_missing_chars` | Keep firms with none of the eight characteristics missing |
| `2a_holdings_clean` | The clean holdings |
| `2b_holdings_in_firm_universe` | Keep holdings in the firms of step 1 |
| `2c_holdings_drop_concentrated` | Drop investors whose largest position is more than 75% of their portfolio |
| `2d_holdings_min_degree` | Keep investors with at least 20 firms and firms with at least 20 investors, until nothing changes |

Then `portfolio_weight` is recomputed on the remaining portfolio, so it sums to
one for each investor.

| Table | One row per | Columns |
|---|---|---|
| `holdings` | investor × firm | As `holdings_s12`, with `portfolio_weight` recomputed |
| `investors` | investor | As `investors_s12`, with `n_holdings` and `aum` recomputed |
| `firm_quarterly` | firm | As `firm_quarterly_jkp`, not winsorized |
| `firm_quarterly_jkp_full` | firm | As `firm_quarterly_jkp_full`, not winsorized |
| `firm_names` | firm | `permco`, `name` (CRSP company name), `me` (CRSP market cap, USD), `quarter`, `permnos` |
| `filter_log` | filter step | `quarter`, `step`, `n_obs`, `n_investors`, `n_firms` |

Derived from S12, CRSP and JKP data licensed through WRDS: research by
subscribers only, do not redistribute.
