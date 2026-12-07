# Common sample

The pipeline filters the firm universe, removes concentrated funds and
iteratively screens investors and firms for sufficient connections. The
[preprocessing notes](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/blob/main/design/03_preprocessing.md)
give the rule order, the 75% concentration limit and the 20 × 20 screen.

| Internal table | Contents after filtering |
|---|---|
| `preprocessed_holdings` | One fund–firm position per quarter, with recomputed portfolio weights. |
| `preprocessed_investors` | The funds retained each quarter. |
| `preprocessed_firm_quarterly` | Firm characteristics used in the valuation benchmark. |
| `preprocessed_firm_quarterly_jkp_full` | The expanded characteristic set for retained firms. |
| `preprocessed_firm_names` | CRSP company names used as inputs to the text embeddings. |
| `preprocessed_filter_log` | Quarterly counts by processing step, including observations, funds and firms. Kept with the local run for diagnosis. |

The [data-validation pages](../data_validation.md) present aggregate checks
on the resulting sample.
