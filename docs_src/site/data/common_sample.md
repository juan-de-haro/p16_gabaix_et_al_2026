# Layer 3: the common sample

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

```{toctree}
:hidden:
:titlesonly:

Holdings, common sample </cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_holdings>
Investors, common sample </cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_investors>
Firm characteristics, common sample </cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_firm_quarterly>
Firm characteristics, all 153, common sample </cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_firm_quarterly_jkp_full>
Firm names, common sample </cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_firm_names>
Filter log, common sample </cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/preprocessed_filter_log>
```
