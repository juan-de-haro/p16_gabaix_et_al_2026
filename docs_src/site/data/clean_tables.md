# Layer 2: clean tables

One table per source, with firms identified by PERMCO
(`design/02_data_processing.md`).

| Table | What it holds |
|---|---|
| [S12 fund holdings](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/holdings_s12.md>) | Holdings by quarter, fund and firm |
| [S12 funds](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/investors_s12.md>) | One row per quarter and fund |
| [JKP firm characteristics](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/firm_quarterly_jkp.md>) | The eight characteristics of the paper, by quarter and firm |
| [JKP firm characteristics, all 153](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/firm_quarterly_jkp_full.md>) | Every JKP characteristic, by quarter and firm |
| [CRSP firm returns, monthly](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/firm_monthly.md>) | Monthly return and market cap of every CRSP firm: the returns of the return comovement benchmark |

```{toctree}
:hidden:
:titlesonly:

S12 fund holdings, clean </cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/holdings_s12>
S12 funds, clean </cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/investors_s12>
JKP firm characteristics </cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/firm_quarterly_jkp>
JKP firm characteristics, all 153 </cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/firm_quarterly_jkp_full>
CRSP firm returns and market cap, monthly </cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/firm_monthly>
```
