Layer 2 of the pipeline (`design/02_data_processing.md`): the firm
characteristics of Jensen, Kelly and Pedersen (JKP, *Is There a Replication
Crisis in Finance?*), US stocks from CRSP, aggregated from stocks to firms
(`permco`) at each quarter end of the sample. One file holds every quarter.
Built by `doit jkp` (`src/holdings_pipeline/pull_jkp.py`, then `clean_jkp.py`),
from `contrib_global_factor.global_factor` on WRDS.

The tables keep **every** JKP firm, micro and nano caps, firms with missing or
non-positive book equity and firms with missing characteristics included.
Values are **not winsorized**: the sample filters are applied by layer 3
(the `preprocessed_*` dataframes) and each benchmark winsorizes.

### `firm_quarterly_jkp`: the characteristics of the paper

| Column | Description |
|---|---|
| `quarter`, `permco` | Key |
| `me`, `log_me` | Market equity, millions of USD |
| `be`, `log_be` | Book equity, millions of USD |
| `log_be_me` | Log book-to-market |
| `at_gr1` | Asset growth |
| `gp_at` | Profitability |
| `ret_12_1` | Momentum |
| `div_at` | Dividends to assets |
| `beta_60m` | Market beta |
| `size_grp` | Largest JKP size group of the firm's stocks |

### `firm_quarterly_jkp_full`: all 153 main characteristics

`quarter`, `permco` and the 153 main JKP characteristics listed in
`data_manual/jkp_153_characteristics.csv`. Same firms as `firm_quarterly_jkp`;
used by Figure 4, Panel B.
