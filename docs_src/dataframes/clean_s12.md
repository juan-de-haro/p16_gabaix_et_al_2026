Layer 2 of the pipeline (`design/02_data_processing.md`): the clean S12 mutual
fund holdings, one folder per quarter of the sample,
`_data/clean/s12/YYYYQn/`. Built by `doit s12` (`src/holdings_pipeline/clean_s12.py`),
which validates each quarter and writes its report to
`_output/s12/YYYYQn/quality_report.html`.

Firms are CRSP `permco`s (the stocks of a firm are summed). Investors are S12
funds, `investor_id = "s12_<fundno>"`. Every file has a `quarter` column, so the
quarters read as one table.

### `holdings_s12`: one row per quarter × fund × firm

| Column | Description |
|---|---|
| `quarter` | Quarter-end date |
| `investor_id` | Fund, `s12_<fundno>` |
| `permco` | Firm (CRSP) |
| `shares` | Shares held, split-adjusted to the quarter end |
| `dollar_holding` | Value of the position at quarter-end prices, USD |
| `n_share_classes` | Stocks of the firm combined in the position |
| `rdate`, `fdate` | Report date and file date of the S12 filing |
| `me` | Market cap of the firm, USD (CRSP) |
| `log_h` | `log(dollar_holding)` |
| `portfolio_weight` | `dollar_holding` / the fund's total |
| `ownership_share` | `dollar_holding` / `me` |
| `ownership_total_s12`, `ownership_flag` | Audit: total S12 ownership of the firm, and a flag when it is implausible (above one) |

### `investors_s12`: one row per quarter × fund

`quarter`, `investor_id`, `source` (`s12`), `source_id` (`fundno`), `name`,
`country`, `ioc` (S12 investment objective code), `investor_type`, `rdate`,
`fdate`, `n_holdings` (firms held) and `aum` (total portfolio value, USD).

The S12 data are licensed through WRDS: research by subscribers only, do not
redistribute.
