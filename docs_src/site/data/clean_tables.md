# Clean tables

The research pipeline builds these tables locally from WRDS. CRSP's company
identifier, `permco`, links firms across the tables. The
[processing notes](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/blob/main/design/02_data_processing.md)
explain the joins, units and quality checks.

| Internal table | Observation and fields |
|---|---|
| `holdings_s12` | One fund and firm in a quarter, with shares, dollar holding, portfolio weight and ownership share. S12 share classes are mapped to CRSP firms and combined. |
| `investors_s12` | One S12 fund in a quarter, with its identifier, name, position count and assets under management. |
| `firm_quarterly_jkp` | One firm per quarter with the eight JKP characteristics used in the benchmarks. |
| `firm_quarterly_jkp_full` | The expanded JKP firm-quarter file with 153 characteristics. |
| `firm_monthly` | Monthly CRSP return and market capitalization aggregated to a company. |

These are schema descriptions. The public [S12 coverage](../data_validation/s12.md)
shows how many funds, companies and positions remain per quarter.
