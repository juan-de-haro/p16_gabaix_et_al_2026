# Layer 3: Preprocessing (common sample)

**Goal:** apply the sample filters that **every** model and benchmark of the paper shares, and write one set of aligned tables per quarter. All models (recommender systems, Word2Vec, BERT) and all benchmarks read their holdings and firm data from this layer.

- **Script:** `src/holdings_pipeline/preprocess.py`
- **Reads:** layer 2 clean tables (`_data/clean/`)
- **Writes:** `_data/preprocessed/<table>/YYYYQn.parquet`, one file per table and quarter
- **Paper reference:** Gabaix, Koijen, Richmond and Yogo, Appendix D.1.2 and D.1.3 (p. 63). Section 5.1 (p. 23) summarizes them.

## Rules

1. **Only filters shared by all models and benchmarks.** Anything that only some models or benchmarks use belongs to layer 4 (see [What this layer does not do](#what-this-layer-does-not-do)).
2. **One quarter at a time.** Each quarter is a separate cross-section, processed independently and written to its own files.
3. **One universe per quarter.** After preprocessing, every table of a quarter has exactly the same firms (`permco`) and investors (`investor_id`). The script raises an error otherwise.
4. **Every filter is logged** in `filter_log`.
5. **Source-independent.** The layer does not care whether holdings come from S12 alone or from S12 and S34 combined, as long as the input follows the schema below.

## Inputs

For each quarter `YYYYQn`, the script reads five tables. Today they are the S12-only clean tables (team decision of 2026-12-02: S12 only). A combined S12/S34 source must provide the same columns.

| Input | Path | One row per |
|---|---|---|
| Holdings | `_data/clean/s12/YYYYQn/holdings_s12.parquet` | investor × firm, in that quarter |
| Investors | `_data/clean/s12/YYYYQn/investors_s12.parquet` | investor, in that quarter |
| Firm names | `_data/clean/s12/YYYYQn/firm_names_s12.parquet` | firm, in that quarter |
| Firm characteristics | `_data/clean/jkp/firm_quarterly_jkp.parquet` | quarter × firm (all quarters in one file) |
| All JKP characteristics | `_data/clean/jkp/firm_quarterly_jkp_full.parquet` | quarter × firm (all quarters in one file) |

A quarter is processed only if it has clean S12 holdings **and** JKP rows for that quarter end.

### Required columns

Columns not listed here are passed through unchanged.

| Input | Required columns | Expectations |
|---|---|---|
| Holdings | `quarter`, `investor_id`, `permco`, `dollar_holding` | `quarter` is the quarter-end date and is the same in every row; `(investor_id, permco)` is unique; `dollar_holding` is positive and finite |
| Investors | `quarter`, `investor_id` | Contains every investor in the holdings; one row per investor |
| Firm names | `permco` | Contains every firm in the holdings; one row per firm |
| Firm characteristics | `quarter`, `permco`, `size_grp`, `me`, `be`, `log_be_me`, `at_gr1`, `gp_at`, `ret_12_1`, `div_at`, `beta_60m` | **Unfiltered and unwinsorized**: all JKP firms, aggregated to PERMCO by `clean_jkp.py`. `size_grp` is the largest JKP size group among the firm's PERMNOs |
| All JKP characteristics | `quarter`, `permco` | Same firms as the firm characteristics table |

`investor_id` carries the source prefix (`s12_<fundno>`, `s34_<mgrno>`), so investors from different sources never collide.

## Processing steps

Steps run in this order for each quarter. The step names are the `step` values in `filter_log`.

| # | Step | `filter_log` step | Paper |
|---|---|---|---|
| 1a | Start from all JKP firms of the quarter | `1a_firms_all` | |
| 1b | Keep firms with at least one stock that is small cap or larger (`size_grp` in small, large, mega). Drops micro and nano caps, and firms without a size group | `1b_firms_drop_micro_nano` | D.1.2 |
| 1c | Keep firms with positive book equity. Missing `be` is dropped too (in 2022, all the firms this step drops have missing `be`) | `1c_firms_drop_nonpositive_or_missing_be` | D.1.2 |
| 1d | Keep firms with none of the eight characteristics missing (`me`, `be`, `log_be_me`, `at_gr1`, `gp_at`, `ret_12_1`, `div_at`, `beta_60m`) | `1d_firms_drop_missing_chars` | D.1.2 |
| 2a | Start from the clean holdings | `2a_holdings_clean` | |
| 2b | Keep holdings in the firms that passed step 1 | `2b_holdings_in_firm_universe` | D.1.3 (merge) |
| 2c | Drop investors whose largest position is **more than 75%** of their portfolio | `2c_holdings_drop_concentrated` | D.1.3 |
| 2d | Keep investors with at least 20 firms and firms with at least 20 investors, repeating both screens until nothing changes | `2d_holdings_min_degree` | D.1.3 |
| 3 | Recompute `portfolio_weight` on the remaining portfolio | | |
| 4 | Restrict investors, firm characteristics and firm names to the final investors and firms | | |

### Decisions taken where the paper is not explicit

- **Portfolio used for the 75% rule.** Weights are measured on the portfolio after step 2b, that is, restricted to the firm universe. This follows the order of D.1.3, which merges the holdings with the firm data before dropping concentrated investors, and it is the portfolio that enters the asset–investor matrix. For example, an investor with 90% in a micro cap and 10% in two eligible firms is **kept**: after step 2b, its portfolio is 50/50.
- **The 75% rule is applied once,** before the 20 × 20 screen, and not inside its loop. After the 20 × 20 screen and the recomputation of weights, no investor in 2022 exceeds 75%.
- **"Exceeds 75%" is strict:** an investor with exactly 75% in one firm is kept.
- **Portfolio weights are recomputed** (step 3). The paper does not say so, but weights must sum to one over the portfolio the models see.

## Outputs

All outputs are in `_data/preprocessed/`, one Parquet file per quarter: `_data/preprocessed/<table>/YYYYQn.parquet`.

| Table | One row per | Key | Main use |
|---|---|---|---|
| `holdings` | investor × firm | `investor_id`, `permco` | All models; managed portfolio benchmark |
| `investors` | investor | `investor_id` | Describing investors (Figure 2) |
| `firm_quarterly` | firm | `permco` | Relative valuation, return comovement and managed portfolio benchmarks |
| `firm_quarterly_jkp_full` | firm | `permco` | Figure 4, Panel B |
| `firm_names` | firm | `permco` | Text-based embeddings (Figures 4 and 7); reading results |
| `filter_log` | filter step | `step` | Validation; comparison with Figure 2 |

Every table also has the `quarter` column (quarter-end date), so files can be concatenated across quarters.

### `holdings`

Same columns as the clean holdings. Rows are only those that survive steps 1–2.

| Change | Detail |
|---|---|
| Rows | Only firms in the firm universe, investors not concentrated, and the 20 × 20 core |
| `portfolio_weight` | **Recomputed:** `dollar_holding` / investor's total `dollar_holding` over the remaining rows. Sums to 1 per investor |
| Other columns | Unchanged from the clean table (`dollar_holding`, `shares`, `log_h`, `ownership_share`, `rdate`, `fdate`, …). `ownership_share` = holding / firm market cap, which does not depend on the filters. S12 audit columns such as `ownership_total_s12` still describe the clean S12 sample |
| Order | Sorted by `investor_id`, `permco` |

Minimal columns a model can rely on: `quarter`, `investor_id`, `permco`, `dollar_holding`, `portfolio_weight`. This is also what the managed portfolio benchmark expects (`prepare_cases` in `src/valuation/managed_portfolio.py`, on branch `shuxin/managed-portfolio-benchmark`).

### `investors`

Same columns as the clean investors table, for the investors that remain in `holdings`.

| Change | Detail |
|---|---|
| Rows | Only investors in the final `holdings` |
| `n_holdings` | **Recomputed:** number of firms in the final `holdings` |
| `aum` | **Recomputed:** total `dollar_holding` in the final `holdings` |
| Other columns | Unchanged (`name`, `source`, `source_id`, `investor_type`, `rdate`, `fdate`, …) |

### `firm_quarterly`

The JKP firm characteristics of the quarter, for the firms in the final `holdings`.

| Column | Description |
|---|---|
| `quarter`, `permco` | Key |
| `me`, `log_me` | Market equity, millions of USD |
| `be`, `log_be` | Book equity, millions of USD |
| `log_be_me` | Log book-to-market, `log_be - log_me` |
| `at_gr1` | Asset growth |
| `gp_at` | Profitability |
| `ret_12_1` | Momentum |
| `div_at` | Dividends to assets |
| `beta_60m` | Market beta |
| `size_grp` | Largest JKP size group of the firm's stocks (small, large or mega) |

| Change | Detail |
|---|---|
| Rows | Only firms in the final `holdings` (a subset of the firms that passed step 1) |
| Values | **Unchanged: not winsorized.** Each benchmark winsorizes (see below) |

### `firm_quarterly_jkp_full`

`quarter`, `permco` and the 153 main JKP characteristics, for the firms in the final `holdings`. Values unchanged and not winsorized.

### `firm_names`

Same columns as the clean firm names (`permco`, `name`, `me`, `quarter`, `permnos`), for the firms in the final `holdings`. `permco` is cast to `int64`. Note that `me` here is the CRSP market cap in USD, not the JKP `me` in millions.

### `filter_log`

One row per step of the table [above](#processing-steps).

| Column | Description |
|---|---|
| `quarter` | Quarter-end date |
| `step` | Step name (`1a_…` to `2d_…`) |
| `n_obs` | Rows after the step: firms for steps 1a–1d, holdings for steps 2a–2d |
| `n_investors` | Investors after the step (empty for the firm steps 1a–1d) |
| `n_firms` | Firms after the step |

## Guarantees (tested)

For each saved quarter, `tests/test_preprocess.py` checks:

- `holdings`, `firm_quarterly`, `firm_quarterly_jkp_full` and `firm_names` have exactly the same set of `permco`, each once.
- `holdings` and `investors` have exactly the same set of `investor_id`, each once.
- `(investor_id, permco)` is unique in `holdings`, `dollar_holding` is positive, and all rows have the same quarter-end date.
- Every investor has at least 20 firms and every firm at least 20 investors.
- `portfolio_weight` sums to 1 for every investor.
- Counts in `filter_log` never increase, and the last step matches the number of rows in `holdings`.
- Plausibility of the firm screens: micro/nano caps keep 25–75% of the firms; the book-equity step keeps 85–100%; the missing-characteristics step keeps 60–100%; and the firm universe after step 1 has 1,500–3,500 firms.

Unit tests with synthetic data cover each filter, including the 75% rule measured after the firm screen.

## What this layer does not do

These steps are used by only some models or benchmarks, so they run downstream in layer 4, on the preprocessed tables:

| Step | Paper | Used by | Not used by |
|---|---|---|---|
| Centered, winsorized log dollar holdings (`log_h_centered`): subtract investor median, then firm median; winsorize at 2.5% / 97.5%; recenter with investor and firm means | D.1.3 | RS-L-0, RS-L-Min, RS-L | RS-Binary, RS-Ranks, Word2Vec, PS-BERT, OS-BERT |
| Winsorizing firm characteristics in each quarter: `log_be_me`, `at_gr1`, `gp_at`, `ret_12_1` at 1% / 99%; `div_at` at 99%; `beta_60m` not winsorized | D.1.2 | Benchmarks that use characteristics (Figures 5, 6, 9, 12) | All embedding models |
| Train/test splits (80/20 firms, 90/10 investors) | Section 4 | Each benchmark | |

`firm_monthly` (monthly returns, Figure 9) is not part of this layer either. The comovement benchmark uses returns in quarter *t* for firms in the universe of quarter *t − 1*, so it must keep every CRSP firm and select them in layer 4.

## How to run

```bash
uv run doit preprocess                 # every quarter of the sample, with its upstream tasks
uv run doit preprocess:2022Q4          # one quarter
uv run pytest tests/test_preprocess.py
```

The `doit` task has one subtask per quarter of the sample (`START_DATE` to `END_DATE` in `settings.py`). Each subtask depends on the clean S12 tables of its quarter and on the JKP firm tables, so `doit` first runs `s12` and `jkp` if they are out of date. `jkp:pull` downloads the JKP characteristics of the whole sample.

`task_s12` still builds only the last quarter of the sample (issue #15). Until it builds every quarter, the earlier quarters get a `preprocess` subtask only if their clean S12 files already exist, so a fresh checkout does not fail on files no task can build yet.

The script can also run on its own, without `doit`:

```bash
uv run python src/holdings_pipeline/preprocess.py                    # every available quarter
uv run python src/holdings_pipeline/preprocess.py --quarter 2022Q4   # one quarter (repeatable)
```

The 2022 quarters take about 5 seconds in total, once the clean tables exist. The outputs are not yet declared in `chartbook.toml`.

## Results for 2022

Final sample per quarter (step 2d):

| Quarter | Holdings | Investors | Firms |
|---|---:|---:|---:|
| 2022Q1 | 1,446,118 | 10,011 | 2,075 |
| 2022Q2 | 1,562,848 | 11,373 | 2,073 |
| 2022Q3 | 1,530,999 | 11,029 | 2,086 |
| 2022Q4 | 1,590,237 | 11,686 | 2,094 |

Steps for 2022Q4:

| Step | Rows | Investors | Firms |
|---|---:|---:|---:|
| 1a_firms_all | 5,369 | | 5,369 |
| 1b_firms_drop_micro_nano | 2,756 | | 2,756 |
| 1c_firms_drop_nonpositive_or_missing_be | 2,582 | | 2,582 |
| 1d_firms_drop_missing_chars | 2,111 | | 2,111 |
| 2a_holdings_clean | 1,935,608 | 21,101 | 5,091 |
| 2b_holdings_in_firm_universe | 1,644,826 | 20,197 | 2,106 |
| 2c_holdings_drop_concentrated | 1,641,703 | 17,515 | 2,106 |
| 2d_holdings_min_degree | 1,590,237 | 11,686 | 2,094 |

**Cross-check.** Without the 75% rule, 2022Q4 reproduces the S12 SVD pilot exactly (`design/s12_svd_valuation_pilot.md`, branch `shuxin/managed-portfolio-benchmark`): 1,644,826 holdings in the firm universe, then 1,590,237 holdings, 11,686 investors and 2,094 firms after the 20 × 20 screen.

**Effect of the 75% rule.** It drops about 2,200–2,700 investors per quarter, but almost all of them have fewer than 20 firms and would be dropped by the 20 × 20 screen anyway. The final sample is identical with and without the rule in 2022Q1 and 2022Q4. In 2022Q2 and 2022Q3, it drops one investor that the 20 × 20 screen would have kept.

**Comparison with the paper.** Figure 2 reports roughly 1,500–1,800 firms per quarter. We keep about 2,080. The investor counts are not comparable: the paper uses FactSet fund-level data, including ETFs and hedge funds, and we use S12 only.

## Open points

- **Report-date rule in the S12 input.** The paper keeps fund reports only if they are within five days of the quarter end (Appendix D.1.1); `clean_s12.py` does not yet (issue #17). Fixing it upstream will change the investors entering this layer.
- **Combined S12/S34 input.** When S34 returns, the combined holdings must follow the [input schema](#required-columns), with deduplication of overlapping funds and managers done in layer 2.
- **All quarters in `doit`.** Once `task_s12` builds every quarter (issue #15), remove the "only if the clean files exist" condition in `task_preprocess` and make each subtask depend on the S12 task of its quarter.
- **`chartbook.toml` declarations** for the outputs are still to be added.
