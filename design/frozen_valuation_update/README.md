# Relative valuation with fixed 2022Q4 holdings embeddings

How long do the company vectors learned from 2022Q4 S12 holdings retain information about relative valuation? This evaluation keeps the **same 2022Q4 asset embeddings** in every quarter from 2023Q1 through 2025Q4. Each model uses its first four dimensions. RS-Binary is the primary result from [Shuxin's pilot](../frozen_valuation_pilot.md). RS-Ranks, RS-L-0 and RS-L-Min use the same protocol.

## Rebuild the report and ChartBook exhibit

From the repository root, run the following command in the project environment.
On Windows, if `USER` is unset, set it for the session (for example,
`$env:USER = $env:USERNAME` in PowerShell) before invoking the repository's tasks.

```shell
uv run doit frozen_valuation_figure
```

This task reads only the committed [quarterly aggregate CSV](quarterly_results.csv).
It requires no WRDS connection, local holdings, or model retraining.
It writes the report PDF, a PNG, a self-contained HTML chart with an accessible
quarterly table, and the numerical LaTeX macros to
`_output/figures/frozen_valuation_update/`. Open `frozen_valuation_update.html`
in a browser for a standalone preview. The upper panel shows matched firms
divided by eligible firms. The lower panel shows the held-out valuation scores.

The project report includes this figure in the relative valuation section,
alongside the separate quarterly-refit update once both branches are integrated.
`uv run doit compile_latex_docs:report` builds the project report and
`uv run doit build_chartbook_site` builds the local ChartBook, including the
registered chart. These project-wide tasks also require the other report or
site inputs. The [verification notes](verification/README.md) cover the
reference run hashes, the 12-quarter firm intersection and 2026 data availability.

## Results

| Evaluation year | Mean coverage | RS-Binary | Four characteristics | RS-Binary + characteristics |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 94.93% | 24.11% | 9.48% | 32.59% |
| 2024 | 85.89% | 16.43% | 17.29% | 32.93% |
| 2025 | 81.87% | 18.13% | 24.64% | 39.41% |

Each annual figure is the arithmetic mean of four quarterly values. The [quarterly results](quarterly_results.csv) include eligible, matched, excluded, training and test firm counts, all four embedding scores with and without characteristics, and the placebo, beta and characteristics baselines. The [annual means](annual_means.csv) use the same units. CSV coverage and scores are fractions, so 0.2252 is 22.52%.

Coverage fell in all 11 transitions, from 1,957 of 2,000 eligible firms (97.85%) to 1,515 of 1,882 (80.50%). Of the 2,088 firms with training vectors, 1,377 appeared in the matched sample in every quarter. Each score uses all firms matched in its own quarter. The company mix and the held-out firms can therefore change.

RS-Binary on its own beat the four characteristics in the first six quarters. The characteristics led in the next six. Its lowest standalone score was 12.22% in 2024Q4. It recovered to 19.96% in 2025Q4. Combining RS-Binary with characteristics improved on characteristics alone in **all 12 quarters**. These are descriptive comparisons on the scored firms. Changes in the scores cannot be attributed solely to the age of the vectors.

### Quarterly scores for the primary model

Scores in this table are percentages. The placebo column uses an extra decimal place because its scores are close to zero. Read the quarterly CSV for the full precision and results for the other three models.

| Quarter | Matched / eligible | Coverage | RS-Binary | Four characteristics | RS-Binary + characteristics | Beta | Placebo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023Q1 | 1,957 / 2,000 | 97.85 | 22.52 | 16.38 | 37.04 | 0.72 | −0.046 |
| 2023Q2 | 1,847 / 1,926 | 95.90 | 22.17 | 3.82 | 27.06 | −0.25 | −0.251 |
| 2023Q3 | 1,803 / 1,915 | 94.15 | 26.06 | 10.40 | 31.93 | 1.60 | 0.015 |
| 2023Q4 | 1,762 / 1,919 | 91.82 | 25.71 | 7.34 | 34.30 | 0.39 | −0.062 |
| 2024Q1 | 1,688 / 1,893 | 89.17 | 24.70 | 16.89 | 37.00 | 0.22 | −0.026 |
| 2024Q2 | 1,638 / 1,895 | 86.44 | 14.34 | 12.43 | 26.87 | −2.25 | 0.095 |
| 2024Q3 | 1,615 / 1,917 | 84.25 | 14.49 | 19.24 | 33.92 | −0.64 | −0.017 |
| 2024Q4 | 1,586 / 1,895 | 83.69 | 12.22 | 20.59 | 33.92 | 1.15 | 0.033 |
| 2025Q1 | 1,574 / 1,889 | 83.32 | 19.18 | 28.42 | 43.04 | 0.09 | −0.086 |
| 2025Q2 | 1,555 / 1,881 | 82.67 | 18.06 | 30.32 | 41.98 | −0.01 | −0.002 |
| 2025Q3 | 1,526 / 1,884 | 81.00 | 15.33 | 17.12 | 34.77 | −0.02 | 0.057 |
| 2025Q4 | 1,515 / 1,882 | 80.50 | 19.96 | 22.68 | 37.86 | −0.02 | 0.002 |

## What stays fixed and what is fitted each quarter

- **Fixed inputs.** Company vectors come from the 2022Q4 holdings cross-section. There is no pooled 2002–2022 fit and no retraining on post-2022 holdings. The dimension is four and the scoring seed is 32800 for all quarters.
- **Company universe.** The S12 and JKP preprocessing applies the paper's size, book equity, characteristic, portfolio concentration and iterative 20 × 20 screens. Coverage is the number of eligible companies with a finite frozen vector divided by *all eligible firms that quarter*. A firm missing from the old embeddings need not be a new listing.
- **Valuation target.** Within the matched quarter, the scorer takes the residual from regressing log market equity on log book equity. Target construction and characteristic clipping use the whole matched cross-section. The 80/20 split then holds out companies. Ten-fold cross-validation on the training companies selects the ridge penalty. The four characteristics are beta, asset growth, gross profits to assets and dividends to assets.
- **Comparison.** Each quarter's models and benchmarks use identical firms, targets and split. The placebo is the pilot's seeded four-dimensional Gaussian baseline. The reported equation (15) score is `1 - Var(test target - prediction) / Var(test target)`. Higher values indicate more of the cross-sectional variation explained. This design evaluates the persistence of the embeddings. The valuation regression is refitted each quarter. A score is neither a portfolio return nor a forecast made at the end of 2022.

## Run from existing local inputs

Use a licensed local copy of the data. From the repository root, run `uv sync --locked`. Set `PYTHONPATH` to `src` for the following module command. In PowerShell use `$env:PYTHONPATH = "src"`. In bash or zsh use `export PYTHONPATH=src`.

| Required input under the data directory | Contents |
| --- | --- |
| `embeddings/<model>/asset/2022Q4.parquet` | Saved asset vectors for each of the four RS variants |
| `embeddings/<model>/metadata/2022Q4.json` | Per-model provenance, including the asset file and training holdings hashes |
| `preprocessed/holdings/2022Q4.parquet` | The exact holdings file used to train the saved vectors |
| `preprocessed/firm_quarterly/YYYYQn.parquet` | One eligible firm table per evaluation quarter, 2023Q1–2025Q4 |

Run the following command once. Choose a new local output directory for each run.

```text
uv run python -m benchmarks.relative_valuation.frozen_update --data-dir _data --output-dir _output/frozen_valuation_update
```

If the 12 firm tables are in a separate directory, pass `--firm-dir PATH_TO_FIRM_TABLES`. Keep `--data-dir` pointed at the 2022Q4 training artifacts. The command writes `quarterly_results.csv`, `annual_means.csv` and a local `run_manifest.json` with input fingerprints. It needs no WRDS or embedding API connection to score existing inputs.

## Prepare missing inputs

For a fresh build, use the repository's documented WRDS setup and [holdings preprocessing](../03_preprocessing.md). In a separate local data directory, `uv run doit s12 jkp preprocess` builds the project inputs for the configured sample. Ensure the sample covers 2022Q4–2025Q4. For a single quarter, the preprocessing task is named, for example, `preprocess:2023Q1`. If rebuilding the training artifacts, run the four 2022Q4 embedding tasks on that quarter's preprocessed holdings.

```text
uv run doit rs_embeddings:rs_binary:2022Q4 rs_embeddings:rs_ranks:2022Q4 rs_embeddings:rs_l_0:2022Q4 rs_embeddings:rs_l_min:2022Q4
```

If the S12 and JKP clean inputs already exist, the following command writes the 12 firm tables to a separate directory without changing the standard outputs. Pass that directory to the scoring command with `--firm-dir`.

```text
uv run python src/holdings_pipeline/prepare_frozen_valuation_inputs.py --data-dir _data --output-dir _data/frozen_valuation_firms
```

For a licensed local JKP projection containing all twelve quarter ends, the same preparation command accepts `--jkp-projection PATH_TO_PARQUET`. The reviewed run used the US CRSP-linked quarter-end rows from `contrib_global_factor.global_factor` and the project's existing clean S12 files. See the input-preparation module for the expected JKP columns. Row-level holdings, firm tables, vectors, predictions and company identifiers stay outside the PR.

## Validation and provenance

The reviewed scores were independently checked using the local inputs, common splits, held-out predictions and both the paper's variance-ratio score and conventional SSE-based R². All 48 model–quarter evaluations and 240 score rows were checked. The latter count includes the same three baselines repeated for each model. The published quarterly table shows each baseline once.

The original embedding metadata identify training revision `38adcc88` and record a working tree with uncommitted changes. The saved vectors and training holdings matched their recorded SHA-256 hashes. A new training run can yield different files. The first 16 hexadecimal digits below identify the original references for comparison.

| 2022Q4 artifact | SHA-256 prefix |
| --- | --- |
| Training holdings | `a1f19a8d9c9e4313` |
| RS-Binary assets | `7f830d294f14263f` |
| RS-Ranks assets | `2ebf3fd5787c9d44` |
| RS-L-0 assets | `f05a0e404ecd0609` |
| RS-L-Min assets | `ff91e0ba0ad9d5d1` |

To compare every cell in both regenerated CSVs with the reference files, set `FROZEN_UPDATE_RESULTS_DIR` to the scoring output directory before running the tests. For the example above use `$env:FROZEN_UPDATE_RESULTS_DIR = "_output/frozen_valuation_update"` in PowerShell or `export FROZEN_UPDATE_RESULTS_DIR=_output/frozen_valuation_update` in bash or zsh. Without this variable only the local regeneration comparison skips.

```text
uv run pytest tests/test_frozen_valuation_pilot.py tests/test_compare_embeddings.py tests/test_frozen_update.py tests/test_prepare_frozen_valuation_inputs.py tests/test_frozen_update_results.py
```

This evaluation ends at 2025Q4. Quarterly refits of the holdings models, later quarters, and other benchmarks can be reported separately. Neither the default pipeline nor the report or site publication tasks are changed.
