# P16. Asset and Investor Embeddings

## What the project is about

Gabaix, Koijen, Richmond and Yogo (2026), *Asset and Investor Embeddings*,
represent each firm by an **asset embedding**, a short vector learned from the
portfolios of the investors who hold it, and each investor by an **investor
embedding**. They compare several estimators on three benchmarks: relative
valuation, return comovement and a managed-portfolio prediction task.

This project rebuilds the paper's results from WRDS data in three parts: a
**replication** over the paper's sample, an **update** with the data that came
out after the paper, and an **extension** on the holdings data. The periods are
fixed in `PERIODS` in [`src/settings.py`](src/settings.py):

| Period | Quarters | Single cross section | Compared with |
| --- | --- | --- | --- |
| Replication | 2005Q1–2022Q4 | 2022Q4 | the paper |
| Update | 2023Q1–2025Q4 | 2025Q4 | our replication |

The results are written up in [`reports/report.tex`](reports/report.tex), and
the documentation site is at
<https://juan-de-haro.github.io/p16_gabaix_et_al_2026-site/>.

Team: Juan de Haro, Shuxin Zhang, Yanne Guo, Zonglin Li.

## Setup

1. Install the environment with [uv](https://docs.astral.sh/uv/):

   ```bash
   uv sync --locked
   ```

2. Copy [`.env.example`](.env.example) to `.env` and set `WRDS_USERNAME`, your
   WRDS account. `OPENAI_API_KEY` and `COHERE_API_KEY` are only needed for the
   text embeddings. On Windows, also set `USER`. Git ignores `.env`. The sample
   dates are fixed in `src/settings.py`; setting them in `.env` or on the
   command line raises an error.

3. To compile the report, install a LaTeX distribution such as TeX Live.

Run the pipeline:

```bash
uv run doit data_comparison  # extension first; needs S34 and the 2022 comparison inputs
uv run doit                  # replication, update, report and local ChartBook
uv run doit list             # every task, to run one by name
```

The extension is not part of the default run. Build it before the report so its
tables and figures are available when LaTeX reads them. A full first run can
take several hours and depends on WRDS and embedding inputs; the previously
recorded approximately three-hour run covered 2005Q1–2022Q4, not the full
2005Q1–2025Q4 sample. Check the generated report for pending items and missing
exhibits; a successful CI run does not establish a complete real-data build.

Tests and formatting, which CI also runs on every push:

```bash
uv run pytest
uv run ruff check . --fix
uv run ruff format .
```

Publish the documentation site:

```bash
uv run doit build_chartbook_site
uv run python src/publish_site.py
```

Before publishing, inspect the generated site for licensed row-level data and
run the public-site checks provided by the final merged ChartBook configuration.
The public Pages repository must contain only reviewed outputs.

## Replicate

We replicate Figures 3–7 and 9–13 and Table 2 of the paper. RS-L, Word2Vec and
PS-BERT are not replicated in the managed portfolio benchmark (Figures 12 and
13).

The pipeline goes S12, CRSP and JKP data → common sample (`preprocess`) →
embeddings → benchmarks (`relative_valuation`, `return_comovement`,
`managed_portfolio`) → `figures` and `tables` → the report. Each step is
described in [`design/`](design/README.md).

Each figure goes in `_output/figures/<name>/` as PNG, PDF and CSV, with the
paper's values drawn next to ours. The figure scripts are in `src/plots/` and
share their style through `src/plots/style.py`.

## Update

The update makes the same outputs, in the same way, over 2023Q1–2025Q4, with
2025Q4 as the single cross section. Its outputs have `_update` added to the
folder name, for example `_output/figures/figure09_return_comovement_update/`.
Each figure script takes `--period replication|update`.

The report also includes a separate frozen-embedding valuation experiment: it
holds the 2022Q4 embeddings fixed while evaluating later quarters. It is not a
substitute for every model and benchmark in the full update. See
[`design/frozen_valuation_update/README.md`](design/frozen_valuation_update/README.md).

## Extension

The extension agreed at the consultation has two parts:

1. **S12 in place of FactSet.** The paper uses FactSet holdings. We build the
   whole replication and update on Thomson Reuters S12 mutual fund holdings.
2. **How S34 could have been integrated.** S34 holds the 13F filings of every
   institution. We compare the S12 and S34 samples with the paper's, measure
   potential overlap (S34 includes fund families also in S12), and compare
   relative valuation with S12-only and S34-only embeddings. The valuation
   comparison covers 2022Q1–2022Q4. The overlap audit is limited by the
   2021Q1–2023Q4 fund–manager mapping and does not establish actual duplicated
   holdings; the coverage history uses a wider period.

Its tables and figures go in `_output/data_comparison/`, and the report's
Extension section is
[`reports/sections/data_comparison.tex`](reports/sections/data_comparison.tex).
