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

The report source is [`reports/report.tex`](reports/report.tex). The project
has a [GitHub Pages site](https://juan-de-haro.github.io/p16_gabaix_et_al_2026-site/)
for publication.

Team members are Juan de Haro, Shuxin Zhang, Yanne Guo and Zonglin Li.

## Setup

1. From the repository root, install the locked environment with
   [uv](https://docs.astral.sh/uv/).

   ```bash
   uv sync --locked
   ```

2. Copy [`.env.example`](.env.example) to `.env` and set `WRDS_USERNAME` for
   WRDS pulls. Set `OPENAI_API_KEY` and `COHERE_API_KEY` if you need to
   generate the text embeddings. On Windows, set `USER` if it is unset.
   Git ignores `.env`. The sample dates are fixed in
   [`src/settings.py`](src/settings.py).
3. Install LaTeX with `latexmk` and XeLaTeX on your path.

### Build the report and ChartBook locally

Run these commands in order. The first builds the S12/S34 extension using
the 2022 comparison inputs. The default run then uses the available
extension exhibits when it builds the report and notebooks.

```bash
uv run doit data_comparison
uv run doit
```

Open **`reports/report.pdf`** and **`docs/index.html`** locally. Check for
missing figures, tables and pending text in the PDF. These commands do not
publish the site. A first run needs WRDS data and embedding inputs. The
previously recorded three-hour run covered 2005Q1–2022Q4. The full run also
includes the update through 2025Q4 and can take longer. CI alone does not
verify a complete build with real data.

**Where to find things.** [`src/`](src/) contains the pipelines, models and
notebooks. [`design/`](design/README.md) documents the methods, and
[`reports/`](reports/) contains the LaTeX source. By default, `_data/` holds
local research data and `_output/` holds generated figures and tables.
Run `uv run doit list` to see the individual tasks.

To run the tests and formatting checks independently, use the following commands.

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

### Public ChartBook and publishing

The root `chartbook.toml` registers reviewed aggregate outputs, charts and
notebooks for the public site. ChartBook displays sample dataframe rows in
its pages and indexes, so licensed row-level research data must not be
registered there. The full research inventory is documented in
[`config/chartbook-internal.toml`](config/chartbook-internal.toml) and the
[catalog inventory](design/public_chartbook_catalog.md); use the internal
catalog only in a separate authorized private checkout.

```bash
uv run chartbook run --check
uv run python src/public_site_check.py
uv run pytest -q tests/test_public_chartbook.py
```

The site check examines the catalog, pages, downloads, notebook sources and
search index. Inspect the rendered site and notebook outputs before publishing.
Publishing is a separate step: `uv run python src/publish_site.py` checks the
site again, then updates the separate public Pages repository. It does not run
as part of the local build.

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

The [S12 validation archive](design/s12_history/README.md) covers 96 quarters
from 2002Q1 through 2025Q4. The replication figures use the shorter period
in the table above.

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
2. **How S34 could have been integrated.** S34 covers holdings reported by
   institutional managers that file Form 13F. We compare the S12 and S34 samples with the paper's, measure
   potential overlap (S34 includes fund families also in S12), and compare
   relative valuation with S12-only and S34-only embeddings. The valuation
   comparison covers 2022Q1–2022Q4. The overlap audit is limited by the
   2021Q1–2023Q4 fund–manager mapping and does not establish actual duplicated
   holdings; the coverage history uses a wider period.

Its tables and figures go in `_output/data_comparison/`, and the report's
Extension section is
[`reports/sections/data_comparison.tex`](reports/sections/data_comparison.tex).
