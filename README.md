P16. Asset and Investor Embeddings
==================================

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

## Replicate

We replicate Figures 3–7 and 9–13 and Table 2 of the paper. RS-L, Word2Vec and
PS-BERT are not replicated in the managed portfolio benchmark (Figures 12 and
13).

The default run builds everything, from the WRDS pulls to the report (see
[Setup](#setup) for WRDS access):

```bash
uv run doit          # the whole pipeline; a first run takes a few hours
uv run doit list     # the tasks, to run one by name
```

The pipeline goes S12, CRSP and JKP data → common sample (`preprocess`) →
embeddings → benchmarks (`relative_valuation`, `return_comovement`,
`managed_portfolio`) → `figures` and `tables` → the report. Each step is
described in [`design/`](design/README.md).

Each figure goes in `_output/figures/<name>/` as PNG, PDF and CSV, with the
paper's values drawn next to ours. The figure scripts are in `src/plots/` and
share their style through `src/plots/style.py`.

## Update

The update makes the same outputs, in the same way, over 2023Q1–2025Q4, with
2025Q4 as the single cross section. The default run builds it with the
replication. Its outputs have `_update` added to the folder name, for example
`_output/figures/figure09_return_comovement_update/`. Each figure script takes
`--period replication|update`.

## Extension

The extension agreed at the consultation has two parts:

1. **S12 in place of FactSet.** The paper uses FactSet holdings. We build the
   whole replication and update on Thomson Reuters S12 mutual fund holdings.
2. **How S34 could have been integrated.** S34 holds the 13F filings of every
   institution. We compare the S12 and S34 samples with the paper's, measure
   how far the two sources overlap (S34 includes fund families that are also
   in S12, such as Vanguard), and compare relative valuation with S12-only and
   S34-only embeddings.

The default run leaves S34 out, so run the extension by name:

```bash
uv run doit data_comparison
```

Its tables and figures go in `_output/data_comparison/`, and the report's
Extension section is
[`reports/sections/data_comparison.tex`](reports/sections/data_comparison.tex).

## Setup

Install the environment with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

Copy [`.env.example`](.env.example) to `.env` and set `WRDS_USERNAME` (your
WRDS account; Git ignores `.env`). `OPENAI_API_KEY` and `COHERE_API_KEY` are
only needed for the text embeddings. On Windows, also set `USER`. The sample
dates are fixed in `src/settings.py`; setting them in `.env` or on the command
line raises an error.

Compiling the report needs a LaTeX distribution such as TeX Live.

Tests and formatting, which CI also runs on every push:

```bash
uv run pytest
uv run ruff check . --fix
uv run ruff format .
```

To publish the documentation site, build it and push it to the site
repository:

```bash
uv run doit build_chartbook_site
uv run python src/publish_site.py
```
