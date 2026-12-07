P16. Asset and Investor Embeddings
==================================

## About this project

A data science project

## Quick Start

### S12 data contribution

The main build includes quarterly S12 holdings from 2005Q1 through 2025Q4.
The benchmarks and the paper's figures and tables are made once for each
period of the report (`PERIODS` in `src/settings.py`): the **replication**,
2005Q1–2022Q4, the paper's period, with single cross sections in 2022Q4; and
the **update**, 2023Q1–2025Q4, with single cross sections in 2025Q4. The
update's outputs go in folders with `_update` added to the name, such as
`_output/figures/figure09_return_comovement_update/`. Each figure script takes
`--period replication|update`; doit has one subtask per figure and period.
Set `WRDS_USERNAME` in the local, Git-ignored `.env` and use your existing WRDS
PostgreSQL login. The fixed dates live in `src/settings.py`. A date in the
environment, the dotenv file or the doit command line raises an error.

```bash
uv sync --locked
uv run doit s12
uv run pytest
```

Each annual pull selects one report per fund and quarter in WRDS, applies the
five-day report window and downloads candidate positions. The build reuses
verified annual files and shared CRSP data. The [historical S12 runbook](design/s12_history/README.md)
links the quarterly coverage, validation checks, ownership exceptions and timing
comparison. Open `_output/s12/<quarter>/quality_report.html` for a single quarter.

These are S12-only inputs to the joint pipeline. S12/S34 deduplication follows
after combining sources. See [processing details](design/02_data_processing.md#implemented-s12-contribution).

### Preprocessing (common sample)

`src/holdings_pipeline/preprocess.py` applies the sample filters that every
model and benchmark shares (Appendix D.1.2–D.1.3): the JKP firm universe, the
75% concentration rule and the iterative 20x20 screen. It writes one set of
aligned tables per quarter to `_data/preprocessed/<table>/YYYYQn.parquet`
(`holdings`, `investors`, `firm_quarterly`, `firm_quarterly_jkp_full`,
`firm_names`, `filter_log`).

```bash
uv run doit preprocess
uv run pytest -q tests/test_preprocess.py
```

See [the preprocessing design](design/03_preprocessing.md) for its inputs,
outputs and decisions.

The optional ownership audit uses additional locally cached WRDS/SEC evidence;
its provenance and unresolved findings are documented in the processing notes.
The dependency lock pins PyArrow 19.0.1 for compatibility with NumPy 1.26.4.

### S34 and JKP data contribution

S34 (TR 13F institutional holdings) and JKP (firm characteristics) scripts and
tests live in `src/holdings_pipeline/`. Like S12, S34 covers every quarter from
`START_DATE` to `END_DATE` in `src/settings.py`: doit runs one task per quarter
(`s34_pull:<YYYYQn>`, `s34_clean:<YYYYQn>`); the default run leaves them out.
On Windows, also set `USER=<your name>` in `.env`, because `dodo.py` reads it.

```bash
uv run doit s34_clean s34_history jkp
uv run pytest -q tests/test_s34.py tests/test_s34_history.py tests/test_jkp.py
```

Outputs in `_data/`:

- `clean/s34/<YYYYQn>/holdings_s34.parquet`, `investors_s34.parquet`, `filter_log_s34.parquet`
- `clean/s34/<YYYYQn>/holdings_s34_security.parquet` (accepted security-level links for reconciliation)
- `clean/s34/filter_log_s34.parquet` (the logs of the sample quarters, stacked)
- Raw layer (`pull_s34.py`, as delivered): `raw/s34/<YYYYQn>/s34type1.parquet`, `s34type3.parquet`, `msf_v2.parquet`, and `raw/crsp/stocknames_v2.parquet`. `clean_s34.py` reads only these, so a cleaning change reruns without WRDS.
- JKP: `clean/jkp/firm_quarterly_jkp.parquet`, `firm_quarterly_jkp_full.parquet`, `filter_log_jkp.parquet` (every JKP firm, aggregated to PERMCO; not filtered or winsorized); raw layer `raw/jkp/jkp_raw.parquet` and `jkp_full_raw.parquet`

`_output/s34_history/quarterly_coverage.csv` summarizes each sample quarter
(`s34_history.py`, as `s12_history.py` does for S12). `design/s34_history/` keeps
the same table for the full history, 2005Q1–2025Q4, and says how it was made.

The historical-CUSIP fallback is off, the agreed matching policy. The
sensitivity run, `uv run python src/holdings_pipeline/clean_s34.py
--historical-fallback`, writes to `_data/clean/s34_historical_fallback/`, so it
never replaces the main tables.

Units: S34 `dollar_holding` and `aum` are in USD; JKP `me` and `be` are in
millions of USD. Each script's docstring documents its processing rules.

Two TR data issues found while building S34 also apply to S12:

- Excluding foreign-incorporated firms (`usincflg = 'Y'`) drops US-listed
  ordinary shares that are in the JKP universe. In 2022Q4, 258 of the 259
  universe firms without S34 holdings were foreign-incorporated. S34 keeps them.
- From 2011, and heavily from 2017Q4, TR records some holdings under a CUSIP the
  security only received later (e.g. GE in 2017Q4 uses its post-2021 CUSIP).
  The historical-CUSIP fallback recovers them (about 8% of 2017Q4 holdings); it
  is off by default, so they are not matched.

S34 includes fund families that are also in S12 (e.g. Vanguard), so S34 and S12
must not be combined until the overlap rule is agreed. See
`src/holdings_pipeline/MERGE_NOTES.md`.

### Provisional 2022Q4 holdings integration

The pilot uses a common matching policy: a unique CRSP CUSIP link valid on the
holdings report date, followed by US-exchange-listed ordinary-share eligibility.
Foreign incorporation alone is not an exclusion. Ambiguous S34 direct CUSIPs and
multiple source CUSIPs resolving to one manager/security are quarantined rather
than arbitrarily selected or summed. S34's historical-CUSIP fallback is **off**
for the common pilot; its sensitivity run (`clean_s34.py --historical-fallback`)
writes to its own folder and does not feed this table.

After configuring local WRDS access, run the pilot with the following commands.

```bash
uv run doit holdings_provisional
uv run pytest -q tests/test_integrate_holdings.py
```

This writes `_data/clean/combined/2022Q4/holdings_provisional.parquet` and
`_output/combined/2022Q4/matching_audit.json` plus a local
`link_conflicts.parquet` review file. The audit includes source-level date-valid
match rates, same-date CUSIP link disagreements, source counts, and firm overlap.
The provisional table is withheld if the two sources disagree on a same-date
CUSIP link. A shared firm does **not**
prove that an S12 fund and S34 manager are distinct economic investors. This table
does not resolve their overlap, apply the final firm universe or 20-by-20 filter,
or provide final portfolio weights. It is an input to Juan's final-sample stage.

### Provisional 2022Q4 company characteristics

With the same ignored `.env` date range and WRDS access, run:

```bash
conda run -n finm python -m doit firm_characteristics
```

The full run order and manual command are at the top of
`src/holdings_pipeline/build_q4_firm_characteristics.py`. The task writes
`_data/clean/firm_characteristics/2022Q4/firm_quarterly_provisional.parquet`
with one row per eligible matched `quarter × permco`. It uses CRSP quarter-end
market equity as `me` and JKP's Compustat-derived book equity as `be`, both in
USD millions. The core JKP characteristics are market-equity weighted across
share classes. `log_be_me` is recomputed using the CRSP value.

Inspect `_output/firm_characteristics/2022Q4/coverage_audit.json` and
`firm_coverage.parquet` for unmatched CRSP/JKP firms, eligibility exclusions,
and inconsistent book equity within a `gvkey`. These are provisional inputs for
the initial valuation benchmark. Final sample filters and winsorization belong
after Juan's combined sample is agreed; the S12/S34 economic overlap remains
unresolved.

### Relative valuation benchmark

After building the preprocessed holdings and firm characteristics and the RS and
placebo embeddings, run `uv run doit relative_valuation`. Subtask
`relative_valuation:<quarter>` scores the placebo, market-beta,
four-characteristic and RS models of one quarter on one common set of firms, at
4 (base), 10 (large) and 128 embedding dimensions, alone and with the four
characteristics; `relative_valuation:summary` averages the quarters (eq. 15),
in one window per period (`replication` and `update`).
`relative_valuation:text:<quarter>` scores the Cohere and OpenAI text embeddings
in the cross section of each period (2022Q4 and 2025Q4) only, with the RS
models on the same split (Figure 7): OpenAI reduced to K
dimensions by truncation and Cohere by UMAP, as in Appendix D.2 of the paper.
Tables are saved in `_data/benchmarks/relative_valuation/<table>/<quarter>.parquet`
(`text_2022Q4.parquet` and `text_2025Q4.parquet` for Figure 7) and `summary/`,
and `uv run doit figures` draws Figures 5, 6 and 7, and their update, in
`_output/figures/`. The [2022 handoff](design/relative_valuation_2022_handoff.md)
describes the inputs, outputs and limits.

### Managed portfolio benchmark (Figures 12 and 13)

`uv run doit managed_portfolio figures:figure12_managed_portfolio
figures:figure13_managed_portfolio_high_dim` hides the second largest position
of 1,067 held-out funds in 2022Q4 (and, for the update, in 2025Q4:
`managed_portfolio:2025Q4` and the `_update` figures) and scores how well each
model predicts it:
placebo, market beta, six characteristics, and the four PCA recommender systems
re-estimated on the training funds (RS-L-Min also at 4 to 128 dimensions for
Figure 13). It needs the preprocessed 2022Q4 tables and the placebo embeddings,
and takes about a minute. Results, with the paired standard error of every difference between two models,
are in `_data/benchmarks/managed_portfolio/`
and the figures in `_output/figures/figure12_managed_portfolio/` and
`_output/figures/figure13_managed_portfolio_high_dim/`. RS-L, Word2Vec and
PS-BERT are not replicated yet. The [layer 4 notes](design/04_models_and_benchmarks.md#managed-portfolio-benchmark)
describe the method, the choices where the paper is silent, and the comparison
with the paper.

### Data-comparison extension (S12 and S34)

`uv run doit data_comparison` compares the two Thomson Reuters sources, S12 fund
holdings and S34 13F holdings: the samples next to the paper's (Tables A and B),
their coverage over the full history, how far the same holdings can appear in
both, and the relative valuation benchmark with S12-only and S34-only
embeddings. The comparison and the sample counts use the four quarters of 2022,
the year of the paper's cross section (`QUARTERS` in
`src/holdings_pipeline/preprocess_s34.py`); the overlap audit covers the quarters
of the fund-to-manager mapping, 2021Q1-2023Q4, and the coverage figure the full
history. It is not part of the default `uv run doit`, which leaves S34 out;
`uv run doit data_comparison` runs it. Tables and figures are in
`_output/data_comparison/`; `src/data_comparison/__init__.py` describes every
part and the four validation tests, which skip without the WRDS outputs.

### Paper figures and their style

`uv run doit figures` draws every replicated figure of the paper (3, 4, 5, 6,
7, 9, 10, 11, 12 and 13), one subtask per figure, each in its own folder
`_output/figures/<name>/` (the names are in `PAPER_FIGURES` in
`src/settings.py`) as `<name>.png`, `<name>.pdf` and `<name>.csv`, the plotted
values. Each `plot_figure<N>.py` script in `src/plots/`
keeps its own data and the paper's values (`PAPER`), read from the coordinates
of the bars and lines in the PDF of the paper, and draws them next to ours: a
dark mark on each bar, or a dashed line of the model's colour.

The look is shared: every script draws with `src/plots/style.py`.

- `new_figure(kind)` makes the figure (`"bars"`, `"wide_bars"`, `"lines"` or
  `"panels"`) after `apply_style()`, which sets the shared matplotlib
  `rcParams` (`RC_PARAMS`: fonts, inks, grid, spines, DPI).
- The colours are the paper's: `BAR_COLORS` (blue for Placebo, Beta and Chars,
  red for base, green for large) and `LINE_COLORS`, the colours of each line
  figure in the paper, so a model can change colour between figures as it does
  there.
- `draw_bars` draws the grouped bars (single bars and base/large pairs, ±1.96 SE
  whiskers, the paper's marks), `our_line` and `paper_line` the lines,
  `bar_legend`, `line_legend`, `titles` and `figure_titles` the legends and
  titles, `missing_note` names the models left out, and `save_figure` writes the
  three files.

Change a colour, size or font there, not in a figure script.

### Full historical run in the background

The whole pipeline (`uv run doit`, every default task) over a long sample
takes hours, so run it in the background. Set the sample first in
`FIXED_SETTINGS` in `src/settings.py` (`START_DATE` and `END_DATE`), for
example `datetime(2005, 1, 1)` to `datetime(2022, 12, 31)` for the paper's
sample. Then, from the project folder:

```bash
PYTHONUNBUFFERED=1 nohup caffeinate -ims uv run doit --continue > ~/doit_p16_$(date +%Y%m%d_%H%M).log 2>&1 &
echo $!
```

- `nohup` keeps the run going if the terminal closes, and `caffeinate -ims`
  keeps the Mac awake (macOS only). It works on AC power only and does not stop
  sleep when the lid closes, so keep the Mac plugged in with the lid open.
- `--continue` keeps running the tasks that do not depend on a failed one,
  instead of stopping at the first failure.
- `PYTHONUNBUFFERED=1` writes the output to the log as it comes, not in blocks.
- Do not switch branches or edit the code while it runs: doit reads the files
  on disk at each task.

Follow the run:

```bash
tail -f ~/doit_p16_*.log                   # the output as it comes (Ctrl-C stops following, not the run)
pgrep -fl "doit --continue"                # is it still running?
grep -E "^\.  " ~/doit_p16_*.log | tail -1  # the last task started
grep -nE "Traceback|TaskFailed|TaskError" ~/doit_p16_*.log  # failures
pkill -f "doit --continue"                 # stop the run
```

In the log, a line starting with `.  ` is a task that ran, and a line starting
with `-- ` is a task that was up to date. The run is over when the last task,
`run_pytest`, prints its summary.

For reference, a first run from scratch of 2005Q1–2022Q4 (72 quarters, nothing
cached) took about 2 h 45 min on a laptop (December 2026). The times are
approximate, read from the times the outputs were written, in the order doit
ran the tasks:

| Step (doit tasks) | Time | Per quarter |
|---|---|---|
| S12 pull from WRDS, one file per year, and CRSP (`s12_year`, `crsp`) | 22 min | — |
| S12 cleaning and validation (`s12_quarter`, `s12`) | 4.5 min | 4 s |
| JKP pull and cleaning (`jkp`) | 3 min | — |
| Preprocessing (`preprocess`) | 2 min | 1.5 s |
| RS embeddings, four models (`rs_embeddings`) | 8 min | 7 s |
| Placebo embeddings (`placebo_embeddings`) | 30 s | < 1 s |
| RS-L embeddings, K = 4, 6 and 10 (`rs_l_embeddings`) | 1 h 33 min | 75 s, more in the later quarters |
| Relative valuation, with the text embeddings of 2022Q4 (`relative_valuation`, `text_embeddings`, `text_embeddings_k`) | 17 min | 14 s |
| Monthly firm data and return comovement (`firm_monthly`, `return_comovement`) | 7 min | 5 s |
| Managed portfolio, 2022Q4 (`managed_portfolio`) | 3 min | — |
| Figures and tables (`figures`, `tables`) | 15 s | — |
| Notebooks, LaTeX and the ChartBook site (`run_notebooks`, `compile_latex_docs`, `build_chartbook_site`) | 1.5 min | — |
| Tests (`run_pytest`) | 2.5 min | — |

The RS-L embeddings take more than half of the run. The WRDS pull depends on
the connection and on the load on WRDS. A later run only does the tasks whose
inputs changed, so it is much shorter.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.
Dependencies are defined in `pyproject.toml` and locked in `uv.lock`.

```bash
uv sync --locked      # install the locked environment
uv add <package>      # add a dependency
uv run doit list      # list the pipeline tasks
```

Compiling LaTeX reports in `reports/` requires TeX Live (or another LaTeX
distribution) on your path.

## Tests and formatting

```bash
uv run pytest
uv run ruff check . --fix
uv run ruff format .
```

CI (`.github/workflows/python_tests.yml`) runs `pytest`, `ruff check` and
`ruff format --check` on every push and pull request.

## Directory structure

- `src/holdings_pipeline/`: data pulls, cleaning, and holdings integration.
- `src/embeddings/`: the RS, placebo and text embeddings, and Table 2.
- `src/benchmarks/`: the benchmarks; `relative_valuation/` holds the relative
  valuation benchmark.
- `src/plots/`: every figure of the paper, one `plot_figure<N>.py` script per
  figure (3 to 13), and `style.py`, the style they share (see
  [Paper figures and their style](#paper-figures-and-their-style)).
- `src/notebooks/`: the ChartBook notebooks, as jupytext sources
  (`NN_name.ipynb.py`), built into `_output/notebooks/`; how to write one is in
  [src/notebooks/README.md](src/notebooks/README.md).
- `src/notebooks/01_example_notebook_interactive.ipynb.py`: the template's
  example ChartBook notebook, kept as a starting point. It uses synthetic data.
- `design/`: design notes and handoff documents.
- `data_manual/`: hand-curated inputs that cannot be recreated; tracked in Git.
- `reports/`: the project report, `report.tex`, with one file per section in
  `reports/sections/`, its LaTeX headers and bibliography.
  `uv run doit compile_latex_docs` builds the report after every figure and
  table it includes.
- `assets/`: figures made by hand rather than by code (e.g. `star_network_n_nodes`,
  an [Ipe](https://ipe.otfried.org/) drawing and its PDF). Unlike `_output/`,
  they cannot be regenerated, so they are tracked in Git.
- `_data/` and `_output/`: generated by the pipeline, ignored by Git, and safe
  to delete. Their locations can be changed in `.env`; `src/settings.py` loads
  all configuration through `config`.
- `.env`: private, per-collaborator settings (WRDS username, paths). Never
  commit it; start from `.env.example`.

## Naming conventions

- **`pull_` vs `load_`**: functions that query an external source start with
  `pull_`; functions that read data already cached in `_data/` start with
  `load_` (e.g. `load_raw_table` in `src/holdings_pipeline/pull_s12.py`).

## Building with ChartBook

`chartbook.toml` declares what the pipeline builds: the clean S12, JKP and
CRSP tables, the common sample (`_data/preprocessed/`), the embeddings, the S12
validation summaries, the benchmark results, and the figures and tables of the
paper for both periods (the update's with `_update` in the name). Build it with

```bash
uv run chartbook run          # runs `doit`, then checks that every declared output was written
uv run chartbook run --check  # checks the manifest, builds nothing
```

`chartbook run` runs `doit`, every default task (`default_tasks` in
`dodo.py`): the whole pipeline, the report, the ChartBook site and the tests,
like `uv run doit`. The named scripts of `chartbook.toml` run one part:

| Command | Runs |
|---|---|
| `uv run chartbook run paper` | `doit compile_latex_docs` (the report, with its macros, and the examples) |
| `uv run chartbook run docs` | `doit build_chartbook_site` |
| `uv run chartbook run test` | `doit run_pytest` |

Read a declared output from Python by its name, e.g.
`data.load("preprocessed_holdings")` (`from chartbook import data`); a glob of
one file per quarter reads as one table. Each figure task also writes
`<figure>.html`, the PNG in a page, because ChartBook shows charts as HTML
(`src/chart_html.py`).

The OpenAI and Cohere embeddings are marked `keep = true`: they come from paid
API calls, so every version stays in the ChartBook store once a snapshot is
made, and `uv run chartbook restore` puts them back after a clean or on a new
machine. `chartbook snapshot` (after committing) is what makes a build readable
by other pipelines; `chartbook run` does not do it.

## Documentation site (ChartBook)

The site is published at
<https://juan-de-haro.github.io/p16_gabaix_et_al_2026-site/>.

`uv run doit build_chartbook_site` (or `uv run chartbook run docs`) builds the
site into `docs/`. It first runs the tasks that write the outputs declared in
`chartbook.toml` (the site checks that they exist), skipping those that are up
to date. `uv run chartbook docs build -f` builds the site alone, from what is
already there. That folder is generated and ignored by Git, so never edit it:
every build replaces it.

### Publishing the site

GitHub Pages serves the site from a separate public repository,
[juan-de-haro/p16_gabaix_et_al_2026-site](https://github.com/juan-de-haro/p16_gabaix_et_al_2026-site),
which holds only the built site, never code or data. Every team member has
write access to it (accept the invitation GitHub emailed you first). To update
the published site, build it and publish it:

```bash
uv run doit build_chartbook_site
uv run python src/publish_site.py
```

`src/publish_site.py` replaces the site repository's contents with `docs/`,
commits, and pushes; Pages updates a minute or two later. Do not turn on
GitHub Pages in this repository, and do not edit the site repository by hand.

### Where the content comes from

The content comes from these sources:

| To change | Edit |
|---|---|
| Title, description, contributors | `[project]` in `chartbook.toml` |
| Home page | `README.md` (shown in full) |
| Project notes (goals, data, methodology) | Markdown pages in `docs_src/site/`. A new page must also be listed in a `toctree` (`index_toc.md` or `project_overview.md`). |
| Dataframes, charts, notebooks | An entry in `chartbook.toml`, plus a page in `docs_src/dataframes/` or `docs_src/charts/` |

To add a dataframe or chart, declare it in `chartbook.toml` and write its page:

```toml
[dataframes.my_table]
name = "My table"
description = "One-line summary"
path = "./_data/my_table/*.parquet"  # a file, or a glob of one file per quarter
docs_path = "./docs_src/dataframes/my_table.md"

[charts.my_chart]
name = "My chart"
description = "One-line summary"
dataframe = "my_table"               # key of the dataframe it plots
path = "./_output/my_chart.html"     # charts must be HTML: task_figures writes
                                     # <name>.html around each figure's PNG
docs_path = "./docs_src/charts/my_chart.md"
```

To add a notebook, follow [src/notebooks/README.md](src/notebooks/README.md).
Declared files are written by the pipeline (`doit`), not by ChartBook.

Check the manifest with `uv run chartbook run --check`, then rebuild the site.
It warns about recommended fields that are missing (`sources`, `tags`, ...);
the full field list is in `.claude/skills/chartbook/manifest_files.md`.
