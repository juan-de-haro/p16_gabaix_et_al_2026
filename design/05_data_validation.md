# Data Validation

> **Status:** the structure is on `main` (#68): the site's Data Validation page and one placeholder notebook per dataset. The checks marked `todo` in each notebook are still to be written. The open PRs that fill the structure, and the order to merge them, are under [Integrating the open PRs](#integrating-the-open-prs).

Unit tests check our code against inputs we built. Data validation checks the **data** against something we know independently. The rubric (10 points) asks for:

- checks against an identity, the expected filter counts, a second source, or coverage through time;
- each check run as a test in the pipeline, with a tolerance fixed before we see the result;
- at least one table and one figure of our own showing what the checks found, each with a caption that says what the check found and what it means for trusting the results.

The method is in the course page on [data validation](https://finm-32800.github.io/Week5/data_validation.html).

## The structure

One notebook per dataset, each with the same sections. The site page lists them all.

| Dataset | Notebook | Real-data tests | What runs today |
|---|---|---|---|
| CRSP | `src/notebooks/04_validate_crsp.ipynb.py` | `tests/test_validation_crsp.py` (to add) | Unique keys and returns >= -1, in the build (`clean_firm_monthly.check`) |
| JKP | `src/notebooks/05_validate_jkp.ipynb.py` | `tests/test_validation_jkp.py` | One row per firm and quarter |
| S12 | `src/notebooks/06_validate_s12.ipynb.py` | `tests/test_validation_s12.py` (to add, #66) | 15 checks per quarter, in the build (`validation.json`) |
| S34 | `src/notebooks/07_validate_s34.ipynb.py` | `tests/test_validation_s34.py` | Minimum share of rows each filter keeps |

The site page, `docs_src/site/data_validation.md`, has one row per dataset and links each notebook. Every notebook is declared under `[notebooks]` in `chartbook.toml`.

### Sections of a notebook

1. **The checks:** a table with one row per check:
   - `kind`: plausibility, identity, filter counts, reconciliation or coverage;
   - `check`: what is compared;
   - `independent answer`: where the expected answer comes from;
   - `tolerance`;
   - `test`: the test or build check that runs it;
   - `status`: `exists`, `partial`, `open PR` or `todo`.
2. One section per kind of check, each with its table or figure and a caption.
3. **Findings:** one paragraph per check, saying what it found and whether it changes how much we trust the results.

A caption states what the check found, with the numbers, and what it means. If a number can change with the data, the caption computes the sentence from the data.

### Where each piece goes

| Piece | Where | Rule |
|---|---|---|
| A check on the real data | `tests/test_validation_<dataset>.py` | Skips when the data is not on disk (CI has no WRDS data): a module-level `pytestmark = pytest.mark.skipif(...)`, as in `tests/test_validation_s34.py` |
| A tolerance | A named constant at the top of the test, with a one-line reason | Written **before** the check is run on the data, and not changed after |
| A known exception | A `KNOWN_EXCEPTIONS` dict in the test, each with its reason | A second test fails once an exception no longer fails, so the list stays current |
| A check that stops the build | `clean_*.py`, raising an error | For a wrong number: a broken identity, a duplicate key |
| A check that only flags | The test, with `warnings.warn`, or a fixed list of exceptions | For what a person has to interpret: a coverage break with a known cause |
| Second-source data (an index, a count) | `_data/validation/<dataset>/`, pulled by its own doit task | Never committed. `_data/benchmarks/` is for the paper's benchmarks |
| A table or figure the report uses | Written by a pipeline script under `_output/`; the notebook reads it | Per `src/notebooks/README.md`, a notebook computes nothing the report needs |
| The report section | `reports/sections/data_validation.tex` | `tab:filter-counts` and `fig:s12-coverage` are placeholders |

### What a notebook may read

The notebooks run in `doit run_notebooks`, and so in `chartbook run`. If a notebook's inputs are listed in `NOTEBOOK_DEPS` in `dodo.py`, doit builds them first. The S34 tasks are kept out of the default run on purpose, so:

- **Coverage figures** read the committed history tables, `design/s12_history/quarterly_coverage.csv` and `design/s34_history/quarterly_coverage.csv`. They need no WRDS data.
- **A section that needs an output outside the default run** (S34, the data comparison) follows the README's pattern for optional inputs: a `NOTEBOOK_STATE` entry, and the section is skipped, with a message naming the task to run, when its files are missing.

## Integrating the open PRs

The order to merge them, as of 2026-12-07. After each merge, bring the next PR up to date with `main` and let CI pass before merging it.

| Order | PR | Fills | Before merging |
|---|---|---|---|
| 1 | #58 Relative valuation report section | The report skeleton (not data validation) | Nothing: up to date, CI passes, no conflict with any other PR |
| 2 | #39 Data-comparison extension | The S34 notebook's overlap with S12, and the coverage figure for S12 and S34. Adds `tests/test_validation_{coverage_history,overlap,sample_counts,source_comparison}.py` | Bring it up to date with `main` (11 commits behind). No conflicts |
| 3 | #9 S34 validation table and figure | The S34 notebook's filter-count table and coverage figure | It is 76 commits behind and predates the 2002–2025 sample: update it. It overlaps with #39, see below |
| 4 | #65 Data-comparison report section and notebook (draft, built on #39) | The extension's own notebook | After #39: point it at `main` and rename its notebook `04_data_comparison` to `08_data_comparison` (the file, the `chartbook.toml` key and path, the `NOTEBOOK_DEPS` key). Its `chartbook.toml` conflicts with #68's: keep both blocks, 04–07 then 08 |
| 5 | #55 Benchmark summaries and site audit | The site audit (#53), not data validation | It conflicts with `main`: it edits `src/01_example_notebook_interactive.ipynb.py`, now in `src/notebooks/`. It also commits three result files under `_data/benchmarks/`, which `.gitignore` excludes and the design rule forbids (no data files are committed): drop them and keep the write-up in `design/site_audit_2022/` |

**#9 and #39 overlap.** Both build an S34 filter-count table (`filter_steps` in #9, `sample_counts` in #39) and a coverage figure (`coverage_over_time` in #9, S34 only; `coverage_history` in #39, S12 and S34 2002–2025 with the two Thomson Reuters breaks marked). Before #9 merges, decide which of each the S34 notebook shows, and merge only what #39 does not already have. Where both report the same count (the S34 counts after each step in 2022Q4), the notebook asserts that they agree: that is a validation check in itself.

**#40** (Declare the pipeline's outputs in ChartBook, draft) gives every dataframe and chart its own page on the site. It conflicts with `main` in `chartbook.toml` and `dodo.py`. Once it is ready, it needs entries for what merged after it.

### Issues that fill the placeholders

| Issue | Notebook | What |
|---|---|---|
| #66 | 06 (S12) | Run the 15 build checks as pytest tests, with the ownership exceptions as a fixed list from `design/s12_history/exceptions.csv` |
| #67 | 07 (S34) | Fill the notebook with the table and figure of #9 and #39, once they are merged |
| none yet | 04 (CRSP) | Pull CRSP's value-weighted index (`crsp.msi`) into `_data/validation/crsp/` and compare our value-weighted return with it |
| none yet | 05 (JKP) | Compare JKP market equity with our CRSP market cap, firm by firm |

### Where each PR's outputs go in the structure

| Output | From | Goes in |
|---|---|---|
| `_output/s34_coverage/filter_steps.{tex,md}` | #9 | Notebook 07, §1 (filter counts) |
| `_output/s34_coverage/coverage_over_time.{png,pdf,md}` | #9 | Notebook 07, §2 (coverage), if it is chosen over #39's |
| `_output/data_comparison/coverage_history.{png,pdf}`, `coverage_breaks.md` | #39 | Notebook 07, §2; notebook 06 (S12 coverage); `fig:s12-coverage` in the report |
| `_output/data_comparison/sample_counts.{parquet,md,tex}` | #39 | Notebook 07, §1; `tab:filter-counts` in the report |
| Overlap audit outputs (`overlap_audit.py`) | #39 | Notebook 07, §3 (reconciliation with S12). Notebook 08 shows the full audit, so 07 can link to it |
| `design/s12_history/validation_by_quarter.csv`, `exceptions.csv` | `main` | Notebook 06, §1 (the 15 checks of every quarter) |
