# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 06. Data validation: S12 (mutual fund holdings)
#
# > **Placeholder.** This notebook lists the checks we will run on S12 and
# > leaves a slot for each table and figure. The cells that load the data and
# > run the checks are still TODO.
#
# Unit tests check our code against inputs we built. The checks here check the
# **data** against something we know independently: an identity it must
# satisfy, the number of rows each filter should remove, a second source, or
# its known behaviour through time. Each check runs as a test with a
# tolerance **fixed before we look at the result**. A *stop* check fails the
# build (a wrong number); a *flag* check warns, for something a person has to
# interpret (a coverage break with a known cause).
#
# S12 (Thomson Reuters mutual fund holdings, WRDS `tfn.s12`) is the main input
# of every embedding: one row per fund, firm and quarter in
# `_data/clean/s12/<quarter>/holdings_s12.parquet`. Each quarter's cleaning
# already runs 15 checks (`_output/s12/<quarter>/validation.json`). The full
# history, 2002Q1-2025Q4, is summarised in `design/s12_history/`.
#
# ## The checks
#
# One row per check. `status`: `exists` (runs today), `partial`, `open PR`,
# or `todo`. A tolerance marked *fix first* must be written into the test
# before the check is run on the real data.

# %%
"""Outline planned checks for S12 mutual fund holdings and quarterly coverage."""

import pandas as pd

pd.set_option("display.max_colwidth", None)

# %%
# fmt: off
CHECKS = [
    ('identity', 'Portfolio weights of each fund sum to one; aggregation to PERMCO preserves value', 'identity', 'as in validation.json', 's12 checks portfolio_weights_sum_to_one, aggregation_preserves_value', 'exists (build check)'),
    ('identity', "Funds' combined ownership of a firm <= 100% of CRSP shares outstanding", 'CRSP shares outstanding', 'flag; each exception listed', 's12 check firm_ownership_at_most_one; audit_s12_ownership.py', 'exists (build check)'),
    ('reconciliation', 'Selected rows = an independent WRDS count, per year and per quarter', 'WRDS count query', 'exact', 's12 checks annual_rows_match_wrds_count, quarter_rows_match_wrds_count', 'exists (build check)'),
    ('reconciliation', "Funds, firms and positions in the cross-section quarter vs the paper's sample", 'the paper', 'fix first', 'tests/test_validation_s12.py', 'todo'),
    ('filter counts', 'Rows never increase across the filter log; share kept by each step', 'what each step does', 'min share per step (fix first)', 's12 check filter_rows_nonincreasing; tests/test_validation_s12.py', 'partial'),
    ('coverage', 'Funds, firms and positions per quarter, 2002Q1-2025Q4: no break without a known cause', 'known history of the S12 feed', 'flag a quarterly change > ...% (fix first)', 'tests/test_validation_s12.py', 'todo'),
    ('pipeline', 'Run the 15 validation.json checks as pytest tests too, so they fail `chartbook run test`', '-', '-', 'tests/test_validation_s12.py', 'todo'),
]
# fmt: on

COLUMNS = ["kind", "check", "independent answer", "tolerance", "test", "status"]
checks = pd.DataFrame(CHECKS, columns=COLUMNS)
checks

# %% [markdown]
# ## 1. The 15 checks of every quarter
#
# **Table (TODO).** Pass, warning or fail of each check in each quarter, from
# `design/s12_history/validation_by_quarter.csv`, and the companies flagged by
# the ownership check (`design/s12_history/exceptions.csv`).
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## 2. Filter counts
#
# **Table (TODO).** Funds, firms and positions after each filter of
# `clean_s12.py` and of `preprocess.py`, for the cross-section quarter and over
# the full history. This is the table of `sec:data-validation` in the report
# (`tab:filter-counts`).
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## 3. Reconciliation with the paper and with WRDS
#
# **Table (TODO).** Our cross-section sample next to the paper's, and the WRDS
# counts next to ours.
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## 4. Coverage through time
#
# **Figure (TODO).** Funds, firms and positions per quarter, 2002Q1-2025Q4, from
# `design/s12_history/quarterly_coverage.csv`, with the paper's window shaded.
# This is `fig:s12-coverage` in the report.
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## Findings
#
# TODO: one paragraph per check: what it found, and whether it changes how
# much we trust the S12 embeddings.
