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
# # 07. Data validation: S34 (13F institutional holdings)
#
# > **Placeholder.** This notebook lists the checks we will run on S34 and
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
# S34 (Thomson Reuters 13F holdings, WRDS `tr_13f.s34type1` and `s34type3`) is
# the second holdings
# source, used in the data-comparison extension. Clean tables and the filter log
# are in `_data/clean/s34/`; the history, 2005Q1-2025Q4, is in
# `design/s34_history/`. Two open PRs already build S34 exhibits: #9 (a
# filter-by-filter table and a coverage figure) and #39 (S12 vs S34 coverage
# and overlap). This notebook will show them once they are merged.
#
# ## The checks
#
# One row per check. `status`: `exists` (runs today), `partial`, `open PR`,
# or `todo`. A tolerance marked *fix first* must be written into the test
# before the check is run on the real data.

# %%
"""Outline planned checks for S34 institutional holdings and overlap with S12."""

import pandas as pd

pd.set_option("display.max_colwidth", None)

# %%
# fmt: off
CHECKS = [
    ('filter counts', "Each main step keeps at least a minimum share of the previous step's rows", 'what each step does', 'match 0.90, common stock 0.50, price 0.99, aggregation 0.95', 'tests/test_validation_s34.py', 'exists'),
    ('filter counts', 'Row counts never increase; every quarter logs the same steps', 'construction', 'exact', 'tests/test_validation_s34.py', 'exists'),
    ('identity', "Managers' combined ownership of a firm <= 100% of CRSP shares outstanding", 'CRSP shares outstanding', 'flag; each exception listed', 'tests/test_validation_s34.py', 'todo'),
    ('reconciliation', 'S12 vs S34 on the managers both cover (S12TYPE5 mapping)', 'the other Thomson source', '-', 'src/data_comparison/overlap_audit.py (PR #39)', 'open PR'),
    ('coverage', 'Firms, managers and positions per quarter, 2005Q1-2025Q4; known Thomson breaks 2011Q1 and 2017Q4', "WRDS's notes on the Thomson feed", 'flag', 'PR #9, PR #39', 'open PR'),
]
# fmt: on

COLUMNS = ["kind", "check", "independent answer", "tolerance", "test", "status"]
checks = pd.DataFrame(CHECKS, columns=COLUMNS)
checks

# %% [markdown]
# ## 1. Filter counts
#
# **Table (TODO).** Observations, managers and firms after each step, for the
# cross-section quarter and on average (PR #9, `filter_steps`), with the two
# known exceptions of `tests/test_validation_s34.py` (2017Q4 and 2018Q1, CUSIPs
# that Thomson records before the security receives them).
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## 2. Coverage through time
#
# **Figure (TODO).** Firms, managers and holdings per quarter, with the firm
# universe as a reference and the Thomson coverage gap shaded (PR #9,
# `coverage_over_time`).
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## 3. Reconciliation with S12
#
# **Table (TODO).** Share of S12 funds in the S12TYPE5 mapping, and the value
# both sources hold (PR #39, `overlap_audit`).
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## Findings
#
# TODO: one paragraph per check: what it found, and what it means for the
# comparison of the S12 and S34 embeddings.
