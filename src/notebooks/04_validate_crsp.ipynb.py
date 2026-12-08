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
# # 04. Data validation: CRSP (monthly stock file and names)
#
# > **Placeholder.** This notebook lists the checks we will run on CRSP and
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
# CRSP gives the prices, shares outstanding and split factors that value
# every holding, the historical CUSIPs that match S12 and S34 positions to
# securities, and the monthly firm returns of the return comovement benchmark.
# Raw files: `_data/raw/crsp/msf_v2/<year>.parquet` and `_data/raw/crsp/names/`
# (`pull_crsp.py`); firm-month table: `_data/clean/crsp/firm_monthly.parquet`
# (`clean_firm_monthly.py`).
#
# ## The checks
#
# One row per check. `status`: `exists` (runs today), `partial`, `open PR`,
# or `todo`. A tolerance marked *fix first* must be written into the test
# before the check is run on the real data.

# %%
"""Outline planned checks for CRSP monthly stock data and security names."""

import pandas as pd

pd.set_option("display.max_colwidth", None)

# %%
# fmt: off
CHECKS = [
    ('plausibility', 'One row per security-month and per firm-month; firm returns finite and >= -1', "CRSP's definitions", 'exact', 'clean_firm_monthly.check() (in the build)', 'exists (build check)'),
    ('plausibility', 'Share of common-stock security-months with a missing or non-positive market cap (price x shares)', "CRSP's definitions", 'fix first', 'tests/test_validation_crsp.py', 'todo'),
    ('identity', "Firm (PERMCO) market cap = sum of its share classes' (PERMNO) market caps", 'accounting identity', '1e-9 relative', 'tests/test_validation_crsp.py', 'todo'),
    ('filter counts', 'Security-months kept by the common-stock filter (EQTY/COM/NS shares of CORP/ACOR issuers on NYSE, NYSE American or Nasdaq)', 'expected share of common stocks in CRSP', 'fix first', 'tests/test_validation_crsp.py', 'todo'),
    ('reconciliation', "Value-weighted monthly return of our firm universe vs CRSP's value-weighted index (crsp.msi vwretd)", 'CRSP index, built outside our code', 'correlation >= ... (fix first)', 'tests/test_validation_crsp.py', 'todo'),
    ('reconciliation', "Total market cap of our universe vs CRSP's total market value (crsp.msi totval)", 'CRSP index', 'ratio within ... (fix first)', 'tests/test_validation_crsp.py', 'todo'),
    ('coverage', 'Firms per month, 2002-2025: no break without a known cause', 'known history of the US listed universe', 'flag a monthly change > ...% (fix first)', 'tests/test_validation_crsp.py', 'todo'),
]
# fmt: on

COLUMNS = ["kind", "check", "independent answer", "tolerance", "test", "status"]
checks = pd.DataFrame(CHECKS, columns=COLUMNS)
checks

# %% [markdown]
# ## 1. Plausibility
#
# TODO: load `firm_monthly` and report, on the real data, the checks of
# `clean_firm_monthly.check()` (duplicates, returns not finite or below -1) and
# the share of security-months whose market cap is missing.
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## 2. Identities and filter counts
#
# **Table (TODO).** Security-months and firms in the raw monthly file and
# after the common-stock filter, per year, next to the share we expected to keep;
# and the PERMCO = sum of PERMNO identity.
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## 3. Reconciliation with CRSP's index
#
# **Figure (TODO).** Our value-weighted monthly return against `vwretd`, with
# the difference below. The two universes differ (the index includes every
# security on NYSE, AMEX and NASDAQ, we keep common stocks), so the test is on
# the correlation and the size of the gap, not on equality.
#
# The index is pulled by its own task into `_data/validation/crsp/`, not
# `_output/`. (`_data/benchmarks/` holds the paper's benchmarks.)
#
# Limitation: the index and our table both come from CRSP, so this catches errors
# in our filters, merges and weights, not errors in CRSP itself.
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## 4. Coverage through time
#
# **Figure (TODO).** Firms and total market cap per month, 2002-2025, with the
# paper's window shaded.
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## Findings
#
# TODO: one paragraph per check: what it found, and whether it changes how
# much we trust the firm returns and the valuations of the holdings.
