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
# # 05. Data validation: JKP (firm characteristics)
#
# > **Placeholder.** This notebook lists the checks we will run on JKP and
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
# JKP (Jensen, Kelly and Pedersen, on WRDS as
# `contrib_global_factor.global_factor`) gives the firm characteristics: market
# and book equity for the valuation target of the relative valuation benchmark,
# the characteristics of Figures 4, 6 and 10, and the firm universe filters of
# Appendix D. Raw files: `_data/raw/jkp/` (`pull_jkp.py`); clean table, one row
# per PERMCO and quarter: `_data/clean/jkp/` (`clean_jkp.py`). Market and book
# equity are in millions of USD.
#
# ## The checks
#
# One row per check. `status`: `exists` (runs today), `partial`, `open PR`,
# or `todo`. A tolerance marked *fix first* must be written into the test
# before the check is run on the real data.

# %%
"""Outline planned coverage and reconciliation checks for JKP firm characteristics."""

import pandas as pd

pd.set_option("display.max_colwidth", None)

# %%
# fmt: off
CHECKS = [
    ('plausibility', 'One row per firm (PERMCO) and quarter; the log has only the aggregation step', 'construction of clean_jkp.py', 'exact', 'tests/test_validation_jkp.py', 'exists'),
    ('plausibility', 'Market equity > 0; book equity finite where present; units in millions of USD', 'JKP documentation', 'exact', 'tests/test_validation_jkp.py', 'todo'),
    ('reconciliation', 'JKP market equity vs our CRSP quarter-end market cap, same PERMCO and quarter', 'CRSP (firm_monthly)', 'share of firms within 1% >= ... (fix first)', 'tests/test_validation_jkp.py', 'todo'),
    ('filter counts', 'Firms kept by each universe filter of preprocess.py (steps 1a-1d)', "the paper's Appendix D rules", 'fix first', 'tests/test_validation_jkp.py', 'todo'),
    ('coverage', 'Firms per quarter, next to the CRSP common-stock count', 'CRSP (notebook 04)', 'flag a quarterly change > ...% (fix first)', 'tests/test_validation_jkp.py', 'todo'),
]
# fmt: on

COLUMNS = ["kind", "check", "independent answer", "tolerance", "test", "status"]
checks = pd.DataFrame(CHECKS, columns=COLUMNS)
checks

# %% [markdown]
# ## 1. Plausibility
#
# TODO: report the existing checks of `tests/test_validation_jkp.py` and the
# sign and unit checks on the real data.
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## 2. Reconciliation with CRSP
#
# **Figure (TODO).** JKP market equity against our CRSP market cap, one point
# per firm (log scale), with the share of firms within 1%.
#
# Limitation: JKP builds market equity from CRSP, so this catches errors in our
# merge, dates and units, not in CRSP. Book equity has no second source in the
# pipeline yet.
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## 3. Filter counts
#
# **Table (TODO).** Firms after each universe filter (micro and nano caps, book
# equity, missing characteristics), for the cross-section quarter and on average.
# PR #9 has a first version for S34 (its Panel B).
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## 4. Coverage through time
#
# **Figure (TODO).** Firms per quarter in JKP and in CRSP, 2002-2025.
#
# *Caption (write once the check has run): what the check found, with the
# numbers, and what it means for trusting our results.*

# %% [markdown]
# ## Findings
#
# TODO: one paragraph per check: what it found, and whether it changes how
# much we trust the valuation target and the characteristics benchmarks.
