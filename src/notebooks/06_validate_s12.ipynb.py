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
# S12 mutual fund holdings are an input to the holdings-based embeddings.
# Each observation in the clean holdings table represents a fund's position
# in a firm at quarter end. This notebook displays the definitions of the
# checks. The underlying holdings stay in the local data directory.
#
# Run `uv run pytest tests/test_validation_s12.py` to check saved quarters
# in the configured sample. Pytest reads the clean files and recomputes
# the checks. For the WRDS comparisons, it uses the raw extraction and the
# independent WRDS counts. Without a clean S12 quarter the tests skip.
#
# ## The checks
#
# Each row has the check's pytest ID and its fixed acceptance rule.
# `exists` identifies an implemented test. See the pytest output to find
# which checks ran or skipped for a given quarter.

# %%
"""Document the S12 holdings checks, their tested quarters and ownership warnings."""

import pandas as pd

pd.set_option("display.max_colwidth", None)

# %%
# fmt: off
CHECKS = [
    ("nonempty", "The fund–firm holdings table contains at least one row."),
    ("unique_fund_firm", "Each (quarter, investor_id, permco) key occurs once."),
    ("unique_fund_security", "Each (quarter, investor_id, permno) key occurs once in security-level holdings."),
    ("positive_finite_values", "Shares, holding value, market equity, portfolio weight and ownership share are finite and strictly positive."),
    ("portfolio_weights_sum_to_one", "Each fund’s portfolio weights sum to one, with absolute deviation < 1e-10."),
    ("aggregation_preserves_value", "Total security-level and firm-level holding values agree within relative tolerance 1e-12 and absolute tolerance 1e-8."),
    ("investor_coverage", "The holdings and investors tables contain exactly the same investor IDs."),
    ("firm_coverage", "The holdings and firm names tables contain exactly the same PERMCOs."),
    ("filter_rows_nonincreasing", "The observation count never increases between successive steps in the filter log."),
    ("quarter_keys_are_quarter_end_dates", "The quarter keys in all four clean tables and the filter log are quarter-end dates."),
    ("reports_within_five_days_of_quarter_end", "The report date is 0 to MAX_REPORT_AGE_DAYS (5) days before quarter end, inclusive."),
    ("vintage_not_before_report", "The database vintage date (FDATE) is on or after the report date (RDATE)."),
    ("firm_ownership_at_most_one", "Flags above 1 + 1e-6 must exactly match the known (quarter, PERMCO) exceptions."),
    ("annual_rows_match_wrds_count", "Raw rows for the full year match the corresponding independent WRDS count exactly."),
    ("quarter_rows_match_wrds_count", "Raw rows for the quarter match the corresponding independent WRDS count exactly."),
]
# fmt: on

checks = pd.DataFrame(CHECKS, columns=["check", "acceptance rule"]).assign(
    status="exists"
)
checks

# %% [markdown]
# ## 1. The 15 checks of every quarter
#
# `design/s12_history/validation_by_quarter.csv` summarises the build's
# quarterly `validation.json` records for 2002Q1–2025Q4. A build warning
# for total ownership above 100% can coexist with a passing pytest check.
# The test requires the flagged firms in each tested quarter to match the
# committed list in `design/s12_history/exceptions.csv`. Both a newly
# flagged firm and a previously listed firm that drops below the threshold
# need investigation.
#
# The full-sample pytest results are in
# `design/s12_history/pytest_validation/quarterly_results.csv`. Each row
# gives a quarter's coverage and the outcome of each of the 15 tests.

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
# All 1,440 pytest cases passed on the archived files for 2002Q1–2025Q4.
# The current project sample starts in 2005Q1. Its 84 quarters account for
# 1,260 checks and 16 of the 25 unresolved company–quarter flags below.
# Across 17 quarters, the 25 flagged company–quarter pairs matched the
# existing list. No quarter gained or lost a flagged firm. The other
# 79 quarters had no ownership flags. The company-level comparison is in
# `design/s12_history/pytest_validation/ownership_reconciliation.csv`.
# These firms remain flagged for economic review.
#
# The 2022Q4 pilot had 1,933,575 selected raw positions, exactly the
# independent WRDS count for the quarter.
# After cleaning there were 1,735,866 fund–firm positions. Five firms
# exceeded the ownership threshold, all already listed. Matching the list
# does not establish that their reported ownership is economically correct.
#
# In a scratch copy, adding one duplicate fund–firm row failed the key,
# portfolio-weight and dollar-value checks. The original files were unchanged.
# The duplicate-row experiment applies to 2022Q4. The historical coverage
# figure, per-step minimum retention rates and comparison with the paper
# remain open.
