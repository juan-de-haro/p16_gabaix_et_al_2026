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
# # 06. Data validation: S12 mutual fund holdings
#
# How much of the holdings data reaches the clean S12 sample? Do funds'
# positions reconcile with the extraction and with CRSP? The tables and figure
# use committed quarterly totals and can be rebuilt without WRDS access.
# The coverage counts describe clean fund–firm positions before model filters.

# %%
"""Show S12 coverage, archived validation outcomes and the five-day filter."""

import io

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image, Markdown, display
from matplotlib.ticker import StrMethodFormatter

from settings import (
    PAPER_CROSS_SECTION_QUARTER,
    REPLICATION_QUARTERS,
    UPDATE_QUARTERS,
    config,
)

HISTORY = config("BASE_DIR") / "design/s12_history"


def read_quarters(path, columns):
    """Read the requested aggregate columns and enforce a unique quarter key."""
    frame = pd.read_csv(HISTORY / path, usecols=["quarter", *columns])
    frame["quarter"] = pd.PeriodIndex(frame["quarter"], freq="Q")
    return frame.set_index("quarter", verify_integrity=True).sort_index()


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

# %% [markdown]
# ## Which checks passed?
#
# Each test runs once per quarter. The report window is a subset of the archive,
# so the two rows should not be added together. A firm counts once per flagged
# quarter, regardless of how many funds held it.

# %%
test_ids = [name for name, _ in CHECKS]
results = read_quarters(
    "pytest_validation/quarterly_results.csv",
    [
        "funds",
        "firms",
        "fund_firm_positions",
        "name_source",
        "observed_flags",
        "added_flags",
        "cleared_flags",
        *test_ids,
    ],
)
archive = results.loc[pd.period_range("2002Q1", "2025Q4", freq="Q")]
report = results.loc[
    pd.period_range(REPLICATION_QUARTERS[0], UPDATE_QUARTERS[1], freq="Q")
]


def summarize(label, frame):
    """Count the recorded outcomes for every expected quarter in a window."""
    outcomes = frame[test_ids]
    return {
        "Window": f"{label} ({frame.index[0]}–{frame.index[-1]})",
        "Quarters": len(frame),
        "Passed / expected": f"{outcomes.eq('PASS').sum().sum():,} / {outcomes.size:,}",
        "Quarters with flags": frame["observed_flags"].gt(0).sum(),
        "Flagged firm–quarters": frame["observed_flags"].sum(),
        "New flags": frame["added_flags"].sum(),
        "Cleared flags": frame["cleared_flags"].sum(),
    }


display(
    pd.DataFrame(
        [summarize("Archive", archive), summarize("Report", report)]
    ).set_index("Window")
)

# %% [markdown]
# **Interpreting a pass.** The ownership check sums holding value across funds
# for each company and divides by CRSP firm market equity. Any ratio above
# $1 + 10^{-6}$ must match the recorded exception list for that quarter. The
# zero new and cleared counts mean the list reconciled. The flagged values
# remain in the clean data and still require economic interpretation.
#
# **Brookfield illustrates what reaches training.** Its 2022Q4 ratio fell
# from 114.69% in the clean data to 100.62% among funds used in training.
# In a separate sensitivity check, excluding Brookfield and retraining
# RS-Binary changed the 12-quarter mean valuation R² from 19.56% to 19.71%
# (+0.15 percentage points). This finding applies to that firm and model.
# [Sensitivity analysis](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/pull/80#issuecomment-7474774837).
#
# ## Coverage by quarter
#
# Each panel has its own scale. Shading marks the paper's replication window.
# Quarters to the left belong only to the archive. Quarters to the right form the update.

# %%
fig, axes = plt.subplots(3, 1, figsize=(9, 6.6), sharex=True, layout="constrained")
dates = archive.index.to_timestamp()
for ax, (col, label) in zip(
    axes,
    [
        ("funds", "Funds"),
        ("firms", "Firms"),
        ("fund_firm_positions", "Fund–firm positions"),
    ],
    strict=True,
):
    ax.axvspan(
        pd.Period(REPLICATION_QUARTERS[0], freq="Q").start_time,
        pd.Period(REPLICATION_QUARTERS[1], freq="Q").end_time,
        color="#e5edf6",
        zorder=0,
    )
    ax.plot(dates, archive[col], color="#155b75", linewidth=1.6)
    ax.set_title(label, loc="left", fontsize=10)
    ax.set_ylim(bottom=0)
    ax.set_xlim(dates[0], dates[-1])
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].set_xlabel("Quarter")
fig.suptitle("Clean S12 coverage by quarter", fontsize=14)
plot = io.BytesIO()
fig.savefig(plot, format="png", dpi=120, bbox_inches="tight")
plt.close(fig)
display(
    Image(
        data=plot.getvalue(),
        alt="Clean S12 funds, firms and positions by quarter, with the replication years shaded.",
    )
)

# %%
display(
    Markdown(
        f"*The clean sample includes {archive.loc['2010Q3', 'funds']:,} funds in 2010Q3. "
        f"Fund coverage rises from {archive.loc['2017Q3', 'funds']:,} in 2017Q3 to "
        f"{archive.loc['2017Q4', 'funds']:,} in 2017Q4 when the provider changed its feed. "
        "This change in the reporting population affects comparisons across the break.*"
    )
)
source_spans = [
    f"{g.index[0]}–{g.index[-1]} used `{source}`"
    for source, g in archive.groupby("name_source", sort=False)
]
display(Markdown("**CRSP names used for matching.** " + ", ".join(source_spans) + "."))

# %% [markdown]
# ## The five-day rule and the WRDS count
#
# We use the latest report date in the quarter for each fund and the earliest
# available database vintage for that report. The five-day rule requires the
# report date to fall within five calendar days of quarter end, inclusive.
# The database vintage (FDATE) does not establish when the holdings became public.

# %%
quarter = pd.Period(PAPER_CROSS_SECTION_QUARTER, freq="Q")
measures = {"funds": "Funds", "firms": "Firms", "positions": "Fund–firm positions"}
flt = read_quarters(
    "five_day/quarterly_comparison.csv",
    [f"{key}_{side}" for key in measures for side in ("before", "after")],
).loc[quarter]
counts = pd.DataFrame(
    {
        name: [flt[f"{key}_before"], flt[f"{key}_after"]]
        for key, name in measures.items()
    },
    index=["Without five-day rule", "With five-day rule"],
)
counts.index.name = f"Clean sample, {quarter}"
display(counts.style.format("{:,.0f}"))
raw = read_quarters("quarterly_coverage.csv", ["selected_candidate_rows"]).loc[
    quarter, "selected_candidate_rows"
]
q = archive.loc[quarter]
display(
    Markdown(
        f"*The five-day rule removes {flt['funds_before'] - flt['funds_after']:,} funds "
        f"in {quarter}. The extract contains {raw:,} selected raw position rows. "
        f"The independent WRDS row-count check for the quarter returned **{q['quarter_rows_match_wrds_count']}**. "
        f"After matching, eligibility filters and aggregation, {q['fund_firm_positions']:,} "
        "fund–firm positions remain. The two counts describe different stages and units.*"
    )
)

# %% [markdown]
# **Comparison with the paper.** S12 covers mutual funds. The paper's FactSet
# universe also includes other investor types, so equal investor counts are
# not an acceptance criterion. The [extension notebook](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/blob/main/src/notebooks/08_data_comparison.ipynb.py)
# compares the paper's sample with S12 and S34 and shows the subsequent model filters.
#
# ## The 15 tests and how to repeat them

# %%
checks = pd.DataFrame(CHECKS, columns=["Test", "Acceptance rule"]).set_index("Test")
with pd.option_context("display.max_colwidth", None):
    display(checks)

# %% [markdown]
# Run `uv run pytest tests/test_validation_s12.py` with the saved quarterly
# files to repeat the tests for the configured sample. They skip without those
# files. This notebook displays archived outcomes and makes no WRDS queries.
# A separate 2022Q4 experiment duplicated one fund–firm row and triggered
# the uniqueness, portfolio-weight and dollar-value checks.
# [Run instructions and evidence](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/tree/main/design/s12_history/pytest_validation).
