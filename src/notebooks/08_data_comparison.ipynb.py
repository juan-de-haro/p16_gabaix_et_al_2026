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
# # 08. The data-comparison extension: S12 and S34 in place of FactSet
#
# Gabaix, Koijen, Richmond and Yogo estimate their embeddings on **FactSet**
# holdings: fund by fund for mutual funds, ETFs and other funds, and from 13F
# filings for hedge funds. We have **Thomson Reuters** instead, in two sources:
#
# - **S12**, the holdings of mutual funds, fund by fund;
# - **S34**, the holdings of every 13F institution (banks, insurers, pension
#   funds and hedge funds as well as fund managers), filer by filer.
#
# The extension asks how far these two sources stand in for the paper's data, in
# three parts: how their samples differ from the paper's, how far they could
# overlap if they were stacked, and whether fund-level holdings give better
# embeddings than 13F holdings, as the paper's footnote 10 reports.
#
# This notebook reads the outputs that `uv run doit data_comparison` writes to
# `OUTPUT_DIR/data_comparison/`, and computes nothing new: every number below
# comes from those files, or from the history tables committed to `design/`.
# The sample counts and the relative valuation comparison use the four quarters
# of 2022, the year of the paper's cross section; the overlap audit covers
# 2021Q1–2023Q4, and the coverage history the full history. Without the
# extension's outputs, the sections that read them are skipped.

# %%
"""Show the outputs of the S12/S34 data-comparison extension."""

import warnings

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

from data_comparison import coverage_history, overlap_audit, source_comparison
from settings import PAPER_CROSS_SECTION_QUARTER

# Plotly checks the version of kaleido (static images), which we do not use.
warnings.filterwarnings("ignore", category=UserWarning, module="kaleido")
# Interactive in Jupyter and in the exported HTML (with plotly.js inline).
pio.renderers.default = "plotly_mimetype+notebook"

OUT = source_comparison.OUT_DIR
OUTPUTS = (
    "sample_rules.parquet",
    "sample_counts.parquet",
    "overlap_audit.parquet",
    "source_comparison.parquet",
    "source_comparison_summary.parquet",
)
RUN = all((OUT / name).exists() for name in OUTPUTS)
SKIPPED = "*Skipped: the extension has not been run here (see above).*"
if not RUN:
    display(
        Markdown(
            "**The extension has not been run here**: run `uv run doit "
            "data_comparison`. The sections that read its outputs are skipped; the "
            "coverage history, from the tables committed to `design/`, is shown."
        )
    )


def shown_quarter(quarters):
    """The paper's cross-section quarter, or the last quarter if it is missing."""
    paper = str(pd.Period(PAPER_CROSS_SECTION_QUARTER, freq="Q"))
    return paper if paper in set(quarters) else max(quarters)


# %% [markdown]
# ## 1. The samples
#
# ### The data rules (Table A)
#
# Each data rule that the paper discloses, next to what we do with S12 and with
# S34. The status columns say whether we follow the rule as written, adapt it,
# or cannot apply it.

# %%
if RUN:
    rules = pd.read_parquet(OUT / "sample_rules.parquet")
    display(rules.set_index(["section", "rule"]))
else:
    display(Markdown(SKIPPED))

# %% [markdown]
# ### What each step leaves (Table B)
#
# The holdings, investors and firms left after each cleaning and preprocessing
# step. Only S12 has the five-day window: it keeps a fund's report only if it is
# dated within five days of the quarter end, so that holdings line up with
# quarter-end prices, while 13F reports are already dated at calendar quarter
# ends. Blank cells are steps that do not apply to a source.

# %%
if RUN:
    counts = pd.read_parquet(OUT / "sample_counts.parquet")
    QUARTER = shown_quarter(counts["quarter"])
    table_b = (
        counts[counts["quarter"].eq(QUARTER)]
        .drop(columns="quarter")
        .set_index(["section", "step"])
    )
    display(Markdown(f"**{QUARTER}**"))
    display(table_b.style.format("{:,.0f}", na_rep=""))
else:
    display(Markdown(SKIPPED))

# %% [markdown]
# After the last step, the two sources keep nearly the same firms, but S12
# keeps many more investors, because it counts funds rather than filers. The
# final sample in each quarter:

# %%
if RUN:
    last = counts["step"].eq(counts["step"].iloc[-1])
    final = counts[last].set_index("quarter")[
        ["s12_investors", "s34_investors", "s12_firms", "s34_firms"]
    ]
    display(final.style.format("{:,.0f}"))
else:
    display(Markdown(SKIPPED))

# %% [markdown]
# ### Coverage over the full history
#
# The pipeline builds S12 and S34 only for the sample quarters, so the full
# history comes from the history tables committed to `design/`. Dashed lines
# mark the two changes that come from Thomson Reuters, not from our code, and the
# shaded band marks the update after the paper's sample period, which the
# comparison leaves out. S12 also has unusually few funds in 2010Q3, a quarter inside the
# comparison. The caption is the one the pipeline writes for the report.
#
# The two match rates have different denominators. For S12, they are the
# positions whose CUSIP the SQL pull has already found in the CRSP names table;
# for S34, all reported positions. A position whose CUSIP is not in CRSP is
# unmatched in S34 but never enters S12, so the S12 level is mechanically higher,
# and only each source's changes over time are comparable.

# %%
histories = {s: coverage_history.load_history(s) for s in coverage_history.SOURCES}
titles = {
    "investors": "Number of investors",
    "firms": "Number of firms",
    "match": "Quarterly match rate (%)",
}
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[titles[m] for m in coverage_history.MEASURES],
    vertical_spacing=0.07,
)
for source, history in histories.items():
    dates = pd.PeriodIndex(history["quarter"], freq="Q").to_timestamp(how="end")
    spec = coverage_history.SOURCES[source]
    for row, measure in enumerate(coverage_history.MEASURES, start=1):
        name = spec["match_label"] if measure == "match" else spec["label"]
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=history[measure],
                name=name,
                legendgroup=f"{source}-{measure == 'match'}",
                line={"color": "#1f77b4" if source == "s12" else "#ff7f0e"},
            ),
            row=row,
            col=1,
        )
update = coverage_history.UPDATE
if update:
    fig.add_vrect(
        x0=pd.Period(update[0], freq="Q").start_time,
        x1=pd.Period(update[-1], freq="Q").end_time,
        fillcolor="grey",
        opacity=0.18,
        line_width=0,
    )
for quarter in sorted({q for _, q in coverage_history.KNOWN_BREAKS}):
    fig.add_vline(
        x=pd.Period(quarter, freq="Q").start_time,
        line_dash="dash",
        line_color="grey",
        line_width=1,
    )
fig.update_layout(height=800, legend={"orientation": "h", "y": -0.08})
fig.show()

display(Markdown(coverage_history.caption()))

# %% [markdown]
# ## 2. The overlap of S12 and S34
#
# If S12 and S34 were stacked, a fund's holdings could appear twice: once as the
# fund's own holdings in S12, and once inside its manager's 13F holdings in S34.
# The audit links each S12 fund to the 13F manager that files for it, with
# Thomson Reuters' fund-to-manager mapping (S12TYPE5), and compares the two
# sources' holdings in the manager–firm groups that both hold.

# %%
if RUN:
    stats = pd.read_parquet(OUT / "overlap_audit.parquet")
    audit_quarter = shown_quarter(stats["quarter"])
    shown = overlap_audit.display_table(stats[stats["quarter"].eq(audit_quarter)])
    shown = shown.set_index(["section", "statistic"])
    display(Markdown(f"**{audit_quarter}**"))
    display(shown)
    display(Markdown(f"*{overlap_audit.NOTE}*"))
else:
    display(Markdown(SKIPPED))

# %% [markdown]
# ## 3. Fund-level versus 13F holdings in the relative valuation benchmark
#
# We estimate the RS embeddings on S12 alone and on S34 alone, and run the
# relative valuation benchmark on both, with the same firms, target, train–test
# split and placebo. A validation test checks, in every compared quarter, that
# the S12 scores equal those of the team's relative valuation benchmark, as they
# do when every S12 firm is also in S34.
#
# The first table averages over the four quarters of 2022, and the second shows
# each quarter. The notes under them say what the two standard
# errors mean.

# %%
if RUN:
    results = pd.read_parquet(OUT / "source_comparison.parquet")
    summary = pd.read_parquet(OUT / "source_comparison_summary.parquet")
    findings = source_comparison.findings(summary).replace(r"\%", "%")
    display(Markdown(findings))
    display(Markdown(source_comparison.to_markdown(summary, results)))
else:
    display(Markdown(SKIPPED))

# %% [markdown]
# The same differences, S12 − S34 quarter by quarter, one panel per K. A point
# above zero means that S12 scores higher; dashed lines mark the two Thomson
# Reuters changes. Hover for the paired bootstrap SE of each quarter.

# %%
if RUN:
    rs = results[results["model"].isin(source_comparison.RS_VARIANTS)].copy()
    rs["variant"] = rs["model"].map(source_comparison.LABELS)
    rs["date"] = pd.PeriodIndex(rs["quarter"], freq="Q").start_time
    fig = px.line(
        rs.sort_values("quarter"),
        x="date",
        y="difference",
        color="variant",
        facet_col="n_dimensions",
        markers=True,
        hover_data={"quarter": True, "difference_se": ":.3f", "date": False},
        labels={"difference": "S12 − S34", "date": "", "n_dimensions": "K"},
    )
    for quarter in sorted({q for _, q in coverage_history.KNOWN_BREAKS}):
        fig.add_vline(
            x=pd.Period(quarter, freq="Q").start_time,
            line_dash="dash",
            line_color="grey",
            line_width=1,
        )
    fig.add_hline(y=0, line_color="grey", line_width=1)
    fig.update_layout(height=420)
    fig.show()
else:
    display(Markdown(SKIPPED))

# %% [markdown]
# Besides granularity, the two sources differ in coverage and in how Thomson
# Reuters builds them, so the gap measures the effect of the source as a whole,
# not of granularity alone.
#
# ## 4. How the extension is checked
#
# Four validation tests run on the real data and skip in continuous
# integration, which has no access to WRDS:
#
# - `tests/test_validation_sample_counts.py`: in Table B, the counts never rise
#   from one step to the next, and the cleaning and preprocessing layers agree.
# - `tests/test_validation_coverage_history.py`: every quarter is there, no
#   quarter moves more than its limits outside the two documented changes, and
#   the committed history tables match the pipeline in the sample quarters.
# - `tests/test_validation_overlap.py`: the mapping snapshot of the paper's cross
#   section matches an independent pull, each fund has one manager per snapshot,
#   the audit shares lie between 0 and 1, and the audit covers every quarter it
#   should.
# - `tests/test_validation_source_comparison.py`: every quarter, model and K was
#   compared, the standard errors are finite and positive, and the S12 scores
#   match the team's relative valuation at every K.
