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
# Unit tests check our code against inputs we built. The checks here check the
# **data** against something we know independently: an identity it must
# satisfy, the number of rows each filter should remove, a second source, or
# its known behaviour through time. Each check runs as a test with a
# tolerance **fixed before we look at the result**. A *stop* check fails the
# build (a wrong number); a *flag* check warns, for something a person has to
# interpret (a coverage break with a known cause).
#
# S34 (Thomson Reuters 13F holdings, WRDS `tr_13f.s34type1` and `s34type3`) is
# the second holdings source, used in the data-comparison extension. Clean
# tables and the filter log are in `_data/clean/s34/`; the history,
# 2002Q1-2025Q4, is in `design/s34_history/`. The exhibits below are the
# extension's (PR #39). The filter counts and the overlap read its outputs
# (`uv run doit data_comparison`, also part of the default run); the coverage
# figure reads the committed history tables, so it needs no WRDS data. Without
# the extension's outputs, the sections that read them say so and are skipped.
#
# ## The checks
#
# One row per check. `status`: `exists` (runs today), `partial`, `open PR`,
# or `todo`. A tolerance marked *fix first* must be written into the test
# before the check is run on the real data.

# %%
"""Show the S34 data checks: filter counts, coverage and the overlap with S12."""

import io

import pandas as pd
from IPython.display import Image, Markdown, display

from data_comparison import coverage_history, overlap_audit, sample_comparison
from settings import PAPER_CROSS_SECTION_QUARTER

pd.set_option("display.max_colwidth", None)

OUT = sample_comparison.OUT_DIR
COUNTS = OUT / "sample_counts.parquet"
AUDIT = OUT / "overlap_audit.parquet"
QUARTER = str(pd.Period(PAPER_CROSS_SECTION_QUARTER, freq="Q"))


def shown_quarter(quarters):
    """The paper's cross-section quarter, or the last quarter if it is missing."""
    return QUARTER if QUARTER in set(quarters) else max(quarters)


def skipped(path):
    """Say that a section is skipped because the extension has not been run."""
    display(
        Markdown(
            f"*Skipped: `{path.name}` is not there. Run `uv run doit "
            "data_comparison`, which needs the S34 data from WRDS.*"
        )
    )


# %%
# fmt: off
CHECKS = [
    ('filter counts', "Each main step keeps at least a minimum share of the previous step's rows", 'what each step does', 'match 0.90, common stock 0.50, price 0.99, aggregation 0.95', 'tests/test_validation_s34.py', 'exists'),
    ('filter counts', 'Row counts never increase; every quarter logs the same steps', 'construction', 'exact', 'tests/test_validation_s34.py', 'exists'),
    ('filter counts', 'Counts never rise within a section; the cleaning and preprocessing layers agree', 'construction', 'exact', 'tests/test_validation_sample_counts.py', 'exists'),
    ('identity', "Managers' combined ownership of a firm <= 100% of CRSP shares outstanding", 'CRSP shares outstanding', 'flag; each exception listed', 'tests/test_validation_s34.py', 'todo'),
    ('reconciliation', 'S12 vs S34 on the managers both cover (S12TYPE5 mapping)', 'the other Thomson source', 'shares between 0 and 1; every quarter of the mapping window', 'tests/test_validation_overlap.py', 'exists'),
    ('coverage', 'Firms, managers and match rate per quarter, 2002Q1-2025Q4; known Thomson breaks 2011Q1 and 2017Q4', "WRDS's notes on the Thomson feed", 'flag: firms 10%, match rate 3 points a quarter', 'tests/test_validation_coverage_history.py', 'exists'),
]
# fmt: on

COLUMNS = ["kind", "check", "independent answer", "tolerance", "test", "status"]
checks = pd.DataFrame(CHECKS, columns=COLUMNS)
checks

# %% [markdown]
# ## 1. Filter counts
#
# S34 positions, managers and firms after each cleaning and preprocessing step,
# in the paper's cross-section quarter (Table B of the extension,
# `sample_counts`). The rows of the JKP firm universe count firms only.
# `tests/test_validation_s34.py` checks the minimum share that each cleaning step
# keeps, with two known exceptions (2017Q4 and 2018Q1, CUSIPs that Thomson
# records before the security receives them), and
# `tests/test_validation_sample_counts.py` checks that no count rises within a
# section and that the cleaning and preprocessing layers agree.

# %%
findings = {}
if COUNTS.exists():
    counts = pd.read_parquet(COUNTS)
    q = shown_quarter(counts["quarter"])
    columns = ["s34_holdings", "s34_investors", "s34_firms"]
    s34 = (
        counts[counts["quarter"].eq(q)]
        .set_index(["section", "step"])[columns]
        .dropna(how="all")
    )
    display(Markdown(f"**S34, {q}**"))
    display(s34.style.format("{:,.0f}", na_rep=""))
    rises = any(
        (block.diff() > 0).any().any()
        for _, block in s34.groupby(level="section", sort=False)
    )
    cleaning = s34.loc["Cleaning", "s34_holdings"]
    filters = s34.loc["Sample filters", "s34_holdings"]
    final = s34.iloc[-1]
    verdict = (
        "No count rises within a section: each step only removes rows."
        if not rises
        else "**A count rises within a section, which no filter should do.**"
    )
    findings["counts"] = verdict
    display(
        Markdown(
            f"*In {q}, our cleaning keeps {cleaning.iloc[-1] / cleaning.iloc[0]:.1%} "
            f"of the {cleaning.iloc[0]:,.0f} reported S34 positions, and the paper's "
            f"sample filters keep {filters.iloc[-1] / filters.iloc[0]:.1%} of the "
            "positions in the JKP firm universe. The final sample has "
            f"{final['s34_holdings']:,.0f} positions of {final['s34_investors']:,.0f} "
            f"managers in {final['s34_firms']:,.0f} firms. {verdict} The S12 sample "
            "goes through the same steps, so the two sources are compared on equal "
            "terms.*"
        )
    )
else:
    skipped(COUNTS)

# %% [markdown]
# ## 2. Coverage through time
#
# Managers, firms and the quarterly match rate of S12 and S34 over the full
# history, from the history tables committed to `design/`. Dashed lines mark the
# two changes that come from Thomson Reuters; the shaded band is the update after
# the paper's sample period. `tests/test_validation_coverage_history.py` checks
# that every quarter is there, that no other quarter moves more than the limits,
# and that the two documented changes still do.

# %%
histories = {s: coverage_history.load_history(s) for s in coverage_history.SOURCES}
png = io.BytesIO()
coverage_history.figure(histories).savefig(
    png, format="png", dpi=110, bbox_inches="tight"
)
display(Image(png.getvalue()))
spans = {
    s: f"{h['quarter'].iloc[0]}-{h['quarter'].iloc[-1]}" for s, h in histories.items()
}
others = coverage_history.unexplained_breaks(histories)
changes = sorted({q for _, q in coverage_history.KNOWN_BREAKS})
compared = coverage_history.COMPARED
after = min(compared) > changes[-1]
findings["coverage"] = (
    f"Outside {changes[0]} and {changes[-1]}, coverage moves within the limits"
    if not others
    else "Quarters other than the two documented changes move past the limits: "
    + ", ".join(f"{s.upper()} {q}" for s, q in others)
)
display(
    Markdown(
        f"*{coverage_history.caption()} The history runs {spans['s12']} for S12 and "
        f"{spans['s34']} for S34. {findings['coverage']}. Averages over quarters on "
        "both sides of a change would mix data of different quality; the comparison "
        f"of S12 and S34 uses {compared[0]}-{compared[-1]}, "
        + ("after both changes." if after else "which is not entirely after them.")
        + "*"
    )
)
coverage_history.breaks_table(histories).set_index(["source", "quarter", "measure"])

# %% [markdown]
# ## 3. Reconciliation with S12
#
# Thomson Reuters' fund-to-manager mapping (S12TYPE5) links each S12 fund to the
# 13F manager that files for it. The audit compares the two sources' holdings in
# the manager-firm groups that both hold (`overlap_audit`), in every sample
# quarter of the mapping window; the table shows the paper's cross-section
# quarter. `tests/test_validation_overlap.py` checks the mapping snapshot against
# an independent pull, one manager per fund, shares between 0 and 1, and that
# every quarter is there.

# %%
if AUDIT.exists():
    stats = pd.read_parquet(AUDIT)
    qa = shown_quarter(stats["quarter"])
    one = stats[stats["quarter"].eq(qa)]
    display(Markdown(f"**{qa}**"))
    display(overlap_audit.display_table(one).set_index(["section", "statistic"]))
    share = one.set_index("key")["share"]
    smaller = stats[stats["key"].eq("smaller_value_of_s12")]["share"]
    quarters = sorted(stats["quarter"].unique())
    over = f"the {len(quarters)} quarters {quarters[0]}-{quarters[-1]}"
    spread = (
        f"the same in {over}"
        if f"{smaller.min():.0%}" == f"{smaller.max():.0%}"
        else f"{smaller.min():.0%} to {smaller.max():.0%} over {over}"
    )
    findings["overlap"] = (
        f"in {qa}, summing the smaller of the two values over the groups both "
        f"hold gives {share['smaller_value_of_s12']:.0%} of S12's value"
    )
    display(
        Markdown(
            f"*In {qa}, {share['s12_funds_in_snapshot']:.0%} of the clean S12 funds "
            f"are in the mapping, and {findings['overlap'].split(', ', 1)[1]} "
            f"({spread}). This is a mechanical "
            "statistic, not an estimate of duplication, but it means that stacking "
            "S12 and S34 without removing the overlap would count much of the same "
            "holdings twice. The extension therefore compares the two sources side "
            f"by side instead of combining them. {overlap_audit.NOTE}*"
        )
    )
else:
    skipped(AUDIT)

# %% [markdown]
# ## Findings
#
# What each check found, from the sections above, and what it means for
# comparing the S12 and S34 embeddings.

# %%
lines = []
if "counts" in findings:
    lines.append(
        f"**Filter counts.** {findings['counts']} S34 is built as S12 is, so the "
        "comparison is on equal terms."
    )
lines.append(
    f"**Coverage.** {findings['coverage']}. The match rates of the two sources "
    "have different denominators, so only their changes over time are comparable."
)
if "overlap" in findings:
    lines.append(
        f"**Overlap with S12.** {findings['overlap'][0].upper()}"
        f"{findings['overlap'][1:]}: the sources are compared, not stacked."
    )
lines.append(
    "**Not checked yet.** The ownership identity (managers' combined ownership of "
    "a firm at most 100% of CRSP shares outstanding)."
)
display(Markdown("\n".join(f"- {line}" for line in lines)))
