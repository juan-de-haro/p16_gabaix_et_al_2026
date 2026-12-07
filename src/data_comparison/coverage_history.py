"""Extension, part 1: the coverage of S12 and S34 over the full history.

This figure is the evidence for the Thomson Reuters data issues in Table A
(sample_comparison.py), and it also serves as the data validation figure for
coverage over time.

Draws the quarterly coverage of the clean S12 and S34 data from the two history
tables committed to the repository:

    design/s12_history/quarterly_coverage.csv   2002Q1-2025Q4 (s12_history.py)
    design/s34_history/quarterly_coverage.csv   2005Q1-2025Q4 (s34_history.py)

The pipeline rebuilds these tables only for the sample quarters, so the full
history comes from the committed copies; their READMEs say how to rebuild them.
The figure has three panels: investors (S12 funds, S34 13F managers), firms,
and the match rate, the percent of positions linked to a CRSP security. The two
match rates have different denominators: for S12, the candidate positions that
the SQL pull preselects (CUSIP in the CRSP names table); for S34, all reported
positions. Only their changes over time are comparable, not their levels.
Dashed lines mark the two changes that come from Thomson Reuters, not from our
code (KNOWN_BREAKS):

- 2011Q1: TR regenerated its data after a 2011 migration, and S12 loses firms.
- 2017Q4: TR records some holdings under a CUSIP the security only received
  later, so the match rate and the number of firms fall in both sources. S12
  also adds many funds, mostly holding non-US securities: from 2017Q4,
  Thomson/Refinitiv builds S12 from its strategic collection feed, which covers
  mutual funds outside North America, instead of the legacy SP feed (WRDS 2023).

A shaded band marks the update: the sample quarters after the paper's sample
period (PAPER_SAMPLE_QUARTERS), which the S12/S34 comparison leaves out.

S12 also has unusually few funds in 2010Q3 (1,974, against about 5,300 to 5,500
in the quarters around it), inside the paper's window and so inside the
comparison. Until 2010Q2, most fund reports
reached S12 only in later file vintages; from 2011Q1, almost all arrive in the
quarter's own vintage. The later vintages add few 2010Q3 reports, consistent
with the data quality issues that WRDS (2020) reports in the legacy SP feed
around 2011. The investor counts are not checked against the limits, so this
quarter is not a break in the sense of KNOWN_BREAKS.

Sources: WRDS, "Ownership Data on WRDS", June 2020, slides 12-13; WRDS,
"Thomson/Refinitiv Data Feed Change from Legacy SP to Strategic Collection in
S12 Mutual Fund Holdings", January 2023.

The caption ends with where our sample (START_DATE to END_DATE in settings.py)
lies relative to these changes, with its match rates read from the tables.

Outside these quarters, the number of firms changes by less than FIRM_LIMIT and
the match rate by less than MATCH_LIMIT from one quarter to the next in both
sources (tests/test_validation_coverage_history.py). S12 fund counts alternate
between quarters: the five-day window keeps a fund only in the quarters whose
report falls within five days of the quarter end, and more reports fall at the
end of June and December.

Outputs, in OUTPUT_DIR/data_comparison/:
    coverage_history.png, coverage_history.pdf   the figure
    coverage_caption.tex                         its caption, for the report
    coverage_breaks.md, coverage_breaks.tex      the caption and the values on
                                                 both sides of each documented
                                                 change

Usage (from the project root):

    uv run python src/data_comparison/coverage_history.py
"""

import sys
from pathlib import Path

# settings.py lives in src/, one level up from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from matplotlib.figure import Figure

from holdings_pipeline.preprocess_s34 import QUARTERS
from holdings_pipeline.pull_s34 import sample_quarters
from settings import PAPER_SAMPLE_QUARTERS, config

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(config("OUTPUT_DIR")) / "data_comparison"
OUTPUT_FILES = (
    "coverage_history.png",
    "coverage_history.pdf",
    "coverage_caption.tex",
    "coverage_breaks.md",
    "coverage_breaks.tex",
)
# For each source: its history table and the columns for the three panels.
SOURCES = {
    "s12": {
        "label": "S12 (funds)",
        "match_label": "S12 (candidates, CUSIP in CRSP)",
        "path": ROOT / "design" / "s12_history" / "quarterly_coverage.csv",
        "investors": "funds",
        "match": "candidate_match_pct",
    },
    "s34": {
        "label": "S34 (13F managers)",
        "match_label": "S34 (all reported positions)",
        "path": ROOT / "design" / "s34_history" / "quarterly_coverage.csv",
        "investors": "managers",
        "match": "cusip_match_pct",
    },
}
# The quarters where a series may move more than the limits, and why.
KNOWN_BREAKS = {
    ("s12", "2011Q1"): "TR regenerated its data after a 2011 migration",
    ("s12", "2017Q4"): "holdings under later CUSIPs; the new feed adds funds",
    ("s34", "2017Q4"): "holdings under later CUSIPs",
}
FIRM_LIMIT = 0.10  # largest change in the number of firms, as a share
MATCH_LIMIT = 3.0  # largest change in the match rate, in percentage points
MEASURES = ("investors", "firms", "match")
# The S12 quarter with unusually few funds (see the docstring); not a break.
FUND_DIP = "2010Q3"
# The quarters of the S12/S34 comparison (preprocess_s34.py).
COMPARED = QUARTERS
# The update, shaded: the sample quarters after the paper's sample period.
UPDATE = tuple(
    q
    for q in sample_quarters()
    if pd.Period(q, freq="Q") > pd.Period(PAPER_SAMPLE_QUARTERS[1], freq="Q")
)


def load_history(source, path=None):
    """One history table, with the three measures under common names."""
    spec = SOURCES[source]
    table = pd.read_csv(path or spec["path"])
    return pd.DataFrame(
        {
            "quarter": table["quarter"],
            "investors": table[spec["investors"]],
            "firms": table["firms"],
            "match": table[spec["match"]],
        }
    )


def quarter_changes(history):
    """Change from the previous quarter: firms as a share, match in points."""
    return pd.DataFrame(
        {
            "quarter": history["quarter"],
            "firms": history["firms"].pct_change(),
            "match": history["match"].diff(),
        }
    ).iloc[1:]


def breaks(source, history):
    """Quarters where the firms or the match rate move more than the limits."""
    changes = quarter_changes(history)
    large = (changes["firms"].abs() > FIRM_LIMIT) | (
        changes["match"].abs() > MATCH_LIMIT
    )
    return [q for q in changes.loc[large, "quarter"]]


def unexplained_breaks(histories):
    """(source, quarter) pairs that move more than the limits but are not known."""
    return [
        (source, q)
        for source, history in histories.items()
        for q in breaks(source, history)
        if (source, q) not in KNOWN_BREAKS
    ]


def breaks_table(histories):
    """The values just before and at each documented change."""
    rows = []
    for (source, quarter), reason in KNOWN_BREAKS.items():
        history = histories[source].set_index("quarter")
        before = str(pd.Period(quarter, freq="Q") - 1)
        for measure in MEASURES:
            rows.append(
                {
                    "source": source,
                    "quarter": quarter,
                    "reason": reason,
                    "measure": measure,
                    "before": history.loc[before, measure],
                    "after": history.loc[quarter, measure],
                }
            )
    return pd.DataFrame(rows)


def _value(measure, x):
    return f"{x:.2f}" if measure == "match" else f"{x:,.0f}"


LABELS = {"investors": "Investors", "firms": "Firms", "match": "Matched (%)"}


def update_sentence(histories, update=UPDATE):
    """Where the update (the shaded band) lies relative to the documented
    changes, from the data; empty when the sample has no update."""
    if not update:
        return ""
    years = sorted({q[:4] for q in update})
    span = years[0] if len(years) == 1 else f"{years[0]}-{years[-1]}"
    band = f"The update after the paper's sample period ({span}, shaded)"
    last = max(q for _, q in KNOWN_BREAKS)
    if min(update) <= last:
        return f"{band} is not entirely after these changes."
    before = str(pd.Period(last, freq="Q") - 1)
    rates = {s: h.set_index("quarter")["match"] for s, h in histories.items()}
    now = {s: r.reindex(list(update)).mean() for s, r in rates.items()}
    then = {s: r.get(before) for s, r in rates.items()}
    if any(pd.isna(x) for x in [*now.values(), *then.values()]):
        return f"{band} lies after both changes."
    now_text = " and ".join(f"{now[s]:.1f}% in {s.upper()}" for s in SOURCES)
    then_text = " and ".join(f"{then[s]:.1f}%" for s in SOURCES)
    return (
        f"{band} lies after both changes. Its mean match rate is {now_text}, "
        f"against {then_text} in {before}, before the {last} drop."
    )


def caption(histories):
    """What the figure shows and what it means for the results."""
    return (
        "Coverage of the clean S12 and S34 data by quarter, based on the history "
        "tables in design/. The two match rates have different denominators. S12 "
        "uses the preselected candidate positions, those whose CUSIP the SQL pull "
        "finds in the CRSP names table; S34 uses all reported positions with "
        "positive shares. A position whose CUSIP is not in CRSP counts as unmatched "
        "in S34 but never enters S12, so the S12 level is mechanically higher. The "
        "levels are therefore not comparable across sources: each match rate is "
        "comparable only with itself over time. Except in 2011Q1 and 2017Q4, the "
        f"number of firms changes by less than {FIRM_LIMIT:.0%} and the match rate "
        f"by less than {MATCH_LIMIT:.0f} percentage points from one quarter to the "
        "next in both sources. The two exceptions both come from Thomson Reuters. "
        "In 2011Q1, after TR regenerated its data, S12 has fewer firms. In 2017Q4, "
        "holdings recorded under CUSIPs that the securities only received later "
        "lower the match rate and the number of firms in both sources, while S12 "
        "adds many funds: from 2017Q4, Thomson/Refinitiv builds S12 from its "
        "strategic collection feed, which includes mutual funds outside North "
        "America (WRDS 2023). Averages over quarters on both sides of these dates "
        "therefore mix data of different quality. The dip in S12 funds in "
        f"{FUND_DIP} lies {'inside' if FUND_DIP in COMPARED else 'outside'} the "
        "compared quarters; WRDS (2020) reports data quality issues in the legacy "
        "SP feed around 2011. " + update_sentence(histories)
    )


def breaks_markdown(table, histories):
    """The caption, then the documented changes as a Markdown table."""
    lines = [
        caption(histories),
        "",
        "| Source | Quarter | Measure | Quarter before | Quarter of the change |",
        "|---|---|---|---:|---:|",
    ]
    for r in table.itertuples(index=False):
        lines.append(
            f"| {r.source.upper()} | {r.quarter} | {LABELS[r.measure]} | "
            f"{_value(r.measure, r.before)} | {_value(r.measure, r.after)} |"
        )
    return "\n".join(lines) + "\n"


def breaks_latex(table):
    """The documented changes as a LaTeX tabular (booktabs)."""
    lines = [
        r"\begin{tabular}{lllrr}",
        r"\toprule",
        r"Source & Quarter & Measure & Quarter before & Quarter of the change \\",
        r"\midrule",
    ]
    for r in table.itertuples(index=False):
        label = LABELS[r.measure].replace("%", r"\%")
        lines.append(
            f"{r.source.upper()} & {r.quarter} & {label} & "
            f"{_value(r.measure, r.before)} & {_value(r.measure, r.after)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def figure(histories):
    """Quarterly coverage of investors, firms and matched positions."""
    fig = Figure(figsize=(8, 7.5))
    axes = fig.subplots(3, 1, sharex=True)

    titles = {
        "investors": "Number of investors",
        "firms": "Number of firms",
        "match": "Quarterly match rate (%)",
    }

    for source, history in histories.items():
        dates = pd.PeriodIndex(history["quarter"], freq="Q").to_timestamp(how="end")

        for ax, measure in zip(axes, MEASURES):
            label_key = "match_label" if measure == "match" else "label"
            ax.plot(
                dates,
                history[measure],
                label=SOURCES[source][label_key],
            )

    for ax, measure in zip(axes, MEASURES):
        ax.set_title(titles[measure], fontsize=11)
        ax.grid(False)
        if UPDATE:
            ax.axvspan(
                pd.Period(UPDATE[0], freq="Q").start_time,
                pd.Period(UPDATE[-1], freq="Q").end_time,
                color="0.55",
                alpha=0.18,
                linewidth=0,
                label=f"Update ({UPDATE[0]}-{UPDATE[-1]})" if ax is axes[0] else None,
            )

        for quarter in sorted({q for _, q in KNOWN_BREAKS}):
            ax.axvline(
                pd.Period(quarter, freq="Q").start_time,
                color="grey",
                linestyle="--",
                linewidth=0.8,
            )

    for quarter in sorted({q for _, q in KNOWN_BREAKS}):
        axes[0].annotate(
            quarter,
            (pd.Period(quarter, freq="Q").start_time, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, -12),
            textcoords="offset points",
            fontsize="small",
            color="grey",
        )

    axes[0].legend(loc="upper left", fontsize="small")
    axes[-1].legend(
        loc="lower left", fontsize="small", title="Denominator", title_fontsize="small"
    )
    axes[-1].set_xlabel("Quarter")

    fig.tight_layout()
    return fig


def main(paths=None, out_dir=OUT_DIR):
    """Draw the figure and write the table of documented changes."""
    paths = paths or {}
    histories = {s: load_history(s, paths.get(s)) for s in SOURCES}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = figure(histories)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"coverage_history.{ext}", dpi=150)
    table = breaks_table(histories)
    outputs = {
        "coverage_caption.tex": caption(histories).replace("%", r"\%") + "\n",
        "coverage_breaks.md": breaks_markdown(table, histories),
        "coverage_breaks.tex": breaks_latex(table),
    }
    for name, text in outputs.items():
        (out_dir / name).write_text(text, encoding="utf-8")
    print(breaks_markdown(table, histories))


if __name__ == "__main__":
    main()
