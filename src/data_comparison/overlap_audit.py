"""Extension, part 2: coverage and potential overlap of S12 and S34, quarter by quarter.

Thomson Reuters' S12TYPE5 mapping links each S12 fund to the 13F manager that
files for it. If S12 and S34 are stacked, a fund's holdings can appear twice:
once as the fund's holdings in S12 and once inside its manager's 13F holdings in
S34. This module measures how far the two sources can overlap, in the compared
quarters (preprocess_s34.py) inside the S12TYPE5 mapping window (QUARTERS). The
mapping is downloaded only from the year before to the year after the paper's
cross section (2021Q1-2023Q4, pull_s12type5.py), and the comparison stops at the
end of the paper's window, 2022Q4, so the audit covers 2021Q1-2022Q4. It does not
cover the other compared quarters: a longer mapping window would add them. The
five groups:

- Mapping snapshot: funds and managers in S12TYPE5, and how many of the
  managers are in the clean S34 data.
- S12 funds: how many clean S12 funds, and how much of their value, link to a
  clean S34 manager.
- S34 managers: how many clean S34 managers, and how much of S34's value, file
  for a mapped fund.
- Manager-firm groups: the linked funds' holdings summed by manager and firm
  (PERMCO), compared with the manager's 13F holding of the same firm. Summing
  the smaller of the two values over these groups gives a mechanical
  comparable-value statistic. It is not an estimate or a bound of actual
  duplication, because the fund-to-manager mapping, the scope of 13F filings
  and the timing of the two sources have not been independently validated.
- Firms: how many firms both sources hold.

The statistics show potential overlap; they do not establish a duplication
rate. A manager's 13F holding can exceed its funds' holdings, because it also
manages accounts that are not mutual funds, and the mapping is a quarterly
snapshot. Ported from Shuxin Zhang's exploratory audit
(audit_s12_s34_overlap.py), rerun on the current clean S12 sample.

Inputs, for one quarter:
    DATA_DIR/clean/s12/<YYYYQn>/holdings_s12.parquet   (clean_s12.py)
    DATA_DIR/clean/s34/<YYYYQn>/holdings_s34.parquet   (clean_s34.py)
    DATA_DIR/raw/s12type5/<YYYYQn>.parquet             (pull_s12type5.py)
Outputs, in OUTPUT_DIR/data_comparison/:
    overlap_audit.parquet   one row per statistic: quarter, section, key,
                            label, unit, numerator, denominator, share
    overlap_audit.md        the same table for the documentation site
    overlap_audit.tex       the same table for the LaTeX report

Usage (from the project root):

    uv run python src/data_comparison/overlap_audit.py
"""

import sys
from pathlib import Path

# settings.py lives in src/, one level up from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from holdings_pipeline.preprocess_s34 import QUARTERS as COMPARED_QUARTERS
from holdings_pipeline.pull_s12type5 import load_s12type5, snapshot_quarters
from holdings_pipeline.pull_s12type5 import raw_file as mapping_file
from settings import PAPER_CROSS_SECTION_QUARTER, config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_DIR = OUTPUT_DIR / "data_comparison"
OUTPUT_FILES = ("overlap_audit.parquet", "overlap_audit.md", "overlap_audit.tex")
PAPER_QUARTER = str(pd.Period(PAPER_CROSS_SECTION_QUARTER, freq="Q"))
WINDOW = snapshot_quarters()
QUARTERS = tuple(q for q in COMPARED_QUARTERS if q in set(WINDOW))
HOLDING_COLUMNS = ["investor_id", "permco", "dollar_holding"]
# A manager-firm group counts as larger in S12 than in S34 only beyond 1%, to
# leave room for rounding and pricing differences (as in the exploratory audit).
EXCESS_TOLERANCE = 0.01
NOTE = (
    "The audit covers only the compared quarters inside the S12TYPE5 mapping window "
    f"({WINDOW[0]}-{WINDOW[-1]}), not every compared quarter. The smaller-value "
    "rows are a mechanical comparable-value statistic, not an estimate or a bound "
    "of actual duplication: the mapping, the 13F filing scope and the timing of "
    "the two sources have not been independently validated."
)


def input_files(quarter=PAPER_CROSS_SECTION_QUARTER, data_dir=DATA_DIR):
    """Paths of the three inputs for one quarter."""
    q = str(pd.Period(quarter, freq="Q"))
    clean = Path(data_dir) / "clean"
    return {
        "s12": clean / "s12" / q / "holdings_s12.parquet",
        "s34": clean / "s34" / q / "holdings_s34.parquet",
        "mapping": mapping_file(q, Path(data_dir) / "raw" / "s12type5"),
    }


def load_inputs(quarter=PAPER_CROSS_SECTION_QUARTER, data_dir=DATA_DIR):
    """Clean S12 and S34 holdings (investor x firm) and the mapping snapshot."""
    files = input_files(quarter, data_dir)
    return {
        "s12": pd.read_parquet(files["s12"], columns=HOLDING_COLUMNS),
        "s34": pd.read_parquet(files["s34"], columns=HOLDING_COLUMNS),
        "mapping": load_s12type5(quarter, data_dir),
    }


def check_inputs(s12, s34, mapping, quarter=PAPER_CROSS_SECTION_QUARTER):
    """Stop on inputs that would make the statistics wrong."""
    end = pd.Period(quarter, freq="Q").end_time.normalize()
    if not mapping["fdate"].eq(end).all():
        raise ValueError(f"The mapping must be the {end.date()} snapshot only")
    if mapping[["fundno", "mgrcocd"]].isna().any().any():
        raise ValueError("The mapping has missing fund or manager codes")
    if mapping["fundno"].duplicated().any():
        raise ValueError("A fund maps to more than one manager in the snapshot")
    for name, holdings in (("S12", s12), ("S34", s34)):
        if holdings.duplicated(["investor_id", "permco"]).any():
            raise ValueError(f"{name} has duplicate investor-firm positions")
        value = holdings["dollar_holding"]
        if not (np.isfinite(value) & (value > 0)).all():
            raise ValueError(f"{name} holdings must be finite and positive")


def link_funds(mapping, s34_managers):
    """The mapping in project ids, and whether each manager is in clean S34."""
    links = pd.DataFrame(
        {
            "investor_id": "s12_" + mapping["fundno"].astype("int64").astype(str),
            "s34_id": "s34_" + mapping["mgrcocd"].astype("int64").astype(str),
        }
    )
    links["manager_in_s34"] = links["s34_id"].isin(s34_managers)
    return links


def _row(section, key, label, unit, numerator, denominator=None):
    """One statistic; the share is numerator / denominator when there is one."""
    share = numerator / denominator if denominator else np.nan
    return {
        "section": section,
        "key": key,
        "label": label,
        "unit": unit,
        "numerator": float(numerator),
        "denominator": np.nan if denominator is None else float(denominator),
        "share": share,
    }


def manager_firm_groups(s12, s34, linked):
    """Linked S12 holdings summed by manager and firm, next to the S34 holding."""
    groups = (
        s12.merge(linked[["investor_id", "s34_id"]], on="investor_id")
        .groupby(["s34_id", "permco"], as_index=False)
        .agg(s12_value=("dollar_holding", "sum"), s12_funds=("investor_id", "nunique"))
    )
    s34_value = s34.rename(
        columns={"investor_id": "s34_id", "dollar_holding": "s34_value"}
    )[["s34_id", "permco", "s34_value"]]
    return groups.merge(s34_value, on=["s34_id", "permco"], how="left")


def overlap_statistics(s12, s34, mapping):
    """All statistics of the audit, one row each."""
    s12_funds, s34_managers = set(s12["investor_id"]), set(s34["investor_id"])
    links = link_funds(mapping, s34_managers)
    linked = links[links["manager_in_s34"]]
    s12_total, s34_total = s12["dollar_holding"].sum(), s34["dollar_holding"].sum()
    s34_by_manager = s34.groupby("investor_id")["dollar_holding"].sum()

    sec = "Mapping snapshot"
    rows = [
        _row(sec, "snapshot_funds", "Funds in the S12TYPE5 snapshot", "funds",
             len(links)),
        _row(sec, "snapshot_managers", "Managers in the snapshot", "managers",
             links["s34_id"].nunique()),
        _row(sec, "snapshot_managers_in_s34", "Snapshot managers found in clean S34",
             "managers", linked["s34_id"].nunique(), links["s34_id"].nunique()),
        _row(sec, "snapshot_funds_manager_in_s34",
             "Snapshot funds whose manager is in clean S34", "funds", len(linked),
             len(links)),
    ]  # fmt: skip

    sec = "S12 funds"
    in_snapshot = s12_funds & set(links["investor_id"])
    linked_funds = s12_funds & set(linked["investor_id"])
    linked_value = s12.loc[s12["investor_id"].isin(linked_funds), "dollar_holding"]
    rows += [
        _row(sec, "s12_funds_in_snapshot", "Clean S12 funds found in the snapshot",
             "funds", len(in_snapshot), len(s12_funds)),
        _row(sec, "s12_funds_linked", "Clean S12 funds linked to a clean S34 manager",
             "funds", len(linked_funds), len(s12_funds)),
        _row(sec, "s12_value_linked", "S12 value held by linked funds", "usd",
             linked_value.sum(), s12_total),
    ]  # fmt: skip

    sec = "S34 managers"
    filing_any = sorted(set(linked["s34_id"]))
    files_for_s12 = linked["investor_id"].isin(s12_funds)
    filing_s12 = sorted(set(linked.loc[files_for_s12, "s34_id"]))
    rows += [
        _row(sec, "s34_managers_linked",
             "Clean S34 managers that file for a snapshot fund", "managers",
             len(filing_any), len(s34_managers)),
        _row(sec, "s34_value_linked", "S34 value held by these managers", "usd",
             s34_by_manager.loc[filing_any].sum(), s34_total),
        _row(sec, "s34_managers_linked_to_s12",
             "Clean S34 managers that file for a clean S12 fund", "managers",
             len(filing_s12), len(s34_managers)),
        _row(sec, "s34_value_linked_to_s12", "S34 value held by these managers",
             "usd", s34_by_manager.loc[filing_s12].sum(), s34_total),
    ]  # fmt: skip

    sec = "Manager-firm groups"
    groups = manager_firm_groups(s12, s34, linked)
    common = groups.dropna(subset=["s34_value"])
    ratio = common["s12_value"] / common["s34_value"]
    smaller = np.minimum(common["s12_value"], common["s34_value"]).sum()
    above = int((ratio > 1 + EXCESS_TOLERANCE).sum())
    rows += [
        _row(sec, "groups_from_s12", "Manager-firm groups formed from linked S12 funds",
             "groups", len(groups)),
        _row(sec, "groups_common", "Groups the manager also holds in S34", "groups",
             len(common), len(groups)),
        _row(sec, "common_s12_value", "S12 value in these common groups", "usd",
             common["s12_value"].sum(), s12_total),
        _row(sec, "common_s34_value", "S34 value in these common groups", "usd",
             common["s34_value"].sum(), s34_total),
        _row(sec, "smaller_value_of_s12",
             "Smaller of S12 and S34 value in common groups (of S12 value)", "usd",
             smaller, s12_total),
        _row(sec, "smaller_value_of_s34",
             "Smaller of S12 and S34 value in common groups (of S34 value)", "usd",
             smaller, s34_total),
        _row(sec, "groups_s12_above_s34",
             "Common groups where S12 exceeds S34 by more than 1%", "groups", above,
             len(common)),
        _row(sec, "ratio_p25", "S12/S34 value ratio in common groups: 25th percentile",
             "ratio", ratio.quantile(0.25)),
        _row(sec, "ratio_median", "S12/S34 value ratio in common groups: median",
             "ratio", ratio.median()),
        _row(sec, "ratio_p75", "S12/S34 value ratio in common groups: 75th percentile",
             "ratio", ratio.quantile(0.75)),
    ]  # fmt: skip

    sec = "Firms"
    s12_firms, s34_firms = set(s12["permco"]), set(s34["permco"])
    both = len(s12_firms & s34_firms)
    rows += [
        _row(sec, "firms_both_of_s12", "Firms held in both sources (of S12 firms)",
             "firms", both, len(s12_firms)),
        _row(sec, "firms_both_of_s34", "Firms held in both sources (of S34 firms)",
             "firms", both, len(s34_firms)),
    ]  # fmt: skip
    return pd.DataFrame(rows)


def _format(unit, x):
    """Counts with separators, dollars in billions, ratios with two decimals."""
    if pd.isna(x):
        return ""
    if unit == "usd":
        return f"${x / 1e9:,.1f} bn"
    if unit == "ratio":
        return f"{x:.2f}"
    return f"{x:,.0f}"


def _share(s):
    """A share as a percentage, without rounding a partial share to 0% or 100%."""
    if pd.isna(s):
        return ""
    if 0.999 < s < 1:
        return ">99.9%"
    if 0 < s < 0.001:
        return "<0.1%"
    return f"{100 * s:.1f}%"


def display_table(stats):
    """The statistics formatted for reading: one row per statistic."""
    units = stats["unit"]
    return pd.DataFrame(
        {
            "section": stats["section"],
            "statistic": stats["label"],
            "value": [_format(u, x) for u, x in zip(units, stats["numerator"])],
            "out_of": [_format(u, x) for u, x in zip(units, stats["denominator"])],
            "share": [_share(s) for s in stats["share"]],
        }
    )


def to_markdown(stats):
    """Markdown tables, one per quarter, with one header row per section."""
    lines = []
    for quarter, table in stats.groupby("quarter", sort=True):
        lines += [
            f"### {quarter}",
            "",
            "| Statistic | Value | Out of | Share |",
            "|---|---:|---:|---:|",
        ]
        for section, rows in display_table(table).groupby("section", sort=False):
            lines.append(f"| **{section}** | | | |")
            for r in rows.itertuples(index=False):
                lines.append(f"| {r.statistic} | {r.value} | {r.out_of} | {r.share} |")
        lines.append("")
    lines.append(f"*{NOTE}*")
    return "\n".join(lines) + "\n"


def _latex_escape(text):
    """Escape the LaTeX special characters that our labels and values use."""
    for char in ("&", "%", "$", "#", "_"):
        text = text.replace(char, "\\" + char)
    return text


# The statistics that the report shows; the Markdown output has every statistic.
LATEX_KEYS = (
    "s12_funds_in_snapshot",
    "s12_funds_linked",
    "s12_value_linked",
    "s34_managers_linked_to_s12",
    "groups_common",
    "smaller_value_of_s12",
    "smaller_value_of_s34",
    "ratio_median",
)


LATEX_NOTE = NOTE + " The Markdown output lists every statistic of the audit."


def to_latex(stats):
    """The key statistics (LATEX_KEYS) as a LaTeX tabular, one row per section."""
    stats = stats[stats["key"].isin(LATEX_KEYS)]
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Statistic & Value & Out of & Share \\",
        r"\midrule",
    ]
    sections = display_table(stats).groupby("section", sort=False)
    for i, (section, rows) in enumerate(sections):
        if i:
            lines.append(r"\addlinespace")
        title = _latex_escape(section)
        lines.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{title}}}}} \\")
        for r in rows.itertuples(index=False):
            cells = [r.statistic, r.value, r.out_of, r.share]
            lines.append(" & ".join(_latex_escape(c) for c in cells) + r" \\")
    note = _latex_escape(LATEX_NOTE)
    lines += [
        r"\bottomrule",
        rf"\multicolumn{{4}}{{p{{12cm}}}}{{\footnotesize {note}}} \\",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(stats, out_dir=OUT_DIR, latex_quarter=PAPER_QUARTER):
    """Write the statistics as Parquet, Markdown and LaTeX.

    Parquet and Markdown cover every quarter; the LaTeX table shows latex_quarter,
    or the last quarter if the statistics do not include it.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats.to_parquet(out_dir / "overlap_audit.parquet", index=False)
    (out_dir / "overlap_audit.md").write_text(to_markdown(stats), encoding="utf-8")
    if latex_quarter not in set(stats["quarter"]):
        latex_quarter = max(stats["quarter"])
    one_quarter = stats[stats["quarter"].eq(latex_quarter)]
    (out_dir / "overlap_audit.tex").write_text(to_latex(one_quarter), encoding="utf-8")


def audit_quarter(quarter, data_dir=DATA_DIR):
    """The statistics of one quarter, after the input checks."""
    inputs = load_inputs(quarter, data_dir)
    check_inputs(**inputs, quarter=quarter)
    stats = overlap_statistics(**inputs)
    stats.insert(0, "quarter", str(pd.Period(quarter, freq="Q")))
    return stats


def main(quarters=QUARTERS, data_dir=DATA_DIR, out_dir=OUT_DIR):
    """Run the audit for the quarters, write the outputs and print the tables."""
    stats = pd.concat([audit_quarter(q, data_dir) for q in quarters], ignore_index=True)
    write_outputs(stats, out_dir)
    for quarter, table in stats.groupby("quarter", sort=True):
        shown = display_table(table).drop(columns="section")
        shown.columns = ["Statistic", "Value", "Out of", "Share"]
        print(f"{quarter}:")
        print(shown.to_string(index=False))


if __name__ == "__main__":
    main()
