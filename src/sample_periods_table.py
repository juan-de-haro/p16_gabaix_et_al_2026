"""The table of the quarters behind each output, in the Sample section.

The outputs of the paper fall into three groups by the sample they use: those
that average over every quarter of a period, those that average over every
month of a period (return comovement, which needs the embeddings of the
quarter before, so each period starts at its second quarter), and those of a
single quarter. For each group and period, the table gives the quarters, and
the funds and firms after preprocessing in the quarters of holdings used (the
mean per quarter for an average).

The quarters of each figure are read from its CSV where it records them
(Figure 3 and Table 2 do not, and follow PERIODS in settings.py); the script
stops if the figures of a group do not use the same quarters. Funds and firms
come from the filter logs, through plot_sample_coverage.load.

Writes OUTPUT_DIR/tables/sample_periods/sample_periods.tex.

Usage, from the project root:

    uv run python src/sample_periods_table.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plots.plot_sample_coverage import load
from settings import PERIODS, config, output_name

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
TABLE = OUTPUT_DIR / "tables/sample_periods/sample_periods.tex"
PERIOD_LABELS = {"replication": "Replication", "update": "Update"}


def read(name, period):
    folder = output_name(name, period)
    return pd.read_csv(OUTPUT_DIR / "figures" / folder / f"{folder}.csv")


def span(first, last):
    return first if first == last else f"{first}--{last}"


def window(name, period, count):
    """(first, last, count) of a figure that records its window."""
    t = read(name, period)
    rows = t[["first_quarter", "last_quarter", count]].drop_duplicates()
    if len(rows) != 1:
        raise ValueError(f"{name}, {period}: more than one window")
    first, last, n = rows.iloc[0]
    return first, last, int(n)


def single(name, period):
    t = read(name, period)
    quarters = t["quarter"].astype(str).unique()
    if len(quarters) != 1:
        raise ValueError(f"{name}, {period}: more than one quarter")
    return quarters[0]


def quarters_between(first, last):
    return list(pd.period_range(first, last, freq="Q").astype(str))


def groups(period):
    """(outputs, how, quarters text, holdings quarters) of each group."""
    spec = PERIODS[period]
    first, last = spec["quarters"]

    # Every quarter of the period: Figure 3 (PERIODS), Figures 5 and 6 (CSV).
    every = {
        window(n, period, "n_quarters")
        for n in (
            "figure05_relative_valuation",
            "figure06_relative_valuation_emb_plus_chars",
        )
    }
    if every != {(first, last, len(quarters_between(first, last)))}:
        raise ValueError(f"Figures 5 and 6 do not use every quarter of {period}")

    # Every month from the second quarter of the period.
    months = {
        window(n, period, "n_months")
        for n in (
            "figure09_return_comovement",
            "figure10_return_comovement_emb_plus_chars",
            "figure11_return_comovement_high_dim",
        )
    }
    if len(months) != 1:
        raise ValueError(f"Figures 9-11 do not use the same months in {period}")
    (rc_first, rc_last, n_months) = months.pop()
    returns = quarters_between(rc_first, rc_last)
    expected = quarters_between(first, last)[1:]
    if returns != expected or n_months != 3 * len(returns):
        raise ValueError(f"Figures 9-11 do not start at the second quarter, {period}")
    holdings = [str(pd.Period(q, freq="Q") - 1) for q in returns]

    # One quarter: Figures 4, 7, 12 and 13 (CSV), Table 2 (PERIODS).
    cross = {
        single(n, period)
        for n in (
            "figure04_variance_explained_chars_text",
            "figure07_relative_valuation_text",
            "figure12_managed_portfolio",
            "figure13_managed_portfolio_high_dim",
        )
    }
    if cross != {spec["cross_section"]}:
        raise ValueError(f"The single-quarter figures disagree in {period}")
    q = spec["cross_section"]

    n = len(quarters_between(first, last))
    return [
        (
            "Figures 3, 5 and 6",
            "every quarter",
            f"{span(first, last)} ({n})",
            quarters_between(first, last),
        ),
        (
            "Figures 9, 10 and 11",
            "every month",
            f"{span(rc_first, rc_last)} ({n_months} months)",
            holdings,
        ),
        ("Figures 4, 7, 12, 13; Table~2", "one quarter", q, [q]),
    ]


def build():
    coverage = load().set_index("quarter")
    by_period = {period: groups(period) for period in PERIODS}
    lines = [
        "% Written by src/sample_periods_table.py. Do not edit.",
        "\\begin{tabularx}{\\linewidth}{>{\\raggedright\\arraybackslash}Xllrr}",
        "\\toprule",
        "Paper's outputs & Period & Quarters & Funds & Firms \\\\",
        "\\midrule",
    ]
    for i, rows in enumerate(zip(*by_period.values())):
        if i:
            lines.append("\\addlinespace")
        for j, (period, (outputs, how, quarters, holdings)) in enumerate(
            zip(PERIODS, rows)
        ):
            used = coverage.loc[holdings]
            # The outputs on the first row, how they are computed under them.
            cells = [
                outputs if j == 0 else f"\\emph{{{how}}}",
                PERIOD_LABELS[period],
                quarters,
                f"{used['funds'].mean():,.0f}",
                f"{used['firms'].mean():,.0f}",
            ]
            lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabularx}"]
    return "\n".join(lines) + "\n"


def main():
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(build())
    print(TABLE.read_text())


if __name__ == "__main__":
    main()
