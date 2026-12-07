"""Plot the S12 sample used for the Figure 2 comparison and the update.

Each quarter contributes counts of funds, firms and distinct fund–firm
positions from the final preprocessing step. Quarterly lines show changes in
coverage. Diamonds mark four-quarter means, the frequency in the paper's
Figure 2. Shading and open circles identify the report windows and their
cross sections. The CSV retains the quarterly counts used for both series.

Reads DATA_DIR/preprocessed/filter_log/YYYYQn.parquet. Writes, in
OUTPUT_DIR/figures/sample_coverage/:

    sample_coverage.png         the figure
    sample_coverage.pdf         the figure, vector
    sample_coverage.csv         the plotted values
    sample_coverage_macros.tex  the macros of the caption

Usage, from the project root:

    uv run python src/plots/plot_sample_coverage.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from plots import style
from settings import PERIODS, config, in_period

NAME = "sample_coverage"
FILTER_LOG_DIR = Path(config("DATA_DIR")) / "preprocessed/filter_log"
FIGURE_DIR = Path(config("OUTPUT_DIR")) / "figures" / NAME
# The last step of preprocess.py: the sample every model and benchmark uses.
FINAL_STEP = "2d_holdings_min_degree"
PANELS = (
    ("funds", "Funds"),
    ("firms", "Firms"),
    ("holdings", "Fund–firm positions"),
)
PERIOD_LABELS = {"replication": "Replication", "update": "Update"}


def period_of(quarter):
    for period in PERIODS:
        if in_period(quarter, period):
            return period
    return None


def load(log_dir=FILTER_LOG_DIR):
    """Funds, firms and holdings after preprocessing, one row per quarter of a
    period of the report."""
    rows = []
    for path in sorted(Path(log_dir).glob("*.parquet")):
        period = period_of(path.stem)
        if period is None:
            continue
        log = pd.read_parquet(path)
        final = log[log["step"].eq(FINAL_STEP)]
        if len(final) != 1:
            raise ValueError(f"{path.name}: expected one {FINAL_STEP} row")
        final = final.iloc[0]
        rows.append(
            dict(
                quarter=path.stem,
                period=period,
                funds=int(final["n_investors"]),
                firms=int(final["n_firms"]),
                holdings=int(final["n_obs"]),
            )
        )
    table = pd.DataFrame(rows)
    for period, spec in PERIODS.items():
        first, last = spec["quarters"]
        got = table.loc[table["period"].eq(period), "quarter"]
        expected = pd.period_range(first, last, freq="Q").astype(str)
        missing = sorted(set(expected) - set(got))
        if missing:
            raise ValueError(f"{period}: no filter log for {', '.join(missing)}")
    return table


def position(quarter):
    """The middle of the quarter on a time axis in years."""
    p = pd.Period(quarter, freq="Q")
    return p.year + (p.quarter - 0.5) / 4


def annual_means(table):
    """Return equally weighted counts for complete calendar years in each window."""
    years = pd.PeriodIndex(table["quarter"], freq="Q").year
    groups = table.groupby(["period", years], sort=True)
    cols = [col for col, _ in PANELS]
    means = groups[cols].mean()
    return means.loc[groups.size().eq(4)].droplevel("period").sort_index()


def plot(table):
    fig, axes = style.new_figure("stacked_lines", nrows=len(PANELS), sharex=True)
    x = table["quarter"].map(position)
    annual = annual_means(table)
    for ax, (column, title) in zip(axes, PANELS, strict=True):
        style.style_axes(ax, baseline=True)
        for period, spec in PERIODS.items():
            first, last = spec["quarters"]
            ax.axvspan(
                position(first) - 0.125,
                position(last) + 0.125,
                color=style.PERIOD_COLORS[period],
                alpha=style.PERIOD_ALPHA,
                linewidth=0,
            )
        ax.plot(
            x,
            table[column],
            color=style.TEXT_PRIMARY,
            linewidth=style.LINE_WIDTH,
            solid_joinstyle="round",
        )
        ax.scatter(
            annual.index + 0.5,
            annual[column],
            marker="D",
            s=20,
            color=style.TAB_GREEN,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        # The single cross section of each period.
        for spec in PERIODS.values():
            q = spec["cross_section"]
            value = table.loc[table["quarter"].eq(q), column].item()
            ax.plot(
                position(q),
                value,
                marker="o",
                markersize=style.PAPER_MARKER_SIZE + 1,
                markerfacecolor="white",
                markeredgecolor=style.TEXT_PRIMARY,
                markeredgewidth=1.2,
                linestyle="none",
            )
            ax.annotate(
                q,
                (position(q), value),
                xytext=(0, 7),
                textcoords="offset points",
                ha="right",
                fontsize=style.TICK_SIZE,
                color=style.TEXT_SECONDARY,
            )
        ax.set_ylim(0, table[column].max() * 1.18)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        style.panel_title(ax, title)
    axes[-1].set_xlabel("Year")
    handles = [
        Patch(color=style.PERIOD_COLORS[p], alpha=style.PERIOD_ALPHA * 3)
        for p in PERIODS
    ]
    labels = [
        f"{PERIOD_LABELS[p]}, {spec['quarters'][0]}–{spec['quarters'][1]}"
        for p, spec in PERIODS.items()
    ]
    style.legend(axes[0], handles, labels, loc="upper left")
    style.figure_titles(
        fig,
        "S12 Sample After Preprocessing",
        "Lines show quarterly counts. Diamonds mark annual means. "
        "Open circles mark the two cross sections.",
        kind="stacked_lines",
    )
    return fig


def macros(table):
    lowest = table.loc[table["funds"].idxmin()]
    rise = table["funds"].diff()
    jump = table.loc[rise.idxmax()]
    values = {
        "CoverageFundsMinQuarter": lowest["quarter"],
        "CoverageFundsMin": f"{lowest['funds']:,}",
        "CoverageFundsJumpQuarter": jump["quarter"],
    }
    # Counts quoted in the report for each period and its cross section.
    for period, spec in PERIODS.items():
        rows = table[table["period"].eq(period)]
        cross = rows[rows["quarter"].eq(spec["cross_section"])].iloc[0]
        prefix = f"Coverage{PERIOD_LABELS[period]}"
        values |= {
            f"{prefix}Quarters": str(len(rows)),
            f"{prefix}MeanFunds": f"{rows['funds'].mean():,.0f}",
            f"{prefix}MeanFirms": f"{rows['firms'].mean():,.0f}",
            f"{prefix}CrossFunds": f"{cross['funds']:,}",
            f"{prefix}CrossFirms": f"{cross['firms']:,}",
            f"{prefix}CrossHoldings": f"{cross['holdings']:,}",
        }
    return "% Written by src/plots/plot_sample_coverage.py. Do not edit.\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()
    )


def run(log_dir=FILTER_LOG_DIR, output_dir=FIGURE_DIR):
    table = load(log_dir)
    style.save_figure(plot(table), table, output_dir, NAME)
    (Path(output_dir) / f"{NAME}_macros.tex").write_text(macros(table))
    return table


if __name__ == "__main__":
    table = run()
    first, last = table.quarter.iloc[[0, -1]]
    print(f"{NAME}: {len(table)} quarters, {first}-{last}")
