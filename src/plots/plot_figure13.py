"""Figure 13: the managed portfolio benchmark at high dimensions.

Reproduces Figure 13 of Gabaix, Koijen, Richmond and Yogo (Section 7.3) from the
results of managed_portfolio.py: the MP score (eq. 19) of RS-L-Min at 4, 8, 16,
32, 64 and 128 dimensions. The band is +/- 1.96 bootstrap standard errors
across test investors. The paper's values, read from the coordinates of its
markers in the PDF, are the dashed lines: RS-L-Min, and PS-BERT, which is not
replicated. The y-axis starts from the paper's range of Figure 12, 0 to 0.30,
widened to fit every score, band and paper value (PS-BERT reaches 0.62). The
style is that of src/plots/style.py.

Reads DATA_DIR/benchmarks/managed_portfolio/results/YYYYQn.parquet. Writes, in
FIGURE_DIR = OUTPUT_DIR/figures/figure13_managed_portfolio_high_dim/:

    figure13_managed_portfolio_high_dim.png   the figure
    figure13_managed_portfolio_high_dim.pdf   the figure, vector
    figure13_managed_portfolio_high_dim.csv   the plotted values, with the paper's

Usage, from the project root:

    uv run python src/plots/plot_figure13.py        # the replication
    uv run python src/plots/plot_figure13.py --period update   # in <name>_update/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from benchmarks.managed_portfolio import HIGH_DIMS, LABELS, OUT_DIR
from plots import style
from plots.plot_figure12 import Y_LABEL, Y_PAD, load_results, y_limits
from settings import PAPER_CROSS_SECTION_QUARTER, PERIODS, config, output_name

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure13_managed_portfolio_high_dim"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME
MODEL = "rs_l_min"
# The paper's Figure 13 (2022Q4), read from the coordinates of its markers in
# the PDF of the paper (the figure is vector graphics), calibrated on the
# gridlines: within 0.0005. PS-BERT is not replicated.
PAPER = dict(zip(HIGH_DIMS, (0.1331, 0.1504, 0.1583, 0.1638, 0.1654, 0.1585)))
PAPER_PS_BERT = dict(zip(HIGH_DIMS, (0.3497, 0.4449, 0.4998, 0.5331, 0.5826, 0.6153)))
COLORS = {
    **style.LINE_COLORS["figure13"],
}


def figure_table(results, dims=HIGH_DIMS):
    keep = results[results["model"].eq(MODEL) & results["n_dimensions"].isin(dims)]
    keep = keep.sort_values("n_dimensions")
    if list(keep["n_dimensions"]) != list(dims):
        raise ValueError(f"{MODEL} results lack some of the dimensions {dims}")
    table = keep[["model", "label", "n_dimensions", "mp", "mp_se", "alpha"]].copy()
    table["paper_approx"] = table["n_dimensions"].map(PAPER)
    table["paper_ps_bert_approx"] = table["n_dimensions"].map(PAPER_PS_BERT)
    return table.reset_index(drop=True)


def plot(table, quarter, n_cases, period="replication"):
    fig, ax = style.new_figure("lines")
    k = table["n_dimensions"].to_numpy()
    style.our_line(ax, k, table["mp"], COLORS["rs_l_min"], band=table["mp_se"])
    style.paper_line(ax, k, table["paper_approx"], COLORS["rs_l_min"])
    style.paper_line(ax, k, table["paper_ps_bert_approx"], COLORS["ps_bert"])
    ax.set_xlim(0, 132)
    ax.set_xticks(list(HIGH_DIMS))
    low, high = y_limits(table)
    ps_bert = table["paper_ps_bert_approx"].astype(float)
    if ps_bert.notna().any():
        high = max(high, float(ps_bert.max()) + Y_PAD)
    ax.set_ylim(low, high)
    style.style_axes(ax, baseline=low >= 0)
    if low < 0:
        ax.axhline(0, color=style.TEXT_SECONDARY, linewidth=0.8)
    style.axis_labels(ax, "Dimension of the embeddings", Y_LABEL)
    handles = [
        style.series_handle(COLORS["rs_l_min"]),
        style.series_handle(COLORS["ps_bert"]),
    ]
    # The paper's lines are its values in its cross section, in every period.
    keys, key_labels = style.line_key_handles(
        PAPER_CROSS_SECTION_QUARTER, style.ours_label(period)
    )
    style.legend(
        ax,
        handles + keys,
        [LABELS[MODEL], "PS-BERT (paper only, not replicated)", *key_labels],
        loc="center right",
    )
    style.titles(
        fig,
        ax,
        "Managed portfolio benchmark at high dimensions",
        f"S12 funds, {quarter}, {n_cases:,} test investors; the band is the 95% "
        "interval.",
        kind="lines",
    )
    return fig


def run(out_dir=OUT_DIR, output_dir=None, period="replication"):
    """Draw the figure for the period (a key of PERIODS), in its cross section,
    in OUTPUT_DIR/figures/<name>/, where name is OUT_NAME with the suffix of
    the period."""
    quarter = PERIODS[period]["cross_section"]
    name = output_name(OUT_NAME, period)
    if output_dir is None:
        output_dir = OUTPUT_DIR / "figures" / name
    results = load_results(quarter, out_dir)
    table = figure_table(results)
    n_cases = int(results.loc[results["status"].eq("estimated"), "n_cases"].max())
    table.insert(0, "quarter", quarter)
    style.save_figure(plot(table, quarter, n_cases, period), table, output_dir, name)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--period", choices=tuple(PERIODS), default="replication")
    args = parser.parse_args()
    table = run(period=args.period)
    print(f"Figure 13, {PERIODS[args.period]['cross_section']}")
    print(
        table[["n_dimensions", "mp", "mp_se", "paper_approx"]]
        .round(3)
        .to_string(index=False)
    )
    if np.isnan(table["mp"]).any():
        raise SystemExit("Some dimensions have no score")
