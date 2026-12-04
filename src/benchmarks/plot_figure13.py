"""Figure 13: the managed portfolio benchmark at high dimensions.

Reproduces Figure 13 of Gabaix, Koijen, Richmond and Yogo (Section 7.3) from the
results of managed_portfolio.py: the MP score (eq. 19) of RS-L-Min at 4, 8, 16,
32, 64 and 128 dimensions. The paper's second line, PS-BERT, is not replicated.
The band is +/- 1.96 bootstrap standard errors across test investors; the
hollow markers are the paper's RS-L-Min values, read off its figure
(approximate). The y-axis is the paper's, 0 to 0.30, widened if a score, its
band or a paper value falls outside it.

Reads DATA_DIR/benchmarks/managed_portfolio/results/YYYYQn.parquet. Writes, in
FIGURE_DIR = OUTPUT_DIR/figures/figure13_managed_portfolio_high_dim/:

    figure13_managed_portfolio_high_dim.png   the figure
    figure13_managed_portfolio_high_dim.pdf   the figure, vector
    figure13_managed_portfolio_high_dim.csv   the plotted values, with the paper's

Usage, from the project root:

    uv run python src/benchmarks/plot_figure13.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.managed_portfolio import HIGH_DIMS, LABELS, OUT_DIR
from benchmarks.plot_figure12 import (
    GRID,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    load_results,
    y_limits,
)
from settings import PAPER_CROSS_SECTION_QUARTER, config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure13_managed_portfolio_high_dim"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME
MODEL = "rs_l_min"
# The paper's RS-L-Min line in Figure 13 (2022Q4), read off the rendered
# figure: approximate.
PAPER = {4: 0.134, 8: 0.15, 16: 0.158, 32: 0.163, 64: 0.165, 128: 0.159}
# The blue the figure had before Figure 12 took the paper's colours.
COLOR = "#257de0"


def figure_table(results, dims=HIGH_DIMS):
    keep = results[results["model"].eq(MODEL) & results["n_dimensions"].isin(dims)]
    keep = keep.sort_values("n_dimensions")
    if list(keep["n_dimensions"]) != list(dims):
        raise ValueError(f"{MODEL} results lack some of the dimensions {dims}")
    table = keep[["model", "label", "n_dimensions", "mp", "mp_se", "alpha"]].copy()
    table["paper_approx"] = table["n_dimensions"].map(PAPER)
    return table.reset_index(drop=True)


def plot(table, quarter, n_cases):
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=200)
    k = table["n_dimensions"].to_numpy()
    y = table["mp"].to_numpy()
    half = 1.96 * table["mp_se"].to_numpy()
    ax.fill_between(k, y - half, y + half, color=COLOR, alpha=0.15, linewidth=0)
    ax.plot(
        k,
        y,
        color=COLOR,
        linewidth=2,
        marker="o",
        markersize=5,
        label=f"{LABELS[MODEL]} (ours)",
        solid_capstyle="round",
    )
    ax.plot(
        k,
        table["paper_approx"],
        linestyle="none",
        marker="o",
        markersize=6,
        markerfacecolor="white",
        markeredgecolor=TEXT_PRIMARY,
        markeredgewidth=1.2,
        label=f"{LABELS[MODEL]} (paper, approx.)",
    )

    ax.set_xlim(0, 132)
    low, high = y_limits(table)
    ax.set_ylim(low, high)
    if low < 0:
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_xticks(list(HIGH_DIMS))
    ax.set_xlabel("Dimension of the embeddings", color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("MP benchmark", color=TEXT_SECONDARY, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY)
    fig.suptitle(
        "Managed portfolio benchmark at high dimensions",
        x=0.07,
        ha="left",
        fontsize=11,
        color=TEXT_PRIMARY,
    )
    ax.set_title(
        f"S12 funds, {quarter}, {n_cases:,} test investors; band is a 95% "
        "interval. PS-BERT is not replicated.",
        loc="left",
        fontsize=8.5,
        color=TEXT_SECONDARY,
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.85, bottom=0.12)
    return fig


def run(quarter=PAPER_CROSS_SECTION_QUARTER, out_dir=OUT_DIR, output_dir=FIGURE_DIR):
    results = load_results(quarter, out_dir)
    table = figure_table(results)
    n_cases = int(results.loc[results["status"].eq("estimated"), "n_cases"].max())
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.insert(0, "quarter", quarter)
    table.to_csv(output_dir / f"{OUT_NAME}.csv", index=False)
    fig = plot(table, quarter, n_cases)
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"{OUT_NAME}.{ext}")
    plt.close(fig)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quarter", default=PAPER_CROSS_SECTION_QUARTER)
    args = parser.parse_args()
    table = run(args.quarter)
    print(f"Figure 13, {args.quarter}")
    print(
        table[["n_dimensions", "mp", "mp_se", "paper_approx"]]
        .round(3)
        .to_string(index=False)
    )
    if np.isnan(table["mp"]).any():
        raise SystemExit("Some dimensions have no score")
