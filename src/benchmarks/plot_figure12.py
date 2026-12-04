"""Figure 12: the managed portfolio benchmark, base and large models.

Reproduces Figure 12 of Gabaix, Koijen, Richmond and Yogo (Section 7.3) from the
results of managed_portfolio.py: the MP score (eq. 19) of each model, in the
paper's order, at the base dimension (6, the number of characteristics) and the
large one (10). Beta and the characteristics have a single dimension count, so
a single bar, as in the paper; so does the placebo, drawn at the base dimension
(the paper has one placebo bar). These three bars take a third colour, as in the
paper, so that Beta (one dimension) does not read as a base model. A model
missing from the results (RS-L and Word2Vec, until their estimators are on this
branch) is left out of the figure, with a warning, and the subtitle names it.
The whiskers are +/- 1.96 bootstrap standard errors across test investors: the
uncertainty of each MP, not of a comparison (see the differences table). The
short dark marks are the paper's values, read off its figure (approximate). The
y-axis is the paper's, 0 to 0.30, widened if a score, its whisker or a paper
value falls outside it.

Reads DATA_DIR/benchmarks/managed_portfolio/results/YYYYQn.parquet. Writes, in
FIGURE_DIR = OUTPUT_DIR/figures/figure12_managed_portfolio/:

    figure12_managed_portfolio.png   the figure
    figure12_managed_portfolio.pdf   the figure, vector
    figure12_managed_portfolio.csv   the plotted values, with the paper's

Usage, from the project root:

    uv run python src/benchmarks/plot_figure12.py
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks.managed_portfolio import BASE_K, LABELS, LARGE_K, OUT_DIR, output_path
from settings import PAPER_CROSS_SECTION_QUARTER, config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure12_managed_portfolio"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME

# The bars of the figure, in the paper's order. Single-bar models are drawn at
# the base dimension only.
BARS = (
    "placebo",
    "beta",
    "chars",
    "rs_binary",
    "rs_ranks",
    "rs_l_0",
    "rs_l_min",
    "rs_l",
    "word2vec",
)
SINGLE = ("placebo", "beta", "chars")
# The paper's Figure 12 (2022Q4), read off the rendered figure: approximate.
# RS-L and Word2Vec are measured from the pixels of the bars (within about
# 0.002 of the other values); they are drawn once those models are estimated.
PAPER = {
    ("placebo", "base"): -0.001,
    ("beta", "base"): 0.004,
    ("chars", "base"): 0.181,
    ("rs_binary", "base"): 0.147,
    ("rs_binary", "large"): 0.143,
    ("rs_ranks", "base"): 0.143,
    ("rs_ranks", "large"): 0.162,
    ("rs_l_0", "base"): 0.11,
    ("rs_l_0", "large"): 0.146,
    ("rs_l_min", "base"): 0.15,
    ("rs_l_min", "large"): 0.161,
    ("rs_l", "base"): 0.152,
    ("rs_l", "large"): 0.154,
    ("word2vec", "base"): 0.258,
    ("word2vec", "large"): 0.291,
}

# The colours of the paper's Figure 12: matplotlib's named blue (single bars:
# Placebo, Beta, Chars), red (base) and green (large). The text and grid inks
# are those of the other figure scripts.
COLORS = {"single": "#0000ff", "base": "#ff0000", "large": "#008000"}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
# The paper's y-axis, 0 to 0.30. y_limits widens it to fit what is drawn: an MP
# can be negative or above 0.30 on another sample.
Y_RANGE = (0.0, 0.30)
Y_PAD = 0.01


def y_limits(table):
    """Y-axis limits: Y_RANGE, widened to fit every MP, its 95% interval and
    the paper's value, with a margin of Y_PAD."""
    mp = table["mp"].astype(float)
    half = 1.96 * table["mp_se"].astype(float).fillna(0.0)
    values = pd.concat([mp - half, mp + half, table["paper_approx"].astype(float)])
    values = values[np.isfinite(values)]
    low, high = Y_RANGE
    if len(values):
        low = min(low, float(values.min()) - Y_PAD)
        high = max(high, float(values.max()) + Y_PAD)
    return low, high


def load_results(quarter=PAPER_CROSS_SECTION_QUARTER, out_dir=OUT_DIR):
    path = output_path("results", quarter, out_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No benchmark results at {path}: run src/benchmarks/managed_portfolio.py"
        )
    return pd.read_parquet(path)


def figure_table(results):
    """One row per bar of the figure, with the paper's value.

    A model of BARS with no result for the quarter is left out, with a warning.
    """
    rows = []
    missing = [m for m in BARS if not results["model"].eq(m).any()]
    if missing:
        warnings.warn(
            "No results for "
            + ", ".join(LABELS[m] for m in missing)
            + ": left out of Figure 12",
            stacklevel=2,
        )
    for model in BARS:
        if model in missing:
            continue
        sizes = ("single",) if model in SINGLE else ("base", "large")
        for size in sizes:
            if model in ("beta", "chars"):
                match = results[results["model"].eq(model)]
            else:
                k = LARGE_K if size == "large" else BASE_K
                match = results[
                    results["model"].eq(model) & results["n_dimensions"].eq(k)
                ]
            if len(match) != 1:
                raise ValueError(f"Expected one result for {model} {size}")
            row = match.iloc[0]
            rows.append(
                {
                    "model": model,
                    "label": LABELS[model],
                    "size": size,
                    "n_dimensions": int(row["n_dimensions"]),
                    "mp": row["mp"],
                    "mp_se": row["mp_se"],
                    "alpha": row["alpha"],
                    "n_cases": row["n_cases"],
                    "paper_approx": PAPER.get(
                        (model, "base" if size == "single" else size), np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def missing_note(table):
    """Subtitle note naming the models of BARS left out, or "" if none is."""
    missing = [LABELS[m] for m in BARS if m not in set(table["model"])]
    if not missing:
        return ""
    if len(missing) == 1:
        return f" {missing[0]} is not estimated."
    return f" {', '.join(missing[:-1])} and {missing[-1]} are not estimated."


def plot(table, quarter, n_cases):
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    width = 0.38
    models = list(dict.fromkeys(table["model"]))
    centers = np.arange(len(models))
    for j, model in enumerate(models):
        bars = table[table["model"].eq(model)]
        offsets = [0.0] if len(bars) == 1 else [-width / 2 - 0.01, width / 2 + 0.01]
        for offset, (_, row) in zip(offsets, bars.iterrows()):
            x = centers[j] + offset
            ax.bar(x, row["mp"], width, color=COLORS[row["size"]], linewidth=0)
            ax.errorbar(
                x,
                row["mp"],
                yerr=1.96 * row["mp_se"],
                fmt="none",
                ecolor=TEXT_SECONDARY,
                elinewidth=0.8,
                capsize=0,
            )
            if np.isfinite(row["paper_approx"]):
                ax.hlines(
                    row["paper_approx"],
                    x - width * 0.42,
                    x + width * 0.42,
                    color=TEXT_PRIMARY,
                    linewidth=1.6,
                )

    ax.set_xticks(centers, [LABELS[m] for m in models])
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.set_ylim(*y_limits(table))
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_ylabel("MP benchmark", color=TEXT_SECONDARY, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    for label in ax.get_xticklabels():
        label.set_color(TEXT_PRIMARY)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS["base"]),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["large"]),
        plt.Line2D([], [], color=TEXT_PRIMARY, linewidth=1.6),
    ]
    # Placebo, Beta and Chars are named by their x labels: no legend entry.
    ax.legend(
        handles,
        [
            f"Base ({BASE_K} dimensions)",
            f"Large ({LARGE_K})",
            "Paper (approx.)",
        ],
        loc="upper left",
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_PRIMARY,
        handlelength=1.4,
    )
    fig.suptitle(
        "Managed portfolio benchmark: predicting a fund's second largest position",
        x=0.07,
        ha="left",
        fontsize=11,
        color=TEXT_PRIMARY,
    )
    ax.set_title(
        f"S12 funds, {quarter}, {n_cases:,} test investors; whiskers are 95% "
        f"intervals.{missing_note(table)}",
        loc="left",
        fontsize=8.5,
        color=TEXT_SECONDARY,
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.85, bottom=0.1)
    return fig


def run(quarter=PAPER_CROSS_SECTION_QUARTER, out_dir=OUT_DIR, output_dir=FIGURE_DIR):
    results = load_results(quarter, out_dir)
    table = figure_table(results)
    n_cases = int(table["n_cases"].max())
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
    print(f"Figure 12, {args.quarter}")
    print(
        table[["label", "size", "n_dimensions", "mp", "mp_se", "paper_approx"]]
        .round(3)
        .to_string(index=False)
    )
