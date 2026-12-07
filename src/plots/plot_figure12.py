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
short dark marks are the paper's values, read from the coordinates of its bars
in the PDF. The style is that of src/plots/style.py. The
y-axis is the paper's, 0 to 0.30, widened if a score, its whisker or a paper
value falls outside it.

Reads DATA_DIR/benchmarks/managed_portfolio/results/YYYYQn.parquet. Writes, in
FIGURE_DIR = OUTPUT_DIR/figures/figure12_managed_portfolio/:

    figure12_managed_portfolio.png   the figure
    figure12_managed_portfolio.pdf   the figure, vector
    figure12_managed_portfolio.csv   the plotted values, with the paper's

Usage, from the project root:

    uv run python src/plots/plot_figure12.py        # the replication
    uv run python src/plots/plot_figure12.py --period update   # in <name>_update/
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from benchmarks.managed_portfolio import BASE_K, LABELS, LARGE_K, OUT_DIR, output_path
from plots import style
from settings import PAPER_CROSS_SECTION_QUARTER, PERIODS, config, output_name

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
# The paper's Figure 12 (2022Q4), read from the coordinates of its bars in the
# PDF of the paper (the figure is vector graphics), calibrated on the
# gridlines: within 0.0005. RS-L and Word2Vec are drawn once those models are
# estimated.
PAPER = {
    ("placebo", "base"): -0.0012,
    ("beta", "base"): 0.0042,
    ("chars", "base"): 0.1806,
    ("rs_binary", "base"): 0.1473,
    ("rs_binary", "large"): 0.1434,
    ("rs_ranks", "base"): 0.1437,
    ("rs_ranks", "large"): 0.1624,
    ("rs_l_0", "base"): 0.1096,
    ("rs_l_0", "large"): 0.1462,
    ("rs_l_min", "base"): 0.1494,
    ("rs_l_min", "large"): 0.1617,
    ("rs_l", "base"): 0.1519,
    ("rs_l", "large"): 0.1550,
    ("word2vec", "base"): 0.2579,
    ("word2vec", "large"): 0.2908,
}
Y_LABEL = "MP benchmark"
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
    return style.missing_note(LABELS[m] for m in BARS if m not in set(table["model"]))


def plot(table, quarter, n_cases):
    fig, ax = style.new_figure("bars")
    style.draw_bars(ax, table, "mp", "size", LABELS, se="mp_se")
    ax.set_ylim(*y_limits(table))
    style.axis_labels(ax, ylabel=Y_LABEL)
    style.bar_legend(
        ax,
        ("base", "large"),
        (f"Base ({BASE_K} dimensions)", f"Large ({LARGE_K})"),
        # The paper's marks are its values in its cross section, in every period.
        PAPER_CROSS_SECTION_QUARTER,
    )
    style.titles(
        fig,
        ax,
        "Managed portfolio benchmark: predicting a fund's second largest position",
        f"S12 funds, {quarter}, {n_cases:,} test investors; whiskers are 95% "
        f"intervals.{missing_note(table)}",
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
    n_cases = int(table["n_cases"].max())
    table.insert(0, "quarter", quarter)
    style.save_figure(plot(table, quarter, n_cases), table, output_dir, name)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--period", choices=tuple(PERIODS), default="replication")
    args = parser.parse_args()
    table = run(period=args.period)
    print(f"Figure 12, {PERIODS[args.period]['cross_section']}")
    print(
        table[["label", "size", "n_dimensions", "mp", "mp_se", "paper_approx"]]
        .round(3)
        .to_string(index=False)
    )
