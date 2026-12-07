"""Figure 9: the return comovement benchmark, base and large models.

Reproduces Figure 9 of Gabaix, Koijen, Richmond and Yogo (Section 7.2) from the
summary of return_comovement.py: the RC score (eq. 17), the out-of-sample R2 of
the monthly returns of quarter t on the embeddings of quarter t - 1, averaged
over every month of the paper's window (return quarters 2005Q2-2022Q4 within
the sample). Each model is drawn in the paper's order, at the base dimension
(6, the number of characteristics) and the large one (10). Beta and the
characteristics have a single dimension count, so a single bar, as in the
paper; so does the placebo, drawn at the base dimension (the paper has one
placebo bar). These three bars take the paper's third colour. A model missing
from the summary (RS-L and Word2Vec, until their embeddings are saved) is left
out, with a warning, and the subtitle names it. The whiskers are +/- 1.96
bootstrap standard errors across test firms: the uncertainty of each RC, not of
a comparison (see the summary's differences table). The short dark marks are
the paper's values, read from the coordinates of its bars in the PDF. The style
is that of src/plots/style.py.

Reads DATA_DIR/benchmarks/return_comovement/summary/results.parquet. Writes,
in FIGURE_DIR = OUTPUT_DIR/figures/figure09_return_comovement/:

    figure09_return_comovement.png   the figure
    figure09_return_comovement.pdf   the figure, vector
    figure09_return_comovement.csv   the plotted values, with the paper's

Usage, from the project root:

    uv run python src/plots/plot_figure9.py         # the replication
    uv run python src/plots/plot_figure9.py --period update   # in <name>_update/
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from benchmarks.return_comovement import (
    BASE_K,
    LABELS,
    LARGE_K,
    OUT_DIR,
    summary_path,
)
from plots import style
from settings import PERIODS, config, output_name

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure09_return_comovement"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME
# The period drawn by default (PERIODS in settings.py), the window of the
# summary of the same name.
WINDOW = "replication"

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
# The paper's Figure 9 (2005Q1-2022Q4), read from the coordinates of its bars in
# the PDF of the paper (the figure is vector graphics), calibrated on the
# gridlines: within 0.0001. RS-L and Word2Vec are drawn once their embeddings
# are saved.
PAPER = {
    ("placebo", "base"): -0.0041,
    ("beta", "base"): 0.0204,
    ("chars", "base"): 0.0531,
    ("rs_binary", "base"): 0.0170,
    ("rs_binary", "large"): 0.0303,
    ("rs_ranks", "base"): 0.0151,
    ("rs_ranks", "large"): 0.0286,
    ("rs_l_0", "base"): 0.0103,
    ("rs_l_0", "large"): 0.0182,
    ("rs_l_min", "base"): 0.0199,
    ("rs_l_min", "large"): 0.0349,
    ("rs_l", "base"): 0.0267,
    ("rs_l", "large"): 0.0329,
    ("word2vec", "base"): 0.0146,
    ("word2vec", "large"): 0.0269,
}
PAPER_PERIOD = "2005-2022"
Y_LABEL = "RC benchmark (out-of-sample R²)"


def load_results(out_dir=OUT_DIR, window=WINDOW):
    path = summary_path("results", out_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No benchmark summary at {path}: run "
            "src/benchmarks/return_comovement.py --summary"
        )
    results = pd.read_parquet(path)
    results = results[results["window"].eq(window)]
    if results.empty:
        raise ValueError(
            f"The summary has no {window!r} window: no scored return quarter is "
            "in the period (PERIODS in settings.py)"
        )
    return results


def figure_table(results):
    """One row per bar of the figure, with the paper's value.

    A model of BARS with no result is left out, with a warning.
    """
    results = results[results["spec"].eq("embeddings")]
    rows = []
    missing = [m for m in BARS if not results["model"].eq(m).any()]
    if missing:
        warnings.warn(
            "No results for "
            + ", ".join(LABELS[m] for m in missing)
            + ": left out of Figure 9",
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
                    "rc": row["rc"],
                    "rc_se": row["rc_se"],
                    "rc_se_months": row["rc_se_months"],
                    "n_months": int(row["n_months"]),
                    "first_quarter": row["first_quarter"],
                    "last_quarter": row["last_quarter"],
                    "paper_approx": PAPER.get(
                        (model, "base" if size == "single" else size), np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def missing_note(table):
    """Subtitle note naming the models of BARS left out, or "" if none is."""
    return style.missing_note(LABELS[m] for m in BARS if m not in set(table["model"]))


def period_note(table):
    first, last = table["first_quarter"].iloc[0], table["last_quarter"].iloc[0]
    months = int(table["n_months"].iloc[0])
    span = first if first == last else f"{first}-{last}"
    return f"returns {span} ({months} months)"


def subtitle(table):
    return (
        f"Retrospective S12 sample, {period_note(table)}; whiskers: 95% intervals."
        f"{missing_note(table)}"
    )


def plot(table):
    fig, ax = style.new_figure("bars")
    style.draw_bars(ax, table, "rc", "size", LABELS, se="rc_se")
    style.axis_labels(ax, ylabel=Y_LABEL)
    style.bar_legend(
        ax,
        ("base", "large"),
        (f"Base ({BASE_K} dimensions)", f"Large ({LARGE_K})"),
        PAPER_PERIOD,
        loc="upper right",
    )
    style.titles(
        fig,
        ax,
        "Return comovement benchmark: monthly returns explained by last "
        "quarter's embeddings",
        subtitle(table),
    )
    return fig


def run(out_dir=OUT_DIR, output_dir=None, period=WINDOW):
    """Draw the figure for the period (a key of PERIODS), from the window of
    the same name of the summary, in OUTPUT_DIR/figures/<name>/, where name is
    OUT_NAME with the suffix of the period."""
    name = output_name(OUT_NAME, period)
    if output_dir is None:
        output_dir = OUTPUT_DIR / "figures" / name
    table = figure_table(load_results(out_dir, period))
    table.insert(0, "window", period)
    style.save_figure(plot(table), table, output_dir, name)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--period", choices=tuple(PERIODS), default=WINDOW)
    args = parser.parse_args()
    table = run(period=args.period)
    print(f"Figure 9, {period_note(table)}")
    print(
        table[["label", "size", "n_dimensions", "rc", "rc_se", "paper_approx"]]
        .round(4)
        .to_string(index=False)
    )
