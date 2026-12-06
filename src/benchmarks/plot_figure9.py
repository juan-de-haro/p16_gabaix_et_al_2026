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
the paper's values, measured from the pixels of its figure (approximate).

Reads DATA_DIR/benchmarks/return_comovement/summary/results.parquet. Writes,
in FIGURE_DIR = OUTPUT_DIR/figures/figure09_return_comovement/:

    figure09_return_comovement.png   the figure
    figure09_return_comovement.pdf   the figure, vector
    figure09_return_comovement.csv   the plotted values, with the paper's

Usage, from the project root:

    uv run python src/benchmarks/plot_figure9.py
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

from benchmarks.return_comovement import (
    BASE_K,
    LABELS,
    LARGE_K,
    OUT_DIR,
    summary_path,
)
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure09_return_comovement"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME
WINDOW = "paper"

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
# The paper's Figure 9 (2005Q1-2022Q4), measured from the pixels of the bars
# in the rendered figure (0.01 = 71 pixels at 220 dpi): within about 0.0005.
# RS-L and Word2Vec are drawn once their embeddings are saved.
PAPER = {
    ("placebo", "base"): -0.004,
    ("beta", "base"): 0.020,
    ("chars", "base"): 0.053,
    ("rs_binary", "base"): 0.017,
    ("rs_binary", "large"): 0.030,
    ("rs_ranks", "base"): 0.015,
    ("rs_ranks", "large"): 0.0285,
    ("rs_l_0", "base"): 0.010,
    ("rs_l_0", "large"): 0.018,
    ("rs_l_min", "base"): 0.020,
    ("rs_l_min", "large"): 0.035,
    ("rs_l", "base"): 0.0265,
    ("rs_l", "large"): 0.033,
    ("word2vec", "base"): 0.0145,
    ("word2vec", "large"): 0.027,
}

# The colours of the paper's Figure 9: matplotlib's named blue (single bars:
# Placebo, Beta, Chars), red (base) and green (large). The text and grid inks
# are those of the other figure scripts.
COLORS = {"single": "#0000ff", "base": "#ff0000", "large": "#008000"}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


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
            "in the paper's sample period (PAPER_SAMPLE_QUARTERS)"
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
    missing = [LABELS[m] for m in BARS if m not in set(table["model"])]
    if not missing:
        return ""
    if len(missing) == 1:
        return f" {missing[0]} is not estimated."
    return f" {', '.join(missing[:-1])} and {missing[-1]} are not estimated."


def period_note(table):
    first, last = table["first_quarter"].iloc[0], table["last_quarter"].iloc[0]
    months = int(table["n_months"].iloc[0])
    span = first if first == last else f"{first}-{last}"
    return f"returns {span} ({months} months)"


def plot(table):
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    width = 0.38
    models = list(dict.fromkeys(table["model"]))
    centers = np.arange(len(models))
    for j, model in enumerate(models):
        bars = table[table["model"].eq(model)]
        offsets = [0.0] if len(bars) == 1 else [-width / 2 - 0.01, width / 2 + 0.01]
        for offset, (_, row) in zip(offsets, bars.iterrows()):
            x = centers[j] + offset
            ax.bar(x, row["rc"], width, color=COLORS[row["size"]], linewidth=0)
            ax.errorbar(
                x,
                row["rc"],
                yerr=1.96 * row["rc_se"],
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
    top = np.nanmax(
        np.concatenate(
            [table["rc"] + 1.96 * table["rc_se"], table["paper_approx"].dropna()]
        )
    )
    ax.set_ylim(min(-0.006, table["rc"].min() - 0.004), top * 1.12)
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_ylabel("RC benchmark (out-of-sample R²)", color=TEXT_SECONDARY, fontsize=9)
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
            "Paper, 2005-2022 (approx.)",
        ],
        loc="upper right",
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_PRIMARY,
        handlelength=1.4,
    )
    fig.suptitle(
        "Return comovement benchmark: monthly returns explained by last "
        "quarter's embeddings",
        x=0.07,
        ha="left",
        fontsize=11,
        color=TEXT_PRIMARY,
    )
    ax.set_title(
        f"Retrospective S12 sample, {period_note(table)}; whiskers: 95% intervals."
        f"{missing_note(table)}",
        loc="left",
        fontsize=8.5,
        color=TEXT_SECONDARY,
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.85, bottom=0.1)
    return fig


def run(out_dir=OUT_DIR, output_dir=FIGURE_DIR, window=WINDOW):
    table = figure_table(load_results(out_dir, window))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.insert(0, "window", window)
    table.to_csv(output_dir / f"{OUT_NAME}.csv", index=False)
    fig = plot(table)
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"{OUT_NAME}.{ext}")
    plt.close(fig)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--window", choices=("paper", "sample"), default=WINDOW)
    args = parser.parse_args()
    table = run(window=args.window)
    print(f"Figure 9, {period_note(table)}")
    print(
        table[["label", "size", "n_dimensions", "rc", "rc_se", "paper_approx"]]
        .round(4)
        .to_string(index=False)
    )
