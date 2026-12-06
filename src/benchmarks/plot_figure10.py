"""Figure 10: the return comovement benchmark, embeddings plus characteristics.

Reproduces Figure 10 of Gabaix, Koijen, Richmond and Yogo (Section 7.2) from the
summary of return_comovement.py. For each large (10-dimensional) embedding
model, the first bar repeats its RC of Figure 9 and the second is the RC of the
combined model, its embeddings and the six characteristics in one ridge
regression (`spec` = `plus_chars`). Placebo, Beta and Chars are single bars, as
in the paper: the placebo at 10 dimensions, Beta and Chars alone (adding the
characteristics to them gives the characteristics). The placebo plus the
characteristics, a check that the combination adds nothing by itself, is in
the CSV but not drawn, as in the paper. Models with no results (RS-L and
Word2Vec, until their embeddings are saved) are left out, with a warning, and
the subtitle names them. Whiskers: +/- 1.96 bootstrap SEs across test firms.
The short dark marks are the paper's values, measured from the pixels of its
figure (approximate).

Reads DATA_DIR/benchmarks/return_comovement/summary/results.parquet. Writes,
in FIGURE_DIR = OUTPUT_DIR/figures/figure10_return_comovement_emb_plus_chars/:

    figure10_return_comovement_emb_plus_chars.{png,pdf,csv}

Usage, from the project root:

    uv run python src/benchmarks/plot_figure10.py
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

from benchmarks.plot_figure9 import (
    BARS,
    GRID,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WINDOW,
    load_results,
    missing_note,
    period_note,
)
from benchmarks.return_comovement import LABELS, LARGE_K, OUT_DIR
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure10_return_comovement_emb_plus_chars"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME

SINGLE = ("placebo", "beta", "chars")
# The paper's Figure 10 (2005Q1-2022Q4), measured from the pixels of the bars
# in the rendered figure (0.01 = 63 pixels at 220 dpi): within about 0.0005.
# The embeddings-only bars equal those of the large models of Figure 9.
PAPER = {
    ("placebo", "single"): -0.004,
    ("beta", "single"): 0.020,
    ("chars", "single"): 0.053,
    ("rs_binary", "embeddings"): 0.030,
    ("rs_binary", "plus_chars"): 0.0605,
    ("rs_ranks", "embeddings"): 0.0285,
    ("rs_ranks", "plus_chars"): 0.0605,
    ("rs_l_0", "embeddings"): 0.018,
    ("rs_l_0", "plus_chars"): 0.056,
    ("rs_l_min", "embeddings"): 0.035,
    ("rs_l_min", "plus_chars"): 0.0625,
    ("rs_l", "embeddings"): 0.033,
    ("rs_l", "plus_chars"): 0.0615,
    ("word2vec", "embeddings"): 0.027,
    ("word2vec", "plus_chars"): 0.058,
}
# The paper's colours: blue for the single bars, red for the embeddings only,
# green for the embeddings plus characteristics.
COLORS = {"single": "#0000ff", "embeddings": "#ff0000", "plus_chars": "#008000"}


def _one(results, model, spec, k=None):
    match = results[results["model"].eq(model) & results["spec"].eq(spec)]
    if k is not None:
        match = match[match["n_dimensions"].eq(k)]
    if len(match) != 1:
        raise ValueError(f"Expected one result for {model} {spec} K={k}")
    return match.iloc[0]


def figure_table(results):
    """One row per bar of the figure (plus the undrawn placebo check)."""
    missing = [m for m in BARS if not results["model"].eq(m).any()]
    if missing:
        warnings.warn(
            "No results for "
            + ", ".join(LABELS[m] for m in missing)
            + ": left out of Figure 10",
            stacklevel=2,
        )
    rows = []
    for model in BARS:
        if model in missing:
            continue
        if model in SINGLE:
            k = LARGE_K if model == "placebo" else None
            bars = [("single", "embeddings", k, True)]
            if model == "placebo":
                bars.append(("plus_chars", "plus_chars", LARGE_K, False))
        else:
            bars = [
                ("embeddings", "embeddings", LARGE_K, True),
                ("plus_chars", "plus_chars", LARGE_K, True),
            ]
        for bar, spec, k, drawn in bars:
            row = _one(results, model, spec, k)
            rows.append(
                {
                    "model": model,
                    "label": LABELS[model],
                    "bar": bar,
                    "spec": spec,
                    "n_dimensions": int(row["n_dimensions"]),
                    "drawn": drawn,
                    "rc": row["rc"],
                    "rc_se": row["rc_se"],
                    "rc_se_months": row["rc_se_months"],
                    "n_months": int(row["n_months"]),
                    "first_quarter": row["first_quarter"],
                    "last_quarter": row["last_quarter"],
                    "paper_approx": PAPER.get((model, bar), np.nan),
                }
            )
    return pd.DataFrame(rows)


def plot(table):
    drawn = table[table["drawn"]]
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    width = 0.38
    models = list(dict.fromkeys(drawn["model"]))
    centers = np.arange(len(models))
    for j, model in enumerate(models):
        bars = drawn[drawn["model"].eq(model)]
        offsets = [0.0] if len(bars) == 1 else [-width / 2 - 0.01, width / 2 + 0.01]
        for offset, (_, row) in zip(offsets, bars.iterrows()):
            x = centers[j] + offset
            ax.bar(x, row["rc"], width, color=COLORS[row["bar"]], linewidth=0)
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
            [drawn["rc"] + 1.96 * drawn["rc_se"], drawn["paper_approx"].dropna()]
        )
    )
    ax.set_ylim(min(-0.006, drawn["rc"].min() - 0.004), top * 1.12)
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
        plt.Rectangle((0, 0), 1, 1, color=COLORS["embeddings"]),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["plus_chars"]),
        plt.Line2D([], [], color=TEXT_PRIMARY, linewidth=1.6),
    ]
    ax.legend(
        handles,
        [
            f"Embeddings only ({LARGE_K} dimensions)",
            "Embeddings + 6 characteristics",
            "Paper, 2005-2022 (approx.)",
        ],
        loc="upper left",
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_PRIMARY,
        handlelength=1.4,
    )
    fig.suptitle(
        "Return comovement benchmark: embeddings combined with characteristics",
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
    print(f"Figure 10, {period_note(table)}")
    print(
        table[["label", "bar", "n_dimensions", "drawn", "rc", "rc_se", "paper_approx"]]
        .round(4)
        .to_string(index=False)
    )
