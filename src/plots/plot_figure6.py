"""Figure 6: the relative valuation benchmark, embeddings plus characteristics.

Reproduces Figure 6 of Gabaix, Koijen, Richmond and Yogo (Section 7.1) from the
summary of run_relative_valuation.py. For each large (10-dimensional) embedding
model, the first bar repeats its RV of Figure 5 and the second is the RV of the
combined model, its embeddings and the four characteristics in one ridge
regression (`spec` = `plus_chars`). Placebo, Beta and Chars are single bars, as
in the paper: the placebo at 10 dimensions, Beta and Chars alone. Models with
no results (RS-L and Word2Vec, until they are estimated) are left out, with a
warning, and the subtitle names them. With more than one quarter, the whiskers
are +/- 1.96 standard errors of the mean over quarters. The short dark marks
are the paper's values (2005Q1-2022Q4), read from the coordinates of its bars
in the PDF. The style is that of src/plot_style.py.

Reads DATA_DIR/benchmarks/relative_valuation/summary/results.parquet. Writes,
in FIGURE_DIR = OUTPUT_DIR/figures/figure06_relative_valuation_emb_plus_chars/:

    figure06_relative_valuation_emb_plus_chars.{png,pdf,csv}

Usage, from the project root:

    uv run python src/benchmarks/plot_figure6.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import plot_style as style
from benchmarks.plot_figure5 import (
    BARS,
    PAPER_PERIOD,
    SINGLE,
    WINDOW,
    bar_row,
    draw_bars,
    load_results,
    missing_models,
    one_result,
    period_note,
    subtitle,
)
from benchmarks.relative_valuation.relative_valuation import CHARS
from benchmarks.relative_valuation.run_relative_valuation import LARGE_K, OUT_DIR
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure06_relative_valuation_emb_plus_chars"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME

# The paper's Figure 6 (2005Q1-2022Q4), read from the coordinates of its bars in
# the PDF of the paper, calibrated on the gridlines: within 0.0005. The
# embeddings-only bars are the large ones of Figure 5.
PAPER = {
    ("placebo", "single"): -0.0053,
    ("beta", "single"): 0.0112,
    ("chars", "single"): 0.1549,
    ("rs_binary", "embeddings"): 0.6278,
    ("rs_binary", "plus_chars"): 0.6585,
    ("rs_ranks", "embeddings"): 0.6314,
    ("rs_ranks", "plus_chars"): 0.6623,
    ("rs_l_0", "embeddings"): 0.4887,
    ("rs_l_0", "plus_chars"): 0.5670,
    ("rs_l_min", "embeddings"): 0.6620,
    ("rs_l_min", "plus_chars"): 0.6842,
    ("rs_l", "embeddings"): 0.5984,
    ("rs_l", "plus_chars"): 0.6391,
    ("word2vec", "embeddings"): 0.5708,
    ("word2vec", "plus_chars"): 0.6410,
}


def figure_table(results):
    """One row per bar of the figure."""
    missing = missing_models(results)
    rows = []
    for model in BARS:
        if model in missing:
            continue
        if model in SINGLE:
            k = LARGE_K if model == "placebo" else None
            row = one_result(results, model, "embeddings", k)
            rows.append(bar_row(model, "single", row, PAPER))
            continue
        for spec in ("embeddings", "plus_chars"):
            row = one_result(results, model, spec, LARGE_K)
            rows.append(bar_row(model, spec, row, PAPER))
    return pd.DataFrame(rows)


def plot(table):
    fig, ax = style.new_figure("bars")
    draw_bars(ax, table)
    style.bar_legend(
        ax,
        ("embeddings", "plus_chars"),
        (
            f"Embeddings only ({LARGE_K} dimensions)",
            f"Embeddings + {len(CHARS)} characteristics",
        ),
        PAPER_PERIOD,
    )
    style.titles(
        fig,
        ax,
        "Relative valuation benchmark: embeddings combined with characteristics",
        subtitle(table),
    )
    return fig


def run(out_dir=OUT_DIR, output_dir=FIGURE_DIR, window=WINDOW):
    table = figure_table(load_results(out_dir, window))
    table.insert(0, "window", window)
    style.save_figure(plot(table), table, output_dir, OUT_NAME)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--window", choices=("paper", "sample"), default=WINDOW)
    args = parser.parse_args()
    table = run(window=args.window)
    print(f"Figure 6, {period_note(table)}")
    print(
        table[["label", "bar", "n_dimensions", "rv", "rv_se_quarters", "paper_approx"]]
        .round(4)
        .to_string(index=False)
    )
