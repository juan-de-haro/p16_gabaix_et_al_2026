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
are the paper's values (2005Q1-2022Q4), measured from the pixels of its figure
(approximate).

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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from benchmarks.plot_figure5 import (
    BARS,
    SINGLE,
    WINDOW,
    bar_row,
    draw_bars,
    finish,
    legend,
    load_results,
    missing_models,
    one_result,
    period_note,
    save,
)
from benchmarks.relative_valuation.relative_valuation import CHARS
from benchmarks.relative_valuation.run_relative_valuation import LARGE_K, OUT_DIR
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure06_relative_valuation_emb_plus_chars"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME

# The paper's Figure 6 (2005Q1-2022Q4), measured from the pixels of the bars
# in the figure rendered at 300 dpi (0.1 = 99.4 pixels): within about 0.002.
# The embeddings-only bars equal the large ones of Figure 5 within 0.001.
PAPER = {
    ("placebo", "single"): -0.005,
    ("beta", "single"): 0.011,
    ("chars", "single"): 0.154,
    ("rs_binary", "embeddings"): 0.627,
    ("rs_binary", "plus_chars"): 0.657,
    ("rs_ranks", "embeddings"): 0.630,
    ("rs_ranks", "plus_chars"): 0.661,
    ("rs_l_0", "embeddings"): 0.487,
    ("rs_l_0", "plus_chars"): 0.566,
    ("rs_l_min", "embeddings"): 0.661,
    ("rs_l_min", "plus_chars"): 0.684,
    ("rs_l", "embeddings"): 0.597,
    ("rs_l", "plus_chars"): 0.638,
    ("word2vec", "embeddings"): 0.570,
    ("word2vec", "plus_chars"): 0.640,
}

# The paper's colours: blue for the single bars, red for the embeddings only,
# green for the embeddings plus characteristics.
COLORS = {"single": "#0000ff", "embeddings": "#ff0000", "plus_chars": "#008000"}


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
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    draw_bars(ax, table, COLORS)
    legend(
        ax,
        COLORS,
        ("embeddings", "plus_chars"),
        (
            f"Embeddings only ({LARGE_K} dimensions)",
            f"Embeddings + {len(CHARS)} characteristics",
        ),
    )
    finish(
        fig,
        ax,
        table,
        "Relative valuation benchmark: embeddings combined with characteristics",
    )
    return fig


def run(out_dir=OUT_DIR, output_dir=FIGURE_DIR, window=WINDOW):
    table = figure_table(load_results(out_dir, window))
    table.insert(0, "window", window)
    save(table, plot(table), output_dir, OUT_NAME)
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
