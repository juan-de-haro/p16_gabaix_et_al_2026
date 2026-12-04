"""Figure 6: the relative valuation benchmark, embeddings plus characteristics.

Reproduces Figure 6 of Gabaix, Koijen, Richmond and Yogo (Section 7.1) from the
summary of run_relative_valuation.py. For each large (10-dimensional) embedding
model, the first bar repeats its RV of Figure 5 and the second is the RV of the
combined model, its embeddings and the four characteristics in one ridge
regression (`spec` = `plus_chars`). Placebo, Beta and Chars are single bars, as
in the paper: the placebo at 10 dimensions, Beta and Chars alone. Models with
no results (RS-L and Word2Vec, until they are estimated) are left out, with a
warning, and the subtitle names them. With more than one quarter, the whiskers
are +/- 1.96 standard errors of the mean over quarters.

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
    TEXT_PRIMARY,
    WINDOW,
    bar_row,
    draw_bars,
    finish,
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
            rows.append(
                bar_row(model, "single", one_result(results, model, "embeddings", k))
            )
            continue
        for spec in ("embeddings", "plus_chars"):
            rows.append(bar_row(model, spec, one_result(results, model, spec, LARGE_K)))
    return pd.DataFrame(rows)


def plot(table):
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    draw_bars(ax, table, COLORS)
    ax.legend(
        [
            plt.Rectangle((0, 0), 1, 1, color=COLORS[b])
            for b in ("embeddings", "plus_chars")
        ],
        [
            f"Embeddings only ({LARGE_K} dimensions)",
            f"Embeddings + {len(CHARS)} characteristics",
        ],
        loc="upper left",
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_PRIMARY,
        handlelength=1.4,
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
        table[["label", "bar", "n_dimensions", "rv", "rv_se_quarters"]]
        .round(4)
        .to_string(index=False)
    )
