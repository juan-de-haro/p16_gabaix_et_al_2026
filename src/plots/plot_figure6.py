"""Figure 6: the relative valuation benchmark, embeddings plus characteristics.

Reproduces Figure 6 of Gabaix, Koijen, Richmond and Yogo (Section 7.1) from the
summary of run_relative_valuation.py. For each large (10-dimensional) embedding
model, the first bar repeats its RV of Figure 5 and the second is the RV of the
combined model, its embeddings and the four characteristics in one ridge
regression (`spec` = `plus_chars`). Placebo, Beta and Chars are single bars, as
in the paper: the placebo at 10 dimensions, Beta and Chars alone. Bars with no
result are left out, with a warning, and the subtitle names them, if the
summary's metadata reports them as left out (RS-L and Word2Vec, until they are
estimated at K = 10); otherwise they raise, as in Figure 5. With more than
one quarter, the whiskers are +/- 1.96 standard errors of the mean over
quarters. The short dark marks are the paper's values (2005Q1-2022Q4), read
from the coordinates of its bars in the PDF. The style is that of
src/plots/style.py.

Reads DATA_DIR/benchmarks/relative_valuation/summary/{results.parquet,
metadata.json}. Writes,
in FIGURE_DIR = OUTPUT_DIR/figures/figure06_relative_valuation_emb_plus_chars/:

    figure06_relative_valuation_emb_plus_chars.{png,pdf,csv}

Usage, from the project root:

    uv run python src/plots/plot_figure6.py         # the replication
    uv run python src/plots/plot_figure6.py --period update   # in <name>_update/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.relative_valuation.relative_valuation import CHARS
from benchmarks.relative_valuation.run_relative_valuation import LARGE_K, OUT_DIR
from plots import style
from plots.plot_figure5 import (
    BARS,
    PAPER_PERIOD,
    SINGLE,
    WINDOW,
    draw_bars,
    load_left_out,
    load_results,
    period_note,
    subtitle,
    summary_table,
)
from plots.relative_valuation_bars import Bar
from settings import PERIODS, config, output_name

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


# How the notes name a bar of a model whose other bar is drawn.
PARTS = {"embeddings": "alone", "plus_chars": "with chars"}


def figure_bars(models=BARS):
    """Placebo (at the large K), Beta and Chars single; every other model at
    the large K, alone and with the characteristics."""
    bars = []
    for model in models:
        if model in SINGLE:
            k = LARGE_K if model == "placebo" else None
            bars.append(Bar(model, "single", "embeddings", k))
        else:
            for spec in ("embeddings", "plus_chars"):
                bars.append(Bar(model, spec, spec, LARGE_K))
    return tuple(bars)


FIGURE_BARS = figure_bars()


def figure_table(results, left_out=None):
    """One row per bar of the figure. left_out (load_left_out) lists the
    results that may be missing; without it, every bar must have a result."""
    return summary_table(results, left_out, FIGURE_BARS, PAPER, "Figure 6")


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
        subtitle(table, FIGURE_BARS, parts=PARTS),
    )
    return fig


def run(out_dir=OUT_DIR, output_dir=None, period=WINDOW):
    """Draw the figure for the period (a key of PERIODS), from the window of
    the same name of the summary, in OUTPUT_DIR/figures/<name>/, where name is
    OUT_NAME with the suffix of the period."""
    name = output_name(OUT_NAME, period)
    if output_dir is None:
        output_dir = OUTPUT_DIR / "figures" / name
    table = figure_table(load_results(out_dir, period), load_left_out(out_dir, period))
    table.insert(0, "window", period)
    style.save_figure(plot(table), table, output_dir, name)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--period", choices=tuple(PERIODS), default=WINDOW)
    args = parser.parse_args()
    table = run(period=args.period)
    print(f"Figure 6, {period_note(table)}")
    print(
        table[["label", "bar", "n_dimensions", "rv", "rv_se_quarters", "paper_approx"]]
        .round(4)
        .to_string(index=False)
    )
