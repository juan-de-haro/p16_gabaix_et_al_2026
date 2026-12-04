"""Figure 7: text-based embeddings in the relative valuation benchmark, 2022Q4.

Reproduces Figure 7 of Gabaix, Koijen, Richmond and Yogo (Section 7.1) from the
text-based run of run_relative_valuation.py (--text): the bars of Figure 5 plus
Cohere and OpenAI, every one from the single cross section of
PAPER_CROSS_SECTION_QUARTER (2022Q4), not the mean over quarters of Figure 5,
because the text-based embeddings are current snapshots. Each embedding model
is drawn at the base dimension (4) and the large one (10); the text vectors are
reduced to those dimensions first (run_relative_valuation.reduce_text): OpenAI
as in the paper, Cohere by principal components where the paper uses UMAP.
Placebo, Beta and Chars are single bars, the placebo at the base dimension.
A model with no results (RS-L and Word2Vec, until they are estimated) is left
out, with a warning, and the subtitle names it. With one quarter there are no
whiskers. The short dark marks are the paper's values, read from the
coordinates of its bars in the PDF. The diagnostic OpenAI (PCA) model is in
the run's results, not in the figure.

Reads DATA_DIR/benchmarks/relative_valuation/results/text_2022Q4.parquet.
Writes, in FIGURE_DIR = OUTPUT_DIR/figures/figure07_relative_valuation_text/:

    figure07_relative_valuation_text.png   the figure
    figure07_relative_valuation_text.pdf   the figure, vector
    figure07_relative_valuation_text.csv   the plotted values, with the paper's

Usage, from the project root:

    uv run python src/benchmarks/plot_figure7.py
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import plot_style as style
from benchmarks.plot_figure5 import ALL_LABELS, BARS, SINGLE, draw_bars, subtitle
from benchmarks.relative_valuation.run_relative_valuation import (
    BASE_K,
    LARGE_K,
    OUT_DIR,
    check_text_quarter,
    output_path,
    text_stem,
)
from settings import PAPER_CROSS_SECTION_QUARTER, config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure07_relative_valuation_text"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME

# The bars of the paper's figure, in its order: those of Figure 5, then the
# text-based embeddings.
TEXT_BARS = ("cohere", "openai")
FIGURE_BARS = (*BARS, *TEXT_BARS)
LABELS = {**ALL_LABELS, "cohere": "Cohere", "openai": "OpenAI"}

# The paper's Figure 7 (2022Q4), read from the coordinates of its bars in the
# PDF of the paper (the figure is vector graphics), calibrated on the
# gridlines: within 0.0005. The placebo bar is just below zero.
PAPER = {
    ("placebo", "single"): -0.0008,
    ("beta", "single"): 0.0175,
    ("chars", "single"): 0.1099,
    ("rs_binary", "base"): 0.4366,
    ("rs_binary", "large"): 0.6924,
    ("rs_ranks", "base"): 0.4294,
    ("rs_ranks", "large"): 0.6603,
    ("rs_l_0", "base"): 0.3897,
    ("rs_l_0", "large"): 0.6137,
    ("rs_l_min", "base"): 0.5746,
    ("rs_l_min", "large"): 0.7332,
    ("rs_l", "base"): 0.6201,
    ("rs_l", "large"): 0.6402,
    ("word2vec", "base"): 0.3565,
    ("word2vec", "large"): 0.5105,
    ("cohere", "base"): 0.1255,
    ("cohere", "large"): 0.1100,
    ("openai", "base"): 0.0370,
    ("openai", "large"): 0.0603,
}
PAPER_PERIOD = "2022Q4"


def load_results(quarter=PAPER_CROSS_SECTION_QUARTER, out_dir=OUT_DIR):
    path = output_path("results", text_stem(quarter), out_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No text-based relative valuation results at {path}: run "
            "src/benchmarks/relative_valuation/run_relative_valuation.py --text"
        )
    return pd.read_parquet(path)


def figure_table(results, quarter=PAPER_CROSS_SECTION_QUARTER):
    """One row per bar of the figure, with the paper's value.

    A model of FIGURE_BARS with no result is left out, with a warning.
    """
    results = results[results["spec"].eq("embeddings")]
    missing = [m for m in FIGURE_BARS if not results["model"].eq(m).any()]
    if missing:
        warnings.warn(
            "No results for "
            + ", ".join(LABELS[m] for m in missing)
            + ": left out of Figure 7",
            stacklevel=2,
        )
    rows = []
    for model in FIGURE_BARS:
        if model in missing:
            continue
        if model in SINGLE:
            bars = [("single", BASE_K if model == "placebo" else None)]
        else:
            bars = [("base", BASE_K), ("large", LARGE_K)]
        for bar, k in bars:
            match = results[results["model"].eq(model)]
            if k is not None:
                match = match[match["n_dimensions"].eq(k)]
            if len(match) != 1:
                raise ValueError(f"Expected one result for {model} K={k}")
            row = match.iloc[0]
            rows.append(
                {
                    "model": model,
                    "label": LABELS[model],
                    "bar": bar,
                    "n_dimensions": int(row["n_dimensions"]),
                    "rv": row["rv"],
                    "rv_se_quarters": np.nan,
                    "n_quarters": 1,
                    "first_quarter": quarter,
                    "last_quarter": quarter,
                    "alpha": row["alpha"],
                    "n_test": int(row["n_test"]),
                    "paper_approx": PAPER.get((model, bar), np.nan),
                }
            )
    return pd.DataFrame(rows)


def plot(table):
    fig, ax = style.new_figure("wide_bars")
    draw_bars(ax, table, LABELS)
    style.bar_legend(
        ax,
        ("base", "large"),
        (f"Base ({BASE_K} dimensions)", f"Large ({LARGE_K})"),
        PAPER_PERIOD,
    )
    style.titles(
        fig,
        ax,
        "Relative valuation benchmark: text-based embeddings",
        subtitle(
            table,
            FIGURE_BARS,
            extra=" Cohere reduced by PCA (the paper uses UMAP).",
            labels=LABELS,
        ),
        kind="wide_bars",
    )
    return fig


def run(quarter=PAPER_CROSS_SECTION_QUARTER, out_dir=OUT_DIR, output_dir=FIGURE_DIR):
    check_text_quarter(quarter)
    table = figure_table(load_results(quarter, out_dir), quarter)
    table.insert(0, "quarter", quarter)
    style.save_figure(plot(table), table, output_dir, OUT_NAME)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.parse_args()
    table = run()
    print(f"Figure 7, {PAPER_CROSS_SECTION_QUARTER}")
    print(
        table[["label", "bar", "n_dimensions", "rv", "paper_approx"]]
        .round(4)
        .to_string(index=False)
    )
