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
The short dark marks are the paper's values, read from the coordinates of its
bars in the PDF. The style is that of src/plots/style.py.

Reads DATA_DIR/benchmarks/return_comovement/summary/results.parquet. Writes,
in FIGURE_DIR = OUTPUT_DIR/figures/figure10_return_comovement_emb_plus_chars/:

    figure10_return_comovement_emb_plus_chars.{png,pdf,csv}

Usage, from the project root:

    uv run python src/plots/plot_figure10.py        # the replication
    uv run python src/plots/plot_figure10.py --period update   # in <name>_update/
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from benchmarks.return_comovement import LABELS, LARGE_K, OUT_DIR
from plots import style
from plots.plot_figure9 import (
    BARS,
    PAPER_PERIOD,
    WINDOW,
    Y_LABEL,
    load_results,
    period_note,
    subtitle,
)
from settings import PERIODS, config, output_name

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure10_return_comovement_emb_plus_chars"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME

SINGLE = ("placebo", "beta", "chars")
# The paper's Figure 10 (2005Q1-2022Q4), read from the coordinates of its bars
# in the PDF of the paper, calibrated on the gridlines: within 0.0001. The
# embeddings-only bars are the large ones of Figure 9.
PAPER = {
    ("placebo", "single"): -0.0041,
    ("beta", "single"): 0.0204,
    ("chars", "single"): 0.0531,
    ("rs_binary", "embeddings"): 0.0303,
    ("rs_binary", "plus_chars"): 0.0607,
    ("rs_ranks", "embeddings"): 0.0286,
    ("rs_ranks", "plus_chars"): 0.0607,
    ("rs_l_0", "embeddings"): 0.0182,
    ("rs_l_0", "plus_chars"): 0.0561,
    ("rs_l_min", "embeddings"): 0.0349,
    ("rs_l_min", "plus_chars"): 0.0628,
    ("rs_l", "embeddings"): 0.0329,
    ("rs_l", "plus_chars"): 0.0615,
    ("word2vec", "embeddings"): 0.0269,
    ("word2vec", "plus_chars"): 0.0581,
}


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
    fig, ax = style.new_figure("bars")
    style.draw_bars(ax, drawn, "rc", "bar", LABELS, se="rc_se")
    style.axis_labels(ax, ylabel=Y_LABEL)
    style.bar_legend(
        ax,
        ("embeddings", "plus_chars"),
        (
            f"Embeddings only ({LARGE_K} dimensions)",
            "Embeddings + 6 characteristics",
        ),
        PAPER_PERIOD,
    )
    style.titles(
        fig,
        ax,
        "Return comovement benchmark: embeddings combined with characteristics",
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
    print(f"Figure 10, {period_note(table)}")
    print(
        table[["label", "bar", "n_dimensions", "drawn", "rc", "rc_se", "paper_approx"]]
        .round(4)
        .to_string(index=False)
    )
