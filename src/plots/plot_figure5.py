"""Figure 5: the relative valuation benchmark, base and large models.

Reproduces Figure 5 of Gabaix, Koijen, Richmond and Yogo (Section 7.1) from the
summary of run_relative_valuation.py: the RV score (eq. 15), the out-of-sample
R2 of the valuation residual of eq. (13) on the embeddings of the same quarter,
averaged over the quarters of the paper's window (2005Q1-2022Q4 within the
sample). Each embedding model is drawn at the base dimension (4, the number of
characteristics) and the large one (10). Beta and the characteristics have a
single dimension count, so a single bar, as in the paper; so does the placebo,
drawn at the base dimension. These three bars take the paper's third colour.
A model missing from the summary (RS-L and Word2Vec, until they are estimated)
is left out, with a warning, and the subtitle names it. With more than one
quarter, the whiskers are +/- 1.96 standard errors of the mean over quarters.
The short dark marks are the paper's values (2005Q1-2022Q4), read from the
coordinates of its bars in the PDF. The style is that of src/plot_style.py.

Reads DATA_DIR/benchmarks/relative_valuation/summary/results.parquet. Writes,
in FIGURE_DIR = OUTPUT_DIR/figures/figure05_relative_valuation/:

    figure05_relative_valuation.png   the figure
    figure05_relative_valuation.pdf   the figure, vector
    figure05_relative_valuation.csv   the plotted values, with the paper's

Usage, from the project root:

    uv run python src/benchmarks/plot_figure5.py
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import plot_style as style
from benchmarks.relative_valuation.run_relative_valuation import (
    BASE_K,
    LABELS,
    LARGE_K,
    OUT_DIR,
    summary_path,
)
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure05_relative_valuation"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME
WINDOW = "paper"

# The bars of the paper's figure, in its order. RS-L and Word2Vec have no
# embeddings yet; they are drawn once the summary has them.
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
ALL_LABELS = {**LABELS, "rs_l": "RS-L", "word2vec": "W2V"}
SINGLE = ("placebo", "beta", "chars")

# The paper's Figure 5 (2005Q1-2022Q4), read from the coordinates of its bars in
# the PDF of the paper (the figure is vector graphics), calibrated on the
# gridlines: within 0.0005. The placebo bar is slightly below zero. RS-L and
# Word2Vec are drawn once their embeddings are saved.
PAPER = {
    ("placebo", "single"): -0.0053,
    ("beta", "single"): 0.0112,
    ("chars", "single"): 0.1549,
    ("rs_binary", "base"): 0.3004,
    ("rs_binary", "large"): 0.6278,
    ("rs_ranks", "base"): 0.4171,
    ("rs_ranks", "large"): 0.6314,
    ("rs_l_0", "base"): 0.3651,
    ("rs_l_0", "large"): 0.4887,
    ("rs_l_min", "base"): 0.5047,
    ("rs_l_min", "large"): 0.6620,
    ("rs_l", "base"): 0.5457,
    ("rs_l", "large"): 0.5984,
    ("word2vec", "base"): 0.3136,
    ("word2vec", "large"): 0.5708,
}
PAPER_PERIOD = "2005-2022"
Y_LABEL = "RV benchmark (out-of-sample R²)"


def load_results(out_dir=OUT_DIR, window=WINDOW):
    path = summary_path("results", out_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No benchmark summary at {path}: run "
            "src/benchmarks/relative_valuation/run_relative_valuation.py --summary"
        )
    results = pd.read_parquet(path)
    results = results[results["window"].eq(window)]
    if results.empty:
        raise ValueError(
            f"The summary has no {window!r} window: no scored quarter is in the "
            "paper's sample period (PAPER_SAMPLE_QUARTERS)"
        )
    return results


def missing_models(results):
    """Models of BARS with no result, warned about once."""
    missing = [m for m in BARS if not results["model"].eq(m).any()]
    if missing:
        warnings.warn(
            "No results for "
            + ", ".join(ALL_LABELS[m] for m in missing)
            + ": left out of the figure",
            stacklevel=3,
        )
    return missing


def one_result(results, model, spec, k=None):
    match = results[results["model"].eq(model) & results["spec"].eq(spec)]
    if k is not None:
        match = match[match["n_dimensions"].eq(k)]
    if len(match) != 1:
        raise ValueError(f"Expected one result for {model} {spec} K={k}")
    return match.iloc[0]


def bar_row(model, bar, row, paper=PAPER):
    return {
        "model": model,
        "label": ALL_LABELS[model],
        "bar": bar,
        "spec": row["spec"],
        "n_dimensions": int(row["n_dimensions"]),
        "rv": row["rv"],
        "rv_se_quarters": row["rv_se_quarters"],
        "n_quarters": int(row["n_quarters"]),
        "first_quarter": row["first_quarter"],
        "last_quarter": row["last_quarter"],
        "paper_approx": paper.get((model, bar), np.nan),
    }


def figure_table(results):
    """One row per bar of the figure."""
    missing = missing_models(results)
    rows = []
    for model in BARS:
        if model in missing:
            continue
        if model in SINGLE:
            k = BASE_K if model == "placebo" else None
            rows.append(
                bar_row(model, "single", one_result(results, model, "embeddings", k))
            )
            continue
        for bar, k in (("base", BASE_K), ("large", LARGE_K)):
            rows.append(
                bar_row(model, bar, one_result(results, model, "embeddings", k))
            )
    return pd.DataFrame(rows)


def missing_note(table, bars=BARS, labels=ALL_LABELS):
    """Subtitle note naming the models of bars left out, or "" if none is."""
    return style.missing_note(labels[m] for m in bars if m not in set(table["model"]))


def period_note(table):
    first, last = table["first_quarter"].iloc[0], table["last_quarter"].iloc[0]
    n = int(table["n_quarters"].iloc[0])
    span = first if first == last else f"{first}-{last}"
    return f"{span} ({n} quarter{'s' if n > 1 else ''})"


def whisker_note(table):
    if int(table["n_quarters"].iloc[0]) > 1:
        return " Whiskers: 95% intervals across quarters."
    return ""


def draw_bars(ax, table, labels=ALL_LABELS):
    """The bars of the table, with whiskers across quarters if there are
    several, and the paper's marks."""
    se = table["rv_se_quarters"].where(table["n_quarters"] > 1)
    table = table.assign(rv_se_drawn=se)
    centers = style.draw_bars(ax, table, "rv", "bar", labels, se="rv_se_drawn")
    style.axis_labels(ax, ylabel=Y_LABEL)
    return centers


def subtitle(table, bars=BARS, extra="", labels=ALL_LABELS):
    return (
        f"S12 funds, {period_note(table)}.{whisker_note(table)}"
        f"{missing_note(table, bars, labels)}{extra}"
    )


def plot(table):
    fig, ax = style.new_figure("bars")
    draw_bars(ax, table)
    style.bar_legend(
        ax,
        ("base", "large"),
        (f"Base ({BASE_K} dimensions)", f"Large ({LARGE_K})"),
        PAPER_PERIOD,
    )
    style.titles(
        fig,
        ax,
        "Relative valuation benchmark: valuations explained by embeddings",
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
    print(f"Figure 5, {period_note(table)}")
    print(
        table[["label", "bar", "n_dimensions", "rv", "rv_se_quarters", "paper_approx"]]
        .round(4)
        .to_string(index=False)
    )
