"""Figure 5: the relative valuation benchmark, base and large models.

Reproduces Figure 5 of Gabaix, Koijen, Richmond and Yogo (Section 7.1) from the
summary of run_relative_valuation.py: the RV score (eq. 15), the out-of-sample
R2 of the valuation residual of eq. (13) on the embeddings of the same quarter,
averaged over the quarters of the paper's window (2005Q1-2022Q4 within the
sample). Each embedding model is drawn at the base dimension (4, the number of
characteristics) and the large one (10). Beta and the characteristics have a
single dimension count, so a single bar, as in the paper; so does the placebo,
drawn at the base dimension. These three bars take the paper's third colour.
A bar with no result in the summary is left out, with a warning, and the
subtitle names it, if the summary's metadata reports it as left out: RS-L and
Word2Vec until they are estimated, or one K of a model that was not scored in
every quarter (its other K is still drawn). A bar missing without that report,
or a duplicate, raises (src/plots/relative_valuation_bars.py). With more than one
quarter, the whiskers are +/- 1.96 standard errors of the mean over quarters.
The short dark marks are the paper's values (2005Q1-2022Q4), read from the
coordinates of its bars in the PDF. The style is that of src/plots/style.py.

Reads DATA_DIR/benchmarks/relative_valuation/summary/{results.parquet,
metadata.json}. Writes,
in FIGURE_DIR = OUTPUT_DIR/figures/figure05_relative_valuation/:

    figure05_relative_valuation.png   the figure
    figure05_relative_valuation.pdf   the figure, vector
    figure05_relative_valuation.csv   the plotted values, with the paper's

Usage, from the project root:

    uv run python src/plots/plot_figure5.py         # the replication
    uv run python src/plots/plot_figure5.py --period update   # in <name>_update/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from benchmarks.relative_valuation.run_relative_valuation import (
    BASE_K,
    LABELS,
    LARGE_K,
    OUT_DIR,
    summary_metadata_path,
    summary_path,
)
from plots import style
from plots.relative_valuation_bars import (
    Bar,
    check_common,
    omitted_labels,
    select,
)
from plots.relative_valuation_bars import load_left_out as read_left_out
from settings import PERIODS, config, output_name

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure05_relative_valuation"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME
# The period drawn by default (PERIODS in settings.py), the window of the
# summary of the same name.
WINDOW = "replication"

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
# How the notes name a bar of a model whose other bar is drawn.
PARTS = {"base": f"K = {BASE_K}", "large": f"K = {LARGE_K}"}
# The bars of the figure table must share these: the same quarters.
PERIOD_COLUMNS = ("first_quarter", "last_quarter", "n_quarters")


def base_and_large_bars(models):
    """The bars of Figures 5 and 7: placebo (at the base K), Beta and Chars
    single, every other model at the base and the large K."""
    bars = []
    for model in models:
        if model in SINGLE:
            k = BASE_K if model == "placebo" else None
            bars.append(Bar(model, "single", "embeddings", k))
        else:
            bars.append(Bar(model, "base", "embeddings", BASE_K))
            bars.append(Bar(model, "large", "embeddings", LARGE_K))
    return tuple(bars)


FIGURE_BARS = base_and_large_bars(BARS)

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
            "period (PERIODS in settings.py)"
        )
    return results


def load_left_out(out_dir=OUT_DIR, window=WINDOW):
    """The results the summary left out in the window (load_left_out of
    relative_valuation_bars.py)."""
    return read_left_out(summary_metadata_path(out_dir), window)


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


def summary_table(results, left_out, bars, paper, figure):
    """One row per bar of a figure on the summary (Figures 5 and 6), the bars
    left out excepted (select of relative_valuation_bars.py)."""
    found = select(results, bars, left_out or {}, ALL_LABELS, PARTS, figure)
    table = pd.DataFrame([bar_row(b.model, b.bar, row, paper) for b, row in found])
    check_common(table, PERIOD_COLUMNS, figure)
    return table


def figure_table(results, left_out=None):
    """One row per bar of the figure. left_out (load_left_out) lists the
    results that may be missing; without it, every bar must have a result."""
    return summary_table(results, left_out, FIGURE_BARS, PAPER, "Figure 5")


def missing_note(table, bars=FIGURE_BARS, labels=ALL_LABELS, parts=PARTS):
    """Subtitle note naming the bars left out, or "" if none is."""
    return style.missing_note(omitted_labels(table, bars, labels, parts))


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


def subtitle(table, bars=FIGURE_BARS, extra="", labels=ALL_LABELS, parts=PARTS):
    return (
        f"S12 funds, {period_note(table)}.{whisker_note(table)}"
        f"{missing_note(table, bars, labels, parts)}{extra}"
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
    print(f"Figure 5, {period_note(table)}")
    print(
        table[["label", "bar", "n_dimensions", "rv", "rv_se_quarters", "paper_approx"]]
        .round(4)
        .to_string(index=False)
    )
