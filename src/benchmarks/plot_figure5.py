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
The short dark marks are the paper's values (2005Q1-2022Q4), measured from the
pixels of its figure (approximate).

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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

# The paper's Figure 5 (2005Q1-2022Q4), measured from the pixels of the bars
# in the figure rendered at 300 dpi (0.1 = 102.5 pixels): within about 0.002.
# The placebo bar is slightly below zero. RS-L and Word2Vec are drawn once
# their embeddings are saved.
PAPER = {
    ("placebo", "single"): -0.005,
    ("beta", "single"): 0.010,
    ("chars", "single"): 0.154,
    ("rs_binary", "base"): 0.298,
    ("rs_binary", "large"): 0.627,
    ("rs_ranks", "base"): 0.416,
    ("rs_ranks", "large"): 0.631,
    ("rs_l_0", "base"): 0.364,
    ("rs_l_0", "large"): 0.488,
    ("rs_l_min", "base"): 0.504,
    ("rs_l_min", "large"): 0.662,
    ("rs_l", "base"): 0.545,
    ("rs_l", "large"): 0.598,
    ("word2vec", "base"): 0.313,
    ("word2vec", "large"): 0.570,
}

# The colours of the paper's figures: blue (single bars), red (base), green
# (large), and the text and grid inks of the other figure scripts.
COLORS = {"single": "#0000ff", "base": "#ff0000", "large": "#008000"}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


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


def missing_note(table):
    """Subtitle note naming the models of BARS left out, or "" if none is."""
    missing = [ALL_LABELS[m] for m in BARS if m not in set(table["model"])]
    if not missing:
        return ""
    if len(missing) == 1:
        return f" {missing[0]} is not estimated."
    return f" {', '.join(missing[:-1])} and {missing[-1]} are not estimated."


def period_note(table):
    first, last = table["first_quarter"].iloc[0], table["last_quarter"].iloc[0]
    n = int(table["n_quarters"].iloc[0])
    span = first if first == last else f"{first}-{last}"
    return f"{span} ({n} quarter{'s' if n > 1 else ''})"


def whisker_note(table):
    if int(table["n_quarters"].iloc[0]) > 1:
        return " Whiskers: 95% intervals across quarters."
    return ""


def draw_bars(ax, table, colors):
    """Grouped bars, one group per model; returns the group centers."""
    width = 0.38
    models = list(dict.fromkeys(table["model"]))
    centers = np.arange(len(models))
    for j, model in enumerate(models):
        bars = table[table["model"].eq(model)]
        offsets = [0.0] if len(bars) == 1 else [-width / 2 - 0.01, width / 2 + 0.01]
        for offset, (_, row) in zip(offsets, bars.iterrows()):
            x = centers[j] + offset
            ax.bar(x, row["rv"], width, color=colors[row["bar"]], linewidth=0)
            if np.isfinite(row["paper_approx"]):
                ax.hlines(
                    row["paper_approx"],
                    x - width * 0.42,
                    x + width * 0.42,
                    color=TEXT_PRIMARY,
                    linewidth=1.6,
                    zorder=3,
                )
            if row["n_quarters"] > 1 and np.isfinite(row["rv_se_quarters"]):
                ax.errorbar(
                    x,
                    row["rv"],
                    yerr=1.96 * row["rv_se_quarters"],
                    fmt="none",
                    ecolor=TEXT_SECONDARY,
                    elinewidth=0.8,
                    capsize=0,
                )
    ax.set_xticks(centers, [ALL_LABELS[m] for m in models])
    ax.set_xlim(-0.6, len(models) - 0.4)
    se = table["rv_se_quarters"].where(table["n_quarters"] > 1, 0).fillna(0)
    low = np.nanmin(np.concatenate([table["rv"], table["paper_approx"].dropna()]))
    top = np.nanmax(
        np.concatenate([table["rv"] + 1.96 * se, table["paper_approx"].dropna()])
    )
    ax.set_ylim(min(-0.02, low - 0.02), top * 1.12)
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_ylabel("RV benchmark (out-of-sample R²)", color=TEXT_SECONDARY, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    for label in ax.get_xticklabels():
        label.set_color(TEXT_PRIMARY)


def legend(ax, colors, bars, labels):
    """Legend of the bar colours and of the paper's marks."""
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[b]) for b in bars]
    handles.append(plt.Line2D([], [], color=TEXT_PRIMARY, linewidth=1.6))
    # Placebo, Beta and Chars are named by their x labels: no legend entry.
    ax.legend(
        handles,
        [*labels, "Paper, 2005-2022 (approx.)"],
        loc="upper left",
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_PRIMARY,
        handlelength=1.4,
    )


def finish(fig, ax, table, title):
    fig.suptitle(title, x=0.07, ha="left", fontsize=11, color=TEXT_PRIMARY)
    ax.set_title(
        f"S12 funds, {period_note(table)}.{whisker_note(table)}{missing_note(table)}",
        loc="left",
        fontsize=8.5,
        color=TEXT_SECONDARY,
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.85, bottom=0.1)


def plot(table):
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    draw_bars(ax, table, COLORS)
    legend(
        ax,
        COLORS,
        ("base", "large"),
        (f"Base ({BASE_K} dimensions)", f"Large ({LARGE_K})"),
    )
    finish(
        fig,
        ax,
        table,
        "Relative valuation benchmark: valuations explained by embeddings",
    )
    return fig


def save(table, fig, output_dir, name):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / f"{name}.csv", index=False)
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"{name}.{ext}")
    plt.close(fig)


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
    print(f"Figure 5, {period_note(table)}")
    print(
        table[["label", "bar", "n_dimensions", "rv", "rv_se_quarters", "paper_approx"]]
        .round(4)
        .to_string(index=False)
    )
