"""Figure 3: variation in the portfolio holdings explained by the recommender systems.

Reproduces Figure 3 of Gabaix, Koijen, Richmond and Yogo (Section 6.1): the
share of the cross-sectional variance of the holdings explained by the RS-Binary,
RS-Ranks, RS-L-0 and RS-L-Min embeddings, for dimensions 4 to 128. The paper
averages the quarterly estimates over 2005Q1-2022Q4; this script averages every
quarter for which all four models have been estimated.

Reads DATA_DIR/embeddings/{model}/components/YYYYQn.parquet (written by
make_rs_embeddings.py). Writes, in FIGURE_DIR =
OUTPUT_DIR/figures/figure03_rs_variance_explained/:

    figure03_rs_variance_explained.png   the figure
    figure03_rs_variance_explained.pdf   the figure, vector
    figure03_rs_variance_explained.csv   the plotted values

Usage, from the project root:

    uv run python src/embeddings/plot_figure3.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from embeddings.make_rs_embeddings import MODELS
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
# The folder of the figure in OUTPUT_DIR/figures/ and the stem of its files.
OUT_NAME = "figure03_rs_variance_explained"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME

MIN_DIMENSION = 4
LABELS = {
    "rs_binary": "RS-Binary",
    "rs_ranks": "RS-Ranks",
    "rs_l_0": "RS-L-0",
    "rs_l_min": "RS-L-Min",
}
# Same colors as Figure 3 of the paper: Binary blue, Ranks red, zero-filled
# (RS-L-0) orange, min-filled (RS-L-Min) green.
COLORS = {
    "rs_binary": "#3a75af",
    "rs_ranks": "#c53932",
    "rs_l_0": "#ef8636",
    "rs_l_min": "#519e3e",
}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def load_components(embeddings_dir=EMBEDDINGS_DIR, models=MODELS):
    """Components of every quarter, raising unless all models cover the same ones."""
    frames, quarters = [], {}
    for model in models:
        paths = sorted(Path(embeddings_dir).glob(f"{model}/components/*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No components for {model} in {embeddings_dir}")
        quarters[model] = [p.stem for p in paths]
        for path in paths:
            frames.append(pd.read_parquet(path).assign(model=model, label=path.stem))
    if len({tuple(q) for q in quarters.values()}) != 1:
        raise ValueError(f"Models cover different quarters: {quarters}")
    return pd.concat(frames, ignore_index=True)


def average_curves(components, min_dimension=MIN_DIMENSION):
    """Average cumulative explained variance by model and dimension."""
    keep = components[components["k"] >= min_dimension]
    curves = (
        keep.groupby(["model", "k"])["cumulative_explained_variance"]
        .mean()
        .unstack("model")
    )
    curves.index.name = "dimension"
    return curves[[m for m in MODELS if m in curves]]


def _spread(values, min_gap):
    """Shift label positions apart by at least min_gap, keeping their order."""
    order = np.argsort(values)
    placed = np.asarray(values, dtype=float)[order]
    for j in range(1, len(placed)):
        placed[j] = max(placed[j], placed[j - 1] + min_gap)
    shift = (placed - np.asarray(values)[order]).mean() / 2
    out = np.empty_like(placed)
    out[order] = placed - shift
    return out


def plot(curves, quarters):
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    for model in curves:
        ax.plot(
            curves.index,
            100 * curves[model],
            color=COLORS[model],
            linewidth=1.6,
            label=LABELS[model],
            solid_capstyle="round",
        )

    # Direct labels at the line ends, nudged apart so they never overlap.
    last = curves.index.max()
    ends = 100 * curves.loc[last].to_numpy()
    for model, y in zip(curves, _spread(ends, min_gap=5)):
        ax.annotate(
            f"{LABELS[model]}  {100 * curves.loc[last, model]:.0f}%",
            xy=(last, y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT_PRIMARY,
        )

    ax.set_xlim(0, last)
    ax.set_ylim(0, 100)
    ax.set_xticks([4, 16, 32, 48, 64, 80, 96, 112, 128])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Dimension of the embeddings", color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("Variance explained", color=TEXT_SECONDARY, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    # Legend in the vertical order of the line ends, top first.
    handles, labels = ax.get_legend_handles_labels()
    order = np.argsort(-ends)
    ax.legend(
        [handles[j] for j in order],
        [labels[j] for j in order],
        loc="lower right",
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_PRIMARY,
        handlelength=1.6,
    )

    span = quarters[0] if len(quarters) == 1 else f"{quarters[0]}–{quarters[-1]}"
    fig.suptitle(
        "Variation in portfolio holdings explained by the recommender systems",
        x=0.06,
        ha="left",
        fontsize=11,
        color=TEXT_PRIMARY,
    )
    ax.set_title(
        f"S12 funds, average of {len(quarters)} quarterly estimates ({span})",
        loc="left",
        fontsize=9,
        color=TEXT_SECONDARY,
    )
    fig.subplots_adjust(left=0.08, right=0.84, top=0.86, bottom=0.12)
    return fig


def run(embeddings_dir=EMBEDDINGS_DIR, output_dir=FIGURE_DIR):
    components = load_components(embeddings_dir)
    quarters = sorted(components["label"].unique())
    curves = average_curves(components)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    curves.rename(columns=LABELS).to_csv(output_dir / f"{OUT_NAME}.csv")
    fig = plot(curves, quarters)
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"{OUT_NAME}.{ext}")
    plt.close(fig)
    return curves, quarters


if __name__ == "__main__":
    curves, quarters = run()
    print(f"Figure 3 from {len(quarters)} quarters ({', '.join(quarters)})")
    print((100 * curves.loc[[4, 10, 128]]).round(1).rename(columns=LABELS))
