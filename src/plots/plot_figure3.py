"""Figure 3: variation in the portfolio holdings explained by the recommender systems.

Reproduces Figure 3 of Gabaix, Koijen, Richmond and Yogo (Section 6.1): the
share of the cross-sectional variance of the holdings explained by the RS-Binary,
RS-Ranks, RS-L-0 and RS-L-Min embeddings, for dimensions 4 to 128. The paper
averages the quarterly estimates over 2005Q1-2022Q4; this script averages the
quarters of a period of the report (--period: REPLICATION_QUARTERS, the
paper's, or UPDATE_QUARTERS, 2023Q1-2025Q4) for which all four models have
been estimated, the same windows as Figures 5, 6 and 9. The dashed lines are the
paper's curves, read from the vertices of its lines in the PDF. The style is
that of src/plots/style.py.

Reads DATA_DIR/embeddings/{model}/components/YYYYQn.parquet (written by
make_rs_embeddings.py). Writes, in FIGURE_DIR =
OUTPUT_DIR/figures/figure03_rs_variance_explained/:

    figure03_rs_variance_explained.png   the figure
    figure03_rs_variance_explained.pdf   the figure, vector
    figure03_rs_variance_explained.csv   the plotted values, with the paper's
                                         (interpolated at each dimension)

Usage, from the project root:

    uv run python src/plots/plot_figure3.py                   # the replication
    uv run python src/plots/plot_figure3.py --period update   # in <name>_update/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from embeddings.make_rs_embeddings import MODELS
from plots import style
from settings import PERIODS, config, in_period, output_name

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
# The colours of the paper's Figure 3.
COLORS = style.LINE_COLORS["figure03"]

# The paper's Figure 3 (2005Q1-2022Q4): the vertices (dimension, share of the
# variance explained) of its lines in the PDF of the paper (the figure is
# vector graphics), calibrated on the gridlines: within 0.001. The paper draws
# the lines from K = 1; the vertices skip some dimensions, and the paper's
# value between two vertices is on the straight segment that joins them.
# fmt: off
PAPER = {
    "rs_binary": (
        (1, 0.2320), (2, 0.3696), (3, 0.4070), (4, 0.4298), (5, 0.4496), (6, 0.4605),
        (7, 0.4703), (8, 0.4792), (9, 0.4874), (10, 0.4949), (11, 0.5014),
        (12, 0.5075), (14, 0.5184), (16, 0.5279), (18, 0.5364), (20, 0.5440),
        (22, 0.5509), (25, 0.5602), (28, 0.5686), (31, 0.5763), (35, 0.5857),
        (39, 0.5944), (43, 0.6024), (48, 0.6118), (54, 0.6221), (60, 0.6318),
        (67, 0.6423), (74, 0.6522), (82, 0.6627), (91, 0.6738), (100, 0.6843),
        (110, 0.6952), (121, 0.7065), (128, 0.7134),
    ),
    "rs_ranks": (
        (1, 0.2583), (2, 0.3655), (3, 0.4056), (4, 0.4316), (5, 0.4526), (6, 0.4649),
        (7, 0.4760), (8, 0.4854), (9, 0.4935), (10, 0.5010), (11, 0.5081),
        (13, 0.5210), (14, 0.5269), (15, 0.5323), (17, 0.5421), (19, 0.5508),
        (21, 0.5587), (23, 0.5659), (26, 0.5760), (29, 0.5852), (32, 0.5937),
        (36, 0.6042), (40, 0.6139), (44, 0.6229), (49, 0.6334), (54, 0.6432),
        (59, 0.6524), (65, 0.6627), (71, 0.6724), (78, 0.6831), (85, 0.6930),
        (93, 0.7037), (101, 0.7138), (110, 0.7244), (119, 0.7345), (128, 0.7439),
    ),
    "rs_l_0": (
        (1, 0.1071), (2, 0.1905), (3, 0.2138), (4, 0.2315), (5, 0.2466), (6, 0.2595),
        (7, 0.2707), (8, 0.2805), (9, 0.2896), (10, 0.2979), (11, 0.3055),
        (12, 0.3125), (14, 0.3254), (16, 0.3372), (18, 0.3482), (20, 0.3585),
        (22, 0.3682), (25, 0.3818), (28, 0.3947), (31, 0.4067), (34, 0.4182),
        (37, 0.4290), (41, 0.4427), (45, 0.4557), (49, 0.4679), (53, 0.4796),
        (58, 0.4934), (63, 0.5064), (68, 0.5189), (73, 0.5307), (79, 0.5442),
        (85, 0.5570), (91, 0.5692), (98, 0.5828), (105, 0.5956), (112, 0.6079),
        (120, 0.6212), (128, 0.6338),
    ),
    "rs_l_min": (
        (1, 0.4943), (2, 0.5986), (3, 0.6187), (4, 0.6353), (5, 0.6454), (6, 0.6534),
        (7, 0.6605), (8, 0.6667), (9, 0.6715), (11, 0.6799), (13, 0.6871),
        (15, 0.6936), (17, 0.6995), (20, 0.7075), (23, 0.7147), (26, 0.7213),
        (30, 0.7291), (34, 0.7362), (39, 0.7442), (44, 0.7515), (50, 0.7595),
        (57, 0.7681), (64, 0.7759), (72, 0.7841), (81, 0.7927), (91, 0.8014),
        (101, 0.8095), (112, 0.8178), (124, 0.8261), (128, 0.8287),
    ),
}
# fmt: on
PAPER_PERIOD = "2005-2022"


def paper_curve(model, dimensions):
    """The paper's share explained at each dimension, on its line."""
    k, value = np.array(PAPER[model]).T
    return np.interp(dimensions, k, value)


def load_components(embeddings_dir=EMBEDDINGS_DIR, models=MODELS, period="replication"):
    """Components of the quarters in the period (a key of PERIODS).

    Raises unless all models cover the same quarters of that period.
    """
    frames, quarters = [], {}
    for model in models:
        paths = sorted(Path(embeddings_dir).glob(f"{model}/components/*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No components for {model} in {embeddings_dir}")
        paths = [p for p in paths if in_period(p.stem, period)]
        if not paths:
            first, last = PERIODS[period]["quarters"]
            raise ValueError(
                f"No components for {model} in the {period} period "
                f"({first}-{last}, PERIODS in settings.py)"
            )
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


def figure_table(curves):
    """The averaged curves, with the paper's at the same dimensions."""
    table = curves.rename(columns=LABELS)
    for model in curves:
        table[f"Paper {LABELS[model]}"] = paper_curve(model, curves.index)
    return table


def plot(curves, quarters, period="replication"):
    fig, ax = style.new_figure("lines")
    for model in curves:
        k = np.array(PAPER[model])[:, 0]
        k = k[k >= curves.index.min()]
        style.paper_line(
            ax, k, 100 * paper_curve(model, k), COLORS[model], markers=False
        )
        style.our_line(
            ax, curves.index, 100 * curves[model], COLORS[model], markers=False
        )

    # Direct labels at the line ends (ours), nudged apart so they never overlap.
    last = curves.index.max()
    ends = 100 * curves.loc[last].to_numpy()
    style.end_labels(
        ax,
        last,
        ends,
        [f"{LABELS[m]}  {100 * curves.loc[last, m]:.0f}%" for m in curves],
        min_gap=5,
    )
    ax.set_xlim(0, last)
    ax.set_ylim(0, 100)
    ax.set_xticks([4, 16, 32, 48, 64, 80, 96, 112, 128])
    style.percent_axis(ax)
    style.style_axes(ax, baseline=True)
    style.axis_labels(ax, "Dimension of the embeddings", "Variance explained")
    # Legend in the vertical order of the line ends, top first.
    order = [list(curves)[j] for j in np.argsort(-ends)]
    style.line_legend(
        ax,
        {LABELS[m]: COLORS[m] for m in order},
        PAPER_PERIOD,
        loc="lower right",
        ours=style.ours_label(period),
    )
    span = quarters[0] if len(quarters) == 1 else f"{quarters[0]}-{quarters[-1]}"
    style.titles(
        fig,
        ax,
        "Variation in portfolio holdings explained by the recommender systems",
        f"S12 funds, average of {len(quarters)} quarterly estimates ({span})",
        kind="lines",
    )
    fig.subplots_adjust(right=0.84)
    return fig


def run(embeddings_dir=EMBEDDINGS_DIR, output_dir=None, period="replication"):
    """Draw the figure for the period (a key of PERIODS) in
    OUTPUT_DIR/figures/<name>/, where name is OUT_NAME with the suffix of the
    period."""
    name = output_name(OUT_NAME, period)
    if output_dir is None:
        output_dir = OUTPUT_DIR / "figures" / name
    components = load_components(embeddings_dir, period=period)
    quarters = sorted(components["label"].unique())
    curves = average_curves(components)
    style.save_figure(
        plot(curves, quarters, period),
        figure_table(curves),
        output_dir,
        name,
        index=True,
    )
    return curves, quarters


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--period", choices=tuple(PERIODS), default="replication")
    curves, quarters = run(period=parser.parse_args().period)
    print(f"Figure 3 from {len(quarters)} quarters ({', '.join(quarters)})")
    print((100 * curves.loc[[4, 10, 128]]).round(1).rename(columns=LABELS))
