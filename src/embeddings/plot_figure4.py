"""Figure 4: variation explained by holdings, characteristics and text embeddings.

Reproduces Figure 4 of Gabaix, Koijen, Richmond and Yogo (Section 6.2, eqs.
20-23). Five ways to characterize firms each give K = 1..128 factors per firm:

    Holdings-based  RS-Ranks asset embeddings (already principal components)
    JKP             first K principal components of the 153 JKP characteristics,
                    each converted to a cross-sectional percentile rank in
                    [-1, 1] (footnote 12); a missing value is set to 0
    Cohere          first K principal components of the 1,024-dim Cohere vectors
    OpenAI          first K principal components of the 3,072-dim OpenAI vectors
    Placebo         first K random N(0, 1) placebo embeddings

Each panel regresses one data set on the first K factors of each method, with an
intercept, and reports the pooled R^2:

    Panel A  holdings h_ia (percentile rank within the investor, 0 if not held),
             one regression per investor across firms, eqs. (20)-(21)
    Panel B  the 153 rank-normalized JKP characteristics, eqs. (22)-(23)
    Panel C  the Cohere vectors
    Panel D  the OpenAI vectors

The text embeddings exist only for PAPER_CROSS_SECTION_QUARTER (2022Q4), so the
figure is that one cross section, as in the paper. The dashed lines are the
paper's values, read from the vertices of its lines in the PDF (the paper
evaluates K = 1, 2, 4, ..., 128). The style is that of src/plot_style.py.

Factors are nested in K, so one QR decomposition of [1, X_1..X_128] gives every
K at once: the R^2 at K is the share of the demeaned target's sum of squares
captured by the first K orthonormal columns.

Reads, for the quarter:

    DATA_DIR/preprocessed/holdings/YYYYQn.parquet
    DATA_DIR/preprocessed/firm_quarterly_jkp_full/YYYYQn.parquet
    DATA_DIR/embeddings/{rs_ranks,placebo,cohere,openai}/asset/YYYYQn.parquet

Writes, in FIGURE_DIR = OUTPUT_DIR/figures/figure04_variance_explained_chars_text/:

    figure04_variance_explained_chars_text.png   the figure
    figure04_variance_explained_chars_text.pdf   the figure, vector
    figure04_variance_explained_chars_text.csv   the plotted values (long), with
                                                 the paper's where it has one

Usage, from the project root:

    uv run python src/embeddings/plot_figure4.py
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import plot_style as style
from embeddings.make_rs_embeddings import build_matrix
from settings import PAPER_CROSS_SECTION_QUARTER, config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
HOLDINGS_DIR = DATA_DIR / "preprocessed" / "holdings"
JKP_DIR = DATA_DIR / "preprocessed" / "firm_quarterly_jkp_full"
# The folder of the figure in OUTPUT_DIR/figures/ and the stem of its files.
OUT_NAME = "figure04_variance_explained_chars_text"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME

MAX_DIMENSION = 128
# The holdings-based embeddings. RS-Ranks is estimated on the same percentile
# rank matrix that Panel A explains.
HOLDINGS_MODEL = "rs_ranks"
# OpenBLAS threads for the decompositions here. These matrices are small (about
# 2,000 x 2,000): eigh takes 0.8s with 4 threads but 14s with 8 on Apple
# Silicon, so this is lower than make_rs_embeddings.BLAS_THREADS.
BLAS_THREADS = min(4, os.cpu_count() or 1)

# Methods to characterize firms (the lines), in legend order.
METHODS = ("holdings", "jkp", "cohere", "openai", "placebo")
LABELS = {
    "holdings": "Holdings-based (RS-Ranks)",
    "jkp": "JKP characteristics",
    "cohere": "Cohere text",
    "openai": "OpenAI text",
    "placebo": "Placebo",
}
# Data sets to explain (the panels), in panel order.
TARGETS = ("holdings", "jkp", "cohere", "openai")
PANEL_TITLES = {
    "holdings": "A. Portfolio holdings",
    "jkp": "B. Observed characteristics (JKP)",
    "cohere": "C. Cohere text embeddings",
    "openai": "D. OpenAI text embeddings",
}
# One colour per method, the same in every figure (plot_style.LINE_COLORS); the
# holdings-based embeddings are RS-Ranks, so they take its colour.
COLORS = {
    "holdings": style.LINE_COLORS[HOLDINGS_MODEL],
    "jkp": style.LINE_COLORS["jkp"],
    "cohere": style.LINE_COLORS["cohere"],
    "openai": style.LINE_COLORS["openai"],
    "placebo": style.LINE_COLORS["placebo"],
}

# The paper's Figure 4 (2022Q4): the share of the variance explained at
# K = PAPER_DIMENSIONS, by panel (target) and method, read from the vertices of
# its lines in the PDF of the paper (the figure is vector graphics), calibrated
# on the gridlines: within 0.001.
PAPER_DIMENSIONS = (1, 2, 4, 8, 16, 32, 64, 128)
# fmt: off
PAPER = {
    ("holdings", "holdings"): (0.327, 0.368, 0.446, 0.503, 0.558, 0.613, 0.677, 0.755),
    ("holdings", "jkp"):      (0.039, 0.046, 0.080, 0.113, 0.185, 0.218, 0.268, 0.329),
    ("holdings", "cohere"):   (0.003, 0.013, 0.058, 0.100, 0.123, 0.152, 0.173, 0.209),
    ("holdings", "openai"):   (0.005, 0.013, 0.019, 0.048, 0.123, 0.168, 0.203, 0.250),
    ("holdings", "placebo"):  (0.000, 0.001, 0.002, 0.004, 0.008, 0.016, 0.033, 0.068),
    ("jkp", "holdings"):      (0.027, 0.052, 0.067, 0.124, 0.180, 0.240, 0.305, 0.362),
    ("jkp", "jkp"):           (0.142, 0.241, 0.353, 0.515, 0.655, 0.797, 0.932, 0.997),
    ("jkp", "cohere"):        (0.043, 0.084, 0.097, 0.110, 0.122, 0.141, 0.165, 0.206),
    ("jkp", "openai"):        (0.055, 0.098, 0.115, 0.140, 0.166, 0.197, 0.231, 0.276),
    ("jkp", "placebo"):       (0.001, 0.001, 0.002, 0.004, 0.008, 0.016, 0.031, 0.065),
    ("cohere", "holdings"):   (0.006, 0.007, 0.010, 0.020, 0.034, 0.053, 0.078, 0.118),
    ("cohere", "jkp"):        (0.008, 0.019, 0.025, 0.037, 0.050, 0.065, 0.089, 0.127),
    ("cohere", "cohere"):     (0.033, 0.059, 0.094, 0.148, 0.229, 0.342, 0.498, 0.697),
    ("cohere", "openai"):     (0.027, 0.048, 0.070, 0.104, 0.153, 0.220, 0.292, 0.368),
    ("cohere", "placebo"):    (0.001, 0.001, 0.002, 0.004, 0.009, 0.018, 0.035, 0.070),
    ("openai", "holdings"):   (0.006, 0.008, 0.012, 0.025, 0.044, 0.070, 0.101, 0.145),
    ("openai", "jkp"):        (0.014, 0.027, 0.037, 0.054, 0.070, 0.089, 0.118, 0.159),
    ("openai", "cohere"):     (0.032, 0.057, 0.081, 0.119, 0.172, 0.235, 0.299, 0.368),
    ("openai", "openai"):     (0.039, 0.070, 0.110, 0.171, 0.253, 0.367, 0.510, 0.661),
    ("openai", "placebo"):    (0.001, 0.001, 0.002, 0.004, 0.009, 0.017, 0.034, 0.069),
}
# fmt: on
PAPER_PERIOD = "2022Q4"


def with_paper(results):
    """The long results with the paper's R^2 (`paper_r2`) where it has one."""
    rows = [
        (target, method, k, value)
        for (target, method), values in PAPER.items()
        for k, value in zip(PAPER_DIMENSIONS, values)
    ]
    paper = pd.DataFrame(rows, columns=["target", "method", "dimension", "paper_r2"])
    return results.merge(paper, on=["target", "method", "dimension"], how="left")


# ---------------------------------------------------------------- data


def _sorted_by_permco(frame):
    return frame.sort_values("permco").reset_index(drop=True)


def load_holdings_ranks(quarter, holdings_dir=HOLDINGS_DIR):
    """Investor x firm matrix of percentile ranks (0 if not held), and its firms.

    The same matrix as RS-Ranks (make_rs_embeddings.build_matrix), before the
    column centering of the PCA.
    """
    columns = ["investor_id", "permco", "dollar_holding"]
    holdings = pd.read_parquet(
        Path(holdings_dir) / f"{quarter}.parquet", columns=columns
    )
    matrix, _, firms = build_matrix(holdings, "rs_ranks")
    return matrix, np.asarray(firms)


def load_embeddings(model, quarter, embeddings_dir=EMBEDDINGS_DIR):
    """Asset embeddings of one model (firms x dimensions), and their firms."""
    path = Path(embeddings_dir) / model / "asset" / f"{quarter}.parquet"
    table = _sorted_by_permco(pd.read_parquet(path))
    return table.filter(like="emb_").to_numpy(dtype=float), table["permco"].to_numpy()


def rank_characteristics(chars):
    """Cross-sectional percentile rank of each column, in [-1, 1]; missing -> 0.

    The smallest value maps to -1 and the largest to 1; ties get the average
    rank. A missing value gets 0, the median rank.
    """
    ranks = chars.rank(method="average")
    count = chars.notna().sum()
    scaled = 2 * (ranks - 1) / (count - 1).where(count > 1) - 1
    return scaled.fillna(0.0)


def load_jkp(quarter, jkp_dir=JKP_DIR):
    """Rank-normalized JKP characteristics (firms x 153), and their firms."""
    table = _sorted_by_permco(pd.read_parquet(Path(jkp_dir) / f"{quarter}.parquet"))
    chars = table.drop(columns=["quarter", "permco"])
    return rank_characteristics(chars).to_numpy(dtype=float), table["permco"].to_numpy()


def check_firms(firms):
    """Raise unless every source covers the same firms in the same order."""
    reference_name, reference = next(iter(firms.items()))
    for name, permcos in firms.items():
        if not np.array_equal(permcos, reference):
            raise ValueError(
                f"{name} covers other firms than {reference_name}: "
                f"{len(permcos):,} vs {len(reference):,}"
            )


def load_data(quarter):
    """Targets (the data each panel explains) and firms, aligned by permco.

    Returns targets with one row per series to explain and one column per firm
    (investors for holdings, characteristics or embedding dimensions otherwise),
    the placebo and holdings-based embeddings (firms x K), and the firms.
    """
    holdings, firms_h = load_holdings_ranks(quarter)
    jkp, firms_j = load_jkp(quarter)
    cohere, firms_c = load_embeddings("cohere", quarter)
    openai, firms_o = load_embeddings("openai", quarter)
    rs, firms_r = load_embeddings(HOLDINGS_MODEL, quarter)
    placebo, firms_p = load_embeddings("placebo", quarter)
    check_firms(
        {
            "holdings": firms_h,
            "jkp": firms_j,
            "cohere": firms_c,
            "openai": firms_o,
            HOLDINGS_MODEL: firms_r,
            "placebo": firms_p,
        }
    )
    # Series x firms: holdings already are; the firm tables are transposed.
    targets = {
        "holdings": holdings,
        "jkp": jkp.T,
        "cohere": cohere.T,
        "openai": openai.T,
    }
    return targets, rs, placebo, firms_h


# ---------------------------------------------------------------- method


def principal_components(data, n_components=MAX_DIMENSION):
    """First principal components (firms x K) of a firms x M data matrix.

    Uses the eigenvectors of the firms x firms Gram matrix, which are the left
    singular vectors of the centered data. With M = 3,072 (OpenAI) this takes
    about a second, where a full SVD of the data takes over a minute.
    """
    centered = data - data.mean(axis=0)
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        eigenvalues, eigenvectors = np.linalg.eigh(centered @ centered.T)
    # eigh sorts in ascending order; take the largest first.
    eigenvalues = eigenvalues[::-1][:n_components]
    eigenvectors = eigenvectors[:, ::-1][:, :n_components]
    if len(eigenvalues) < n_components or eigenvalues[-1] <= 1e-10 * eigenvalues[0]:
        raise ValueError(f"Data have fewer than {n_components} principal components")
    return eigenvectors * np.sqrt(eigenvalues)


def nested_r2(target, factors):
    """Pooled R^2 of each row of target on the first K factors, K = 1..K_max.

    target is series x firms and factors is firms x K_max. Each row is
    regressed across firms on an intercept and the first K factors:
    R^2 = 1 - sum of squared residuals / sum of squared deviations from the
    row mean, both summed over every row and firm (eqs. 21 and 23).
    """
    n_firms, n_factors = factors.shape
    if target.shape[1] != n_firms:
        raise ValueError("target and factors cover different numbers of firms")
    design = np.column_stack([np.ones(n_firms), factors])
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        q, r = np.linalg.qr(design)
        if np.abs(np.diag(r)).min() <= 1e-10 * np.abs(r[0, 0]):
            raise ValueError("The factors are collinear")
        demeaned = target - target.mean(axis=1, keepdims=True)
        # The demeaned rows are orthogonal to q[:, 0], the intercept.
        captured = ((demeaned @ q[:, 1:]) ** 2).sum(axis=0)
    total = (demeaned**2).sum()
    return np.cumsum(captured) / total


def variance_explained(
    quarter=PAPER_CROSS_SECTION_QUARTER, max_dimension=MAX_DIMENSION
):
    """R^2 by panel (target), method and dimension, as a long table."""
    targets, rs, placebo, firms = load_data(quarter)
    factors = {
        "holdings": rs[:, :max_dimension],
        "jkp": principal_components(targets["jkp"].T, max_dimension),
        "cohere": principal_components(targets["cohere"].T, max_dimension),
        "openai": principal_components(targets["openai"].T, max_dimension),
        "placebo": placebo[:, :max_dimension],
    }
    rows = []
    for target in TARGETS:
        for method in METHODS:
            r2 = nested_r2(targets[target], factors[method])
            rows.append(
                pd.DataFrame(
                    {
                        "quarter": quarter,
                        "panel": PANEL_TITLES[target][0],
                        "target": target,
                        "method": method,
                        "dimension": np.arange(1, max_dimension + 1),
                        "r2": r2,
                    }
                )
            )
    counts = {"firms": len(firms), "investors": targets["holdings"].shape[0]}
    return pd.concat(rows, ignore_index=True), counts


# ---------------------------------------------------------------- figure


def plot(results, quarter, counts):
    fig, axes = style.new_figure("panels", 2, 2, sharex=True, sharey=True)
    last = results["dimension"].max()
    for ax, target in zip(axes.flat, TARGETS):
        panel = results[results["target"] == target]
        for method in METHODS:
            line = panel[panel["method"] == method]
            k = np.array([d for d in PAPER_DIMENSIONS if d <= last])
            paper = np.array(PAPER[(target, method)])[: len(k)]
            style.paper_line(ax, k, 100 * paper, COLORS[method])
            style.our_line(
                ax, line["dimension"], 100 * line["r2"], COLORS[method], markers=False
            )
        style.panel_title(ax, PANEL_TITLES[target])
        ax.set_xlim(0, last)
        ax.set_ylim(0, 100)
        ax.set_xticks([1, 16, 32, 48, 64, 80, 96, 112, 128])
        style.percent_axis(ax)
        style.style_axes(ax, baseline=True)
    for ax in axes[1]:
        style.axis_labels(ax, xlabel="Dimension of the embeddings")
    for ax in axes[:, 0]:
        style.axis_labels(ax, ylabel="Variance explained")

    # Two rows: the methods, then the keys of our lines and the paper's.
    options = dict(
        loc="upper left",
        frameon=False,
        fontsize=style.LEGEND_SIZE,
        labelcolor=style.TEXT_PRIMARY,
        handlelength=1.8,
        columnspacing=1.4,
    )
    left = style.MARGINS["panels"]["left"] - 0.01
    fig.legend(
        [style.series_handle(COLORS[m]) for m in METHODS],
        [LABELS[m] for m in METHODS],
        bbox_to_anchor=(left, 0.925),
        ncol=len(METHODS),
        **options,
    )
    keys, key_labels = style.line_key_handles(PAPER_PERIOD)
    fig.legend(keys, key_labels, bbox_to_anchor=(left, 0.897), ncol=2, **options)
    style.figure_titles(
        fig,
        "Variation explained by holdings, characteristics and text embeddings",
        f"R² of each panel's data on the first K factors of each method; "
        f"{counts['investors']:,} S12 funds, {counts['firms']:,} firms, {quarter}",
    )
    fig.subplots_adjust(hspace=0.24, wspace=0.08)
    return fig


def run(quarter=PAPER_CROSS_SECTION_QUARTER, output_dir=FIGURE_DIR):
    results, counts = variance_explained(quarter)
    style.save_figure(
        plot(results, quarter, counts), with_paper(results), output_dir, OUT_NAME
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quarter", default=PAPER_CROSS_SECTION_QUARTER)
    args = parser.parse_args()
    results = run(args.quarter)
    table = results[results["dimension"].isin([1, 4, 16, 64, 128])].pivot_table(
        index=["panel", "method"], columns="dimension", values="r2"
    )
    print(f"Figure 4, {args.quarter}: R^2 (%) by panel, method and dimension")
    print((100 * table).round(1).to_string())
