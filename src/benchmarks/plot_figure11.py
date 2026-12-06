"""Figure 11: the return comovement benchmark at high dimensions.

Reproduces Figure 11 of Gabaix, Koijen, Richmond and Yogo (Section 7.2) from the
summary of return_comovement.py: the RC score of the RS-L-Min embeddings at
K = 4, 8, 16, 32, 64 and 128, with its 95% bootstrap band, against the six
characteristics (a dotted line, the hurdle the paper compares it with). The
paper's second line, OS-BERT ("Transformer"), is not replicated; its values
and the paper's RS-L-Min line, measured from the pixels of the paper's figure
(approximate), are drawn thin for reference.

Reads DATA_DIR/benchmarks/return_comovement/summary/results.parquet. Writes,
in FIGURE_DIR = OUTPUT_DIR/figures/figure11_return_comovement_high_dim/:

    figure11_return_comovement_high_dim.{png,pdf,csv}

Usage, from the project root:

    uv run python src/benchmarks/plot_figure11.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks.plot_figure9 import (
    GRID,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WINDOW,
    load_results,
    period_note,
)
from benchmarks.return_comovement import HIGH_DIMS, OUT_DIR
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure11_return_comovement_high_dim"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME
MODEL = "rs_l_min"

# The paper's Figure 11 (2005Q1-2022Q4), measured from the pixels of the
# markers (0.01 = 75 pixels at 220 dpi): within about 0.001. The text gives the
# RS-L-Min peak, 7.2% at K = 64.
PAPER = {
    "rs_l_min": dict(zip(HIGH_DIMS, (0.0155, 0.0295, 0.0465, 0.0645, 0.072, 0.0655))),
    "os_bert": dict(zip(HIGH_DIMS, (0.005, 0.0155, 0.026, 0.031, 0.0375, 0.048))),
}
# The paper's line colours (matplotlib's default blue and orange).
COLORS = {"rs_l_min": "#1f77b4", "os_bert": "#ff7f0e", "chars": TEXT_SECONDARY}


def figure_table(results):
    """One row per dimension of RS-L-Min, with Chars and the paper's values."""
    results = results[results["spec"].eq("embeddings")]
    line = results[results["model"].eq(MODEL)].set_index("n_dimensions")
    missing = [k for k in HIGH_DIMS if k not in line.index]
    if missing:
        raise ValueError(f"No RS-L-Min results at K = {missing}")
    chars = results[results["model"].eq("chars")]
    if len(chars) != 1:
        raise ValueError("Expected one result for Chars")
    chars = chars.iloc[0]
    rows = []
    for k in HIGH_DIMS:
        row = line.loc[k]
        rows.append(
            {
                "n_dimensions": k,
                "rc": row["rc"],
                "rc_se": row["rc_se"],
                "rc_se_months": row["rc_se_months"],
                "chars_rc": chars["rc"],
                "n_months": int(row["n_months"]),
                "first_quarter": row["first_quarter"],
                "last_quarter": row["last_quarter"],
                "paper_rs_l_min_approx": PAPER["rs_l_min"][k],
                "paper_os_bert_approx": PAPER["os_bert"][k],
            }
        )
    return pd.DataFrame(rows)


def plot(table):
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    k = table["n_dimensions"].to_numpy()
    rc, se = table["rc"].to_numpy(), table["rc_se"].to_numpy()
    blue = COLORS["rs_l_min"]
    ax.fill_between(k, rc - 1.96 * se, rc + 1.96 * se, color=blue, alpha=0.15, lw=0)
    ax.plot(k, rc, color=blue, linewidth=2, marker="o", markersize=4, label="RS-L-Min")
    ax.axhline(
        table["chars_rc"].iloc[0],
        color=COLORS["chars"],
        linewidth=1,
        linestyle=":",
        label="Chars (6 characteristics)",
    )
    ax.plot(
        k,
        table["paper_rs_l_min_approx"],
        color=blue,
        linewidth=1,
        linestyle="--",
        marker="o",
        markersize=2.5,
        label="RS-L-Min, paper 2005-2022 (approx.)",
    )
    ax.plot(
        k,
        table["paper_os_bert_approx"],
        color=COLORS["os_bert"],
        linewidth=1,
        linestyle="--",
        marker="o",
        markersize=2.5,
        label="OS-BERT, paper (not replicated)",
    )
    ax.set_xlim(0, 132)
    top = max(np.max(rc + 1.96 * se), table["paper_rs_l_min_approx"].max())
    ax.set_ylim(0, top * 1.1)
    ax.set_xlabel("Dimensions", color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("RC benchmark (out-of-sample R²)", color=TEXT_SECONDARY, fontsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY)
    fig.suptitle(
        "Return comovement benchmark: RS-L-Min at high dimensions",
        x=0.1,
        ha="left",
        fontsize=11,
        color=TEXT_PRIMARY,
    )
    ax.set_title(
        f"Retrospective S12 sample, {period_note(table)}; band: 95% interval.",
        loc="left",
        fontsize=8.5,
        color=TEXT_SECONDARY,
    )
    fig.subplots_adjust(left=0.11, right=0.97, top=0.85, bottom=0.12)
    return fig


def run(out_dir=OUT_DIR, output_dir=FIGURE_DIR, window=WINDOW):
    table = figure_table(load_results(out_dir, window))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.insert(0, "window", window)
    table.to_csv(output_dir / f"{OUT_NAME}.csv", index=False)
    fig = plot(table)
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"{OUT_NAME}.{ext}")
    plt.close(fig)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--window", choices=("paper", "sample"), default=WINDOW)
    args = parser.parse_args()
    table = run(window=args.window)
    print(f"Figure 11, {period_note(table)}")
    columns = ["n_dimensions", "rc", "rc_se", "chars_rc", "paper_rs_l_min_approx"]
    print(table[columns].round(4).to_string(index=False))
