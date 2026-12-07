"""Figure 11: the return comovement benchmark at high dimensions.

Reproduces Figure 11 of Gabaix, Koijen, Richmond and Yogo (Section 7.2) from the
summary of return_comovement.py: the RC score of the RS-L-Min embeddings at
K = 4, 8, 16, 32, 64 and 128, with its 95% bootstrap band. The RC of the six
characteristics is in the CSV (`chars_rc`), not drawn, as in the paper. The
paper's values, read from the coordinates of its markers in the PDF, are the
dashed lines: RS-L-Min, and OS-BERT ("Transformer"), which is not replicated.
The style is that of src/plots/style.py.

Reads DATA_DIR/benchmarks/return_comovement/summary/results.parquet. Writes,
in FIGURE_DIR = OUTPUT_DIR/figures/figure11_return_comovement_high_dim/:

    figure11_return_comovement_high_dim.{png,pdf,csv}

Usage, from the project root:

    uv run python src/plots/plot_figure11.py        # the replication
    uv run python src/plots/plot_figure11.py --period update   # in <name>_update/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from benchmarks.return_comovement import HIGH_DIMS, OUT_DIR
from plots import style
from plots.plot_figure9 import (
    PAPER_PERIOD,
    WINDOW,
    Y_LABEL,
    load_results,
    period_note,
)
from settings import PERIODS, config, output_name

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure11_return_comovement_high_dim"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME
MODEL = "rs_l_min"

# The paper's Figure 11 (2005Q1-2022Q4), read from the coordinates of its
# markers in the PDF of the paper (the figure is vector graphics), calibrated
# on the gridlines: within 0.0001. The text gives the RS-L-Min peak, 7.2% at
# K = 64.
PAPER = {
    "rs_l_min": dict(zip(HIGH_DIMS, (0.0155, 0.0295, 0.0466, 0.0645, 0.0720, 0.0656))),
    "os_bert": dict(zip(HIGH_DIMS, (0.0050, 0.0156, 0.0261, 0.0309, 0.0374, 0.0477))),
}
COLORS = style.LINE_COLORS["figure11"]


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


def plot(table, period=WINDOW):
    fig, ax = style.new_figure("lines")
    k = table["n_dimensions"].to_numpy()
    style.our_line(ax, k, table["rc"], COLORS["rs_l_min"], band=table["rc_se"])
    style.paper_line(ax, k, table["paper_rs_l_min_approx"], COLORS["rs_l_min"])
    style.paper_line(ax, k, table["paper_os_bert_approx"], COLORS["os_bert"])
    ax.set_xlim(0, 132)
    ax.set_xticks(list(HIGH_DIMS))
    top = max(
        np.max(table["rc"] + style.Z95 * table["rc_se"]),
        table["paper_rs_l_min_approx"].max(),
        table["paper_os_bert_approx"].max(),
    )
    ax.set_ylim(0, top * 1.12)
    style.style_axes(ax, baseline=True)
    style.axis_labels(ax, "Dimension of the embeddings", Y_LABEL)
    handles = [
        style.series_handle(COLORS["rs_l_min"]),
        style.series_handle(COLORS["os_bert"]),
    ]
    keys, key_labels = style.line_key_handles(PAPER_PERIOD, style.ours_label(period))
    style.legend(
        ax,
        handles + keys,
        [
            "RS-L-Min",
            "OS-BERT (paper only, not replicated)",
            *key_labels,
        ],
        loc="lower right",
    )
    style.titles(
        fig,
        ax,
        "Return comovement benchmark: RS-L-Min at high dimensions",
        f"Retrospective S12 sample, {period_note(table)}; band: 95% interval.",
        kind="lines",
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
    style.save_figure(plot(table, period), table, output_dir, name)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--period", choices=tuple(PERIODS), default=WINDOW)
    args = parser.parse_args()
    table = run(period=args.period)
    print(f"Figure 11, {period_note(table)}")
    columns = ["n_dimensions", "rc", "rc_se", "chars_rc", "paper_rs_l_min_approx"]
    print(table[columns].round(4).to_string(index=False))
