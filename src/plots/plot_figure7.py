"""Figure 7: text-based embeddings in the relative valuation benchmark, one quarter.

Reproduces Figure 7 of Gabaix, Koijen, Richmond and Yogo (Section 7.1) from the
text-based run of run_relative_valuation.py (--text): the bars of Figure 5 plus
Cohere and OpenAI, every one from the single cross section of the period
(--period: PAPER_CROSS_SECTION_QUARTER, 2022Q4, or UPDATE_CROSS_SECTION_QUARTER,
2025Q4), not the mean over quarters of Figure 5,
because the text-based embeddings are current snapshots. Each embedding model
is drawn at the base dimension (4) and the large one (10); the text vectors are
reduced to those dimensions first, as in the paper
(src/embeddings/make_text_embeddings_k.py): OpenAI by its first K dimensions at unit
length, Cohere by UMAP.
Placebo, Beta and Chars are single bars, the placebo at the base dimension.
A bar with no result is left out, with a warning, and the subtitle names it, if
the run's metadata reports it as left out (models.left_out): RS-L and Word2Vec
until they are estimated, one K at a time, so RS-L saved at K = 4 only is drawn
at K = 4. A bar missing without that report, or a duplicate, raises
(src/plots/relative_valuation_bars.py). With one quarter there are no
whiskers. The short dark marks are the paper's values, read from the
coordinates of its bars in the PDF. The diagnostic models, Cohere and
OpenAI by principal components, are in the run's results, not in the figure.

Reads DATA_DIR/benchmarks/relative_valuation/results/text_2022Q4.parquet and
metadata/text_2022Q4.json.
Writes, in FIGURE_DIR = OUTPUT_DIR/figures/figure07_relative_valuation_text/:

    figure07_relative_valuation_text.png   the figure
    figure07_relative_valuation_text.pdf   the figure, vector
    figure07_relative_valuation_text.csv   the plotted values, with the paper's

Usage, from the project root:

    uv run python src/plots/plot_figure7.py         # the replication
    uv run python src/plots/plot_figure7.py --period update   # in <name>_update/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from benchmarks.relative_valuation.run_relative_valuation import (
    BASE_K,
    LARGE_K,
    OUT_DIR,
    check_text_quarter,
    metadata_path,
    output_path,
    text_stem,
)
from plots import style
from plots.plot_figure5 import (
    ALL_LABELS,
    BARS,
    PARTS,
    base_and_large_bars,
    draw_bars,
    subtitle,
)
from plots.relative_valuation_bars import check_common, select
from plots.relative_valuation_bars import load_left_out as read_left_out
from settings import PAPER_CROSS_SECTION_QUARTER, PERIODS, config, output_name

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
OUT_NAME = "figure07_relative_valuation_text"
FIGURE_DIR = OUTPUT_DIR / "figures" / OUT_NAME

# The bars of the paper's figure, in its order: those of Figure 5, then the
# text-based embeddings.
TEXT_BARS = ("cohere", "openai")
FIGURE_BARS = (*BARS, *TEXT_BARS)
LABELS = {**ALL_LABELS, "cohere": "Cohere", "openai": "OpenAI"}
BAR_SPECS = base_and_large_bars(FIGURE_BARS)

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


def load_left_out(quarter=PAPER_CROSS_SECTION_QUARTER, out_dir=OUT_DIR):
    """The results the text-based run left out (load_left_out of
    relative_valuation_bars.py)."""
    return read_left_out(metadata_path(text_stem(quarter), out_dir))


def figure_table(results, left_out=None, quarter=PAPER_CROSS_SECTION_QUARTER):
    """One row per bar of the figure, with the paper's value.

    left_out (load_left_out) lists the results that may be missing; without
    it, every bar must have a result. Every bar is scored on the same test
    firms (n_test).
    """
    found = select(results, BAR_SPECS, left_out or {}, LABELS, PARTS, "Figure 7")
    table = pd.DataFrame(
        [
            {
                "model": bar.model,
                "label": LABELS[bar.model],
                "bar": bar.bar,
                "n_dimensions": int(row["n_dimensions"]),
                "rv": row["rv"],
                "rv_se_quarters": np.nan,
                "n_quarters": 1,
                "first_quarter": quarter,
                "last_quarter": quarter,
                "alpha": row["alpha"],
                "n_test": int(row["n_test"]),
                "paper_approx": PAPER.get((bar.model, bar.bar), np.nan),
            }
            for bar, row in found
        ]
    )
    check_common(table, ("n_test",), "Figure 7")
    return table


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
        subtitle(table, BAR_SPECS, labels=LABELS),
        kind="wide_bars",
    )
    return fig


def run(out_dir=OUT_DIR, output_dir=None, period="replication"):
    """Draw the figure for the period (a key of PERIODS), in its cross section,
    in OUTPUT_DIR/figures/<name>/, where name is OUT_NAME with the suffix of
    the period."""
    quarter = PERIODS[period]["cross_section"]
    name = output_name(OUT_NAME, period)
    if output_dir is None:
        output_dir = OUTPUT_DIR / "figures" / name
    check_text_quarter(quarter)
    table = figure_table(
        load_results(quarter, out_dir), load_left_out(quarter, out_dir), quarter
    )
    table.insert(0, "quarter", quarter)
    style.save_figure(plot(table), table, output_dir, name)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--period", choices=tuple(PERIODS), default="replication")
    args = parser.parse_args()
    table = run(period=args.period)
    print(f"Figure 7, {PERIODS[args.period]['cross_section']}")
    print(
        table[["label", "bar", "n_dimensions", "rv", "paper_approx"]]
        .round(4)
        .to_string(index=False)
    )
