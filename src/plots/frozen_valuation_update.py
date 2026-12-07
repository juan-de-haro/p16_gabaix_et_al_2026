"""Plot coverage and held-out valuation scores from the aggregate frozen-update CSV."""

import argparse
import base64
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

QUARTERS = tuple(f"{year}Q{q}" for year in (2023, 2024, 2025) for q in range(1, 5))
COUNTS = ("eligible_firms", "matched_firms", "excluded_firms", "n_train", "n_test")
SERIES = {
    "rs_binary": ("Frozen RS-Binary", "#2171a8", "o", "-"),
    "characteristics": ("Four characteristics", "#bb5626", "s", "--"),
    "rs_binary_plus_chars": ("Both together", "#006c5b", "^", "-."),
}
NAME = "frozen_valuation_update"


def load_quarters(source: Path) -> pd.DataFrame:
    """Validate the published twelve-quarter window before producing any files."""
    columns = ["quarter", *COUNTS, "coverage", *SERIES]
    frame = pd.read_csv(source, usecols=columns)
    if tuple(frame["quarter"]) != QUARTERS:
        raise ValueError("Expected one row per quarter in order from 2023Q1 to 2025Q4.")
    for column in columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"Missing or non-finite value in {column}.")
    counts = frame[list(COUNTS)]
    if ((counts < 0) | (counts != np.floor(counts))).any().any():
        raise ValueError("Firm counts must be nonnegative integers.")
    if (frame[["n_train", "n_test"]] == 0).any().any():
        raise ValueError("Both the training and test samples must be nonempty.")
    if (
        not (frame["matched_firms"] + frame["excluded_firms"])
        .eq(frame["eligible_firms"])
        .all()
        or not (frame["n_train"] + frame["n_test"]).eq(frame["matched_firms"]).all()
    ):
        raise ValueError(
            "Inconsistent eligible, matched, excluded or train/test counts."
        )
    actual = frame["matched_firms"] / frame["eligible_firms"]
    if not np.allclose(actual, frame["coverage"], atol=1e-12, rtol=0):
        raise ValueError("Coverage must equal matched_firms / eligible_firms.")
    return frame


def report_macros(frame: pd.DataFrame) -> dict[str, str]:
    """Compute all numeric findings referenced by the report."""
    first, last = frame.iloc[0], frame.iloc[-1]
    low = frame.loc[frame["rs_binary"].idxmin()]

    def pct(value: float) -> str:
        return rf"{value:.2%}".replace("%", r"\%")

    def count(value: int) -> str:
        return f"{int(value):,}"

    return {
        "QuarterCount": count(len(frame)),
        "FirstQuarter": first["quarter"],
        "LastQuarter": last["quarter"],
        "FirstMatched": count(first["matched_firms"]),
        "LastMatched": count(last["matched_firms"]),
        "FirstEligible": count(first["eligible_firms"]),
        "LastEligible": count(last["eligible_firms"]),
        "FirstCoverage": pct(first["coverage"]),
        "LastCoverage": pct(last["coverage"]),
        "FirstScore": pct(first["rs_binary"]),
        "LowScore": pct(low["rs_binary"]),
        "LowQuarter": low["quarter"],
        "LastScore": pct(last["rs_binary"]),
        "CombinedWins": count(
            (frame["rs_binary_plus_chars"] > frame["characteristics"]).sum()
        ),
        "EmbeddingWins": count((frame["rs_binary"] > frame["characteristics"]).sum()),
    }


def make_figure(frame: pd.DataFrame) -> Figure:
    """Build two aligned panels. Fractions on both y axes display as percentages."""
    fig = Figure(figsize=(8.0, 5.65), facecolor="white")
    upper, lower = fig.subplots(
        2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 1.4]}
    )
    fig.subplots_adjust(left=0.095, right=0.97, top=0.90, bottom=0.10, hspace=0.63)
    x = np.arange(len(frame))
    ink, muted, grid = "#1d2c36", "#455661", "#d8e0e5"
    for ax in (upper, lower):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid, linewidth=0.65)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(axis="both", labelsize=9, colors=muted, length=0, pad=5)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        for boundary in (3.5, 7.5):
            ax.axvline(boundary, linewidth=0.8, color=grid, linestyle=":", zorder=0)
        ax.set_xlim(-0.2, len(x) - 0.8)
    upper.set_title(
        "A   Share of eligible firms with a 2022Q4 embedding",
        loc="left",
        fontsize=12,
        weight="bold",
        color=ink,
        pad=9,
    )
    lower.set_title(
        "B   Relative valuation score on held-out firms",
        loc="left",
        fontsize=12,
        weight="bold",
        color=ink,
        pad=22,
    )
    upper.plot(
        x,
        frame["coverage"],
        color="#3d596b",
        linewidth=2.2,
        marker="o",
        markersize=4.5,
        zorder=3,
    )
    # Keep fractional changes readable, and leave headroom for endpoint labels.
    ymin = max(0, np.floor((frame["coverage"].min() - 0.025) * 20) / 20)
    step = 0.05 if ymin >= 0.7 else (0.1 if ymin >= 0.45 else 0.2)
    upper.set_yticks(np.arange(1.0, ymin - 1e-8, -step)[::-1])
    upper.set_ylim(ymin, 1.035)
    for i, alignment in ((0, "left"), (len(x) - 1, "right")):
        coverage = frame["coverage"].iloc[i]
        upper.annotate(
            f"{coverage:.2%}",
            (x[i], coverage),
            xytext=(0, 7),
            textcoords="offset points",
            ha=alignment,
            va="bottom",
            color=ink,
            weight="semibold",
            fontsize=9,
        )
    for column, (label, color, marker, style) in SERIES.items():
        lower.plot(
            x,
            frame[column],
            color=color,
            marker=marker,
            linestyle=style,
            label=label,
            linewidth=2,
            markersize=4.5,
        )
    ymin, ymax = lower.get_ylim()
    lower.set_ylim(min(ymin, 0), max(ymax, 0))
    lower.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.005),
        frameon=False,
        ncol=3,
        handlelength=2.5,
        fontsize=8.5,
        columnspacing=2,
        borderaxespad=0,
    )
    labels = [
        q[-2:] + (f"\n{q[:4]}" if q.endswith("Q1") else "") for q in frame["quarter"]
    ]
    lower.set_xticks(x, labels=labels)
    return fig


def write_chart_html(frame: pd.DataFrame, png: Path, dest: Path) -> None:
    """Embed the figure and a screen-reader-friendly table of plotted aggregates."""
    first, last = frame.iloc[0], frame.iloc[-1]
    alt = (
        f"Matched coverage was {first['coverage']:.2%} in {first['quarter']} "
        f"and {last['coverage']:.2%} in {last['quarter']}. The second panel compares "
        "three held-out valuation scores. The quarterly values follow the figure."
    )
    rows = []
    for row in frame.itertuples(index=False):
        cells = (
            f"{row.matched_firms:,} / {row.eligible_firms:,}",
            f"{row.coverage:.2%}",
            *(f"{getattr(row, model):.2%}" for model in SERIES),
        )
        rows.append(
            f'<tr><th scope="row">{row.quarter}</th>'
            + "".join(f"<td>{cell}</td>" for cell in cells)
            + "</tr>"
        )
    image_data = base64.b64encode(png.read_bytes()).decode("ascii")
    title = "Relative valuation with fixed 2022Q4 embeddings"
    heads = (
        "Quarter",
        "Matched / eligible",
        "Coverage",
        *(s[0] for s in SERIES.values()),
    )
    header = "".join(f'<th scope="col">{title}</th>' for title in heads)
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
body {{font:1rem/1.45 system-ui,sans-serif;color:#1d2c36;background:white;
  max-width:55rem;margin:auto;padding:1rem}}
h1 {{font-size:1.25rem}} img {{width:100%;height:auto;display:block}}
.scroll {{overflow-x:auto}} table {{border-collapse:collapse;width:100%}}
th,td {{text-align:right;padding:.4rem .6rem;border-bottom:1px solid #d8e0e5}}
th:first-child {{text-align:left}} caption {{text-align:left;font-weight:bold}}
</style></head><body><main><h1>{title}</h1>
<img src="data:image/png;base64,{image_data}" width="1440" height="1017" alt="{alt}">
<p>Coverage is the share of eligible firms with a complete frozen embedding.
Valuation scores use the held-out firms in each quarter. Only the embeddings stay
fixed. The valuation target and ridge regression are fit anew each quarter, and
the set of matched firms can change.</p>
<div class="scroll"><table><caption>Quarterly coverage and held-out scores</caption>
<thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody>
</table></div></main></body></html>
"""
    dest.write_text(html, encoding="utf-8")


def build(source: Path, output_dir: Path) -> None:
    """Write the report figure, standalone web chart and sibling LaTeX macros."""
    frame = load_quarters(source)
    macros = report_macros(frame)
    figure = make_figure(frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"{NAME}.pdf", metadata={"CreationDate": None})
    figure.savefig(output_dir / f"{NAME}.png", dpi=180)
    write_chart_html(frame, output_dir / f"{NAME}.png", output_dir / f"{NAME}.html")
    tex = "".join(
        rf"\newcommand{{\FrozenRV{key}}}{{{value}}}" + "\n"
        for key, value in macros.items()
    )
    (output_dir / "frozen_valuation_macros.tex").write_text(tex, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Quarterly results CSV"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.input, args.output_dir)


if __name__ == "__main__":
    main()
