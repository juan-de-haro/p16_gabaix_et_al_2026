"""The style of every figure of the paper: colours, inks, sizes and drawing helpers.

Every plot_figure*.py script draws with these, so the figures read as one set.
Change a colour or a size here, not in a figure script.

Conventions:

- Bars take the paper's colours (matplotlib's named blue, red and green):
  blue for the single bars (Placebo, Beta, Chars), red for the base or
  embeddings-only bar, green for the large or embeddings-plus-characteristics
  bar (BAR_COLORS).
- Lines take the colours of the same figure in the paper (LINE_COLORS, by
  figure), read from the PDF: the paper colours each figure on its own, so
  a model can change colour between figures (RS-L-Min is green in Figure 3
  and blue in Figures 11 and 13), as it does in the paper.
- The paper's values are drawn in every figure, in the paper ink: a short dark
  mark across each bar (paper_marks), or, for a line, a thin dashed line of the
  model's colour (paper_line), with hollow markers where the paper has few points.
- Text, axes and grid take the neutral inks; a series colour never colours text.

Every figure starts from new_figure(), which calls apply_style() to set the
shared matplotlib rcParams (RC_PARAMS): fonts, inks, grid, spines and DPI.

Each figure script keeps its own paper values (PAPER) and data; this module
only draws.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- colours

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
# The ink of the paper's values: marks on bars, and the legend key of lines.
PAPER_INK = TEXT_PRIMARY

# The paper's bar colours (matplotlib's named "blue", "red" and "green"), by the
# role of the bar.
BLUE, RED, GREEN = "#0000ff", "#ff0000", "#008000"
BAR_COLORS = {
    "single": BLUE,
    "base": RED,
    "large": GREEN,
    "embeddings": RED,
    "plus_chars": GREEN,
}

# matplotlib's tab10, the palette of the paper's line figures. The colours of
# each line figure, read from the paths of its lines in the PDF of the paper.
TAB_BLUE = "#1f77b4"
TAB_ORANGE = "#ff7f0e"
TAB_GREEN = "#2ca02c"
TAB_RED = "#d62728"
TAB_PURPLE = "#9467bd"
LINE_COLORS = {
    # Binary blue, Zero-filled orange, Min-filled green, Ranks red.
    "figure03": {
        "rs_binary": TAB_BLUE,
        "rs_l_0": TAB_ORANGE,
        "rs_l_min": TAB_GREEN,
        "rs_ranks": TAB_RED,
    },
    "figure04": {
        "cohere": TAB_BLUE,
        "openai": TAB_ORANGE,
        "holdings": TAB_GREEN,
        "jkp": TAB_RED,
        "placebo": TAB_PURPLE,
    },
    "figure11": {"rs_l_min": TAB_BLUE, "os_bert": TAB_ORANGE},
    "figure13": {"rs_l_min": TAB_BLUE, "ps_bert": TAB_ORANGE},
}

# The shaded area of each period of the report (a key of PERIODS in
# settings.py), in figures of our own that span both periods.
PERIOD_COLORS = {"replication": TAB_BLUE, "update": TAB_ORANGE}
PERIOD_ALPHA = 0.12

# ---------------------------------------------------------------- sizes

DPI = 200
FIGSIZE = {
    "bars": (8.2, 4.4),
    "wide_bars": (9.2, 4.4),
    "lines": (7.5, 4.4),
    "panels": (9.5, 7.2),
    "stacked_lines": (7.5, 7.1),
}
# Figure margins (fractions of the figure), by kind.
MARGINS = {
    "bars": dict(left=0.08, right=0.98, top=0.85, bottom=0.1),
    "wide_bars": dict(left=0.075, right=0.985, top=0.85, bottom=0.1),
    "lines": dict(left=0.09, right=0.97, top=0.85, bottom=0.12),
    "panels": dict(left=0.08, right=0.98, top=0.825, bottom=0.08),
    "stacked_lines": dict(left=0.13, right=0.97, top=0.89, bottom=0.08, hspace=0.45),
}
TITLE_SIZE = 11
SUBTITLE_SIZE = 8.5
LABEL_SIZE = 9
TICK_SIZE = 8
LEGEND_SIZE = 8
PANEL_TITLE_SIZE = 9.5

BAR_WIDTH = 0.38
BAR_GAP = 0.02
LINE_WIDTH = 1.8
MARKER_SIZE = 4
PAPER_LINE_WIDTH = 1.0
PAPER_MARKER_SIZE = 4.5
PAPER_MARK_WIDTH = 1.6
WHISKER_WIDTH = 0.8
# Whiskers and bands: +/- this many standard errors (a 95% interval).
Z95 = 1.96

# ---------------------------------------------------------------- labels


def paper_label(period=None):
    """Legend label of the paper's values, such as "Paper, 2005-2022"."""
    return f"Paper, {period}" if period else "Paper"


# Legend label of our lines, by period of the report (a key of PERIODS in
# settings.py): the update is not a replication.
OURS_LABELS = {"replication": "This replication", "update": "This update"}


def ours_label(period="replication"):
    """Legend label of our lines in the period (a key of PERIODS)."""
    return OURS_LABELS[period]


def missing_note(labels):
    """Subtitle note naming models left out, or "" if there are none."""
    labels = list(labels)
    if not labels:
        return ""
    if len(labels) == 1:
        return f" {labels[0]} is not estimated."
    return f" {', '.join(labels[:-1])} and {labels[-1]} are not estimated."


# ---------------------------------------------------------------- figure


# The matplotlib settings every figure starts from (apply_style). The helpers
# below still style each axes explicitly, so a figure looks the same whatever
# the rcParams were before; these make the defaults agree with them.
RC_PARAMS = {
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": LABEL_SIZE,
    "text.color": TEXT_PRIMARY,
    "axes.titlesize": SUBTITLE_SIZE,
    "axes.titlecolor": TEXT_SECONDARY,
    "axes.labelsize": LABEL_SIZE,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.fontsize": LEGEND_SIZE,
    "legend.frameon": False,
    "legend.labelcolor": TEXT_PRIMARY,
    "lines.linewidth": LINE_WIDTH,
    "lines.solid_capstyle": "round",
}


def apply_style():
    """Set the shared matplotlib rcParams (RC_PARAMS). new_figure calls it, so
    every figure script gets it; call it directly before drawing a figure
    without new_figure."""
    matplotlib.rcParams.update(RC_PARAMS)


def new_figure(kind="bars", nrows=1, ncols=1, **kwargs):
    """A figure of the given kind (a key of FIGSIZE) and its axes, after
    apply_style()."""
    apply_style()
    return plt.subplots(nrows, ncols, figsize=FIGSIZE[kind], **kwargs)


def style_axes(ax, xgrid=False, baseline=False):
    """Neutral axes: a light horizontal grid, no box, quiet ticks.

    baseline=True draws the bottom spine (line charts whose y-axis starts at
    0); bar charts draw a zero line instead (see draw_bars).
    """
    ax.grid(axis="both" if xgrid else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    if baseline:
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=TICK_SIZE, length=0)


def axis_labels(ax, xlabel=None, ylabel=None):
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=LABEL_SIZE)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=LABEL_SIZE)


def percent_axis(ax):
    """Y tick labels as percentages of values already in percent."""
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")


def titles(fig, ax, title, subtitle, kind="bars"):
    """Margins of the kind, a title aligned with the left edge of the axes,
    and a subtitle above the axes."""
    fig.subplots_adjust(**MARGINS[kind])
    left = ax.get_position().x0
    top = MARGINS[kind]["top"]
    fig.suptitle(
        title,
        x=left,
        y=min(top + 0.105, 0.99),
        ha="left",
        fontsize=TITLE_SIZE,
        color=TEXT_PRIMARY,
    )
    ax.set_title(subtitle, loc="left", fontsize=SUBTITLE_SIZE, color=TEXT_SECONDARY)


def figure_titles(fig, title, subtitle, kind="panels"):
    """Margins of the kind, and a title and subtitle over every panel, at the
    left margin (figures with several panels, whose axes have their own
    titles)."""
    fig.subplots_adjust(**MARGINS[kind])
    left = MARGINS[kind]["left"]
    fig.suptitle(
        title, x=left, y=0.985, ha="left", fontsize=TITLE_SIZE, color=TEXT_PRIMARY
    )
    fig.text(
        left,
        0.95,
        subtitle,
        ha="left",
        va="top",
        fontsize=SUBTITLE_SIZE,
        color=TEXT_SECONDARY,
    )


def panel_title(ax, title):
    ax.set_title(title, loc="left", fontsize=PANEL_TITLE_SIZE, color=TEXT_PRIMARY)


def legend(ax, handles, labels, loc="upper left", **kwargs):
    options = dict(
        loc=loc,
        frameon=False,
        fontsize=LEGEND_SIZE,
        labelcolor=TEXT_PRIMARY,
        handlelength=1.6,
    )
    options.update(kwargs)
    return ax.legend(handles, labels, **options)


def save_figure(fig, table, output_dir, name, index=False):
    """Write name.csv (the plotted values), name.png and name.pdf."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / f"{name}.csv", index=index)
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"{name}.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------- bars


def bar_handle(key):
    return plt.Rectangle((0, 0), 1, 1, color=BAR_COLORS[key])


def paper_handle():
    """Legend key of the paper's marks on bars."""
    return plt.Line2D([], [], color=PAPER_INK, linewidth=PAPER_MARK_WIDTH)


def bar_legend(ax, keys, labels, period=None, loc="upper left"):
    """Legend of the bar colours and of the paper's marks. The single bars
    (Placebo, Beta, Chars) are named by their x labels: no entry."""
    handles = [bar_handle(k) for k in keys] + [paper_handle()]
    return legend(
        ax, handles, [*labels, paper_label(period)], loc=loc, handlelength=1.4
    )


def paper_marks(ax, x, values, width=BAR_WIDTH):
    """A short dark mark at the paper's value across each bar."""
    for xi, value in zip(np.atleast_1d(x), np.atleast_1d(values)):
        if np.isfinite(value):
            ax.hlines(
                value,
                xi - width * 0.42,
                xi + width * 0.42,
                color=PAPER_INK,
                linewidth=PAPER_MARK_WIDTH,
                zorder=3,
            )


def draw_bars(ax, table, value, key, labels, se=None, paper="paper_approx"):
    """Grouped bars, one group per model in the order of the table.

    table has one row per bar: `model`, the column `value`, the column `key`
    (a key of BAR_COLORS) and the column `paper` (the paper's value, NaN if
    none). With `se`, a whisker of +/- Z95 standard errors where it is finite
    and positive. labels maps each model to its x label. Draws the zero line,
    the grid and the y limits (bar_limits); returns the group centers.
    """
    models = list(dict.fromkeys(table["model"]))
    centers = np.arange(len(models))
    for j, model in enumerate(models):
        bars = table[table["model"].eq(model)]
        half = BAR_WIDTH / 2 + BAR_GAP / 2
        offsets = [0.0] if len(bars) == 1 else np.linspace(-half, half, len(bars))
        for offset, (_, row) in zip(offsets, bars.iterrows()):
            x = centers[j] + offset
            ax.bar(x, row[value], BAR_WIDTH, color=BAR_COLORS[row[key]], linewidth=0)
            if se is not None and np.isfinite(row[se]) and row[se] > 0:
                ax.errorbar(
                    x,
                    row[value],
                    yerr=Z95 * row[se],
                    fmt="none",
                    ecolor=TEXT_SECONDARY,
                    elinewidth=WHISKER_WIDTH,
                    capsize=0,
                )
            paper_marks(ax, x, row[paper])
    ax.set_xticks(centers, [labels[m] for m in models])
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
    style_axes(ax)
    for label in ax.get_xticklabels():
        label.set_color(TEXT_PRIMARY)
    ax.set_ylim(*bar_limits(table, value, se, paper))
    return centers


def bar_limits(table, value, se=None, paper="paper_approx", floor=None, pad=None):
    """Y limits that fit every bar, its whisker and the paper's value.

    The bottom is at most a small negative margin, so the zero line shows;
    the top leaves room for the legend. floor = (low, high) is a range the
    limits never shrink below, such as the paper's axis.
    """
    values = table[value].astype(float)
    half = Z95 * table[se].astype(float).fillna(0.0) if se else 0.0
    every = np.concatenate([values - half, values + half, table[paper].astype(float)])
    every = every[np.isfinite(every)]
    span = max(float(every.max()), 0.0) - min(float(every.min()), 0.0)
    pad = 0.04 * span if pad is None else pad
    low = min(0.0, float(every.min())) - pad
    high = float(every.max()) + 3 * pad
    if floor is not None:
        low, high = min(low, floor[0]), max(high, floor[1])
    return low, high


# ---------------------------------------------------------------- lines


def our_line(ax, x, y, color, label=None, markers=True, band=None):
    """Our values: a solid line, with markers and a 95% band if given."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if band is not None:
        half = Z95 * np.asarray(band, dtype=float)
        ax.fill_between(x, y - half, y + half, color=color, alpha=0.15, linewidth=0)
    ax.plot(
        x,
        y,
        color=color,
        linewidth=LINE_WIDTH,
        marker="o" if markers else None,
        markersize=MARKER_SIZE,
        label=label,
        solid_capstyle="round",
    )


def paper_line(ax, x, y, color, markers=True):
    """The paper's values: a thin dashed line of the model's colour, with
    hollow markers at the paper's points if markers."""
    ax.plot(
        x,
        y,
        color=color,
        linewidth=PAPER_LINE_WIDTH,
        linestyle=(0, (4, 2)),
        marker="o" if markers else None,
        markersize=PAPER_MARKER_SIZE,
        markerfacecolor="white",
        markeredgecolor=color,
        markeredgewidth=1.0,
    )


def line_key_handles(period=None, ours="This replication"):
    """Legend keys of the two line styles, in the neutral ink."""
    handles = [
        plt.Line2D([], [], color=TEXT_SECONDARY, linewidth=LINE_WIDTH),
        plt.Line2D(
            [],
            [],
            color=TEXT_SECONDARY,
            linewidth=PAPER_LINE_WIDTH,
            linestyle=(0, (4, 2)),
        ),
    ]
    return handles, [ours, paper_label(period)]


def series_handle(color, linestyle="-"):
    return plt.Line2D([], [], color=color, linewidth=LINE_WIDTH, linestyle=linestyle)


def line_legend(
    ax, series, period=None, loc="lower right", ours="This replication", **kwargs
):
    """Legend of the series colours (name -> colour, in order), then the keys
    of our lines and of the paper's (period: the paper's, for its label)."""
    handles = [series_handle(c) for c in series.values()]
    keys, key_labels = line_key_handles(period, ours)
    return legend(ax, handles + keys, [*series, *key_labels], loc=loc, **kwargs)


def spread(values, min_gap):
    """Shift label positions apart by at least min_gap, keeping their order."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    placed = values[order].copy()
    for j in range(1, len(placed)):
        placed[j] = max(placed[j], placed[j - 1] + min_gap)
    shift = (placed - values[order]).mean() / 2
    out = np.empty_like(placed)
    out[order] = placed - shift
    return out


def end_labels(ax, x, ys, texts, min_gap):
    """Direct labels right of the line ends, nudged apart."""
    for y, text in zip(spread(ys, min_gap), texts):
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=LABEL_SIZE,
            color=TEXT_PRIMARY,
            annotation_clip=False,
        )
